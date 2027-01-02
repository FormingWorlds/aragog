"""A failed mixing-length diffusivity check inside a CVODE solve reaches the caller.

Source: ``aragog.solver.entropy_solver`` (the NumPy CVODE right-hand side) and
``aragog.solver.entropy_state.check_mlt_diffusivities``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import needs_cvode, needs_eos

pytestmark = [pytest.mark.smoke, needs_cvode, pytest.mark.timeout(60)]


@needs_eos
def test_a_failed_diffusivity_check_inside_cvode_reaches_the_caller(monkeypatch):
    """A failed check_mlt_diffusivities in the NumPy CVODE right-hand side ends the call with its
    own error and message, not with a CVODE failure code."""
    from aragog.solver import entropy_state
    from tests.test_cmb_closure_ledger import _solver

    real, calls = entropy_state.check_mlt_diffusivities, []

    def negated(dsdr, kappa_h, kappa_c, *rest):
        calls.append(1)  # the first evaluations run before CVODE starts
        kh = kappa_h if len(calls) < 20 else -np.abs(kappa_h) - 1.0
        real(dsdr, kh, kappa_c, *rest)

    monkeypatch.setattr(entropy_state, 'check_mlt_diffusivities', negated)
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    with pytest.raises(RuntimeError, match=r'mixing-length kappa_h\[0\] = ') as info:
        solver.solve()
    assert type(info.value).__name__ == 'MLTDiffusivityError'
    assert any('_cvode' in f.name or 'rhs_fn' in f.name for f in info.traceback), (
        'not raised in CVODE'
    )


@needs_eos
def test_a_real_jax_factory_at_another_width_is_refused():
    """A right-hand side of the real build_jax_rhs_and_jacobian carries its PhaseParams: the
    solver keeps it at the width of its config and refuses it at another width."""
    from types import SimpleNamespace

    from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
    from aragog.jax.phase import PhaseParams
    from aragog.solver.entropy_solver import EntropySolver
    from tests.conftest import EOS_DIR, entropy_eos_jax
    from tests.test_cvode_jax_programs import _factory

    eos = entropy_eos_jax(EOS_DIR)
    solver = EntropySolver.__new__(EntropySolver)
    solver.parameters = SimpleNamespace(
        energy=SimpleNamespace(
            convective_threshold=0.0,
            mlt_switch_width=MLT_SWITCH_WIDTH_DEFAULT,
            separation_subcell=False,
            separation_heat='phase',
            separation_follows_temperature=False,
        ),
        boundary_conditions=SimpleNamespace(inner_boundary_condition=1),
        phase_mixed=SimpleNamespace(melt_viscosity='constant', mush_buoyancy='mean'),
    )
    same, _ = _factory(
        'quasi_steady', eos, PhaseParams(mlt_switch_width=MLT_SWITCH_WIDTH_DEFAULT)
    )
    other, _ = _factory('quasi_steady', eos, PhaseParams(mlt_switch_width=3.0e-8))
    assert other.phase_params.mlt_switch_width == 3.0e-8
    solver._check_jax_factory_width(same)
    with pytest.raises(ValueError, match=r'mlt_switch_width \(3e-08\) does not match'):
        solver._check_jax_factory_width(other)


@needs_eos
def test_a_jax_rhs_with_another_cmb_rule_is_refused_before_cvode(monkeypatch):
    """A factory without PhaseParams passes registration; the right-hand side it returns carries
    cmb_from_node_1 True, the CMB rule of inner BC 2 and 3, so solve() refuses it for inner BC 1
    before CVODE starts."""
    from tests import test_cmb_closure_ledger as led

    def no_cvode(*args, **kwargs):
        raise AssertionError('CVODE started with a right-hand side of another CMB rule')

    solver = led._solver(0.9, end_time=20.0, solver_method='cvode', use_jax_jacobian=True)
    with monkeypatch.context() as m:  # the factory takes the CMB rule of inner BC 2
        m.setattr(solver.parameters.boundary_conditions, 'inner_boundary_condition', 2)
        factory, calls = led._jax_factory(solver)
    solver.set_jax_cvode_factory(factory)
    monkeypatch.setattr(solver, '_solve_cvode', no_cvode)
    with pytest.raises(ValueError, match=r'cmb_from_node_1 \(True\) does not match .* 1$'):
        solver.solve()
    assert calls['n'] == 1 and getattr(solver, '_solution', None) is None


@needs_eos
def test_a_failed_diffusivity_check_in_the_rate_cap_reaches_the_caller(monkeypatch):
    """On the JAX right-hand side the NumPy state runs only in the max-step rule of the rate
    cap; a failed check_mlt_diffusivities there ends the call and keeps the call start."""
    from aragog.solver import entropy_solver as es
    from aragog.solver import entropy_state
    from tests.test_cmb_closure_ledger import _jax_factory, _solver

    real, inside, failed = entropy_state.check_mlt_diffusivities, [False], []

    def negated(dsdr, kappa_h, kappa_c, *rest):
        failed.extend([1] if inside[0] else [])
        kh = -np.abs(kappa_h) - 1.0 if inside[0] else kappa_h
        real(dsdr, kh, kappa_c, *rest)

    segments = es.EntropySolver._solve_cvode_segments

    def flagged(self, *args, **kw):
        inside[0] = True
        try:
            return segments(self, *args, **kw)
        finally:
            inside[0] = False

    monkeypatch.setattr(entropy_state, 'check_mlt_diffusivities', negated)
    monkeypatch.setattr(es.EntropySolver, '_solve_cvode_segments', flagged)
    solver = _solver(0.9, end_time=20.0, solver_method='cvode', use_jax_jacobian=True)
    solver.parameters.energy.phase_boundary_cap = 'rate'
    solver.set_jax_cvode_factory(_jax_factory(solver)[0])
    with pytest.raises(entropy_state.MLTDiffusivityError):
        solver.solve()
    assert failed == [1] and getattr(solver, '_solution', None) is None


@needs_eos
def test_jax_energy_balance_refuses_a_prescribed_cmb_flux():
    """Only NumPy enforces an insulating CMB with the energy balance closure."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests import test_cmb_closure_ledger as led

    params = led._build_parameters(
        core_bc='energy_balance',
        inner_boundary_condition=2,
        inner_boundary_value=0.0,
        solver_method='cvode',
        end_time=0.01,
        use_jax_jacobian=True,
    )
    solver = EntropySolver(params, entropy_eos=led.entropy_eos_copy())
    solver.initialize()
    solver.set_initial_entropy(led._profile(solver, solver.entropy_eos, 0.9))
    factory, calls = led._jax_factory(solver)
    solver.set_jax_cvode_factory(factory)
    with pytest.raises(ValueError, match='energy_balance.*prescribed CMB flux'):
        solver.solve()
    assert calls['n'] == 0
    params.energy.use_jax_jacobian = False
    solver.solve()
    assert solver.solution.status == 0
    assert solver.get_state().step_dE_F_cmb_J == 0.0


@needs_eos
@pytest.mark.parametrize(
    'field', ['mlt_switch_width', 'convective_threshold', 'cmb_from_node_1']
)
def test_jax_checks_the_initialised_onset_and_cmb_rule(field):
    """A factory built from edited parameters disagrees with the initialised NumPy state."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests import test_cmb_closure_ledger as led

    params = led._build_parameters(
        core_bc='energy_balance',
        inner_boundary_condition=1,
        solver_method='cvode',
        end_time=0.01,
        use_jax_jacobian=True,
    )
    params.energy.mlt_switch_width = 0.0
    solver = EntropySolver(params, entropy_eos=led.entropy_eos_copy())
    solver.initialize()
    solver.set_initial_entropy(led._profile(solver, solver.entropy_eos, 0.9))
    if field == 'cmb_from_node_1':
        params.boundary_conditions.inner_boundary_condition = 3
    else:
        setattr(params.energy, field, 1e-6)
    factory, calls = led._jax_factory(solver)
    solver.set_jax_cvode_factory(factory)
    with pytest.raises(ValueError, match=field):
        solver.solve()
    assert calls['n'] == 1
    assert getattr(solver, '_solution', None) is None
    assert solver._cvode_step_powers_batch is None
    assert solver._cvode_lid_weights_batch is None


@needs_eos
def test_jax_factory_can_be_disabled_after_failed_initialisation():
    """A rejected surface condition must not prevent a caller from clearing the factory."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests import test_cmb_closure_ledger as led

    params = led._build_parameters(core_bc='energy_balance', inner_boundary_condition=1)
    params.boundary_conditions.outer_boundary_condition = 5
    solver = EntropySolver(params, entropy_eos=led.entropy_eos_copy())
    solver.set_jax_cvode_factory(lambda *_: None)
    with pytest.raises(ValueError, match='outer_boundary_condition = 5'):
        solver.initialize()
    solver.set_jax_cvode_factory(None)
    assert solver._jax_cvode_factory is None


@needs_eos
def test_temperature_limit_factory():
    """A plain CVODE factory can supply the temperature limit on its right-hand side, and this
    compiled side then gives the rate of the numpy path where the limit reduces the flux."""
    import numpy as np

    from aragog.jax.phase import PhaseParams
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian
    from tests import test_cmb_closure_ledger as led

    solver = led._solver(0.55, end_time=1e-4, solver_method='cvode', use_jax_jacobian=True)
    energy = solver.parameters.energy
    energy.gravitational_separation = energy.separation_follows_temperature = True
    energy.convection = energy.conduction = energy.mixing = False
    solver.initialize()
    solver.set_initial_entropy(led._profile(solver, solver.entropy_eos, 0.55))
    eos, _, mesh, bc, *_ = led._jax_args(solver)
    calls = []

    def factory(scales, mode):
        """Pass the current mesh and phase parameters to the compiled solver."""
        rhs, jac, _ = build_jax_rhs_and_jacobian(
            eos_jax=eos,
            phase_params=PhaseParams.from_parameters(solver.parameters),
            mesh_arrays=mesh,
            boundary_params=bc,
            heating_array=np.zeros(solver._n_stag),
            scales=scales,
            core_bc_mode=mode,
        )
        calls.append((rhs, scales))
        return rhs, jac

    solver.set_jax_cvode_factory(factory)
    solver.solve()
    heat = solver.get_state().jgrav_b.ravel()
    [(rhs, scales)] = calls
    assert rhs.phase_params.separation_follows_temperature is True
    assert np.any(heat) and heat[0] == heat[-1] == 0

    state = np.array(solver.solution.y[:, -1])
    n = solver._n_stag
    melt = np.random.default_rng(42).uniform(0.18, 0.82, n)
    state[:n] = led._profile(solver, solver.entropy_eos, melt)
    compiled = np.empty_like(state)
    assert rhs(0.0, (state - scales.state_offset) / scales.state_scale, compiled) == 0
    limited = np.array(solver.dSdt(0.0, state))[:n]
    solver.state._separation_follows_temperature = False
    free = np.array(solver.dSdt(0.0, state))[:n]
    size = np.abs(limited).max()
    np.testing.assert_allclose(compiled[:n] / scales.rhs_scale[:n], limited, atol=1e-9 * size)
    assert np.abs(free - limited).max() > 0.1 * size
