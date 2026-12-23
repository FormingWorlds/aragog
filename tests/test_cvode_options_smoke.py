"""The options that an entropy call passes to CVODE.

Module under test: ``aragog.solver.entropy_solver`` (``EntropySolver._solve_cvode``).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from tests.test_entropy_solver_const_properties_smoke import _build_const_properties_parameters

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
]

CALLBACKS = ('rootfn', 'nr_rootfns', 'jacfn')
BASE = {
    'order': 2,
    'max_nonlin_iters': 10,
    'max_conv_fails': 25,
    'lsetup_frequency': 1,
    'jac_eval_frequency': 50,
    'nonlin_conv_coef': 1e-4,
}
SOLVERS = {
    'quasi_steady': {'linsolver': 'band', 'lband': 2, 'uband': 2},
    'energy_balance': {'linsolver': 'dense'},
}


@pytest.mark.parametrize('core_bc', sorted(SOLVERS))
def test_a_call_passes_the_cvode_options_of_its_mode(monkeypatch, core_bc):
    """On a 10-node constant-property mantle without an EOS, which takes the melt fraction 1 and
    so the step cap of a molten mantle (100 yr): BDF to order 2, Newton with 10 iterations and 25
    convergence failures, the step budget and rtol of the solver, the banded solver only for
    quasi_steady, that cap in solver time, and an atol with one value per state component that is
    the physical atol of the solver on each (entropy scale S_ref, CMB gradient scale dSdr_ref)."""
    seen, real = [], es._cvode
    args, real_call = [], es.EntropySolver._solve_cvode

    def record(rhs, **opts):
        seen.append(opts)
        return real(rhs, **opts)

    def record_call(self, *a, **k):
        bound = inspect.signature(real_call).bind(self, *a, **k).arguments
        args.append((np.array(bound['atol'], dtype=float), float(bound['max_step'])))
        return real_call(self, *a, **k)

    monkeypatch.setattr(es, '_cvode', record)
    monkeypatch.setattr(es.EntropySolver, '_solve_cvode', record_call)
    p = _build_const_properties_parameters(n_nodes=10, end_time=5.0)
    bc = p.boundary_conditions
    bc.inner_boundary_condition, bc.core_bc = 1, core_bc
    if core_bc == 'energy_balance':  # mixing length > 0 at the CMB face
        p.mesh.mixing_length_profile = 'constant'
    p.energy.solver_method = 'cvode'
    s = es.EntropySolver(p, entropy_eos=None)
    s.initialize()
    if core_bc == 'energy_balance':
        s.set_initial_dSdr_cmb(-2.0e-5)
    s.set_initial_entropy(3050.0)
    s.solve()
    assert seen and len(seen) == len(args), (len(seen), len(args))
    t_ref = s._build_nondim_scales().t_ref
    scale = np.full(np.size(s._S0), s._S_ref)
    scale[s._n_stag :] = s._dSdr_ref
    for opts, (atol, max_step) in zip(seen, args, strict=True):
        skip = CALLBACKS + ('rtol', 'atol', 'max_steps', 'max_step_size')
        assert {k: v for k, v in opts.items() if k not in skip} == {**BASE, **SOLVERS[core_bc]}
        assert opts['max_steps'] == s._max_steps
        assert opts['rtol'] == s.parameters.solver.rtol
        assert np.shape(opts['atol']) == scale.shape
        np.testing.assert_array_equal(opts['atol'], atol)
        np.testing.assert_allclose(opts['atol'] * scale, s.parameters.solver.atol, rtol=1e-12)
        assert opts['max_step_size'] == max_step == pytest.approx(100.0 / t_ref, rel=1e-12)


def test_stratified_shell_newton_failures(monkeypatch):
    """Cool the shell for 40 s at a CMB heat flow of 1e18 W with a fixed core temperature."""
    from types import SimpleNamespace

    import jax

    from tests.test_core_layer import T_C, _shell

    shell = _shell()
    offset = np.asarray(shell.adiabatic_profile(T_C))

    def rates(y):
        """Temperature rates in K/s for deviations from the adiabat in K."""
        return shell.rates(y + offset, T_C, 1e18)[0]

    rate, derivative = jax.jit(rates), jax.jit(jax.jacfwd(rates))

    def jacobian(t, y, f, matrix):
        """Supply the analytic shell Jacobian in inverse seconds."""
        matrix[:] = derivative(y)
        return 0

    failures = []
    original = es._cvode.get_info

    def record(cv):
        """Count convergence failures in each completed solve."""
        info = original(cv)
        failures.append(info['NumNonlinSolvConvFails'])
        return info

    monkeypatch.setattr(es._cvode, 'get_info', record)
    solver = es.EntropySolver.__new__(es.EntropySolver)
    solver._core_bc = 'core_module'
    solver._core_module_budget = SimpleNamespace(shell=shell)
    solver._cvode_output_points, solver._max_steps = 2, 1000
    for options in (
        {},
        {'nonlin_conv_coef': 1e-6, 'lsetup_frequency': 1, 'jac_eval_frequency': 1},
    ):
        solver.set_cvode_newton_options(**options)
        result = solver._solve_cvode(
            start_time=0.0,
            end_time=40.0,
            y0=np.zeros(shell.n_cells),
            atol=1e-9,
            rtol=1e-9,
            max_step=np.inf,
            rhs=lambda t, y: rate(y),
            cvode_jacfn=jacobian,
        )
        assert result.cvode_flag == 0
        assert result.y[-1, -1] < 0
    default, strict = failures
    assert strict > 0
    assert default == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_a_convecting_core_shell_ends_within_its_step_limit(seed):
    """The core of a coupled run of 1 Earth mass at 598 kyr, on its adiabat at 5344 K, under its CMB
    heat flow of 32.1 TW for 1400 yr with the tolerances of that run: the call ends within 500 steps,
    and the heat flow through every face is then the CMB heat flow. Convection through the top face
    runs on a temperature difference of 2e-9 K. A Newton error of 1e-8 K switches it off and on."""
    from types import SimpleNamespace

    import jax

    from aragog.core import GaussianCoreProfiles
    from aragog.core.layer import CoreShell

    q_cmb, t_c = 32.1e12, 5344.0
    shell = CoreShell(
        GaussianCoreProfiles(
            rho_cen=13320.53,
            length_scale=7087.583e3,
            r_cmb=3416.56e3,
            p_cmb=120.3684e9,
            alpha=1.35e-5,
            c_p=840.0,
        ),
        130.0,
    )
    adiabat = np.asarray(shell.adiabatic_profile(t_c))

    def rates(y):
        """Temperature rates [K/yr] for departures from the adiabat [K]."""
        return shell.rates(y + adiabat, t_c, q_cmb)[0] * es.SECS_PER_YEAR

    rate, derivative = jax.jit(rates), jax.jit(jax.jacfwd(rates))

    def jacobian(t, y, f, matrix):
        """Supply the analytic shell Jacobian [1/yr]."""
        matrix[:] = derivative(y)
        return 0

    solver = es.EntropySolver.__new__(es.EntropySolver)
    solver._core_bc = 'core_module'
    solver._core_module_budget = SimpleNamespace(shell=shell)
    solver._cvode_output_points, solver._max_steps = 2, 500
    result = solver._solve_cvode(
        start_time=0.0,
        end_time=1400.0,
        y0=1e-10 * np.random.default_rng(seed).uniform(-1.0, 1.0, shell.n_cells),
        atol=1e-7,
        rtol=1e-8,
        max_step=np.inf,
        rhs=lambda t, y: rate(y),
        cvode_jacfn=jacobian,
    )
    assert result.cvode_flag == 0, result.message
    flux = np.asarray(shell.face_fluxes(result.y[:, -1] + adiabat, t_c, q_cmb))
    np.testing.assert_allclose(flux, q_cmb, rtol=1e-2)
