"""The melt viscosity law inside the solver: every evaluator, both right-hand sides, and a solve.

The columns use the SPIDER P-S test tables, 0 to 146 GPa. The checks compare the NumPy and the JAX
right-hand side with the law, and a solve with the law against solves with a constant viscosity.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip('jax')

from aragog.jax.phase import PhaseParams  # noqa: E402
from aragog.rheology_melt import log10_melt_viscosity  # noqa: E402
from tests.conftest import EOS_DIR, entropy_eos_copy, needs_cvode, needs_eos  # noqa: E402
from tests.test_entropy_solver_bc_dispatch_smoke import _build  # noqa: E402
from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS  # noqa: E402
from tests.test_subgrid_lid_jax_rhs import (  # noqa: E402
    _evaluate,
    _factory_rhs,
    _lid_cases,
    _physical,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos]


def _solver(
    mode, *, drag='mixture', rheology=None, years=1.0, viscosity=10.0, core_bc='quasi_steady'
):
    """An initialized CVODE solver with the JAX right-hand side and separation on; ``viscosity``
    [Pa s] is the constant."""
    from aragog.solver.entropy_solver import EntropySolver

    inner = 2 if core_bc == 'quasi_steady' else 1
    p = _build(core_bc=core_bc, outer_bc=1, inner_bc=inner, n_nodes=12, end_time=years)
    if core_bc == 'core_module':
        p.boundary_conditions.core_module_params = CORE_MODULE_PARAMS
        p.boundary_conditions.normalize()
    p.phase_mixed = replace(p.phase_mixed, melt_viscosity=mode, separation_viscosity=drag)
    p.phase_liquid.viscosity = viscosity
    p.energy = replace(
        p.energy, solver_method='cvode', use_jax_jacobian=True, gravitational_separation=True
    )
    if rheology is not None:
        p.phase_solid.rheology = _lid_cases()[rheology]
    # core_module: the expansivity of the JAX right-hand side
    eos = entropy_eos_copy(EOS_DIR, identity_alpha=core_bc == 'core_module')
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(3150.0)
    s.set_jax_cvode_factory(lambda *_: _factory_rhs(s, None)[:2])
    return s


def _column(s, bottom, top):
    """State vector of ``s`` whose cells go linearly from the melt fraction ``bottom`` at the
    core-mantle boundary to ``top`` at the surface; above 1 the cell is melt, below 0 solid."""
    y, pressure = s._S0.copy(), s.state.phase_staggered.pressure
    solidus, liquidus = (
        f(pressure) for f in (s.entropy_eos.solidus_entropy, s.entropy_eos.liquidus_entropy)
    )
    g = np.linspace(bottom, top, s._n_stag)
    y[: s._n_stag] = solidus + g * (liquidus - solidus)
    return y


@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
def test_the_option_reaches_every_evaluator_and_the_log(mode, caplog):
    """All 4 phase evaluators of the solver hold the option, and the log names it."""
    with caplog.at_level('INFO'):
        s = _solver(mode)
    evaluators = (s.state.phase_staggered, s.state.phase_basic, s._bl_phase, s._cmb_node_phase)
    assert [ev._melt_viscosity for ev in evaluators] == [mode] * 4
    assert f'Viscosity of the melt: {mode}' in caplog.text


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drag', ['melt', 'mixture'])
@pytest.mark.parametrize('rheology', [None, 'lid_closure', 'fixed_local'])
def test_both_right_hand_sides_agree_with_the_law(rheology, drag):
    """With the law, the entropy rates of NumPy and JAX agree to 1e-10 of the largest rate below
    the top cell, with and without the solid rheology; the rates with the constant of 10 Pa s
    differ by more than 1e-4 of it. The columns hold solid, mush and melt; the last one is a stiff
    mush that convects, where the solid rheology blends the melt a second time."""
    s = _solver('mgsio3', drag=drag, rheology=rheology)
    constant = _solver('constant', drag=drag, rheology=rheology)
    rates = _physical(_factory_rhs(s, None)[0], s._build_nondim_scales())
    inner = slice(0, s._n_stag - 1)
    for bottom, top in ((0.1, 1.1), (-0.2, 0.8), (0.71, 0.7), (0.8, 1.3), (0.5, 0.3)):
        y = _column(s, bottom, top)
        want = s._dSdt_single(0.0, y)[inner]
        size = np.abs(want).max()
        np.testing.assert_allclose(rates(y)[inner], want, rtol=0.0, atol=1e-10 * size)
        other = constant._dSdt_single(0.0, y)[inner]
        assert np.abs(other - want).max() > 1e-4 * size


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core_bc', ['energy_balance', 'core_module'])
def test_both_right_hand_sides_agree_with_the_law_above_a_cooling_core(core_bc):
    """With the law and a core that cools, the rates of NumPy and JAX agree to 1e-10: the mantle
    relative to its largest rate, the top cell and each state of the core relative to itself. A
    core 1000 K hotter than the melt above it loses heat through a boundary layer that is thinner
    than with 10 Pa s, so with 'core_module' its temperature falls more than 4 times faster."""
    s, constant = (_solver(mode, core_bc=core_bc) for mode in ('mgsio3', 'constant'))
    rates = _physical(_factory_rhs(s, None)[0], s._build_nondim_scales())
    inner = slice(0, s._n_stag - 1)
    for bottom, top in ((0.71, 0.7), (0.8, 1.3), (1.2, 1.2)):
        y = _column(s, bottom, top)
        if core_bc == 'core_module':
            s._dSdt_single(0.0, y)
            y[-1] = s.state.phase_basic.temperature()[0] + 1000.0
        want, got = s._dSdt_single(0.0, y), rates(y)
        size = np.abs(want[inner]).max()
        np.testing.assert_allclose(got[inner], want[inner], rtol=0.0, atol=1e-10 * size)
        np.testing.assert_allclose(got[inner.stop :], want[inner.stop :], rtol=1e-10)
        if core_bc == 'core_module':
            assert want[-1] < 4.0 * constant._dSdt_single(0.0, y)[-1] < 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drag', ['melt', 'mixture'])
def test_the_jacobian_holds_the_slope_of_the_law(drag):
    """In a mush of 60 to 90 % melt, each row of the Jacobian of the mantle equals the central
    difference of the right-hand side to 1e-6 of its largest entry. A Jacobian that takes the
    law as a fixed number at each node is off by 17 % or more in its worst row."""
    s = _solver('mgsio3', drag=drag)
    rhs, jac = _factory_rhs(s, None)[:2]
    scales, y, step = s._build_nondim_scales(), _column(s, 0.6, 0.9), 1e-5
    jacobian = _evaluate(rhs, jac, y, scales)[1]
    shifts = step * np.diag(np.broadcast_to(scales.state_scale, y.shape))
    difference = np.stack(
        [
            (_evaluate(rhs, jac, y + d, scales)[0] - _evaluate(rhs, jac, y - d, scales)[0])
            / (2.0 * step)
            for d in shifts
        ],
        axis=1,
    )
    mantle = slice(0, s._n_stag)
    size = np.abs(difference[mantle]).max(axis=1)
    assert np.all(np.abs(jacobian - difference)[mantle].max(axis=1) < 1e-6 * size)


@pytest.mark.physics_invariant
def test_the_viscosity_of_molten_nodes_is_the_law_at_the_node():
    """In a molten column each node has the viscosity of the law at its own pressure and
    temperature; it differs between the nodes, as a constant does not."""
    s = _solver('mgsio3')
    s._dSdt_single(0.0, _column(s, 1.3, 1.3))
    ph = s.state.phase_basic
    law = 10.0 ** log10_melt_viscosity(ph.temperature(), ph.pressure)
    assert np.all(ph.melt_fraction() == 1.0)
    np.testing.assert_allclose(ph.viscosity(), law, rtol=1e-10)
    assert law.max() > 1.5 * law.min()


def test_jax_parameters_with_the_other_option_are_refused():
    """A JAX right-hand side whose parameters hold another viscosity option than the solver is
    refused, as its solve would use another law than the output; one with the same passes. The
    option of the solver is that of its evaluators, also when the configuration changes later."""
    s, other = _solver('mgsio3'), _solver('constant')
    s._check_jax_factory_width(_factory_rhs(s, None)[0])
    with pytest.raises(ValueError, match='melt_viscosity'):
        s._check_jax_factory_width(_factory_rhs(other, None)[0])
    other.parameters.phase_mixed = replace(
        other.parameters.phase_mixed, melt_viscosity='mgsio3'
    )
    with pytest.raises(ValueError, match='melt_viscosity'):
        other._check_jax_factory_width(_factory_rhs(s, None)[0])


@needs_cvode
def test_solve_rejects_a_conflicting_melt_law_on_the_callback():
    """A missing phase table must not hide a different law in a real CVODE solve."""
    solver = _solver('constant')
    rhs, jac = _factory_rhs(_solver('mgsio3'), None)[:2]
    rhs.melt_viscosity = rhs.phase_params.melt_viscosity
    rhs.phase_params = None
    solver.set_jax_cvode_factory(lambda *_: (rhs, jac))
    start = solver._S0.copy()
    with pytest.raises(ValueError, match='melt_viscosity') as err:
        solver.solve()
    assert 'mgsio3' in str(err.value) and 'constant' in str(err.value)
    np.testing.assert_array_equal(solver._S0, start)


def test_matching_phase_parameters_do_not_mask_a_conflicting_callback():
    """Each declaration of the liquid viscosity must agree with the solver."""
    solver = _solver('constant')
    rhs = _factory_rhs(solver, None)[0]
    rhs.melt_viscosity = 'mgsio3'
    assert rhs.phase_params.melt_viscosity == 'constant'
    with pytest.raises(ValueError, match='melt_viscosity'):
        solver._check_jax_factory_width(rhs)
    rhs.melt_viscosity = 'constant'
    solver._check_jax_factory_width(rhs)


def test_a_factory_with_the_other_option_is_refused_before_initialisation():
    """``set_jax_cvode_factory`` compares the option of the parameters with the configuration
    before the solver is initialised, and a refused factory does not replace the one in use."""
    from aragog.solver.entropy_solver import EntropySolver

    s = _solver('mgsio3')
    fresh = EntropySolver(s.parameters, entropy_eos=s.entropy_eos)
    law = PhaseParams.from_parameters(s.parameters)
    constant = PhaseParams.from_parameters(s.parameters, melt_viscosity='constant')
    kept, refused = (lambda scales, mode: (None, None) for _ in range(2))
    fresh.set_jax_cvode_factory(kept, phase_params=law)
    with pytest.raises(ValueError, match='melt_viscosity'):
        fresh.set_jax_cvode_factory(refused, phase_params=constant)
    assert fresh._jax_cvode_factory is kept


@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
def test_the_solver_warns_when_its_mantle_is_deeper_than_the_data(mode, monkeypatch, caplog):
    """When the mesh of a solver exceeds the pressure of the data, here lowered to 100 GPa, the
    start of the solver logs the warning, only with the law."""
    monkeypatch.setattr('aragog.solver.entropy_solver.DATA_PRESSURE_MAX', 1.0e11)
    with caplog.at_level('WARNING', logger='fwl.aragog'):
        _solver(mode)
    assert ('up to 100.0 GPa' in caplog.text) is (mode == 'mgsio3')


@needs_cvode
@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
@pytest.mark.parametrize('shown', [{}, {'phase_params': None}], ids=['nothing', 'none'])
def test_a_right_hand_side_that_hides_its_option_is_refused_with_the_law(mode, shown):
    """With the law, ``solve`` refuses a JAX right-hand side that does not show its parameters, or
    shows ``None``, since it could hold the constant. With 'constant' such a function runs."""
    s, other = _solver(mode), _solver('constant')
    rhs, jac = _factory_rhs(other, None)[:2]

    def hidden(*args):
        return rhs(*args)

    vars(hidden).update(shown)
    s.set_jax_cvode_factory(lambda *_: (hidden, jac))
    if mode == 'mgsio3':
        with pytest.raises(ValueError, match='melt_viscosity'):
            s.solve()
    else:
        s.solve()
        assert s.get_state().status == 0


@needs_cvode
@pytest.mark.physics_invariant
def test_a_solve_with_the_law_lies_between_its_smallest_and_largest_constant():
    """In a mush of 80 % melt the melt rises for 20 yr. With the law, the difference in entropy
    between the upper and the lower half (without the top cell, which cools to space) ends between
    those of the runs with the smallest and the largest viscosity that the law gives in the final
    column; 100 Pa s ends outside of this range."""

    def final(mode, viscosity=100.0):
        s = _solver(mode, viscosity=viscosity, years=20.0)
        start = _column(s, 0.8, 0.8)
        s.set_initial_entropy(start[: s._n_stag])
        s.solve()
        out = s.get_state()
        assert out.status == 0 and s._cvode_step_powers_batch is not None
        change = out.S_final - start[: s._n_stag]
        half = s._n_stag // 2
        eta = 10.0 ** log10_melt_viscosity(out.T_basic, s.state.phase_basic.pressure)
        return float(change[half:-1].mean() - change[:half].mean()), eta

    law, eta = final('mgsio3')
    thin, thick = final('constant', eta.min())[0], final('constant', eta.max())[0]
    assert min(thin, thick) <= law <= max(thin, thick)
    stiff = final('constant', 100.0)[0]
    assert not min(thin, thick) <= stiff <= max(thin, thick)
