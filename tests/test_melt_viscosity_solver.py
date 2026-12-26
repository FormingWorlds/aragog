"""The melt viscosity law inside the solver: every evaluator, both right-hand sides, and a solve.

The columns use the SPIDER P-S test tables, 0 to 146 GPa. The checks compare the NumPy and the JAX
right-hand side with the law, and a solve with the law against solves with a constant viscosity.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip('jax')

from aragog.rheology_melt import log10_melt_viscosity  # noqa: E402
from tests.conftest import EOS_DIR, entropy_eos_copy, needs_cvode, needs_eos  # noqa: E402
from tests.test_entropy_solver_bc_dispatch_smoke import _build  # noqa: E402
from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _lid_cases, _physical  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos]


def _solver(mode, *, drag='mixture', rheology=None, years=1.0, viscosity=10.0):
    """An initialized CVODE solver with the JAX right-hand side and separation on; ``viscosity``
    [Pa s] is the constant."""
    from aragog.solver.entropy_solver import EntropySolver

    p = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2, n_nodes=12, end_time=years)
    p.phase_mixed = replace(p.phase_mixed, melt_viscosity=mode, separation_viscosity=drag)
    p.phase_liquid.viscosity = viscosity
    p.energy = replace(
        p.energy, solver_method='cvode', use_jax_jacobian=True, gravitational_separation=True
    )
    if rheology is not None:
        p.phase_solid.rheology = _lid_cases()[rheology]
    s = EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR))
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
    differ by more than 1e-4 of it. The columns hold solid, mush and melt."""
    s = _solver('mgsio3', drag=drag, rheology=rheology)
    constant = _solver('constant', drag=drag, rheology=rheology)
    rates = _physical(_factory_rhs(s, None)[0], s._build_nondim_scales())
    inner = slice(0, s._n_stag - 1)
    for bottom, top in ((0.1, 1.1), (-0.2, 0.8), (0.71, 0.7), (0.8, 1.3)):
        y = _column(s, bottom, top)
        want = s._dSdt_single(0.0, y)[inner]
        size = np.abs(want).max()
        np.testing.assert_allclose(rates(y)[inner], want, rtol=0.0, atol=1e-10 * size)
        other = constant._dSdt_single(0.0, y)[inner]
        assert np.abs(other - want).max() > 1e-4 * size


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
@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
def test_a_right_hand_side_that_hides_its_option_is_refused_with_the_law(mode):
    """With the law, ``solve`` refuses a JAX right-hand side that does not show its parameters,
    since it could hold the constant. With 'constant' such a function runs, as before the law."""
    s, other = _solver(mode), _solver('constant')
    rhs, jac = _factory_rhs(other, None)[:2]
    s.set_jax_cvode_factory(lambda *_: (lambda *args: rhs(*args), jac))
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
    those of the runs with the smallest and the largest viscosity that the law gives at the nodes
    of the column; 100 Pa s ends outside of this range."""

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
