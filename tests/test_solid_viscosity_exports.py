"""Solid viscosity exports: the melt-free, unyielded solid viscosity at both node sets.

``SolverOutput.visc_solid_stag`` and ``visc_solid_b`` give the solid phase viscosity with
rheology off and the unyielded diffusion-creep viscosity with it on. The solver blends this
value with the melt viscosity at the staggered nodes; at the basic nodes with rheology on
it blends the yield-limited ``eta_eff`` instead. A consumer that needs the viscosity of the
solid matrix of a mush, such as the melt-trapping schemes of PROTEUS, reads it from here
rather than from the bulk value, which the melt lowers.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from aragog.rheology import SolidRheologyParams
from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import EOS_DIR, entropy_eos_copy, needs_eos
from tests.test_entropy_solver_const_properties_smoke import _build_const_properties_parameters
from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters, _pick_mushy_S

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


@pytest.fixture(scope='module')
def shared_eos():
    return entropy_eos_copy(EOS_DIR)


def _solve(eos, rheology: bool, closure: str = 'lid') -> EntropySolver:
    """One short solve of a mush, with the Arrhenius solid rheology on or off."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=16, end_time=1.0)
    if rheology:
        rheo = SolidRheologyParams(enabled=True, stress_closure_mode=closure)
        p.phase_solid = dataclasses.replace(p.phase_solid, rheology=rheo)
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(_pick_mushy_S(eos))
    s.solve()
    return s


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['constant', 'arrhenius'])
def test_bulk_viscosity_blends_the_exported_solid_viscosity_with_the_melt(shared_eos, rheology):
    """``log10 visc_stag = w log10 visc_solid_stag + (1 - w) log10 eta_melt`` at every node,
    with ``w`` the solver's solid weight. In this mush the bulk value lies more than ten
    orders below the solid one, so an export of the bulk value instead fails."""
    s = _solve(shared_eos, rheology)
    out = s.get_state()
    w = np.asarray(s.state.phase_staggered.visc_solid_weight()).ravel()
    eta_melt = s.parameters.phase_liquid.viscosity
    expected = w * np.log10(out.visc_solid_stag) + (1.0 - w) * np.log10(eta_melt)

    np.testing.assert_allclose(np.log10(out.visc_stag), expected, rtol=0.0, atol=1e-12)
    assert np.all(w < 1.0)
    assert np.max(out.visc_stag / out.visc_solid_stag) < 1e-10


@needs_eos
def test_without_rheology_the_solid_viscosity_is_the_phase_value(shared_eos):
    """With rheology off both exports hold the solid phase viscosity, 1e21 Pa s here, at
    every node of their own node set."""
    s = _solve(shared_eos, rheology=False)
    out = s.get_state()
    eta = s.parameters.phase_solid.viscosity

    assert eta == pytest.approx(1e21, rel=0.0)
    np.testing.assert_array_equal(out.visc_solid_stag, np.full(out.T_stag.shape, eta))
    np.testing.assert_array_equal(out.visc_solid_b, np.full(out.r_basic.shape, eta))


@needs_eos
@pytest.mark.physics_invariant
def test_with_rheology_the_exports_are_the_creep_viscosity_of_the_final_state(shared_eos):
    """With rheology on the exports are the creep viscosity of the returned state, not of
    the last right-hand-side call; they vary with temperature and pressure by orders of
    magnitude and stay within ``(0, 10**viscosity_max_log10]``."""
    s = _solve(shared_eos, rheology=True)
    t, y = s._solution.t[-1], s._solution.y[:, -1]
    s._dSdt_single(t, 1.01 * y)  # leave the cached state away from the final one
    stale = np.array(s.state.phase_staggered.eta_diff(), dtype=float).ravel()
    out = s.get_state()
    s._dSdt_single(t, y)

    np.testing.assert_array_equal(
        out.visc_solid_stag, np.ravel(s.state.phase_staggered.eta_diff())
    )
    np.testing.assert_array_equal(out.visc_solid_b, np.ravel(s.state.phase_basic.eta_diff()))
    assert np.max(np.abs(np.log10(stale / out.visc_solid_stag))) > 1e-3
    cap = 10.0**s.parameters.phase_solid.rheology.viscosity_max_log10
    assert np.all((out.visc_solid_b > 0.0) & (out.visc_solid_b <= cap))
    assert np.ptp(np.log10(out.visc_solid_b)) > 1.0


@needs_eos
@pytest.mark.physics_invariant
def test_local_closure_exports_the_unyielded_viscosity_at_the_basic_nodes(shared_eos):
    """With ``stress_closure_mode = 'local'`` the solver blends the yield-limited ``eta_eff``
    at the basic nodes; ``visc_solid_b`` stays the unyielded ``eta_diff``, orders above it
    where yielding acts, and is not the input of the basic-node blend there."""
    s = _solve(shared_eos, rheology=True, closure='local')
    out = s.get_state()
    ph = s.state.phase_basic
    eta_eff = np.ravel(s.state._eta_eff_basic)

    assert np.sum(np.log10(out.visc_solid_b / eta_eff) > 1.0) >= 1
    np.testing.assert_array_equal(out.visc_solid_b, np.ravel(ph.eta_diff()))
    bulk = np.log10(np.ravel(ph.viscosity()))
    np.testing.assert_allclose(
        bulk, np.log10(ph.blend_viscosity_with_solid(eta_eff)), atol=1e-12
    )
    assert (
        np.max(np.abs(bulk - np.log10(ph.blend_viscosity_with_solid(out.visc_solid_b)))) > 1.0
    )


def test_const_properties_exports_the_solid_viscosity_at_every_node():
    """Without tables (constant properties) both exports hold the solid phase viscosity,
    sized by node set and copied out of the evaluator's cache."""
    p = _build_const_properties_parameters(n_nodes=12, end_time=1.0)
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    s.set_initial_entropy(3000.0)
    s.solve()
    out = s.get_state()
    eta = p.phase_solid.viscosity

    np.testing.assert_array_equal(out.visc_solid_b, np.full(out.r_basic.shape, eta))
    np.testing.assert_array_equal(out.visc_solid_stag, np.full(out.T_stag.shape, eta))
    assert not np.shares_memory(out.visc_solid_b, s.state.phase_basic.eta_diff())
    assert not np.shares_memory(out.visc_solid_stag, s.state.phase_staggered.eta_diff())
