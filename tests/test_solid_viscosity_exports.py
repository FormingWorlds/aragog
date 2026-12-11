"""Solid viscosity exports: ``visc_solid_stag`` and ``visc_solid_b`` hold the melt-free,
unyielded solid viscosity (the solid phase value with rheology off, ``eta_diff`` with it on),
for consumers such as the PROTEUS melt-trapping schemes that need the solid matrix value."""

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


def _run(p, eos, S0: float, rheology: bool, closure: str = 'lid') -> EntropySolver:
    """One short solve, with the Arrhenius solid rheology on or off."""
    if rheology:
        rheo = SolidRheologyParams(enabled=True, stress_closure_mode=closure)
        p.phase_solid = dataclasses.replace(p.phase_solid, rheology=rheo)
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(S0)
    s.solve()
    return s


def _solve(eos, rheology: bool, closure: str = 'lid', S0: float | None = None) -> EntropySolver:
    """A short solve with the EOS tables, of a mush unless ``S0`` is given."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=16, end_time=1.0)
    return _run(p, eos, _pick_mushy_S(eos) if S0 is None else S0, rheology, closure)


def _solve_const(rheology: bool) -> EntropySolver:
    """A short solve with constant properties."""
    return _run(
        _build_const_properties_parameters(n_nodes=12, end_time=1.0), None, 3000.0, rheology
    )


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['constant', 'arrhenius'])
def test_mixture_viscosity_blends_the_exported_solid_viscosity_with_the_melt(
    shared_eos, rheology
):
    """``log10 visc_stag = solid_w log10 visc_solid_stag + (1 - solid_w) log10 eta_melt`` at
    every node, with ``solid_w`` the solver's solid weight. The mixture viscosity lies more
    than ten orders below the solid one here."""
    s = _solve(shared_eos, rheology)
    out = s.get_state()
    solid_w = np.asarray(s.state.phase_staggered.visc_solid_weight()).ravel()
    eta_melt = s.parameters.phase_liquid.viscosity
    expected = solid_w * np.log10(out.visc_solid_stag) + (1.0 - solid_w) * np.log10(eta_melt)

    np.testing.assert_allclose(np.log10(out.visc_stag), expected, rtol=0.0, atol=1e-12)
    assert np.all(solid_w < 1.0)
    assert np.max(out.visc_stag / out.visc_solid_stag) < 1e-10


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['constant', 'arrhenius'])
@pytest.mark.parametrize(
    ('S0', 'region'),
    [(300.0, 'solid'), (2500.0, 'below'), (None, 'above'), (9000.0, 'molten')],
    ids=['solid', 'mush-below-rheo', 'mush-above-rheo', 'molten'],
)
def test_melt_weight_of_the_blend_follows_the_configured_transition(
    shared_eos, S0, region, rheology
):
    """The melt weight of the blend is ``0.5 [1 + tanh((phi - phi_rheo) / width)]`` with the
    configured transition in the mush, 0 at a solid and 1 at a molten node, and the
    ``smth`` blend of the two near the phase boundaries; the mixture viscosity is then the
    solid or the melt value, and the exports stay finite."""
    s = _solve(shared_eos, rheology=rheology, S0=S0)
    out = s.get_state()
    ps = s.state.phase_staggered
    melt_w = 1.0 - np.ravel(ps.visc_solid_weight())
    smth, phi = np.ravel(ps._smth_val), out.phi_stag
    pm = s.parameters.phase_mixed
    rh = s.parameters.phase_solid.rheology
    thresh = rh.phi_visc_single if rheology else 0.5
    assert (pm.rheological_transition_melt_fraction, pm.rheological_transition_width) == (
        0.4,
        0.15,
    )
    tw = 0.5 * (1.0 + np.tanh((phi - 0.4) / 0.15))
    expected = smth * tw + (1.0 - smth) * (phi > thresh)

    np.testing.assert_allclose(melt_w, expected, rtol=0.0, atol=1e-12)
    assert np.all(np.isfinite(out.visc_solid_stag) & (out.visc_solid_stag > 0.0))
    mush, single = smth > 1.0 - 1e-9, smth < 1e-9
    sel = {'solid': single & (phi == 0.0), 'molten': single & (phi == 1.0)}.get(region, mush)
    assert np.sum(sel) >= 1
    if region == 'molten':
        eta_melt = s.parameters.phase_liquid.viscosity
        np.testing.assert_allclose(np.log10(out.visc_stag[sel] / eta_melt), 0.0, atol=1e-9)
    elif region == 'solid':
        np.testing.assert_allclose(
            np.log10(out.visc_stag[sel] / out.visc_solid_stag[sel]), 0.0, atol=1e-9
        )
    else:
        assert np.all((phi[sel] > 0.4) == (region == 'above'))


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
    eta_eff = np.ravel(s.state.eta_eff_basic)
    bulk = np.log10(np.ravel(ph.viscosity()))
    from_eff = np.log10(ph.blend_viscosity_with_solid(eta_eff))
    from_export = np.log10(ph.blend_viscosity_with_solid(out.visc_solid_b))

    assert np.sum(np.log10(out.visc_solid_b / eta_eff) > 5.0) >= 10
    np.testing.assert_array_equal(out.visc_solid_b, np.ravel(ph.eta_diff()))
    np.testing.assert_allclose(bulk, from_eff, atol=1e-12)
    assert np.max(np.abs(bulk - from_export)) > 1.0


@needs_eos
@pytest.mark.physics_invariant
def test_lid_closure_blends_the_export_where_no_yielding_acts(shared_eos):
    """With the default ``'lid'`` closure the lid does not yield in this mush, so the
    yield-limited ``eta_eff`` at the basic nodes equals ``visc_solid_b``."""
    s = _solve(shared_eos, rheology=True, closure='lid')
    out = s.get_state()
    np.testing.assert_array_equal(np.ravel(s.state.eta_eff_basic), out.visc_solid_b)


def test_const_properties_exports_the_solid_viscosity_at_every_node():
    """Without tables (constant properties) both exports hold the solid phase viscosity,
    sized by node set and copied out of the evaluator's cache; the melt fraction is 1 and
    ``visc_stag`` is the constant ``10**const_log10visc``, not a blend of the export."""
    s = _solve_const(rheology=False)
    out = s.get_state()
    eta = s.parameters.phase_solid.viscosity

    np.testing.assert_array_equal(out.visc_solid_b, np.full(out.r_basic.shape, eta))
    np.testing.assert_array_equal(out.visc_solid_stag, np.full(out.T_stag.shape, eta))
    assert not np.shares_memory(out.visc_solid_b, s.state.phase_basic.eta_diff())
    assert not np.shares_memory(out.visc_solid_stag, s.state.phase_staggered.eta_diff())
    np.testing.assert_array_equal(out.phi_stag, 1.0)
    np.testing.assert_array_equal(out.visc_stag, 10.0**s.parameters.phase_mixed.const_log10visc)


def test_const_properties_with_rheology_the_mixture_viscosity_is_the_export():
    """With rheology on and no tables the melt fraction is 0, so ``visc_stag`` equals
    ``visc_solid_stag`` to round-off."""
    out = _solve_const(rheology=True).get_state()
    np.testing.assert_array_equal(out.phi_stag, 0.0)
    np.testing.assert_allclose(out.visc_stag, out.visc_solid_stag, rtol=1e-13, atol=0.0)
