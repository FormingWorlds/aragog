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

# A transition away from the builder's 0.4 and 0.15, so a test that reads it back
# from the parameters cannot pass on the default values.
PHI_RHEO, WIDTH_RHEO = 0.3, 0.1
FRAC = {'below': 0.5 * PHI_RHEO, 'above': 0.5 * (PHI_RHEO + 1.0), 'molten': 1.05}


@pytest.fixture(scope='module')
def shared_eos():
    return entropy_eos_copy(EOS_DIR)


def _solve(eos, rheology: bool, S0=None, closure: str = 'lid', transition=None, **rheo):
    """A short solve: with the EOS tables, of a mush unless ``S0`` (a callable of the
    staggered-node pressures) is given; without them (``eos`` None) with constant
    properties from 3000 J/kg/K, ignoring ``S0``. ``transition`` sets the melt fraction and
    the width of the rheological transition, ``rheo`` further parameters of the rheology."""
    if rheo and not rheology:
        raise ValueError(f'rheology parameters {sorted(rheo)} need rheology=True')
    if eos is None:
        p, S0 = _build_const_properties_parameters(n_nodes=12, end_time=1.0), 3000.0
    else:
        p = _build_mushy_parameters(solver_method='cvode', n_nodes=16, end_time=1.0)
    if transition is not None:
        p.phase_mixed = dataclasses.replace(
            p.phase_mixed,
            rheological_transition_melt_fraction=transition[0],
            rheological_transition_width=transition[1],
        )
    if rheology:
        rh = SolidRheologyParams(enabled=True, stress_closure_mode=closure, **rheo)
        p.phase_solid = dataclasses.replace(p.phase_solid, rheology=rh)
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    if S0 is None:
        S0 = _pick_mushy_S(eos)
    elif callable(S0):
        S0 = S0(np.ravel(s.state.phase_staggered.pressure))
    s.set_initial_entropy(S0)
    s.solve()
    return s


def _lever(eos, P, S):
    """Melt fraction of entropy ``S`` at pressures ``P`` by the lever rule in entropy."""
    S_sol, S_liq = np.ravel(eos.solidus_entropy(P)), np.ravel(eos.liquidus_entropy(P))
    return np.clip((S - S_sol) / (S_liq - S_sol), 0.0, 1.0)


def _entropy_for(eos, region):
    """Initial entropy of ``region`` from the solidus and liquidus entropies at the node
    pressures ``P``: half the lowest solidus entropy, the mush below or above ``PHI_RHEO``
    at the deepest node, or just above the liquidus at the fifth-shallowest node."""

    def at(P):
        S_sol, S_liq = np.ravel(eos.solidus_entropy(P)), np.ravel(eos.liquidus_entropy(P))
        if region == 'solid':
            return 0.5 * S_sol.min()
        i = np.argsort(P)[4] if region == 'molten' else np.argmax(P)
        return S_sol[i] + FRAC[region] * (S_liq[i] - S_sol[i])

    return at


def _band(region, phi):
    """Nodes of ``region``: melt fraction exactly 0 or 1 for a solid or a molten node, in
    the mush below or above ``PHI_RHEO`` with a margin of 0.05."""
    return {
        'solid': phi == 0.0,
        'below': (phi > 0.05) & (phi < PHI_RHEO - 0.05),
        'above': (phi > PHI_RHEO + 0.05) & (phi < 0.95),
        'molten': phi == 1.0,
    }[region]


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
@pytest.mark.parametrize('region', ['solid', 'below', 'above', 'molten'])
def test_melt_weight_of_the_blend_follows_the_configured_transition(
    shared_eos, region, rheology
):
    """The melt weight of the blend is ``0.5 [1 + tanh((phi - phi_rheo) / width)]`` with the
    configured transition in the mush, 0 at a solid and 1 at a molten node, and the
    ``smth`` blend of the two near the phase boundaries. At a solid or a molten node the
    export is the solid value, and at a molten node it lies more than ten orders above
    the mixture viscosity, which is the melt value there."""
    entropy = _entropy_for(shared_eos, region)
    s = _solve(shared_eos, rheology, S0=entropy, transition=(PHI_RHEO, WIDTH_RHEO))
    out = s.get_state()
    ps = s.state.phase_staggered
    pm = s.parameters.phase_mixed
    phi_rheo, width = pm.rheological_transition_melt_fraction, pm.rheological_transition_width
    assert (phi_rheo, width) == (PHI_RHEO, WIDTH_RHEO)
    P = np.ravel(ps.pressure)
    pre = _band(region, _lever(shared_eos, P, entropy(P)))
    assert np.sum(pre) >= 2

    melt_w = 1.0 - np.ravel(ps.visc_solid_weight())
    smth, phi = np.ravel(ps._smth_val), out.phi_stag
    thresh = s.parameters.phase_solid.rheology.phi_visc_single if rheology else 0.5
    tw = 0.5 * (1.0 + np.tanh((phi - phi_rheo) / width))
    np.testing.assert_allclose(
        melt_w, smth * tw + (1.0 - smth) * (phi > thresh), rtol=0.0, atol=1e-12
    )
    log_melt = np.log10(s.parameters.phase_liquid.viscosity)
    np.testing.assert_allclose(
        np.log10(out.visc_stag),
        (1.0 - melt_w) * np.log10(out.visc_solid_stag) + melt_w * log_melt,
        rtol=0.0,
        atol=1e-12,
    )

    single = region in ('solid', 'molten')
    sel = _band(region, phi) & ((smth < 1e-9) if single else (smth > 1.0 - 1e-9))
    assert np.sum(sel & pre) >= 2
    solid = s.parameters.phase_solid.viscosity if not rheology else np.ravel(ps.eta_diff())
    np.testing.assert_array_equal(out.visc_solid_stag, np.broadcast_to(solid, phi.shape))
    if region == 'molten':
        eta_melt = s.parameters.phase_liquid.viscosity
        np.testing.assert_allclose(np.log10(out.visc_stag[sel] / eta_melt), 0.0, atol=1e-9)
        assert np.all(out.visc_solid_stag[sel] / out.visc_stag[sel] > 1e10)
    elif region == 'solid':
        np.testing.assert_allclose(
            np.log10(out.visc_stag[sel] / out.visc_solid_stag[sel]), 0.0, atol=1e-9
        )


@needs_eos
@pytest.mark.parametrize(
    'rheology, solid_w',
    [(True, [1.0, 1.0, 1.0, 0.0]), (False, [1.0, 0.0, 0.0, 0.0])],
    ids=['phi_visc_single_0.7', 'without_rheology_0.5'],
)
def test_single_phase_step_of_the_blend_is_at_phi_visc_single(shared_eos, rheology, solid_w):
    """Outside the mush (``smth`` 0) the weight and the blended viscosity step from the
    solid to the melt value above ``phi_visc_single`` of the rheology, here 0.7, or above
    0.5 when the rheology is disabled, whatever its ``phi_visc_single``."""
    s = _solve(shared_eos, rheology, **({'phi_visc_single': 0.7} if rheology else {}))
    ps = s.state.phase_staggered
    if not rheology:
        ps._rheology = SolidRheologyParams(enabled=False, phi_visc_single=0.7)
    assert (ps._rheology.enabled, ps._rheology.phi_visc_single) == (rheology, 0.7)
    ps._melt_fraction = np.array([0.45, 0.6, 0.7, 0.75])
    ps._smth_val = np.zeros(4)
    log_melt = np.log10(s.parameters.phase_liquid.viscosity)

    np.testing.assert_array_equal(ps.visc_solid_weight(), solid_w)
    np.testing.assert_allclose(
        np.log10(ps.blend_viscosity_with_solid(np.full(4, 1e21))),
        np.where(np.array(solid_w) == 1.0, 21.0, log_melt),
        rtol=0.0,
        atol=1e-12,
    )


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
def test_lid_closure_without_a_lid_blends_the_export_at_the_basic_nodes(shared_eos):
    """With the ``'lid'`` closure and no lid in this mush (lid weight 0 at every node, no
    driving stress), the yield-limited ``eta_eff`` at the basic nodes is ``visc_solid_b``."""
    s = _solve(shared_eos, rheology=True, closure='lid')
    out = s.get_state()
    lid = s.state.lid_state

    np.testing.assert_array_equal(np.ravel(lid['w_lid']), 0.0)
    assert np.all(np.ravel(lid['tau_d_lid']) <= 0.0)
    np.testing.assert_allclose(np.ravel(s.state.eta_eff_basic), out.visc_solid_b, rtol=1e-12)


def test_const_properties_exports_the_solid_viscosity_at_every_node():
    """Without tables (constant properties) both exports hold the solid phase viscosity,
    sized by node set and copied out of the evaluator's cache; the melt fraction is 1 and
    ``visc_stag`` is the constant ``10**const_log10visc``, not a blend of the export."""
    s = _solve(None, rheology=False)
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
    out = _solve(None, rheology=True).get_state()
    np.testing.assert_array_equal(out.phi_stag, 0.0)
    np.testing.assert_allclose(out.visc_stag, out.visc_solid_stag, rtol=1e-13, atol=0.0)
