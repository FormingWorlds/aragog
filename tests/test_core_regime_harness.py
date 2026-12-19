"""Freezing regimes of the core budget: regime path and first refused state of each case.

The cases in ``tests/reference/core_regime_cases.json`` cover each regime the regime flag
names on the Gaussian test core (bottom-up, top-down, snow with up to 3 interfaces, a path
through snow, top-down and snow again, bottom-up then snow, a snow band 0.08 K wide, an alloy
past its eutectic, the freeze-out of an enriched alloy, the outer-core mass bound of a depressed
iron curve, a quadratic curve whose depression fields the guard ignores) and the cores of
Zalmoxis solves of 0.5, 1, 3 and 5 Earth masses with the PALEOS v2.0.0 unified iron and
MgSiO3 tables, fitted as PROTEUS fits them (``fit_gaussian_core_profiles`` with the PROTEUS
default core fields) at 3 thermal expansivities. Each case scans T_cmb from above its first
solid to below complete freezing and calls ``refuse_unmodelled_regime`` on each state alone, as
the solver does on each accepted step.

``test_regime_path_and_first_refusal`` compares the regime path, first solid, first refused
state and refusal kind with the pins of the case file. The pins are snapshots of the code as it
is, written by ``tools/verification/core_regime_sweep.py --write-pins``, not independent
references: they detect a change, and a change of the physics updates them.
``test_every_state_is_accepted`` states the aim of the regime work for the 20 cases of
``EXPECTED_REFUSAL``, every state of the scan accepted with its latent heat balanced; it fails,
strictly expected, with the refusal message of the case's kind; the canaries
``test_in_place_reference_*`` and ``test_gravitational_reference_on_accepted_states`` check its
references on states the guard accepts.
``test_latent_heat_of_bottom_up_states`` checks the latent term of the bottom-up states of the
pure iron and quadratic cases against a radial grid.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import constants
from scipy.optimize import brentq

from aragog.core import (
    AlloyLiquidus,
    CoreEnergyBudget,
    GaussianCoreProfiles,
    IronMeltingCurve,
    build_core_module_budget,
    fit_gaussian_core_profiles,
)
from aragog.core.alloy import node_pressures
from aragog.core.budget import OUTER_SUM_MAX
from aragog.core.regime import _N_GRID, M_OC_FRACTION_MIN, refuse_unmodelled_regime, regime_name

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

_DATA = json.loads((Path(__file__).parent / 'reference' / 'core_regime_cases.json').read_text())
SETUP, CASES = _DATA['setup'], _DATA['cases']
REFUSAL_TEXT = {
    'regime': 'core_module: the core crystallizes ',
    'outer_core': 'core_module: the outer core holds ',
    'outer_sum': 'core_module: the outer-core light-element mass fractions sum to ',
    'freeze_out': 'core_module: the enriched core reaches its freeze-out temperature ',
}
IRON_CURVES = ('iron', 'quadratic')


def _budget(case, **options):
    """Budget of a case; each field of the case that its profiles, melting curve or budget holds
    (thermal expansivity, latent heat, light-element fractions, partition coefficients and the
    others) must equal the case's value."""
    if 'core' in case:
        core = SETUP['zalmoxis_cores'][case['core']]
        fields = SETUP['proteus_core_fields']
        fit = fit_gaussian_core_profiles(**core, alpha=case['alpha'], c_p=fields['c_p'])
        params = {
            **fields,
            'alpha': case['alpha'],
            'rho_cen': float(fit.rho_cen),
            'length_scale': float(fit.length_scale),
        }
    else:
        params, core = case['params'], SETUP['gaussian_core']
    budget = build_core_module_budget(
        dict(params, **options), r_cmb=core['r_cmb'], p_cmb_fallback=core['p_cmb']
    )
    curve = budget.melting_curve
    built = {**vars(budget.profiles), **vars(curve), **vars(budget)}
    built.update({f'w_{el}': w for el, w in getattr(curve, 'composition', {}).items()})
    for key in params.keys() & built.keys() - {'melting_curve'}:
        assert built[key] == params[key], (key, built[key], params[key])
    return budget


def _scan(budget):
    """CMB temperatures [K] of the scan, hottest first. A fixed grid runs from 15 % plus 50 K above
    the hottest of onset, complete freezing and the temperatures at which a node of the regime
    grid changes phase, to 150 K below the coldest; the midpoints between those node temperatures
    are added, so that each regime band of a budget without enrichment holds a state. An enriched
    budget's band set by the liquid above its boundary can be narrower than the grid step and
    missed."""
    r = jnp.linspace(0.0, budget.profiles.r_cmb, _N_GRID)
    nodes = np.unique(np.asarray(-budget.superheat(r, 0.0) / budget.profiles.adiabat(r, 1.0)))
    ends = [nodes[0], nodes[-1], float(budget.t_onset), float(budget.t_freeze)]
    grid = np.linspace(1.15 * max(ends) + 50.0, min(ends) - 150.0, SETUP['scan_points'])
    return np.unique(np.concatenate([grid, 0.5 * (nodes[1:] + nodes[:-1])]))[::-1]


def _path(budget, temps):
    """Regime sequence of the scan and its first solid state [K], None when no state is solid."""
    codes = np.asarray(budget.regime_batch(temps))
    path = [regime_name(int(c)) for i, c in enumerate(codes) if i == 0 or c != codes[i - 1]]
    solid = np.flatnonzero(codes != 0)
    return path, float(temps[solid[0]]) if solid.size else None


def _refusal(budget, t):
    """Refusal message of the guard at CMB temperature ``t`` [K], None for an accepted state; a
    ValueError that starts with none of ``REFUSAL_TEXT`` propagates."""
    try:
        refuse_unmodelled_regime(budget, float(t))
    except ValueError as err:
        if not str(err).startswith(tuple(REFUSAL_TEXT.values())):
            raise
        return str(err)
    return None


def _first_refusal(budget, temps, tol=1e-3):
    """First refused state of the scan [K], bisected to ``tol`` [K] against the accepted state
    before it, and every refusal message met on the way, the one of that state last."""
    for i, t in enumerate(temps):
        if (message := _refusal(budget, t)) is not None:
            break
    else:
        return None, []
    seen = [message]
    if i == 0:
        return float(t), seen
    hi, lo = float(temps[i - 1]), float(t)
    while hi - lo > tol:
        mid = 0.5 * (hi + lo)
        if (m := _refusal(budget, mid)) is None:
            hi = mid
        else:
            lo = mid
            seen.append(m)
    return lo, seen


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', CASES, ids=[c['id'] for c in CASES])
def test_regime_path_and_first_refusal(case):
    """Each case walks its pinned regime sequence and is refused first where pinned.

    The regime sequence comes from ``regime_batch`` on the scan; the sampled first solid and the
    first refused state (bisected to 1 mK) are compared to 10 mK (the pins hold 2 decimals).
    The bisected refusal of a case of ``EXPECTED_REFUSAL`` is of its kind. A case pinned without
    refusal is accepted at every state of the scan.
    """
    budget = _budget(case)
    temps = _scan(budget)
    path, first = _path(budget, temps)
    assert path == case['path']
    assert first == pytest.approx(case['first_solid'], abs=0.01)
    stop, seen = _first_refusal(budget, temps)
    if case['stop'] is None:
        assert stop is None, seen
    else:
        assert stop == pytest.approx(case['stop'], abs=0.01)
        assert seen[-1].startswith(KIND_TEXT[EXPECTED_REFUSAL[case['id']]]), seen[-1]


# The cases refused today and the kind of their first refusal, fixed here, not from the pins.
EXPECTED_REFUSAL = {
    'fe_a200': 'snow',
    'fe_a14641_snow_band': 'snow',
    'top_down_c075_o40_a200': 'snow',
    'snow_s175_c10_o24_a100': 'snow',
    'bottom_up_then_snow_c10_o40_a100': 'snow',
    'zones_s15_c10_o53_a100': 'snow',
    'eutectic_s30_c10_o24_a080': 'snow',
    'zalmoxis_1me_a2e-05': 'snow',
    'zalmoxis_3me_a1e-05': 'snow',
    'zalmoxis_3me_a1.35e-05': 'snow',
    'zalmoxis_5me_a1e-05': 'snow',
    'quadratic_interior_max_p40': 'snow',
    'zalmoxis_3me_a2e-05': 'top_down',
    'zalmoxis_5me_a1.35e-05': 'top_down',
    'zalmoxis_5me_a2e-05': 'top_down',
    'quadratic_interior_min_a135': 'top_down',
    'enriched_o10_si40_h02_a135': 'freeze_out',
    'freeze_out_s17_o08_c02_a080': 'freeze_out',
    'fe_depressed_a135': 'outer_core',
    'fe_grav_a135': 'outer_core',
}
KIND_TEXT = {
    'snow': REFUSAL_TEXT['regime'] + 'snow at T_core',
    'top_down': REFUSAL_TEXT['regime'] + 'top_down at T_core',
    'freeze_out': REFUSAL_TEXT['freeze_out'],
    'outer_core': REFUSAL_TEXT['outer_core'],
}
KIND_NEEDS = {
    'snow': 'latent heat of solid shells above liquid',
    'top_down': 'latent heat of a solid layer grown down from the CMB',
    'freeze_out': 'latent heat of the liquid left at freeze-out',
    'outer_core': 'light-element enrichment of the outer core of an iron curve',
}
BY_ID = {c['id']: c for c in CASES}


class _Refused(Exception):
    """The guard refused a state with the message of the case's expected kind."""


def test_another_guard_error_is_not_a_refusal(monkeypatch):
    """A ValueError of the guard that is none of its refusals propagates out of ``_refusal``."""

    def guard(budget, t):
        raise ValueError(f'core_module: a new bound at T_core = {t:.1f} K')

    monkeypatch.setitem(globals(), 'refuse_unmodelled_regime', guard)
    with pytest.raises(ValueError, match='a new bound'):
        _refusal(None, 4000.0)


def test_refused_cases_match_the_pins():
    """The cases pinned with a refusal are those of ``EXPECTED_REFUSAL``, each of its kind; case
    ids are unique, and the constant latent heat case carries its value of 7e5 J/kg."""
    assert len(BY_ID) == len(CASES)
    assert _latent_heat(BY_ID['fe_latent_const_a135']) == 7.0e5
    pinned = {c['id']: c['refusal'] for c in CASES if c['stop'] is not None}
    assert set(pinned) == set(EXPECTED_REFUSAL)
    for cid, kind in EXPECTED_REFUSAL.items():
        assert pinned[cid] == ('regime' if kind in ('snow', 'top_down') else kind)


@pytest.mark.physics_invariant
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    'cid',
    [
        pytest.param(
            cid,
            marks=pytest.mark.xfail(
                strict=True, raises=_Refused, reason=f'needs the {KIND_NEEDS[k]}'
            ),
        )
        for cid, k in EXPECTED_REFUSAL.items()
    ],
)
def test_every_state_is_accepted(cid):
    """Every state of the scan is accepted, and the latent heat (and light elements) balance.

    Expected to fail, with the refusal message of the case's kind, in each case refused today; an
    unrelated error fails the test. Once every state is accepted, the latent capacity of every
    state with solid must equal an in-place freezing reference (``_assert_in_place_latent``); for
    an outer-core case the gravitational capacity must follow the enriched outer core
    (``_assert_gravitational_energy``) and the outer core must hold the light elements the inner
    core rejected (``_assert_light_element_balance``), so that removing the refusal alone does
    not pass. For an alloy the gravitational capacity is the budget's own (its bottom-up form is
    checked in ``test_core_alloy_enrichment``); the outer-sum refusal is no kind of its own here,
    as its states lie past the composition floor that the reference leaves out.
    """
    case, kind = BY_ID[cid], EXPECTED_REFUSAL[cid]
    budget = _budget(case)
    temps = _scan(budget)
    try:
        for t in temps:
            refuse_unmodelled_regime(budget, float(t))
    except ValueError as err:
        assert str(err).startswith(KIND_TEXT[kind]), str(err)
        raise _Refused(str(err)) from err
    assert np.all(np.isfinite(np.asarray(budget.capacity_batch(temps))))
    _assert_in_place_latent(budget, temps, _latent_heat(case), kind=kind)
    if kind == 'outer_core':
        if budget.alpha_c * budget.c_light > 0.0:
            _assert_gravitational_energy(budget, temps)
        _assert_light_element_balance(budget, temps)


def _cells(budget, n, edges=()):
    """Edges [m] of ``n`` radial cells of the core, with the radii ``edges`` inside it added,
    and the mass [kg] of each cell."""
    p = budget.profiles
    edges = np.asarray(edges, dtype=float)
    inner = edges[(edges > 0.0) & (edges < float(p.r_cmb))]
    r = np.union1d(np.linspace(0.0, float(p.r_cmb), n + 1), inner)
    rm = 0.5 * (r[1:] + r[:-1])
    return r, 4.0 * np.pi * rm**2 * np.asarray(p.density(rm)) * np.diff(r)


def _radial(budget, n, latent_heat):
    """Radial grid of ``n`` cells: adiabat factor and melting point [K] at the nodes, and the
    latent heat [J] of each cell, the case's prescribed ``latent_heat`` per kg or else its own
    melting point times ``ds_fusion``."""
    r, dm = _cells(budget, n)
    g = np.asarray(budget.profiles.adiabat(r, 1.0))
    t_m = np.asarray(budget.melting_curve.t_melt(budget.profiles.pressure(r)))
    heat = latent_heat
    if heat is None:
        heat = 0.5 * (t_m[1:] + t_m[:-1]) * budget.ds_fusion
    return g, t_m, heat * dm


def _latent_heat(case):
    """Latent heat per kg [J/kg] that the case prescribes, None for ``T * ds_fusion``."""
    return case.get('params', {}).get('latent_heat')


def _solid(t, g, t_m):
    """Solid fraction of each cell at CMB temperature ``t`` [K], superheat linear in a cell."""
    return _solid_of(t * g - t_m)


def _solid_of(s, xp=np):
    """Solid fraction of each cell from the superheat ``s`` [K] at the nodes, linear in cells."""
    a, b = s[:-1], s[1:]
    mixed = (a < 0) != (b < 0)
    cut = xp.where(mixed, a / xp.where(mixed, a - b, 1.0), 0.0)
    return xp.where(mixed, xp.where(a < 0, cut, 1.0 - cut), (a < 0).astype(float))


def _enriched_liquidus(budget):
    """Liquidus [K] at pressure [Pa] of the liquid that a solid mass M_s [kg] leaves, and the
    solid mass [kg] where its light elements reach ``OUTER_SUM_MAX`` (inf where they do not
    before the last 1e-15 of the core), for a core whose outer core
    enriches: an alloy at c_i = c_i,0 (M_c / M_oc)^(1 - D_i) from its bulk composition and
    partition coefficients; an iron curve with a depression at x0 M_c / M_oc (D = 0, the mole
    fraction taken as a mass fraction), its limit also below 1 / depression. None, None for a
    curve that does not enrich."""
    curve = budget.melting_curve
    m_core = float(budget.profiles.enclosed_mass(budget.profiles.r_cmb))
    if isinstance(curve, AlloyLiquidus):
        bulk, part = curve.composition, budget.partition

        def comp(m):
            return {el: bulk[el] * (1.0 - m / m_core) ** (part[el] - 1.0) for el in bulk}

        top, m_floor = m_core * (1.0 - 1e-15), np.inf
        if sum(comp(top).values()) > OUTER_SUM_MAX:
            m_floor = brentq(lambda m: sum(comp(m).values()) - OUTER_SUM_MAX, 0.0, top)
        return (lambda pres, m: curve.t_melt(pres, comp(m))), m_floor
    if isinstance(curve, IronMeltingCurve) and curve.light_element_fraction * curve.depression:
        x0, dep = curve.light_element_fraction, curve.depression
        return (
            lambda pres, m: curve.t_melt_pure(pres) * (1.0 - dep * x0 * m_core / (m_core - m))
        ), m_core * (1.0 - x0 * max(1.0 / OUTER_SUM_MAX, dep))
    return None, None


def _liquidus_nodes(budget):
    """Radii [m] where an alloy liquidus steps its slope: its node pressures, and where the outer
    core reaches the eutectic at the boundary; none for another curve."""
    curve = budget.melting_curve
    if not isinstance(curve, AlloyLiquidus):
        return np.empty(0)
    nodes = budget._radii_at(node_pressures(curve.composition))
    return np.r_[nodes, np.asarray(budget._eutectic_radii())]


def _enriched_solid(liquidus, m_floor, g, pres, dm, temps):
    """Solid fraction [state, cell] for in-place freezing of an enriching core at the CMB
    temperatures ``temps`` [K], all taken in one history from hot to cold: a cell is solid below
    ``liquidus(pres, M_s)``, with M_s the root of M_solid(M_s) = M_s below ``m_floor`` and the core
    mass by 40
    halvings, and stays solid, as it keeps the composition it froze with. ``g`` (adiabat factor)
    and ``pres`` [Pa] are at the cell edges. Independent of the boundary search of the budget."""
    top = min(m_floor, float(np.sum(dm)))
    g, pres, dm = jnp.asarray(g), jnp.asarray(pres), jnp.asarray(dm)

    def step(kept, t):
        def solid(m):
            return jnp.maximum(kept, _solid_of(t * g - liquidus(pres, m), jnp))

        def halve(_, bracket):
            lo, hi = bracket
            mid = 0.5 * (lo + hi)
            up = solid(mid) @ dm > mid
            return jnp.where(up, mid, lo), jnp.where(up, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 40, halve, (0.0, top))
        s = solid(0.5 * (lo + hi))
        return s, s

    order = np.argsort(-np.asarray(temps))
    scan = jax.jit(lambda ts: jax.lax.scan(step, jnp.zeros(dm.shape), ts)[1])
    return np.asarray(scan(jnp.asarray(temps)[order]))[np.argsort(order)]


def _reference_latent(budget, temps, latent_heat, n, liquidus, d_t):
    """Latent capacity [J/K] of in-place freezing at ``temps`` [K] on ``n`` radial cells, as
    central differences over ``d_t`` and 2 ``d_t`` [K], and the states to keep: no solid region
    starts or ends within 2 ``d_t``, and the solid stays below the floor mass. The melting curve
    of ``_radial``, or for an enriching core ``_enriched_solid`` with cell edges at
    ``_liquidus_nodes``, its latent heat per kg the prescribed value or the adiabat times
    ``ds_fusion``; and the states of each regime of ``EXPECTED_REFUSAL`` in it: more than 1
    interface (snow), 1 below a solid top (top_down), colder than the liquidus of the floor
    composition at the CMB (freeze_out), solid past 1 - ``M_OC_FRACTION_MIN`` (outer_core)."""
    steps = np.array([2.0, 1.0, -1.0, -2.0]) * d_t
    if liquidus[0] is None:
        g, t_m, lat = _radial(budget, n, latent_heat)
        solid = np.array([[_solid(t + s, g, t_m) for t in temps] for s in steps])
        heat, m_floor, dm = lat, np.inf, _cells(budget, n)[1]
    else:
        fn, m_floor = liquidus
        r, dm = _cells(budget, n, _liquidus_nodes(budget))
        g, pres = np.asarray(budget.profiles.adiabat(r, 1.0)), budget.profiles.pressure(r)
        flat = _enriched_solid(fn, m_floor, g, pres, dm, (temps + steps[:, None]).ravel())
        solid = flat.reshape(steps.size, temps.size, dm.size)
        heat = (latent_heat or (g[1:] + g[:-1]) / 2.0 * temps[:, None] * budget.ds_fusion) * dm
    ref = [
        np.sum((solid[3 - k] - solid[k]) * heat, axis=-1) / (2.0 * s)
        for k, s in ((1, d_t), (0, 2 * d_t))
    ]
    starts = np.sum(np.diff(solid > 0.0, axis=-1, prepend=False) & (solid > 0.0), axis=-1)
    mass, s = solid[3] @ dm, solid[2] > 0.0
    turns = np.sum(np.diff(s, axis=-1), axis=-1)
    top = budget.profiles.pressure(budget.profiles.r_cmb)
    named = {  # the regimes of EXPECTED_REFUSAL in the reference, at t - d_t
        'snow': turns > 1,
        'top_down': (turns == 1) & s[:, -1],
        'freeze_out': temps < (liquidus[0](top, m_floor) if np.isfinite(m_floor) else -np.inf),
        'outer_core': solid[2] @ dm > (1.0 - M_OC_FRACTION_MIN) * np.sum(dm),
    }
    return ref[0], ref[1], (starts[0] == starts[3]) & (mass < (1.0 - 1e-6) * m_floor), named


def _latent_misfit(budget, temps, latent_heat, liquidus=None, d_t=1e-3):
    """States, reference, latent capacity (capacity less secular and gravitational) [J/K],
    tolerance [J/K], the mask of the states that ``_reference_latent`` keeps and that it
    resolves to 5e-2 of the secular capacity and the reference, for the in-place check, and its
    regimes. 200 states over the 150 K below freeze-out are added, where the liquid left there
    freezes; states above the first solid of the reference (``_first_solid``) and within 10
    ``d_t`` of onset, freeze-out or a kink of the budget are left out. A kept state that the
    budget's regime flag reads as liquid fails.
    The reference is ``_reference_latent`` on n = 40,000 cells (8,000 for an alloy). The
    tolerance is 1e-3 of the secular capacity and of the reference, the size of the error that a
    linear interface cell gives as the boundary crosses cells, plus twice the change of the
    reference from n / 2 cells and its change from a step of 2 ``d_t``: bounds of its errors in
    the mesh and in the step near a snow onset, where the solid grows as the root of the
    cooling."""
    temps = np.union1d(temps, np.linspace(budget.t_freeze - 150.0, budget.t_freeze, 200))
    liquidus = liquidus or _enriched_liquidus(budget)
    keep = temps < _first_solid(budget, liquidus[0])
    for edge in (budget.t_onset, budget.t_freeze, *np.asarray(budget._kinks)):
        keep &= np.abs(temps - edge) > 10.0 * d_t
    temps = temps[keep]
    n = 8000 if isinstance(budget.melting_curve, AlloyLiquidus) else 40000
    coarse = _reference_latent(budget, temps, latent_heat, n // 2, liquidus, d_t)[0]
    ref, ref_2, keep, named = _reference_latent(budget, temps, latent_heat, n, liquidus, d_t)
    c_sec = float(budget.secular_capacity())
    latent = (
        np.asarray(budget.capacity_batch(temps))
        - c_sec
        - np.asarray(budget.gravitational_batch(temps))
    )
    tol = 1e-3 * (c_sec + np.abs(ref)) + 2.0 * np.abs(ref - coarse) + np.abs(ref - ref_2)
    keep &= tol <= 5e-2 * (c_sec + np.abs(ref))
    liquid = keep & (np.asarray(budget.regime_batch(temps)) == 0)
    assert not liquid.any(), f'reference solid, budget liquid at {temps[liquid]} K'
    return temps, ref, latent, tol, keep, named


def _first_solid(budget, liquidus=None):
    """Hottest CMB temperature [K] with solid in the reference: the largest melting point (of
    the bulk liquid for ``liquidus``) over the adiabat factor, on 200,001 radii and the liquidus
    nodes."""
    p = budget.profiles
    r = jnp.asarray(np.union1d(np.linspace(0.0, p.r_cmb, 200001), _liquidus_nodes(budget)))
    melt = liquidus or (lambda pres, _: budget.melting_curve.t_melt(pres))
    return float(jnp.max(melt(p.pressure(r), 0.0) / p.adiabat(r, 1.0)))


def _assert_in_place_latent(budget, temps, latent_heat, liquidus=None, kind=None):
    """Latent capacity of each state of ``_latent_misfit`` against the reference, within its
    tolerance, and with ``kind`` a state of that regime among them. The reference keeps each
    crystal where it forms; a model of sinking and remelting crystals changes it with the
    model."""
    temps, ref, latent, tol, keep, named = _latent_misfit(budget, temps, latent_heat, liquidus)
    assert kind is None or named[kind][keep].any(), f'no {kind} state in the reference'
    assert np.max(ref[keep]) > 0.1 * float(budget.secular_capacity())
    assert np.all((np.abs(latent - ref) < tol)[keep])


STRIDE = {
    'bottom_up_s05_a080': 1,
    'bottom_up_then_snow_c10_o40_a100': 1,
    'freeze_out_s17_o08_c02_a080': 2,
}


@pytest.mark.physics_invariant
@pytest.mark.timeout(300)
@pytest.mark.parametrize('cid', STRIDE)
def test_in_place_reference_on_booked_alloy_states(cid):
    """The in-place reference of ``test_every_state_is_accepted`` holds on every state that the
    guard accepts in 3 alloys: growth from the centre, growth up to a snow onset, and growth
    before the freeze-out of an enriched alloy, where the reference keeps the solid it froze
    (every second state of the scan, for time)."""
    case = BY_ID[cid]
    budget = _budget(case)
    temps, ref, latent, tol, keep, _ = _latent_misfit(
        budget, _scan(budget)[:: STRIDE[cid]], _latent_heat(case)
    )
    booked = np.array([_refusal(budget, t) is None for t in temps])
    assert keep[booked].all()
    assert np.max(ref[booked]) > 0.1 * float(budget.secular_capacity())
    assert np.all(np.abs(latent - ref)[booked] < tol[booked])


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('cid', 'below'),
    [
        ('bottom_up_s05_a080', (7.8e-4, 7.0e-3, 1.9e-2)),
        ('zalmoxis_1me_a1e-05', (5.6e-4, 5.1e-3, 1.4e-2)),
    ],
)
def test_latent_capacity_just_below_onset(cid, below):
    """``below`` [K] under the first solid of the reference, with an inner core of 0.5, 1.5 and
    2.5 cells of the regime grid (r_cmb / 511) and a secular capacity 60 to 410 times the latent
    one, the booked latent capacity alone equals the in-place reference on 400,000 cells over
    1e-5 K to 1e-3 of it. The reference's change from 200,000 cells (twice) and from a step of
    2e-5 K, its errors in the mesh and the step, must stay below that tolerance."""
    case = BY_ID[cid]
    budget, heat = _budget(case), _latent_heat(case)
    liquidus = _enriched_liquidus(budget)
    temps = _first_solid(budget, liquidus[0]) - np.asarray(below)
    coarse = _reference_latent(budget, temps, heat, 200000, liquidus, 1e-5)[0]
    ref, ref_2, keep, _ = _reference_latent(budget, temps, heat, 400000, liquidus, 1e-5)
    assert keep.all() and np.all(2.0 * np.abs(ref - coarse) + np.abs(ref - ref_2) < 1e-3 * ref)
    latent = np.array([float(budget.latent_capacity(t)) for t in temps])
    assert np.all(np.abs(latent - ref) < 1e-3 * ref), latent / ref - 1.0


def _interface_latent(budget, t, latent_heat):
    """Latent capacity [J/K] at CMB temperature ``t`` [K] of a melting curve that does not
    enrich, from its interfaces: the roots of h(r) = t g(r) - T_m(P(r)) on 200,001 radii,
    refined by brentq, each adding 4 pi r^2 rho g q / |dh/dr| with q the latent heat per kg."""
    p, curve = budget.profiles, budget.melting_curve

    def h(r):
        return t * p.adiabat(r, 1.0) - curve.t_melt(p.pressure(r))

    slope = jax.grad(h)
    r = np.linspace(0.0, float(p.r_cmb), 200001)
    above = np.asarray(h(jnp.asarray(r))) > 0.0
    total = 0.0
    for i in np.flatnonzero(above[1:] != above[:-1]):
        x = brentq(lambda y: float(h(y)), r[i], r[i + 1], xtol=1e-12 * float(p.r_cmb))
        q = latent_heat or float(curve.t_melt(p.pressure(x))) * budget.ds_fusion
        g = float(p.adiabat(x, 1.0))
        total += 4.0 * np.pi * x**2 * float(p.density(x)) * g * q / abs(float(slope(x)))
    return total


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('cid', 'below'),
    [('fe_a200', (5e-3, 3e-2, 1.0)), ('quadratic_interior_min_a135', (5e-2, 1.0))],
)
def test_in_place_reference_against_interface_roots(cid, below):
    """On refused states ``below`` [K] the first refusal of a snow and a top-down band, the in-place
    reference agrees with the latent capacity of ``_interface_latent`` within its tolerance, and
    that tolerance stays below 5 % of it."""
    case = BY_ID[cid]
    budget = _budget(case)
    states = _first_refusal(budget, _scan(budget))[0] - np.asarray(below)
    temps, ref, _, tol, keep, _ = _latent_misfit(budget, states, _latent_heat(case))
    kept = np.isclose(temps[:, None], states, rtol=0.0, atol=1e-9).any(axis=1) & keep
    assert kept.sum() == states.size
    exact = np.array([_interface_latent(budget, t, _latent_heat(case)) for t in temps[kept]])
    assert np.all(tol[kept] < 0.05 * exact)
    assert np.all(np.abs(ref[kept] - exact) < tol[kept]), (ref[kept], exact, tol[kept])


@pytest.mark.physics_invariant
def test_in_place_reference_on_a_depressed_iron_curve():
    """The iron branch of the enriched reference with the light-element fraction held at its bulk
    value matches every state of the depressed iron budget, which holds it there."""
    budget = _budget(BY_ID['fe_depressed_a135'])
    curve = budget.melting_curve
    fixed = 1.0 - curve.depression * curve.light_element_fraction
    _assert_in_place_latent(
        budget,
        _scan(budget),
        None,
        liquidus=(lambda pres, m: curve.t_melt_pure(pres) * fixed, np.inf),
    )


def test_reference_drops_states_it_cannot_resolve():
    """``_reference_latent`` keeps a state 5 mK below the first snow of fe_a200 and drops one 0.5 mK
    below it, where snow starts within 2 ``d_t``; on an enriching alloy, in a history of 3 states,
    it keeps the states 20 K below onset and 1 K below freeze-out and drops the one 100 K below
    freeze-out, whose solid reaches the floor mass."""
    budget = _budget(BY_ID['fe_a200'])
    t_s = _first_refusal(budget, _scan(budget))[0]
    keep = _reference_latent(
        budget, t_s - np.array([5e-3, 5e-4]), None, 2000, (None, None), 1e-3
    )[2]
    assert keep.tolist() == [True, False]
    budget = _budget(BY_ID['enriched_o10_si40_h02_a135'])
    temps = np.array([budget.t_onset - 20.0, budget.t_freeze - 1.0, budget.t_freeze - 100.0])
    keep = _reference_latent(budget, temps, None, 2000, _enriched_liquidus(budget), 1e-3)[2]
    assert keep.tolist() == [True, True, False]


def test_in_place_check_leaves_out_a_state_it_cannot_resolve():
    """A state whose tolerance exceeds 5e-2 of the secular capacity and the reference leaves the
    in-place check: 2 mixed cells of quadratic_interior_min_a135 at 3702.111 K (tolerance 6.6
    c_sec) and a snow onset of zalmoxis_3me_a1e-05 at 6655.833 K (13 % of c_sec and the reference).
    """
    for cid, t in (
        ('quadratic_interior_min_a135', 3702.111079847146),
        ('zalmoxis_3me_a1e-05', 6655.83326888),
    ):
        budget = _budget(BY_ID[cid])
        temps, ref, _, tol, keep, _ = _latent_misfit(
            budget, np.array([t]), _latent_heat(BY_ID[cid])
        )
        i = int(np.argmin(np.abs(temps - t)))
        assert abs(temps[i] - t) < 1e-9
        assert tol[i] > 0.1 * (float(budget.secular_capacity()) + abs(ref[i]))
        assert not keep[i]
        assert np.sum(keep) > 100


def test_composition_floor_needs_an_enriching_element():
    """A core whose liquid does not enrich (every D = 1, or D < 1 only for an absent element) has
    no floor mass, and the reference keeps its fully frozen states."""
    for extra in ({}, {'D_O': 0.0}):
        budget = _budget({'params': {**BY_ID['bottom_up_s05_a080']['params'], **extra}})
        liquidus = _enriched_liquidus(budget)
        assert liquidus[1] == np.inf
        frozen = np.array([budget.t_freeze - 50.0])
        assert _reference_latent(budget, frozen, None, 2000, liquidus, 1e-3)[2].tolist() == [
            True
        ]


def test_interface_on_a_sample_radius_counts_once():
    """``_interface_latent`` counts an interface that falls exactly on one of its sample radii
    once: a linear melting curve meets a flat adiabat at r = 1e5 m, a node of its grid."""
    profiles = SimpleNamespace(
        r_cmb=2.0e5,
        adiabat=lambda r, s: 1.0 + 0.0 * r,
        pressure=lambda r: r,
        density=lambda r: 1.0,
    )
    budget = SimpleNamespace(
        profiles=profiles, melting_curve=SimpleNamespace(t_melt=lambda p: 3.0e5 - p)
    )
    assert _interface_latent(budget, 2.0e5, 1.0) == pytest.approx(4.0 * np.pi * 1.0e10)


def test_light_element_balance_stops_at_the_depressed_floor():
    """The balance check of a depressed iron curve leaves out states whose inner core passes the
    floor of its liquidus, where the depression times the outer fraction reaches 1."""
    budget = _budget(BY_ID['fe_depressed_a135'])
    p, m_floor = budget.profiles, _enriched_liquidus(budget)[1]
    m_core = float(p.enclosed_mass(p.r_cmb))
    m_ic = np.array([float(p.enclosed_mass(budget.r_icb(float(t)))) for t in _scan(budget)])
    past = _scan(budget)[(m_ic > m_floor) & (m_ic < M_OC_FRACTION_MIN * m_core)]
    assert past.size
    _assert_light_element_balance(budget, past)


def test_enriched_iron_liquidus_follows_the_rejected_fraction():
    """The enriched liquidus of the depressed iron curve holds x0 with no solid and 2 x0 with half
    the core solid, and its floor mass is where x0 M_c / M_oc reaches its limit."""
    budget = _budget(BY_ID['fe_depressed_a135'])
    curve = budget.melting_curve
    x0, dep = curve.light_element_fraction, curve.depression
    m_core = float(budget.profiles.enclosed_mass(budget.profiles.r_cmb))
    liquidus, m_floor = _enriched_liquidus(budget)
    pres = budget.profiles.pressure(jnp.linspace(0.0, budget.profiles.r_cmb, 5))
    pure = np.asarray(curve.t_melt_pure(pres))
    np.testing.assert_allclose(liquidus(pres, 0.0), curve.t_melt(pres), rtol=1e-12)
    np.testing.assert_allclose(
        liquidus(pres, 0.5 * m_core), pure * (1 - 2 * dep * x0), rtol=1e-12
    )
    x_max = min(OUTER_SUM_MAX, 1.0 / dep)
    assert m_floor == pytest.approx(m_core * (1.0 - x0 / x_max), rel=1e-12)


def _gravitational_reference(budget, temps, d_t=1e-3, n=80000):
    """Gravitational capacity [J/K] of an iron core with a light-element term on ``n`` radial
    cells: the central difference over ``d_t`` [K] of the potential energy
    ``-alpha_c sum dm psi (c - c_light)`` of the light elements, which the solid of
    ``_radial`` rejects entirely (D = 0) into a well-mixed outer core of fraction
    ``c_light M_core / M_oc``. Returns the states with solid whose outer core holds less than
    ``OUTER_SUM_MAX`` of light elements, their capacities and their M_oc / M_core."""
    g, t_m, _ = _radial(budget, n, None)
    r, dm = _cells(budget, n)
    psi = np.asarray(budget.profiles.potential(0.5 * (r[1:] + r[:-1])))
    c0, m_core = float(budget.c_light), float(np.sum(dm))

    def energy(t):
        f = _solid(t, g, t_m)
        c_oc = c0 * m_core / max(m_core - f @ dm, 1e-300 * m_core)
        return -float(budget.alpha_c) * np.sum(dm * psi * ((1.0 - f) * c_oc - c0))

    outer = 1.0 - np.array([_solid(t, g, t_m) @ dm for t in temps]) / m_core
    edge = np.minimum(np.abs(temps - budget.t_onset), np.abs(temps - budget.t_freeze))
    keep = (outer < 1.0) & (c0 < OUTER_SUM_MAX * outer) & (edge > 10.0 * d_t)
    temps = temps[keep]
    ref = np.array([(energy(t + d_t) - energy(t - d_t)) / (2.0 * d_t) for t in temps])
    return temps, ref, outer[keep]


def _assert_gravitational_energy(budget, temps):
    """Gravitational capacity of each state of ``_gravitational_reference`` against it, to 1e-3
    of the secular capacity."""
    temps, ref, _ = _gravitational_reference(budget, temps)
    c_sec = float(budget.secular_capacity())
    assert np.max(ref) > 0.1 * c_sec
    assert np.max(np.abs(np.asarray(budget.gravitational_batch(temps)) - ref)) < 1e-3 * c_sec


@pytest.mark.physics_invariant
def test_gravitational_reference_on_accepted_states():
    """On the states the guard accepts, the budget keeps the bulk fraction ``c_light`` in the
    outer core, so its gravitational capacity equals the reference times M_oc / M_core; a model
    that enriches the outer core changes this test with it."""
    budget = _budget(BY_ID['fe_grav_a135'])
    temps, ref, outer = _gravitational_reference(budget, _scan(budget))
    accepted = outer >= M_OC_FRACTION_MIN
    c_sec = float(budget.secular_capacity())
    model = np.asarray(budget.gravitational_batch(temps[accepted]))
    assert np.max(ref[accepted]) > 0.1 * c_sec
    assert np.max(np.abs(model - ref[accepted] * outer[accepted])) < 1e-3 * c_sec


def _assert_light_element_balance(budget, temps):
    """Light-element mass balance of an iron curve's core with complete rejection (D = 0): the
    outer core at each state with an inner core below the floor of ``_enriched_liquidus`` (else
    below ``OUTER_SUM_MAX``) holds the bulk fraction times M_core / M_oc, to 1e-6 relative. The fraction is ``c_light`` when the gravitational term is on, else the
    melting curve's ``light_element_fraction`` (a mole fraction: the balance then holds for equal
    molar masses only, and a model in moles changes it with the model)."""
    p = budget.profiles
    bulk = (
        budget.c_light
        if budget.alpha_c * budget.c_light > 0.0
        else (budget.melting_curve.light_element_fraction)
    )
    m_core = float(p.enclosed_mass(p.r_cmb))
    m_floor = _enriched_liquidus(budget)[1] or m_core * (1.0 - bulk / OUTER_SUM_MAX)
    for t in temps:
        m_ic = float(p.enclosed_mass(budget.r_icb(float(t))))
        if 0.0 < m_ic < m_floor:
            outer = sum(float(v) for v in budget.composition(m_ic).values())
            assert outer == pytest.approx(bulk * m_core / (m_core - m_ic), rel=1e-6)


BOTTOM_UP = [
    c
    for c in CASES
    if ('core' in c or c['params']['melting_curve'] in IRON_CURVES) and 'bottom_up' in c['path']
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', BOTTOM_UP, ids=[c['id'] for c in BOTTOM_UP])
def test_latent_heat_of_bottom_up_states(case):
    """On the bottom-up states of a pure iron or quadratic curve, the capacity less the secular
    and gravitational capacities equals the latent release of a radial grid of 20,000 cells, a
    central difference over 1 mK, to 1e-3 of the secular capacity. The states are those of the
    scan and 200 more between complete freezing and onset, also those that the regime guard
    refuses; states within 1 K of onset or complete freezing are left out. A latent heat per kg
    that the case prescribes must reach the budget, and the radial grid takes it from the case."""
    budget = _budget(case)
    temps = np.union1d(_scan(budget), np.linspace(budget.t_freeze, budget.t_onset, 200))
    codes = np.asarray(budget.regime_batch(temps))
    keep = (codes == 1) & (temps < budget.t_onset - 1.0) & (temps > budget.t_freeze + 1.0)
    temps = temps[keep]
    assert temps.size > 10
    assert budget.latent_heat == _latent_heat(case)
    g, t_m, lat = _radial(budget, 20000, _latent_heat(case))
    radial = np.array(
        [(_solid(t - 1e-3, g, t_m) - _solid(t + 1e-3, g, t_m)) @ lat / 2e-3 for t in temps]
    )
    c_sec = float(budget.secular_capacity())
    capacity = np.asarray(budget.capacity_batch(temps))
    latent = capacity - c_sec - np.asarray(budget.gravitational_batch(temps))
    assert np.max(radial) > 0.1 * c_sec  # a capacity without latent heat fails
    assert np.max(np.abs(latent - radial)) < 1e-3 * c_sec


class _ExpMeltingCurve:
    """Melting curve T_m = t_m0 exp(beta (P - p_ref)) [K]; a class the regime guard does not know."""

    def __init__(self, t_m0, beta, p_ref):
        self.t_m0, self.beta, self.p_ref = t_m0, beta, p_ref

    def t_melt(self, pressure):
        return self.t_m0 * jnp.exp(self.beta * (jnp.asarray(pressure) - self.p_ref))


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_inner_core_matches_the_closed_form_of_a_uniform_core():
    """Inner core of a uniform-density core against its closed form (bottom-up branch).

    With density rho the exact adiabat is T_cmb exp(alpha x / (rho c_p)), x = P - P_cmb =
    k (R^2 - r^2), k = 2 pi G rho^2 / 3. Under T_m = T_m0 exp(beta x) with
    a = beta - alpha / (rho c_p) > 0 the inner core has r_s^2 = R^2 - ln(T_cmb / T_m0) / (a k)
    and the latent capacity L |dM_s/dT_cmb| = L 2 pi rho r_s / (k a T_cmb). A length scale of
    1e4 R makes the Gaussian density uniform to 1e-8. The budget takes any curve with a
    traceable ``t_melt``; the regime guard refuses this one by its class.
    """
    rho, r, alpha, c_p, latent = 12500.0, 3480e3, 1.35e-5, 840.0, 7.0e5
    prof = GaussianCoreProfiles(
        rho_cen=rho, length_scale=1.0e4 * r, r_cmb=r, p_cmb=136e9, alpha=alpha, c_p=c_p
    )
    t_m0, beta = 4000.0, 2.0e-12
    curve = _ExpMeltingCurve(t_m0, beta, 136e9)
    budget = CoreEnergyBudget(prof, curve, ds_fusion=170.0, icn_width=10.0, latent_heat=latent)
    k = 2.0 * np.pi * constants.G * rho**2 / 3.0
    a = beta - alpha / (rho * c_p)
    for frac in (0.3, 0.6, 0.9):
        t_cmb = t_m0 * np.exp(a * k * r**2 * (1.0 - frac**2))
        r_s = float(budget.r_icb(t_cmb))
        assert r_s == pytest.approx(frac * r, rel=1e-6)
        cap = float(budget.latent_capacity(t_cmb))
        assert cap == pytest.approx(
            latent * 2.0 * np.pi * rho * frac * r / (k * a * t_cmb), rel=1e-6
        )
        no_adiabat = np.sqrt(r**2 - np.log(t_cmb / t_m0) / (beta * k))
        assert abs(no_adiabat - r_s) > 1e-2 * r_s
    with pytest.raises(ValueError, match='unknown melting curve class _ExpMeltingCurve'):
        refuse_unmodelled_regime(budget, t_m0)


@pytest.mark.physics_invariant
@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    'cid', [cid for cid, kind in EXPECTED_REFUSAL.items() if kind in ('snow', 'top_down')]
)
def test_retained_fixed_composition(cid):
    """Compare all retained fronts with the radial reference on the original scan."""
    case = BY_ID[cid]
    temps = _scan(_budget(case))
    budget = _budget(case, freezing_mode='retained')
    refuse_unmodelled_regime(budget, temps)
    capacity = np.asarray(budget.capacity_batch(temps))
    assert np.all(np.isfinite(capacity) & (capacity > 0))
    assert np.all(np.asarray(budget.gravitational_batch(temps)) == 0)
    _assert_in_place_latent(budget, temps, _latent_heat(case), kind=EXPECTED_REFUSAL[cid])


@pytest.mark.physics_invariant
@pytest.mark.timeout(600)
@pytest.mark.parametrize('cid', ['fe_grav_a135', 'fe_depressed_a135'])
def test_retained_iron_reference(cid):
    """Check the equal-molar-mass tracer on the complete radial scan."""
    from aragog.core.enrichment import EnrichedFronts

    case = BY_ID[cid]
    temps = _scan(_budget(case))
    b = _budget(case, freezing_mode='retained')
    b.fronts = EnrichedFronts(b, reference=True)
    refuse_unmodelled_regime(b, temps)
    capacity = np.asarray(b.capacity_batch(temps))
    assert np.all(np.isfinite(capacity) & (capacity > 0))
    _assert_in_place_latent(b, temps, _latent_heat(case), kind=EXPECTED_REFUSAL[cid])
    if b.alpha_c * b.c_light > 0:
        _assert_gravitational_energy(b, temps)
    _assert_light_element_balance(b, temps)
