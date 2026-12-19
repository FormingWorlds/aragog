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
strictly expected, with the refusal message of the case's kind.
``test_latent_heat_of_bottom_up_states`` checks the latent term of the bottom-up states of the
pure iron and quadratic cases against a radial grid.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import constants

from aragog.core import (
    AlloyLiquidus,
    CoreEnergyBudget,
    GaussianCoreProfiles,
    IronMeltingCurve,
    build_core_module_budget,
    fit_gaussian_core_profiles,
)
from aragog.core.regime import _N_GRID, refuse_unmodelled_regime, regime_name

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

_DATA = json.loads((Path(__file__).parent / 'reference' / 'core_regime_cases.json').read_text())
SETUP, CASES = _DATA['setup'], _DATA['cases']
REFUSAL_TEXT = {
    'regime': 'crystallizes',
    'outer_core': 'outer core holds',
    'outer_sum': 'light-element mass fractions sum to',
    'freeze_out': 'freeze-out temperature',
}
IRON_CURVES = ('iron', 'quadratic')


def _budget(case):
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
        return build_core_module_budget(
            params, r_cmb=core['r_cmb'], p_cmb_fallback=core['p_cmb']
        )
    g = SETUP['gaussian_core']
    return build_core_module_budget(
        dict(case['params']), r_cmb=g['r_cmb'], p_cmb_fallback=g['p_cmb']
    )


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
    try:
        refuse_unmodelled_regime(budget, float(t))
    except ValueError as err:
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
    Every refusal met on the way is of a named kind. A case pinned without refusal is accepted at
    every state of the scan.
    """
    budget = _budget(case)
    temps = _scan(budget)
    path, first = _path(budget, temps)
    assert path == case['path']
    assert first == pytest.approx(case['first_solid'], abs=0.01)
    stop, seen = _first_refusal(budget, temps)
    assert all(any(text in m for text in REFUSAL_TEXT.values()) for m in seen), seen
    if case['stop'] is None:
        assert stop is None, seen
    else:
        assert stop == pytest.approx(case['stop'], abs=0.01)
        assert REFUSAL_TEXT[case['refusal']] in seen[-1]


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
    'snow': 'crystallizes snow',
    'top_down': 'crystallizes top_down',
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


def test_refused_cases_match_the_pins():
    """The cases pinned with a refusal are those of ``EXPECTED_REFUSAL``, each of its kind."""
    pinned = {c['id']: c['refusal'] for c in CASES if c['stop'] is not None}
    assert set(pinned) == set(EXPECTED_REFUSAL)
    for cid, kind in EXPECTED_REFUSAL.items():
        assert pinned[cid] == ('regime' if kind in ('snow', 'top_down') else kind)


@pytest.mark.physics_invariant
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
    state with solid must equal an in-place freezing reference (``_assert_in_place_latent``), and
    for an outer-core case the outer core must hold the light elements the inner core rejected
    (``_assert_light_element_balance``), so that removing the refusal alone does not pass.
    """
    case, kind = BY_ID[cid], EXPECTED_REFUSAL[cid]
    budget = _budget(case)
    temps = _scan(budget)
    try:
        for t in temps:
            refuse_unmodelled_regime(budget, float(t))
    except ValueError as err:
        assert KIND_TEXT[kind] in str(err), str(err)
        raise _Refused(str(err)) from err
    assert np.all(np.isfinite(np.asarray(budget.capacity_batch(temps))))
    if kind == 'outer_core':
        _assert_light_element_balance(budget, temps)
    _assert_in_place_latent(budget, temps, _latent_heat(case))


def _cells(budget, n):
    """Edges [m] of ``n`` radial cells of the core and the mass [kg] of each cell."""
    p = budget.profiles
    r = np.linspace(0.0, float(p.r_cmb), n + 1)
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
    """Liquidus [K] at pressure [Pa] of the liquid that a solid mass M_s [kg] leaves, for a core
    whose outer core enriches: an alloy at ``budget.composition(M_s)``; an iron curve with a
    depression at the fraction x0 M_core / (M_core - M_s) (D = 0, the fraction taken as a mass
    fraction); None for a curve that does not enrich."""
    curve = budget.melting_curve
    if isinstance(curve, AlloyLiquidus):
        return lambda pres, m: curve.t_melt(pres, budget.composition(m))
    if isinstance(curve, IronMeltingCurve) and curve.light_element_fraction * curve.depression:
        x0, dep = curve.light_element_fraction, curve.depression
        m_core = float(budget.profiles.enclosed_mass(budget.profiles.r_cmb))
        return lambda pres, m: (
            curve.t_melt_pure(pres)
            * (1.0 - dep * x0 * m_core / jnp.maximum(m_core - m, 1e-300 * m_core))
        )
    return None


def _enriched_solid(liquidus, g, pres, dm, temps):
    """Solid fraction [state, cell] for in-place freezing of an enriching core at the CMB
    temperatures ``temps`` [K]: a cell is solid below ``liquidus(pres, M_s)``, with M_s the root
    of M_solid(M_s) = M_s by 60 bisections; the left side falls as M_s grows while the liquidus
    falls with enrichment. ``g`` (adiabat factor) and ``pres`` [Pa] are at the cell edges.
    Independent of the boundary search of the budget."""
    g, pres, dm = jnp.asarray(g), jnp.asarray(pres), jnp.asarray(dm)

    def root(t):
        def solid(m):
            return _solid_of(t * g - liquidus(pres, m), jnp)

        def halve(_, bracket):
            lo, hi = bracket
            mid = 0.5 * (lo + hi)
            up = solid(mid) @ dm > mid
            return jnp.where(up, mid, lo), jnp.where(up, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 60, halve, (0.0, jnp.sum(dm)))
        return solid(0.5 * (lo + hi))

    return np.asarray(jax.jit(jax.vmap(root))(jnp.asarray(temps)))


def _assert_in_place_latent(budget, temps, latent_heat, d_t=1e-3):
    """Latent capacity (capacity less secular and gravitational) of each state with solid
    against in-place freezing on a radial grid, a central difference over ``d_t`` [K]: 20,000
    cells and the melting curve of ``_radial``, or for an enriching core 4,000 cells of
    ``_enriched_solid``, the latent heat per kg the prescribed value or the adiabat times
    ``ds_fusion``; to 1e-3 of the secular capacity. 200 states over the 150 K below freeze-out
    are added, where the liquid left there freezes; states within 10 ``d_t`` of onset or
    freeze-out are left out, and for an enriching core those within 1 K of a kink of the budget,
    where a cell of the reference smooths the step in the slope of the liquidus. The reference
    keeps each crystal where it forms; a model of sinking and remelting crystals changes it with
    the model."""
    temps = np.union1d(temps, np.linspace(budget.t_freeze - 150.0, budget.t_freeze, 200))
    liquidus = _enriched_liquidus(budget)
    keep = np.asarray(budget.regime_batch(temps)) != 0
    for edge in (budget.t_onset, budget.t_freeze):
        keep &= np.abs(temps - edge) > 10.0 * d_t
    if liquidus is not None:
        for kink in np.asarray(budget._kinks):
            keep &= np.abs(temps - kink) > 1.0
    temps = temps[keep]
    c_sec = float(budget.secular_capacity())
    if liquidus is not None:
        r, dm = _cells(budget, 4000)
        g, pres = np.asarray(budget.profiles.adiabat(r, 1.0)), budget.profiles.pressure(r)
        lo, hi = (_enriched_solid(liquidus, g, pres, dm, temps + s) for s in (-d_t, d_t))
        heat = latent_heat
        if heat is None:
            heat = (g[1:] + g[:-1]) / 2.0 * temps[:, None] * budget.ds_fusion
        radial = np.sum((lo - hi) * heat * dm, axis=1) / (2.0 * d_t)
    else:
        g, t_m, lat = _radial(budget, 20000, latent_heat)
        radial = np.array(
            [
                (_solid(t - d_t, g, t_m) - _solid(t + d_t, g, t_m)) @ lat / (2.0 * d_t)
                for t in temps
            ]
        )
    latent = (
        np.asarray(budget.capacity_batch(temps))
        - c_sec
        - np.asarray(budget.gravitational_batch(temps))
    )
    assert np.max(radial) > 0.1 * c_sec
    assert np.max(np.abs(latent - radial)) < 1e-3 * c_sec


@pytest.mark.physics_invariant
def test_in_place_reference_on_an_accepted_alloy():
    """The in-place reference of ``test_every_state_is_accepted`` holds on every state of an alloy
    that grows its inner core from the centre, a regime the budget books."""
    case = BY_ID['bottom_up_s05_a080']
    budget = _budget(case)
    _assert_in_place_latent(budget, _scan(budget), _latent_heat(case))


def _assert_light_element_balance(budget, temps):
    """Light-element mass balance of an iron curve's core with complete rejection (D = 0): the
    outer core at each state with an inner core holds the bulk fraction times M_core / M_oc,
    to 1e-6 relative. The fraction is ``c_light`` when the gravitational term is on, else the
    melting curve's ``light_element_fraction`` (a mole fraction: the balance then holds for equal
    molar masses only, and a model in moles changes it with the model)."""
    p = budget.profiles
    bulk = (
        budget.c_light
        if budget.alpha_c * budget.c_light > 0.0
        else (budget.melting_curve.light_element_fraction)
    )
    m_core = float(p.enclosed_mass(p.r_cmb))
    for t in temps:
        m_ic = float(p.enclosed_mass(budget.r_icb(float(t))))
        if 0.0 < m_ic < m_core:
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
