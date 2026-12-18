"""Freezing regimes of the core budget: regime path and first refused state of each case.

The cases in ``tests/reference/core_regime_cases.json`` cover each regime the regime flag
names on the Gaussian test core (bottom-up, top-down, snow with up to 3 interfaces, a path
through snow, top-down and snow again, bottom-up then snow, a snow band 0.08 K wide, an alloy
past its eutectic, the freeze-out of an enriched alloy, the outer-core mass bound of a depressed
iron curve, a quadratic curve whose depression fields the guard ignores) and the cores of Zalmoxis solves of 0.5, 1, 3 and 5 Earth
masses with the PALEOS v2.0.0 unified iron and MgSiO3 tables, fitted as PROTEUS fits them
(``fit_gaussian_core_profiles`` with the PROTEUS default core fields) at 3 thermal
expansivities. Each case scans T_cmb from above its first solid to below complete freezing
and calls ``refuse_unmodelled_regime`` on each state alone, as the solver does on each accepted
step.

``test_regime_path_and_first_refusal`` pins what the budget does today.
``test_every_state_is_accepted`` states the aim of the regime work, every state of the scan
accepted; it fails, strictly expected, in each case refused today.
``test_latent_heat_of_accepted_states`` checks the latent term of the bottom-up states of the
pure iron and quadratic cases against a radial grid.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import constants

from aragog.core import (
    CoreEnergyBudget,
    GaussianCoreProfiles,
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

    The regime sequence comes from ``regime_batch`` on the scan; the first solid is compared to the
    largest step of the scan, the first refused state (bisected to 1 mK) to 10 mK. Every refusal
    met on the way is of a named kind. A case pinned without refusal is accepted at every state of
    the scan.
    """
    budget = _budget(case)
    temps = _scan(budget)
    path, first = _path(budget, temps)
    assert path == case['path']
    assert first == pytest.approx(case['first_solid'], abs=float(np.max(-np.diff(temps))))
    stop, seen = _first_refusal(budget, temps)
    assert all(any(text in m for text in REFUSAL_TEXT.values()) for m in seen), seen
    if case['stop'] is None:
        assert stop is None, seen
    else:
        assert stop == pytest.approx(case['stop'], abs=0.01)
        assert REFUSAL_TEXT[case['refusal']] in seen[-1]


REFUSED = [c for c in CASES if c['stop'] is not None]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'case',
    [pytest.param(c, marks=pytest.mark.xfail(strict=True, raises=ValueError)) for c in REFUSED],
    ids=[c['id'] for c in REFUSED],
)
def test_every_state_is_accepted(case):
    """Every state of the scan is accepted: no regime, composition or mass refusal.

    Expected to fail in each case that is refused today; the marker goes when the budget accepts
    that regime, with a check of its heat as ``test_latent_heat_of_accepted_states`` makes for
    bottom-up growth.
    """
    budget = _budget(case)
    temps = _scan(budget)
    for t in temps:
        refuse_unmodelled_regime(budget, float(t))
    assert np.all(np.isfinite(np.asarray(budget.capacity_batch(temps))))


def _radial(budget, n):
    """Radial grid of ``n`` cells: adiabat factor and melting point [K] at the nodes, and the
    mass [kg] and latent heat [J] of each cell, the prescribed ``latent_heat`` per kg or else its
    own melting point times ``ds_fusion``."""
    p = budget.profiles
    r = np.linspace(0.0, float(p.r_cmb), n + 1)
    g = np.asarray(p.adiabat(r, 1.0))
    t_m = np.asarray(budget.melting_curve.t_melt(p.pressure(r)))
    rm = 0.5 * (r[1:] + r[:-1])
    dm = 4.0 * np.pi * rm**2 * np.asarray(p.density(rm)) * np.diff(r)
    heat = budget.latent_heat
    if heat is None:
        heat = 0.5 * (t_m[1:] + t_m[:-1]) * budget.ds_fusion
    return g, t_m, dm, heat * dm


def _solid(t, g, t_m):
    """Solid fraction of each cell at CMB temperature ``t`` [K], superheat linear in a cell."""
    s = t * g - t_m
    a, b = s[:-1], s[1:]
    mixed = (a < 0) != (b < 0)
    cut = np.where(mixed, a / np.where(mixed, a - b, 1.0), 0.0)
    return np.where(mixed, np.where(a < 0, cut, 1.0 - cut), (a < 0).astype(float))


BOTTOM_UP = [
    c
    for c in CASES
    if ('core' in c or c['params']['melting_curve'] in IRON_CURVES) and 'bottom_up' in c['path']
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', BOTTOM_UP, ids=[c['id'] for c in BOTTOM_UP])
def test_latent_heat_of_accepted_states(case):
    """On the accepted bottom-up states of a pure iron or quadratic curve, the capacity less the
    secular and gravitational capacities equals the latent release of a radial grid of 20,000
    cells, a central difference over 1 mK, to 1e-3 of the secular capacity. The states are those
    of the scan and 200 more between complete freezing and onset, each accepted by the guard on
    its own; states within 1 K of onset or complete freezing are left out."""
    budget = _budget(case)
    temps = np.union1d(_scan(budget), np.linspace(budget.t_freeze, budget.t_onset, 200))
    codes = np.asarray(budget.regime_batch(temps))
    keep = (codes == 1) & (temps < budget.t_onset - 1.0) & (temps > budget.t_freeze + 1.0)
    temps = np.array([t for t in temps[keep] if _refusal(budget, t) is None])
    assert temps.size > 10
    g, t_m, _, lat = _radial(budget, 20000)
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
