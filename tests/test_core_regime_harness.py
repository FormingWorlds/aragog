"""Freezing regimes of the core budget: regime path and first refused state of each case.

The cases in ``tests/reference/core_regime_cases.json`` cover each regime the regime flag
names on the Gaussian test core (bottom-up, top-down, snow, several zones, bottom-up then
snow, an alloy past its eutectic, the freeze-out of an enriched alloy, the outer-core mass
bound of a depressed iron curve) and the cores of Zalmoxis solves of 0.5, 1, 3 and 5 Earth
masses with the PALEOS v2.0.0 unified iron and MgSiO3 tables, fitted as PROTEUS fits them
(``fit_gaussian_core_profiles`` with the PROTEUS default core fields) at 3 thermal
expansivities. Each case scans T_cmb over a fixed grid from above its first solid to below
complete freezing and calls ``refuse_unmodelled_regime`` on each state alone, as the solver
does on each accepted step.

``test_regime_path_and_first_refusal`` pins what the budget does today.
``test_every_state_is_accepted`` states the aim of the regime work, every state of the scan
accepted with its heat booked; it fails, strictly expected, in each case refused today.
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
from aragog.core.regime import refuse_unmodelled_regime, regime_name

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

_DATA = json.loads((Path(__file__).parent / 'reference' / 'core_regime_cases.json').read_text())
SETUP, CASES = _DATA['setup'], _DATA['cases']
REFUSAL_TEXT = {
    'regime': 'crystallizes',
    'outer_core': 'outer core holds',
    'outer_sum': 'light-element mass fractions sum to',
    'freeze_out': 'freeze-out temperature',
}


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
    on, fr = float(budget.t_onset), float(budget.t_freeze)
    return np.linspace(1.15 * max(on, fr) + 50.0, min(on, fr) - 150.0, SETUP['scan_points'])


def _refusal(budget, t):
    try:
        refuse_unmodelled_regime(budget, float(t))
    except ValueError as err:
        return str(err)
    return None


def _first_refusal(budget, temps, tol=1e-3):
    """First refused state of the scan [K] and its message, bisected to ``tol`` [K] against the
    accepted state before it, so that a refused band narrower than the grid step is found."""
    for i, t in enumerate(temps):
        if (message := _refusal(budget, t)) is not None:
            break
    else:
        return None, None
    if i == 0:
        return float(t), message
    hi, lo = float(temps[i - 1]), float(t)
    while hi - lo > tol:
        mid = 0.5 * (hi + lo)
        if (m := _refusal(budget, mid)) is None:
            hi = mid
        else:
            lo, message = mid, m
    return lo, message


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', CASES, ids=[c['id'] for c in CASES])
def test_regime_path_and_first_refusal(case):
    """Each case walks its pinned regime sequence and is refused first where pinned.

    The regime sequence comes from ``regime_batch`` on the scan grid; the first solid is compared to one
    grid step, the first refused state (bisected to 1 mK) to 10 mK. A case pinned without refusal is
    accepted at every state of the scan.
    """
    budget = _budget(case)
    temps = _scan(budget)
    step = float(temps[0] - temps[1])
    codes = np.asarray(budget.regime_batch(temps))
    path = [regime_name(int(c)) for i, c in enumerate(codes) if i == 0 or c != codes[i - 1]]
    assert path == case['path']
    first = float(temps[np.argmax(codes != 0)])
    assert first == pytest.approx(case['first_solid'], abs=step)
    stop, message = _first_refusal(budget, temps)
    if case['stop'] is None:
        assert stop is None, message
    else:
        assert stop == pytest.approx(case['stop'], abs=0.01)
        assert REFUSAL_TEXT[case['refusal']] in message


REFUSED = [c for c in CASES if c['stop'] is not None]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'case',
    [pytest.param(c, marks=pytest.mark.xfail(strict=True, raises=ValueError)) for c in REFUSED],
    ids=[c['id'] for c in REFUSED],
)
def test_every_state_is_accepted(case):
    """Every state of the scan is accepted: no regime, composition or mass refusal.

    Expected to fail in each case that is refused today; the marker goes when the budget books
    the latent and gravitational heat of that regime.
    """
    budget = _budget(case)
    temps = _scan(budget)
    for t in temps:
        refuse_unmodelled_regime(budget, float(t))
    assert np.all(np.isfinite(np.asarray(budget.capacity_batch(temps))))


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
