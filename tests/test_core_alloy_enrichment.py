"""Unit tests for the outer-core enrichment of the alloy core (keys ``D_<el>`` and ``beta_<el>``).

The inner core takes element i with the solid/liquid partition coefficient D_i, so the
well-mixed outer core holds ``c_i = c_i,0 (M_c / M_oc)^(1 - D_i)``. The
budget reads the liquidus at that composition on every trial radius of the boundary search, the
gravitational capacity sums ``beta_i (1 - D_i) c_i`` over the elements, and the boundary
sensitivity carries the composition term. States whose outer core reaches a light-element
sum of 1, or a density factor ``1 - sum beta_i c_i`` below 0.8, are refused.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad
from scipy.optimize import brentq

from aragog.core import CoreEnergyBudget, CoreModule
from aragog.core.alloy import (
    DEPRESSING,
    ELEMENTS,
    AlloyLiquidus,
    _data,
    eutectic,
    node_pressures,
)
from aragog.core.budget import OUTER_SUM_MAX
from aragog.core.melting import IronMeltingCurve
from aragog.core.regime import (
    REGIME_BOTTOM_UP,
    REGIME_SNOW,
    crystallization_regime,
    refuse_unmodelled_regime,
)
from tests.test_core_alloy_selector import (
    EARTH_ALLOY,
    P_CMB,
    R_CMB,
    _build,
    _make,
    _outer_fraction,
    _raised,
)

pytestmark = pytest.mark.unit

D_GRID = (0.0, 0.33, 0.7, 0.8, 1.0)
INNER_FRACTIONS = (0.0, 0.05, 0.2, 0.5, 0.8)
D_KEYS = tuple(f'D_{el}' for el in ELEMENTS)
BETA_KEYS = tuple(f'beta_{el}' for el in ELEMENTS)
W_KEYS = tuple(f'w_{el}' for el in ELEMENTS)


def _all_d(d):
    return dict.fromkeys(D_KEYS, d)


def _core_mass(budget):
    p = budget.profiles
    return float(p.enclosed_mass(p.r_cmb))


def _t_at_outer(budget, outer):
    """CMB temperature [K] at which the outer core holds ``outer`` of the core mass."""
    return brentq(
        lambda t: _outer_fraction(budget, t) - outer, budget.t_freeze, budget.t_onset, xtol=1e-9
    )


def _closed_form(c0, d, x):
    """Outer-core mass fraction at outer-core mass fraction ``x`` (Rayleigh, well mixed)."""
    return c0 * x ** (d - 1.0)


def _element_mass_miss(budget, inner, el):
    """Relative miss of the mass of ``el`` against ``c0 M_c`` with an inner core of ``inner`` of
    the core mass: the outer core holds ``c(M_ic) (M_c - M_ic)``, the inner core the integral of
    ``D c(m) dm`` over the frozen mass, from the code's composition by adaptive quadrature."""
    m_c, d = _core_mass(budget), budget.partition[el]
    c0 = budget.melting_curve.composition[el]
    solid = quad(
        lambda u: d * float(budget.composition(u * m_c)[el]),
        0.0,
        inner,
        epsabs=0.0,
        epsrel=1e-13,
    )[0]
    outer = float(budget.composition(inner * m_c)[el]) * (1.0 - inner)
    return abs(outer + solid - c0) / c0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('d', D_GRID)
@pytest.mark.reference_pinned
def test_the_outer_core_follows_the_closed_form_and_keeps_each_element_mass(d, request):
    """c_i(M_ic) equals the closed form to 1e-12 relative on a grid of inner-core masses, and
    each element mass, the outer core plus a quadrature of ``D c dm`` over the frozen mass,
    sums to ``c0 M_c`` to 1e-12."""
    budget = _make({'melting_curve': 'alloy', **EARTH_ALLOY, **_all_d(d)})
    m_c = _core_mass(budget)
    for f in INNER_FRACTIONS:
        x = 1.0 - f
        c = budget.composition(f * m_c)
        for el in ELEMENTS:
            c0 = EARTH_ALLOY[f'w_{el}']
            np.testing.assert_allclose(float(c[el]), _closed_form(c0, d, x), rtol=1e-12, atol=0)
            assert _element_mass_miss(budget, f, el) < 1e-12
            assert float(c[el]) >= c0 * (1.0 - 1e-15)
    if d == D_GRID[0]:
        request.getfixturevalue('validation_plot')(
            _composition_figure, 'core_alloy_enrichment_composition'
        )


def _composition_figure():
    """S in the outer core against the inner-core mass for each D of the grid (code lines,
    closed-form marks), with the Fe-S eutectic composition at the CMB, and the largest relative
    miss of the S mass over the grid for each D against its tolerance."""
    import matplotlib.pyplot as plt

    c0 = EARTH_ALLOY['w_S']
    f = np.linspace(0.0, 0.9, 19)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.6), height_ratios=(2, 1))
    worst = []
    for d in D_GRID:
        budget = _make({'melting_curve': 'alloy', **EARTH_ALLOY, **_all_d(d)})
        m_c = _core_mass(budget)
        c = np.array([float(budget.composition(v * m_c)['S']) for v in f])
        (line,) = top.plot(f, c / c0, label=f'D {d:g}')
        top.plot(f[::3], _closed_form(c0, d, 1.0 - f[::3]) / c0, 'o', color=line.get_color())
        worst.append(max(_element_mass_miss(budget, v, 'S') for v in f))
    w_e = float(eutectic('S', P_CMB)[1])
    top.axhline(w_e / c0, color=plt.rcParams['text.color'], ls=':', label='S eutectic, CMB')
    top.set(xlabel='Inner-core mass / core mass', ylabel='Outer S / bulk S')
    top.legend(loc='upper left', ncol=2)
    # a floor far above round-off keeps the plot data equal on every machine
    bottom.semilogy(D_GRID, np.maximum(worst, 1e-14), 'o')
    bottom.axhline(1e-12, color=plt.rcParams['text.color'], ls=':', label='tolerance 1e-12')
    bottom.set(xlabel='D', ylabel='S mass miss')
    bottom.set_ylim(1e-15, 1e-10)
    bottom.set_yticks([1e-14, 1e-12])
    bottom.set_yticklabels(['floor 1e-14', '1e-12'])
    bottom.minorticks_off()
    bottom.legend(loc='center right')
    fig.tight_layout()
    return fig


def test_without_partition_keys_the_outer_core_keeps_the_bulk_composition():
    """No D keys: D = 1 for each element, the outer core keeps the bulk composition at every
    inner-core mass, and the superheat is bitwise that of the bulk liquidus."""
    budget = _make({'melting_curve': 'alloy', **EARTH_ALLOY})
    bulk = budget.melting_curve.composition
    for f in INNER_FRACTIONS:
        assert {
            el: float(v) for el, v in budget.composition(f * _core_mass(budget)).items()
        } == bulk
    p = budget.profiles
    r = np.linspace(0.0, R_CMB, 33)
    for t_cmb in (3600.0, 4200.0):
        want = np.asarray(p.adiabat(r, t_cmb)) - np.asarray(
            budget.melting_curve.t_melt(p.pressure(r))
        )
        assert np.array_equal(np.asarray(budget.superheat(r, t_cmb)), want)


@pytest.mark.physics_invariant
def test_the_superheat_reads_the_liquidus_of_the_enriched_outer_core():
    """On every radius the budget's melting temperature is AlloyLiquidus at the outer-core
    composition of the mass enclosed by that radius, computed here from the closed form;
    enrichment in S lowers it below the bulk liquidus, and an array of radii gives the values
    of the radii one by one."""
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.02, 'w_Si': 0.03, 'D_S': 0.8})
    p, m_c = budget.profiles, _core_mass(budget)
    bulk = AlloyLiquidus({'S': 0.02, 'Si': 0.03})
    t_cmb = budget.t_onset - 5.0
    r = np.linspace(0.0, 0.95 * R_CMB, 21)
    got = np.asarray(budget.superheat(r, t_cmb))
    for i, ri in enumerate(r):
        x = 1.0 - float(p.enclosed_mass(ri)) / m_c
        w = {'S': _closed_form(0.02, 0.8, x), 'Si': 0.03}
        t_liq = float(bulk.t_melt(float(p.pressure(ri)), w))
        want = float(p.adiabat(ri, t_cmb)) - t_liq
        np.testing.assert_allclose(got[i], want, rtol=1e-12, atol=1e-8)
        np.testing.assert_allclose(
            float(budget.superheat(ri, t_cmb)), got[i], rtol=0, atol=1e-9
        )
        if ri > 0.0:
            assert t_liq < float(bulk.t_melt(float(p.pressure(ri))))


@pytest.mark.parametrize('d', D_GRID)
@pytest.mark.parametrize('alloy', [EARTH_ALLOY, {'w_H': 0.3, 'w_S': 0.02}])
def test_the_superheat_stays_finite_up_to_the_cmb(d, alloy):
    """Trial radii run to the CMB, where M_oc -> 0 and the closed form diverges for D < 1; the
    trial composition is capped below a light-element sum of 1, so the superheat is finite on
    [0, r_cmb] and the composition at the full core mass sums below 1."""
    budget = _make({'melting_curve': 'alloy', **alloy, **_all_d(d)})
    r = np.linspace(0.0, R_CMB, 257)
    for t_cmb in (budget.t_onset - 200.0, budget.t_onset - 1.0, budget.t_onset + 10.0):
        assert np.all(np.isfinite(np.asarray(budget.superheat(r, t_cmb))))
        assert math.isfinite(float(budget.superheat(R_CMB, t_cmb)))
    assert sum(float(v) for v in budget.composition(_core_mass(budget)).values()) < 1.0
    assert math.isfinite(budget.t_freeze)


def test_an_outer_core_whose_light_elements_reach_one_is_refused():
    """H lowers no melting point and, with D_H = 0 and no beta_H, no density bound stops its
    enrichment: a state whose outer core sums to 1 or more is refused and the message names H;
    an earlier state of the same core passes."""
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.3, 'D_H': 0.0})
    t_ok, t_bad = _t_at_outer(budget, 0.5), _t_at_outer(budget, 0.2)
    assert int(crystallization_regime(budget, t_bad)) == REGIME_BOTTOM_UP
    assert _raised(lambda: refuse_unmodelled_regime(budget, [t_ok])) is None
    for rows in ([t_ok, t_bad], [t_bad, t_ok], [t_ok, t_bad, t_ok + 1.0]):
        err = _raised(lambda r=rows: refuse_unmodelled_regime(budget, r))
        assert err is not None and 'light-element mass fractions sum to' in err, err
        assert "'H'" in err and f'T_core = {t_bad:.1f} K' in err, err


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('gap', 'refused'), [(1e-5, False), (1.5e-6, False), (7e-7, True), (1e-7, True)]
)
def test_the_sum_refusal_starts_at_one_minus_1e_6(gap, refused):
    """With w_H = 0.3 and D_H = 0 the outer core sums to 0.3 / outer: states at sums of
    1 - 1e-5 and 1 - 1.5e-6 pass, and states at 1 - 7e-7 and 1 - 1e-7 are refused."""
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.3, 'D_H': 0.0})
    t = _t_at_outer(budget, 0.3 / (1.0 - gap))
    assert abs(0.3 / _outer_fraction(budget, t) - (1.0 - gap)) < 0.1 * gap
    err = _raised(lambda: refuse_unmodelled_regime(budget, [t]))
    if refused:
        assert err is not None and 'light-element mass fractions sum to' in err, err
    else:
        assert err is None, err


@pytest.mark.physics_invariant
def test_the_sum_check_skips_a_core_without_enrichment():
    """Without a partition coefficient below 1 the outer core keeps the bulk composition: an
    alloy of 0.9999995 H, above the bound of an enriched core, passes 50 K below its onset."""
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.9999995})
    assert _raised(lambda: refuse_unmodelled_regime(budget, [budget.t_onset - 50.0])) is None


def test_the_guard_reads_the_most_enriched_row_of_a_call():
    """The density bound is read at the row with the largest inner core, wherever it stands in
    the call: a refused row first, last or between accepted rows is found and named."""
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.05, 'D_H': 0.0, 'beta_H': 1.0})
    t_ok, t_bad = _t_at_outer(budget, 0.5), _t_at_outer(budget, 0.2)
    rows = [t_ok + 3.0, t_ok, t_ok - 1.0]
    for k in range(len(rows) + 1):
        call = rows[:k] + [t_bad] + rows[k:]
        err = _raised(lambda c=call: refuse_unmodelled_regime(budget, c))
        assert err is not None and f'T_core = {t_bad:.1f} K' in err, err
    assert _raised(lambda: refuse_unmodelled_regime(budget, rows)) is None


def test_an_outer_core_below_the_density_factor_bound_is_refused():
    """With beta_H = 1 and D_H = 0 the factor ``1 - beta_H c_H`` falls below 0.8 once c_H
    passes 0.2 (outer-core fraction 0.25 for w_H = 0.05): refused; at 0.5 (factor 0.9) it
    passes."""
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.05, 'D_H': 0.0, 'beta_H': 1.0})
    assert _raised(lambda: refuse_unmodelled_regime(budget, [_t_at_outer(budget, 0.5)])) is None
    err = _raised(lambda: refuse_unmodelled_regime(budget, [_t_at_outer(budget, 0.2)]))
    assert err is not None and 'below 0.8' in err, err
    assert '0.750' in err, err


OXYGEN_CARBON_ALLOY = {'w_O': 0.01, 'w_C': 0.005, 'w_Si': 0.04, 'w_H': 0.002}
HIROSE_D = {'D_O': 0.0, 'D_C': 0.33, 'D_H': 0.7}


def _outer_superheat_min(budget, t_cmb, n=2001):
    """Lowest superheat [K] above the boundary of the liquid at its own composition, the outer
    core left by the inner core at ``t_cmb``, on a grid finer than the regime grid."""
    p = budget.profiles
    radius = float(budget.r_icb(t_cmb))
    liquid = budget.composition(float(p.enclosed_mass(radius)))
    r = np.linspace(radius, R_CMB, n)[1:]
    t_m = np.asarray(budget.melting_curve.t_melt(p.pressure(r), liquid))
    return float(np.min(np.asarray(p.adiabat(r, t_cmb)) - t_m))


@pytest.mark.parametrize(
    ('alloy', 'd'), [({'w_S': 0.02}, {'D_S': 0.0}), (OXYGEN_CARBON_ALLOY, HIROSE_D)]
)
def test_an_enriched_state_above_the_onset_has_the_regime_of_its_unenriched_twin(alloy, d):
    """Above the onset no inner core has taken any element, so the outer core holds the bulk
    composition whatever the partition coefficients: both budgets read the same state. On this
    profile both alloys freeze at mid-depth first, which is snow."""
    enriched = _make({'melting_curve': 'alloy', **alloy, **d})
    twin = _make({'melting_curve': 'alloy', **alloy})
    for above in (0.01, 1.0):
        t_cmb = enriched.t_onset + above
        code = int(crystallization_regime(enriched, t_cmb))
        assert code == int(crystallization_regime(twin, t_cmb)) == REGIME_SNOW, (above, code)
        assert _raised(lambda t=t_cmb: refuse_unmodelled_regime(enriched, [t])) is not None


@pytest.mark.parametrize(
    ('alloy', 'd', 'below', 'refused'),
    [
        ({'w_S': 0.02}, {'D_S': 0.0}, 0.5, True),
        ({'w_S': 0.02}, {'D_S': 0.0}, 100.0, True),
        (OXYGEN_CARBON_ALLOY, HIROSE_D, 0.5, True),
        (OXYGEN_CARBON_ALLOY, HIROSE_D, 50.0, False),
        ({'w_S': 0.01}, {'D_S': 0.8}, 50.0, False),
    ],
)
def test_the_guard_refuses_an_outer_core_below_its_own_liquidus(alloy, d, below, refused):
    """The liquid above the boundary holds the composition the inner core has left, not the
    richer one a larger inner core would leave: where that liquid sits below its liquidus
    somewhere above the boundary the state is snow and refused, else bottom-up and accepted. The
    second case is below its liquidus everywhere above the boundary, which is snow, not frozen.
    The superheat on the finer grid of the test sets which: below -1 K in a refused case, at
    least 0 in an accepted one (it is 0 at the boundary)."""
    budget = _make({'melting_curve': 'alloy', **alloy, **d})
    t_cmb = budget.t_onset - below
    lowest = _outer_superheat_min(budget, t_cmb)
    assert lowest < -1.0 if refused else lowest >= 0.0, lowest
    code = int(crystallization_regime(budget, t_cmb))
    assert code == (REGIME_SNOW if refused else REGIME_BOTTOM_UP), (lowest, code)
    err = _raised(lambda: refuse_unmodelled_regime(budget, [t_cmb]))
    assert (err is not None) == refused, err
    if refused:
        assert 'snow' in err, err


def test_an_alloy_core_has_no_outer_core_mass_bound():
    """The enrichment law replaces the fixed outer-core composition, so the 0.9 bound of the
    fixed light-element fraction does not apply to an alloy: half the core frozen passes, with
    and without partition keys."""
    for extra in ({}, {'D_S': 0.8}):
        budget = _make({'melting_curve': 'alloy', 'w_S': 0.01, **extra})
        t_half = _t_at_outer(budget, 0.5)
        assert _raised(lambda b=budget, t=t_half: refuse_unmodelled_regime(b, [t])) is None


def test_full_partition_releases_no_gravitational_energy():
    """D_i = 1 for every element: no element is rejected, and the capacity is zero."""
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.02, 'beta_S': 0.5, 'D_S': 1.0})
    t_cmb = budget.t_onset - 5.0
    assert float(budget.r_icb(t_cmb)) > 0.0
    assert float(budget.gravitational_capacity(t_cmb)) == 0.0


@pytest.mark.physics_invariant
def test_complete_rejection_of_one_element_is_the_fixed_term_times_the_enrichment():
    """One element (H, which leaves the liquidus at pure iron), D_H = 0, beta_H = alpha_c,
    w_H = c_light: the capacity is the fixed-fraction term of the iron curve times
    ``c_H / c_light = M_c / M_oc`` (Nimmo 2015 eqn [63] with the enriched fraction).

    At an inner core mass fraction of 1e-4, a one-ulp change in the CMB temperature
    changes the capacity by up to 7.2e-12 in relative terms. The two budgets find the
    radius independently, so allow twice this sensitivity, rounded up to 1.5e-11."""
    alpha_c, c_light = 0.6, 0.05
    alloy = _make({'melting_curve': 'alloy', 'w_H': c_light, 'D_H': 0.0, 'beta_H': alpha_c})
    iron = _make({'melting_curve': 'iron', 'alpha_c': alpha_c, 'c_light': c_light})
    assert alloy.t_onset == iron.t_onset
    m_c = _core_mass(alloy)
    for outer, rtol in ((1.0 - 1e-4, 1.5e-11), (0.9, 1e-12), (0.5, 1e-12), (0.3, 1e-12)):
        t_cmb = _t_at_outer(alloy, outer)
        m_ic = float(alloy.profiles.enclosed_mass(alloy.r_icb(t_cmb)))
        ratio = 1.0 / (1.0 - m_ic / m_c)
        np.testing.assert_allclose(
            float(alloy.gravitational_capacity(t_cmb)),
            float(iron.gravitational_capacity(t_cmb)) * ratio,
            rtol=rtol,
            atol=0,
        )


O_SI_H_ALLOY = {'melting_curve': 'alloy', 'w_O': 0.01, 'w_Si': 0.04, 'w_H': 0.002}
O_H_PARTITION = {'D_O': 0.0, 'D_H': 0.7}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_boundary_sensitivity_carries_the_composition_term(validation_plot):
    """dr_icb/dT_cmb from the implicit-function rule equals a centred difference of the
    root to 1e-6 relative with an enriching alloy, at 3 accepted bottom-up states below the
    onset; the budget with the bulk composition puts the boundary at another radius there."""
    budget = _make({**O_SI_H_ALLOY, **O_H_PARTITION})
    bulk = _make(O_SI_H_ALLOY)
    h = 1e-4  # the difference error is second order: 5e-9 at 0.5 K below the onset
    rows = []
    for t_cmb in (budget.t_onset - 0.5, budget.t_onset - 3.0, budget.t_onset - 10.0):
        assert int(crystallization_regime(budget, t_cmb)) == REGIME_BOTTOM_UP
        refuse_unmodelled_regime(budget, [t_cmb])
        _, jvp = jax.jvp(budget.r_icb, (jnp.asarray(t_cmb),), (jnp.asarray(1.0),))
        fd = (float(budget.r_icb(t_cmb + h)) - float(budget.r_icb(t_cmb - h))) / (2.0 * h)
        np.testing.assert_allclose(float(jvp), fd, rtol=1e-6, atol=0)
        np.testing.assert_allclose(
            float(budget._boundary_sensitivity(t_cmb)), abs(fd), rtol=1e-6, atol=0
        )
        assert float(bulk.r_icb(t_cmb)) != float(budget.r_icb(t_cmb))
        assert abs(float(jvp) - fd) / abs(fd) < 1e-7  # the plot draws it at its 1e-7 floor
        rows.append((t_cmb, float(jvp), fd))
    validation_plot(lambda: _sensitivity_figure(budget, rows), 'core_alloy_enrichment_jvp')


def _sensitivity_figure(budget, rows):
    """dr_icb/dT_cmb below the onset from the implicit-function rule, with the centred
    differences at the tested temperatures, and their relative difference."""
    import matplotlib.pyplot as plt

    below = np.geomspace(0.3, 12.0, 25)
    slope = [
        float(jax.jvp(budget.r_icb, (jnp.asarray(budget.t_onset - x),), (jnp.asarray(1.0),))[1])
        for x in below
    ]
    x = np.array([budget.t_onset - r[0] for r in rows])
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    top.plot(below, -np.asarray(slope) / 1e3, label='implicit-function rule')
    top.plot(x, [-r[2] / 1e3 for r in rows], 'o', label='centred difference')
    top.set(xscale='log', ylabel=r'$-dr_{icb}/dT$ [km/K]')
    top.legend(loc='upper right')
    # the root's round-off moves the difference by 4e-9 to 9e-9; values below 1e-7 are drawn there
    rel = np.maximum([abs(r[1] - r[2]) / abs(r[2]) for r in rows], 1e-7)
    bottom.semilogy(x, rel, 'o')
    bottom.axhline(1e-6, color=plt.rcParams['text.color'], ls=':', label='tolerance 1e-6')
    bottom.set(xlabel='Onset minus CMB temperature [K]', ylabel='Rule vs difference')
    bottom.set_ylim(1e-10, 1e-4)
    bottom.minorticks_off()
    bottom.set_yticks([1e-7, 1e-6])
    bottom.set_yticklabels(['floor 1e-7', '1e-6'])
    bottom.legend(loc='lower left')
    fig.tight_layout()
    return fig


def test_the_module_reports_the_outer_core_composition_and_the_eutectic_flag():
    """With an inner core, the diagnostics give the outer-core mass fraction of each element
    and whether the liquid is past its eutectic between the boundary and the CMB; for S the
    excess is largest at the boundary, so the flag is the status there."""
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.03, 'D_S': 0.0})
    p, m_c = budget.profiles, _core_mass(budget)
    seen = set()
    for t_cmb in (budget.t_onset + 5.0, budget.t_onset - 2.0, _t_at_outer(budget, 0.3)):
        diag = CoreModule(budget, t_cmb=t_cmb).diagnostics()
        radius = float(budget.r_icb(t_cmb))
        x = 1.0 - float(p.enclosed_mass(radius)) / m_c
        np.testing.assert_allclose(diag['core_w_S_oc'], _closed_form(0.03, 0.0, x), rtol=1e-12)
        assert diag['core_w_O_oc'] == 0.0
        status = budget.melting_curve.status(
            float(p.pressure(radius)), {'S': diag['core_w_S_oc']}
        )
        assert diag['core_past_eutectic'] is bool(status['past_eutectic'])
        seen.add(diag['core_past_eutectic'])
    assert seen == {False, True}


def test_the_eutectic_status_reads_a_given_composition():
    """``status`` takes a composition as ``t_melt`` does: an S fraction past the eutectic is
    flagged although the instance holds 1 wt% S."""
    curve = AlloyLiquidus({'S': 0.01})
    assert not bool(curve.status(200e9)['past_eutectic'])
    assert bool(curve.status(200e9, {'S': 0.5})['past_eutectic'])


@pytest.mark.parametrize('key', ['light_element_fraction', 'depression'])
def test_the_iron_depression_keys_are_refused_with_an_alloy(key):
    """An alloy holds its light elements in ``w_*``, so a depression key of the iron curve off 0
    is refused with ``'alloy'``; 0 and None pass, and the quadratic coefficients, which a config
    surface always carries, are accepted and not used."""
    budget, err = _build({'melting_curve': 'alloy', 'w_S': 0.01, key: 0.1})
    assert budget is None and err is not None and key in err and "= 'iron'" in err, err
    for value in (None, 0.0):
        budget = _make({'melting_curve': 'alloy', 'w_S': 0.01, key: value})
        assert budget.melting_curve.composition['S'] == 0.01
    quadratic = {'t_m0': 2677.0, 't_m1': 2.95e-12, 't_m2': 8.37e-25}
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.01, **quadratic})
    assert budget.t_onset == _make({'melting_curve': 'alloy', 'w_S': 0.01}).t_onset


@pytest.mark.parametrize('key', D_KEYS + BETA_KEYS + W_KEYS)
def test_alloy_keys_need_the_alloy_curve(key):
    """The mass fractions, D and beta act through the alloy; a value other than the default with
    another curve is refused, a boolean equal to the default too, and None (an unset field of a
    config surface) passes."""
    default = 1.0 if key.startswith('D_') else 0.0
    other = 0.5
    budget, err = _build({'melting_curve': 'iron', key: other})
    assert budget is None and err is not None and key in err and "= 'alloy'" in err, err
    plain = _make({'melting_curve': 'iron'})
    for value in (None, default):
        budget = _make({'melting_curve': 'iron', key: value})
        assert not budget.enriched and budget.t_onset == plain.t_onset
    budget, err = _build({'melting_curve': 'iron', key: default == 1.0})
    assert budget is None and err is not None and key in err and "= 'alloy'" in err, err


def _uniform_budget(**kwargs):
    return CoreEnergyBudget(
        _UniformCore(alpha=5e-6),
        AlloyLiquidus({'S': 0.01}),
        ds_fusion=170.0,
        icn_width=10.0,
        **kwargs,
    )


def test_the_budget_refuses_the_fixed_light_element_term_with_an_alloy():
    """An alloy carries its light elements in its composition, so the budget itself, not only
    the builder, refuses a nonzero ``alpha_c`` or ``c_light`` with an alloy curve."""
    for extra in ({'alpha_c': 0.8}, {'c_light': 0.05}, {'alpha_c': 0.8, 'c_light': 0.05}):
        err = _raised(lambda e=extra: _uniform_budget(partition={'S': 0.8}, **e))
        assert err is not None and 'one gravitational model' in err, (extra, err)


def test_the_budget_refuses_partition_and_expansivity_without_an_alloy():
    """The budget itself, not only the builder, refuses a D below 1 or a beta above 0 with a
    curve that has no composition, by name and as a ValueError; the defaults pass."""

    def iron(**kwargs):
        return CoreEnergyBudget(
            _UniformCore(alpha=5e-6),
            IronMeltingCurve(),
            ds_fusion=170.0,
            icn_width=10.0,
            **kwargs,
        )

    for kwargs in ({'partition': {'S': 0.5}}, {'expansivity': {'S': 0.5}}):
        try:
            iron(**kwargs)
            err = None
        except Exception as exc:  # a crash of another type is a failure, not a refusal
            err = exc
        assert isinstance(err, ValueError), (kwargs, err)
        assert 'only with an AlloyLiquidus' in str(err), (kwargs, err)
    assert not iron(partition={'S': 1.0}, expansivity={'S': 0.0}).enriched


def test_a_coefficient_for_an_unknown_element_is_refused():
    """A partition or expansivity key outside the alloy elements is refused by name."""
    for kwargs in ({'partition': {'Mg': 0.5}}, {'expansivity': {'Mg': 0.5}}):
        err = _raised(lambda k=kwargs: _uniform_budget(**k))
        assert err is not None and 'unknown light elements' in err and 'Mg' in err, err


def test_an_enriching_alloy_with_almost_no_iron_is_refused():
    """The outer-core floor needs a bulk light-element sum below ``OUTER_SUM_MAX``; an enriching
    alloy at or above it is refused, the same alloy without enrichment is built."""
    budget, err = _build({'melting_curve': 'alloy', 'w_H': 0.9999995, 'D_H': 0.0})
    assert budget is None and err is not None and f'below {OUTER_SUM_MAX}' in err, err
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.9999995})
    assert not budget.enriched and budget.melting_curve.composition['H'] == 0.9999995


@pytest.mark.parametrize('bad', [-1.0, float('nan')])
def test_a_negative_or_nan_gravitational_capacity_is_refused(bad, monkeypatch):
    """The guard reads the gravitational capacity of the most enriched row of a call and refuses
    a negative or NaN value; the same row with the real capacity passes."""
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.01, 'D_S': 0.8, 'beta_S': 0.5})
    t_cmb = _t_at_outer(budget, 0.5)
    assert _raised(lambda: refuse_unmodelled_regime(budget, [t_cmb])) is None
    monkeypatch.setattr(budget, 'gravitational_batch', lambda t: np.full(np.shape(t), bad))
    err = _raised(lambda: refuse_unmodelled_regime(budget, [t_cmb]))
    assert err is not None and 'negative gravitational capacity' in err, err


def test_the_density_bound_of_an_unenriched_alloy_names_its_terms():
    """The density factor bound holds for the bulk composition too: 5 wt% H with the beta of
    the Zalmoxis density law and D_H = 1 is refused above the onset, the message naming each
    term to 3 significant digits (a small Si term too); 1 wt% H is accepted."""
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.05, 'beta_H': 7.0 / 0.975})
    assert not budget.enriched
    err = _raised(lambda: refuse_unmodelled_regime(budget, [budget.t_onset + 50.0]))
    assert err is not None and 'density factor' in err and "'H': 0.359" in err, err
    small = {'melting_curve': 'alloy', 'w_H': 0.05, 'beta_H': 7.0 / 0.975, 'w_Si': 4e-5}
    budget = _make({**small, 'beta_Si': 0.73})
    err = _raised(lambda: refuse_unmodelled_regime(budget, [budget.t_onset + 50.0]))
    assert err is not None and "'Si': 2.92e-05" in err, err
    budget = _make({'melting_curve': 'alloy', 'w_H': 0.01, 'beta_H': 7.0 / 0.975})
    refuse_unmodelled_regime(budget, [budget.t_onset + 50.0])


def test_a_coefficient_of_an_element_the_alloy_lacks_changes_nothing():
    """D and beta act through the mass fraction of their element: with ``w_S`` unset, ``D_S``
    and ``beta_S`` off their defaults leave the budget unenriched, with the onset and the
    capacity of the alloy without them."""
    base = _make({'melting_curve': 'alloy', 'w_O': 0.01})
    with_s = _make({'melting_curve': 'alloy', 'w_O': 0.01, 'D_S': 0.5, 'beta_S': 0.8})
    assert not with_s.enriched and with_s.t_onset == base.t_onset
    t_cmb = base.t_onset - 5.0
    assert float(with_s.effective_capacity(t_cmb)) == float(base.effective_capacity(t_cmb))


def test_a_stratified_core_refuses_enrichment():
    """The closed form assumes the whole outer core mixes; a stable layer at the top holds part
    of it apart, so partition below 1 with stratification is refused."""
    budget, err = _build(
        {
            'melting_curve': 'alloy',
            'w_S': 0.02,
            'D_S': 0.8,
            'stratification': True,
            'k_core': 40.0,
        }
    )
    assert budget is None and err is not None, err
    assert "['D_S']" in err and 'stratification = true' in err, err
    budget = _make(
        {'melting_curve': 'alloy', 'w_S': 0.02, 'stratification': True, 'k_core': 40.0}
    )
    assert budget.stratification and not budget.enriched


_D = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
_BETA = st.floats(min_value=0.0, max_value=5.0, allow_nan=False)


@settings(max_examples=25, deadline=None)
@given(
    st.fixed_dictionaries(
        {}, optional={**{k: _D for k in D_KEYS}, **{k: _BETA for k in BETA_KEYS}}
    )
)
def test_valid_partition_and_expansivity_values_are_kept(keys):
    """Each valid D in [0, 1] and beta >= 0 reaches the budget as given; an unset D is 1 and an
    unset beta is 0."""
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.02, **keys})
    for el in ELEMENTS:
        assert float(budget.partition[el]) == float(keys.get(f'D_{el}', 1.0))
        assert float(budget.expansivity[el]) == float(keys.get(f'beta_{el}', 0.0))


_BAD = st.sampled_from([float('nan'), float('inf'), True, '0.5', -1e-12])


@settings(max_examples=25, deadline=None)
@given(key=st.sampled_from(D_KEYS + BETA_KEYS), bad=_BAD)
def test_an_invalid_partition_or_expansivity_value_is_refused(key, bad):
    """A non-finite, boolean, quoted or negative value is refused, naming the key."""
    budget, err = _build({'melting_curve': 'alloy', 'w_S': 0.02, key: bad})
    assert budget is None
    assert err is not None and f'{key} must be' in err, err


@pytest.mark.parametrize('key', D_KEYS)
def test_a_partition_coefficient_above_one_is_refused(key):
    """A partition coefficient is a solid/liquid ratio in [0, 1]: one float above 1 is refused
    and the message names the key."""
    budget, err = _build({'melting_curve': 'alloy', 'w_S': 0.02, key: 1.0 + 1e-12})
    assert budget is None
    assert err is not None and key in err and '[0, 1]' in err, err


_G = 6.674e-11


class _UniformCore:
    """Uniform-density core with the closed forms of linear gravity: ``psi = (2/3) pi G rho
    (r^2 - r_cmb^2)``, hydrostatic pressure and an adiabat ``d ln T / dr = -alpha g / c_p``."""

    def __init__(self, rho=11000.0, r_cmb=R_CMB, p_cmb=P_CMB, alpha=1.35e-5, c_p=840.0):
        self.rho, self.r_cmb, self.p_cmb, self.alpha, self.c_p = rho, r_cmb, p_cmb, alpha, c_p
        self.k = 2.0 / 3.0 * jnp.pi * _G * rho  # psi = k (r^2 - r_cmb^2)

    def density(self, r):
        return self.rho * jnp.ones_like(jnp.asarray(r, dtype=float))

    def enclosed_mass(self, r):
        return 4.0 / 3.0 * jnp.pi * self.rho * jnp.asarray(r, dtype=float) ** 3

    def potential(self, r):
        return self.k * (jnp.asarray(r, dtype=float) ** 2 - self.r_cmb**2)

    def pressure(self, r):
        return self.p_cmb + self.rho * self.k * (
            self.r_cmb**2 - jnp.asarray(r, dtype=float) ** 2
        )

    def adiabat(self, r, t_cmb):
        lift = (
            self.alpha * self.k * (self.r_cmb**2 - jnp.asarray(r, dtype=float) ** 2) / self.c_p
        )
        return t_cmb * jnp.exp(lift)

    def t_cen(self, t_cmb):
        return self.adiabat(0.0, t_cmb)


def _released_reference(core, elements, radius):
    """Gravitational energy [J] released from onset to a boundary at ``radius``: the integral over
    the boundary radius of ``[int_oc rho psi dV - M_oc psi(r)] 4 pi r^2 rho / M_oc sum_i beta_i
    (1 - D_i) c_i(M_ic)`` by adaptive QUADPACK quadrature (``scipy.integrate.quad``, relative
    accuracy 1e-13), from the closed forms of the uniform core."""
    from scipy.integrate import quad

    rho, rc, k = float(core.rho), float(core.r_cmb), float(core.k)
    m_c = 4 * math.pi * rho * rc**3 / 3

    def integrand(r):
        m_oc = m_c - 4 * math.pi * rho * r**3 / 3
        shell = 4 * math.pi * rho * k * ((rc**5 - r**5) / 5 - rc**2 * (rc**3 - r**3) / 3)
        moment = shell - m_oc * k * (r**2 - rc**2)
        x = m_oc / m_c
        rejected = sum(b * (1 - d) * c0 * x ** (d - 1) for c0, d, b in elements)
        return moment * 4 * math.pi * r**2 * rho / m_oc * rejected

    value, error = quad(integrand, 0.0, float(radius), epsabs=0.0, epsrel=1e-13, limit=200)
    assert error <= 1e-12 * abs(value)
    return value


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_released_gravitational_energy_matches_an_independent_quadrature(validation_plot):
    """On a uniform core, the code's capacity integrated over the CMB temperature from the
    onset (Gauss-Legendre in u = sqrt(T_onset - T), 96 nodes) equals an adaptive integral of the
    same law over the boundary radius, to 1e-8 relative, for H (D 0.7) and N (D 0). These leave the
    liquidus at pure iron, whose smooth slope the u rule resolves; the composition term of the
    liquidus is the subject of the boundary-sensitivity test. The radius integral does not use the code's quadrature panel
    or its boundary sensitivity."""
    # A flat adiabat (alpha 5e-6) keeps r_icb ~ (T_onset - T)^(1/2), which the u rule resolves.
    core = _UniformCore(alpha=5e-6)
    elements = {'H': (0.01, 0.7, 1.0), 'N': (0.01, 0.0, 0.5)}
    budget = CoreEnergyBudget(
        core,
        AlloyLiquidus({el: v[0] for el, v in elements.items()}),
        ds_fusion=170.0,
        icn_width=10.0,
        partition={el: v[1] for el, v in elements.items()},
        expansivity={el: v[2] for el, v in elements.items()},
    )
    capacity = jax.jit(jax.vmap(budget.gravitational_capacity))
    nodes, weights = np.polynomial.legendre.leggauss(96)
    m_c = float(core.enclosed_mass(R_CMB))
    rows = []
    for outer in (0.99, 0.9, 0.7, 0.5):
        t_end = _t_at_outer(budget, outer)
        assert int(crystallization_regime(budget, t_end)) == REGIME_BOTTOM_UP
        span = math.sqrt(budget.t_onset - t_end)
        u = 0.5 * span * (nodes + 1.0)
        code = (
            0.5
            * span
            * float(np.sum(weights * np.asarray(capacity(budget.t_onset - u**2)) * 2 * u))
        )
        radius = float(budget.r_icb(t_end))
        ref = _released_reference(core, elements.values(), radius)
        np.testing.assert_allclose(code, ref, rtol=1e-8, atol=0)
        rows.append((t_end, 1.0 - float(core.enclosed_mass(radius)) / m_c, code, ref))
    validation_plot(
        lambda: _capacity_figure(budget, elements, rows), 'core_alloy_enrichment_qg'
    )


def _capacity_figure(budget, elements, rows):
    """C_g against T_cmb with the enriched outer core and with the bulk composition, and the
    relative difference of the released energy against the adaptive reference."""
    import matplotlib.pyplot as plt

    # dense near the onset, where C_g rises as (T_onset - T)^(1/2)
    t = budget.t_onset - (budget.t_onset - rows[-1][0]) * np.linspace(0.005, 1.0, 80) ** 2
    c_g = np.array([float(budget.gravitational_capacity(v)) for v in t])
    m_c = float(budget.profiles.enclosed_mass(R_CMB))
    outer = np.array(
        [1.0 - float(budget.profiles.enclosed_mass(budget.r_icb(v))) / m_c for v in t]
    )
    enriched = sum(b * (1 - d) * c0 * outer ** (d - 1) for c0, d, b in elements.values())
    bulk = sum(b * (1 - d) * c0 for c0, d, b in elements.values())
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True)
    top.plot(t, c_g, label='enriched outer core')
    top.plot(t, c_g * bulk / enriched, '--', label='bulk composition')
    top.set(ylabel=r'$C_g$ [J/K]')
    top.legend(loc='lower left')
    t_rows = np.array([r[0] for r in rows])
    rel = np.array([abs(r[2] - r[3]) / abs(r[3]) for r in rows])
    bottom.semilogy(t_rows, np.maximum(rel, 1e-12), 'o', label='difference, floor 1e-12')
    bottom.axhline(1e-8, color=plt.rcParams['text.color'], ls=':', label='tolerance 1e-8')
    bottom.set(xlabel='CMB temperature [K]', ylabel='Energy: code vs reference')
    bottom.set_ylim(1e-13, 1e-6)
    bottom.legend(loc='center right')
    fig.tight_layout()
    return fig


NODE_STEP = 5e9  # [Pa] node spacing of the Fe-O tables


def _boundary_pressure(budget, t_cmb):
    return float(budget.profiles.pressure(budget.r_icb(t_cmb)))


def _node_crossing(budget, below_onset=55.0):
    """The Fe-O table node [Pa] next below the boundary pressure ``below_onset`` K under the
    onset, and the CMB temperature [K] where the boundary pressure falls to it (root search)."""
    t0 = budget.t_onset - below_onset
    node = NODE_STEP * math.floor(_boundary_pressure(budget, t0) / NODE_STEP)
    return node, brentq(
        lambda t: _boundary_pressure(budget, t) - node, budget.t_freeze, t0, xtol=1e-13
    )


NODE_ALLOYS = {'enriched': O_H_PARTITION, 'all D = 1': {}}


@pytest.mark.reference_pinned
def test_the_heat_change_across_a_table_node_equals_the_sum_of_its_two_sides(validation_plot):
    """The linear Fe-O tables step the liquidus slope at each node, and with it the boundary
    capacity (measured 0.345 % lower on the cold side at 295 GPa enriched, 0.393 % at 285 GPa
    with all D = 1); a span across the node gives the sum of its 2 sides, cut at the node by an
    independent root search, to 1e-12."""
    cases = {}
    for name, partition in NODE_ALLOYS.items():
        budget = _make({**O_SI_H_ALLOY, **partition})
        node, t_node = _node_crossing(budget)
        below, above = (float(budget.effective_capacity(t_node + s)) for s in (-1e-6, 1e-6))
        assert abs(below / above - 1.0) > 1e-3
        misses = []
        for width in (0.2, 1.0):
            a, b = t_node + 0.5 * width, t_node - 0.5 * width
            assert node - NODE_STEP < _boundary_pressure(budget, b) < node
            assert node < _boundary_pressure(budget, a) < node + NODE_STEP
            split = budget.heat_change(a, t_node - a) + budget.heat_change(t_node, b - t_node)
            whole = budget.heat_change(a, b - a)
            assert whole == pytest.approx(split, rel=1e-12, abs=0.0)
            misses.append(abs(whole - split) / abs(split))
        cases[name] = (budget, node, t_node, above, misses)
    validation_plot(lambda: _node_step_figure(cases), 'core_alloy_node_step')


@pytest.mark.parametrize(
    'alloy, node',
    [({'w_S': 0.02, 'D_S': 0.8}, 185e9), ({'w_C': 0.01, 'D_C': 0.8}, 205e9)],
    ids=['S', 'C'],
)
def test_a_heat_change_across_an_s_or_c_table_node_is_split_there(alloy, node):
    """The S and C composition tables are linear between nodes below their end join, so the
    capacity steps at a node there (2.2 % for S at 185 GPa, 5.7 % for C at 205 GPa); a span
    across the node holds 1 cut and gives the sum of its 2 sides to 1e-12."""
    budget = _make({'melting_curve': 'alloy', **alloy})
    assert node in node_pressures(budget.melting_curve.composition)
    t_node = brentq(
        lambda t: _boundary_pressure(budget, t) - node,
        budget.t_freeze + 1e-3,
        budget.t_onset - 1e-3,
        xtol=1e-13,
    )
    below, above = (float(budget.effective_capacity(t_node + s)) for s in (-1e-6, 1e-6))
    assert abs(below / above - 1.0) > 1e-2, below / above - 1.0
    kinks = np.asarray(budget._kinks)
    for width in (0.2, 1.0):
        a, b = t_node + 0.5 * width, t_node - 0.5 * width
        refuse_unmodelled_regime(budget, [a, b])
        assert np.count_nonzero((kinks > b) & (kinks < a)) == 1
        split = budget.heat_change(a, t_node - a) + budget.heat_change(t_node, b - t_node)
        assert budget.heat_change(a, b - a) == pytest.approx(split, rel=1e-12, abs=0.0)


def test_the_node_pressures_hold_the_table_nodes_and_range_ends_of_each_element():
    """Fe-O gives its composition and temperature nodes, S and C their composition nodes up to
    the end join; each list holds the ends of the data range and nothing outside it, and the
    union is sorted and unique in Pa; an alloy without S, C or O has none."""
    data = _data()
    for el in DEPRESSING:
        lo, hi = data['range'][el]
        nodes = node_pressures({el: 0.01}) / 1e9
        assert nodes.size >= 2 and np.all(np.diff(nodes) > 0.0), nodes
        assert nodes[0] == lo and nodes[-1] == hi
        table = data['composition'][el][:, 0]
        if el == 'O':
            table = np.r_[table, data['t_o'][:, 0]]
        else:
            join = data['joins'][el][0][0]
            assert table.max() > join and np.all(nodes[nodes < hi] <= join)
            table = table[table <= join]
        expected = np.unique(np.r_[table[(table >= lo) & (table <= hi)], lo, hi])
        np.testing.assert_array_equal(nodes, expected)
    both = node_pressures({'S': 0.01, 'O': 0.01})
    np.testing.assert_array_equal(
        both, np.union1d(node_pressures({'S': 0.01}), node_pressures({'O': 0.01}))
    )
    assert node_pressures({'Si': 0.04, 'H': 0.01}).size == 0


def _node_step_figure(cases):
    """The boundary capacity over 0.2 K across a liquidus table node for each alloy, and the
    relative miss of the whole heat change against the sum of its 2 sides."""
    import matplotlib.pyplot as plt

    dt = np.linspace(-0.1, 0.1, 41)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(6.4, 5.6), height_ratios=(2, 1))
    for i, (name, (budget, node, t_node, above, misses)) in enumerate(cases.items()):
        c = np.array([float(budget.effective_capacity(t_node + v)) for v in dt])
        c[dt == 0.0] = np.nan  # break the line at the step
        (line,) = top.plot(dt, 100.0 * (c / above - 1.0), label=f'{name}, {node / 1e9:.0f} GPa')
        # floor far above round-off, so the plot data are equal on every machine
        bottom.semilogy(
            np.array([0.2, 1.0]) + 0.04 * (i - 0.5),
            np.maximum(misses, 3e-13),
            'o',
            color=line.get_color(),
            label=name,
        )
    top.set(xlabel='CMB minus node temperature [K]', ylabel='Capacity change [%]')
    top.legend(loc='center left')
    bottom.axhline(1e-12, color=plt.rcParams['text.color'], ls=':', label='tolerance 1e-12')
    bottom.set(xlabel='Span width [K]', ylabel='Whole vs split', xticks=[0.2, 1.0])
    bottom.set_xlim(0.0, 1.2)
    bottom.set_ylim(1e-13, 1e-10)
    bottom.set_yticks([3e-13, 1e-12])
    bottom.set_yticklabels(['floor 3e-13', '1e-12'])
    bottom.minorticks_off()
    bottom.legend(loc='upper right', ncol=3, fontsize='small')
    fig.tight_layout()
    return fig


def test_a_span_without_a_table_node_keeps_its_heat_change():
    """Between 2 nodes the heat change is that of the budget without node cuts, bit for bit; a
    budget with the iron curve has no cuts."""
    budget = _make({**O_SI_H_ALLOY, **O_H_PARTITION})
    plain = _make({**O_SI_H_ALLOY, **O_H_PARTITION})
    plain.__dict__['_kinks'] = np.empty(0)
    node, t_node = _node_crossing(budget)
    assert budget._kinks.size > 0 and np.min(np.abs(budget._kinks - t_node)) < 1e-9
    a, b = t_node - 0.1, t_node - 0.3
    assert (
        node - NODE_STEP < _boundary_pressure(budget, b) < _boundary_pressure(budget, a) < node
    )
    assert budget.heat_change(a, b - a) == plain.heat_change(a, b - a)
    assert _make({})._kinks.size == 0


# At this alpha the core grows from the centre where the outer core reaches the eutectic.
EUTECTIC_ALLOY = {
    'melting_curve': 'alloy',
    'w_S': 0.03,
    'D_S': 0.0,
    'beta_S': 0.5,
    'alpha': 1e-7,
}


def _past_eutectic(budget, t_cmb, at_cmb=False):
    """Whether the outer core of ``t_cmb`` is past the eutectic at the pressure of the inner-core
    boundary, or of the CMB with ``at_cmb``."""
    p = budget.profiles
    radius = float(budget.r_icb(t_cmb))
    liquid = {
        el: float(c) for el, c in budget.composition(float(p.enclosed_mass(radius))).items()
    }
    pressure = p.p_cmb if at_cmb else float(p.pressure(radius))
    return bool(budget.melting_curve.status(pressure, liquid)['past_eutectic'])


def _crossing(budget):
    """The CMB temperature [K] at which the outer core reaches the eutectic, found from the
    eutectic status at the boundary."""
    t = budget.t_onset - np.geomspace(0.01, budget.t_onset - budget.t_freeze, 60)
    past = [_past_eutectic(budget, x) for x in t]
    k = past.index(True)
    assert not any(past[:k]) and all(past[k:])
    return brentq(
        lambda x: _past_eutectic(budget, x) - 0.5,
        t[k],
        t[k - 1],
        xtol=1e-12,
        rtol=4 * np.finfo(float).eps,
    )


# 14 wt% O with all D = 1 reaches the Fe-O eutectic at 237.9 GPa; at this alpha the core grows
# from the centre there.
FIXED_EUTECTIC_ALLOY = {'melting_curve': 'alloy', 'w_O': 0.14, 'alpha': 1e-7}


@pytest.fixture(
    scope='module', params=[EUTECTIC_ALLOY, FIXED_EUTECTIC_ALLOY], ids=['enriched-S', 'fixed-O']
)
def eutectic_crossing(request):
    """An alloy and the CMB temperature [K] at which the liquid at its inner-core boundary reaches
    the eutectic: an enriching S alloy, and an O alloy of fixed composition whose boundary
    pressure falls to the eutectic pressure."""
    budget = _make(request.param)
    return budget, _crossing(budget)


def test_the_eutectic_crossing_at_the_boundary_is_a_kink(eutectic_crossing):
    """The composition clamp of the liquidus starts where the liquid at the boundary reaches the
    eutectic, with or without enrichment, so the boundary capacity has a kink there, which
    ``_kinks`` holds."""
    budget, crossing = eutectic_crossing
    assert budget.t_freeze < crossing < budget.t_onset
    assert np.min(np.abs(budget._kinks - crossing)) < 1e-9


def test_the_alloy_grows_from_the_centre_at_its_eutectic_crossing(eutectic_crossing):
    """Within 1 K on both sides of its crossing the alloy grows from the centre, so its kink and
    split checks run on states the budget accepts."""
    budget, crossing = eutectic_crossing
    for t_cmb in (crossing + 1.0, crossing + 0.5, crossing - 0.5, crossing - 1.0):
        assert int(crystallization_regime(budget, t_cmb)) == REGIME_BOTTOM_UP, t_cmb


@pytest.mark.parametrize('span', [0.002, 0.2, 1.0])
def test_a_heat_change_across_the_eutectic_crossing_is_split_there(eutectic_crossing, span):
    """The heat change across the crossing equals the sum of its 2 parts at the crossing, to
    1e-10 of it plus the heat of 4 float spacings of the temperature, by which the changes of
    the parts round, and of the capacity step there over 3e-11 K, about 3 times the largest
    measured gap between the crossing and the kink (9e-12 K)."""
    budget, crossing = eutectic_crossing
    a, b = crossing + 0.5 * span, crossing - 0.5 * span
    whole = budget.heat_change(a, b - a)
    split = budget.heat_change(a, crossing - a) + budget.heat_change(crossing, b - crossing)
    capacity = [float(budget.effective_capacity(t)) for t in (a, b)]
    rounding = 4.0 * float(np.spacing(crossing)) * max(capacity)
    rounding += 3e-11 * abs(capacity[0] - capacity[1])
    assert abs(whole - split) < 1e-10 * abs(split) + rounding, (whole, split, rounding)


def test_the_state_before_an_eutectic_crossing_is_refused_as_snow():
    """Before its outer core reaches the eutectic, an enriching S alloy is in the snow regime and
    refused; past the crossing it grows from the centre."""
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.01, 'D_S': 0.3, 'beta_S': 0.5})
    crossing = _crossing(budget)
    assert int(crystallization_regime(budget, crossing + 0.5)) == REGIME_SNOW
    with pytest.raises(ValueError, match='snow'):
        refuse_unmodelled_regime(budget, [crossing + 0.5])
    assert int(crystallization_regime(budget, crossing - 0.5)) == REGIME_BOTTOM_UP
    refuse_unmodelled_regime(budget, [crossing - 0.5])


def test_an_enriched_core_at_its_freeze_out_is_refused_with_liquid_left():
    """At its freeze-out temperature an enriched core still holds liquid, whose latent heat the
    budget does not book: the guard refuses a state at or below it and accepts one 1e-3 K above;
    the same alloy without enrichment is accepted at its freeze-out."""
    budget = _make({**O_SI_H_ALLOY, **O_H_PARTITION})
    assert budget.enriched
    outer = _outer_fraction(budget, budget.t_freeze - 1e-3)
    assert outer > 5.0 * budget.outer_floor, outer
    for t_cmb in (budget.t_freeze, budget.t_freeze - 1e-3):
        with pytest.raises(ValueError, match='freeze-out'):
            refuse_unmodelled_regime(budget, [t_cmb])
    refuse_unmodelled_regime(budget, [budget.t_freeze + 1e-3])
    fixed = _make(O_SI_H_ALLOY)
    assert not fixed.enriched
    refuse_unmodelled_regime(fixed, [fixed.t_freeze])


def test_the_freeze_out_of_an_enriched_core_reads_the_floor_composition():
    """The freeze-out temperature of an enriched core is the liquidus at the CMB of the outer
    core at its floor, where the light elements sum to 1 - 1e-6; for the O-Si-H alloy it is
    3232.87 K, 894 K below the liquidus of the bulk composition there."""
    budget = _make({**O_SI_H_ALLOY, **O_H_PARTITION})
    floor = budget.outer_composition(budget.outer_floor)
    assert sum(float(v) for v in floor.values()) == pytest.approx(1.0 - 1e-6, rel=1e-12)
    bulk, curve, p_cmb = (
        budget.melting_curve.composition,
        budget.melting_curve,
        budget.profiles.p_cmb,
    )
    d = {el: O_H_PARTITION.get(f'D_{el}', 1.0) for el in bulk}

    def law(y):  # the closed form at an outer-core fraction exp(y), by hand
        return {el: bulk[el] * math.exp((d[el] - 1.0) * y) for el in bulk}

    y = brentq(lambda y: sum(law(y).values()) - (1.0 - 1e-6), -60.0, 0.0, xtol=1e-14)
    assert budget.t_freeze == pytest.approx(float(curve.t_melt(p_cmb, law(y))), rel=1e-9)
    assert budget.t_freeze == pytest.approx(3232.87, abs=0.01)
    assert float(curve.t_melt(p_cmb)) - budget.t_freeze > 890.0


def test_hydrogen_enrichment_brings_the_freeze_out_to_the_s_eutectic():
    """With 2 wt% S and 1 wt% H the core freezes out at 3924.76 K with D_H = 1; with D_H = 0.7
    its outer core at the floor holds 98 wt% H, so S is 1 on the basis without H and N, and the
    freeze-out is the Fe-S eutectic temperature at the CMB, 2681.01 K."""
    plain = _make({'melting_curve': 'alloy', 'w_S': 0.02, 'w_H': 0.01})
    assert not plain.enriched and plain.t_freeze == pytest.approx(3924.76, abs=0.01)
    budget = _make({'melting_curve': 'alloy', 'w_S': 0.02, 'w_H': 0.01, 'D_H': 0.7})
    assert float(budget.outer_composition(budget.outer_floor)['H']) == pytest.approx(
        0.98, abs=1e-5
    )
    t_e = float(eutectic('S', budget.profiles.p_cmb)[0])
    assert t_e == pytest.approx(2681.01, abs=0.01)
    assert budget.t_freeze == pytest.approx(t_e, rel=1e-9)


O_ALLOY = {'melting_curve': 'alloy', 'w_O': 0.05, 'D_O': 0.0}


def _cmb_crossing(budget):
    """The CMB temperature [K] at which the outer core reaches its eutectic at the CMB pressure,
    from the eutectic status there (root search between the freeze-out and the onset)."""
    return brentq(
        lambda t: _past_eutectic(budget, t, at_cmb=True) - 0.5,
        budget.t_freeze + 1e-3,
        budget.t_onset - 1e-3,
        xtol=1e-10,
    )


@pytest.mark.parametrize(
    'alloy', [O_ALLOY, {**O_SI_H_ALLOY, **O_H_PARTITION}], ids=['O', 'O-Si-H']
)
def test_an_outer_core_past_its_eutectic_at_the_cmb_is_flagged(alloy):
    """The O eutectic fraction rises with pressure, so an O-enriched outer core reaches it first
    at the CMB. The state stays accepted (eutectic hold), and the flag reads the largest excess
    between the inner-core boundary and the CMB, not only the boundary."""
    budget = _make(alloy)
    crossing = _cmb_crossing(budget)
    assert crossing > budget.t_freeze + 10.0, crossing - budget.t_freeze
    for t_cmb, flag in ((crossing + 0.5, False), (crossing - 0.5, True)):
        assert not _past_eutectic(budget, t_cmb)
        refuse_unmodelled_regime(budget, [t_cmb])
        assert CoreModule(budget, t_cmb=t_cmb).diagnostics()['core_past_eutectic'] is flag


def test_the_cmb_eutectic_crossing_leaves_the_effective_capacity_smooth():
    """The liquidus at the boundary does not reach the eutectic at the CMB-first crossing, so
    the effective capacity has no step there and the heat change needs no cut: over 1e-6 K on
    each side it changes by less than 1e-8 (a table node steps it by about 3e-3)."""
    budget = _make(O_ALLOY)
    crossing = _cmb_crossing(budget)
    below, above = (float(budget.effective_capacity(crossing + s)) for s in (-1e-6, 1e-6))
    assert abs(below / above - 1.0) < 1e-8, below / above - 1.0
    assert not np.any(np.abs(np.asarray(budget._kinks) - crossing) < 1.0)
