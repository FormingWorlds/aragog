"""Unit tests of the falling-crystal core model (``aragog.core.iron_snow``) on small columns.

The column is a set of shells from the centre with fixed masses. Each knot gives the freezing
composition of every shell; :func:`advance` moves the column to the fixed point of the rules at
that knot: the front step on the lowest liquid shell, the sweep from the top (crystallisation in
the mixed layer up to the first hot shell, zone shells on their freezing composition, rain that
melts in the nearest liquid below or joins the inner core), mixing, and the volume rule. The
tests check each rule on a column whose result follows by hand, the inversion of the liquidus,
and the refusals of the factory.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from aragog.core import iron_snow as snow
from aragog.core.alloy import AlloyLiquidus, eutectic
from aragog.core.melting import IronMeltingCurve
from aragog.core.module import build_core_module_budget
from aragog.solver import cvode
from tests.conftest import assert_legend_clear, opaque_legend

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_CMB, P_CMB = 3480e3, 136e9
PROFILE = dict(rho_cen=12500.0, length_scale=7200e3, alpha=1.35e-5, c_p=840.0)
FALL = {
    'melting_curve': 'alloy',
    'w_S': 0.02,
    'D_S': 0.0,
    'beta_S': 0.5,
    'latent_heat': 7.0e5,
    'freezing': 'fall',
}


def _make(params):
    return build_core_module_budget({**PROFILE, **params}, r_cmb=R_CMB, p_cmb_fallback=P_CMB)


def _column(mass, x0):
    """An all-liquid column of uniform composition ``x0``; potential rises to 0 at the top."""
    mass = np.asarray(mass, dtype=float)
    psi = -1.0e6 * np.arange(mass.size)[::-1].astype(float)
    return snow.Column(mass, psi, x0)


def _single_front(mass, x_on, sulfur):
    """Inner-core mass of the single front on shells: shells freeze from the centre while the
    mixed liquid above is below the freezing composition of the shell, the last one in part."""
    total, m_ic, q = float(np.sum(mass)), 0.0, 0.0
    for dm, f in zip(mass, x_on):
        if f <= 0.0 or sulfur / (total - m_ic) >= f:
            break
        m_ic = min(total - sulfur / f, q + dm)
        q += dm
        if m_ic < q:
            break
    return m_ic


def _invariants(col, s0, m0):
    """Each shell holds its mass, no liquid lies inside the inner core, and Fe and S close."""
    chi = np.clip(col.m_ic - (np.cumsum(col.mass) - col.mass), 0.0, col.mass)
    live = col.kind != snow.SOLID
    np.testing.assert_allclose(col.m[live] + chi[live], col.mass[live], rtol=0, atol=1e-12)
    assert np.all(col.m[~live] == 0.0) and np.all(col.s[~live] == 0.0)
    assert math.isclose(math.fsum(col.s), s0, rel_tol=1e-12)
    assert math.isclose(math.fsum(col.m) + col.m_ic, m0, rel_tol=1e-13)


@pytest.mark.physics_invariant
def test_front_inside_the_base_shell():
    """Liquid above the centre below its freezing composition there: the inner core takes only
    the iron that brings the mixed liquid to that composition, M - S / x_on[0], inside shell 0."""
    col = _column([1.0] * 6, 0.02)
    x_on = np.array([0.021, 0.0205, 0.020, 0.019, 0.018, 0.017])
    snow.advance(col, x_on)
    expected = 6.0 - 0.12 / 0.021
    assert col.m_ic == pytest.approx(expected, rel=1e-13)
    assert 0.0 < col.m_ic < 1.0  # inside the base shell, not a whole shell
    np.testing.assert_allclose(col.s / col.m, 0.021, rtol=1e-13)
    assert col.m_ic == pytest.approx(_single_front(col.mass, x_on, 0.12), rel=1e-13)
    _invariants(col, 0.12, 6.0)


@pytest.mark.physics_invariant
def test_front_freezes_whole_shells_then_part():
    """A large freezing composition at the centre freezes shell 0 whole; its sulfur goes to the
    liquid above, and shell 1 then freezes in part: inner core 1.2 of 6, liquid x = 0.025."""
    col = _column([1.0] * 6, 0.02)
    x_on = np.array([0.03, 0.025, 0.0205, 0.019, 0.018, 0.017])
    snow.advance(col, x_on)
    assert col.m_ic == pytest.approx(1.2, rel=1e-13)
    assert col.kind[0] == snow.SOLID and col.kind[1] == snow.LIQUID
    np.testing.assert_allclose(col.s[1:] / col.m[1:], 0.025, rtol=1e-13)
    # freezing only to the composition of shell 0 gives 2 shells
    assert abs(col.m_ic - (6.0 - 0.12 / 0.03)) > 0.5
    _invariants(col, 0.12, 6.0)


@pytest.mark.physics_invariant
def test_pure_iron_front_freezes_whole_shells():
    """Without a light element every shell below its melting point freezes whole, in order."""
    col = _column([1.0] * 5, 0.0)
    x_on = np.array([0.01, 0.004, 1e-6, 0.0, 0.0])
    snow.advance(col, x_on)
    assert col.m_ic == 3.0
    assert list(col.kind) == [snow.SOLID] * 3 + [snow.LIQUID] * 2
    _invariants(col, 0.0, 5.0)


def _strip_column():
    """Shell 0 is inner core, shell 1 a zone on its freezing composition 0.031, shells 2 to 6 a
    mixed layer at x = 0.02 whose freezing composition falls outward at shells 4 and 6."""
    col = _column([1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0], 0.02)
    col.kind[0], col.m[0], col.s[0], col.m_ic = snow.SOLID, 0.0, 0.0, 1.0
    col.kind[1], col.s[1] = snow.ZONE, 0.031 * col.m[1]
    x_on = np.array([0.05, 0.031, 0.030, 0.031, 0.025, 0.040, 0.035])
    return col, x_on


@pytest.mark.physics_invariant
def test_a_peak_above_a_zone_ends_at_its_freezing_composition():
    """4 liquid shells at x = 0.02: the first knot leaves a zone on shell 1 over liquid; at the
    second, shell 2 crystallises at its peak over that zone and ends at its F. The peak is the
    base of its liquid run, so its label (liquid or zone) changes neither mass nor composition."""
    col = _column([1.0] * 4, 0.02)
    snow.advance(col, np.array([0.0, 0.021, 0.010, 0.010]))
    assert ''.join('SLZ'[k] for k in col.kind) == 'LZLL'
    f = np.array([0.0, 0.021, 0.025, 0.023])
    snow.advance(col, f)
    assert ''.join('SLZ'[k] for k in col.kind[[0, 1, 3]]) == 'LZL'
    assert col.kind[2] in (snow.LIQUID, snow.ZONE)
    np.testing.assert_allclose(col.s / col.m, [0.009, 0.021, 0.025, 0.025], rtol=0, atol=1e-12)
    assert col.m_ic == 0.0 and np.all(col.s / col.m >= f - snow.END_TOL)
    _invariants(col, 0.08, 4.0)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_layer_reaches_down_to_its_peak(validation_plot):
    """The cold top shell starts a layer down to its peak, shell 5 (F 0.040; shell 4 has 0.025),
    which ends at 0.040 and holds it as a zone. Its iron melts in the liquid below, which then
    settles on the zone composition 0.031 of shell 1 (no shell from 1 to 4 has a higher F), and
    the inner core takes the rest: m_ic = 16 - 2 - (0.41 - 2 * 0.040) / 0.031 = 104 / 31. A layer
    through the whole run to 0.031 gives 6 - 0.1 / 0.031."""
    col, x_on = _strip_column()
    s0, m0 = math.fsum(col.s), math.fsum(col.m) + col.m_ic
    start = col.s[1:] / col.m[1:]
    snow.advance(col, x_on)
    x = col.s[1:] / col.m[1:]
    np.testing.assert_allclose(x, [0.031] * 4 + [0.040] * 2, rtol=0, atol=snow.END_TOL)
    # shells 5 and 6 end up to TOL below 0.040, which moves 2 TOL / 0.031 of iron
    assert col.m_ic == pytest.approx(104.0 / 31.0, rel=0, abs=2.0 * snow.END_TOL / 0.031)
    assert abs(col.m_ic - (6.0 - 0.1 / 0.031)) > 0.5
    assert col.kind[5] == snow.ZONE and col.kind[6] == snow.LIQUID
    _invariants(col, s0, m0)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.2))
        shell = np.arange(1, 7)
        ax.plot(shell, start, 's', mfc='none', ms=7, label='start')
        ax.plot(shell - 0.2, x_on[1:], 'v', ms=7, label='freezing composition F')
        balance = [0.031] * 4 + [0.040] * 2
        ax.plot(shell + 0.2, balance, '_', ms=16, mew=1.5, label='end, sulfur balance')
        ax.plot(shell + 0.2, x, 'o', ms=5, label='end, code')
        ax.set_xlabel('shell')
        ax.set_ylabel('sulfur mass fraction')
        ax.set_ylim(0.015, 0.058)
        opaque_legend(ax, loc='upper center', ncol=2)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_iron_snow_seven_shells')


@pytest.mark.physics_invariant
def test_iron_of_a_layer_melts_in_liquid_above_the_melting_point_of_iron():
    """The layer of shells 1 and 2 ends at the F of its peak (0.025, shell 1) and its iron rains
    into shell 0, which is above the melting point of pure iron (F = 0) and melts it; the volume
    rule lifts the liquid back. No iron reaches the centre: shell 0 keeps the rest of the sulfur,
    0.06 - 2 * 0.025, and the 2 shells above hold 0.025."""
    col = _column([1.0, 1.0, 1.0], 0.02)
    snow.advance(col, np.array([0.0, 0.025, 0.025 - 2e-15]))
    assert col.m_ic == 0.0 and list(col.kind) == [snow.LIQUID, snow.ZONE, snow.LIQUID]
    np.testing.assert_allclose(
        col.s / col.m, [0.01, 0.025, 0.025], rtol=0, atol=2 * snow.END_TOL
    )
    _invariants(col, 0.06, 3.0)


@pytest.mark.physics_invariant
def test_a_state_that_the_passes_only_approach_is_solved_directly(monkeypatch):
    """The sulfur just suffices: the only state puts 0.03 in shells 1 and 2 and leaves shell 0
    without sulfur, which the passes approach as 1 / n. The direct solve finds it; the passes
    alone stop at their limit with the no-end message, not with the sulfur budget."""
    monkeypatch.setattr(snow, '_MAX_PASSES', 2000)
    x_on = np.array([0.0, 0.03, 0.02])
    col = _column([1.0, 1.0, 1.0], 0.02)
    snow.advance(col, x_on)
    np.testing.assert_allclose(col.s / col.m, [0.0, 0.03, 0.03], rtol=0, atol=1e-15)
    assert col.m_ic == 0.0 and list(col.kind) == [snow.LIQUID, snow.ZONE, snow.LIQUID]
    _invariants(col, 0.06, 3.0)
    monkeypatch.setattr(snow, '_solve_zones', lambda *_: None)
    with pytest.raises(snow.ShellStateError, match='no end state in 2000 passes') as err:
        snow.advance(_column([1.0, 1.0, 1.0], 0.02), x_on)
    assert 'needs' not in str(err.value)


@pytest.mark.physics_invariant
def test_mixing_comes_before_the_check_for_cold_liquid():
    """The 4 liquid shells mix to 0.0275 first. Shell 1 is then cold, F falls outward there and
    no deeper shell has a higher F, so it is the peak of a layer up to the top, which ends at
    0.03. The iron melts in shell 0 above the melting point of iron and the volume rule lifts it
    back: shell 0 keeps 0.11 - 3 * 0.03, and no shell ends below its F."""
    col = _column([1.0] * 4, 0.02)
    col.s[3] = 0.05
    x_on = np.array([0.0, 0.03, 0.01, 0.01])
    snow.advance(col, x_on)
    x = col.s / col.m
    np.testing.assert_allclose(x, [0.02, 0.03, 0.03, 0.03], rtol=0, atol=2 * snow.END_TOL)
    assert col.m_ic == 0.0 and col.kind[1] == snow.ZONE
    assert np.all(x >= x_on - snow.END_TOL)
    _invariants(col, 0.11, 4.0)


_RANDOM = {
    'zones-over-hot-liquid': (
        200,
        0.0,
        [0.00198954496635588, 0.018923556327162198, 0.023566950958376794, 0.03551994774810513],
        'LZZZ',
    ),
    'new-peak': (
        7540,
        1.0,
        [np.nan, 0.021667427355277213, 0.021667427355277213, 0.03666514528944558],
        'SLLZ',
    ),
    'no-stop-from-the-solve': (
        8720,
        1.0041590251327672,
        [np.nan, 0.025850862080095533, 0.025850862080095533, 0.028405790224903752],
        'SLLZ',
    ),
}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_random_columns_match_a_separate_implementation(validation_plot):
    """3 of 10,000 columns of 4 unit shells at x = 0.02 with F uniform in [0, 0.04] (PCG64 seed 1):
    the end state equals that of a separate implementation of the rule text to 1e-11 (both stop
    within TOL of F). Column 8720 needs more than 600 passes, and the direct solve finds no state
    on the way, so the passes go on."""
    table = np.random.Generator(np.random.PCG64(1)).uniform(0.0, 0.04, (10000, 4))
    ends = {}
    for case, (row, core, x_ref, kinds) in _RANDOM.items():
        col = _column([1.0] * 4, 0.02)
        snow.advance(col, table[row])
        x = np.divide(col.s, col.m, out=np.full(4, np.nan), where=col.m > 0.0)
        assert col.m_ic == pytest.approx(core, rel=0, abs=1e-11), case
        np.testing.assert_allclose(x, x_ref, rtol=0, atol=1e-11, err_msg=case)
        assert ''.join('SLZ'[k] for k in col.kind) == kinds, case
        _invariants(col, 0.08, 4.0)
        ends[row] = table[row], x, x_ref

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.0), sharey=True)
        shell = np.arange(4)
        for ax, (row, (f, x, x_ref)) in zip(axes, ends.items()):
            ax.plot(shell - 0.2, f, 'v', ms=6, label='freezing composition F')
            ax.plot(shell + 0.2, x_ref, '_', ms=14, mew=1.5, label='end, separate code')
            ax.plot(shell + 0.2, x, 'o', ms=4, label='end, Aragog')
            ax.set_title(f'column {row}', fontsize=8)
            ax.set_xticks(shell)
        axes[1].set_xlabel('shell')
        axes[0].set_ylabel('sulfur mass fraction')
        axes[0].set_ylim(-0.004, 0.08)
        opaque_legend(axes[0], loc='upper left')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_iron_snow_random_columns')


@pytest.mark.physics_invariant
def test_too_little_sulfur_for_any_state_stops_at_once():
    """Shell 0 is at or above the melting point of iron (F = 0), so the inner core cannot grow;
    every shell must fill its room, hold its F and no more sulfur than the shell above: the column
    needs 0.025 + 2 (0.03 - 1e-9) and holds 0.08. The knot stops before any pass, names both
    numbers and leaves the column as it was. With 0.0852 held the same column ends."""
    f = np.array([0.0, 0.025, 0.03 - 1e-9, 0.0])
    col = _column([1.0] * 4, 0.02)
    before = col.copy()
    match = (
        r'holds 8\.000000e-02 kg .* needs 8\.500000e-02 kg: .* at or above the melting point'
    )
    with pytest.raises(snow.SulfurBudgetError, match=match):
        snow.advance(col, f)
    for name in ('m', 's', 'kind', 'm_ic'):
        np.testing.assert_array_equal(getattr(col, name), getattr(before, name))
    col = _column([1.0] * 4, 0.0213)
    snow.advance(col, f)
    assert col.m_ic == 0.0
    np.testing.assert_allclose(
        col.s[1:] / col.m[1:], [0.025, 0.03 - 1e-9, 0.03 - 1e-9], rtol=0, atol=2 * snow.END_TOL
    )


@settings(max_examples=60, deadline=None)
@given(
    f=st.lists(st.floats(0.0, 0.04), min_size=1, max_size=7),
    margin=st.floats(1e-6, 0.5),
    short=st.booleans(),
    bottom_zone=st.booleans(),
)
@example(f=[2.225073858507e-311], margin=0.5, short=True, bottom_zone=False)
def test_the_sulfur_budget_stops_only_where_sulfur_is_short(f, margin, short, bottom_zone):
    """On liquid columns of unit shells with F = 0 at the centre, the check stops when the
    sulfur held falls short of the running maximum of F summed over the shells by more than 1e-9,
    at any margin from 1e-6 to 50 %, and not when it holds enough or falls short by less than
    1e-13, which lies inside the rule tolerance. It never stops when the centre shell has F above
    0, where the inner core can still grow; a zone there is the front shell and stops as liquid."""
    f = np.array([0.0, *f])
    need = float(np.sum(np.maximum.accumulate(f)))
    held = need * (1.0 - margin if short else 1.0 + margin)
    col = _column(np.ones(f.size), held / f.size)
    col.kind[0] = snow.ZONE if bottom_zone else snow.LIQUID
    if short and need - held > 1e-9:
        with pytest.raises(snow.SulfurBudgetError, match='no state at this knot'):
            snow._sulfur_budget(col, f)
    elif not short or need - held < 1e-13:
        snow._sulfur_budget(col, f)
    snow._sulfur_budget(col, np.array([1e-3, *f[1:]]))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('held', 'stops'), [(0.169, True), (0.1751, False)])
def test_the_sulfur_budget_weights_each_shell_by_its_room(held, stops):
    """Shells of mass 3, 1, 2 and 4 under an inner core of 3.5: shell 1 has a room of 0.5 at
    F = 0, so the core needs 0.5 * 0 + 2 * 0.025 + 4 * 0.03125 = 0.175 of sulfur. The mean F
    times the liquid mass would need 0.121875 and accept 0.169."""
    f = np.array([0.05, 0.0, 0.025, 0.03125])
    col = _column([3.0, 1.0, 2.0, 4.0], 0.0)
    col.kind[0], col.m[0], col.m_ic, col.m[1] = snow.SOLID, 0.0, 3.5, 0.5
    col.s[:] = col.m * held / 6.5
    if stops:
        with pytest.raises(
            snow.SulfurBudgetError, match=r'holds 1\.69\d*e-01 kg .* needs 1\.75\d*e-01'
        ):
            snow._sulfur_budget(col, f)
    else:
        snow._sulfur_budget(col, f)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('factor', 'stops'), [(0.99, False), (1.01, True)])
def test_the_sulfur_budget_stops_above_its_weighted_tolerance(factor, stops):
    """The layout above needs 0.175 of sulfur; its tolerance is 1e-13 sum_k (k + 1) room_k over
    the rooms 0.5, 2 and 4, so 1.65e-12. A shortfall 1 % below it passes, 1 % above it stops."""
    f = np.array([0.05, 0.0, 0.025, 0.03125])
    col = _column([3.0, 1.0, 2.0, 4.0], 0.0)
    col.kind[0], col.m[0], col.m_ic, col.m[1] = snow.SOLID, 0.0, 3.5, 0.5
    need, tol = 0.175, 1e-13 * (1 * 0.5 + 2 * 2.0 + 3 * 4.0)
    col.s[:] = col.m * (need - factor * tol) / 6.5
    assert (need - math.fsum(col.s) > tol) == stops
    if stops:
        with pytest.raises(snow.SulfurBudgetError):
            snow._sulfur_budget(col, f)
    else:
        snow._sulfur_budget(col, f)


def test_mixing_reports_a_run_that_moved_before_one_that_did_not():
    """Rule 3 on liquid, liquid, zone, liquid: the first run mixes to 0.015 and the last, a
    single shell, does not move, so the pass acted; a second pass moves nothing."""
    col = _column([1.0] * 4, 0.02)
    col.kind[2] = snow.ZONE
    col.s[:] = [0.01, 0.02, 0.025, 0.03]
    assert snow._mix(col) is True
    np.testing.assert_allclose(col.s, [0.015, 0.015, 0.025, 0.03], rtol=0, atol=1e-15)
    assert snow._mix(col) is False


@pytest.mark.physics_invariant
@pytest.mark.parametrize('f1', [0.015 - 1e-9, 0.014])
def test_a_zone_on_the_inner_core_under_leaner_liquid_reaches_its_limit(f1):
    """Shell 1 is a zone on the inner core at its F under liquid at 0.02 with a higher F (0.015).
    It is the front shell, so it mixes with the liquid above: shell 1 freezes, shell 2 is the new
    front shell at 0.015 and shells 3 and 4 hold 0.03, so the inner core is 2 + (0.075 - S) / 0.015
    with S = F_1 + 0.06 the sulfur of the column."""
    f = np.array([0.05, f1, 0.015, 0.03, 0.0])
    col = _column([1.0] * 5, 0.02)
    col.kind[0], col.m[0], col.s[0], col.m_ic = snow.SOLID, 0.0, 0.0, 1.0
    col.kind[1], col.s[1] = snow.ZONE, f1
    snow.advance(col, f)
    assert col.m_ic == pytest.approx(3.0 - f1 / 0.015, rel=0, abs=3.0 * snow.END_TOL / 0.015)
    np.testing.assert_allclose(
        col.s[2:] / col.m[2:], [0.015, 0.03, 0.03], rtol=0, atol=2 * snow.END_TOL
    )
    assert ''.join('SLZ'[k] for k in col.kind) == 'SSLZL'
    _invariants(col, f1 + 0.06, 5.0)


@pytest.mark.physics_invariant
def test_a_peak_on_the_inner_core_gives_way_to_the_next_peak():
    """Iron from the cold zones above melts in the bottom run during the sweep and leaves it
    below the F of shells 0 to 2; the peak of that layer is shell 0, the lowest live shell. The
    inner core takes shell 0 whole, its peak gives way to shell 1, which also freezes whole, and
    the front stops at shell 2, whose F lies below the liquid: the inner core holds shells 0
    and 1, and the liquid on it lies between their freezing compositions. A layer taken to the F
    of shell 0 in 1 step sends 0.012 to the inner core and leaves the liquid on it 1e-3 above F."""
    mass = [1e-3, 2e-3, 3e-3, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    x_on = np.array([0.0200, 0.01999, 0.01998, 0.0190, 0.0201, 0.0202, 0.0203, 0.0204, 0.0205])
    col = snow.Column(mass, np.zeros(9), 0.02001)
    col.kind[4:] = snow.ZONE
    col.s[4:] = (x_on[4:] - 7e-5) * col.m[4:]
    s0, m0 = math.fsum(col.s), math.fsum(col.m) + col.m_ic
    snow.advance(col, x_on)
    assert col.m_ic == pytest.approx(3e-3, rel=0, abs=1e-15)
    assert list(col.kind[:4]) == [snow.SOLID, snow.SOLID, snow.LIQUID, snow.LIQUID]
    assert x_on[2] - snow.TOL <= col.s[2] / col.m[2] <= x_on[1]
    _invariants(col, s0, m0)


def test_a_knot_without_a_valid_state_stops_the_caller():
    """A caller such as PROTEUS takes a RuntimeError for a failed solve, keeps the last interior
    state and goes on. A core with too little sulfur, and a front past the F that stopped it, end
    in the same error at every retry, so neither is a RuntimeError."""
    short = _column([1.0] * 3, 0.01)
    with pytest.raises(ValueError, match='no state at this knot') as budget:
        snow.advance(short, np.array([0.0, 0.02, 0.02]))
    past = _column([1.0] * 3, 0.03)
    past.kind[0], past.m[0], past.s[0], past.m_ic = snow.SOLID, 0.0, 0.0, 1.0
    with pytest.raises(ValueError, match='the front liquid holds more sulfur') as front:
        snow._check(past, 0.06, 3.0, np.array([0.024, 0.025, 0.01]), 0.5)
    assert not isinstance(budget.value, RuntimeError)
    assert not isinstance(front.value, RuntimeError)


def test_the_end_state_check_names_cold_and_inverted_shells():
    """The check of every knot stops on a shell below its F and on a shell with more sulfur than
    the shell above it, also when one of them is a zone."""
    f = np.array([0.0, 0.02, 0.02])
    col = _column([1.0] * 3, 0.02)
    col.kind[1] = snow.ZONE
    snow._check(col, 0.06, 3.0, f, 0.0)
    with pytest.raises(snow.ShellStateError, match='below its freezing composition'):
        snow._check(col, 0.06, 3.0, f + np.array([0.0, 1e-12, 0.0]), 0.0)
    col.s[1], col.s[2] = 0.021, 0.019
    with pytest.raises(snow.ShellStateError, match='more sulfur than the shell above'):
        snow._check(col, 0.06, 3.0, np.zeros(3), 0.0)


@pytest.mark.physics_invariant
def test_the_end_state_check_closes_sulfur_and_mass():
    """The check of every knot stops when the sulfur of the shells differs from that of the start
    by 1e-11 of it, or the mass of the core by 1e-12."""
    col, f = _column([1.0] * 3, 0.02), np.zeros(3)
    snow._check(col, 0.06, 3.0, f, 0.0)
    for share in (-1e-11, 1e-11):
        with pytest.raises(snow.ShellStateError, match='sulfur does not close'):
            snow._check(col, 0.06 * (1.0 + share), 3.0, f, 0.0)
        with pytest.raises(snow.ShellStateError, match='mass does not close'):
            snow._check(col, 0.06, 3.0 * (1.0 + 0.1 * share), f, 0.0)


def test_the_end_state_check_stops_a_front_past_its_freezing_composition():
    """Where the inner core grew in the knot, the liquid on it holds at most the F that stopped
    the front: inside a shell its own F, at a shell edge the larger F of the 2 shells there."""
    f = np.array([0.024, 0.025, 0.01])
    col = _column([1.0] * 3, 0.03)
    col.kind[0], col.m[0], col.s[0], col.m_ic = snow.SOLID, 0.0, 0.0, 1.0
    with pytest.raises(snow.ShellStateError, match='front'):
        snow._check(col, 0.06, 3.0, f, 0.5)
    snow._check(col, 0.06, 3.0, f, 1.0)  # the inner core did not grow
    col.s[1:] = 0.025  # a peak at its own F above the lower F of the frozen shell
    snow._check(col, 0.05, 3.0, f, 0.5)
    col.m[1], col.s[1], col.s[2], col.m_ic = 0.5, 0.015, 0.03, 1.5  # the front inside shell 1
    with pytest.raises(snow.ShellStateError, match='front'):
        snow._check(col, 0.045, 3.0, f, 1.0)
    tie = _column([1.0] * 4, 0.02)  # F of shells 0 and 1 differ by 1e-9: shell 1 is the peak
    snow.advance(tie, np.array([0.025 - 1e-9, 0.025, 0.0, 0.03]))
    # shell 0 freezes to within TOL / F of each shell above, the end of the passes
    assert tie.m_ic == pytest.approx(1.0, rel=0, abs=3 * snow.END_TOL / 0.025)
    assert tie.s[1] / tie.m[1] == pytest.approx(0.025, abs=1e-12)


_TABLE = SimpleNamespace(t_end=101.0, t_last=100.0, t_melt=300.0, held=0.0)


def test_the_snow_roots_refuse_a_trial_state_beyond_the_table():
    """The right-hand side of the solver returns 1, a recoverable failure that makes CVODE retry
    a shorter step, for a core temperature below the last knot of the table, and runs otherwise."""
    roots = snow.SnowRoots(
        SimpleNamespace(t_min=200.0), lambda y: y[0], lambda t, y: -1.0, lambda: _TABLE
    )
    ran = []

    def rhs(t, y, ydot):
        ran.append(y[0])
        return 0

    guarded = roots.guard(rhs)
    assert guarded(0.0, [100.0 - 1e-9], None) == 1 and ran == []
    assert guarded(0.0, [100.0], None) == 0 and ran == [100.0]
    assert roots.components(0.0, [100.5])[0] == pytest.approx(-0.5)


def test_the_snow_roots_stop_on_a_returned_state_that_is_not_a_number():
    """A returned state below the last knot or with a NaN temperature stops the call, wherever it
    lies among the returned states; states at or above the last knot pass."""
    roots = snow.SnowRoots(SimpleNamespace(), lambda y: y[0], None, lambda: _TABLE)
    roots.check(np.array([[150.0, 120.0, 100.0]]))
    bad = ([[math.nan, 150.0]], [[150.0, math.inf]], [[150.0, 99.0]], [[99.0, 150.0]])
    for states in (*bad, [[150.0, 99.0, 150.0]], [[150.0, math.nan, 150.0]]):
        with pytest.raises(RuntimeError, match='last knot'):
            roots.check(np.array(states))


@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_a_recoverable_return_keeps_every_accepted_state_inside_the_limit():
    """dy/dt = 1 with a root at y = 1 and a right-hand side that returns 1 above y = 1.05: CVODE
    retries shorter steps, finds the root at 1 and evaluates no state above the limit."""
    seen, refused, accepted = [], [], []

    def rhs(t, y, ydot):
        if y[0] > 1.05:
            refused.append(y[0])
            return 1
        seen.append(y[0])
        ydot[0] = 1.0
        return 0

    def root(t, y, g):
        accepted.append(y[0])
        g[0] = y[0] - 1.0
        return 0

    out = cvode.CVODE(
        rhs, rtol=1e-8, atol=np.array([1e-10]), rootfn=root, max_step_size=10.0
    ).solve(np.array([0.0, 3.0]), np.array([0.0]))
    assert out.flag == 2 and out.roots.t[0] == pytest.approx(1.0, abs=1e-8)
    assert refused and max(seen) <= 1.05 and max(accepted) <= 1.05


@pytest.mark.parametrize(
    'field, bad', [('m_ic', math.inf), ('m_ic', math.nan), ('s', math.nan), ('psi', math.nan)]
)
def test_a_column_that_is_not_finite_stops_before_the_rules_act(field, bad):
    """An infinity or a NaN in the column stops the knot before any rule acts and before the
    round-off of earlier knots goes into the inner core, so that no value is replaced unseen."""
    col = _column([1.0] * 3, 0.02)
    if field == 'm_ic':
        col.m_ic = bad
    else:
        setattr(col, field, getattr(col, field).copy())
        getattr(col, field)[1] = bad
    m, s = col.m.copy(), col.s.copy()
    with pytest.raises(snow.ShellStateError, match='not finite'):
        snow.advance(col, np.zeros(3))
    np.testing.assert_array_equal(col.m, m)
    np.testing.assert_array_equal(col.s, s)


@pytest.mark.parametrize('field', ['s', 'm', 'm_ic'])
@pytest.mark.parametrize('bad', [math.nan, math.inf])
def test_the_end_state_check_stops_on_a_value_that_is_not_finite(field, bad):
    """A NaN or an infinity in the liquid, the sulfur or the inner core fails the check; the
    comparisons of the other checks are all false for a NaN."""
    col = _column([1.0] * 3, 0.02)
    if field == 'm_ic':
        col.m_ic = bad
    else:
        getattr(col, field)[1] = bad
    with pytest.raises(snow.ShellStateError, match='not finite'):
        snow._check(col, 0.06, 3.0, np.zeros(3), 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('label', [snow.LIQUID, snow.ZONE])
def test_a_zone_on_the_inner_core_is_the_front_shell(label):
    """The shell on the inner core is the front shell whatever its label. After knot 2, F of
    shell 0 (0.030001) is above the 0.03 that the 0.06 of sulfur gives 2 units of liquid, so
    shell 0 freezes whole and the inner core stops at 1; shells 1 and 2 hold 0.03, above their F.
    A front that strips the zone alone ends at 0.030001 with 6.7e-5 more inner core."""
    col = _column([1.0] * 3, 0.02)
    snow.advance(col, np.array([0.029998, 0.029999, 0.01]))
    col.kind[0] = label
    snow.advance(col, np.array([0.030001, 0.0299991, 0.0100001]))
    assert col.kind[0] == snow.SOLID and col.m_ic == pytest.approx(1.0, rel=0, abs=1e-12)
    np.testing.assert_allclose(col.s[1:] / col.m[1:], 0.03, rtol=0, atol=2 * snow.END_TOL)
    _invariants(col, 0.06, 3.0)


@pytest.mark.physics_invariant
def test_a_front_zone_under_richer_liquid_mixes_with_it():
    """A zone on the inner core under richer liquid is the front shell: the run mixes to 0.035,
    above F = 0.031 of the zone, and no iron freezes. The layer rule of a cold zone does not
    apply to it; that rule would strip the zone alone to 0.031."""
    col = _column([1.0, 1.0], 0.03)
    col.kind[0], col.s[1] = snow.ZONE, 0.04
    snow.advance(col, np.array([0.031, 0.02]))
    assert col.m_ic == 0.0 and list(col.kind) == [snow.LIQUID, snow.LIQUID]
    np.testing.assert_allclose(col.s / col.m, 0.035, rtol=0, atol=snow.END_TOL)


@pytest.mark.physics_invariant
def test_each_run_mixes_before_the_cold_test():
    """The run of 3 liquid shells mixes to 0.02 before the check for cold liquid, and no shell
    is then cold (F 0, 0.018, 0.019), so no iron moves. A test on the unmixed x finds shell 1
    cold at 0.01 and crystallises it."""
    col = _column([1.0] * 3, 0.02)
    col.s[:] = [0.02, 0.01, 0.03]
    snow.advance(col, np.array([0.0, 0.018, 0.019]))
    assert col.m_ic == 0.0 and np.all(col.kind == snow.LIQUID)
    np.testing.assert_allclose(col.m, 1.0, rtol=0, atol=1e-15)
    np.testing.assert_allclose(col.s / col.m, 0.02, rtol=0, atol=snow.END_TOL)


@pytest.mark.physics_invariant
def test_a_cold_zone_layer_ends_below_richer_liquid():
    """The zone of shell 1 is cold (0.02 below F 0.025) and its F falls outward, so it is the
    base of a layer; shell 2 holds more sulfur than 0.025, so the layer is the zone alone. It
    holds 0.025, its iron melts in shell 0 (F 0.003) and the volume rule lifts the liquid back:
    shell 0 keeps 0.07 - 0.025 - 0.04 = 0.005. A layer through shell 2 mixes 0.04 down."""
    col = _column([1.0] * 3, 0.02)
    col.kind[1], col.s[:] = snow.ZONE, [0.01, 0.02, 0.04]
    snow.advance(col, np.array([0.003, 0.025, 0.012]))
    assert col.m_ic == 0.0 and list(col.kind) == [snow.LIQUID, snow.ZONE, snow.LIQUID]
    np.testing.assert_allclose(col.s / col.m, [0.005, 0.025, 0.04], rtol=0, atol=snow.END_TOL)
    _invariants(col, 0.07, 3.0)


@pytest.mark.physics_invariant
def test_zone_shell_rains_into_the_liquid_below():
    """A cold shell whose freezing composition rises outward is a zone: it sheds iron to its
    freezing composition, and the iron melts and mixes in the nearest liquid below."""
    col = _column([1.0] * 4, 0.02)
    x_on = np.array([0.0, 0.0, 0.0, 0.025])  # only the top shell is cold; it rises outward
    snow.advance(col, x_on)
    assert col.kind[3] == snow.ZONE and col.m_ic == 0.0
    # the volume rule moves the excess of the liquid below up into the full zone shell, which
    # sheds iron again; at the fixed point it holds its mass at its freezing composition
    assert col.m[3] == pytest.approx(1.0, rel=1e-12)
    assert col.s[3] / col.m[3] == pytest.approx(0.025, rel=1e-9)
    np.testing.assert_allclose(col.s[:3] / col.m[:3], (0.08 - 0.025) / 3.0, rtol=1e-9)
    # a single round would leave the liquid below at 0.06 / 3.2
    assert abs(col.s[0] / col.m[0] - 0.06 / 3.2) > 1e-4
    _invariants(col, 0.08, 4.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x0', [0.0005, 0.005, 0.03])
@pytest.mark.parametrize('profile', ['bottom_up', 'top_down', 'middle'])
def test_rules_hold_over_many_knots(profile, x0):
    """Over 40 knots of three freezing profiles, each shell holds its mass, no liquid lies inside
    the inner core, Fe and S close to round-off, and the inner core shrinks by round-off at most
    (the start of each knot sets it to the mass less the liquid)."""
    n = 30
    r = (np.arange(n) + 0.5) / n
    shape = {'bottom_up': 1.4 - r, 'top_down': 0.4 + r, 'middle': 1.0 - 2.0 * (r - 0.55) ** 2}
    mass = 0.5 + r**2
    col = _column(mass, x0)
    s0, m0, last = math.fsum(col.s), math.fsum(col.m), 0.0
    for k in range(1, 41):
        snow.advance(col, x0 * (0.8 + 0.01 * k) * shape[profile] / shape[profile].max() * 1.3)
        _invariants(col, s0, m0)
        assert col.m_ic >= last - 1e-14 * m0
        last = col.m_ic


@pytest.mark.physics_invariant
def test_round_off_of_the_mass_balance_goes_into_the_inner_core():
    """Round-off in the masses of a long path would collect in the top shell, where the volume
    rule moves it, and break the shell-mass check there. Each knot sets the inner core to the
    core mass less the liquid, so a balance that is off by round-off closes at the next knot and
    every shell keeps its mass."""
    col, x_on = _strip_column()
    snow.advance(col, x_on)
    total = math.fsum(col.mass)
    col.m_ic += 4e-15 * total
    snow.advance(col, x_on)
    assert abs(math.fsum(col.m) + col.m_ic - total) <= 2.0 * np.spacing(total)
    live = col.kind != snow.SOLID
    fill = np.abs(col.m + col.solid() - col.mass)[live]
    assert fill.max() <= 2.0 * np.spacing(total)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drift', [-4e-15, 4e-15])
def test_round_off_of_the_liquid_spreads_over_the_live_shells(drift):
    """Round-off in the masses of a long path leaves the liquid short of its room, or above it,
    by a few ulp of the core mass, also before an inner core exists. The volume rule spreads a
    deficit over the live shells in proportion to their liquid, as it spreads a surplus, so on
    800 shells with cold zones on top no single shell misses its mass."""
    n = 800
    col = _column(np.ones(n), 0.02)
    x_on = np.full(n, 0.02)
    x_on[-10:] = 0.025
    col.m[0] += drift * math.fsum(col.mass)
    snow.advance(col, x_on)
    live = col.kind != snow.SOLID
    fill = np.abs(col.m + col.solid() - col.mass)[live]
    assert fill.max() <= 1e-14


_OUTSIDE = {
    'liquid-under-leaner-zone': (
        0.0,
        [0.85397691870545378, 0.8676905175620796, 0.9702565624440197, 1.9787463824632505],
        [0.02387144251574359, 0.021867273583091606, 0.024185305105926921, 0.034815649397424202],
        'LZZL',
        [-3.8142583929101814, -3.230094485204595, -2.3199035809949606, -1.4393873107259911],
        [
            0.032278378570369151,
            0.031872193270572544,
            0.028704146187068569,
            0.0064531604356173385,
        ],
    ),
    'zones-above-their-F': (
        0.04563969623024914,
        [0.67369101693181932, 1.4963299014468834, 1.9024577474225206, 0.50795580193518175],
        [0.020410907774971808, 0.0278977497328021, 0.036294448148400972, 0.037790397012530265],
        'LLZZ',
        [-3.9418811113570107, -3.1646601866804107, -2.4955678173409428, -1.9333877654995435],
        [
            0.032440522632027353,
            0.032995022288117723,
            0.034396910102183945,
            0.018756257693502223,
        ],
    ),
}


@pytest.mark.parametrize('case', _OUTSIDE)
def test_a_start_outside_the_domain_stops_with_the_front_check(case):
    """2 random starts that no knot reaches: liquid that holds more sulfur than the zone above it,
    and zones above their F. Both knots stop with the front check. From other starts outside
    this domain a knot can end without a stop, in a state that passes every check but depends
    on the order in which the sweep uses a run and mixes it."""
    m_ic, mass, x, kinds, psi, f = _OUTSIDE[case]
    col = snow.Column(np.array(mass), np.array(psi), 0.0)
    col.m_ic = m_ic
    col.kind[:] = [{'L': snow.LIQUID, 'Z': snow.ZONE}[k] for k in kinds]
    col.m[:] = col.mass - col.solid()
    col.s[:] = col.m * np.array(x)
    with pytest.raises(
        snow.ShellStateError, match='the front liquid holds more sulfur than the F'
    ):
        snow.advance(col, np.array(f))


@pytest.mark.physics_invariant
@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
@example(seed=5900)
def test_the_volume_rule_keeps_the_liquid_mass_of_a_long_run(seed):
    """Iron that leaves the zones on top of a long liquid run melts in the run, and the volume
    rule lifts the same mass back into the zones. On 800 shells of uneven mass the liquid mass
    changes by no more than the round-off of one shell, and every shell is full again to that
    round-off plus the residual that the start itself holds."""
    rng = np.random.default_rng(seed)
    n, k = 800, 10
    col = _column(rng.uniform(0.5, 2.0, n), 0.02)
    col.kind[-k:] = snow.ZONE
    col.m[-k:] -= rng.uniform(0.0, 1e-3, k) * col.mass[-k:]
    col.s[-k:] = 0.025 * col.m[-k:]
    col.m[0] += math.fsum(col.mass[-k:] - col.m[-k:])  # exact differences (m > mass / 2)
    before = col.m.copy()
    residual = abs(math.fsum([*col.m, *(-col.mass)]))
    snow._displace(col)
    ulp = np.spacing(col.mass.max())
    assert abs(math.fsum([*col.m, *(-before)])) <= 4.0 * ulp
    fill = np.abs(col.m + col.solid() - col.mass)
    assert fill.max() <= 2.0 * ulp + residual


_NEAR_TIES = [
    (0.02000000000001, 0.02, 0.03, 0.03),
    (0.02, 0.019999999, 0.03, 0.03),
    (0.025, 0.02499999999999, 0.025, 0.03),
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('f', _NEAR_TIES)
def test_a_front_shell_that_is_almost_inner_core_settles(f):
    """Near a tie of F the front fills the centre shell up to a room of ~5e-8 of its mass. The
    iron that the front still moves there is below the round-off of the inner core, so the
    liquid of that shell keeps a deficit of a fraction of an ulp of the core mass; the rules
    must leave it there and reach their fixed point."""
    col = _column(np.ones(4), 0.02)
    snow.advance(col, np.array(f))
    assert (col.mass - col.solid())[0] < 1e-6


@pytest.mark.physics_invariant
@pytest.mark.parametrize('deficit', [1e-13, 1e-12, 3e-12])
def test_a_spread_deficit_next_to_a_full_front_shell_settles(deficit):
    """A deficit in the top zone spreads over the live shells, also over a front shell with a
    room of ~5e-8 of its mass. After 1 spread every shell holds its share of the deficit, so
    the spread does not act again and the passes settle."""
    f = np.array(_NEAR_TIES[1])
    col = _column(np.ones(4), 0.02)
    snow.advance(col, f)
    col.m[-1] -= deficit
    col.s[-1] = col.m[-1] * f[-1]
    s0 = math.fsum(col.s)
    snow._displace(col)
    live = col.kind != snow.SOLID
    gap = (col.mass - col.solid() - col.m)[live]
    assert gap.max() < 0.5 * deficit
    assert any(not snow._pass(col, f) for _ in range(10))
    assert abs(math.fsum(col.s) - s0) <= 1e-12 * s0


@pytest.mark.physics_invariant
def test_zones_over_hot_liquid_reach_their_fixed_point():
    """Zones over liquid that is hotter than its freezing composition shed iron that melts below,
    and the volume rule lifts liquid back into them, so the passes approach the fixed point only
    as 1 / n. The advance reaches it: the zones hold all the sulfur on their freezing
    composition, and 1 more advance at the same knot changes nothing."""
    f = np.array([0.0, 0.03, 0.03])
    col = _column([1.0, 1.0, 1.0], 0.02)
    snow.advance(col, f)
    np.testing.assert_allclose(col.s / col.m, [0.0, 0.03, 0.03], rtol=0.0, atol=1e-15)
    assert col.m_ic == 0.0
    again = col.copy()
    snow.advance(again, f)
    for name in ('m', 's', 'kind'):
        np.testing.assert_array_equal(getattr(again, name), getattr(col, name))


def test_column_refuses_bad_input():
    """A negative or non-finite shell mass, a composition outside [0, 1) and a potential of
    another length are refused before any state exists."""
    psi = np.zeros(3)
    for mass, x0 in (([1.0, -1.0, 1.0], 0.01), ([1.0, np.nan, 1.0], 0.01), ([1.0] * 3, 1.0)):
        with pytest.raises(ValueError):
            snow.Column(np.asarray(mass), psi, x0)
    with pytest.raises(ValueError, match='potential'):
        snow.Column(np.ones(3), np.zeros(4), 0.01)
    col = _column([1.0] * 3, 0.01)
    with pytest.raises(ValueError, match='shells'):
        snow.advance(col, np.zeros(4))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('p_gpa', [20.0, 60.0, 136.0, 250.0, 330.0])
def test_freezing_composition_inverts_the_liquidus(p_gpa):
    """At 5 pressures the freezing composition puts the Fe-S liquidus at the given temperature
    to 1e-9 K; it is 0 at and above the pure-iron melting point and the eutectic composition at
    the eutectic temperature, where it is marked as past the eutectic below that temperature."""
    curve = AlloyLiquidus({'S': 0.01})
    p = p_gpa * 1e9
    ps = np.full(7, p)  # array and scalar melting points can differ by 1 ulp: use the array
    t_fe = float(np.asarray(IronMeltingCurve.t_melt_pure(ps))[0])
    t_e, w_e = (float(np.asarray(v)[0]) for v in eutectic('S', ps))
    temps = np.array(
        [t_fe + 5.0, t_fe, t_fe - 1.0, 0.5 * (t_fe + t_e), t_e + 1.0, t_e, t_e - 1.0]
    )
    w, past = snow.freezing_composition(curve, ps, temps)
    assert w[0] == 0.0 and w[1] == 0.0 and not past[:2].any()
    t_back = np.array([float(curve.t_melt(p, {'S': float(x)})) for x in w[2:5]])
    np.testing.assert_allclose(t_back, temps[2:5], rtol=0, atol=1e-9)
    assert np.all(np.diff(w[1:6]) > 0)  # colder liquid needs more sulfur
    assert w[5] == pytest.approx(w_e, rel=1e-12) and not past[5]
    assert past[6] and w[6] == pytest.approx(w_e, rel=1e-12)
    for bad in ((ps, np.where(np.arange(7) == 2, math.nan, temps)), (ps * math.inf, temps)):
        with pytest.raises(ValueError, match='finite'):
            snow.freezing_composition(curve, *bad)


@pytest.mark.parametrize('extra', [{}, {'freezing': 'centre'}])
def test_default_and_centre_build_the_same_budget(extra):
    """The default and ``freezing = 'centre'`` build the present budget, leaf by leaf."""
    base = {'melting_curve': 'alloy', 'w_S': 0.02, 'D_S': 0.0, 'latent_heat': 7.0e5}
    a, b = _make(base), _make({**base, **extra})
    leaves_a, tree_a = jax.tree_util.tree_flatten(a)
    leaves_b, tree_b = jax.tree_util.tree_flatten(b)
    assert tree_a == tree_b and len(leaves_a) == len(leaves_b) > 0
    for x, y in zip(leaves_a, leaves_b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert getattr(b, 'snow', None) is None


def test_fall_builds_the_shell_model():
    """``freezing = 'fall'`` with sulfur builds the shell model on the budget's structure."""
    budget = _make(FALL)
    shells = budget.snow
    assert shells.mass.size == snow.N_SHELLS
    assert math.isclose(
        shells.mass.sum(), float(budget.profiles.enclosed_mass(R_CMB)), rel_tol=1e-10
    )
    assert np.all(np.diff(shells.pressure) < 0) and np.all(np.diff(shells.potential) > 0)


def test_fall_refuses_the_inner_core_of_the_centre_model():
    """With falling crystals the shells hold the inner core: the budget refuses the radius,
    onset, freeze-out, superheat and nucleation of the centre model and the terms built on
    them, and CoreModule refuses the budget; the field strength reads only the CMB flow."""
    from aragog.core import CoreEntropyBudget, crystallization_regime
    from aragog.core.module import CoreModule

    budget = _make(FALL)
    t = budget.snow.first_crystals(FALL['w_S']) - 50.0
    entropy = CoreEntropyBudget(budget, k_core=40.0)
    calls = {
        'r_icb': lambda: budget.r_icb(t),
        'r_icb_batch': lambda: budget.r_icb_batch(np.array([t])),
        't_onset': lambda: budget.t_onset,
        't_freeze': lambda: budget.t_freeze,
        'nucleation_factor': lambda: budget.nucleation_factor(t),
        'superheat': lambda: budget.superheat(1000e3, t),
        'latent_capacity': lambda: budget.latent_capacity(t),
        'regime': lambda: crystallization_regime(budget, t),
        'entropy_margin': lambda: entropy.entropy_margin(t, 1e13),
        'CoreModule': lambda: CoreModule(budget, t_cmb=t),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match='shells hold the inner core'):
            call()
            pytest.fail(name)
    assert np.isfinite(float(entropy.b_rms_core(t, 1e13)))


@pytest.mark.parametrize(
    'change, words',
    [
        (
            {
                'melting_curve': 'iron',
                'w_S': None,
                'D_S': None,
                'beta_S': None,
                'light_element_fraction': 0.1,
                'depression': 1.2,
            },
            'alloy',
        ),
        ({'w_C': 0.01}, 'only S'),
        ({'w_Si': 0.03}, 'only S'),
        ({'w_S': None, 'w_O': 0.01, 'D_S': None, 'D_O': 0.0}, 'only S'),
        ({'D_S': None}, 'D_S = 0'),
        ({'D_S': 0.5}, 'D_S = 0'),
        ({'stratification': True, 'k_core': 40.0}, 'stratification'),
        ({'capacity_mode': 'legacy', 'legacy_rho_core': 1e4, 'legacy_tfac': 1.1}, 'legacy'),
        ({'latent_heat': None}, 'latent_heat'),
        ({'profile_source': 'paleos'}, 'gaussian'),
        ({'w_S': 0.2}, 'eutectic'),
    ],
)
def test_fall_refuses_what_step_one_does_not_model(change, words):
    """Each setting outside the falling-crystal model of this version is refused by name."""
    params = {k: v for k, v in {**FALL, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=words):
        _make(params)


@settings(max_examples=40, deadline=None)
@given(
    value=st.one_of(
        st.booleans(),
        st.integers(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=8).filter(lambda s: s not in ('centre', 'fall')),
        st.lists(st.just('fall'), min_size=1, max_size=2),
    )
)
def test_freezing_key_refuses_other_values(value):
    """Any ``freezing`` value but 'centre' and 'fall' (a TOML boolean, a number, NaN, another
    string, a list) is refused with the key name."""
    with pytest.raises(ValueError, match='freezing'):
        _make({**FALL, 'freezing': value})


@settings(max_examples=30, deadline=None)
@given(
    value=st.one_of(
        st.booleans(),
        st.floats(max_value=0.0),
        st.just(float('nan')),
        st.just(float('inf')),
        st.just('7e5'),
    )
)
def test_fall_refuses_a_latent_heat_that_is_not_a_positive_number(value):
    """With 'fall' the latent heat must be a positive finite number, not a boolean or a string."""
    with pytest.raises(ValueError, match='latent_heat'):
        _make({**FALL, 'latent_heat': value})
