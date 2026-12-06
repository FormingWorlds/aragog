"""Alloy liquidus of the core: ideal-solution Fe-X binaries joined by a harmonic A
(``aragog.core.alloy``), against the curves the source papers draw."""

from __future__ import annotations

import importlib.util
import math
import re
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from aragog.core import alloy
from aragog.core.alloy import AlloyLiquidus, binary_liquidus, eutectic
from aragog.core.melting import IronMeltingCurve
from aragog.core.module import _FACTORY_DEFAULTS
from tests.conftest import assert_legend_clear, opaque_legend

pytestmark = pytest.mark.unit

DATA = Path(__file__).parent / 'validation' / 'data' / 'core_eutectics'
T_FE = IronMeltingCurve.t_melt_pure
MOLAR = {'Fe': 55.845, 'S': 32.06, 'C': 12.011, 'O': 15.999}
UNIT = {'S': (3.0, 1.0), 'O': (1.0, 1.0), 'C': (3.0, 1.0), 'C7': (7.0, 3.0)}


def _read(name):
    """Header lines and the 3 columns (x, read A, read B with NaN where absent) of a data file."""
    lines = (DATA / name).read_text().splitlines()
    head = [ln for ln in lines if ln.startswith('#')]
    rows = [ln.split(',') for ln in lines if not ln.startswith('#')][1:]
    cols = np.array([[float(v) if v else np.nan for v in r] for r in rows])
    return head, cols[:, 0], cols[:, 1], cols[:, 2]


def _units(w, el, unit):
    """Mole fraction of free Fe among Fe and the Fe_k X_m units of a binary, by hand."""
    k, m = unit
    u = w / MOLAR[el] / m
    free = (1.0 - w) / MOLAR['Fe'] - k * u
    return free / (free + u)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('el', ['S', 'C', 'O'])
@pytest.mark.parametrize('p_gpa', [10.0, 60.0, 135.0, 254.0, 330.0, 450.0])
def test_each_binary_runs_through_pure_iron_and_its_eutectic(el, p_gpa):
    """At zero light element the liquidus is the pure-iron curve; at the eutectic composition it is
    the eutectic temperature, also outside the data range where both are extrapolated."""
    p = p_gpa * 1e9
    t_e, w_e = map(float, eutectic(el, p))
    assert float(AlloyLiquidus({el: 0.0}).t_melt(p)) == float(T_FE(p))
    assert float(AlloyLiquidus({el: w_e}).t_melt(p)) == pytest.approx(t_e, rel=1e-12)


def test_si_h_and_n_lower_no_melting_point():
    """Si, H and N alone leave the liquidus at pure iron."""
    p = np.array([60e9, 135e9, 330e9])
    t = AlloyLiquidus({'Si': 0.06, 'H': 0.005, 'N': 0.01}).t_melt(p)
    np.testing.assert_array_equal(np.asarray(t), np.asarray(T_FE(p)))


def test_h_and_n_leave_the_mole_basis():
    """H and N have no liquidus data at core pressures: the alloy melts like the same alloy with
    its H and N removed and the rest renormalised."""
    p = np.array([60e9, 135e9, 330e9])
    with_hn = np.asarray(AlloyLiquidus({'S': 0.02, 'O': 0.03, 'H': 0.01, 'N': 0.01}).t_melt(p))
    without = np.asarray(AlloyLiquidus({'S': 0.02 / 0.98, 'O': 0.03 / 0.98}).t_melt(p))
    np.testing.assert_allclose(with_hn, without, rtol=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('extra', [{'H': 0.02}, {'N': 0.05}, {'H': 0.01, 'N': 0.02}])
def test_h_and_n_leave_the_eutectic_check_too(extra):
    """Near and past the eutectic an alloy with H or N melts and is flagged like the same alloy
    without them, renormalised: never below the eutectic temperature."""
    p = np.array([135e9])
    t_e, w_e = map(float, eutectic('S', p[0]))
    keep = 1.0 - sum(extra.values())
    for ratio in (0.995, 1.01, 1.1):  # 1.01: past the eutectic only without H and N
        with_hn = AlloyLiquidus({'S': ratio * w_e * keep, **extra})
        without = AlloyLiquidus({'S': ratio * w_e})
        assert float(with_hn.t_melt(p[0])) == pytest.approx(
            float(without.t_melt(p[0])), rel=1e-12
        )
        assert float(with_hn.t_melt(p[0])) >= t_e * (1.0 - 1e-12)
        assert with_hn.status(p)['past_eutectic'][0] == without.status(p)['past_eutectic'][0]


def test_si_counts_with_the_iron_solvent():
    """Si atoms join the Fe solvent: they dilute the S units, so S with Si melts closer to iron
    than S alone, by the mole-fraction change written out here."""
    p = 135e9
    t_fe = float(T_FE(p))
    t_e, w_e = map(float, eutectic('S', p))
    a = math.log(_units(w_e, 'S', UNIT['S'])) / (1.0 - t_fe / t_e)
    w_s, w_si = 0.02, 0.06
    u = w_s / MOLAR['S']
    solvent = (1.0 - w_s - w_si) / MOLAR['Fe'] - 3.0 * u + w_si / 28.085
    by_hand = t_fe / (1.0 - math.log(solvent / (solvent + u)) / a)
    with_si = float(AlloyLiquidus({'S': w_s, 'Si': w_si}).t_melt(p))
    assert with_si == pytest.approx(by_hand, rel=1e-12)
    assert with_si > float(AlloyLiquidus({'S': w_s}).t_melt(p)) + 10.0


@pytest.mark.parametrize('el', ['S', 'O'])
def test_one_element_is_the_binary_ideal_form_on_component_units(el):
    """With one element the harmonic rule is the binary form, written out here by hand on Fe3S or
    FeO units; S or O atoms in place of the units give another curve (251 and 130 K higher)."""
    p = 135e9
    t_e, w_e = map(float, eutectic(el, p))
    t_fe = float(T_FE(p))
    a = math.log(_units(w_e, el, UNIT[el])) / (1.0 - t_fe / t_e)
    for w in (0.01, 0.4 * w_e, 0.8 * w_e):
        by_hand = t_fe / (1.0 - math.log(_units(w, el, UNIT[el])) / a)
        assert float(AlloyLiquidus({el: w}).t_melt(p)) == pytest.approx(by_hand, rel=1e-12)
        assert float(binary_liquidus(el, w, t_fe, t_e, w_e, UNIT[el])) == pytest.approx(
            by_hand, rel=1e-12
        )
    a_atoms = math.log(_units(w_e, el, (0.0, 1.0))) / (1.0 - t_fe / t_e)
    w = 0.4 * w_e
    atoms = t_fe / (1.0 - math.log(_units(w, el, (0.0, 1.0))) / a_atoms)
    assert abs(float(AlloyLiquidus({el: w}).t_melt(p)) - atoms) > 20.0


def _multi_by_hand(p, comp):
    """Depression [K] of the harmonic, composition-weighted and binary-sum rules, by hand, with the
    C units of pressure ``p`` below 230 GPa (Fe3C) or above 280 GPa (Fe7C3)."""
    t_fe = float(T_FE(p))
    units = {'S': UNIT['S'], 'O': UNIT['O'], 'C': UNIT['C'] if p < 230e9 else UNIT['C7']}
    a = {}
    free = (1.0 - sum(comp.values())) / MOLAR['Fe']
    u = {}
    for el, w in comp.items():
        t_e, w_e = map(float, eutectic(el, p))
        a[el] = math.log(_units(w_e, el, units[el])) / (1.0 - t_fe / t_e)
        k, m = units[el]
        u[el] = w / MOLAR[el] / m
        free -= k * u[el]
    total = free + sum(u.values())
    x = {el: u[el] / total for el in comp}
    big = sum(x.values())

    def t_of(inv_a):
        return t_fe / (1.0 - math.log1p(-big) * inv_a)

    harmonic = t_fe - t_of(sum(x[e] / big / a[e] for e in comp))
    weighted = t_fe - t_of(1.0 / sum(x[e] / big * a[e] for e in comp))
    binaries = sum(t_fe - t_fe / (1.0 - math.log1p(-x[e]) / a[e]) for e in comp)
    dilute = t_fe * sum(x[e] / a[e] for e in comp)
    return harmonic, weighted, binaries, dilute


@pytest.mark.reference_pinned
@pytest.mark.parametrize(('p_gpa', 'expected'), [(135.0, 640.7), (330.0, 1748.6)])
def test_the_harmonic_rule_gives_the_stated_depressions(p_gpa, expected, validation_plot):
    """For S 2, C 0.5, O 3 wt% the harmonic rule lowers the melting point by 641 K at 135 GPa and
    1748.6 K at 330 GPa (the values the docs state, pinned); the composition-weighted rule gives a
    far smaller depression."""
    p = p_gpa * 1e9
    comp = {'S': 0.02, 'C': 0.005, 'O': 0.03}
    depression = float(T_FE(p) - AlloyLiquidus(comp).t_melt(p))
    harmonic, weighted, binaries, _ = _multi_by_hand(p, comp)
    assert depression == pytest.approx(expected, abs=0.1)
    assert depression == pytest.approx(harmonic, rel=1e-12)
    assert depression - weighted > 100.0
    assert weighted < depression < binaries

    def figure():
        import matplotlib.pyplot as plt

        scales = np.linspace(0.02, 1.0, 20)
        rows = np.array(
            [_multi_by_hand(p, {k: s * v for k, v in comp.items()}) for s in scales]
        )
        total = 100.0 * sum(comp.values()) * scales
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        for col, label in zip(
            range(4), ('harmonic (Aragog)', 'weighted', 'binary sum', 'dilute')
        ):
            ax.plot(total, rows[:, col], label=label, ls='-' if col == 0 else '--')
        ax.set(xlabel='S + C + O [wt%]', ylabel='Depression [K]')
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, f'core_alloy_liquidus_rules_{p_gpa:g}gpa')


@pytest.mark.physics_invariant
def test_the_harmonic_rule_meets_the_dilute_limit():
    """As the light elements vanish, the depression tends to T_Fe sum x_i / A_i."""
    p = 135e9
    base = {'S': 0.02, 'C': 0.005, 'O': 0.03}
    ratios = []
    for s in (1e-1, 1e-2, 1e-3):
        comp = {k: s * v for k, v in base.items()}
        harmonic, _, _, dilute = _multi_by_hand(p, comp)
        code = float(T_FE(p) - AlloyLiquidus(comp).t_melt(p))
        assert code == pytest.approx(harmonic, rel=1e-9)
        ratios.append(code / dilute)
    assert abs(ratios[-1] - 1.0) < 1e-3
    assert abs(ratios[0] - 1.0) > abs(ratios[-1] - 1.0)


def _curves_figure(curves, xlabel, source):
    """Model lines and paper points per pressure, one legend entry per pressure plus a key for the
    2 marks; colours from the active style."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for p_gpa, (w, model, paper) in curves.items():
        (line,) = ax.plot(w[::10], model[::10], label=f'{p_gpa}')
        keep = ~np.isnan(paper)
        ax.plot(
            w[keep][1:-1:18],
            paper[keep][1:-1:18],
            'o',
            ms=3,
            mfc='none',
            color=line.get_color(),
        )
    ink = plt.rcParams['text.color']
    keys = [
        Line2D([], [], color=ink, alpha=0.55, label='Aragog'),
        Line2D(
            [], [], color=ink, alpha=0.55, ls='none', marker='o', mfc='none', ms=3, label=source
        ),
    ]
    handles = ax.get_legend_handles_labels()[0] + keys
    opaque_legend(
        ax, handles=handles, title='P [GPa]', loc='upper left', bbox_to_anchor=(1.02, 1.0)
    )
    ax.set(xlabel=xlabel, ylabel='Liquidus [K]')
    fig.tight_layout()
    assert_legend_clear(fig)
    return fig


@pytest.mark.reference_pinned
def test_the_fe_s_liquidus_curves_of_mori_are_the_ideal_form_on_fe3s_units(validation_plot):
    """Through each curve's own end points the binary form on Fe3S units reproduces the 3 liquidus
    curves Mori et al. (2017, Fig. 9) draw at 30, 130 and 250 GPa, on both reads; on S atoms it
    misses by over 100 K."""
    curves = {}
    for p_gpa in (30, 130, 250):
        _, w, ta, tb = _read(f'mori_liquidus_{p_gpa}GPa.csv')
        t_fe, t_e, w_e = ta[0], ta[-1], w[-1] / 100.0
        model = np.asarray(binary_liquidus('S', w / 100.0, t_fe, t_e, w_e, UNIT['S']))
        atoms = np.asarray(binary_liquidus('S', w / 100.0, t_fe, t_e, w_e, (0.0, 1.0)))
        b = ~np.isnan(tb)
        assert np.sqrt(np.mean((model - ta) ** 2)) < 5.0
        assert np.sqrt(np.mean((model[b] - tb[b]) ** 2)) < 6.0
        assert np.sqrt(np.mean((atoms - ta) ** 2)) > 100.0
        curves[p_gpa] = (w, ta, tb, model)

    def figure():
        return _curves_figure(
            {p: (w, model, tb) for p, (w, ta, tb, model) in curves.items()},
            'S [wt%]',
            'Mori 2017',
        )

    validation_plot(figure, 'core_alloy_liquidus_fe_s_mori2017')


@pytest.mark.reference_pinned
def test_the_fe_c_misfit_against_mashino_stays_as_stated(validation_plot):
    """Mashino et al. (2019, Fig. 8) draw near-straight Fe-C curves; the ideal form on Fe3C (below
    255 GPa) and Fe7C3 units through each curve's end points, the zero-C end taken at w = 0 by
    extrapolation of the first 2 points, misses them by the RMS the docs state (read A, 0.1 wt%
    grid of the test data); the C units are not verified, and this test keeps the misfit from
    growing."""
    stated = {
        54: ('C', 48.7),
        138: ('C', 110.1),
        203: ('C', 120.8),
        255: ('C7', 114.5),
        330: ('C7', 101.5),
    }
    curves = {}
    for p_gpa, (unit, rms_stated) in stated.items():
        _, w, ta, _ = _read(f'mashino_liquidus_{p_gpa}GPa.csv')
        t_fe = ta[0] - w[0] * (ta[1] - ta[0]) / (w[1] - w[0])
        model = np.asarray(
            binary_liquidus('C', w / 100.0, t_fe, ta[-1], w[-1] / 100.0, UNIT[unit])
        )
        rms = np.sqrt(np.mean((model - ta) ** 2))
        assert rms < rms_stated + 1.0
        curves[p_gpa] = (w, ta, model)

    def figure():
        return _curves_figure(
            {p: (w, model, ta) for p, (w, ta, model) in curves.items()},
            'C [wt%]',
            'Mashino 2019',
        )

    validation_plot(figure, 'core_alloy_liquidus_fe_c_mashino2019')


@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    ('el', 'p_gpa', 'expected', 'tol'),
    [('S', 254.0, 3550.0, 50.0), ('C', 330.0, 3750.0, 50.0)],
)
def test_the_eutectic_temperatures_meet_the_papers(el, p_gpa, expected, tol):
    """Fe-S 3550 K at 254 GPa (Mori et al. 2017, run 11) and Fe-C about 3750 K at 330 GPa (Mashino
    et al. 2019, p. 140, a comparison); Fe-C is the Simon fit 1513 K ((P - 5)/8.4 + 1)^(1/4.1) of
    Mashino et al. (2019), retyped here, to 1e-3."""
    t_e = float(eutectic(el, p_gpa * 1e9)[0])
    assert t_e == pytest.approx(expected, abs=tol)
    if el == 'C':
        assert t_e == pytest.approx(1513.0 * ((p_gpa - 5.0) / 8.4 + 1.0) ** (1 / 4.1), rel=1e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('w_c', [0.01, 0.03])
def test_at_the_carbon_unit_switch_the_liquidus_is_the_mean_of_both_units(w_c):
    """At 255 GPa the blend weight is 1/2, so the liquidus is the mean of its Fe3C and Fe7C3
    forms."""
    p = alloy.C_UNIT_SWITCH_PA
    t_fe = IronMeltingCurve.t_melt_pure(p)
    eut = {el: eutectic(el, p) for el in alloy.DEPRESSING}
    w = alloy._without_h_n(alloy._checked({'C': w_c}))
    t3, t7 = (
        float(alloy._liquidus(t_fe, eut, w, u, alloy._UNITS_S[1])[0]) for u in alloy._UNITS_C
    )
    assert abs(t3 - t7) > 1.0
    assert float(AlloyLiquidus({'C': w_c}).t_melt(p)) == pytest.approx(
        0.5 * (t3 + t7), rel=1e-12
    )


@pytest.mark.reference_pinned
def test_the_fe_o_eutectic_temperature_meets_the_second_read(validation_plot):
    """The Fe-O eutectic temperature lies on read B of Oka et al. (2019, Fig. 4), the read the
    table does not come from, within the full drawn line width (0.354 pt) in figure points, from
    0 to 325 GPa, the end of the Fe-O data."""
    _, p_gpa, _, tb = _read('oka2019_fig4_T.csv')
    keep = (p_gpa >= 0.0) & (p_gpa <= 325.0)
    got = np.asarray(eutectic('O', p_gpa[keep] * 1e9)[0])
    assert np.sum(~np.isnan(tb[keep])) > 40
    assert _perpendicular(p_gpa[keep], got, tb[keep], 0.4654, 0.04946) <= 0.354

    def figure():
        import matplotlib.pyplot as plt

        q = np.linspace(1.0, 400.0, 60)
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for el in ('S', 'C', 'O'):
            ax.plot(q, np.asarray(eutectic(el, q * 1e9)[0]), label=f'Fe-{el}')
        b = ~np.isnan(tb) & keep
        ax.plot(p_gpa[b][::10], tb[b][::10], 'o', ms=3, mfc='none', label='Oka 2019')
        ax.plot([254.0], [3550.0], 's', ms=5, mfc='none', label='Mori 2017')
        ax.plot([330.0], [3750.0], 'D', ms=5, mfc='none', label='Mashino 2019')
        ax.set(xlabel='Pressure [GPa]', ylabel='$T_e$ [K]')
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_alloy_liquidus_eutectic_temperatures')


def _read_distance(name):
    """Largest read-B-to-read-A distance [pt] of a data file and its tolerance [pt]."""
    head, x, ya, yb = _read(name)
    scale = next(ln for ln in head if 'figure scale' in ln)
    sx, sy, _, tol = map(float, re.findall(r'\d+\.?\d*', scale))
    return _perpendicular(x, ya, yb, sx, sy), tol


def _perpendicular(x, ya, yb, sx, sy):
    """Largest distance [pt] from the read B points to the read A polyline in figure points."""
    ax_, ay_ = x * sx, ya * sy
    keep = ~np.isnan(yb)
    s = np.linspace(0.0, 1.0, 20001)
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(ax_), np.diff(ay_)))]
    px, py = np.interp(s * arc[-1], arc, ax_), np.interp(s * arc[-1], arc, ay_)
    return max(
        np.min(np.hypot(px - bx, py - by)) for bx, by in zip(x[keep] * sx, yb[keep] * sy)
    )


@pytest.mark.reference_pinned
@pytest.mark.parametrize('name', sorted(p.name for p in DATA.glob('*.csv')))
def test_the_two_reads_of_each_figure_curve_agree(name):
    """Read A (vector path) and read B (raster trace) of each digitised curve agree within the
    tolerance in the file header, in points of the source figure."""
    assert np.sum(~np.isnan(_read(name)[3])) > 10
    distance, tol = _read_distance(name)
    assert distance <= tol + 0.02


def _short(name):
    """Short label of a data file: X and the pressure [GPa] of a liquidus curve, X w for an
    eutectic composition, O T for the Fe-O eutectic temperature."""
    el = {'mori': 'S', 'mashino': 'C'}
    if '_liquidus_' in name:
        src, _, p_gpa = name.removesuffix('GPa.csv').split('_')
        return f'{el[src]}{p_gpa}'
    last = name.removesuffix('.csv').split('_')[-1]
    return 'O T' if last == 'T' else f'{last} w'


@pytest.mark.reference_pinned
def test_the_two_reads_figure(validation_plot):
    """The largest distance between the 2 reads of every data file, over its tolerance."""
    names = sorted(p.name for p in DATA.glob('*.csv'))
    ratios = np.array([d / tol for d, tol in map(_read_distance, names)])
    assert ratios.max() < 1.0 + 0.02 / 0.35

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.6))
        ax.barh(range(len(names)), ratios, alpha=0.7)
        ax.axvline(1.0, color=plt.rcParams['text.color'], lw=0.8, ls='--')
        ax.set_yticks(range(len(names)), [_short(n) for n in names])
        ax.set(xlabel='Read distance / tolerance', xlim=(0.0, 1.1))
        fig.tight_layout()
        return fig

    validation_plot(figure, 'core_alloy_liquidus_two_reads')


@pytest.mark.physics_invariant
def test_a_composition_past_the_eutectic_is_held_at_its_boundary():
    """Past the Fe-rich side the liquidus is that of the boundary composition and the flag is set;
    below it the flag is clear."""
    p = 135e9
    t_e, w_e = map(float, eutectic('S', p))
    past = AlloyLiquidus({'S': 1.5 * w_e})
    assert float(past.t_melt(p)) == pytest.approx(t_e, rel=1e-12)
    assert past.status(np.array([p]))['past_eutectic'].tolist() == [True]
    assert AlloyLiquidus({'S': 0.5 * w_e}).status(np.array([p]))['past_eutectic'].tolist() == [
        False
    ]
    just_past = AlloyLiquidus({'S': 1.05 * w_e})
    assert float(just_past.t_melt(p)) == pytest.approx(t_e, rel=1e-12)


@pytest.mark.physics_invariant
def test_beyond_the_fade_the_eutectic_temperature_is_homologous_and_flagged():
    """Above the end of the data the eutectic composition continues the last segment of its table
    while the slope fades over 40 GPa: 4.840, 3.284 and 15.25 wt% S, C and O 20 GPa above the
    end, held from 40 GPa above it at 4.810, 3.271 and 15.28 wt%; the eutectic temperature keeps
    its ratio to the pure-iron curve taken 20 GPa above the end; the flag marks the
    extrapolation."""
    for el in ('S', 'C', 'O'):
        hi = alloy._data()['range'][el][1]
        t_end, w_end = (float(v) for v in eutectic(el, hi * 1e9))
        h = 0.5 * alloy.HOMOLOGOUS_FADE_GPA
        t_fade = float(eutectic(el, (hi + 2.0 * h) * 1e9)[0])
        # the last table segment at q = hi + 16.875 GPa (P = hi + 20) and q = hi + 20 (P >= hi + 40)
        tab = alloy._table(f'fe_{el.lower()}_composition')
        slope = (tab[-1, 1] - tab[-2, 1]) / (tab[-1, 0] - tab[-2, 0])
        assert (tab[-1, 0], w_end) == (hi, pytest.approx(tab[-1, 1], rel=1e-12))
        for p_gpa, q in ((hi + h, hi + 16.875), (hi + 2.0 * h, hi + h), (500.0, hi + h)):
            expected = tab[-1, 1] + slope * (q - hi)
            assert float(eutectic(el, p_gpa * 1e9)[1]) == pytest.approx(expected, rel=1e-12)
        for p_gpa in (hi + 2.0 * h, 500.0):
            ratio = float(eutectic(el, p_gpa * 1e9)[0]) / float(T_FE(p_gpa * 1e9))
            assert ratio == pytest.approx(t_fade / float(T_FE((hi + 2.0 * h) * 1e9)), rel=1e-12)
        assert t_fade / float(T_FE((hi + 2.0 * h) * 1e9)) != t_end / float(T_FE(hi * 1e9))
    s = AlloyLiquidus({'S': 0.02}).status(np.array([135e9, 500e9]))
    assert s['extrapolated'].tolist() == [False, True]
    assert AlloyLiquidus({'Si': 0.02}).status(np.array([500e9]))['extrapolated'].tolist() == [
        False
    ]


def test_the_carbon_blend_window_on_the_page_is_the_window_of_the_code():
    """The Explanations page gives the C unit blend window of the code: 230 to 280 GPa, centred
    on C_UNIT_SWITCH_PA with the half width C_UNIT_BLEND_HALF_WIDTH_PA."""
    centre, half = alloy.C_UNIT_SWITCH_PA / 1e9, alloy.C_UNIT_BLEND_HALF_WIDTH_PA / 1e9
    page = (
        Path(__file__).parents[1] / 'docs' / 'Explanations' / 'core_alloy_liquidus.md'
    ).read_text()
    assert (
        f'over {centre - half:.0f} to {centre + half:.0f} GPa, a window centred on {centre:.0f} GPa'
        f' with a half width of {half:.0f} GPa (`C_UNIT_BLEND_HALF_WIDTH_PA`)'
    ) in page


@pytest.mark.physics_invariant
@pytest.mark.parametrize('w_c', [0.005, 0.01, 0.017, 0.018, 0.02, 0.03])
def test_the_carbon_unit_switch_adds_no_slope_dip(w_c, monkeypatch):
    """The Fe3C and Fe7C3 units blend over 230 to 280 GPa (half width 25 GPa). Across the blend
    the liquidus slope falls under 1.2 K/GPa below its lower edge value (1.08 K/GPa at most, at
    1.8 wt% C; 1.10 on a 0.025 GPa grid) and stays positive, at 3 wt% C above 1.6 K/GPa (1.67),
    so the blend sets no false snow margin. Half width 22 GPa dips 1.36 K/GPa; with the straight
    join the least slope at 3 wt% C is 1.30 K/GPa. Isolation check: with the Fe-C join above 270
    GPa held at the straight line the dip is the blend's own, under 1.0 K/GPa (0.80 at most, at
    1.7 wt% C); half width 5 GPa dips over 3 K/GPa and makes the slope negative from 1 wt% C."""

    def dip(liq):
        g = np.asarray(liq.gradient(np.linspace(230e9, 280e9, 101))) * 1e9
        edges = np.asarray(liq.gradient(np.array([229e9, 281e9]))) * 1e9
        return edges.min() - g.min()

    def least(liq):
        return np.asarray(liq.gradient(np.linspace(230e9, 280e9, 101))).min() * 1e9

    shipped = AlloyLiquidus({'C': w_c})
    assert dip(shipped) < 1.2
    assert least(shipped) > (1.6 if w_c == 0.03 else 0.0)
    x, y, d = alloy._data()['joins']['C']
    monkeypatch.setitem(alloy._data()['joins'], 'C', (x, y, np.array([d[1], d[1]])))
    assert dip(AlloyLiquidus({'C': w_c})) < 1.0
    monkeypatch.setattr(alloy, 'C_UNIT_BLEND_HALF_WIDTH_PA', 5.0e9)
    if w_c >= 0.01:
        assert dip(AlloyLiquidus({'C': w_c})) > 3.0
        assert least(AlloyLiquidus({'C': w_c})) < 0.0


@pytest.mark.slow
def test_the_blend_scan_gives_the_numbers_of_the_pages(monkeypatch):
    """A scan of 0.5 to 3 wt% C in steps of 0.1 wt%, on the 0.5 GPa grid of the blend test and a
    0.025 GPa grid, gives the blend numbers of both pages: the largest dip as shipped (1.08 and
    1.10 K/GPa, at 1.8 wt% C) and with the Fe-C join held at the straight line (0.80 and 0.81, at
    1.7 wt% C), half width 22 GPa at 1.8 wt% C (1.36 and 1.37), the least slope at 3 wt% C as
    shipped (1.67 and 1.66) and with the straight join (1.30), half width 5 GPa with the straight
    join (3.7 to 8.9 and up to 9.0), and the slopes at 229 and 281 GPa (2.0 to 9.3 K/GPa)."""
    contents = np.round(np.arange(0.005, 0.0301, 0.001), 3)
    grids = {'test': np.linspace(230e9, 280e9, 101), 'fine': np.linspace(230e9, 280e9, 2001)}

    def scan(grid):
        rows = []
        for w in contents:
            liq = AlloyLiquidus({'C': w})
            g = np.asarray(liq.gradient(grids[grid])) * 1e9
            edges = np.asarray(liq.gradient(np.array([229e9, 281e9]))) * 1e9
            rows.append((edges.min() - g.min(), g.min(), edges.min(), edges.max()))
        return np.array(rows)

    def shown(value, text):
        digits = len(text.partition('.')[2])
        return abs(value - float(text)) <= 0.5 * 10.0**-digits + 1e-9

    def at(w):
        return int(np.argmin(np.abs(contents - w)))

    found = {}
    for case, half_width, straight in [
        ('shipped', 25.0e9, False),
        ('line', 25.0e9, True),
        ('hw22', 22.0e9, False),
        ('hw5', 5.0e9, True),
    ]:
        with monkeypatch.context() as m:
            m.setattr(alloy, 'C_UNIT_BLEND_HALF_WIDTH_PA', half_width)
            if straight:
                x, y, d = alloy._data()['joins']['C']
                m.setitem(alloy._data()['joins'], 'C', (x, y, np.array([d[1], d[1]])))
            found[case] = {grid: scan(grid) for grid in grids}
    ship, line = found['shipped'], found['line']
    for grid, dip_ship, dip_line, hw22, least in [
        ('test', '1.08', '0.80', '1.36', '1.67'),
        ('fine', '1.10', '0.81', '1.37', '1.66'),
    ]:
        assert contents[np.argmax(ship[grid][:, 0])] == 0.018
        assert contents[np.argmax(line[grid][:, 0])] == 0.017
        assert shown(ship[grid][:, 0].max(), dip_ship), (grid, ship[grid][:, 0].max())
        assert shown(line[grid][:, 0].max(), dip_line), (grid, line[grid][:, 0].max())
        assert shown(found['hw22'][grid][at(0.018), 0], hw22)
        assert shown(ship[grid][at(0.03), 1], least)
    assert shown(line['test'][at(0.03), 1], '1.30')
    hw5 = found['hw5']
    assert shown(hw5['test'][:, 0].min(), '3.7') and shown(hw5['test'][:, 0].max(), '8.9')
    assert shown(hw5['fine'][:, 0].max(), '9.0')
    assert shown(ship['test'][:, 2].min(), '2.0') and shown(ship['test'][:, 3].max(), '9.3')
    root = Path(__file__).parents[1]
    explanation = (root / 'docs' / 'Explanations' / 'core_alloy_liquidus.md').read_text()
    validation = (root / 'docs' / 'Validation' / 'core_alloy_liquidus.md').read_text()
    for phrase in [
        'It is at most 1.10 K/GPa, at 1.8 wt% C',
        'the slopes are 2.0 to 9.3 K/GPa for 0.5 to 3 wt% C',
    ]:
        assert phrase in explanation, phrase
    for phrase in [
        '(at 1.8 wt% C, the largest of a scan of 0.5 to 3 wt% C in steps of 0.1 wt%) | 1.08 K/GPa'
        ' on the 0.5 GPa grid of the test; 1.10 K/GPa on a 0.025 GPa grid',
        '(at 1.7 wt% C, the largest of the same scan) | 0.80 K/GPa on the 0.5 GPa grid of the'
        ' test; 0.81 K/GPa on a 0.025 GPa grid',
        '3 wt% C, cubic join as shipped | 1.67 K/GPa on the 0.5 GPa grid of the test; 1.66 K/GPa'
        ' on a 0.025 GPa grid',
        '(1.8 wt% C, cubic join) | 1.36 K/GPa on the 0.5 GPa grid of the test; 1.37 K/GPa on a'
        ' 0.025 GPa grid',
        '| 3.7 to 8.9 K/GPa on the 0.5 GPa grid of the test; up to 9.0 K/GPa on a 0.025 GPa grid',
    ]:
        assert phrase in validation, phrase


_bad_value = st.one_of(
    st.just(True),
    st.just('0.01'),
    st.none(),
    st.just(float('nan')),
    st.just(float('inf')),
    st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
    st.just(1j),
)


@settings(max_examples=60, deadline=None)
@given(el=st.sampled_from(alloy.ELEMENTS), bad=_bad_value)
@example(el='S', bad=-0.01)
@example(el='C', bad=-1e-12)
def test_a_bad_mass_fraction_is_refused(el, bad):
    """A boolean, string, None, NaN, infinite, negative or complex fraction is refused."""
    with pytest.raises(ValueError, match='mass fraction'):
        AlloyLiquidus({el: bad})


@pytest.mark.parametrize('comp', [{'Mg': 0.01}, {'S': 0.6, 'O': 0.4}, [('S', 0.01)]])
def test_an_unknown_element_a_full_alloy_or_a_non_dict_is_refused(comp):
    """An element outside the list, fractions that sum to 1 and a non-dict are refused."""
    with pytest.raises(ValueError):
        AlloyLiquidus(comp)


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    s=st.floats(0.0, 0.08),
    c=st.floats(0.0, 0.03),
    o=st.floats(0.0, 0.10),
    si=st.floats(0.0, 0.08),
    p_gpa=st.floats(0.0, 600.0),
)
def test_the_liquidus_lies_below_iron_and_falls_with_sulfur(s, c, o, si, p_gpa):
    """Any valid alloy melts at or below pure iron, and on the Fe-rich side more S never raises
    the liquidus."""
    p = p_gpa * 1e9
    liq, more = (
        AlloyLiquidus({'S': s, 'C': c, 'O': o, 'Si': si}),
        AlloyLiquidus({'S': s + 0.005, 'C': c, 'O': o, 'Si': si}),
    )
    t = float(liq.t_melt(p))
    assert 0.0 < t <= float(T_FE(p)) * (1.0 + 1e-12)
    if not more.status(np.array([p]))['past_eutectic'][0]:  # past it, the boundary rule holds T
        assert float(more.t_melt(p)) <= t * (1.0 + 1e-12)


@pytest.mark.physics_invariant
def test_a_binary_with_a_non_positive_a_is_refused(monkeypatch):
    """A eutectic temperature above pure iron gives A <= 0; the concrete call refuses it."""
    monkeypatch.setitem(alloy._SIMON, 'S', (1.0e5, 21.0, 36.5, 2.07))
    with pytest.raises(ValueError, match='not positive|out of'):
        AlloyLiquidus({'S': 0.02}).t_melt(135e9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [1.01, float('nan'), -1.0])
def test_the_liquidus_guard_refuses_a_temperature_outside_zero_to_pure_iron(bad):
    """The guard of a concrete call refuses a liquidus above pure iron, non-finite or not
    positive, with every binary A valid."""
    p = np.array([135e9])
    t = np.asarray(T_FE(p)) * bad if bad != -1.0 else np.array([-1.0])
    with pytest.raises(ValueError, match='out of'):
        alloy._assert_invariants(p, t, {'S': np.array([0.5])})
    alloy._assert_invariants(p, np.asarray(T_FE(p)) * 0.9, {'S': np.array([0.5])})


@pytest.mark.physics_invariant
def test_a_bad_a_of_an_absent_element_is_refused(monkeypatch):
    """A binary with A <= 0 is refused even when its element is absent from the alloy, where the
    liquidus itself stays valid."""
    monkeypatch.setitem(alloy._SIMON, 'S', (1.0e5, 21.0, 36.5, 2.07))
    with pytest.raises(ValueError, match='not positive'):
        AlloyLiquidus({'O': 0.02}).t_melt(135e9)


_RISING = (
    [{'C': w} for w in (0.005, 0.01, 0.02, 0.03, 0.032)]
    + [{'S': w} for w in (0.01, 0.03, 0.048)]
    + [{'O': w} for w in (0.01, 0.05, 0.1)]
    + [
        {'S': 0.02, 'C': 0.005, 'O': 0.03, 'Si': 0.04},
        {'S': 0.03, 'O': 0.02},
    ]
)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'comp', _RISING, ids=lambda c: '+'.join(f'{k}{v:g}' for k, v in c.items())
)
def test_the_liquidus_rises_with_pressure(comp):
    """dT_liq/dP > 0 over 1 to 600 GPa (26 to 600 GPa with S) wherever the alloy is not past the
    eutectic, so no table node, anchor or end of the data sets a false top-down regime (S up to
    4.8 wt%; the next test pins the falling liquidus of 5.0 to 5.8 wt% S, and
    test_core_alloy_liquidus_low_pressure that of S alloys below 14 GPa)."""
    p = np.linspace(26e9 if 'S' in comp else 1e9, 600e9, 2393)
    liq = AlloyLiquidus(comp)
    inside = ~liq.status(p)['past_eutectic']
    slope = np.asarray(liq.gradient(p))[inside] * 1e9
    assert inside.sum() > 100
    assert slope.min() > 0.0, (p[inside][slope.argmin()] / 1e9, slope.min())


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('comp', 'slope_min', 'p_from', 'p_to'),
    [({'S': 0.049}, -0.042, 274.4, 275.2), ({'S': 0.050}, -0.167, 272.3, 275.8)]
    + [({'S': 0.054}, -0.643, 259.0, 278.2), ({'S': 0.058}, -0.508, 243.9, 261.4)]
    + [({'S': 0.060}, -0.435, 238.5, 252.1), ({'S': 0.070}, -0.072, 208.9, 209.9)]
    + [({'S': 0.04, 'C': 0.01}, -0.155, 270.9, 273.5)],
    ids=lambda v: '+'.join(f'{k}{x:g}' for k, x in v.items()) if isinstance(v, dict) else None,
)
def test_near_the_eutectic_the_liquidus_falls_where_the_read_curve_falls(
    comp, slope_min, p_from, p_to
):
    """The eutectic composition of Mori et al. (2017, Fig. 5) falls by 0.021 wt%/GPa at 250 to
    275 GPa, so near the eutectic, with dT/dP ~ dT_e/dP - |dT/dw| |dw_e/dP|, the liquidus of 4.9
    to 7 wt% S, and of S with C near their eutectic, falls with pressure there and rises outside
    the pinned interval [GPa]; the interval and least slope [K/GPa] pin the code's own output."""
    p = np.linspace(200e9, 320e9, 1201)
    liq = AlloyLiquidus(comp)
    inside = ~liq.status(p)['past_eutectic']
    g = np.asarray(liq.gradient(p)) * 1e9
    falling = p[inside & (g <= 0.0)] / 1e9
    assert g[inside].min() == pytest.approx(slope_min, abs=1e-3)
    assert (falling[0], falling[-1]) == pytest.approx((p_from, p_to), abs=0.2)
    assert np.all(g[inside & ((p < (p_from - 1.0) * 1e9) | (p > (p_to + 1.0) * 1e9))] > 0.0)


@pytest.mark.parametrize('comp', [{'Si': 0.05}, {'H': 0.01, 'N': 0.002}, {}])
def test_an_alloy_without_depressing_elements_has_a_nan_free_gradient(comp):
    """Without S, C and O the liquidus is the pure-iron curve; its gradient passes jax.debug_nans,
    which checks the branch that the X = 0 limit does not take."""
    with jax.debug_nans(True):
        g = float(AlloyLiquidus(comp).gradient(136e9))
    assert g == float(jax.grad(IronMeltingCurve.t_melt_pure)(136e9))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'comp',
    [{'S': 0.048}, {'C': 0.01}, {'C': 0.03}, {'O': 0.1}, {'S': 0.02, 'C': 0.005, 'O': 0.03}],
)
def test_the_end_of_the_data_adds_no_slope_step(comp):
    """Into the homologous rule above the end of the data the slope changes smoothly: between
    neighbouring points 0.1 GPa apart over 325 to 380 GPa it moves by under 0.1 K/GPa (measured
    at most 0.025; a held eutectic composition steps it by up to 3.7 K/GPa)."""
    g = np.asarray(AlloyLiquidus(comp).gradient(np.linspace(325e9, 380e9, 551))) * 1e9
    assert np.max(np.abs(np.diff(g))) < 0.1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('el', ['S', 'C', 'O'])
def test_the_composition_slope_at_zero_is_the_dilute_slope(el):
    """dT_liq/dw of a traced composition at w = 0 is the dilute slope, equal to the finite
    difference, not 0."""
    liq = AlloyLiquidus({})
    full = {e: 0.0 for e in alloy.ELEMENTS}

    def t_of(w):
        return liq.t_melt(135e9, {**full, el: w})

    at_zero = float(jax.grad(t_of)(0.0))
    h = 1e-7
    assert at_zero < -1.0e3
    assert at_zero == pytest.approx((float(t_of(h)) - float(t_of(0.0))) / h, rel=1e-4)


def test_a_traced_composition_takes_zero_for_missing_keys():
    """A traced composition with only some keys behaves like the full one; an unknown key still
    fails."""
    liq = AlloyLiquidus({})
    part = jax.grad(lambda s: liq.t_melt(135e9, {'S': s}))(0.02)
    full = jax.grad(lambda s: liq.t_melt(135e9, {**{e: 0.0 for e in alloy.ELEMENTS}, 'S': s}))(
        0.02
    )
    assert float(part) == float(full)
    with pytest.raises(ValueError, match='unknown light elements'):
        jax.grad(lambda s: liq.t_melt(135e9, {'Mg': s}))(0.02)


@pytest.mark.parametrize('zero_d', [jnp.asarray(0.02), np.asarray(0.02), np.float32(0.02)])
def test_a_zero_dimensional_array_is_a_mass_fraction(zero_d):
    """A 0-d NumPy or JAX array is a mass fraction like the float; a 1-d array is refused."""
    liq = AlloyLiquidus({})
    expected = float(liq.t_melt(135e9, {'S': float(zero_d)}))
    assert float(liq.t_melt(135e9, {'S': zero_d})) == expected
    with pytest.raises(ValueError, match='mass fraction'):
        AlloyLiquidus({'S': np.array([0.02])})


def test_o_is_flagged_beyond_its_composition_table():
    """The Fe-O composition table ends at 325 GPa, so O is extrapolated from there."""
    flags = AlloyLiquidus({'O': 0.05}).status(np.array([320e9, 327e9]))['extrapolated']
    assert flags.tolist() == [False, True]


@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    ('table', 'read'),
    [('fe_s_composition', 'mori2017_fig5_S'), ('fe_c_composition', 'mashino2019_fig3_C')]
    + [('fe_o_composition', 'oka2019_fig3_O'), ('fe_o_temperature', 'oka2019_fig4_T')],
)
def test_the_shipped_tables_are_the_first_read(table, read):
    """Every shipped eutectic table row inside the read range lies on read A of its figure."""
    shipped = alloy._table(table)
    _, x, ya, _ = _read(f'{read}.csv')
    scale = 1.0 if table == 'fe_o_temperature' else 100.0
    inside = (shipped[:, 0] >= x[0]) & (shipped[:, 0] <= x[-1])
    on_read = np.interp(shipped[inside, 0], x, ya) / scale
    assert inside.sum() > 40
    np.testing.assert_allclose(shipped[inside, 1], on_read, atol=0.06 if scale == 1.0 else 6e-6)


@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    ('name', 'el', 'p_gpa', 'rms_stated'),
    [('mori', 'S', 30, 2.6), ('mori', 'S', 130, 2.0), ('mori', 'S', 250, 4.6)]
    + [('mashino', 'C', 54, 46.5), ('mashino', 'C', 138, 175.1), ('mashino', 'C', 203, 103.5)]
    + [('mashino', 'C', 255, 105.1), ('mashino', 'C', 330, 70.1)],
)
def test_the_shipped_liquidus_misses_the_figure_curves_as_stated(name, el, p_gpa, rms_stated):
    """AlloyLiquidus with its own eutectic data against read A of the liquidus curves of Mori et
    al. (2017, Fig. 9) and Mashino et al. (2019, Fig. 8): the RMS [K] the docs state, kept from
    growing by more than 1 K; for C the shipped eutectic points differ from the ends of the drawn
    curves."""
    _, w, ta, _ = _read(f'{name}_liquidus_{p_gpa}GPa.csv')
    keep = w >= 0.0
    liq = AlloyLiquidus({})
    model = np.array([float(liq.t_melt(p_gpa * 1e9, {el: x / 100.0})) for x in w[keep]])
    assert np.sqrt(np.mean((model - ta[keep]) ** 2)) < rms_stated + 1.0


@pytest.mark.physics_invariant
def test_the_liquidus_slope_against_pressure(validation_plot):
    """The slope of the liquidus over 1 to 600 GPa for 4 alloys (26 to 600 GPa with S): positive
    for 2 wt% C, 4.8 wt% S and the mixed alloy, negative at 259 to 275 GPa for 5.4 wt% S near its
    eutectic."""
    p = np.linspace(1e9, 600e9, 1198)
    comps = {
        'C 2': {'C': 0.02},
        'S 4.8': {'S': 0.048},
        'S 5.4': {'S': 0.054},
        'mixed': {'S': 0.02, 'C': 0.005, 'O': 0.03, 'Si': 0.04},
    }
    slopes = {k: np.asarray(AlloyLiquidus(c).gradient(p)) * 1e9 for k, c in comps.items()}
    for k, g in slopes.items():
        low = (p > 259e9) & (p < 275e9)
        cut = p >= (26e9 if 'S' in comps[k] else 0.0)
        assert (g[low].min() < 0.0) if k == 'S 5.4' else (g[cut].min() > 0.0), k

    def figure():
        import matplotlib.pyplot as plt

        win = (p >= 150e9) & (p <= 400e9)
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        for k, g in slopes.items():
            ax.plot(p[win][::8] / 1e9, g[win][::8], label=k)
        ax.axhline(0.0, color=plt.rcParams['text.color'], lw=0.8, ls='--')
        ax.set(xlabel='Pressure [GPa]', ylabel='dT/dP [K/GPa]')
        opaque_legend(ax, title='wt%', loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_alloy_liquidus_slope')


@pytest.mark.reference_pinned
def test_up_to_the_end_of_the_data_the_eutectic_is_the_data():
    """At every table node up to the end of each binary's data the eutectic composition (and the
    Fe-O temperature) is the shipped table, and at 330 GPa the anchors: 5 wt% S, 3.35 wt% C and
    the Fe-C Simon fit."""
    for el in ('S', 'C', 'O'):
        lo, hi = alloy._data()['range'][el]
        tab = alloy._table(f'fe_{el.lower()}_composition')
        inside = (tab[:, 0] >= lo) & (tab[:, 0] <= hi)
        got = np.asarray(eutectic(el, tab[inside, 0] * 1e9)[1])
        np.testing.assert_allclose(got, tab[inside, 1], rtol=1e-12)
    t_o = alloy._table('fe_o_temperature')
    inside = t_o[:, 0] <= alloy._data()['range']['O'][1]
    got = np.asarray(eutectic('O', t_o[inside, 0] * 1e9)[0])
    np.testing.assert_allclose(got, t_o[inside, 1], rtol=1e-12)
    assert float(eutectic('S', 330e9)[1]) == pytest.approx(0.05, rel=1e-12)
    assert float(eutectic('C', 330e9)[1]) == pytest.approx(0.0335, rel=1e-12)
    t_ref, p_ref, a, c = alloy._SIMON['C']
    simon = t_ref * ((330.0 - p_ref) / a + 1.0) ** (1.0 / c)
    assert float(eutectic('C', 330e9)[0]) == pytest.approx(simon, rel=1e-12)


def test_the_composition_curvature_at_zero_is_the_finite_difference():
    """d2T/dw2 of a traced composition at w = 0 equals the finite difference of dT/dw."""
    liq = AlloyLiquidus({})

    def t_of(w):
        return liq.t_melt(135e9, {'S': w})

    h = 1e-7
    fd = (float(jax.grad(t_of)(h)) - float(jax.grad(t_of)(0.0))) / h
    assert float(jax.hessian(t_of)(0.0)) == pytest.approx(fd, rel=1e-3)


def test_a_fraction_is_a_mass_fraction():
    """A numbers.Real such as Fraction(1, 50) is a mass fraction like 0.02."""
    from fractions import Fraction

    with_fraction = float(AlloyLiquidus({'S': Fraction(1, 50)}).t_melt(135e9))
    assert with_fraction == float(AlloyLiquidus({'S': 0.02}).t_melt(135e9))


def test_a_huge_fraction_is_refused_as_a_mass_fraction():
    """A numbers.Real too large for a float is refused with the mass-fraction error."""
    from fractions import Fraction

    with pytest.raises(ValueError, match='mass fraction'):
        AlloyLiquidus({'S': Fraction(10**400)})


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('comp', 'p_cross', 'step'),
    [
        ({'S': 0.0485}, 347.99, 2.33),
        ({'S': 0.049}, 340.91, 3.35),
        ({'S': 0.0495}, 335.29, 3.72),
        ({'S': 0.05}, 330.01, 3.73),
        ({'C': 0.033}, 343.56, 2.28),
        ({'C': 0.0335}, 330.01, 2.80),
        ({'S': 0.04, 'C': 0.0065}, 333.40, 3.60),
        ({'O': 0.152}, 337.94, 1.72),
        ({'O': 0.1528}, 354.24, 0.28),
        ({'S': 0.048}, None, None),
        ({'C': 0.0325}, None, None),
        ({'O': 0.1529}, None, None),
    ],
)
def test_alloys_near_the_end_eutectic_cross_it_above_the_data(comp, p_cross, step):
    """The continued eutectic compositions move above the data, so an alloy whose sum of w_i /
    w_e,i passes 1 there crosses its eutectic once, at the stated pressure: S and C alloys and
    their mixtures into it (the S and C tables fall), O alloys out of it (the O table rises).
    The liquidus slope steps up there by the stated K/GPa; 4.8 wt% S, 3.25 wt% C and 15.29 wt% O
    do not cross up to 600 GPa."""
    p = np.arange(330.0, 600.0, 0.01) * 1e9
    liq = AlloyLiquidus(comp)
    past = liq.status(p)['past_eutectic']
    flips = np.flatnonzero(past[1:] != past[:-1])
    if p_cross is None:
        assert flips.size == 0
        return
    assert flips.size == 1 and past[0] == ('O' in comp)
    assert p[flips[0] + 1] / 1e9 == pytest.approx(p_cross, abs=0.02)
    g = [float(liq.gradient((p_cross + dp) * 1e9)) * 1e9 for dp in (-0.06, 0.05)]
    assert g[1] - g[0] == pytest.approx(step, abs=0.1)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('w_c', 'slope_min', 'p_from', 'p_to'),
    [
        (0.0323, None, None, None),
        (0.0324, -0.0069, 318.33, 323.29),
        (0.0330, -0.1083, 310.64, 335.34),
        (0.0332, -0.1416, 309.12, 336.04),
        (0.0340, -0.2668, 304.35, 318.11),
        (0.0347, -0.0530, 301.10, 302.50),
        (0.0348, None, None, None),
    ],
)
def test_the_fe_c_liquidus_falls_near_the_end_of_its_data_for_3_24_to_3_47_wt_percent(
    w_c, slope_min, p_from, p_to
):
    """Inside the eutectic, the liquidus of 3.24 to 3.47 wt% C falls with pressure between 301.1
    and 336.04 GPa (at 3.32 wt%), where the Fe-C composition join falls faster than its secant
    (least slope -0.267 K/GPa at 3.40 wt%); 3.23 and 3.48 wt% C do not fall."""
    p = np.arange(300.0, 380.0, 0.01) * 1e9
    liq = AlloyLiquidus({'C': w_c})
    inside = ~liq.status(p)['past_eutectic']
    g = np.asarray(liq.gradient(p)) * 1e9
    falling = p[inside & (g < 0.0)] / 1e9
    if slope_min is None:
        assert falling.size == 0
    else:
        assert g[inside].min() == pytest.approx(slope_min, abs=1e-3)
        assert (falling[0], falling[-1]) == pytest.approx((p_from, p_to), abs=0.02)


def test_the_gradient_takes_a_pressure_array_of_any_shape():
    """gradient() returns dT/dP in the shape of its pressure input, a 2-D array included."""
    liq = AlloyLiquidus({'S': 0.02, 'C': 0.005})
    p = np.linspace(10e9, 300e9, 6)
    flat = np.asarray(liq.gradient(p))
    np.testing.assert_allclose(np.asarray(liq.gradient(p.reshape(2, 3))), flat.reshape(2, 3))
    assert np.shape(liq.gradient(50e9)) == ()


JOINS = {
    'S': ('fe_s_composition', 'mori2017_fig5_S', 275.0),
    'C': ('fe_c_composition', 'mashino2019_fig3_C', 270.0),
}
JOIN_ALLOYS = {
    'S': [{'S': 0.01}, {'S': 0.02}, {'S': 0.048}],
    'C': [{'C': 0.01}, {'C': 0.02}, {'C': 0.03}],
}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_each_eutectic_joins_its_330_gpa_end_value_without_a_slope_step(
    validation_plot, monkeypatch
):
    """The Fe-S and Fe-C eutectic compositions follow the read curves of Mori et al. (2017, Fig.
    5) to 275 GPa and Mashino et al. (2019, Fig. 3) to 270 GPa, then join the 330 GPa rows (5 wt%
    S, Hirose et al. 2021, p. 649; 3.35 wt% C, Mashino et al. 2019, Fig. 8) by a cubic with the
    slope of the read curve at its start and of the straight line at 330 GPa. Both ends are the
    table, the composition falls strictly between them, and the liquidus slope steps at the start
    by under 1e-3 K/GPa (1.9e-4 at most; 0.05 with O, whose table has nodes at 270 and 275 GPa);
    the straight line steps it there by 1.0 to 3.4 K/GPa (S), 0.4 to 1.0 K/GPa (C) and 0.18
    K/GPa or more (the alloy with O)."""
    mixed = {'S': 0.02, 'C': 0.005, 'O': 0.03}

    def steps():
        out = []
        for el, (_, _, x0) in JOINS.items():
            for comp in JOIN_ALLOYS[el] + [mixed]:
                g = AlloyLiquidus(comp).gradient(np.array([x0 - 1e-3, x0, x0 + 1e-3]) * 1e9)
                out.append((np.ptp(np.asarray(g)) * 1e9, 0.05 if 'O' in comp else 1e-3))
        return out

    for el, (table, _, node) in JOINS.items():
        tab = alloy._table(table)
        x0, x1 = tab[-2, 0], tab[-1, 0]
        assert (x0, x1) == (node, 330.0)
        flag = AlloyLiquidus({el: 0.01}).status(np.array([x0, 330.0, 330.5]) * 1e9)
        assert flag['extrapolated'].tolist() == [False, False, True]
        w_slope = jax.grad(lambda q, el=el: eutectic(el, q * 1e9)[1])
        read_slope = (tab[-2, 1] - tab[-3, 1]) / (x0 - tab[-3, 0])
        secant = (tab[-1, 1] - tab[-2, 1]) / (x1 - x0)
        assert abs(secant / read_slope - 1.0) > 0.4  # the table itself has a kink at x0
        w = np.asarray(eutectic(el, np.linspace(x0, x1, 1101) * 1e9)[1])
        np.testing.assert_allclose(w[[0, -1]], tab[-2:, 1], rtol=1e-12)
        assert np.all(np.diff(w) < 0.0)
        for p_gpa, slope in ((x0, read_slope), (x1, secant)):
            for dp in (-1e-3, 0.0, 1e-3):
                assert float(w_slope(p_gpa + dp)) == pytest.approx(slope, rel=1e-3), (el, dp)
    assert all(step < bound for step, bound in steps())
    with monkeypatch.context() as m:
        for el, (x, y, d) in alloy._data()['joins'].items():
            m.setitem(alloy._data()['joins'], el, (x, y, np.array([d[1], d[1]])))
        assert all(step > bound for step, bound in steps())

    def figure(el):
        import matplotlib.pyplot as plt

        p = np.linspace(150.0, 370.0, 221)
        ink = plt.rcParams['text.color']
        table, read, _ = JOINS[el]
        tab = alloy._table(table)
        _, x, ya, yb = _read(f'{read}.csv')
        keep = x >= 150.0
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.0, 3.2), layout='constrained')
        ax.plot(x[keep], ya[keep], lw=5, alpha=0.3, label='read A')
        ax.plot(x[keep], yb[keep], 'x', ms=4, label='read B')
        node = tab[:, 0] >= 150.0
        ax.plot(tab[node, 0], 100.0 * tab[node, 1], 'o', ms=3, color=ink, label='table')
        ax.plot(p, 100.0 * np.asarray(eutectic(el, p * 1e9)[1]), label='Aragog')
        ax.plot(tab[-2:, 0], 100.0 * tab[-2:, 1], '--', lw=1.0, label='straight line')
        ax.set(ylabel=f'Eutectic {el} [wt%]', yticks={'S': (6, 8), 'C': (3.4, 3.6)}[el])
        for comp in JOIN_ALLOYS[el][::2]:
            g = np.asarray(AlloyLiquidus(comp).gradient(p * 1e9)) * 1e9
            bx.plot(p, g, label=f'{100.0 * comp[el]:g} wt% {el}')
        bx.set(ylabel='dT/dP [K/GPa]', yticks=(0, 5, 10))
        for a in (ax, bx):
            a.axvline(tab[-2, 0], color=ink, lw=0.6, alpha=0.4)
            opaque_legend(a, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.supxlabel('Pressure [GPa]')
        assert_legend_clear(fig)
        return fig

    for el in JOINS:
        validation_plot(
            lambda el=el: figure(el), f'core_alloy_liquidus_eutectic_join_{el.lower()}'
        )


@pytest.mark.parametrize(
    ('rows', 'why'),
    [
        ([[0.0, 1.0], [1.0, 2.0], [2.0, 1.5]], 'read slope against the secant'),
        ([[0.0, 100.0], [1.0, 0.0], [2.0, -1.0]], 'read slope 100 times the secant'),
        ([[0.0, 1.0], [1.0, 0.0], [2.0, 0.0]], 'flat end with a falling read slope'),
        ([[0.0, 5.000001], [1.0, 1.0], [2.0, 0.0]], 'read slope just above 4 times the secant'),
        ([[0.0, 0.0], [1.0, 1e-200], [2.0, 0.0]], 'opposite slopes whose product underflows'),
        ([[0.0, 1.0], [1.0, np.nan], [2.0, 0.5]], 'a missing value'),
        ([[0.0, 1.0], [1.0, 0.9], [1.0, 0.5]], 'a repeated pressure'),
        ([[0.0, 3.0], [2.0, 2.0], [1.0, 2.5]], 'a falling pressure'),
        ([[0.0, 3.0], [1.0, 2.0]], 'only 2 rows'),
    ],
)
def test_a_join_that_cannot_be_monotone_is_refused(rows, why):
    """Fritsch & Carlson (1980, p. 240, Lemmas 1 and 2): a join whose end slopes leave the
    monotone region, or whose last rows are not 3 rising pressures with finite slopes, is
    refused with the reason; joins at alpha = 4 and 3.9 are accepted."""
    with pytest.raises(Exception) as err:
        alloy._end_join(np.array(rows))
    assert err.type is ValueError
    err.match('3 rising pressures' if why.startswith(('a ', 'only')) else 'not monotone')
    x, y, d = alloy._end_join(np.array([[0.0, 3.0], [1.0, 2.0], [3.0, 1.5]]))
    np.testing.assert_array_equal(d, [-1.0, -0.25])
    np.testing.assert_array_equal((x, y), ([1.0, 3.0], [2.0, 1.5]))
    d = alloy._end_join(np.array([[0.0, 4.9], [1.0, 1.0], [2.0, 0.0]]))[2]
    assert d[0] == pytest.approx(-3.9)


def _read_slope(t):
    """Slope of the last read segment of a composition table [wt fraction/GPa]."""
    return (t[-2, 1] - t[-3, 1]) / (t[-2, 0] - t[-3, 0])


@pytest.mark.parametrize(
    ('name', 'label', 'end'),
    [
        ('fe_c_composition', 'Fe-C', lambda t: 1e-3),
        ('fe_s_composition', 'Fe-S', lambda t: 1e-4),
        ('fe_s_composition', 'Fe-S', lambda t: -1e-4),
        ('fe_s_composition', 'Fe-S', lambda t: (t[-1, 0] - t[-2, 0]) * _read_slope(t) / 4.01),
    ],
    ids=[
        'C end rises against the falling read curve',
        'S end rises against the falling read curve',
        'S read slope 112 times the secant',
        'S read slope 4.01 times the secant',
    ],
)
def test_a_shipped_table_with_a_bad_join_fails_at_load(monkeypatch, name, label, end):
    """A composition table whose last rows break the monotone join stops the first use of the
    tables, before any liquidus value is computed: an Fe-C or Fe-S end above the last read node,
    against the falling read curve, and Fe-S ends whose read slope is 112 and 4.01 times the
    secant, past the monotone limit of 4."""
    real = alloy._table

    def bad(table):
        tab = real(table)
        if table == name:
            tab[-1, 1] = tab[-2, 1] + end(tab)
        return tab

    alloy._data.cache_clear()
    monkeypatch.setattr(alloy, '_table', bad)
    try:
        with pytest.raises(ValueError, match=f'{label}.*not monotone'):
            alloy._data()
    finally:
        monkeypatch.undo()
        alloy._data.cache_clear()
    assert alloy._data()['range'][label[-1]] == (0.0, 330.0)


def _least_slope(x, y, d):
    """Least of dw/dP along the secant over the cubic, in exact rational arithmetic, divided by
    the largest of |d0|, |d1| and |secant|; below zero the cubic turns back."""
    x0, x1, y0, y1, d0, d1 = (Fraction(v) for v in (*x, *y, *d))
    s = (y1 - y0) / (x1 - x0)
    if s == 0:
        return Fraction(0) if d0 == d1 == 0 else Fraction(-1)
    a, b = 3 * (d0 + d1 - 2 * s), 2 * (3 * s - 2 * d0 - d1)
    t = [Fraction(0), Fraction(1)] + ([-b / (2 * a)] if a and 0 < -b / (2 * a) < 1 else [])
    least = min(((a * u + b) * u + d0) * (1 if s > 0 else -1) for u in t)
    return least / max(abs(d0), abs(d1), abs(s))


@settings(max_examples=300, deadline=None)
@given(
    w=st.lists(st.floats(-5.0, 5.0, allow_nan=False), min_size=3, max_size=3),
    gaps=st.lists(st.floats(0.1, 10.0), min_size=2, max_size=2),
)
@example(w=[1.0, 0.5, 0.0], gaps=[1.0, 1.0])
@example(w=[0.0, -2.0, -2.5], gaps=[1.0, 1.0])
@example(w=[1.0, 1.0, 0.5], gaps=[1.0, 1.0])
@example(w=[1.0, 0.0, 5e-324], gaps=[1.0, 2.0])
@example(w=[3.9999999999999996, 0.0, -1.0], gaps=[1.0, 1.0])
@example(w=[4.000000000000001, 0.0, -1.0], gaps=[1.0, 1.0])
@example(w=[4.000000000000002, 0.0, -1.0], gaps=[1.0, 1.0])
@example(w=[4.00000001, 0.0, -1.0], gaps=[1.0, 1.0])
def test_an_accepted_join_is_monotone_and_a_refused_one_is_not(w, gaps):
    """Over random last rows, the load check agrees with the exact slope of the cubic: an accepted
    join never runs against its secant, and a refused one does at an end or at its extremum,
    or lies within round-off of that boundary when the floating-point slopes are not exact."""
    x = np.cumsum([0.0, *gaps])
    rows = np.c_[x, w]
    exact = [
        (Fraction(w[i + 1]) - Fraction(w[i])) / (Fraction(x[i + 1]) - Fraction(x[i]))
        for i in (0, 1)
    ]
    try:
        xs, ys, d = alloy._end_join(rows)
    except ValueError:
        least = _least_slope(x[1:], w[1:], exact)
        rounded = any(Fraction(float(v)) != e for v, e in zip(np.diff(w) / np.diff(x), exact))
        assert least < 0 or (rounded and least < 1e-12)
    else:
        np.testing.assert_array_equal((xs, ys), (x[1:], w[1:]))
        assert _least_slope(xs, ys, d) >= -1e-12
        v = np.asarray(alloy._hermite(np.linspace(xs[0], xs[1], 201), xs, ys, d))
        assert np.all(np.diff(v) * np.sign(ys[1] - ys[0]) >= -1e-12 * max(1.0, abs(v).max()))


@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(el=st.sampled_from(['S', 'C']), z=st.floats(0.0, 1.0), w=st.floats(1e-6, 0.06))
def test_inside_a_join_the_eutectic_and_the_liquidus_stay_bounded(el, z, w):
    """Between the end of a read curve and 330 GPa the eutectic composition lies between its end
    values and the liquidus is finite and at most the pure-iron curve."""
    tab = alloy._table(JOINS[el][0])
    p = (tab[-2, 0] + z * (tab[-1, 0] - tab[-2, 0])) * 1e9
    w_e = float(eutectic(el, p)[1])
    assert tab[-1, 1] * (1.0 - 1e-12) <= w_e <= tab[-2, 1] * (1.0 + 1e-12)
    t = float(AlloyLiquidus({el: w}).t_melt(p))
    assert np.isfinite(t) and 0.0 < t <= float(T_FE(p)) * (1.0 + 1e-12)


def _uncovered(text, phrases):
    """Digits of ``text`` left after every phrase and every list marker is removed."""
    for phrase in phrases:
        assert phrase in text, phrase
        text = text.replace(phrase, ' ')
    return re.findall(r'.{0,30}\d.{0,30}', re.sub(r'(?m)^\s*\d+\. ', ' ', text))


@pytest.mark.physics_invariant
def test_the_shell_first_script_gives_the_numbers_of_the_limits_page(capsys):
    """tools/core_alloy_shell_first.py gives every number of the Limits example on the
    Explanations page (core module defaults, 1 wt% S) and of the sentence on the Fe-S data cut at
    275 GPa, to half a unit of its last shown digit; no number of that text is left unchecked; the
    order and identity of the crossings match the stages of the cooling; main() prints numbers();
    the fade width and the joins are restored after numbers() and after main()."""
    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location(
        'shell_first', root / 'tools' / 'core_alloy_shell_first.py'
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    joins = {el: np.concatenate(j) for el, j in alloy._data()['joins'].items()}

    def restored():
        assert alloy.HOMOLOGOUS_FADE_GPA == 40.0
        for el, j in alloy._data()['joins'].items():
            np.testing.assert_array_equal(np.concatenate(j), joins[el])

    n = mod.numbers()
    restored()
    page = (root / 'docs' / 'Explanations' / 'core_alloy_liquidus.md').read_text()
    limits = page[page.index('- On an Earth-like core') : page.index('- Below 14 GPa')]
    cut = page[page.index('Ending the S data at 275 GPa') :]
    cut = cut[: cut.index('wt% S.') + 6]
    core, f40, f20, line, cs = n['core'], n['fade40'], n['fade20'], n['line'], n['cut_s']
    assert core == {
        **{k: _FACTORY_DEFAULTS[k] for k in ('rho_cen', 'length_scale', 'alpha', 'c_p')},
        'r_cmb_km': 3480.0,
        'p_cmb_gpa': 136.0,
    }

    def touch(below):
        near = [t for t in f40['touch'] if abs(t[1] - below) < 0.01]
        assert len(near) == 1, (below, f40['touch'])
        return near[0]

    t1, t2, t3 = touch(0.86), touch(4.86), touch(5.95)
    st = f40['stages']
    assert [x['n'] for x in st] == [0, 2, 3, 1, 3, 1]
    _, two, first3, one, second3, last = st
    # each crossing continues into the next stage: highest pressure first in every stage
    assert two['start'][0] > two['start'][1] and abs(two['start'][0] - f40['p_first']) < 1.0
    assert np.allclose(first3['start'][1:], two['end'], atol=0.2)
    assert abs(first3['start'][0] - n['p_centre']) < 0.01
    assert (
        np.allclose(first3['end'][:2], t1[0], atol=1.0)
        and abs(one['start'][0] - first3['end'][2]) < 0.2
    )
    assert abs(second3['start'][0] - one['end'][0]) < 0.2
    assert np.allclose(second3['start'][1:], t2[0], atol=1.0)
    assert np.allclose(second3['end'][:2], t3[0], atol=1.0)
    assert abs(last['start'][0] - second3['end'][2]) < 0.2
    assert two['end'][0] > two['start'][0] and two['end'][1] < two['start'][1]
    assert one['end'][0] < one['start'][0]
    at = f40['at']
    assert at[5.94].size == 3 and at[5.96].size == 1
    assert abs(at[5.96][0] - at[5.94].min()) < 0.5 and at[5.94][1] - at[5.96][0] > 15.0
    assert f20['p_first'] == n['p_centre'] and f20['r_first'] == 0.0
    fw = n['fade_window']
    pairs = [
        (n['w_s'] * 100, '1', 'On an Earth-like core the liquidus of 1 wt% S'),
        (n['p_centre'], '358', 'The centre (358 GPa)'),
        (n['table_end'], '330', 'lies above the 330 GPa end of the tables'),
        (fw[1] - fw[0], '40', 'its whole window, 40 GPa from 330 to 370 GPa'),
        (fw[0], '330', 'its whole window, 40 GPa from 330 to 370 GPa'),
        (fw[1], '370', 'its whole window, 40 GPa from 330 to 370 GPa'),
        (f40['width'], '40', 'With a width of 40 GPa'),
        (f40['p_first'], '324', 'in a shell at 324 GPa (a radius of 1254 km)'),
        (f40['r_first'], '1254', 'in a shell at 324 GPa (a radius of 1254 km)'),
        (f20['width'], '20', 'with 20 GPa it starts to freeze at the centre'),
        (line['p_first'], '313', 'with the straight line it lies at 313 GPa (1458 km)'),
        (line['r_first'], '1458', 'with the straight line it lies at 313 GPa (1458 km)'),
        (core['rho_cen'], '12500', 'a central density of 12500 kg/m$^3$'),
        (core['length_scale'] / 1e3, '7272', 'a length scale of 7272 km'),
        (core['alpha'] * 1e5, '1.35', 'expansivity of $1.35 \\times 10^{-5}$ K$^{-1}$'),
        (core['c_p'], '840', 'a heat capacity of 840 J/kg/K'),
        (
            core['r_cmb_km'],
            '3480',
            'a radius of 3480 km and 136 GPa at the core-mantle boundary',
        ),
        (
            core['p_cmb_gpa'],
            '136',
            'a radius of 3480 km and 136 GPa at the core-mantle boundary',
        ),
        (n['p_centre'], '357.6', 'so 357.6 GPa at the centre'),
        (n['w_s'] * 100, '1', 'reaches the liquidus of 1 wt% S'),
        (f40['t_c'], '4319.7', '4319.7 K with the 40 GPa fade'),
        (f40['width'], '40', '4319.7 K with the 40 GPa fade'),
        (f20['width'], '20', 'unless they name the 20 GPa fade'),
        (f40['hotter'], '5.0', '1. **5.0 K above $T_c$.**'),
        (f40['p_first'], '324', 'first touches the liquidus at 324 GPa, a radius of 1254 km'),
        (f40['r_first'], '1254', 'first touches the liquidus at 324 GPa, a radius of 1254 km'),
        (f40['above'], '13.6', 'up to 13.6 K above the liquidus from 259 to 358 GPa'),
        (259.0, '259', 'up to 13.6 K above the liquidus from 259 to 358 GPa'),
        (n['p_centre'], '358', 'up to 13.6 K above the liquidus from 259 to 358 GPa'),
        (f40['hotter'], '5.0', '2. **From 5.0 K above $T_c$ to $T_c$.**'),
        (
            two['end'][0],
            '344',
            'The higher-pressure crossing moves to higher pressure, up to 344 GPa',
        ),
        (
            two['end'][1],
            '304',
            'the lower-pressure crossing moves to lower pressure, down to 304 GPa',
        ),
        (t1[1], '0.86', '3. **From 0 to 0.86 K below $T_c$.**'),
        (first3['start'][0], '358', 'a third crossing starts there, at 358 GPa'),
        (first3['n'], '3', 'The adiabat crosses the liquidus 3 times:'),
        (first3['low'][1], '344', 'twice between 344 and 358 GPa'),
        (first3['high'][0], '358', 'twice between 344 and 358 GPa'),
        (first3['low'][2], '302', 'once at 302 to 304 GPa'),
        (first3['high'][2], '304', 'once at 302 to 304 GPa'),
        (2, '2', 'The 2 higher-pressure crossings meet at 351 GPa'),
        (t1[0], '351', 'The 2 higher-pressure crossings meet at 351 GPa'),
        (n['table_end'], '330', 'above the 330 GPa end of the tables, and vanish'),
        (n['step_k'], '0.01', 'A scan in steps of 0.01 K finds the last 3 crossings at 0.85 K'),
        (first3['n'], '3', 'A scan in steps of 0.01 K finds the last 3 crossings at 0.85 K'),
        (
            first3['below'][1],
            '0.85',
            'A scan in steps of 0.01 K finds the last 3 crossings at 0.85 K',
        ),
        (one['below'][0], '0.86', '4. **From 0.86 to 4.86 K below $T_c$.**'),
        (one['below'][1], '4.86', '4. **From 0.86 to 4.86 K below $T_c$.**'),
        (
            one['start'][0],
            '302',
            'The lower-pressure crossing remains alone. It moves to lower pressure, from 302 to 290 GPa',
        ),
        (
            one['end'][0],
            '290',
            'The lower-pressure crossing remains alone. It moves to lower pressure, from 302 to 290 GPa',
        ),
        (t2[1], '4.86', '5. **From 4.86 to 5.95 K below $T_c$.**'),
        (t3[1], '5.95', '5. **From 4.86 to 5.95 K below $T_c$.**'),
        (t2[1], '4.86', 'appears 4.86 K below $T_c$ at 269 GPa'),
        (t2[0], '269', 'appears 4.86 K below $T_c$ at 269 GPa'),
        *zip(
            f40['slopes'],
            ('7.14', '7.58', '7.32', '7.37'),
            (
                '(7.14 to 7.58 K/GPa from 259 to 275 GPa)',
                '(7.14 to 7.58 K/GPa from 259 to 275 GPa)',
                '(7.32 to 7.37 K/GPa)',
                '(7.32 to 7.37 K/GPa)',
            ),
        ),
        (259.0, '259', '(7.14 to 7.58 K/GPa from 259 to 275 GPa)'),
        (275.0, '275', '(7.14 to 7.58 K/GPa from 259 to 275 GPa)'),
        (second3['n'], '3', 'again crosses the liquidus 3 times'),
        (5.0, '5.0', 'at 5.0 K below $T_c$ the crossings are at 289.0, 271.7 and 265.5 GPa'),
        *[
            (
                v,
                f'{v:.1f}',
                'at 5.0 K below $T_c$ the crossings are at 289.0, 271.7 and 265.5 GPa',
            )
            for v in at[5.0]
        ],
        (
            n['step_k'],
            '0.01',
            'A scan in steps of 0.01 K finds 3 crossings from 4.87 to 5.94 K',
        ),
        (second3['n'], '3', 'A scan in steps of 0.01 K finds 3 crossings from 4.87 to 5.94 K'),
        (
            second3['below'][0],
            '4.87',
            'A scan in steps of 0.01 K finds 3 crossings from 4.87 to 5.94 K',
        ),
        (
            second3['below'][1],
            '5.94',
            'A scan in steps of 0.01 K finds 3 crossings from 4.87 to 5.94 K',
        ),
        (last['below'][0], '5.95', '6. **5.95 K below $T_c$.**'),
        (
            one['start'][0],
            '302',
            'The crossing that came from 302 GPa and the higher-pressure crossing of the new pair meet at 281 GPa, on the cubic',
        ),
        (
            t3[0],
            '281',
            'The crossing that came from 302 GPa and the higher-pressure crossing of the new pair meet at 281 GPa, on the cubic',
        ),
        (
            at[5.94].max(),
            '281',
            'The lower-pressure crossing of the new pair stays, so between 5.94 and 5.96 K below $T_c$ the highest-pressure crossing moves from 281 to 259 GPa',
        ),
        (
            at[5.96][0],
            '259',
            'The lower-pressure crossing of the new pair stays, so between 5.94 and 5.96 K below $T_c$ the highest-pressure crossing moves from 281 to 259 GPa',
        ),
        (last['end'][0], '255', 'At 7 K below $T_c$ it lies at 255 GPa'),
        (last['below'][1], '7', 'At 7 K below $T_c$ it lies at 255 GPa'),
        (f20['width'], '20', 'With a 20 GPa fade, $T_c$ is 4329.4 K'),
        (f20['t_c'], '4329.4', 'With a 20 GPa fade, $T_c$ is 4329.4 K'),
        (-f20['k324'], '4.7', 'at 324 GPa when the core-mantle boundary is 4.7 K colder'),
        (324.0, '324', 'at 324 GPa when the core-mantle boundary is 4.7 K colder'),
        (cs['end'], '275', 'Ending the S data at 275 GPa'),
        (cs['anchor'] * 100, '5', 'the cubic to the 5 wt% S anchor'),
        (n['p_centre'], '358', 'the centre of an Earth-like core (358 GPa)'),
        (cs['rise'][0], '45', 'by 45 K for 1 wt% S'),
        (cs['w'][0] * 100, '1', 'by 45 K for 1 wt% S'),
        (cs['rise'][1], '81', 'by 81 K for 2 wt% S'),
        (cs['w'][1] * 100, '2', 'by 81 K for 2 wt% S'),
    ]
    for value, shown, phrase in pairs:
        digits = len(shown.partition('.')[2])
        assert abs(value - float(shown)) <= 0.5 * 10.0**-digits + 1e-9, (shown, value, phrase)
        assert shown in phrase and phrase in limits + cut, phrase
    phrases = sorted({ph for _, _, ph in pairs}, key=len, reverse=True)
    assert _uncovered(limits, [p for p in phrases if p in limits]) == []
    assert _uncovered(cut, [p for p in phrases if p in cut]) == []
    mod.main()
    restored()
    printed = capsys.readouterr().out.splitlines()
    assert printed == [f'{k}: {v}' for k, v in mod.flat(n)]
