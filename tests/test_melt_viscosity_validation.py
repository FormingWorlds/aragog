"""Validation of the melt viscosity law against measured and simulated viscosities of MgSiO3.

The published values are in ``tests/validation/data/mgsio3_melt_viscosity.csv``. The states with
``use = fit`` are the ones the law was fitted to; those with ``use = test`` were not used. The
cases are described in ``docs/Validation/melt_viscosity.md``.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('jax')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from aragog.eos.entropy_phase import EntropyPhaseEvaluator  # noqa: E402
from aragog.jax.phase import PhaseParams, evaluate_phase  # noqa: E402
from aragog.rheology_melt import log10_melt_viscosity  # noqa: E402
from tests.conftest import (  # noqa: E402
    EOS_DIR,
    assert_figure_legend_below,
    entropy_eos_copy,
    entropy_eos_jax,
    needs_eos,
)

pytestmark = [pytest.mark.unit, pytest.mark.reference_pinned, pytest.mark.timeout(120)]

DATA = Path(__file__).parent / 'validation' / 'data' / 'mgsio3_melt_viscosity.csv'
READ_ERROR = 0.02  # largest relative difference of 2 readings of one figure point
SOLID, CONSTANT = 1.0e22, 100.0  # [Pa s] the solid and the constant melt viscosity of PROTEUS


def _viscosity(pressure, temperature):
    """Viscosity of the law [Pa s] at ``pressure`` [GPa] and ``temperature`` [K]."""
    return 10.0 ** log10_melt_viscosity(temperature, np.asarray(pressure) * 1e9)


def _hot_fit(pressure, temperature):
    """The fit of Luo et al. (2021, caption of Fig. 1) to their states from 3500 to 5000 K."""
    p = np.asarray(pressure)
    a = -8.00 + 0.00377 * p - 0.000315 * p**2
    return np.exp(a + (5470.0 + 123.0 * p + 0.963 * p**2) / (temperature - 1000.0))


def _published(**select):
    """Arrays of the rows of the table whose columns have the values in ``select``."""
    with DATA.open() as fh:
        rows = [r for r in csv.DictReader(fh) if all(r[k] == v for k, v in select.items())]
    names = ('pressure_GPa', 'temperature_K', 'viscosity_Pas', 'second_read_Pas')
    P, T, eta, second = (np.array([float(r[k] or 'nan') for r in rows]) for k in names)
    return P, T, eta, second


def _legend_below(fig, columns):
    """One legend of all axes below the figure, clear of the data and the axis labels. Each
    marker lies inside its axes."""
    entries = {}
    for ax in fig.axes:
        low, high = sorted(ax.get_ylim())
        marked = [ln.get_ydata() for ln in ax.lines if ln.get_marker() not in ('None', None)]
        assert all(np.all((low < y) & (y < high)) for y in marked)
        entries.update({text: h for h, text in zip(*ax.get_legend_handles_labels())})
    fig.legend(
        entries.values(), entries, loc='outside lower center', ncols=columns, fontsize=10
    )
    assert_figure_legend_below(fig)
    return fig


@pytest.mark.physics_invariant
def test_the_law_meets_the_measured_viscosity_at_1_bar(validation_plot):
    """At 1 bar and 1987 to 2268 K the law is within a factor of 1.5 of the 4 values that Urbain
    et al. (1982) measured. The fit of Luo et al. (2021) to hotter states, used at 1987 K, is
    not. The 2 readings of each point agree to 2 percent."""
    _, T, eta, second = _published(set='urbain_1982')
    assert T.size == 4
    np.testing.assert_allclose(second, eta, rtol=READ_ERROR)
    assert np.abs(np.log(_viscosity(0.0, T) / eta)).max() < np.log(1.5)
    assert np.log(eta[0] / _hot_fit(0.0, T[0])) > np.log(1.5)

    def figure():
        """Viscosity at 1 bar against temperature: the law, the fit to hot states, the data."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 5.2), layout='constrained')
        grid = np.linspace(1700.0, 3500.0, 60)
        ax.semilogy(grid, _viscosity(0.0, grid), '-', label='law')
        ax.semilogy(
            grid, _hot_fit(0.0, grid), '--', label='Luo et al. (2021), fit above 3500 K'
        )
        band = np.array([1.5, 1.0 / 1.5])[:, None] * eta
        ax.errorbar(
            T, eta, yerr=[eta - band[1], band[0] - eta], fmt='o', capsize=4,
            label='measured, Urbain et al. (1982); bars: factor 1.5',
        )  # fmt: skip
        ax.set(xlabel='Temperature [K]', ylabel='Viscosity [Pa s]')
        return _legend_below(fig, 1)

    validation_plot(figure, 'melt_viscosity_1bar')


@pytest.mark.physics_invariant
def test_the_law_matches_the_91_simulated_states_of_its_fit(validation_plot):
    """Over the 91 states of Luo et al. (2021) and Luo and Deng (2025), 0 to 1160 GPa and 2200 to
    14,000 K, the rms factor between the law and the simulations is at most 1.20 and no state is
    off by more than a factor of 2. A pressure taken in units 1000 times too small fails."""
    P, T, eta, _ = _published(use='fit')
    assert (P.size, P.max(), T.min(), T.max()) == (91, pytest.approx(1160, abs=1), 2200, 14000)
    off = np.log(_viscosity(P, T) / eta)
    assert np.exp(np.sqrt(np.mean(off**2))) <= 1.20
    assert np.exp(np.abs(off).max()) <= 2.0
    assert np.exp(np.sqrt(np.mean(np.log(_viscosity(P / 1e3, T) / eta) ** 2))) > 2.0

    def figure():
        """Isotherms of the law with the simulated states, and the ratio of the two."""
        import matplotlib.pyplot as plt

        fig, (ax, low) = plt.subplots(
            2, 1, figsize=(7.5, 8.0), sharex=True, layout='constrained', height_ratios=(2, 1)
        )
        for marker, t in zip('os^D', (2500, 3000, 5000, 14000)):
            at = T == t
            grid = np.geomspace(1.0, P[at].max() + 1.0, 30) - 1.0
            (line,) = ax.semilogy(grid, _viscosity(grid, t), '-')
            ax.semilogy(
                P[at], eta[at], marker, color=line.get_color(), mfc='none', label=f'{t} K'
            )
        low.semilogy(P, np.exp(off).round(3), 'o', mfc='none', ms=5)
        for factor in (0.5, 1.0, 2.0):
            low.axhline(factor, ls=':', lw=1.2, color=low.xaxis.label.get_color())
        low.set(xlabel='Pressure [GPa]', ylabel='Law / simulation', ylim=(0.35, 2.9))
        low.set_yticks([0.5, 1.0, 2.0], ['0.5', '1', '2'])
        low.minorticks_off()
        low.set_xscale('symlog', linthresh=10.0)
        low.set_xticks([0, 5, 10, 100, 1000], ['0', '5', '10', '100', '1000'])
        low.set_xlim(-1.0, 1500.0)
        ax.minorticks_off()
        ax.set_ylabel('Viscosity [Pa s]')
        return _legend_below(fig, 4)

    validation_plot(figure, 'melt_viscosity_fit')


BLIND = {
    'cochain_2017_sample1': 'measured, sample 1 of Cochain et al. (2017)',
    'cochain_2017_sample2': 'measured, sample 2 of Cochain et al. (2017)',
    'wan_2007': 'simulated, Wan et al. (2007)',
    'karki_stixrude_2010': 'simulated, Karki and Stixrude (2010)',
}


@pytest.mark.physics_invariant
def test_the_law_meets_data_that_it_was_not_fitted_to(validation_plot):
    """The geometric mean of law over data lies within a factor of 1.4 for each of 4 sets that
    the fit did not use: 2 sets of measurements at 1 to 8 GPa and 2 sets of simulations up to
    155 GPa. The fit of Luo et al. (2021) to hotter states misses 2 of the 4 sets."""
    ratio, hot = {}, {}
    for name in BLIND:
        P, T, eta, second = _published(set=name)
        ratio[name] = (P, T, _viscosity(P, T) / eta)
        read_twice = np.isfinite(second)
        np.testing.assert_allclose(second[read_twice], eta[read_twice], rtol=READ_ERROR)
        assert abs(np.mean(np.log(ratio[name][2]))) < np.log(1.4)
        hot[name] = abs(np.mean(np.log(_hot_fit(P, T) / eta)))
    assert [r[0].size for r in ratio.values()] == [9, 9, 3, 19]
    assert min(hot['cochain_2017_sample1'], hot['wan_2007']) > np.log(1.4)

    def figure():
        """Law over data against pressure for each set, with the mean of each set."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 6.0), layout='constrained')
        for marker, (name, label) in zip('osD^', BLIND.items()):
            P, _, r = ratio[name]
            mean = np.exp(np.mean(np.log(r)))
            ax.loglog(P, r, marker, mfc='none', label=f'{label}: mean {mean:.2f}')
        ink = ax.xaxis.label.get_color()
        ax.axhline(1.0, ls='-', lw=1.0, color=ink)
        for factor in (1.0 / 1.4, 1.4):
            ax.axhline(factor, ls=':', lw=1.2, color=ink)
        ax.set(xlabel='Pressure [GPa]', ylabel='Law / published value', ylim=(0.25, 4.5))
        ax.set_yticks([0.3, 0.5, 1.0, 2.0, 4.0], ['0.3', '0.5', '1', '2', '4'])
        ax.set_xticks([1, 3, 10, 30, 100], ['1', '3', '10', '30', '100'])
        ax.minorticks_off()
        return _legend_below(fig, 1)

    validation_plot(figure, 'melt_viscosity_blind')


@pytest.mark.physics_invariant
def test_the_slope_in_temperature_is_that_of_the_law(validation_plot):
    """The slope d ln(eta) / dT that JAX derives equals the closed form -B 1000 / (T - 1000)^2 to
    1e-10 and the central difference of the NumPy law to 1e-5, at each simulated state; it is
    negative at each. B follows from 2 values of the law at one pressure. The solver takes this
    slope in its Jacobian."""

    def closed_form(P, T):
        ln_eta = [np.log(_viscosity(P, t)) for t in (2000.0, 11000.0)]
        B = (ln_eta[0] - ln_eta[1]) / (1000.0 / 1000.0 - 1000.0 / 10000.0)
        return -B * 1000.0 / (T - 1000.0) ** 2

    slope = jax.vmap(
        jax.grad(lambda t, p: np.log(10.0) * log10_melt_viscosity(t, p, xp=jnp)), (0, 0)
    )
    P, T, _, _ = _published(use='fit')
    P = np.maximum(P, 0.0)
    derived, h = np.asarray(slope(jnp.asarray(T), jnp.asarray(P * 1e9))), 1e-3 * T
    difference = np.log(_viscosity(P, T + h) / _viscosity(P, T - h)) / (2.0 * h)
    np.testing.assert_allclose(derived, closed_form(P, T), rtol=1e-10)
    np.testing.assert_allclose(difference, derived, rtol=1e-5)
    assert derived.max() < 0.0

    def figure():
        """Size of the slope against temperature at 4 pressures: closed form and JAX."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 5.2), layout='constrained')
        grid, marks = np.geomspace(1600.0, 14000.0, 60), np.geomspace(1700.0, 13000.0, 9)
        for marker, p in zip('os^D', (0.0, 25.0, 135.0, 1000.0)):
            (line,) = ax.semilogy(grid, -1e3 * closed_form(p, grid), '-')
            at = np.asarray(slope(jnp.asarray(marks), jnp.full(marks.size, p * 1e9)))
            ax.semilogy(
                marks,
                -1e3 * at,
                marker,
                mfc='none',
                color=line.get_color(),
                label=f'{p:.0f} GPa',
            )
        ax.set(
            xlabel='Temperature [K]', ylabel=r'$-\,\mathrm{d}\ln\eta/\mathrm{d}T$ [per 1000 K]'
        )
        return _legend_below(fig, 4)

    validation_plot(figure, 'melt_viscosity_slope')


@needs_eos
@pytest.mark.physics_invariant
def test_the_mush_blends_the_solid_with_the_melt_at_the_node(validation_plot):
    """Along a column of entropy at 10, 50 and 130 GPa the viscosity of a node is that of the law
    where all is melt, and the geometric mean of melt and solid at the transition (melt fraction
    0.4), with the melt at the temperature of the node. Both codes agree to 1e-10. The melt at
    the temperature of the liquidus gives a mean that is off by more than 10 percent."""
    eos, eos_jax = entropy_eos_copy(EOS_DIR), entropy_eos_jax()
    kwargs = dict(viscosity_solid=SOLID, viscosity_liquid=CONSTANT, matprop_smooth_width=0.01)
    curves = {}
    for p in (10.0, 50.0, 130.0):
        S_sol, S_liq = (
            float(np.squeeze(f(np.atleast_1d(p * 1e9))))
            for f in (eos.solidus_entropy, eos.liquidus_entropy)
        )
        g = np.union1d(np.linspace(-0.05, 1.05, 221), [0.4, 1.3])
        S, P = S_sol + g * (S_liq - S_sol), np.full(g.size, p * 1e9)
        ev = EntropyPhaseEvaluator(eos, 10.0, melt_viscosity='mgsio3', **kwargs)
        ev.set_pressure(P)
        ev.set_entropy(S)
        ev.update()
        eta, T = np.asarray(ev.viscosity()), np.asarray(ev.temperature())
        params = PhaseParams(melt_viscosity='mgsio3', **kwargs)
        in_jax = evaluate_phase(eos_jax, params, jnp.asarray(P), jnp.asarray(S)).viscosity
        np.testing.assert_allclose(np.asarray(in_jax), eta, rtol=1e-10)
        melt, mid = np.searchsorted(g, 1.3), np.searchsorted(g, 0.4)
        assert eta[melt] == pytest.approx(_viscosity(p, T[melt]), rel=1e-10)
        assert eta[mid] == pytest.approx(np.sqrt(SOLID * _viscosity(p, T[mid])), rel=1e-10)
        at_liquidus = np.sqrt(SOLID * _viscosity(p, np.interp(1.0, g, T)))
        assert abs(at_liquidus / eta[mid] - 1.0) > 0.1
        curves[p] = g[:-1], eta[:-1]
        fixed = EntropyPhaseEvaluator(eos, 10.0, **kwargs)
        fixed.set_pressure(P)
        fixed.set_entropy(S)
        fixed.update()
    constant = g[:-1], np.asarray(fixed.viscosity())[:-1]

    def figure():
        """Viscosity against the melt fraction: from solid to melt, and the melt side alone."""
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 5.0), layout='constrained')
        ink = left.xaxis.label.get_color()
        left.semilogy(*(c[::4] for c in constant), ':', color=ink, label='100 Pa s')
        left.semilogy(*(c[::4] for c in curves[50.0]), '-', color=ink, label='law, 50 GPa')
        for style, p in zip(('--', '-', '-.'), curves):
            x, y = (c[curves[p][0] > 0.7][::4] for c in curves[p])
            color = ink if p == 50.0 else None
            right.semilogy(x, y, style, color=color, label=f'law, {p:.0f} GPa')
        right.set_yticks([0.01, 0.02, 0.05], ['0.01', '0.02', '0.05'])
        right.minorticks_off()
        for ax in (left, right):
            ax.set_xlabel('Melt fraction')
        left.set_ylabel('Viscosity [Pa s]')
        return _legend_below(fig, 4)

    validation_plot(figure, 'melt_viscosity_mush')


@pytest.mark.physics_invariant
def test_both_codes_hold_the_same_law(validation_plot):
    """The NumPy and the JAX law agree to 1e-12 in log10 of the viscosity on a grid of 25 by 40
    states from 1000 to 14,000 K and 0 to 1500 GPa, below the range of the law included."""
    T, P = np.linspace(1000.0, 14000.0, 40), np.linspace(0.0, 1500.0e9, 25)
    grid = np.meshgrid(T, P)
    in_jax = np.asarray(jax.jit(lambda t, p: log10_melt_viscosity(t, p, xp=jnp))(*grid))
    off = np.abs(in_jax - log10_melt_viscosity(*grid))
    assert off.max() < 1e-12
    assert np.abs(in_jax).max() > 1.0

    def figure():
        """Largest difference of the 2 codes at each temperature, against the tolerance."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.0, 4.8), layout='constrained')
        floor = 1e-17
        ax.semilogy(
            T, off.max(axis=0) + floor, 'o', mfc='none', label='largest over 25 pressures'
        )
        ax.axhline(1e-12, ls=':', color=ax.xaxis.label.get_color(), label='tolerance')
        ax.set(
            xlabel='Temperature [K]',
            ylabel=r'JAX $-$ NumPy in $\log_{10}\eta$',
            ylim=(1e-16, 1e-11),
        )
        return _legend_below(fig, 2)

    validation_plot(figure, 'melt_viscosity_two_codes')
