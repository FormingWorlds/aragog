"""Validation of the heat law of a solid iron core (docs/Validation/core_solid_layer.md).

The creep law is compared with the measured steps of Nishihara et al. (2023), the critical
Rayleigh number with the internally heated sphere of Deguen et al. (2013), the stress exponent
with the box runs of Christensen (1985), and the temperature of the iron surface with the exact
solution of 2 layers in series and with a root search that shares no formula with the code.
"""

from __future__ import annotations

import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import R as GAS_CONSTANT
from scipy.optimize import brentq, minimize_scalar

from aragog.core.module import build_core_module_budget
from aragog.core.solid_layer import RA_CRIT_SOLID, creep_rate, layer_coefficient

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

DATA = Path(__file__).resolve().parent / 'validation' / 'data'
# Nishihara et al. (2023): melting point of iron at 17 GPa [K], activation volume [m^3/mol]
T_MELT_17, V_STAR = 1990.0, 1.4e-6
# Iron core of a planet of 8 Earth masses: 1,075 GPa and 18,540 kg/m^3 at the boundary.
CORE = dict(
    rho_cen=32888.9,
    length_scale=8961.8e3,
    c_p=840.0,
    adiabat_mode='power_law',
    adiabat_exponent=0.37,
    adiabat_pressure_shift=21e9,
    melting_curve='quadratic',
    t_m0=11500.0,
    t_m1=0.0,
    t_m2=0.0,
)
R_CMB, P_CMB = 6.785e6, 1.075e12
MANTLE_FLUX = 33500.0  # [W/m^2] of the mantle layer over CONTRAST [K], as at freezing
CONTRAST = 556.0


def _rows(name):
    """Rows of a data file; the numbers as floats, an empty cell as NaN."""

    def number(text):
        try:
            return float(text) if text else np.nan
        except ValueError:
            return text

    with (DATA / f'{name}.csv').open() as fh:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _columns(rows, *names):
    return tuple(np.array([row[name] for row in rows]) for name in names)


def _budget(law, viscosity=None, k_core=130.0):
    """Core of the 8 Earth-mass planet with the layer ``law``."""
    params = dict(CORE, k_core=k_core, solid_creep=law)
    if viscosity is not None:
        params['solid_viscosity'] = viscosity
    return build_core_module_budget(params, r_cmb=R_CMB, p_cmb_fallback=P_CMB)


def _clear_plot(fig, ax):
    """Put the legend below the panel, clear of its labels."""
    entries = len(ax.get_legend_handles_labels()[1])
    fig.tight_layout(rect=(0, 0.02 + 0.06 * -(-entries // 2), 1, 1))
    legend = fig.legend(loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.canvas.draw()
    assert legend.get_window_extent().y1 < ax.get_tightbbox().y0
    return fig


def _stress_of_law(rate, temperature):
    """Stress [GPa] at which the creep law of the code gives ``rate`` [1/s] at 17 GPa."""
    return np.array(
        [
            brentq(
                lambda s: float(np.log(creep_rate(s * 1e9, t, T_MELT_17) / e)),
                1e-3,
                1e2,
                xtol=1e-12,
            )
            for e, t in zip(rate, temperature)
        ]
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_creep_law_meets_the_measured_steps_of_iron(validation_plot):
    """Nishihara et al. (2023), Table 1 above 800 K (23 steps) and Fig. 7a (22 markers).

    The rates are normalised to 17 GPa with the activation volume of the paper. The markers carry
    the stress factors that the authors gave each run. The factors of the table are a fit of the
    law to these steps, so they measure the scatter within a run, and the figure the law.
    """
    rows = _rows('nishihara2023_table1')
    pressure, temperature, rate, factor = _columns(
        rows, 'pressure_GPa', 'temperature_K', 'strain_rate_per_s', 'run_factor'
    )
    planes = np.array([[row[k] for k in row if k.startswith('stress_')] for row in rows])
    mean = np.nanmean(planes, axis=1)
    assert len(rows) == 23 and factor.min() > 0.67 and factor.max() < 1.34
    stress = mean * factor
    rate = rate * np.exp((pressure - 17.0) * 1e9 * V_STAR / (GAS_CONSTANT * temperature))
    ratio = stress / _stress_of_law(rate, temperature)
    assert abs(np.median(ratio) - 1.0) <= 0.05
    assert ratio.min() > 0.75 and ratio.max() < 1.25
    assert abs(np.median(ratio / factor) - 1.0) <= 0.05  # as measured, without a factor

    fig_t, fig_s, fig_rate = _columns(
        _rows('nishihara2023_fig7a'), 'temperature_K', 'stress_GPa', 'strain_rate_per_s'
    )
    marker = fig_s / _stress_of_law(fig_rate, fig_t)
    assert abs(np.median(marker) - 1.0) <= 0.05
    assert marker.min() > 0.75 and marker.max() < 1.25
    # each step at 823 and 873 K has its marker in the figure, which holds the factor of its run
    miss = np.abs(np.log([stress / fig_s[:, None], rate / fig_rate[:, None]]))
    miss[:, fig_t[:, None] != temperature] = np.inf
    step = miss.sum(axis=0).argmin(axis=1)
    miss_stress, miss_rate = miss[:, np.arange(len(fig_t)), step]
    np.testing.assert_array_equal(np.sort(step), np.flatnonzero(temperature != 848.0))
    assert miss_stress.max() < 0.02 and miss_rate.max() < 0.10

    def median_of(exponent, enthalpy):
        """Median ratio for another stress exponent or activation enthalpy [J/mol] at 17 GPa."""
        unit = 10**12.5 * np.exp(-enthalpy / (GAS_CONSTANT * temperature))
        return np.median(stress / (rate / unit) ** (1.0 / exponent))

    enthalpy = 15.8 * GAS_CONSTANT * T_MELT_17
    assert median_of(4.0, enthalpy) == pytest.approx(np.median(ratio), rel=1e-6)
    assert median_of(3.0, enthalpy) > 1.2
    assert median_of(4.0, enthalpy - 20e3) > 1.8

    def steps():
        """Law and measured steps at 17 GPa."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
        x = np.array([0.15, 1.6])  # a power law is straight here
        for t, symbol, colour in zip((873.0, 848.0, 823.0), 'sD^', colours[1:4]):
            here = temperature == t
            ax.plot(x, creep_rate(x * 1e9, t, T_MELT_17), color=colour, label=f'law, {t:.0f} K')
            ax.plot(stress[here], rate[here], symbol, color=colour, label=f'step, {t:.0f} K')
        ax.plot(fig_s, fig_rate, 'o', ms=11, mfc='none', label='marker of Fig. 7a')
        ax.lines[-1].set_color(plt.rcParams['text.color'])
        ax.set(xscale='log', yscale='log')
        ax.set(xlabel='stress [GPa]', ylabel='strain rate [1/s]')
        ax.set_xticks([0.2, 0.5, 1.0], ['0.2', '0.5', '1'])
        ax.set_xticks([], minor=True)
        return _clear_plot(fig, ax)

    def distance():
        """Distance from the measurements to the iron at the top of a planet's core."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 5.4))
        z = np.linspace(0.95, 2.6, 30)
        ax.plot(z, creep_rate(1e9, 1.0, z), label='law')
        ax.plot(T_MELT_17 / temperature, rate / stress**4, 'o', label='measured steps')
        ax.axvspan(1.005, 1.439, alpha=0.2, label='solid iron layer of a planet')
        ax.set(yscale='log', xlabel='melting point / temperature')
        ax.set(ylabel='rate / stress$^4$ [1/s/GPa$^4$]')
        return _clear_plot(fig, ax)

    validation_plot(steps, 'core_solid_creep_law')
    validation_plot(distance, 'core_solid_creep_distance')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_critical_number_gives_the_temperature_of_a_heated_sphere(validation_plot):
    """Deguen et al. (2013), Fig. 11a: mean excess temperature of an internally heated sphere.

    In their units (length r, temperature S r^2 / (6 kappa)) the heat made in the sphere needs
    the surface flux 2, so the excess is the contrast at which the layer carries the flux 2.
    """
    ra, runs, ra_2, runs_2 = _columns(
        _rows('deguen2013_fig11a'), 'Ra', 'mean_excess', 'Ra_read2', 'mean_excess_read2'
    )
    np.testing.assert_allclose(ra_2, ra, rtol=0.003)
    np.testing.assert_allclose(runs_2, runs, rtol=0.001)

    def excess(rayleigh, **kw):
        c = layer_coefficient(
            1.0, 1.0, buoyancy=rayleigh, diffusivity=1.0, conductivity=1.0, **kw
        )
        return np.asarray((2.0 / c) ** 0.75)

    law = excess(ra)
    np.testing.assert_allclose(law, (8.0 * RA_CRIT_SOLID / ra) ** 0.25, rtol=1e-12)
    assert np.max(np.abs(runs / law - 1.0)) < 0.10
    # The critical number of a layer between rigid plates, 1,708, misses every point.
    assert np.min(excess(ra, ra_crit=1708.0) / runs) > 2.5
    slope, slope_law = np.polyfit(np.log(ra), np.log(np.c_[runs, law]), 1)[0]
    assert slope_law == pytest.approx(slope, abs=0.02)

    def figure():
        """The 8 points of the figure, the law and the limit of 10 %."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        x = np.geomspace(7e4, 4e8, 30)
        ax.plot(x, excess(x), label='layer with the critical number 20')
        ax.plot(x, 1.1 * excess(x), '--', lw=0.9, color='C2', label='limit of the test, 10 %')
        ax.plot(x, 0.9 * excess(x), '--', lw=0.9, color='C2')
        ax.plot(ra, runs, 'D', color='C1', label='sphere, Deguen et al. (2013)')
        ax.set(
            xscale='log',
            yscale='log',
            xlabel='Rayleigh number',
            ylabel=r'mean excess temperature [$S r^2 / 6 \kappa$]',
        )
        return _clear_plot(fig, ax)

    validation_plot(figure, 'core_solid_sphere')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_iron_surface_meets_the_exact_solution_of_two_layers(validation_plot):
    """Constant viscosity under a mantle flux a (T_s - T_m)^(4/3): both fluxes have the same
    power, so the contrast of the iron is dT / (1 + (c / a)^(3/4)) exactly."""
    a = MANTLE_FLUX / CONTRAST ** (4.0 / 3.0)
    t_core = 11490.0
    t_mantle = t_core - CONTRAST

    def mantle_flux(t_s, xp=jnp):
        return a * xp.maximum(t_s - t_mantle, 0.0) ** (4.0 / 3.0)

    viscosity = np.concatenate([[1.0], 10.0 ** np.arange(2.0, 31.0, 2.0)])
    exact, code, code_jax, flux = [], [], [], []
    for eta in viscosity:
        budget = _budget('constant', float(eta))
        layer = budget.solid_layer
        p = layer.properties(budget)
        c = 130.0 * (p.buoyancy / (20.0 * p.diffusivity * eta)) ** (1.0 / 3.0)
        exact.append(CONTRAST / (1.0 + float(c / a) ** 0.75))
        t_np, q_np = layer.surface_np(p, t_core, t_mantle, lambda t: mantle_flux(t, np))
        t_jax, q_jax = layer.surface(p, jnp.float64(t_core), t_mantle, mantle_flux)
        code.append(t_core - t_np)
        code_jax.append(t_core - float(t_jax))
        flux.append((q_np, float(q_jax)))
    exact = np.array(exact)
    np.testing.assert_allclose(code, exact, rtol=0.0, atol=1e-8 * CONTRAST)
    np.testing.assert_allclose(code_jax, exact, rtol=0.0, atol=1e-8 * CONTRAST)

    ratio, ratio_jax = np.array(flux).T / MANTLE_FLUX
    exact_ratio = (1.0 - exact / CONTRAST) ** (4.0 / 3.0)
    np.testing.assert_allclose(ratio, exact_ratio, rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(ratio_jax, exact_ratio, rtol=1e-6, atol=1e-10)
    assert np.all(np.diff(ratio) < 0.0)
    assert ratio[0] > 0.95  # soft iron: the law without a layer
    assert ratio[-1] < 1e-7  # stiff iron: no heat
    assert 0.02 < ratio[viscosity == 1e12][0] < 0.5  # neither end

    def figure():
        """Flux over the flux without a layer against the viscosity of the iron."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ax.plot(viscosity, exact_ratio, label='exact solution')
        ax.plot(viscosity, ratio, 'o', mfc='none', color='C1', label='code')
        ax.set(
            xscale='log',
            yscale='log',
            xlabel='viscosity of solid iron [Pa s]',
            ylabel='heat flux / flux without layer',
        )
        return _clear_plot(fig, ax)

    validation_plot(figure, 'core_solid_limits')


def _nusselt_ratio(rows, linear):
    """Nusselt number of the layer over that of each run with the stress exponent 3.

    The critical number comes from the runs with constant viscosity at the same Nusselt number,
    so only the step from the exponent 1 to 3 is tested. A stress and a rate of uniaxial
    compression are 3^(1/2) and 2 / 3^(1/2) of the invariants of the paper, so the rate is
    s^n / 3^((n + 1) / 2).
    """
    ra_1, nu_1 = _columns(linear, 'Ra0', 'Nu')
    out = []
    for row in rows:
        x, y = np.log(nu_1), np.log(ra_1)
        k = int(np.clip(np.searchsorted(x, np.log(row['Nu'])) - 1, 0, len(x) - 2))
        slope = (y[k + 1] - y[k]) / (x[k + 1] - x[k])
        ra = np.exp(y[k] + slope * (np.log(row['Nu']) - x[k]))
        contrast = row['mean_T']  # of the cold layer, in units of the box
        c = layer_coefficient(
            3.0,
            np.exp(0.5 * np.log(row['exp_theta']) * contrast) / 3.0**2,
            buoyancy=row['Ra0'],
            diffusivity=1.0,
            conductivity=1.0,
            ra_crit=ra * 0.5 * (0.5 / row['Nu']) ** 3,
        )
        out.append(float(c) * contrast ** (8.0 / 5.0) / row['Nu'])
    return np.array(out)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_layer_meets_box_runs_with_the_stress_exponent_three(validation_plot):
    """Christensen (1985), Tables I and IV: 11 runs without temperature dependence, 25 %."""
    rows = _rows('christensen1985_boxes')
    linear = [r for r in rows if r['stress_exponent'] == 1.0]
    power = [r for r in rows if r['stress_exponent'] == 3.0]
    even = [r for r in power if r['exp_theta'] == 1.0]
    ratio = _nusselt_ratio(even, linear)
    assert len(linear) == 5 and len(even) == 11
    assert ratio.min() > 0.75 and ratio.max() < 1.25
    # Without the conversion to compression the layer is 3^(4/5) times too strong.
    assert np.all(ratio * 9.0**0.2 > 1.25)

    def figure():
        """Ratio of the layer to the runs, with and without temperature dependence."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        ink = plt.rcParams['text.color']
        ax.axhspan(0.75, 1.25, alpha=0.12, color=ink, lw=0, label='limit for the filled points')
        ax.plot(
            [r['Ra0'] for r in even], ratio, 'o', label='same viscosity at each temperature'
        )
        for theta, marker in ((10.0, 's'), (100.0, 'D'), (1000.0, '^')):
            some = [r for r in power if r['exp_theta'] == theta and r['Nu'] > 4.7]
            ax.plot(
                [r['Ra0'] for r in some],
                _nusselt_ratio(some, linear),
                marker,
                mfc='none',
                label=f'cold side {theta:,.0f} times stiffer',
            )
        ax.set(
            xscale='log',
            ylim=(0.4, 1.6),
            xlabel='Rayleigh number of the run',
            ylabel='heat flow, layer / run',
        )
        return _clear_plot(fig, ax)

    validation_plot(figure, 'core_solid_boxes')


def _flux_from_equations(contrast, t_core, k_core, buoyancy, density):
    """Flux [W/m^2] of a layer at Ra = 20 from Eq. 5 of Nishihara et al. (2023) by a search for
    its thickness, with the stress in GPa; the largest one of all layers up to ``contrast``."""
    diffusivity = k_core / (density * CORE['c_p'])

    def flux(x):
        def miss(log_d):
            d = np.exp(log_d)
            stress = buoyancy * x * d
            rate = 10**12.5 * (stress / 1e9) ** 4 * np.exp(-15.8 * 11500.0 / (t_core - x / 2))
            return np.log(buoyancy * x * d**3 * rate / (diffusivity * stress) / 20.0)

        return k_core * x / np.exp(brentq(miss, np.log(1e-3), np.log(1e8), xtol=1e-14))

    best = minimize_scalar(
        lambda x: -flux(x),
        bounds=(1e-6 * contrast, contrast),
        method='bounded',
        options=dict(xatol=1e-9 * contrast),
    )
    return max(-best.fun, flux(contrast))


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_flux_solves_the_layer_equations(validation_plot):
    """Flux of the creep law against a root search over the thickness of the layer, below and
    above its largest value, for 2 conductivities; relative tolerance 1e-9."""
    contrasts = np.array([1e-3, 1.0, 100.0, 1000.0, 4000.0, 5000.0, 7000.0, 9000.0])
    found = {}
    for k_core in (130.0, 260.0):
        budget = _budget('nishihara2023', k_core=k_core)
        layer = budget.solid_layer
        p = layer.properties(budget)
        density = float(budget.profiles.density(R_CMB))
        for t_core in (11490.0, 10000.0):
            code = np.array([float(layer.flux(x, t_core, p)) for x in contrasts])
            reference = [
                _flux_from_equations(x, t_core, k_core, float(p.buoyancy), density)
                for x in contrasts
            ]
            np.testing.assert_allclose(code, reference, rtol=1e-9)
            assert np.all(np.diff(code) >= 0.0)
            found[k_core, t_core] = np.array(reference)
    np.testing.assert_allclose(  # flux as k^(5/6): the layer grows thinner as heat spreads slower
        found[260.0, 11490.0], 2.0 ** (5.0 / 6.0) * found[130.0, 11490.0], rtol=1e-9
    )
    small = found[130.0, 11490.0]
    assert np.log10(small[1] / small[0]) / 3.0 == pytest.approx(5.0 / 3.0, abs=1e-3)

    def figure():
        """Flux against the contrast in the iron for the 2 conductivities."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        x = np.geomspace(50.0, 11000.0, 80)
        for k_core, colour in ((130.0, 'C0'), (260.0, 'C1')):
            budget = _budget('nishihara2023', k_core=k_core)
            p = budget.solid_layer.properties(budget)
            y = [float(budget.solid_layer.flux(v, 11490.0, p)) for v in x]
            ax.plot(x, y, color=colour, label=f'code, {k_core:.0f} W/m/K')
            ax.plot(
                contrasts[2:],
                found[k_core, 11490.0][2:],
                'o',
                mfc='none',
                color=colour,
                label=f'root search, {k_core:.0f} W/m/K',
            )
        ax.set(
            xscale='log',
            yscale='log',
            xlabel='temperature contrast in the iron [K]',
            ylabel='heat flux [W/m$^2$]',
        )
        return _clear_plot(fig, ax)

    validation_plot(figure, 'core_solid_flux')
