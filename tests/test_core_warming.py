"""A pure-iron core that is heated (``freezing = 'centre'``): its inner core melts back.

The heat of a pure-iron core is a function of its temperature alone, so the inner core that
grows on cooling melts on warming with the same heat. The published case is the Earth core of
Nimmo (2015a), Treatise on Geophysics 2nd ed., ch. 8.02, run backward: the chapter integrates
from today to the time without an inner core, which is a core that takes heat in.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from aragog.core.budget import CoreEnergyBudget
from aragog.core.melting import IronMeltingCurve
from aragog.core.module import build_core_module_budget
from tests.conftest import assert_figure_legend_below
from tests.test_core_nimmo_benchmarks import GYR, L_H, MODELS, T_C, _curve, _profiles

pytestmark = pytest.mark.unit

Q_IN = 10e12  # CMB heat flow of ch. 8.02, Table 5 (p. 46) [W]
# Heat [J] and time [Gyr] from today back to the first solid, same table.
PRINTED = {'secular': 11.6e28, 'latent': 6.9e28, 'gravitational': 4.4e28, 'total': 23e28}
PRINTED_AGE = 0.73


def _earth() -> CoreEnergyBudget:
    return CoreEnergyBudget(
        _profiles(2),
        _curve(2),
        ds_fusion=170.0,
        icn_width=10.0,
        latent_heat=L_H,
        alpha_c=1.0,
        c_light=MODELS[2]['drho_c'] / 12150.0,
    )


def _released(capacity, t0, t_onset, n=400):
    """Integral [J] of a capacity [J/K] from ``t0`` to ``t_onset``, in ``u = sqrt(t_onset - t)``,
    which removes its square-root cusp at the onset."""
    x, w = np.polynomial.legendre.leggauss(n)
    half = 0.5 * np.sqrt(t_onset - t0)
    u = half * (x + 1.0)
    return half * float(np.sum(w * np.asarray(jax.vmap(capacity)(t_onset - u**2)) * 2.0 * u))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_published_earth_core_run_backward(validation_plot):
    """10 TW into the core of ch. 8.02 from today (4180 K) melts its inner core after the printed
    0.73 Gyr and 23e28 J to 5 %, with the printed secular (6 %), latent (2 %) and gravitational
    (2 %) parts; 10 TW out for the same time returns the core to 1e-3 K and 10 m. A core that
    takes only secular heat, or no latent heat, misses the printed time by over 30 %."""
    b = _earth()
    capacity = jax.jit(b.effective_capacity)

    def run(t_start, heat_flow, span, event=None):
        return solve_ivp(
            lambda _, y: [heat_flow * GYR / float(capacity(y[0]))],
            (0.0, span),
            [t_start],
            method='BDF',
            rtol=1e-9,
            atol=1e-8,
            events=event,
            max_step=0.1,
        )

    def melted(_, y):
        return y[0] - b.t_onset

    melted.terminal = True
    warm = run(T_C, Q_IN, 3.0, melted)
    age, t_top = float(warm.t[-1]), float(warm.y[0, -1])
    assert float(b.r_icb(T_C)) / 1e3 == pytest.approx(1220.0, rel=0.01)
    assert float(b.r_icb(t_top + 1e-6)) == 0.0
    assert age == pytest.approx(PRINTED_AGE, rel=0.05)
    # the heat that flowed in is the heat the budget books, and its 3 terms
    total = b.heat_change(T_C, t_top - T_C)
    assert Q_IN * age * GYR == pytest.approx(total, rel=1e-5)
    terms = {
        'secular': float(b.secular_capacity()) * (b.t_onset - T_C),
        'latent': _released(b.latent_capacity, T_C, b.t_onset),
        'gravitational': _released(b.gravitational_capacity, T_C, b.t_onset),
    }
    assert sum(terms.values()) == pytest.approx(total, rel=1e-6)
    assert total == pytest.approx(PRINTED['total'], rel=0.05)
    for name, rel in (('secular', 0.06), ('latent', 0.02), ('gravitational', 0.02)):
        assert terms[name] == pytest.approx(PRINTED[name], rel=rel), name
    # wrong cores: no phase change, and no latent heat
    for wrong in (terms['secular'], total - terms['latent']):
        assert wrong / Q_IN / GYR < 0.7 * PRINTED_AGE
    cool = run(t_top, -Q_IN, age)
    t_back = float(cool.y[0, -1])
    assert t_back == pytest.approx(T_C, abs=1e-3)
    assert float(b.r_icb(t_back)) == pytest.approx(float(b.r_icb(T_C)), abs=10.0)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(5.0, 6.4), sharex=True)
        radius = jax.vmap(b.r_icb)
        for sol, start, style, label in (
            (warm, 0.0, '-', '10 TW into the core'),
            (cool, age, '--', '10 TW out of the core'),
        ):
            years = start + np.linspace(0.0, age, 60)
            temp = np.interp(years - start, sol.t, sol.y[0])
            axes[0].plot(years, temp, style, label=label)
            axes[1].plot(years, np.asarray(radius(temp)) / 1e3, style, label=label)
        (mark,) = axes[1].plot(PRINTED_AGE, 0.0, 's', label='printed: no inner core')
        axes[1].plot(0.0, 1220.0, 'o', color=mark.get_color(), label='printed: today')
        axes[0].set_ylabel(r'$T_\mathrm{cmb}$ (K)')
        axes[1].set_ylabel('radius (km)')
        axes[1].set_xlabel('time (Gyr)')
        handles, labels = axes[1].get_legend_handles_labels()
        fig.tight_layout(rect=(0.0, 0.1, 1.0, 1.0))
        fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=8, frameon=False)
        assert_figure_legend_below(fig)
        top, low = (ax.yaxis.label.get_window_extent() for ax in axes)
        assert not top.overlaps(low)
        return fig

    validation_plot(figure, 'core_melt_earth_backward')


CORES = {
    'earth': dict(rho_cen=12500.0, length_scale=7200e3, r_cmb=3480e3, p_cmb=136e9),
    'earth_power_law': dict(
        rho_cen=12500.0,
        length_scale=7200e3,
        r_cmb=3480e3,
        p_cmb=136e9,
        adiabat_mode='power_law',
    ),
    'small': dict(rho_cen=7600.0, length_scale=5e6, r_cmb=1700e3, p_cmb=20e9),
}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core', sorted(CORES))
def test_a_warm_and_cool_cycle_of_pure_iron_has_no_net_heat(core):
    """A pure-iron core warmed until its inner core is gone and cooled back takes net heat 0 to
    1e-12 of 1 leg, in 1 change or in 2 that meet half way. 1 leg holds the latent heat of the
    iron that melts, ``T_Fe dS`` per kg at its own radius, to 1e-6 of an integral that does not
    use the budget; the inner core half way ends within 1 m of the root of the melting curve
    against the adiabat."""
    cfg = dict(CORES[core])
    r_cmb, p_cmb, ds = cfg.pop('r_cmb'), cfg.pop('p_cmb'), 172.8
    b = build_core_module_budget(
        dict(cfg, alpha=1.35e-5, c_p=840.0, melting_curve='iron', ds_fusion=ds),
        r_cmb=r_cmb,
        p_cmb_fallback=p_cmb,
    )
    p = b.profiles
    lo, hi = b.t_onset - 40.0, b.t_onset + 25.0
    mid = 0.5 * (lo + b.t_onset)

    def t_melt(r):
        return float(IronMeltingCurve.t_melt_pure(p.pressure(r)))

    def boundary(t):
        return brentq(
            lambda r: t_melt(r) - float(p.adiabat(r, t)), 1.0, r_cmb, xtol=1e-6, rtol=1e-14
        )

    up, down = b.heat_change(lo, hi - lo), b.heat_change(hi, lo - hi)
    assert up > 0.0 and abs(up + down) <= 1e-12 * up
    split = b.heat_change(lo, mid - lo) + b.heat_change(mid, hi - mid)
    assert split == pytest.approx(up, rel=1e-12)
    latent, _ = quad(
        lambda r: 4.0 * np.pi * r**2 * float(p.density(r)) * t_melt(r) * ds,
        0.0,
        boundary(lo),
        epsrel=1e-10,
    )
    booked = up - (hi - lo) * float(b.secular_capacity())
    assert booked == pytest.approx(latent, rel=1e-6) and latent > 0.05 * up
    assert float(b.r_icb(mid)) == pytest.approx(boundary(mid), abs=1.0)
    assert float(b.r_icb(hi)) == 0.0
