"""Supply of melt and convective heat to the base of a solid lid."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from aragog import surface_lid as sl

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]
RHO = 3300.0
H = 1.22e6


@pytest.fixture(params=['numpy', 'jax'])
def xp(request):
    """Run the same cases with both array libraries in double precision."""
    if request.param == 'numpy':
        return np
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    return jax.numpy


@pytest.mark.physics_invariant
@pytest.mark.parametrize('share', [0.0, 1.0])
@pytest.mark.parametrize('fraction', [0.03, 0.10, 0.50])
@pytest.mark.parametrize('ratio', [0.3, 3.0, 5.0])
def test_growth_with_limited_supply(xp, share, fraction, ratio):
    """The heat budget limits the amount of incoming melt that can freeze."""
    from aragog.lid_supply import lid_growth_rate

    incoming = 100.0 * (min(fraction, 0.4) / 0.055) ** 3
    q = ratio * incoming
    drive = q - 0.019
    jump = H * fraction
    rate, flux, _ = lid_growth_rate(q, 0.019, incoming, RHO, jump, H, 0.3 * H, share, xp=xp)
    width = math.hypot(fraction, 0.002)
    taken = min(incoming, drive * (1.0 - share * width))
    expected = (drive - taken) / (RHO * H * width)
    assert rate == pytest.approx(expected, rel=1e-6, abs=1e-20)
    assert flux == pytest.approx(q - RHO * jump * expected, rel=1e-6, abs=1e-10)
    if ratio > 1.0 and share == 0.0:
        assert abs(float(rate) * RHO * jump / (drive - incoming) - 1.0) > 1.0e-6


@pytest.mark.physics_invariant
@pytest.mark.parametrize('share', [0.0, 0.5, 1.0])
def test_heat_sum_and_largest_allowed_supply(xp, share):
    """Scan all melt fractions and compare with a search over the allowed supply."""
    from aragog.lid_supply import lid_growth_rate

    y = np.r_[np.linspace(-0.01, 0, 501), np.geomspace(1e-6, 1.3, 8001)]
    x = y.clip(0, 1)
    J = 100 * (np.minimum(x, 0.4) / 0.055) ** 3
    fc = 0.019 + 3000 * np.maximum(x - 0.36, 0.0)
    dh = H * np.maximum(y, 0.0)
    for q in (0.05, 1.0, 10.0, 50.0, 108.0, 300.0):
        rate, flux, _ = map(
            np.asarray,
            lid_growth_rate(
                q, xp.asarray(fc), xp.asarray(J), RHO, xp.asarray(dh), H, 0.3 * H, share, xp=xp
            ),
        )
        grows = (q > fc) & (y > 0)
        np.testing.assert_allclose(
            q - flux, RHO * rate * dh, atol=1.0e-9 * max(q, fc.max()), rtol=0.0
        )
        np.testing.assert_allclose(flux[y <= 0], q, rtol=1.0e-9)
        assert np.all((flux[grows] >= -1.0e-12 * q) & (flux[grows] <= q * (1.0 + 1.0e-9)))
        assert np.max(np.diff(rate[grows])) <= 1.0e-12 * np.max(rate[grows])
        assert np.all(rate[fc > q] < 0.0)
        assert np.max(np.abs(np.diff(flux[y < 0.36]))) <= 0.03 * max(q, 1.0)
        for fraction in (0.02, 0.05, 0.1, 0.3):
            i = np.searchsorted(y, fraction)
            drive = q - fc[i]
            supply = np.linspace(0, min(J[i], drive), 200001)
            speed = (drive - supply) / (RHO * dh[i])
            allowed = speed >= share * drive / (RHO * H) * (1.0 - 1.0e-12)
            ref = speed[allowed][-1]
            if ref > 1.0e-13:
                assert rate[i] == pytest.approx(ref, rel=0.01, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('jump', [0.0, 1.0e5, 3.0e5])
@pytest.mark.parametrize('stop', [0.0, 0.5, 1.0])
def test_retreat_uses_actual_heat_of_cell(xp, jump, stop):
    """The cell receives the moving rock at the solidus even for a small melt fraction."""
    from aragog.lid_supply import lid_growth_rate

    front = float(jump > 0)
    v, loss, _ = lid_growth_rate(
        4.0, 7.0, 100.0, RHO, jump, H, 3.0e5, 1.0, front=front, stop=stop, xp=xp
    )
    assert v == pytest.approx(-3.0 * front * stop / (RHO * 3.0e5), abs=1.0e-20)
    assert loss == pytest.approx(4.0 + stop * jump / 1.0e5, abs=1.0e-12)
    if jump == 1.0e5 and stop == 1.0:
        assert abs(float(loss) - 7.0) > 1.0


@pytest.mark.physics_invariant
def test_hot_cell_uses_its_own_enthalpy(xp):
    """Above the liquidus, and on retreat above 30% melt, the cell loses only the flux F_c."""
    from aragog.lid_supply import lid_growth_rate

    dh = 1.2 * H
    for q in (50.0, 4.0):
        v, loss, _ = lid_growth_rate(q, 7.0, 100.0, RHO, dh, H, 0.3 * H, 1.0, xp=xp)
        assert v == pytest.approx((q - 7.0) / (RHO * dh), rel=1.0e-12, abs=0.0)
        assert loss == pytest.approx(7.0, rel=1.0e-12)


@pytest.mark.physics_invariant
def test_front_and_upper_stop(xp):
    """Each factor acts once and an immobile base passes the conducted flux."""
    from aragog.lid_supply import lid_growth_rate

    def rates(front, stop):
        """Return the speed and heat loss at a fixed heat supply as Python floats."""
        fixed = 8.0, 2.0, 1.0, RHO, 1.0e5, H, 3.0e5, 1.0
        return map(float, lid_growth_rate(*fixed, front=front, stop=stop, xp=xp))

    v, _, _ = rates(1.0, 1.0)
    assert v > 0
    for front, stop in [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]:
        rate, flux, _ = rates(front, stop)
        assert rate == pytest.approx(v * front * stop, abs=1e-20)
        assert flux == pytest.approx(8.0 - RHO * rate * 1.0e5, abs=1.0e-12)
    v, flux, _ = lid_growth_rate(8.0, 8.0, 80.0, RHO, 0.0, H, 3.0e5, 1.0, xp=xp)
    assert v == 0 and flux == pytest.approx(8.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('fraction', [0.1, 0.36, 0.7])
def test_convective_fluxes(xp, fraction):
    """Check both convection laws separately in SI units, including the viscosity slope."""
    from aragog.lid_supply import viscous_base_flux, viscous_temperature

    if xp is np:
        full = sl.convective_base_flux
    else:
        from aragog.jax.surface_lid import convective_base_flux as full
    k, cp, g, alpha = 4.0, 1200.0, 9.8, 3.0e-5

    def log_eta(t):
        """Log viscosity with a thermal term and a melt fraction term."""
        phi = (t - 1400.0) / 367.0
        return 2.0e4 / t + 10.0 * (1.0 - math.tanh((phi - 0.36) / 0.05))

    t = 1400.0 + 367.0 * fraction
    eta = math.exp(log_eta(t))
    slope = 2.0e4 / t**2 + 10.0 / (367.0 * 0.05 * math.cosh((fraction - 0.36) / 0.05) ** 2)
    temp = viscous_temperature(slope, xp)
    assert temp == pytest.approx(0.002 / (log_eta(t - 0.001) - log_eta(t + 0.001)), rel=1e-4)
    factor = alpha * g / ((k / RHO / cp) * (eta / RHO))
    args = k, RHO, cp, alpha, g, eta
    visc = viscous_base_flux(slope, *args, xp=xp)
    assert visc == pytest.approx(0.47 * k * (factor / slope**4) ** (1 / 3), rel=1.0e-6)
    assert full(t - 1400.0, *args, 1000.0) == pytest.approx(
        k * (factor * (t - 1400.0) ** 4 / 1000.0) ** (1 / 3), rel=1.0e-6
    )
    assert full(0.0, *args, 1000.0) == 0.0
    assert full(-1.0, *args, 1000.0) == 0.0


@given(st.one_of(st.booleans(), st.none(), st.text(), st.integers(), st.floats()))
def test_crystal_retention_domain(value):
    """The retained fraction is a finite number in the closed interval [0, 1]."""
    from aragog.config.boundary import check_lid_supply

    if type(value) in (float, int) and 0 <= value <= 1:
        assert check_lid_supply(True, value, True) is None
    else:
        with pytest.raises(ValueError, match='lid_crystal_retention'):
            check_lid_supply(True, value, True)


@given(st.one_of(st.booleans(), st.none(), st.text(), st.integers(), st.floats()))
def test_supply_switch(value):
    """Only a Boolean selects the law and the law needs a mush base."""
    from aragog.config.boundary import check_lid_supply

    if type(value) is bool:
        assert check_lid_supply(value, 1.0, True) is None
    else:
        with pytest.raises(ValueError, match='lid_base_supply'):
            check_lid_supply(value, 1.0, True)
    with pytest.raises(ValueError, match='lid_mush_base'):
        check_lid_supply(True, 1.0, False)


@pytest.mark.parametrize(
    'field, value',
    [('lid_crystal_retention', 1.5), ('lid_base_supply', 1), ('lid_mush_base', False)],
)
def test_both_config_layers_check_the_options(field, value):
    """The config class and the parser hold the same defaults and refuse the same values."""
    from aragog.config.boundary import BoundaryConfig
    from aragog.parser import _BoundaryConditionsParameters
    from tests.test_subgrid_lid_config import BASE, GOOD, _both

    for layer in (BoundaryConfig, _BoundaryConditionsParameters):
        default = layer(**BASE)
        assert (default.lid_base_supply, default.lid_crystal_retention) == (False, 1.0)
    fields = dict(GOOD, lid_mush_base=True, lid_base_supply=True, lid_crystal_retention=0.5)
    _both(**fields)
    fields[field] = value
    with pytest.raises(ValueError, match=field):
        BoundaryConfig(**BASE, **fields)
    with pytest.raises(ValueError, match=field):
        _BoundaryConditionsParameters(**BASE, **fields).normalize()


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_freezing_without_melt_supply(validation_plot):
    """Compare the integrated front with the one-phase Neumann similarity solution."""
    from scipy.integrate import solve_ivp

    from tests.test_surface_lid_validation import (
        CP,
        HV,
        KAPPA,
        T_B,
        T_S,
        YR,
        _dirichlet,
        _energy,
        _neumann_lambda,
    )
    from tests.test_surface_lid_validation import RHO as density

    times = np.geomspace(1.0e7, 1.0e10, 17)
    cases = {}
    for fraction in (0.03, 0.1, 0.5):
        jump = fraction * H
        lam = _neumann_lambda(CP * (T_B - T_S) / jump)
        thickness = 2 * lam * np.sqrt(KAPPA * times)
        mean = T_S + sl.shape(lam**2)[2] * (T_B - T_S)

        def rhs(t, state, jump=jump):
            """Compute the thickness rate in m/s and heat rate in W/m²."""
            delta, energy = state
            rates = sl.lid_rates(
                delta=delta,
                E_lid=energy,
                surf=_dirichlet(delta, energy),
                F_b=0.0,
                F_grid=0.0,
                w=1.0,
                rho=density,
                H_f=density * (CP * T_B + jump),
                T_b=T_B,
                H_b=density * CP * T_B,
                hv=HV,
                h_top=1.0e6,
                delta_lo=1.0e-8,
                heating=0.0,
                supply=(0.0, H, 1.0),
            )
            return rates.ddelta, rates.dE

        sol = solve_ivp(
            rhs,
            (times[0], times[-1]),
            [thickness[0], _energy(thickness[0], mean)],
            t_eval=times,
            method='Radau',
            rtol=1.0e-8,
            atol=1.0e-10,
        )
        assert sol.success, sol.message
        np.testing.assert_allclose(sol.y[0], thickness, rtol=0.02)
        assert abs(sol.y[0, -1] / (2 * lam * np.sqrt(KAPPA * times[-1] * 0.9)) - 1) > 0.02
        cases[fraction] = sol.y[0], thickness

    def figure():
        """Compare front depths in metres against age in years."""
        import matplotlib.pyplot as plt

        from tests.conftest import assert_legend_clear

        fig, ax = plt.subplots(figsize=(6, 3.8))
        for i, (fraction, (actual, exact)) in enumerate(cases.items()):
            ax.loglog(times / YR, exact, color=f'C{i}', label=f'{fraction:.0%} melt')
            ax.plot(times / YR, actual, 'o', mfc='none', color=f'C{i}', ms=4)
        ax.set(xlabel='Time (yr)', ylabel='Lid thickness (m)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=1.0)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'lid_supply_neumann')


@pytest.mark.physics_invariant
def test_convection_continuous_across_mush(xp):
    """Both limiting laws meet without a jump from the solidus to the liquidus."""
    from aragog.lid_supply import LidSupply, base_heat_supply

    x = xp.linspace(0.0, 1.0, 20001)
    log_eta = 18.0 - 19.0 * 0.5 * (1.0 + xp.tanh((x - 0.36) / 0.05))
    eta = 10.0**log_eta
    slope = 19.0 * 0.5 * math.log(10.0) / (0.05 * 367.0) / (xp.cosh((x - 0.36) / 0.05) ** 2)
    table = LidSupply(x, slope, x * 0.0, H, 0.019, 1.0)
    args = 4.0, RHO, 1200.0, 3.0e-5, 9.8, eta
    b = (3.0e-5 * RHO * 9.8 / (4.0 / RHO / 1200.0 * eta)) ** (1.0 / 3.0)
    full = 0.4 * (367.0 * x) ** (4.0 / 3.0) * b
    fc, _ = base_heat_supply(table, x, full, *args, xp=xp)
    q = np.asarray(fc - 0.019)
    assert q[0] == 0.0
    assert np.max(abs(np.diff(np.log(q[1000:])))) < 0.01
    assert q[7200] < full[7200] * 0.1
    assert q[-1] == pytest.approx(float(full[-1]), rel=1.0e-10)


def _covered_lid(delta, jump):
    """Return a covered lid of thickness delta [m] with an enthalpy jump [J/kg]."""
    from tests.test_surface_lid_validation import HV, T_B, T_S

    surf = (T_S, 6.0, 4.0, 0.0, 0, (T_S + T_B) / 2)
    return (
        HV,
        surf,
        dict(
            delta=delta,
            E_lid=delta * HV.profile_heat(0.0, T_S, T_B),
            F_grid=0.0,
            w=1.0,
            rho=RHO,
            H_f=RHO * (1.0e6 + jump),
            T_b=T_B,
            H_b=RHO * 1.0e6,
            delta_lo=0.01,
            heating=0.0,
            front=float(jump > 0),
            dh_melt=3.0e5,
        ),
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('jump', [0.0, 1.0e5])
def test_heat_of_cell_and_retreating_lid(jump):
    """The gain includes the change of fluid volume at the cell enthalpy."""
    hv, surf, args = _covered_lid(100.0, jump)
    incoming, surface = 13.0, 6.0
    liquid = RHO * (1.0e6 + jump)
    rates = sl.lid_rates(
        hv=hv, surf=sl.LidSurface(*surf), F_b=7.0, h_top=1000.0, supply=(1.0, H, 1.0), **args
    )
    gain = incoming - rates.F_fluid - liquid * rates.ddelta + rates.dE
    assert gain == pytest.approx(incoming - surface, rel=0, abs=1.0e-12)
    assert rates.F_fluid == pytest.approx(5.0 if jump else 4.0, rel=0, abs=1.0e-12)
    assert abs(gain + rates.F_fluid - 7.0 - (incoming - surface)) > 1.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cover', [0.4, 1.0])
def test_heat_sum_with_partial_cover(xp, cover):
    """The exposed melt and the relaxation of the lid conserve the heat of cell and lid."""
    hv, surf, args = _covered_lid(100.0, 1.0e5)
    args.update(w=cover, F_grid=900.0, F_b=7.0, h_top=1000.0, supply=(1.0, H, 1.0))
    if xp is np:
        rates = sl.lid_rates(hv=hv, surf=sl.LidSurface(*surf), **args)
        speed, gain, surface, loss = rates.ddelta, rates.dE, rates.F_top, rates.F_fluid
    else:
        from aragog.jax import surface_lid as jsl

        speed, gain, surface, loss = jsl.lid_rates(e=jsl.enthalpy(hv), surf=surf, **args)[:4]
    assert surface == pytest.approx(cover * 6.0 + (1.0 - cover) * 900.0, rel=1.0e-12)
    # The lid takes the volume that the cell loses, at the enthalpy of the cell.
    assert loss + args['H_f'] * speed - gain == pytest.approx(surface, rel=1.0e-9)
    if cover == 1.0:
        assert loss == pytest.approx(5.0, rel=1.0e-12)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_growth_after_closure(validation_plot):
    """Integrate the front speed from the recorded heat fluxes of a 160-level column."""
    from pathlib import Path

    from scipy.constants import Julian_year
    from scipy.integrate import cumulative_trapezoid

    from aragog.lid_supply import lid_growth_rate
    from tests.conftest import assert_legend_clear

    path = Path(__file__).parent / 'validation/data/lid_supply_column.npz'
    with np.load(path) as data:
        age = data['age_yr']
        expected = data['thickness_m']
        inputs = (
            data['q_b_W_m2'],
            data['F_c_W_m2'],
            data['Lj_W_m2'],
            data['rho'],
            data['dh'],
            data['H'],
            data['dh_melt'],
        )
        speed, _, _ = lid_growth_rate(*inputs, 1.0)
        no_retention, _, _ = lid_growth_rate(*inputs, 0.0)
    assert age[0] < 1.0e-7 and age[-1] >= 100.0 and np.all(np.diff(age) >= 0)
    actual = expected[0] + cumulative_trapezoid(speed * Julian_year, age, initial=0)
    times = np.unique(np.r_[1.0, age[(age > 1.0) & (age < 100.0)], 100.0])
    assert len(times) > 10
    target = np.interp(times, age, expected)
    measured = np.interp(times, age, actual)
    np.testing.assert_allclose(measured, target, rtol=0.01, atol=0.0)
    wrong = expected[0] + cumulative_trapezoid(no_retention * Julian_year, age, initial=0)
    assert abs(np.interp(100.0, age, wrong) / target[-1] - 1) > 0.01

    def figure():
        """Show the stored solution and a sample of the integrated front positions."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.8))
        points = np.unique(np.searchsorted(times, np.geomspace(1, 100, 19)))
        ax.semilogx(times, target, label='Column')
        ax.plot(times[points], measured[points], 'o', mfc='none', label='Front')
        ax.set(xlabel='Time since full cover (yr)', ylabel='Lid thickness (m)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=1.0)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'lid_supply_column')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('retention', [0.0, 1.0])
def test_stop_requires_growth_without_the_limit(xp, retention):
    """When melt supplies all the heat and no crystals stay, the cap has no effect."""
    hv, surf, args = _covered_lid(800.0, 1.0e5)
    args.update(F_b=1.0, supply=(5.0, H, retention))
    if xp is np:
        args.update(hv=hv, surf=sl.LidSurface(*surf))
        free = sl.lid_rates(h_top=2000.0, **args).ddelta
        rates = sl.lid_rates(h_top=1000.0, **args)
        speed, stop = rates.ddelta, rates.stop
    else:
        from aragog.jax import surface_lid as jsl

        args.update(e=jsl.enthalpy(hv), surf=surf)
        free = jsl.lid_rates(h_top=2000.0, **args)[0]
        rates = jsl.lid_rates(h_top=1000.0, **args)
        speed, stop = rates[0], rates[5]
    assert speed == 0.0
    assert (free > 0.0) == (retention > 0.0)
    assert (stop < 1.0) == (free > 0.0)


@pytest.mark.physics_invariant
def test_flag_names_only_the_upper_limit():
    """The melt-back stop, a cell without melt and a stop factor of 1 do not set the flag."""
    from aragog.lid_supply import growth_limited_with_melt

    upper = (sl.LID_CAP_FRAC - 0.5 * sl.LID_CAP_WIDTH) * 100.0
    assert growth_limited_with_melt(upper, 100.0, 0.1, 0.5, drive=1.0)
    for drive in (0.0, -1.0):
        assert not growth_limited_with_melt(upper, 100.0, 0.1, 0.5, drive=drive)
    for delta, melt, stop in ((0.01, 0.1, 0.5), (upper, 0.0, 0.5), (upper, 0.1, 1.0)):
        assert not growth_limited_with_melt(delta, 100.0, melt, stop, drive=1.0)
