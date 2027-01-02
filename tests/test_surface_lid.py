"""Tests of the sub-grid lid functions in ``aragog.surface_lid``."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.constants import Stefan_Boltzmann
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import erf, erfi

from aragog import surface_lid as sl

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# H(T) = T: the lid energy per thickness is the mean lid temperature
_HV_T = sl.LidEnthalpy.linear(rho=1.0, cp=1.0, T_b=0.0, h_b=0.0)


def _surf(delta, T_m, T_b, k, eps, T_eq, floor):
    E = max(delta, floor) * T_m
    return sl.surface_state(delta, E, T_b, k, eps, T_eq, floor, _HV_T)


def _fixed(delta, T_m, T_b, k, T_s, floor):
    return sl.fixed_surface_state(delta, max(delta, floor) * T_m, T_b, k, T_s, floor, _HV_T)


def _f(s, x):
    if s == 0.0:
        return x
    if s > 0.0:
        return erf(np.sqrt(s) * x) / erf(np.sqrt(s))
    return erfi(np.sqrt(-s) * x) / erfi(np.sqrt(-s))


def _neumann_lambda(St):
    return brentq(lambda lam: lam * np.exp(lam**2) * erf(lam) - St / np.sqrt(np.pi), 1e-9, 5.0)


def test_constants_pinned():
    """The fixed design values of the lid keep the values the validation was run with."""
    assert sl.LID_CAP_FRAC == pytest.approx(0.8, abs=0)
    assert sl.LID_CAP_WIDTH == pytest.approx(0.02, abs=0)
    assert sl.LID_WEIGHT_FLOOR == pytest.approx(1e-10, abs=0)
    assert sl.LID_EXIST_WIDTH == pytest.approx(0.1, abs=0)
    assert sl.LID_DH_MIN == pytest.approx(1e3, abs=0)
    assert sl.LID_TAU_HIDDEN == pytest.approx(1e10, abs=0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('s', [-200.0, -3.0, -1.0e-7, 0.0, 1.0e-7, 0.5, 3.0, 200.0])
def test_shape_matches_profile(s):
    """Slopes and mean of the closed forms equal the derivative and the integral of f_s."""
    f0, f1, m = sl.shape(s)
    h = 1e-5
    d0 = (_f(s, h) - _f(s, -h)) / (2 * h) if s > -10 else None
    d1 = (_f(s, 1.0 + h) - _f(s, 1.0 - h)) / (2 * h) if s < 10 else None
    mean = quad(lambda x: _f(s, x), 0.0, 1.0, epsabs=1e-13, epsrel=1e-12)[0]
    assert m == pytest.approx(mean, rel=1e-8, abs=1e-12)
    if d0 is not None:
        assert f0 == pytest.approx(d0, rel=2e-5)
    if d1 is not None:
        assert f1 == pytest.approx(d1, rel=2e-5)
    # f0 / f1 = exp(s) for the whole family: the most likely slip (a lost exp) breaks it
    assert f0 / f1 == pytest.approx(np.exp(s), rel=1e-10)


@pytest.mark.physics_invariant
def test_shape_continuous_at_series_switch():
    """The series form near s = 0 joins the closed forms without a step."""
    for sign in (1.0, -1.0):
        a = np.array(sl.shape(sign * 0.999999e-6))
        b = np.array(sl.shape(sign * 1.000001e-6))
        np.testing.assert_allclose(a, b, rtol=1e-11)


@pytest.mark.physics_invariant
def test_mean_monotone_and_bounds():
    """The mean rises with s, and the shape bounds sit at the accepted mean ratios."""
    s = np.r_[-np.geomspace(5e3, 1e-3, 60), 0.0, np.geomspace(1e-3, 3e3, 60)]
    m = np.array([sl.shape(x)[2] for x in s])
    assert np.all(np.diff(m) > 0)
    assert sl.shape(sl.LID_SHAPE_MIN)[2] == pytest.approx(sl.LID_MEAN_RATIO_MIN, rel=1e-9)
    assert sl.shape(sl.LID_SHAPE_MAX)[2] == pytest.approx(sl.LID_MEAN_RATIO_MAX, rel=1e-9)


def _neumann_case(St, delta=10.0, T_s=300.0, T_b=1400.0, k=4.0, T_eq=200.0):
    lam = _neumann_lambda(St)
    s = lam**2
    f0, f1, m = sl.shape(s)
    F_s = k * (T_b - T_s) * f0 / delta
    eps = F_s / (Stefan_Boltzmann * (T_s**4 - T_eq**4))
    return dict(
        lam=lam,
        s=s,
        m=m,
        f1=f1,
        eps=eps,
        T_m=T_s + m * (T_b - T_s),
        T_s=T_s,
        T_b=T_b,
        k=k,
        T_eq=T_eq,
        delta=delta,
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('St', [0.1, 1.0, 3.381])
def test_surface_state_recovers_neumann(St):
    """The surface solve returns the Neumann profile of the one-phase Stefan problem.

    Reference: Turcotte and Schubert (2014), section 4.18, eqs. 4.136 and 4.141 (pp. 197-198);
    the profile is the similarity family with s = lambda^2.
    """
    c = _neumann_case(St)
    out = _surf(c['delta'], c['T_m'], c['T_b'], c['k'], c['eps'], c['T_eq'], 0.0)
    assert out.clipped == 0
    assert out.s == pytest.approx(c['s'], rel=1e-9)
    assert out.T_s == pytest.approx(c['T_s'], rel=1e-10)
    assert out.q_b == pytest.approx(
        c['k'] * (c['T_b'] - c['T_s']) * c['f1'] / c['delta'], rel=1e-9
    )
    assert out.F_s == pytest.approx(sl.grey_flux(out.T_s, c['eps'], c['T_eq']), rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('St', [0.1, 1.0, 3.381])
def test_lid_energy_follows_neumann_growth(St):
    """On the Neumann solution the lid rates keep the mean fixed and grow as Neumann.

    Neumann: d(delta)/dt = 2 lambda^2 kappa / delta and T_m constant, so
    dE_lid/dt = rho cp T_m d(delta)/dt. A linear profile (s = 0) misses the growth rate by
    more than 5 % at each Stefan number here (-0.8 %, -7 % and -16 % for the energy-consistent
    linear law), which the second check guards.
    """
    rho, cp = 3000.0, 1200.0
    c = _neumann_case(St)
    L = cp * (c['T_b'] - c['T_s']) / St
    h_b = cp * c['T_b']
    hv = sl.LidEnthalpy.linear(rho, cp, c['T_b'], h_b)
    E = c['delta'] * float(hv.H(c['T_m']))
    surf = sl.surface_state(c['delta'], E, c['T_b'], c['k'], c['eps'], c['T_eq'], 0.0, hv)
    rates = sl.lid_rates(
        delta=c['delta'],
        E_lid=E,
        surf=surf,
        F_b=0.0,
        F_grid=0.0,
        w=1.0,
        rho=rho,
        H_f=rho * (h_b + L),
        T_b=c['T_b'],
        H_b=rho * h_b,
        hv=hv,
        h_top=1e6,
        delta_lo=1e-3,
        heating=0.0,
    )
    kappa = c['k'] / (rho * cp)
    assert rates.ddelta == pytest.approx(2.0 * c['lam'] ** 2 * kappa / c['delta'], rel=1e-9)
    assert rates.dE == pytest.approx(rho * cp * c['T_m'] * rates.ddelta, rel=1e-9)
    assert rates.F_fluid == pytest.approx(0.0, abs=1e-9 * surf.q_b)
    r_linear = c['k'] * (c['T_b'] - c['T_s']) / c['delta'] / (rho * L)
    if St > 0.5:
        assert abs(r_linear / rates.ddelta - 1.0) > 0.05


@pytest.mark.physics_invariant
def test_surface_state_steady_linear_profile():
    """A lid whose mean is the mid temperature has the linear profile and q_b = F_s."""
    T_b, T_s, k, d, T_eq = 1400.0, 500.0, 4.0, 100.0, 255.0
    eps = k * (T_b - T_s) / d / (Stefan_Boltzmann * (T_s**4 - T_eq**4))
    out = _surf(d, 0.5 * (T_b + T_s), T_b, k, eps, T_eq, 0.0)
    assert out.s == pytest.approx(0.0, abs=1e-9)
    assert out.q_b == pytest.approx(out.F_s, rel=1e-8)
    assert out.T_s == pytest.approx(T_s, rel=1e-10)


@pytest.mark.physics_invariant
def test_surface_state_clips_at_both_ends():
    """A mean too hot or too cold for any profile uses the bound and reports it."""
    hot = _surf(1.0, 1399.999, 1400.0, 4.0, 1.0, 255.0, 0.0)
    cold = _surf(1.0, 255.05, 1400.0, 4.0, 1.0, 255.0, 0.0)
    assert hot.clipped == 1
    assert hot.s == pytest.approx(sl.LID_SHAPE_MAX, rel=1e-12)
    assert cold.clipped == -1
    assert cold.s == pytest.approx(sl.LID_SHAPE_MIN, rel=1e-12)
    for out in (hot, cold):
        assert np.isfinite(out.F_s) and np.isfinite(out.q_b)


@pytest.mark.physics_invariant
def test_surface_state_floor_bounds_flux():
    """At zero thickness the conduction floor keeps fluxes finite and the surface below T_b."""
    out = _surf(0.0, 1000.0, 1400.0, 4.0, 1.0, 255.0, 1e-3)
    assert np.isfinite(out.F_s) and out.F_s < 1e12
    assert 255.0 < out.T_s < 1400.0


@pytest.mark.physics_invariant
def test_convective_base_flux_scaling():
    """The boundary-layer flux scales as dT^(4/3) and eta^(-1/3) and vanishes for dT <= 0."""
    args = dict(k=4.0, rho=3000.0, cp=1200.0, alpha=3e-5, g=9.8, ra_crit=450.0)
    q1 = sl.convective_base_flux(10.0, eta=1e2, **args)
    q2 = sl.convective_base_flux(80.0, eta=1e2, **args)
    q3 = sl.convective_base_flux(10.0, eta=8e2, **args)
    assert q2 / q1 == pytest.approx(16.0, rel=1e-12)
    assert q1 / q3 == pytest.approx(2.0, rel=1e-12)
    assert sl.convective_base_flux(0.0, eta=1e2, **args) == pytest.approx(0.0, abs=0)
    assert sl.convective_base_flux(-5.0, eta=1e2, **args) == pytest.approx(0.0, abs=0)
    kappa = 4.0 / (3000.0 * 1200.0)
    assert q1 == pytest.approx(
        4.0 * 10.0 ** (4 / 3) * (3e-5 * 3000.0 * 9.8 / (450.0 * kappa * 1e2)) ** (1 / 3),
        rel=1e-12,
    )


@pytest.mark.physics_invariant
def test_stefan_rate_stops():
    """Growth stops at LID_CAP_FRAC h_top, melt-back at delta_lo, and dh has a floor."""
    h, lo = 1000.0, 0.5
    r, f = sl.stefan_rate(10.0, 0.0, 3000.0, 4e5, 0.8 * h, h, lo)
    assert (r, f) == (0.0, 0.0)
    r, f = sl.stefan_rate(10.0, 0.0, 3000.0, 4e5, 0.78 * h, h, lo)
    assert f == pytest.approx(1.0, abs=1e-12) and r == pytest.approx(
        10.0 / (3000.0 * 4e5), rel=1e-12
    )
    r, f = sl.stefan_rate(10.0, 0.0, 3000.0, 4e5, 0.79 * h, h, lo)
    assert f == pytest.approx(0.5, rel=1e-9)
    r, f = sl.stefan_rate(0.0, 10.0, 3000.0, 4e5, lo, h, lo)
    assert r == pytest.approx(0.0, abs=0) and f == pytest.approx(0.0, abs=0)
    r, f = sl.stefan_rate(0.0, 10.0, 3000.0, 4e5, 2 * lo, h, lo)
    assert f == pytest.approx(1.0, abs=0) and r < 0.0
    r, _ = sl.stefan_rate(10.0, 0.0, 3000.0, -5.0, 1.0, h, lo)
    assert r == pytest.approx(10.0 / (3000.0 * sl.LID_DH_MIN), rel=1e-12)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    x=st.floats(-1.0, 3.0),
    q=st.floats(1.0, 1e3),
    melting=st.booleans(),
    lo=st.floats(1e-3, 1.0),
)
@example(x=-0.25, q=10.0, melting=True, lo=0.5)
@example(x=-1.0, q=10.0, melting=True, lo=0.5)
@example(x=-0.5, q=10.0, melting=False, lo=0.5)
def test_stefan_rate_is_linear_through_the_melt_back_stop(x, q, melting, lo):
    """For r < 0 the rate is r clip((delta - delta_lo) / delta_lo, -1, 1) for delta in
    [0, 4 delta_lo], so it pulls delta towards delta_lo from both sides; for r > 0 near the
    stop the factor is 1."""
    h = 1e4
    delta = lo * (1.0 + x)
    q_b, F_b = (0.0, q) if melting else (q, 0.0)
    r0 = (q_b - F_b) / (3000.0 * 4e5)
    r, f = sl.stefan_rate(q_b, F_b, 3000.0, 4e5, delta, h, lo)
    if melting:
        assert f == pytest.approx(float(np.clip(x, -1.0, 1.0)), rel=1e-9, abs=1e-12)
        assert r * (delta - lo) <= 0.0
    else:
        assert f == 1.0
    assert r == pytest.approx(r0 * f, rel=1e-12, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('frac', 'want'), [(0.1, -0.9), (1e-9, -(1.0 - 1e-9)), (0.0, -1.0)])
def test_the_melt_back_stop_factor_falls_to_minus_1_at_zero_thickness(frac, want):
    """A melting lid of thickness frac * delta_lo has the stop factor frac - 1, which is -1
    at zero thickness, where the rate is -r0: a full restoring rate."""
    lo, q = 0.5, 10.0
    r0 = -q / (3000.0 * 4e5)
    r, f = sl.stefan_rate(0.0, q, 3000.0, 4e5, frac * lo, 1e4, lo)
    assert f == pytest.approx(want, rel=1e-12, abs=0.0)
    assert r == pytest.approx(r0 * want, rel=1e-12, abs=0.0)


@pytest.mark.physics_invariant
def test_existence_weight_limits():
    """No lid where fluid outruns radiation, a full lid without base flux, 1/2 at delta_on."""
    k, eps, T_eq, T_b = 4.0, 1.0, 255.0, 1400.0
    F_rad = sl.grey_flux(T_b, eps, T_eq)
    assert sl.existence_weight(1.01 * F_rad, T_b, k, eps, T_eq, 1.0) == pytest.approx(
        0.0, abs=0
    )
    assert sl.existence_weight(0.0, T_b, k, eps, T_eq, 1.0) == pytest.approx(1.0, abs=0)
    F_b = 1.0e4
    T_s = (F_b / (eps * Stefan_Boltzmann) + T_eq**4) ** 0.25
    d_eq = k * (T_b - T_s) / F_b
    assert sl.existence_weight(F_b, T_b, k, eps, T_eq, d_eq) == pytest.approx(0.5, rel=1e-12)
    assert (
        sl.existence_weight(F_b, T_b, k, eps, T_eq, d_eq * 10 ** (5 * sl.LID_EXIST_WIDTH))
        < 1e-4
    )
    w = [
        sl.existence_weight(F, T_b, k, eps, T_eq, 1.0)
        for F in np.geomspace(1.0, 0.99 * F_rad, 50)
    ]
    assert np.all(np.diff(w) <= 0.0)
    assert sl.existence_weight(0.999 * F_rad, T_b, k, eps, T_eq, 1e3) == pytest.approx(
        0.0, abs=0
    )


@pytest.mark.physics_invariant
def test_lid_rates_full_lid_delivers_base_flux():
    """With the full lid and no stop the fluid loses F_b, whatever the lid does."""
    surf = _surf(50.0, 900.0, 1400.0, 4.0, 1.0, 255.0, 0.0)
    kw = dict(
        delta=50.0,
        E_lid=3.0e11,
        surf=surf,
        w=1.0,
        rho=3000.0,
        H_f=3000.0 * 1.4e6,
        T_b=1400.0,
        H_b=3000.0 * 1.0e6,
        hv=sl.LidEnthalpy.linear(3000.0, 1200.0, 1400.0, 1.0e6),
        h_top=1.0e4,
        delta_lo=0.5,
        heating=0.0,
    )
    for F_b in (0.3 * surf.q_b, 3.0 * surf.q_b):
        rates = sl.lid_rates(F_b=F_b, F_grid=0.0, **kw)
        assert rates.stop == pytest.approx(1.0, abs=0)
        assert rates.F_fluid == pytest.approx(F_b, rel=1e-12)
        assert rates.F_top == pytest.approx(surf.F_s, rel=1e-15)


@pytest.mark.physics_invariant
def test_lid_rates_hidden_lid_relaxes_to_phantom():
    """A hidden lid (w = 0) shows the grid flux, relaxes to delta_lo; energy balance holds."""
    surf = _surf(5.0, 900.0, 1400.0, 4.0, 1.0, 255.0, 0.0)
    rates = sl.lid_rates(
        delta=5.0,
        E_lid=1.0e10,
        surf=surf,
        F_b=1e3,
        F_grid=2.5e4,
        w=0.0,
        rho=3000.0,
        H_f=3000.0 * 1.4e6,
        T_b=1400.0,
        H_b=3000.0 * 1.0e6,
        hv=sl.LidEnthalpy.linear(3000.0, 1200.0, 1400.0, 1.0e6),
        h_top=1.0e4,
        delta_lo=0.5,
        heating=1e-9,
    )
    assert rates.F_top == pytest.approx(2.5e4, rel=1e-15)
    assert rates.ddelta == pytest.approx(-(5.0 - 0.5) / sl.LID_TAU_HIDDEN, rel=1e-12)
    H_lid = 1e-9 * 3000.0 * 5.0
    lhs = rates.F_fluid + 3000.0 * 1.4e6 * rates.ddelta - rates.dE + H_lid
    assert lhs == pytest.approx(rates.F_top, rel=1e-12)
    # the phantom lid has the linear profile: its mean temperature is (T_s + T_b) / 2
    E_ph = 0.5 * 3000.0 * (1.0e6 + 1200.0 * (0.5 * (surf.T_s + 1400.0) - 1400.0))
    assert surf.s != pytest.approx(0.0, abs=1e-3)
    assert rates.dE == pytest.approx(-(1.0e10 - E_ph) / sl.LID_TAU_HIDDEN + H_lid, rel=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('St', [0.1, 3.381])
def test_fixed_surface_recovers_the_neumann_shape(St):
    """With the surface temperature fixed, the mean of the Neumann profile gives s = lambda^2
    and the Neumann base and surface fluxes."""
    c = _neumann_case(St)
    out = _fixed(c['delta'], c['T_m'], c['T_b'], c['k'], c['T_s'], 0.0)
    assert out.clipped == 0
    assert out.s == pytest.approx(c['s'], rel=1e-9)
    assert out.T_s == pytest.approx(c['T_s'], abs=0)
    assert out.q_b == pytest.approx(
        c['k'] * (c['T_b'] - c['T_s']) * c['f1'] / c['delta'], rel=1e-9
    )


@pytest.mark.physics_invariant
def test_fixed_surface_reports_a_mean_outside_the_family():
    """A mean at the base or surface temperature uses the bound of the family and says so."""
    hot = _fixed(10.0, 1399.9999, 1400.0, 4.0, 300.0, 0.0)
    cold = _fixed(10.0, 300.0001, 1400.0, 4.0, 300.0, 0.0)
    assert (hot.clipped, cold.clipped) == (1, -1)
    assert hot.s == pytest.approx(sl.LID_SHAPE_MAX, rel=1e-9)
    assert cold.s == pytest.approx(sl.LID_SHAPE_MIN, rel=1e-9)


def _kinked_table():
    """A table enthalpy with kinks: a piecewise-linear heat capacity on 120 knots."""
    T = np.linspace(200.0, 1500.0, 121)
    cp = 900.0 + 400.0 * np.sin(T / 37.0) ** 2
    H = np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(T))]) * 3000.0
    return sl.LidEnthalpy.table(T, H, 3300.0 - 0.2 * T)


@pytest.mark.parametrize('s', [-500.0, -2.0, 0.0, 1.5, 100.0])
def test_profile_heat_on_a_kinked_table(s):
    """The lid heat content of a table enthalpy, whose slope has kinks at the knots, matches a
    2000-panel reference to relative 1e-5 over the shape range."""
    hv, T_s, T_b = _kinked_table(), 260.0, 1300.0
    g, w = np.polynomial.legendre.leggauss(16)
    edges = np.linspace(0.0, 1.0, 2001)
    half = 0.5 * np.diff(edges)[:, None]
    x = (edges[:-1, None] + half * (g + 1)).ravel()
    ref = np.dot((half * w).ravel(), hv.H(T_s + (T_b - T_s) * sl.profile(s, x)))
    assert hv.profile_heat(s, T_s, T_b) == pytest.approx(ref, rel=1e-5)


def test_lid_heating_uses_the_profile_density():
    """Internal heating acts on the lid mass, delta times the mean density over the profile."""
    hv = _kinked_table()
    surf = _surf(50.0, 900.0, 1300.0, 4.0, 1.0, 255.0, 0.0)
    rates = sl.lid_rates(
        delta=50.0,
        E_lid=50.0 * hv.profile_heat(surf.s, surf.T_s, 1300.0),
        surf=surf,
        F_b=0.0,
        F_grid=0.0,
        w=1.0,
        rho=3040.0,
        H_f=3040.0 * 1.0e6,
        T_b=1300.0,
        H_b=float(hv.H(1300.0)),
        hv=hv,
        h_top=1.0e4,
        delta_lo=0.5,
        heating=1e-8,
    )
    x, wq = sl.profile_nodes(surf.s)
    rho_mean = np.dot(
        wq, 3300.0 - 0.2 * (surf.T_s + (1300.0 - surf.T_s) * sl.profile(surf.s, x))
    )
    assert rates.H_lid == pytest.approx(1e-8 * 50.0 * rho_mean, rel=1e-12)
    assert abs(rho_mean / 3040.0 - 1.0) > 0.01


def test_first_knot_of_the_heat_content():
    """The table starts at its first temperature; constant properties have no lower end."""
    assert sl.LidEnthalpy.linear(3000.0, 1200.0, 1400.0, 0.0).first_knot == -np.inf
    table = sl.LidEnthalpy.table([300.0, 500.0], [1.0e9, 2.0e9], [3000.0, 3000.0])
    assert table.first_knot == 300.0


def _column(T_ends=(1900.0, 700.0), n=8, dr=1.0e3):
    """Radii [m], cell temperature [K], linear between the lowest and the top cell ``T_ends``,
    and mesh conduction [W/m^2] of an uneven column."""
    r = 6.0e6 + np.cumsum(np.r_[0.0, dr * np.linspace(1.4, 0.7, n)])
    r_stag, T = 0.5 * (r[1:] + r[:-1]), np.linspace(*T_ends, n)
    F = np.r_[0.0, 4.0 * -np.diff(T) / np.diff(r_stag), 0.0]
    return r, r_stag, T, F


@pytest.mark.physics_invariant
@pytest.mark.parametrize('T_ends', [(1900.0, 700.0), (700.0, 1900.0)], ids=['cooled', 'heated'])
@pytest.mark.parametrize('frac', [0.2, 0.79])
def test_the_crust_conducts_to_the_front_and_between_its_solid_cells(frac, T_ends):
    """With 2 solid cells below a top cell filled to ``frac`` by its lid, the faces of the crust
    carry k dT / L with the hand-computed lengths, up or down, and the mesh keeps the faces below
    the front."""
    r, r_stag, T, F = _column(T_ends)
    h, k, delta = np.diff(r), 4.0, frac * (r[-1] - r[-2])
    X = np.array([90.0, 80.0, 70.0, 40.0, 10.0, -1.0, -5.0, -60.0])
    F_new = F[2:-1] + sl.crust_link_change(X, T, r_stag, r, delta, k, F)
    np.testing.assert_array_equal(F_new[:3], F[2:5])
    x_front = 1.0 - 10.0 / 40.0  # cell 4 keeps a quarter of the entropy of the cell below
    want = [
        k * (T[4] - T[5]) / (0.5 * h[5] + x_front * h[4]),
        k * (T[5] - T[6]) / (0.5 * h[6] + 0.5 * h[5]),
        k * (T[6] - T[7]) / (h[7] - delta + 0.5 * h[6]),
    ]
    np.testing.assert_allclose(F_new[3:], want, rtol=1e-12)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    X=st.lists(st.floats(min_value=-500.0, max_value=500.0), min_size=8, max_size=8),
    frac=st.floats(min_value=0.0, max_value=1.3),
    T_ends=st.sampled_from([(1900.0, 700.0), (700.0, 1900.0), (900.0, 900.0)]),
)
def test_the_crust_link_is_bounded_and_ends_at_the_first_molten_cell(X, frac, T_ends):
    """For any cell entropies and any lid the change is finite and no face below the first cell
    with melt changes. The conduction length lies between the distance from the face to the upper
    centre (or the lid base) and the 2 cells of the face, so the flux has the sign of the
    temperature drop and is 0 without one. The JAX call gives the same numbers."""
    pytest.importorskip('jax')
    from aragog.jax.surface_lid import jnp  # with 64 bit on

    r, r_stag, T, F = _column(T_ends)
    X, h, k = np.array(X), np.diff(r), 4.0
    args = (X, T, r_stag, r, frac * h[-1], k, F)
    change = sl.crust_link_change(*args)
    assert np.all(np.isfinite(change))
    np.testing.assert_allclose(
        np.asarray(sl.crust_link_change(*args, xp=jnp)), change, rtol=1e-12, atol=1e-12
    )
    molten = np.flatnonzero(X >= sl.LID_SOLID_WIDTH)
    if molten.size:  # face i lies on top of cell i - 1; the crust is above the last molten cell
        assert np.all(change[: max(molten[-1] - 1, 0)] == 0.0)
    F_new, dT = F[2:-1] + change, T[1:-1] - T[2:]
    shortest = np.r_[0.5 * h[2:-1], min(max((1.0 - frac) * h[-1], 1.0e-3), 0.5 * h[-1])]
    flux, up = F_new * np.sign(dT), k * np.abs(dT)
    assert np.all(flux >= up / (h[1:-1] + h[2:]) * (1.0 - 1e-9))
    assert np.all(flux <= up / shortest * (1.0 + 1e-9))
    if T_ends[0] == T_ends[1]:
        np.testing.assert_array_equal(F_new, 0.0)


@pytest.mark.physics_invariant
def test_the_solid_weight_is_continuous_and_reads_the_solidus():
    """1 at and below the solidus, linear to 0 at 0.5 J/kg/K above it, 0 from there on."""
    offsets = (-9.0, 0.0, 0.125, 0.25, 0.375, 0.5, 0.75)  # [J/kg/K]
    got = [float(sl.solid_weight(X)) for X in offsets]
    assert got == [1.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0]


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    F_b=st.floats(min_value=0.0, max_value=1.0e4),
    dh=st.floats(min_value=-1.0e4, max_value=2.0e6),
    dh_melt=st.floats(min_value=1.0e4, max_value=5.0e5),
    front=st.floats(min_value=0.0, max_value=1.0),
)
def test_the_melt_back_takes_the_melt_heat_and_the_rest_warms_the_fluid(
    F_b, dh, dh_melt, front
):
    """A base that gets more heat than it conducts melts back with the larger of the heat jump
    and the melt heat per kilogram, one that gets less grows with the heat jump alone, both
    times ``front``. The fluid flux closes the energy: what the lid gains, the crust it takes
    and the surface loss equal the flux of the fluid."""
    hv = sl.LidEnthalpy.linear(3000.0, 1200.0, 1400.0, 0.0)
    delta, rho, h_top = 100.0, 3000.0, 1.0e3
    surf = sl.fixed_surface_state(
        delta, delta * hv.profile_heat(0.0, 600.0, 1400.0), 1400.0, 4.0, 600.0, 0.1, hv
    )
    r = sl.lid_rates(
        delta=delta,
        E_lid=0.0,
        surf=surf,
        F_b=F_b,
        F_grid=0.0,
        w=1.0,
        rho=rho,
        H_f=dh * rho,
        T_b=1400.0,
        H_b=0.0,
        hv=hv,
        h_top=h_top,
        delta_lo=0.1,
        heating=0.0,
        front=front,
        dh_melt=dh_melt,
    )
    per_kg = max(dh, sl.LID_DH_MIN, dh_melt if F_b > surf.q_b else 0.0)
    assert r.ddelta == pytest.approx(front * (surf.q_b - F_b) / (rho * per_kg), rel=1e-12)
    assert r.F_fluid == pytest.approx(r.F_top + r.dE - dh * rho * r.ddelta, rel=1e-9, abs=1e-6)
    if F_b > surf.q_b and 0.0 <= dh <= dh_melt and front == 1.0:
        kept = 1.0 - dh / per_kg
        assert F_b - r.F_fluid == pytest.approx(kept * (F_b - surf.q_b), rel=1e-6, abs=1e-6)
