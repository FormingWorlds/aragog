"""Tests of the power-law core adiabat ``T = T_cmb (P / P_cmb)^n`` (``adiabat_mode = 'power_law'``).

The law fixes ``d lnT / d lnP = n``, so the temperature gradient is ``-n rho g T / P`` and the
conduction sink and the CMB heat flow both take ``d lnT / dr = -n rho g / P``. The tests check
the law against the hydrostatic pressure of the profile, the gradient against a finite difference,
the 2 entropy terms against independent quadrature, the error contract of the exponent, and
that the 2 constant-alpha modes keep their values of aragog be9aa5ea.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import quad

from aragog.core import CoreEnergyBudget, GaussianCoreProfiles, build_core_module_budget
from aragog.core.entropy import CoreEntropyBudget
from aragog.core.melting import QuadraticMeltingCurve

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

EARTH = dict(
    rho_cen=12500.0, length_scale=7200e3, r_cmb=3480e3, p_cmb=136e9, alpha=1.35e-5, c_p=840.0
)
N = 0.35
T_CMB = 4000.0
K_CORE = 130.0


def _power(n=N, **kw):
    return GaussianCoreProfiles(**{**EARTH, **kw}, adiabat_mode='power_law', adiabat_exponent=n)


def _entropy(prof):
    curve = QuadraticMeltingCurve(t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25)
    budget = CoreEnergyBudget(prof, curve, ds_fusion=170.0, icn_width=10.0)
    return CoreEntropyBudget(budget, k_core=K_CORE)


@pytest.mark.physics_invariant
def test_power_law_temperature_follows_the_pressure_ratio():
    """T / T_cmb equals (P / P_cmb)^n at every radius, rises inward and differs from the
    constant-alpha adiabat of the same core by more than 1 % at the centre."""
    prof = _power()
    r = np.linspace(0.0, prof.r_cmb, 97)
    t = np.asarray(prof.adiabat(r, T_CMB))
    p = np.asarray(prof.pressure(r))
    np.testing.assert_allclose(t, T_CMB * (p / prof.p_cmb) ** N, rtol=1e-12, atol=0.0)
    assert t[-1] == pytest.approx(T_CMB, rel=1e-14)
    assert np.all(np.diff(t) < 0.0)
    exact = GaussianCoreProfiles(**EARTH, adiabat_mode='exact')
    assert abs(t[0] / float(exact.adiabat(0.0, T_CMB)) - 1.0) > 0.01


@pytest.mark.physics_invariant
def test_power_law_gradient_is_minus_n_rho_g_t_over_p():
    """dT/dr equals -n rho g T / P to round-off and a centred difference of T(r) to 1e-6;
    at the centre, where g = 0, it is 0."""
    prof = _power()
    r = np.linspace(0.05, 0.98, 12) * prof.r_cmb
    grad = np.asarray(prof.adiabat_gradient(r, T_CMB))
    law = -N * np.asarray(
        prof.density(r) * prof.gravity(r) * prof.adiabat(r, T_CMB) / prof.pressure(r)
    )
    np.testing.assert_allclose(grad, law, rtol=1e-12, atol=0.0)
    h = 1.0e2
    diff = (np.asarray(prof.adiabat(r + h, T_CMB)) - np.asarray(prof.adiabat(r - h, T_CMB))) / (
        2 * h
    )
    np.testing.assert_allclose(grad, diff, rtol=1e-6, atol=0.0)
    assert float(prof.adiabat_gradient(0.0, T_CMB)) == 0.0


@pytest.mark.physics_invariant
def test_conduction_sink_and_cmb_heat_flow_take_the_same_law():
    """Ek = 4 pi k int (n rho g / P)^2 r^2 dr (independent adaptive quadrature, 1e-8), the
    adiabatic CMB heat flow is 4 pi r^2 k n rho g T / P and the CHR09 factor is
    0.88 n rho g r / P at the CMB; the constant-alpha values of the same core differ."""
    prof = _power()
    ent = _entropy(prof)

    def integrand(s):
        return (N * float(prof.density(s) * prof.gravity(s) / prof.pressure(s))) ** 2 * s**2

    ek_ref = (
        4.0 * math.pi * K_CORE * quad(integrand, 0.0, prof.r_cmb, epsabs=0.0, epsrel=1e-12)[0]
    )
    assert float(ent.conduction_sink()) == pytest.approx(ek_ref, rel=1e-8)
    rc = prof.r_cmb
    rho, g = float(prof.density(rc)), float(prof.gravity(rc))
    qk = 4.0 * math.pi * rc**2 * K_CORE * N * rho * g * T_CMB / prof.p_cmb
    assert float(ent.adiabatic_heat_flow(T_CMB)) == pytest.approx(qk, rel=1e-12)
    assert float(ent.chr09_efficiency_factor()) == pytest.approx(
        0.88 * N * rho * g * rc / prof.p_cmb, rel=1e-12
    )
    old = _entropy(GaussianCoreProfiles(**EARTH, adiabat_mode='exact'))
    assert abs(float(old.adiabatic_heat_flow(T_CMB)) / qk - 1.0) > 0.1


@pytest.mark.parametrize('bad', [0.0, -0.35, float('nan'), float('inf'), True, '0.35'])
def test_power_law_refuses_a_bad_exponent(bad):
    """A non-positive, non-finite, boolean or text exponent raises ValueError, naming it."""
    with pytest.raises(ValueError, match='adiabat_exponent'):
        _power(n=bad)
    assert _power().adiabat_exponent == N


def test_exponent_belongs_to_the_power_law_only():
    """An exponent with another mode raises (it would be ignored); an unknown mode raises."""
    with pytest.raises(ValueError, match='adiabat_exponent'):
        GaussianCoreProfiles(**EARTH, adiabat_mode='exact', adiabat_exponent=0.35)
    with pytest.raises(ValueError, match='adiabat_mode'):
        GaussianCoreProfiles(**EARTH, adiabat_mode='power')
    assert GaussianCoreProfiles(**EARTH).adiabat_mode == 'exact'


@pytest.mark.physics_invariant
@settings(max_examples=40, deadline=None)
@given(
    n=st.floats(min_value=0.05, max_value=1.0),
    t_cmb=st.floats(min_value=500.0, max_value=3.0e4),
    frac=st.floats(min_value=0.0, max_value=1.0),
)
def test_power_law_holds_for_any_exponent_and_anchor(n, t_cmb, frac):
    """For any exponent and CMB temperature the law holds at any radius, and a larger exponent
    gives a hotter interior at that radius."""
    prof = _power(n=n)
    r = frac * prof.r_cmb
    ratio = float(prof.pressure(r)) / prof.p_cmb
    t = float(prof.adiabat(r, t_cmb))
    assert t == pytest.approx(t_cmb * ratio**n, rel=1e-12)
    assert float(_power(n=n * 1.1).adiabat(r, t_cmb)) >= t


@pytest.mark.parametrize(
    ('mode', 'values'),
    [
        (
            'exact',
            dict(
                t_cen=5494.857577447366,
                grad_mid=-0.0004685106151161461,
                r_peak=3480000.0,
                ek=432216256.724321,
                qk=13469583019643.816,
                f=0.521247964380917,
                cs=1.8417229480310637e27,
            ),
        ),
        (
            'small_radius',
            dict(
                t_cen=5620.267376130909,
                grad_mid=-0.0004947874021336536,
                r_peak=7308549.8436721945,
                ek=526013740.02973616,
                qk=15467131144745.822,
                f=0.521247964380917,
                cs=1.8672207709564485e27,
            ),
        ),
    ],
)
def test_constant_alpha_modes_keep_their_values(mode, values):
    """The 2 constant-alpha modes give the values of aragog be9aa5ea to 1e-13 (the round-off of
    another CPU), so the power law adds a mode and changes none."""
    prof = GaussianCoreProfiles(**EARTH, adiabat_mode=mode)
    ent = _entropy(prof)
    now = dict(
        t_cen=float(prof.t_cen(T_CMB)),
        grad_mid=float(prof.adiabat_gradient(1.7e6, T_CMB)),
        r_peak=float(prof.r_peak),
        ek=float(ent.conduction_sink()),
        qk=float(ent.adiabatic_heat_flow(T_CMB)),
        f=float(ent.chr09_efficiency_factor()),
        cs=float(ent.budget.secular_capacity()),
    )
    for key, want in values.items():
        assert now[key] == pytest.approx(want, rel=1e-13), key


def test_module_factory_passes_the_exponent_to_the_profile():
    """build_core_module_budget builds the power-law profile from the flat keys and fits it to
    the structure; a different exponent gives a different centre temperature."""
    params = dict(
        adiabat_mode='power_law',
        adiabat_exponent=N,
        m_core=1.94e24,
        p_cen=367.6e9,
        melting_curve='iron',
    )
    budget = build_core_module_budget(params, r_cmb=3438.7e3, p_cmb_fallback=133.3e9)
    prof = budget.profiles
    assert prof.adiabat_mode == 'power_law' and prof.adiabat_exponent == N
    assert float(prof.adiabat(0.0, 1.0)) == pytest.approx((367.6e9 / 133.3e9) ** N, rel=1e-8)
    other = build_core_module_budget(
        {**params, 'adiabat_exponent': 0.33}, r_cmb=3438.7e3, p_cmb_fallback=133.3e9
    )
    assert float(other.profiles.adiabat(0.0, 1.0)) < float(prof.adiabat(0.0, 1.0))
