"""Check the shifted core adiabat, its radial gradient and its heat and entropy budgets."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.constants import G
from scipy.integrate import quad
from scipy.optimize import brentq

from aragog.core import CoreEnergyBudget, GaussianCoreProfiles, build_core_module_budget
from aragog.core.entropy import CoreEntropyBudget
from aragog.core.melting import QuadraticMeltingCurve

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

EARTH = dict(
    rho_cen=12500.0, length_scale=7200e3, r_cmb=3480e3, p_cmb=136e9, alpha=1.35e-5, c_p=840.0
)
N = 0.37
SHIFT = 21e9
T_CMB = 4000.0
K_CORE = 130.0


def _power(**kw):
    """Return a power-law profile with pressure in Pa."""
    return GaussianCoreProfiles(**{**EARTH, **kw}, adiabat_mode='power_law')


def _entropy(prof):
    """Build the entropy budget with conductivity in W/(m K)."""
    curve = QuadraticMeltingCurve(t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25)
    budget = CoreEnergyBudget(prof, curve, ds_fusion=170.0, icn_width=10.0)
    return CoreEntropyBudget(budget, k_core=K_CORE)


@pytest.mark.physics_invariant
def test_power_law_temperature_follows_the_pressure_ratio():
    """The shifted pressure ratio sets T in K and gives a hotter centre than constant alpha."""
    prof = _power()
    r = np.linspace(0.0, prof.r_cmb, 97)
    t = np.asarray(prof.adiabat(r, T_CMB))
    p = np.asarray(prof.pressure(r))
    np.testing.assert_allclose(
        t, T_CMB * ((p + SHIFT) / (prof.p_cmb + SHIFT)) ** N, rtol=1e-12, atol=0.0
    )
    assert prof.adiabat_exponent == N and prof.adiabat_pressure_shift == SHIFT
    assert not np.isclose(t[0], T_CMB * (p[0] / prof.p_cmb) ** N, rtol=1e-3)
    assert t[-1] == pytest.approx(T_CMB, rel=1e-14)
    assert np.all(np.diff(t) < 0.0)
    exact = GaussianCoreProfiles(**EARTH, adiabat_mode='exact')
    assert t[0] > float(exact.adiabat(0.0, T_CMB))


@pytest.mark.physics_invariant
def test_power_law_gradient_uses_the_shifted_pressure():
    """Compare dT/dr in K/m with hydrostatic balance and a centred difference."""
    prof = _power()
    r = np.linspace(0.05, 0.98, 12) * prof.r_cmb
    grad = np.asarray(prof.adiabat_gradient(r, T_CMB))
    law = -N * np.asarray(
        prof.density(r) * prof.gravity(r) * prof.adiabat(r, T_CMB) / (prof.pressure(r) + SHIFT)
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
    """Integrate the squared log gradient and check both boundary terms at the CMB."""
    prof = _power()
    ent = _entropy(prof)

    def integrand(s):
        """Return the dimensionless radial integrand without the conductivity factor."""
        return (
            N * float(prof.density(s) * prof.gravity(s) / (prof.pressure(s) + SHIFT))
        ) ** 2 * s**2

    ek_ref = (
        4.0 * math.pi * K_CORE * quad(integrand, 0.0, prof.r_cmb, epsabs=0.0, epsrel=1e-12)[0]
    )
    assert float(ent.conduction_sink()) == pytest.approx(ek_ref, rel=1e-8)
    rc = prof.r_cmb
    rho, g = float(prof.density(rc)), float(prof.gravity(rc))
    qk = 4.0 * math.pi * rc**2 * K_CORE * N * rho * g * T_CMB / (prof.p_cmb + SHIFT)
    assert float(ent.adiabatic_heat_flow(T_CMB)) == pytest.approx(qk, rel=1e-12)
    assert float(ent.chr09_efficiency_factor()) == pytest.approx(
        0.88 * N * rho * g * rc / (prof.p_cmb + SHIFT), rel=1e-12
    )
    old = _entropy(GaussianCoreProfiles(**EARTH, adiabat_mode='exact'))
    assert abs(float(old.adiabatic_heat_flow(T_CMB)) / qk - 1.0) > 0.1


@pytest.mark.physics_invariant
def test_peak_of_the_adiabatic_heat_flow_inside_the_core():
    """The heat flow r^2 |dT/dr| peaks where 4 pi G rho/g - 2r/L^2 + (1 - n) rho g/(P + P_h) = 0,
    its log derivative with hydrostatic balance and dM/dr = 4 pi r^2 rho: at 2001.061 km here."""
    prof = _power(rho_cen=15000.0, length_scale=2000e3, r_cmb=5500e3, p_cmb=500e9)

    def log_derivative(r):
        """Return d ln(r^2 |dT/dr|)/dr [1/m]."""
        rho, g = float(prof.density(r)), float(prof.gravity(r))
        rise = (1.0 - N) * rho * g / (float(prof.pressure(r)) + SHIFT)
        return 4.0 * math.pi * G * rho / g - 2.0 * r / prof.length_scale**2 + rise

    want = brentq(log_derivative, 1000e3, 4000e3)
    assert want == pytest.approx(2001.061e3, abs=1.0)
    assert prof.r_peak == pytest.approx(want, abs=5.0)
    assert prof.d_scale * math.sqrt(1.5) > prof.r_cmb  # the small_radius peak is no answer here
    assert _power().r_peak == EARTH['r_cmb']  # the flow rises through the whole Earth core


@pytest.mark.physics_invariant
def test_efficiency_factor_takes_the_flux_geometry():
    """With no flux at the outer boundary the coefficient c_F of Christensen et al. (2009) is
    0.45, not the 0.88 of a constant flux."""
    prof = _power()
    ent = CoreEntropyBudget(_entropy(prof).budget, k_core=K_CORE, flux_geometry='zero_outer')
    rc = prof.r_cmb
    slope = N * float(prof.density(rc) * prof.gravity(rc)) / (prof.p_cmb + SHIFT)
    assert float(ent.chr09_efficiency_factor()) == pytest.approx(0.45 * slope * rc, rel=1e-12)


@pytest.mark.parametrize('bad', [0.0, -0.35, float('nan'), float('inf'), True, '0.35'])
def test_power_law_refuses_a_bad_exponent(bad):
    """A non-positive, non-finite, boolean or text exponent raises ValueError, naming it."""
    with pytest.raises(ValueError, match='adiabat_exponent'):
        _power(adiabat_exponent=bad)
    assert _power(adiabat_exponent=N).adiabat_exponent == N


def test_exponent_belongs_to_the_power_law_only():
    """An exponent with another mode raises (it would be ignored); an unknown mode raises."""
    with pytest.raises(ValueError, match='adiabat_exponent'):
        GaussianCoreProfiles(**EARTH, adiabat_mode='exact', adiabat_exponent=0.35)
    with pytest.raises(ValueError, match='adiabat_mode'):
        GaussianCoreProfiles(**EARTH, adiabat_mode='power')
    exact = GaussianCoreProfiles(**EARTH)
    assert exact.adiabat_mode == 'exact'
    assert exact.adiabat_exponent is None and exact.adiabat_pressure_shift is None


def test_zero_is_valid_only_for_the_pressure_shift():
    """State the strict lower bound on the exponent separately from the shift."""
    with pytest.raises(ValueError, match='adiabat_exponent must be finite and positive,'):
        _power(adiabat_exponent=0)
    with pytest.raises(
        ValueError, match='adiabat_pressure_shift must be finite and nonnegative'
    ):
        _power(adiabat_pressure_shift=-1)
    shift = _power(adiabat_pressure_shift=0).adiabat_pressure_shift
    assert isinstance(shift, float) and shift == 0
    with pytest.raises(ValueError, match='adiabat_pressure_shift must be finite'):
        _power(adiabat_pressure_shift=10**400)


@pytest.mark.physics_invariant
@settings(max_examples=40, deadline=None)
@given(
    n=st.floats(min_value=0.05, max_value=1.0),
    shift=st.floats(min_value=0.0, max_value=2.5e12),
    t_cmb=st.floats(min_value=500.0, max_value=3.0e4),
    frac=st.floats(min_value=0.0, max_value=1.0),
)
def test_power_law_holds_for_any_exponent_and_anchor(n, shift, t_cmb, frac):
    """For any exponent and CMB temperature the law holds at any radius, and a larger exponent
    gives a hotter interior at that radius."""
    prof = _power(adiabat_exponent=n, adiabat_pressure_shift=shift)
    r = frac * prof.r_cmb
    ratio = (float(prof.pressure(r)) + shift) / (prof.p_cmb + shift)
    t = float(prof.adiabat(r, t_cmb))
    assert t == pytest.approx(t_cmb * ratio**n, rel=1e-12)
    assert (
        float(_power(adiabat_exponent=n * 1.1, adiabat_pressure_shift=shift).adiabat(r, t_cmb))
        >= t
    )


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
@pytest.mark.physics_invariant
def test_constant_alpha_modes_keep_their_values(mode, values):
    """Check both constant-alpha modes to 1e-13 across CPU architectures."""
    prof = GaussianCoreProfiles(**EARTH, adiabat_mode=mode)
    ent = _entropy(prof)
    r = np.linspace(0.0, prof.r_cmb, 97)
    if mode == 'exact':
        expected = T_CMB * jnp.exp(-prof.alpha * prof.potential(r) / prof.c_p)
        default = GaussianCoreProfiles(**EARTH)
        assert np.asarray(default.adiabat(r, T_CMB)).tobytes() == np.asarray(expected).tobytes()
    else:
        expected = T_CMB * jnp.exp((prof.r_cmb**2 - jnp.asarray(r) ** 2) / prof.d_scale**2)
    assert np.asarray(prof.adiabat(r, T_CMB)).tobytes() == np.asarray(expected).tobytes()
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


@pytest.mark.parametrize('shift', [0.0, 7e9])
def test_module_factory_passes_the_exponent_to_the_profile(shift):
    """build_core_module_budget builds the power-law profile from the flat keys and fits it to
    the structure; a different exponent gives a different centre temperature."""
    params = dict(
        adiabat_mode='power_law',
        adiabat_exponent=N,
        adiabat_pressure_shift=shift,
        m_core=1.94e24,
        p_cen=367.6e9,
        melting_curve='iron',
    )
    budget = build_core_module_budget(params, r_cmb=3438.7e3, p_cmb_fallback=133.3e9)
    prof = budget.profiles
    assert prof.adiabat_mode == 'power_law' and prof.adiabat_exponent == N
    assert float(prof.adiabat(0.0, 1.0)) == pytest.approx(
        ((367.6e9 + shift) / (133.3e9 + shift)) ** N, rel=1e-8
    )
    other = build_core_module_budget(
        {**params, 'adiabat_exponent': 0.33}, r_cmb=3438.7e3, p_cmb_fallback=133.3e9
    )
    assert float(other.profiles.adiabat(0.0, 1.0)) < float(prof.adiabat(0.0, 1.0))


@pytest.mark.physics_invariant
def test_zero_shift_reproduces_the_unshifted_law_bitwise():
    """Compare both profiles at the same floating-point inputs, including the centre."""
    p = _power(adiabat_exponent=0.35, adiabat_pressure_shift=0.0)
    r = np.linspace(0.0, p.r_cmb, 97)
    t = T_CMB * (p.pressure(r) / p.p_cmb) ** 0.35
    slope = -0.35 * p.density(r) * p.gravity(r) / p.pressure(r)
    for result, expected in [
        (p.adiabat(r, T_CMB), t),
        (p.dlnt_dr(r), slope),
        (p.adiabat_gradient(r, T_CMB), slope * t),
    ]:
        assert np.asarray(result).tobytes() == np.asarray(expected).tobytes()
    exact = GaussianCoreProfiles(**EARTH)
    assert float(t[0]) > 1.01 * float(exact.adiabat(0.0, T_CMB))


@pytest.mark.parametrize('bad', [-1.0, -np.inf, np.inf, np.nan, True, False, '21e9'])
def test_shift_must_be_a_finite_nonnegative_pressure(bad):
    """Reject invalid pressures and accept zero as the unshifted limit."""
    with pytest.raises(ValueError, match='adiabat_pressure_shift'):
        _power(adiabat_pressure_shift=bad)
    assert _power(adiabat_pressure_shift=0).adiabat_pressure_shift == 0


@pytest.mark.parametrize('mode', ['exact', 'small_radius'])
def test_constant_alpha_refuses_an_unused_shift(mode):
    """An explicit pressure shift only applies to the power law."""
    with pytest.raises(ValueError, match='adiabat_pressure_shift'):
        GaussianCoreProfiles(**EARTH, adiabat_mode=mode, adiabat_pressure_shift=SHIFT)
    assert GaussianCoreProfiles(**EARTH, adiabat_mode=mode).adiabat_mode == mode


def test_power_law_refuses_the_labrosse_pressure():
    """The Labrosse pressure is not the integral of rho g, so the law and its slope would
    disagree; the constructor, the structure fit and the flat config all refuse the pair."""
    with pytest.raises(ValueError, match="pressure_mode = 'labrosse'"):
        _power(pressure_mode='labrosse')
    with pytest.raises(ValueError, match="pressure_mode = 'labrosse'"):
        GaussianCoreProfiles.from_structure(
            m_core=1.94e24,
            p_cen=367.6e9,
            r_cmb=3438.7e3,
            p_cmb=133.3e9,
            alpha=1.35e-5,
            c_p=840.0,
            pressure_mode='labrosse',
            adiabat_mode='power_law',
        )
    params = dict(adiabat_mode='power_law', pressure_mode='labrosse', m_core=1.94e24)
    with pytest.raises(ValueError, match="pressure_mode = 'labrosse'"):
        build_core_module_budget(
            {**params, 'p_cen': 367.6e9, 'melting_curve': 'iron'},
            r_cmb=3438.7e3,
            p_cmb_fallback=133.3e9,
        )
    for mode in ('exact', 'small_radius'):
        prof = GaussianCoreProfiles(**EARTH, pressure_mode='labrosse', adiabat_mode=mode)
        assert prof.pressure_mode == 'labrosse'


def test_the_power_law_slope_refuses_the_constant_alpha_modes():
    """``dlnt_dr`` is the slope of the power law; the other modes get a clear error, and the
    power law gives the negative slope ``-n rho g / (P + P_h)`` [1/m]."""
    for mode in ('exact', 'small_radius'):
        with pytest.raises(ValueError, match="adiabat_mode = 'power_law'"):
            GaussianCoreProfiles(**EARTH, adiabat_mode=mode).dlnt_dr(1.7e6)
    prof = _power()
    r = 1.7e6
    want = -prof.adiabat_exponent * prof.density(r) * prof.gravity(r)
    want /= prof.pressure(r) + prof.adiabat_pressure_shift
    assert float(prof.dlnt_dr(r)) == pytest.approx(float(want), rel=1e-12)


def test_tabulated_profile_refuses_a_pressure_shift():
    """A tabulated adiabat cannot use a pressure shift in Pa."""
    with pytest.raises(ValueError, match='adiabat_pressure_shift.*paleos'):
        build_core_module_budget(
            dict(profile_source='paleos', adiabat_pressure_shift=0),
            r_cmb=3480e3,
            p_cmb_fallback=136e9,
        )


def test_power_law_defaults_and_allowed_keys():
    """Both power law parameters have numerical defaults and explicit factory keys."""
    from aragog.core.module import CORE_MODULE_KEYS

    profile = _power()
    assert (profile.adiabat_exponent, profile.adiabat_pressure_shift) == (N, SHIFT)
    assert {'adiabat_exponent', 'adiabat_pressure_shift'} <= CORE_MODULE_KEYS


def test_pressure_shift_conversion_limits():
    """Zero Pa is valid and an integer outside the float range gives a value error."""
    accepted = []
    for shift in (-1, 0, 1):
        try:
            accepted.append(_power(adiabat_pressure_shift=shift).adiabat_pressure_shift)
        except ValueError:
            continue
    assert accepted == [0, 1]
    with pytest.raises((ValueError, OverflowError)) as exc:
        _power(adiabat_pressure_shift=10**400)
    assert exc.type is ValueError
