"""Cell melt fraction of the mixing flux: the smooth clip of the lever-rule fraction near the
phase boundaries, cut to exactly 1 in the pure melt and to exactly 0 in the pure solid with
C1 joins.

Module under test: ``aragog.utilities.mixing_melt_fraction``. Physics context:
../docs/Explanations/two_phase_flow.md.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aragog.utilities import (
    MIX_CLIP_EPS,
    MIX_TAIL_END,
    MIX_TAIL_START,
    mixing_melt_fraction,
    smooth_clip,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

EPS, D1, D2 = 1.0e-3, 0.01, 0.02  # clip bandwidth and the 2 ends of the join, in gphi


def _sqrt_clip(g):
    """The sqrt smooth clip of g to [0, 1] with bandwidth EPS, written out from its 2
    smooth-max steps."""
    lo = 0.5 * (g + np.sqrt(g * g + EPS * EPS))
    return 0.5 * (lo + 1.0 - np.sqrt((1.0 - lo) ** 2 + EPS * EPS))


def _slopes(f, x, h):
    """One-sided finite-difference slopes of f left and right of x."""
    return (f(x) - f(x - h)) / h, (f(x + h) - f(x)) / h


def test_the_constants_are_the_documented_values():
    """The bandwidth and the join ends are the values the docs and the validation runs use."""
    assert (MIX_CLIP_EPS, MIX_TAIL_START, MIX_TAIL_END) == (EPS, D1, D2)
    assert MIX_TAIL_START > 5 * MIX_CLIP_EPS
    assert MIX_TAIL_END > MIX_TAIL_START


@pytest.mark.physics_invariant
def test_between_the_joins_the_fraction_is_the_sqrt_clip_bit_for_bit():
    """From gphi = -0.01 through the mush up to 1 + 0.01 the fraction is the sqrt clip
    unchanged; just above 1 + 0.01 it is larger than the clip, just below -0.01 smaller."""
    g = np.concatenate([np.linspace(-D1, 1.0 + D1, 4001), [-D1, 1.0 + D1]])
    np.testing.assert_array_equal(mixing_melt_fraction(g), _sqrt_clip(g))
    g_hi, g_lo = 1.0 + D1 + 1.0e-3, -D1 - 1.0e-3
    assert mixing_melt_fraction(g_hi) > _sqrt_clip(g_hi)
    assert 0.0 < mixing_melt_fraction(g_lo) < _sqrt_clip(g_lo)


@pytest.mark.physics_invariant
def test_below_the_solid_join_the_fraction_is_exactly_zero_where_the_clip_is_not():
    """From gphi = -0.02 down the fraction is exactly 0; the sqrt clip there keeps a tail of
    about eps^2 / (4 |gphi|) - eps^2 / 4 that changes with gphi, and turns negative far below
    the solidus."""
    d = np.array([D2, 0.03, 0.1, 1.0, 10.0, 1.0e3])
    assert np.all(mixing_melt_fraction(-d) == 0.0)
    np.testing.assert_allclose(_sqrt_clip(-d[:3]), EPS**2 / (4 * d[:3]) - EPS**2 / 4, rtol=0.02)
    assert np.all(_sqrt_clip(-d[:3]) > 0.0) and _sqrt_clip(-10.0) < 0.0


@pytest.mark.physics_invariant
def test_above_the_join_the_fraction_is_exactly_one_where_the_clip_is_not():
    """From gphi = 1 + 0.02 up the fraction is exactly 1, so its slope is 0; the sqrt clip
    there is below 1 by eps^2 / (4 d) to leading order."""
    d = np.array([D2, 0.03, 0.1, 1.0, 1.0e3])
    phi = mixing_melt_fraction(1.0 + d)
    assert np.all(phi == 1.0)
    np.testing.assert_allclose(1.0 - _sqrt_clip(1.0 + d[:3]), EPS**2 / (4 * d[:3]), rtol=0.02)
    assert np.all(_sqrt_clip(1.0 + d[:3]) < 1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x', [-D2, -D1, 1.0 + D1, 1.0 + D2])
def test_the_join_is_c1_and_a_linear_join_is_not(x):
    """At both ends of the join the value and the slope are continuous: the one-sided slopes
    differ by O(h), so the gap falls more than 30 x (100 x measured) from h = 1e-5 to 1e-7. A
    linear join of the same ends keeps a slope jump equal to the clip tail over the join width
    (1.2e-3 to 2.5e-3)."""
    f = mixing_melt_fraction
    gaps = []
    for h in (1.0e-5, 1.0e-7):
        left, right = _slopes(f, x, h)
        gaps.append(abs(right - left))
        assert abs(f(x + 1e-12) - f(x - 1e-12)) < 1e-14
    assert gaps[1] < 3e-2 * gaps[0] + 1e-9
    assert gaps[1] < 1e-6

    def linear(g):
        t = np.clip((g - 1.0 - D1) / (D2 - D1), 0.0, 1.0)
        u = np.clip((-g - D1) / (D2 - D1), 0.0, 1.0)
        return np.where(
            t > 0.0, 1.0 - (1.0 - t) * (1.0 - _sqrt_clip(g)), (1.0 - u) * _sqrt_clip(g)
        )

    left, right = _slopes(lambda g: float(linear(g)), x, 1.0e-7)
    assert abs(right - left) > 5.0e-4


@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None)
@given(
    st.floats(min_value=-50.0, max_value=50.0, allow_nan=False),
    st.floats(min_value=0.0, max_value=5.0, allow_nan=False),
)
def test_the_fraction_is_bounded_and_monotone(g, step):
    """For any gphi the fraction lies in [0, 1] and never falls when gphi grows."""
    a, b = mixing_melt_fraction(np.array([g, g + step]))
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0
    assert b >= a - 1e-15


@pytest.mark.physics_invariant
def test_the_fraction_is_bounded_and_monotone_on_a_dense_grid_through_both_joins():
    """On 2 200 001 points over [-0.05, 1.05], about 20 000 in each cubic join, the fraction
    spans exactly [0, 1], never falls when gphi grows and has a slope of at most 1, which the
    step bound of the front-face validation case needs."""
    g = np.linspace(-0.05, 1.05, 2_200_001)
    phi = mixing_melt_fraction(g)
    assert phi.min() == 0.0 and phi.max() == 1.0
    assert np.all(np.diff(phi) >= 0.0)
    assert np.max(np.diff(phi) / np.diff(g)) <= 1.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('eps', [MIX_CLIP_EPS, 0.05])
def test_the_smooth_clip_keeps_its_documented_bounds(eps):
    """The smooth clip differs from the hard clip by at most eps/2 (eps/2 - eps^2/4 at 0), by
    about eps^2/(4d) at a distance d >= 0.5 above 1 and by eps^2 |1/d - 1|/4 below 0, so it
    falls to -eps^2/4 far below -1; the JAX backend gives the same values."""
    x = np.linspace(-3.0, 4.0, 700_001)
    y = smooth_clip(x, eps)
    dev = np.abs(y - np.clip(x, 0.0, 1.0))
    assert dev.max() <= eps / 2
    assert smooth_clip(0.0, eps) == pytest.approx(eps / 2 - eps**2 / 4, rel=eps)
    d = x - 1.0
    up = d >= 0.5
    np.testing.assert_allclose(dev[up], eps**2 / (4 * d[up]), rtol=eps)
    lo = x <= -0.5
    np.testing.assert_allclose(
        dev[lo], eps**2 * np.abs(1 / x[lo] + 1) / 4, rtol=eps, atol=eps**4
    )
    assert float(smooth_clip(-1.0e6, eps)) == pytest.approx(-(eps**2) / 4, rel=eps**2)
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    np.testing.assert_allclose(
        np.asarray(smooth_clip(jax.numpy.asarray(x), eps, xp=jax.numpy)),
        y,
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(st.floats(min_value=1.0 + D2, max_value=1.0e12, allow_nan=False))
def test_every_pure_melt_value_gives_exactly_one(g):
    """Any gphi at or above 1 + 0.02 gives a fraction of exactly 1, so 2 such cells give no
    mixing flux between them."""
    assert mixing_melt_fraction(np.array([g]))[0] == 1.0


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(st.floats(min_value=-1.0e12, max_value=-D2, allow_nan=False))
def test_every_pure_solid_value_gives_exactly_zero(g):
    """Any gphi at or below -0.02 gives a fraction of exactly 0, so 2 such cells give no
    mixing flux between them."""
    assert mixing_melt_fraction(np.array([g]))[0] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('g', [np.nan, np.inf, -np.inf, 1.0e160, -1.0e160])
def test_a_non_finite_gphi_gives_nan_not_a_fraction(g):
    """A NaN or infinite gphi, or one whose square overflows, gives NaN, so a broken
    phase-boundary lookup shows in the flux instead of passing as pure melt or pure solid."""
    with np.errstate(invalid='ignore', over='ignore'):
        out = mixing_melt_fraction(np.array([g, 0.5]))
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.5, abs=1e-6)


def test_a_scalar_and_an_integer_array_are_accepted():
    """A Python float and an integer array give the same values as a float array."""
    assert float(mixing_melt_fraction(0.5)) == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_array_equal(
        mixing_melt_fraction(np.array([0, 2])), mixing_melt_fraction(np.array([0.0, 2.0]))
    )
    assert float(mixing_melt_fraction(2)) == 1.0


@pytest.mark.physics_invariant
def test_the_jax_fraction_and_its_derivative_match_numpy():
    """The JAX evaluation equals the NumPy one to round-off on a grid through both joins (exactly
    1 from 1 + 0.02 up), and its derivative equals a central difference: 0 above 1 + 0.02 and
    below -0.02, and the sqrt-clip slope (1 - d / sqrt(d^2 + eps^2)) / 2 just below 1 + 0.01."""
    jax = pytest.importorskip('jax')
    jnp = jax.numpy
    jax.config.update('jax_enable_x64', True)
    g = np.linspace(-0.1, 1.1, 2401)
    phi_jax = np.asarray(mixing_melt_fraction(jnp.asarray(g), xp=jnp))
    # Under jit or on another CPU, XLA can fuse a multiply and an add (FMA): round-off only.
    np.testing.assert_allclose(phi_jax, mixing_melt_fraction(g), rtol=1e-14, atol=1e-20)
    assert np.all(phi_jax[g >= 1.0 + D2] == 1.0) and np.all(phi_jax[g <= -D2] == 0.0)
    dfdg = jax.vmap(jax.grad(lambda x: mixing_melt_fraction(x, xp=jnp)))
    pts = np.array([0.5, 1.0 + 0.005, 1.0 + 0.015, 1.0 + 0.03, -0.015, -0.03])
    h = 1e-7
    fd = (mixing_melt_fraction(pts + h) - mixing_melt_fraction(pts - h)) / (2 * h)
    ad = np.asarray(dfdg(jnp.asarray(pts)))
    np.testing.assert_allclose(ad, fd, rtol=1e-5, atol=1e-10)
    assert ad[3] == 0.0 and ad[5] == 0.0
    assert ad[1] == pytest.approx(0.5 * (1 - 0.005 / np.hypot(0.005, EPS)), rel=1e-3)
