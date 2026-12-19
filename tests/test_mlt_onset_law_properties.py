"""Property tests of the mixing-length onset law (``energy.mlt_switch_width`` w > 0).

The law takes x = -dS/dr, the drive d = x^2 / (x + w) for x > 0 and 0 otherwise, and the weight
r = s^2 (3 - 2 s), s = clip(x / w, 0, 1), on the kappa_h floor and on kappa_c. These tests check
the weight, the diffusivities of ``compute_mlt`` and the width check over their input domains.

Module under test: ``aragog.utilities.onset_ramp``, ``aragog.jax.phase.compute_mlt`` and
``aragog.config.energy.check_mlt_switch_width``.
Physics context: ../docs/Explanations/mixing_length.md.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from aragog.config.energy import (
    MLT_SWITCH_WIDTH_MAX,
    MLT_SWITCH_WIDTH_MIN,
    check_mlt_switch_width,
)
from aragog.utilities import onset_ramp
from tests.test_mlt_onset_law import INVISCID, VISCOUS, _drive, _jax_kappa, _kh_mlt

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

WIDTHS = st.floats(MLT_SWITCH_WIDTH_MIN, MLT_SWITCH_WIDTH_MAX)
GRADIENTS = st.floats(allow_nan=False, allow_infinity=True)
# |dS/dr| up to 1e3 J/kg/K/m, far beyond a mantle gradient, plus the band around 0
FACES = st.lists(
    st.one_of(st.floats(-1e3, 1e3), st.floats(-1e-6, 1e-6)), min_size=3, max_size=12
)
REGIMES = st.sampled_from([INVISCID, VISCOUS])
FAST = settings(max_examples=60, deadline=None)
NO_DEADLINE = settings(deadline=None)  # the first JAX call of a process compiles
EPS = np.finfo(float).eps


def _faces(x, width):
    """The generated faces plus a stable one, one at 0, one inside, one at and one beyond one
    width."""
    return np.asarray([*x, -1.0, 0.0, 0.5 * width, width, 2.0 * width], dtype=float)


@pytest.mark.physics_invariant
@NO_DEADLINE
@given(dsdr=GRADIENTS, width=WIDTHS)
def test_the_weight_is_0_on_a_stable_face_and_1_beyond_one_width(dsdr, width):
    """0 <= r <= 1; r = 0 for dS/dr >= 0 and r = 1 for -dS/dr >= w, in NumPy and JAX."""
    for r in (float(onset_ramp(dsdr, width)), float(onset_ramp(jnp.asarray(dsdr), width, jnp))):
        assert 0.0 <= r <= 1.0
        if dsdr >= 0.0:
            assert r == 0.0
        if -dsdr >= width:
            assert r == 1.0


@pytest.mark.physics_invariant
@NO_DEADLINE
@example(a=-1.0, b=-0.5, width=1.0)
@example(a=-0.9000000000000014, b=-0.9000000000000012, width=1.0)
@given(a=GRADIENTS, b=GRADIENTS, width=WIDTHS)
def test_the_weight_never_falls_as_the_gradient_grows_more_unstable(a, b, width):
    """dS/dr_a <= dS/dr_b gives r_a >= r_b within 2 eps; the largest round-off reversal of
    s^2 (3 - 2 s) over 4.8e6 adjacent gradients at 24 widths is 0.5 eps."""
    lo, hi = min(a, b), max(a, b)
    assert onset_ramp(lo, width) >= onset_ramp(hi, width) - 2.0 * EPS


@pytest.mark.physics_invariant
@FAST
@given(s=st.floats(1e-3, 1.0 - 1e-3), width=WIDTHS, regime=REGIMES)
def test_inside_one_width_the_weight_is_the_cubic_smoothstep(s, width, regime):
    """-dS/dr = s w with 0 < s < 1: r = s^2 (3 - 2 s) in NumPy and JAX, kappa_h the mixing-length
    value at the drive d = x^2 / (x + w), and kappa_c = r kappa_h > 0 (floor 0, eddy factors 1),
    where the hard switch gives r = 1 and a missing law r = 0."""
    r = s * s * (3.0 - 2.0 * s)
    for got in (onset_ramp(-s * width, width), onset_ramp(jnp.asarray(-s * width), width, jnp)):
        assert float(got) == pytest.approx(r, rel=1e-12)
    x = np.full(3, s * width)
    kh, kc = _jax_kappa(x, *regime, w=width)
    assert np.all(kh > 0.0)
    np.testing.assert_allclose(kh, _kh_mlt(_drive(x, width), *regime), rtol=1e-12)
    np.testing.assert_allclose(kc, r * kh, rtol=1e-12)


@NO_DEADLINE
@given(width=WIDTHS)
def test_a_nan_gradient_gives_a_nan_weight(width):
    """A NaN gradient is not turned into a finite weight."""
    assert math.isnan(float(onset_ramp(np.nan, width)))
    assert math.isnan(float(onset_ramp(jnp.asarray(np.nan), width, jnp)))


@pytest.mark.physics_invariant
@FAST
@given(x=FACES, width=WIDTHS, regime=REGIMES)
def test_the_diffusivities_are_finite_and_kappa_c_stays_below_kappa_h(x, width, regime):
    """Finite x: kappa_h and kappa_c finite and >= 0, kappa_c <= kappa_h, both 0 where x <= 0
    (floor 0, eddy factors 1)."""
    x = _faces(x, width)
    kh, kc = _jax_kappa(x, *regime, w=width)
    assert np.all(np.isfinite(kh)) and np.all(np.isfinite(kc))
    assert np.all(kh >= 0.0) and np.all(kc >= 0.0)
    assert np.all(kc <= kh)
    assert np.all(kh[x <= 0.0] == 0.0) and np.all(kc[x <= 0.0] == 0.0)


@pytest.mark.physics_invariant
@FAST
@given(x=FACES, width=WIDTHS, regime=REGIMES)
def test_kappa_c_equals_kappa_h_beyond_one_width(x, width, regime):
    """r = 1 for x >= w, so kappa_c = kappa_h there, the mixing-length value at the drive
    d = x^2 / (x + w) (floor 0, eddy factors 1)."""
    x = _faces(x, width)
    kh, kc = _jax_kappa(x, *regime, w=width)
    full = x >= width
    assert full.any()
    np.testing.assert_allclose(kh[full], _kh_mlt(_drive(x[full], width), *regime), rtol=1e-12)
    np.testing.assert_array_equal(kc[full], kh[full])


@pytest.mark.physics_invariant
@FAST
@given(x=st.lists(st.floats(1e-6, 1e3), min_size=3, max_size=12), regime=REGIMES)
def test_a_narrow_width_gives_the_hard_switch_on_unstable_faces(x, regime):
    """w <= 1e-9 x: kappa_h within 2 w / x of the hard switch (w = 0), plus 8 ulp of round-off,
    since d = x - x w / (x + w) and kappa_h grows at most linearly with d."""
    x = np.asarray(x)
    w = 1e-9 * float(x.min())
    kh_w, _ = _jax_kappa(x, *regime, w=w)
    kh_0, _ = _jax_kappa(x, *regime, w=0.0)
    bound = (2.0 * w / x + 8.0 * np.finfo(float).eps) * kh_0 + 1e-300
    np.testing.assert_array_less(np.abs(kh_w - kh_0), bound)


@NO_DEADLINE
@given(value=st.one_of(st.floats(), st.integers(-10, 10**6)))
def test_the_width_check_accepts_exactly_0_and_its_range(value):
    """check_mlt_switch_width accepts 0 and [MIN, MAX] and refuses every other real value."""
    ok = value == 0 or MLT_SWITCH_WIDTH_MIN <= value <= MLT_SWITCH_WIDTH_MAX
    if ok:
        check_mlt_switch_width(value)
    else:
        with pytest.raises(ValueError, match='mlt_switch_width'):
            check_mlt_switch_width(value)


@pytest.mark.parametrize('value', [True, False, np.bool_(True), '1e-8', None, [1e-8], 1e-8j])
def test_the_width_check_refuses_a_value_that_is_not_a_real_number(value):
    """A TOML boolean, a string, None, a list or a complex number is refused."""
    with pytest.raises(ValueError, match='mlt_switch_width'):
        check_mlt_switch_width(value)
