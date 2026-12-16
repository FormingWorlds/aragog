"""Property tests of ``SolidRheologyParams.visc_single_threshold`` and the range check of
``phi_visc_single`` over its input domain."""

from __future__ import annotations

import pytest

from aragog.rheology import SolidRheologyParams

pytest.importorskip('hypothesis')
from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@given(phi=st.floats(min_value=0.0, max_value=1.0, exclude_min=True, exclude_max=True))
def test_visc_single_threshold_over_the_valid_range(phi):
    """Over the open range (0, 1), the threshold is 0.5 with the rheology off for every
    ``phi_visc_single`` and equals it with the rheology on."""
    assert SolidRheologyParams(enabled=False, phi_visc_single=phi).visc_single_threshold == 0.5
    assert SolidRheologyParams(enabled=True, phi_visc_single=phi).visc_single_threshold == phi


@given(
    bad=st.one_of(
        st.floats(max_value=0.0),
        st.floats(min_value=1.0),
        st.sampled_from([float('nan'), float('inf'), -float('inf')]),
    ),
    enabled=st.booleans(),
)
@example(bad=0.0, enabled=False)
@example(bad=1.0, enabled=False)
@example(bad=0.0, enabled=True)
@example(bad=1.0, enabled=True)
def test_phi_visc_single_range_is_checked_with_the_rheology_on_and_off(bad, enabled):
    """A ``phi_visc_single`` at or outside the limits of (0, 1), NaN or infinite raises
    ``ValueError`` whether the rheology is on or off."""
    with pytest.raises(ValueError, match='phi_visc_single must be in'):
        SolidRheologyParams(enabled=enabled, phi_visc_single=bad)
