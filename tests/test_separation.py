"""Flux of gravitational separation between 2 cells: the peak search, the flux between 2 melt
fractions, the check for a single peak and the check of a solved state.

Module under test: ``aragog.separation``. Physics context:
../docs/Explanations/two_phase_flow.md.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from aragog.separation import (
    check_no_missing_phase,
    check_single_peak,
    face_flux,
    peak_melt_fraction,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

fraction = st.floats(0.0, 1.0)
exponent = st.floats(1.0, 6.0)
sign = st.sampled_from((-1.0, 1.0))


def power_law(rise, fall, scale=1.0):
    """Law ``scale x^rise (1 - x)^fall`` with its peak at ``rise / (rise + fall)``."""
    return lambda x: scale * x**rise * (1.0 - x) ** fall


def flux(law, below, above):
    """Flux of ``law`` between 2 melt fractions."""
    below, above = np.atleast_1d(below), np.atleast_1d(above)
    return face_flux(law, below, above, peak_melt_fraction(law, below.size))[0]


@pytest.mark.physics_invariant
@given(rise=exponent, fall=exponent, scale=sign)
def test_the_search_finds_the_analytic_peak_of_either_sign(rise, fall, scale):
    """The peak of ``x^m (1 - x)^n`` is at ``m / (m + n)``; the flux there is right to 1e-8."""
    law, exact = power_law(rise, fall, scale), rise / (rise + fall)
    peak = peak_melt_fraction(law, 1)[0]
    assert peak == pytest.approx(exact, abs=3e-5)
    assert law(peak) == pytest.approx(law(exact), rel=1e-8)


@pytest.mark.physics_invariant
@given(below=fraction, above=fraction, rise=exponent, fall=exponent, scale=sign)
def test_the_flux_is_the_extremum_between_the_two_cells(below, above, rise, fall, scale):
    """Smallest value of the law between the melt fractions where the upper cell holds more melt,
    largest where it holds less, against 4001 samples of the interval."""
    law = power_law(rise, fall, scale)
    samples = law(np.linspace(below, above, 4001))
    exact = samples.min() if below <= above else samples.max()
    assert flux(law, below, above) == pytest.approx(exact, abs=2e-7)


@pytest.mark.physics_invariant
@given(other=fraction, rise=exponent, fall=exponent, scale=sign)
def test_a_cell_gives_away_only_a_phase_that_it_holds(other, rise, fall, scale):
    """The flux is exactly 0 where the phase that would leave a cell is missing there: rising melt
    from a solid cell below, crystals from a clear cell above, and the reverse for a melt denser
    than the crystals."""
    law = power_law(rise, fall, scale)
    if scale > 0:
        assert flux(law, 0.0, other) == 0.0 == flux(law, other, 1.0)
    else:
        assert flux(law, 1.0, other) == 0.0 == flux(law, other, 0.0)


@pytest.mark.physics_invariant
@given(a=fraction, b=fraction, c=fraction, rise=exponent, fall=exponent, scale=sign)
def test_the_flux_is_monotone_in_both_cells(a, b, c, rise, fall, scale):
    """More melt in the cell below never lowers the upward flux of melt and more melt in the cell
    above never raises it, the condition for convergence to the settling solution."""
    law = power_law(rise, fall, scale)
    low, high = min(a, b), max(a, b)
    assert flux(law, low, c) <= flux(law, high, c) + 1e-8
    assert flux(law, c, low) >= flux(law, c, high) - 1e-8


@pytest.mark.parametrize('cells', [(np.nan, 0.5), (0.5, np.nan), (np.nan, np.nan)])
def test_a_melt_fraction_that_is_not_a_number_gives_no_flux_value(cells):
    """NaN in either cell gives NaN, never a finite flux."""
    assert np.isnan(flux(power_law(2.0, 1.0), *cells))


def test_each_face_has_its_own_peak():
    """Laws with peaks at 0.25, 0.5 and 0.9 on 3 faces in 1 call."""
    law = power_law(np.array([1.0, 2.0, 9.0]), np.array([3.0, 2.0, 1.0]))
    peak = peak_melt_fraction(law, 3)
    np.testing.assert_allclose(peak, [0.25, 0.5, 0.9], atol=2e-5)
    np.testing.assert_allclose(face_flux(law, np.ones(3), np.zeros(3), peak), law(peak))


PRESSURE, LATENT = np.array([1e9, 5e9]), np.array([1e6, 1e6])


def two_peaks(x):
    """1 peak on the first face, a second peak of 40 % of the first on the second face."""
    j = x * (1.0 - x)
    j[:, 1] *= 0.6 + 0.4 * np.cos(4.0 * np.pi * x[:, 1]) ** 2 + 0.3 * x[:, 1]
    return j


@pytest.mark.parametrize(
    'law',
    [two_peaks, lambda x: -two_peaks(x), lambda x: np.where(x > 0.9, np.nan, x * (1.0 - x))],
    ids=['second peak', 'second peak, denser melt', 'hole in the table'],
)
def test_a_law_without_a_single_peak_is_refused(law):
    """A second peak of either sign and a law that is not finite both stop the setup."""
    with pytest.raises(ValueError, match='more than 1 peak or is not finite'):
        check_single_peak(law, PRESSURE, LATENT)


def test_the_refusal_names_the_face_and_the_setting():
    """The message gives the pressure of the first bad face and the setting under test."""
    with pytest.raises(ValueError, match=r'at 1 face\(s\), first at 5 GPa.*, solid 1e19 Pa s'):
        check_single_peak(two_peaks, PRESSURE, LATENT, ', solid 1e19 Pa s')


@pytest.mark.parametrize('at', [0.25, 0.75], ids=['below the peak', 'above the peak'])
def test_the_largest_accepted_dip_is_1e_6_of_the_peak(at):
    """The parabola with a dip at 1 melt fraction, on each side of its peak of 0.25: a dip of
    5e-7 of the peak passes and one of 2e-6 is refused."""

    def dipped(depth):
        next_value = 63 * 193 / 256**2  # parabola at the next melt fraction of the check
        return lambda x: np.where(x == at, next_value - 0.25 * depth, x * (1.0 - x))

    check_single_peak(dipped(5e-7), PRESSURE, LATENT)
    with pytest.raises(ValueError, match='a dip of 2e-06 of the peak'):
        check_single_peak(dipped(2e-6), PRESSURE, LATENT)


def test_a_flux_below_the_heat_floor_is_not_checked():
    """The same 2 peaks pass where the largest heat flux is 2.5e-4 W/m^2, and fail above
    1e-3 W/m^2."""
    check_single_peak(two_peaks, PRESSURE, np.full(2, 1e-3))
    with pytest.raises(ValueError):
        check_single_peak(two_peaks, PRESSURE, np.full(2, 1e-2))


def test_a_single_peak_passes():
    """A law with a sharp and one with a broad peak are accepted."""
    check_single_peak(
        power_law(np.array([1.0, 60.0]), np.array([1.0, 2.0])), PRESSURE, LATENT * 1e6
    )


FULL = np.array([0.0, 0.4, 0.6, 1.0])  # melt fractions of 4 cells from the CMB to the surface


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('flux', 'melt', 'message'),
    [
        ([0.0, 1e-300, 0.0, 0.0, 0.0], FULL, 'at basic node 1 .* 0 below, 0.4 above'),
        ([0.0, 0.0, 0.0, 1e-300, 0.0], FULL, 'at basic node 3 .* 0.6 below, 1 above'),
        ([0.0, 0.0, -1e-9, -1e-9, 0.0], FULL[::-1], 'at basic node 3 .* 0.4 below, 0 above'),
        ([0.0, -1e-9, 0.0, 0.0, 0.0], FULL[::-1], 'at basic node 1 .* 1 below, 0.6 above'),
        ([1e-300, 0.0, 0.0, 0.0, 0.0], FULL, 'at the walls is not 0'),
        ([0.0, 0.0, 0.0, 0.0, -1e-300], FULL, 'at the walls is not 0'),
    ],
    ids=[
        'melt of a solid',
        'crystals of a melt',
        'sinking melt into a solid',
        'sinking melt, crystals of a melt',
        'CMB',
        'surface',
    ],
)
def test_a_flux_of_a_missing_phase_stops_the_run(flux, melt, message):
    """The smallest flux of a phase that the cell does not hold, or through a wall, raises."""
    with pytest.raises(RuntimeError, match=message):
        check_no_missing_phase(np.array(flux), melt)


@pytest.mark.physics_invariant
def test_a_flux_of_phases_that_the_cells_hold_passes():
    """Rising and sinking melt between 2 mush cells, and rising melt from a mush under a solid."""
    for between in (1e-3, -1e-3):
        check_no_missing_phase(np.array([0.0, 0.0, between, 0.0, 0.0]), FULL)
    check_no_missing_phase(np.array([0.0, 1e-3, 0.0]), np.array([0.5, 0.0]))
