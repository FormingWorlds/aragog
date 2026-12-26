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
    CHECK_GRID,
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
@given(below=fraction, above=fraction, scale=sign)
def test_each_side_takes_the_law_at_its_own_place(below, above, scale):
    """With places, the smaller of supply and intake is that of a law 2 times as large on the side
    below and 3 times as large on the side above. The sides change roles with the sign."""

    def law(x, place=1.0):
        return scale * place * x * (1.0 - x)

    values = np.array([below, above])
    (supplier, taker) = values if scale > 0.0 else values[::-1]
    (supply, intake) = (2.0, 3.0) if scale > 0.0 else (3.0, 2.0)
    exact = min(abs(law(min(supplier, 0.5), supply)), abs(law(max(taker, 0.5), intake)))
    places = np.array([2.0]), np.array([3.0])
    found = face_flux(law, *values[:, None], np.array([0.5]), *places)[0]
    assert found == pytest.approx(scale * exact, abs=1e-15)


@pytest.mark.physics_invariant
@given(
    values=st.tuples(fraction, fraction),
    places=st.tuples(st.floats(1.0, 3.0), st.floats(1.0, 3.0)),
    scale=sign,
)
def test_each_side_is_limited_by_the_peak_at_its_own_place(values, places, scale):
    """A law whose peak moves from a melt fraction of 0.4 at node 1 to 0.6 at node 3: supply and
    intake are the largest values of the law at their own places, not cut at the peak of the face."""

    def law(x, place=np.arange(1.0, 4.0)):
        return scale * (1.0 - (x - 0.3 - 0.1 * place) ** 2)

    def largest(least, most, place):
        return abs(law(np.clip(0.3 + 0.1 * place, least, most), place))

    sides = list(zip(values, places, strict=True))
    (supplier, there), (taker, here) = sides if scale > 0.0 else sides[::-1]
    exact = min(largest(0.0, supplier, there), largest(taker, 1.0, here))
    arguments = [np.full(3, v) for v in (*values, *places)]
    found = face_flux(law, *arguments[:2], np.array([0.4, 0.5, 0.6]), *arguments[2:])
    assert found == pytest.approx(np.full(3, scale * exact), abs=1e-14)


@pytest.mark.physics_invariant
@given(
    below=fraction, above=fraction, places=st.tuples(st.floats(1.0, 2.0), st.floats(0.0, 1.0))
)
def test_no_flux_passes_a_change_of_sign_of_the_law(below, above, places):
    """Between a face and a front the density contrast can change its sign. The flux then has the
    sign that belongs to the face, or is 0, and it is 0 if the law of 1 side has the other sign."""
    for neutral in (0.7, 1.4):

        def law(x, place=1.0, neutral=neutral):
            return (neutral - place) * x * (1.0 - x)

        values = np.array([below]), np.array([above]), np.array([0.5])
        found = face_flux(law, *values, *(np.array([p]) for p in places))[0]
        assert found * (neutral - 1.0) >= 0.0
        if any((neutral - p) * (neutral - 1.0) <= 0.0 for p in places):
            assert found == 0.0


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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [1.0, -1.0], ids=['light melt', 'dense melt'])
@pytest.mark.parametrize('x', [0.3, 0.7], ids=['below the peak', 'above the peak'])
def test_equal_cells_pass_a_change_on_from_1_side_only(x, scale):
    """Between 2 cells of equal melt fraction the flux changes with the giving cell below the
    peak of the law and with the taking cell above it, by the slope of the law."""
    jax = pytest.importorskip('jax')
    jnp, law = jax.numpy, power_law(1.0, 1.0, scale)

    def between(below, above):
        cells = jnp.atleast_1d(below), jnp.atleast_1d(above)
        return face_flux(law, *cells, jnp.array([0.5]), xp=jnp)[0]

    from_below, from_above = jax.grad(between, argnums=(0, 1))(x, x)
    slope = scale * (1.0 - 2.0 * x)
    if slope > 0.0:  # the cell below sets the flux
        assert (from_below, from_above) == (pytest.approx(slope), 0.0)
    else:
        assert (from_below, from_above) == (0.0, pytest.approx(slope))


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


def several_peaks(x):
    """1 peak on the first face and 3 on the second, with dips of about 20 % between them."""
    j = x * (1.0 - x)
    j[:, 1] *= 0.6 + 0.4 * np.cos(4.0 * np.pi * x[:, 1]) ** 2 + 0.3 * x[:, 1]
    return j


@pytest.mark.parametrize(
    'law',
    [
        several_peaks,
        lambda x: -several_peaks(x),
        lambda x: np.where(x > 0.9, np.nan, x * (1.0 - x)),
        lambda x: np.where(x == 0.5 + 1 / 8192, np.inf, x * (1.0 - x)),
        lambda x: np.where(x == 0.5 + 1 / 8192, np.nan, 1e-12 * x * (1.0 - x)),
    ],
    ids=[
        'second peak',
        'second peak, denser melt',
        'hole in the table',
        'infinite where only the search looks',
        'not a number where only the search looks',
    ],
)
def test_a_law_without_a_single_peak_is_refused(law):
    """A second peak of either sign and a law that is not finite both stop the setup."""
    with pytest.raises(ValueError, match='more than 1 peak'):
        check_single_peak(law, PRESSURE, LATENT)


@pytest.mark.parametrize('distance', [1e-3, 1e-5])
@pytest.mark.parametrize('end', [0.0, 1.0], ids=['solid', 'clear melt'])
def test_a_second_peak_next_to_a_pure_phase_is_refused(end, distance):
    """A drag viscosity that drops within 1e-3 or 1e-5 of the solid or of the clear melt gives a
    second peak there, at up to half of the height of the main peak."""

    def law(x):
        return x * (1.0 - x) * np.where(np.abs(x - end) < distance, 0.12 / distance, 1.0)

    with pytest.raises(ValueError, match='more than 1 peak'):
        check_single_peak(law, PRESSURE, LATENT)


def test_a_narrow_dip_anywhere_on_the_law_is_refused():
    """The check misses only what is narrower than 0.001: a dip to half of the flux over 0.0011
    of the melt fraction is refused at each of 40 places, away from the ends and the peak."""
    for at in np.concatenate([np.linspace(0.05, 0.45, 20), np.linspace(0.55, 0.95, 20)]):

        def law(x, at=at):
            return x * (1.0 - x) * np.where(np.abs(x - at) < 0.00055, 0.5, 1.0)

        with pytest.raises(ValueError, match='more than 1 peak'):
            check_single_peak(law, PRESSURE, LATENT)


def test_a_peak_that_the_search_does_not_find_is_refused():
    """A peak between 2 melt fractions of the first search round gives a flux of 0 there, so the
    law is refused; a peak that one of them touches is found."""

    def peak_at(middle):
        return lambda x: np.maximum(0.0, 1.0 - ((x - middle) / 0.012) ** 2) ** 2

    assert flux(peak_at(0.84), 1.0, 0.2) == 0.0
    with pytest.raises(ValueError, match='a peak that is too narrow'):
        check_single_peak(peak_at(0.84), PRESSURE, LATENT)
    assert flux(peak_at(0.88), 1.0, 0.2) == pytest.approx(1.0, rel=1e-5)
    check_single_peak(peak_at(0.88), PRESSURE, LATENT)


def test_the_refusal_names_the_face():
    """The message gives the number of bad faces and the pressure of the first one."""
    with pytest.raises(ValueError, match=r'at 1 face\(s\), first at 5 GPa'):
        check_single_peak(several_peaks, PRESSURE, LATENT)


@pytest.mark.parametrize('at', [0.25, 0.75], ids=['below the peak', 'above the peak'])
def test_a_dip_may_change_the_heat_flux_by_1e_3_w_m2(at):
    """The parabola with a dip at 1 melt fraction, on each side of its peak of 0.25 kg/m^2/s, at a
    latent heat of 1e6 J/kg: a dip of 5e-4 W/m^2 passes and one of 2e-3 W/m^2 is refused."""

    def dipped(depth):
        step = 1.0 / (CHECK_GRID - 1)
        next_value = (0.25 - step) * (0.75 + step)  # parabola at the next point of the check
        return lambda x: np.where(x == at, next_value - depth / 1e6, x * (1.0 - x))

    check_single_peak(dipped(5e-4), PRESSURE, LATENT)
    with pytest.raises(ValueError, match=r'an error of 0.002 W/m\^2'):
        check_single_peak(dipped(2e-3), PRESSURE, LATENT)


def test_the_search_may_miss_the_peak_by_1e_6_of_its_height():
    """A law with a flat top of 0.2 kg/m^2/s and 1 higher value on it, which the search does not
    find: 5e-7 higher passes and 2e-6 higher is refused."""

    def bump(height):
        at = 0.5 + 5.0 / (CHECK_GRID - 1)
        return lambda x: np.minimum(x * (1.0 - x), 0.2) * np.where(x == at, 1.0 + height, 1.0)

    check_single_peak(bump(5e-7), PRESSURE, LATENT)
    with pytest.raises(ValueError, match=r'an error of 0.2 W/m\^2'):
        check_single_peak(bump(2e-6), PRESSURE, LATENT)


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
        check_no_missing_phase(np.array(flux), melt[:-1], melt[1:])


@pytest.mark.physics_invariant
def test_a_flux_of_phases_that_the_cells_hold_passes():
    """Rising and sinking melt between 2 mush cells, and rising melt from a mush under a solid."""
    for between in (1e-3, -1e-3):
        check_no_missing_phase(np.array([0.0, 0.0, between, 0.0, 0.0]), FULL[:-1], FULL[1:])
    check_no_missing_phase(np.array([0.0, 1e-3, 0.0]), np.array([0.5]), np.array([0.0]))
