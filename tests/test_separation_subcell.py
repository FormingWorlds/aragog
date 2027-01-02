"""Melt fractions at the faces from the profile inside the cells (``energy.separation_subcell``):
the height of a freezing front in its cell, the slope in a mush, a front that moves through a
column, and the use of these values on the numpy and on the JAX path.

Modules under test: ``aragog.separation``, ``aragog.solver.entropy_state``, ``aragog.jax.phase``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.integrate import solve_ivp

from aragog.rheology import SolidRheologyParams
from aragog.separation import (
    CLEAR,
    check_no_missing_phase,
    face_flux,
    face_melt_fractions,
    heat_of_moving_melt,
    peak_melt_fraction,
)
from aragog.solver.entropy_solver import SECS_PER_YEAR, EntropySolver
from tests.conftest import assert_figure_legend_below, entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile, _solver

pytestmark = pytest.mark.timeout(240)

GAP, BED = 400.0, 0.5  # entropy of melting [J/kg/K], melt fraction of a settled bed
fraction = st.floats(0.0, 1.0)


def _liquidus(r):
    """Liquidus entropy [J/kg/K] at the height ``r`` of a column of height 1."""
    return 3000.0 - 300.0 * r - 100.0 * r**2


def _boundaries(radii, liquidus=_liquidus, gap=GAP):
    """Solidus and liquidus entropy [J/kg/K] at node numbers of a column with nodes at ``radii``,
    for a liquidus that depends on the height."""

    def at(place):
        top = liquidus(np.interp(place, np.arange(radii.size), radii))
        return top - gap, top

    return at


def _quadratic(x, place=None):
    """Unit quadratic flux law with its peak at half melt."""
    return x * (1.0 - x)


def _mean_liquidus(r):
    """Its mean in the cells between the heights ``r``."""
    return np.diff(3000.0 * r - 150.0 * r**2 - 100.0 / 3.0 * r**3) / np.diff(r)


@pytest.mark.unit
@pytest.mark.physics_invariant
@given(share=fraction, bed=st.floats(0.4, 0.9), crystals=st.floats(0.0, 0.5))
def test_both_sides_of_a_front_feel_the_boundaries_at_the_front(share, bed, crystals):
    """A bed fills the lower ``share`` of a cell. The clear melt above has the entropy of a melt
    with ``crystals`` at the height of the front, and the bed that of a mush with the melt
    fraction ``bed`` there. The face above the cell and the face below it get these 2 values and
    the place of the front to round-off wherever the front is in the cell, as long as the values
    lie between the cell means. The means and the entropies are set apart from each other here;
    the freezing column below has both from 1 state."""
    radii = np.array([0.0, 1.0, 1.7, 3.0, 3.5])
    front = radii[1] + share * (radii[2] - radii[1])
    layer = 3000.0 - 40.0 * front - crystals * GAP
    mush = layer - (1.0 - bed - crystals) * GAP
    lowest = bed - 40.0 * (front - 0.5) / GAP  # at the middle of the cell of the bed
    melt = np.array([lowest, share * lowest + 1.0 - share, 1.0, 1.0])
    (below, above), places = face_melt_fractions(
        melt,
        np.array([mush, mush, layer, layer]),
        _boundaries(radii, lambda r: 3000.0 - 40.0 * r),
        radii,
    )
    assert above[1] == pytest.approx(1.0 - crystals, abs=1e-12)
    assert below[0] == pytest.approx(min(bed, melt[1]), abs=1e-12)
    assert melt[1] - 1e-15 <= below[1] <= 1.0
    assert (places[0][0], places[1][1]) == pytest.approx((1.0 + share,) * 2, abs=1e-12)


def _front_state(radii, front, crystals):
    """Arguments of ``face_melt_fractions`` for a mush up to the height ``front`` under a melt of 1
    entropy that holds ``crystals`` there."""
    middle = 0.5 * (radii[1:] + radii[:-1])
    share = np.clip((front - radii[:-1]) / np.diff(radii), 0.0, 1.0)
    mush = _mean_liquidus(radii) - GAP * (0.6 - 0.2 * middle)
    entropy = share * mush + (1.0 - share) * (_liquidus(front) - crystals * GAP)
    melt = np.clip(1.0 + (entropy - _liquidus(middle)) / GAP, 0.0, 1.0)
    return melt, entropy, _boundaries(radii), radii


def _errors(cells, crystals=1e-3):
    """Largest error of the melt fraction at which the melt meets a front at 40 heights in 1 cell,
    and of that at the faces of a smooth mush: from the cell means and from the profile inside
    the cells. The melt has 1 entropy and holds ``crystals`` at the front."""
    radii = np.linspace(0.0, 1.0, cells + 1)
    middle, k, over = 0.5 * (radii[1:] + radii[:-1]), cells // 2, []
    for front in radii[k] + np.linspace(0.01, 0.99, 40) / cells:
        state = _front_state(radii, front, crystals)
        above = face_melt_fractions(*state)[0][1][k]
        over.append(np.array([state[0][k + 1], above]) - (1.0 - crystals))
    smooth = np.diff(0.2 * radii + 0.2 * radii**2 + 0.1 * radii**3) * cells
    line = _boundaries(radii, lambda r: 3000.0 - 100.0 * r)
    entropy = 2600.0 - 100.0 * middle + GAP * smooth
    faces, _ = face_melt_fractions(smooth, entropy, line, radii)
    exact = (0.2 + 0.4 * radii + 0.3 * radii**2)[2:-2]
    means = np.abs(smooth[1:-2] - exact).max()
    return np.array(
        [*np.abs(np.array(over)).max(axis=0), means]
        + [np.abs(x[1:-1] - exact).max() for x in faces]
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_error_at_a_face_falls_with_the_square_of_the_cell_size():
    """From 160 to 640 cells, with a curved liquidus and a melt fraction that changes in the bed,
    the error of the cell means falls at order 1 in a smooth mush and stays as large as the
    crystals can be above a front. That of the profile inside the cells falls at order 2."""
    coarse, fine = _errors(160), _errors(640)
    order = np.log2(coarse / fine) / 2.0
    assert order[2] == pytest.approx(1.0, abs=0.1)
    assert np.all(order[[1, 3, 4]] > 1.8), order
    assert np.all(15.0 * coarse[[1, 3, 4]] < coarse[[0, 2, 2]])


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('crystals', [0.01, 0.03, 0.05])
def test_the_height_of_the_front_allows_for_crystals_in_the_melt(crystals):
    """Crystals in the melt also add to the mean of the front cell, and they are no bed. With 1 to
    5 % of them the melt fraction at the front stays 50 times closer than the cell means, and both
    sides place the front to the square of the ratio ``q`` of the crystals in melt and bed."""
    means, profile = _errors(160, crystals)[:2]
    assert means > 1.4 * (_liquidus(0.5) - _liquidus(0.5 + 1.0 / 160)) / GAP
    assert 50.0 * profile < means
    radii, q = np.linspace(0.0, 1.0, 161), crystals / 0.5
    for share in (0.1, 0.5, 0.9):
        front = radii[80] + share / 160
        bed, layer = face_melt_fractions(*_front_state(radii, front, crystals))[1]
        assert (bed[79], layer[80]) == pytest.approx((80.0 + share,) * 2, abs=2.0 * q**2 + 0.02)


@pytest.mark.unit
@pytest.mark.physics_invariant
@given(
    melt=arrays(float, 6, elements=fraction),
    size=arrays(float, 6, elements=st.floats(0.1, 1.0)),
    cell=st.integers(1, 4),
    gain=fraction,
)
@example(melt=np.array([0, 0.981, 0.995, 1, 1, 1]), size=np.ones(6), cell=1, gain=0.368)
def test_a_cell_that_melts_loses_melt_at_a_face_only_on_the_ramp(melt, size, cell, gain):
    """With this liquidus, which falls outwards at an almost constant slope, more heat in a cell
    never lowers the melt fraction that its 2 faces take from it, for any cell sizes, as long as
    the weight of the front does not change. A cell with 1 to 2 % crystals also
    changes the weight for the front above it, which moves by less than 1 cell. So its upper face
    can lose melt, up to the fall of the liquidus over the next cell."""
    radii = np.append(0.0, 0.06 * np.cumsum(size) / size.sum())
    middle = 0.5 * (radii[1:] + radii[:-1])
    before, after = np.array([1.0, 1.0 - gain]) * (1.0 - melt[cell])  # crystal fractions
    ramp = before > CLEAR and after < 2.0 * CLEAR
    fall = -np.diff(_liquidus(radii))[cell + 1] / GAP
    value = []
    for x in (melt[cell], melt[cell] + gain * (1.0 - melt[cell])):
        melt[cell] = x
        entropy = _liquidus(middle) - GAP * (1.0 - melt)
        (below, above), _ = face_melt_fractions(melt, entropy, _boundaries(radii), radii)
        value.append((below[cell], above[cell - 1]))
    loss = np.subtract(*value)
    assert loss[1] <= 1e-12
    assert loss[0] <= (fall if ramp else 0.0) + 1e-12


@pytest.mark.unit
@pytest.mark.physics_invariant
@given(
    melt=arrays(float, 6, elements=fraction),
    size=arrays(float, 6, elements=st.floats(0.1, 10.0)),
)
@example(melt=np.array([0.8, 0.8, 0.82, 0.99, 0.99, 1.0]), size=np.array([1.0, 1, 10, 1, 1, 1]))
def test_no_cell_leaves_the_range_of_its_neighbours(melt, size):
    """With this flux alone, the same phase boundaries at every height and cells of any sizes, a
    small step in time keeps the melt fraction of each inner cell between the smallest and the
    largest one of the cell and its 2 neighbours, so no wiggle grows. The slope in a cell must not
    pass the value of the next cell."""
    radii = np.append(0.0, np.cumsum(size))
    entropy = 3000.0 - GAP * (1.0 - melt)
    level = _boundaries(radii, lambda r: 0.0 * r + 3000.0)
    faces, places = face_melt_fractions(melt, entropy, level, radii)
    flux = face_flux(lambda x, _=None: x * (1.0 - x), *faces, np.full(5, 0.5), *places)
    later = melt[1:-1] - 0.2 * size.min() * np.diff(flux) / size[1:-1]
    near = np.stack([melt[:-2], melt[1:-1], melt[2:]])
    assert np.all(later >= near.min(axis=0) - 1e-12)
    assert np.all(later <= near.max(axis=0) + 1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('crystals', [0.0, 5e-4, 2e-3, 0.015, 0.02, 0.3])
@given(size=arrays(float, 6, elements=st.floats(0.1, 10.0)), gap=st.sampled_from([0.5, GAP]))
def test_a_column_without_a_front_keeps_the_values_of_its_faces(crystals, size, gap):
    """Where every cell holds the same few crystals there is no front, also in a melt that is
    almost clear: both sides of a face get this melt fraction, at the face. A clear melt whose
    entropy is above the liquidus at every height gives no crystals to any face. The highest cell
    has no slope, so its value is left out."""
    radii = np.append(0.0, np.cumsum(size))
    liquidus = 3000.0 - 5.0 * radii
    entropy = 0.5 * (liquidus[1:] + liquidus[:-1]) - gap * crystals + (crystals == 0.0)
    line = _boundaries(radii, lambda r: 3000.0 - 5.0 * r, gap)
    melt = np.full(6, 1.0 - crystals)
    (below, above), places = face_melt_fractions(melt, entropy, line, radii)
    np.testing.assert_allclose(below, 1.0 - crystals, rtol=0, atol=1e-9)
    np.testing.assert_allclose(above[:-1], 1.0 - crystals, rtol=0, atol=1e-9)
    if crystals:
        np.testing.assert_allclose(places, [np.arange(1.0, 6.0)] * 2, rtol=0, atol=1e-9)
    else:
        assert np.all(above[:-1] == 1.0) and np.all(below == 1.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_dilute_crystals_damp_a_three_cell_disturbance():
    """Crystals sink in a layer with 0.12 % crystals and a liquidus that rises by 1 J/kg/K
    per cell. For the quadratic flux, the cell means damp a wave of period 3. With the full
    weight of the front the same wave grows at this moment."""
    radii = np.arange(10.0)
    wave = np.tile([1.0, 0.0, -1.0], 3)
    amplitude = 1e-7
    crystals = 0.0012 + amplitude * wave
    melt = 1.0 - crystals
    line = _boundaries(radii, lambda r: 3000.0 + r)
    entropy = line(radii[:-1] + 0.5)[1] - GAP * crystals
    peak = np.full(8, 0.5)

    def growth(flux):
        """Project the influx from above minus the loss below onto the middle period."""
        return wave[3:6] @ np.diff(flux)[2:5] / (2 * amplitude)

    means = face_flux(_quadratic, melt[:-1], melt[1:], peak)
    faces, places = face_melt_fractions(melt, entropy, line, radii)
    profile = face_flux(_quadratic, *faces, peak, *places)
    assert growth(means) == pytest.approx(-1.5 * (1 - 2 * 0.0012), abs=1e-6)
    assert growth(profile) < 0.0


def _pattern_after_sinking(crystals, rise, period):
    """Range (largest minus smallest crystal fraction) of a pattern in a periodic layer of 48 cells,
    relative to the start, after a crystal in clear melt sank through 60 cells. The pattern is a
    wave of ``period`` cells, or noise, and starts at 0.1 % of ``crystals``. The liquidus rises by
    the share ``rise`` of the melting interval per cell. The time unit is 1 cell of sinking."""
    cells, pad = 48, 4
    radii = np.arange(cells + 2.0 * pad + 1.0)
    line = _boundaries(radii, lambda r: 3000.0 + rise * GAP * r)
    liquidus, peak = line(radii[:-1] + 0.5)[1], np.full(radii.size - 2, 0.5)
    if period:
        pattern = np.cos(2.0 * np.pi * np.arange(cells) / period)
    else:
        pattern = np.random.default_rng(0).uniform(-1.0, 1.0, cells)

    def rate(_, layer):
        solid = np.pad(layer, pad, mode='wrap')
        faces, places = face_melt_fractions(1.0 - solid, liquidus - GAP * solid, line, radii)
        flux = face_flux(_quadratic, *faces, peak, *places)
        return np.diff(flux)[pad - 1 : pad - 1 + cells]

    start = crystals * (1.0 + 1e-3 * pattern)
    run = solve_ivp(rate, (0.0, 60.0), start, max_step=0.25, rtol=1e-7, atol=1e-11)
    assert run.success
    return np.ptp(run.y[:, -1]) / np.ptp(start)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rise', [0.02, -0.003, -0.03])
def test_a_pattern_in_a_layer_with_few_crystals_fades(rise):
    """Up to 1 % crystals the front is not used, and each pattern fades on a rising and on a
    falling liquidus. With the full weight from 0.1 % crystals on, the noise grows more than 500 times at
    0.2 % crystals for each of these slopes."""
    for period in (None, 3, 12, 24):
        assert _pattern_after_sinking(0.002, rise, period) < 0.97


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('crystals', [0.0125, 0.019, 0.03, 0.1])
def test_a_front_on_a_rising_liquidus_damps_a_pattern(crystals):
    """Where the liquidus rises outwards by up to 2 % of the melting interval per cell, noise and
    waves of 3 or more cells fade. Without the front, 0.95 of a wave of 24 cells is left. In a mantle of 160 cells with 1,427 GPa at its base the
    liquidus rises by at most 0.7 % of the melting interval per cell."""
    for rise in (0.007, 0.02):
        for period in (None, 3, 12, 24):
            assert _pattern_after_sinking(crystals, rise, period) < 0.8


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'crystals, rise, period, least, most',
    [
        (0.019, -0.003, 12, 1.5, 6.0),
        (0.019, -0.0075, 12, 5.0, 20.0),
        (0.1, -0.03, 12, 2.5, 10.0),
        (0.019, 0.07, None, 1.5, 6.0),
    ],
)
def test_a_pattern_grows_on_a_falling_and_on_a_very_steep_liquidus(
    crystals, rise, period, least, most
):
    """The limit of the front rule: a wave of 12 cells grows where the liquidus falls outwards. At
    1.9 % crystals a fall by 0.3 % of the melting interval per cell is enough, a layer with 10 %
    crystals needs a steeper fall. Noise also grows on a rise of 7 % per cell."""
    assert least < _pattern_after_sinking(crystals, rise, period) < most


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_a_bed_that_fills_one_percent_of_a_cell_still_sets_the_front():
    """The upper cell is clear but the melt at the bed holds 0.1 % crystals. The profile
    must reduce the error of the cell mean by a factor of at least 15."""
    radii = np.linspace(0.0, 1.0, 161)
    front = radii[80] + 0.01 / 160
    state = _front_state(radii, front, 0.001)
    (_, above), _ = face_melt_fractions(*state)
    assert state[0][81] == pytest.approx(1.0)
    assert 15 * abs(above[80] - 0.999) < abs(state[0][81] - 0.999)


def _half_cell(c, xp):
    """Return the two evaluation heights in cell widths."""
    radii = xp.arange(6.0)
    melt = 1.0 - c * xp.array([1.0, 1.0, 0.5, 0.0, 0.0])
    entropy = 2990.0 - GAP * (1.0 - melt)
    _, (lower, upper) = face_melt_fractions(
        melt, entropy, lambda p: (2600.0 - p, 3000.0 - p), radii, xp=xp
    )
    return xp.stack([lower[1], upper[2]])


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'crystals, weight',
    [(0.01, 0.0), (0.0125, 0.15625), (0.015, 0.5), (0.0175, 0.84375), (0.02, 1.0)],
)
def test_a_front_over_almost_clear_melt_loses_its_weight(crystals, weight):
    """These 5 cases specify the cubic and its limits. The wave and front tests check the physics.
    A half-filled cell moves each evaluation point by half the weight in cell widths."""
    below, above = _half_cell(crystals, np)
    assert below == pytest.approx(2.0 + 0.5 * weight, abs=1e-9)
    assert above == pytest.approx(3.0 - 0.5 * weight, abs=1e-9)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_front_and_the_flux_change_smoothly_at_both_ends_of_the_cubic():
    """For a half-filled cell the displacements are opposite. Their derivatives with
    respect to the crystal fraction of the bed are 3 u (1 - u) / 0.01, zero at both ends. So the
    slope of the flux is the same on both sides of 1 % and of 2 %, in both modes of JAX."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    jax.config.update('jax_enable_x64', True)
    derivative = jax.jacfwd(lambda c: _half_cell(c, jnp))
    for c, rate in [(0.01, 0.0), (0.0125, 56.25), (0.015, 75.0), (0.02, 0.0)]:
        np.testing.assert_allclose(_half_cell(c, jnp), _half_cell(c, np), rtol=0, atol=1e-12)
        np.testing.assert_allclose(derivative(c), [rate, -rate], rtol=0, atol=1e-10)

    def flux(c):
        """Flux at the 4 faces when only the crystals ``c`` of the second cell change."""
        solid = jnp.array([0.5, 0.0, 0.005, 0.0, 0.0]).at[1].set(c)
        faces, places = face_melt_fractions(
            1.0 - solid,
            2995.0 - 10.0 * jnp.arange(5.0) - GAP * solid,
            lambda p: (2600.0 - 10.0 * p, 3000.0 - 10.0 * p),
            jnp.arange(6.0),
            xp=jnp,
        )
        peak = jnp.full(4, 0.5)
        return face_flux(_quadratic, *faces, peak, *places, xp=jnp)

    for slope in (jax.jacfwd(flux), jax.jacrev(flux)):
        for end in (0.01, 0.02):
            inside, outside = slope(end - 1e-7), slope(end + 1e-7)
            np.testing.assert_allclose(inside, outside, rtol=0, atol=1e-3)


FRONTS = np.linspace(0.3, 0.5, 161)  # heights at which the moving front is compared


def _freezing_column(cells, subcell):
    """Entropy error [J/kg/K] of the clear melt of a closed column of ``cells`` equal cells while
    it loses heat at its top at the rate 1 and the front rises through ``FRONTS``. Crystals settle
    onto a bed that locks at ``BED``, so the heat balance gives the exact height of the front, and
    the melt lies on the liquidus there, less the few crystals that carry the heat of the bed.
    Also the largest entropy error [J/kg/K] in the bed at the end, 1 cell or more below the front."""
    radii = np.linspace(0.0, 1.0, cells + 1)
    zero = _liquidus(1.0)  # entropies count from here: the solver takes its tolerance from them
    mean = _mean_liquidus(radii) - zero
    boundaries = _boundaries(radii, lambda r: _liquidus(r) - zero)
    peak = np.full(cells - 1, 0.5 * (1.0 + BED))

    def law(x, place=None):
        return 100.0 * (1.0 - x) * np.maximum(x - BED, 0.0)

    # part of the heat loss comes from the melt that cools; settling crystals carry the rest
    latent = (1.0 - BED) * GAP
    settled = latent / (latent + (1.0 - FRONTS) * (300.0 + 200.0 * FRONTS))
    crystals = 0.5 * (1.0 - BED - np.sqrt((1.0 - BED) ** 2 - 0.04 * settled / GAP))
    exact = _liquidus(FRONTS) - zero - crystals * GAP

    def rate(_, entropy):
        melt = np.clip(1.0 + (entropy - mean) / GAP, 0.0, 1.0)
        faces, places = (melt[:-1], melt[1:]), ()
        if subcell:
            faces, places = face_melt_fractions(melt, entropy, boundaries, radii)
        mixing = 1e4 * np.maximum(-np.diff(entropy), 0.0) * (melt[:-1] > 0.98)
        upward = face_flux(law, *faces, peak, *places) * GAP + mixing
        return -np.diff(upward, prepend=0.0, append=1.0) * cells

    begin = np.where(radii[1:] < FRONTS[0] + 1e-9, mean - latent, exact[0])
    bed = 3000.0 * FRONTS - 150.0 * FRONTS**2 - 100.0 / 3.0 * FRONTS**3
    heat = bed - (zero + latent) * FRONTS + (1.0 - FRONTS) * exact
    times = heat[0] - heat
    options = dict(
        rtol=1e-6, atol=1e-5, jac_sparsity=np.abs(np.subtract.outer(*[range(cells)] * 2)) < 3
    )
    end = solve_ivp(rate, times[[0, -1]], begin, 'BDF', t_eval=times, **options)
    np.testing.assert_allclose(end.y.mean(axis=0), begin.mean() - times, rtol=0, atol=1e-7)
    bed = radii[1:] < FRONTS[-1] - 1.0 / cells
    return end.y[-1] - exact, np.abs(end.y[:, -1] - mean + latent)[bed].max()


@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_freezing_column_converges_to_its_exact_solution(validation_plot, stored_marks):
    """While the front crosses a fifth of a closed column, the clear melt must stay on the liquidus
    at the front; the heat balance gives the exact height of the front. From 20 to 80 cells the
    mean error falls at order 1 with the cell means, which leave the melt too cold by a little
    less than half of the liquidus drop over 1 cell. With the profile inside the cells it falls at
    order 2 and is over 30 times smaller. The bed here is locked: its entropy falls upward, and
    its melt fraction stays within 0.04 over the number of cells."""
    grids = np.array([10, 20, 40, 80])
    pairs = {on: [_freezing_column(n, on) for n in grids] for on in (False, True)}
    runs = {on: [error for error, _ in run] for on, run in pairs.items()}
    beds = np.array([[bed for _, bed in run] for run in pairs.values()])
    assert np.all(beds < 0.04 * GAP / grids), beds
    errors = {on: np.array([np.abs(e[1:]).mean() for e in run]) for on, run in runs.items()}
    order = {on: np.log2(e[1] / e[3]) / 2.0 for on, e in errors.items()}
    assert order[False] == pytest.approx(1.0, abs=0.05), order
    assert order[True] == pytest.approx(2.0, abs=0.25), order
    drop = np.ptp(_liquidus(FRONTS)) / 0.2 / grids  # over 1 cell
    assert np.all(np.abs(errors[False] / drop - 0.45) < 0.03), errors
    assert np.all(errors[True][1:] < errors[False][1:] / 30.0), errors
    assert max(e.max() for e in runs[False]) <= 0.0

    lines = {'cell means': False, 'profile inside the cells': True}
    data = {name: [runs[on][1], errors[on]] for name, on in lines.items()}
    marks = stored_marks('separation_freezing_column', data)

    def figure():
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 4.8), layout='constrained')
        for name, mark in zip(lines, 'os', strict=True):
            error, mean = marks[name]
            left.plot(FRONTS, error, label=name)
            right.loglog(grids, mean, f'{mark}-')
        ink = dict(color=plt.rcParams['text.color'], lw=1.0, alpha=0.7)
        left.axhline(0.0, ls=':', **ink)
        for n, style in ((1, '--'), (2, '-.')):  # 1.8 times above the errors to stay visible
            line = 1.8 * marks[list(lines)[n - 1]][1][0] * (10 / grids) ** n
            right.loglog(grids, line, style, label=f'order {n}', **ink)
        left.set(xlabel='height of the front', ylabel=r'error [J kg$^{-1}$ K$^{-1}$]')
        right.set(xlabel='number of cells', ylabel=r'mean error [J kg$^{-1}$ K$^{-1}$]')
        left.set(title='20 cells', yticks=[-15, -10, -5, 0])
        right.set(ylim=(5e-3, 50.0), yticks=[0.01, 0.1, 1.0, 10.0])
        right.set_xticks(grids, [str(n) for n in grids])
        right.minorticks_off()
        fig.legend(loc='outside lower center', ncol=2)
        return fig

    validation_plot(figure, 'separation_freezing_column')
    assert_figure_legend_below(figure())


@pytest.mark.unit
@pytest.mark.physics_invariant
@given(
    melt=arrays(
        float, 6, elements=st.sampled_from([0.0, 1e-4, 0.3, 0.6, 0.98, 1.0]) | fraction
    ),
    size=arrays(float, 6, elements=st.floats(0.1, 10.0)),
    excess=arrays(float, 6, elements=st.floats(0.0, 1.0)),
)
def test_no_face_takes_a_phase_that_is_not_there(melt, size, excess):
    """For any melt fractions and cell sizes the values stay between 0 and the larger mean, and
    below a face not under the smaller one. A solid cell gives no melt. Clear melt gives no
    crystals once its entropy is that of the liquidus at the bottom of the cell below and the
    entropy does not rise in it. Then no face carries a phase that is not there, for light and
    for dense melt."""
    radii = np.append(0.0, np.cumsum(size))
    liquidus = 3000.0 - 5.0 * radii
    entropy = 0.5 * (liquidus[1:] + liquidus[:-1]) - GAP * (1.0 - melt)
    clear = np.flatnonzero(melt[1:] == 1.0) + 1
    entropy[clear] = liquidus[clear - 1] + excess[clear]
    line = _boundaries(radii, lambda r: 3000.0 - 5.0 * r)
    (below, above), places = face_melt_fractions(melt, entropy, line, radii)
    low, high = np.minimum(melt[:-1], melt[1:]), np.maximum(melt[:-1], melt[1:])
    assert np.all((below >= low) & (below <= high) & (above >= 0.0) & (above <= high))
    assert np.all(below[melt[:-1] == 0.0] == 0.0) and np.all(above[melt[1:] == 0.0] == 0.0)
    mixed = clear[entropy[clear] >= np.append(entropy, 0.0)[clear + 1]]
    assert np.all(above[mixed - 1] == 1.0)
    for sign in (1.0, -1.0):

        def law(x, place=1.0, sign=sign):
            return sign * place * x * (1.0 - x)

        flux = face_flux(law, below, above, np.full(5, 0.5), *places)
        check_no_missing_phase(np.pad(flux, 1), below, above)


def _front_solver(rheology=False, melt_viscosity='constant', drag='mixture', **energy):
    """The table solver with a slope in its bed, a front in cell 9 of 19 and clear melt that holds
    0.2 % crystals at the height of the front; and the entropies of the cells. That of the melt
    falls slightly upward, as in convection, because the limited slope has a kink at a fall of 0."""
    s = _solver(mixing=False)
    for key, value in ({'separation_subcell': True} | energy).items():
        setattr(s.parameters.energy, key, value)
    s.parameters.energy.gravitational_separation = True
    s.parameters.phase_mixed.separation_viscosity = drag
    s.parameters.phase_mixed.melt_viscosity = melt_viscosity
    s.parameters.phase_solid.rheology = SolidRheologyParams(enabled=rheology)
    s.initialize()
    g = np.where(np.arange(s._n_stag) < 9, np.linspace(0.45, 0.7, s._n_stag), 1.0)
    g[9] = 0.8
    entropy = _profile(s, g)
    s.dSdt(0.0, entropy)
    front = np.interp(0.2 / (1.0 - g[8]), [0.0, 1.0], s.state._S_liq_basic[9:11])
    entropy[10:] = front - 0.002 * s.state._dS_phase_basic[9] - 0.1 * np.arange(s._n_stag - 10)
    return s, entropy


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
@pytest.mark.parametrize(
    'melt_viscosity, drag', [('constant', 'mixture'), ('mgsio3', 'mixture'), ('mgsio3', 'melt')]
)
def test_both_paths_take_the_same_flux_and_its_exact_slopes(melt_viscosity, drag, rheology):
    """The numpy and the JAX flux agree to 1e-10 of the largest one, with crystals that leave the
    clear melt over the front. The slopes of the JAX flux are those of the numpy flux by finite
    differences, and a face reads only the 2 cells on each side of it."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s, entropy = _front_solver(rheology, melt_viscosity, drag)

    def separation_flux(y):
        s.dSdt(0.0, y)
        return s.state.jgrav_heat.copy()

    args = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters)
    args = *args, MeshArrays.from_numpy_mesh(s.evaluator.mesh), np.zeros(s._n_stag)
    on_jax = jax.jit(lambda y: compute_fluxes(y, 0.0, *args).jgrav_heat)
    flux = separation_flux(entropy)
    size = np.abs(flux).max()
    np.testing.assert_allclose(on_jax(entropy), flux, rtol=0, atol=1e-10 * size)
    assert s.state.phase_staggered.melt_fraction()[10] == 1.0 and flux[10] > 1e-4 * size
    slopes = np.asarray(jax.jit(jax.jacrev(on_jax))(entropy))
    steps = 1e-3 * np.eye(entropy.size)
    central = [
        (separation_flux(entropy + d) - separation_flux(entropy - d)) / 2e-3 for d in steps
    ]
    np.testing.assert_allclose(slopes, np.transpose(central), atol=1e-4 * np.abs(slopes).max())
    face, cell = np.nonzero(slopes)
    assert np.all((cell >= face - 2) & (cell <= face + 1))
    assert np.any(cell == face - 2)


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('melt_viscosity', ['constant', 'mgsio3'])
def test_the_law_at_another_place_is_that_of_the_pressure_there(melt_viscosity):
    """Half a cell from a face both paths take density, viscosity and phase boundaries at 1
    pressure: the law equals that of a mesh with its faces at this pressure, to 1e-10 of the
    largest flux at the same melt fraction."""
    pytest.importorskip('jax')
    import equinox as eqx

    from aragog.jax.phase import MeshArrays, PhaseParams, separation_law

    s, entropy = _front_solver(melt_viscosity=melt_viscosity)
    s.dSdt(0.0, entropy)
    params, mesh = PhaseParams.from_parameters(s.parameters), s.evaluator.mesh
    mesh = MeshArrays.from_numpy_mesh(mesh)
    faces = np.arange(1, mesh.P_basic.size - 1)
    x = np.repeat([[0.3], [0.6], [0.9]], faces.size, axis=1)
    for shift in (-0.5, 0.5):
        place = np.broadcast_to(faces + shift, x.shape)
        pressure = np.interp(faces + shift, np.arange(mesh.P_basic.size), mesh.P_basic)
        moved = eqx.tree_at(lambda m: m.P_basic, mesh, mesh.P_basic.at[1:-1].set(pressure))
        exact = np.asarray(separation_law(entropy_eos_jax(), params, moved)(x))
        limit = 1e-10 * np.abs(exact).max(axis=1, keepdims=True)
        for law in (separation_law(entropy_eos_jax(), params, mesh), s.state.separation_law()):
            assert np.all(np.abs(law(x, place) - exact) <= limit)


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_the_melt_drag_takes_the_viscosity_of_the_place():
    """With the drag of the melt the flux goes with 1 / viscosity. So the law for liquid MgSiO3 over
    that of the constant viscosity is their inverse ratio, at the temperature and the pressure half
    a cell from the face. The viscosity at the face differs by more than 5 % somewhere."""
    pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, separation_law
    from aragog.rheology_melt import log10_melt_viscosity

    laws, nodes = {}, None
    for name in ('constant', 'mgsio3'):
        s, entropy = _front_solver(melt_viscosity=name, drag='melt')
        s.dSdt(0.0, entropy)
        nodes, params = s.evaluator.mesh, PhaseParams.from_parameters(s.parameters)
        nodes = MeshArrays.from_numpy_mesh(nodes)
        laws[name] = s.state.separation_law(), separation_law(entropy_eos_jax(), params, nodes)
    faces, eos = np.arange(1, nodes.P_basic.size - 1), s.entropy_eos
    x = np.repeat([[0.3], [0.6], [0.9]], faces.size, axis=1)

    def viscosity(place):
        P = np.broadcast_to(
            np.interp(place, np.arange(nodes.P_basic.size), nodes.P_basic), x.shape
        )
        solidus, liquidus = eos.solidus_entropy(P), eos.liquidus_entropy(P)
        T = eos.temperature(P, solidus + x * (liquidus - solidus))
        return 10.0 ** log10_melt_viscosity(T, P)

    constant = s.parameters.phase_liquid.viscosity
    for shift in (-0.5, 0.5):
        place = np.broadcast_to(faces + shift, x.shape)
        for old, new in zip(laws['constant'], laws['mgsio3'], strict=True):
            ratio = np.asarray(new(x, place)) / np.asarray(old(x, place))
            np.testing.assert_allclose(ratio, constant / viscosity(place), rtol=1e-6)
        assert np.abs(viscosity(faces) / viscosity(place) - 1.0).max() > 0.05


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_the_melt_over_a_front_keeps_its_entropy():
    """The melt fraction above a front and the phase boundaries of the tables at the pressure of
    the front give back the entropy of the mixed melt to round-off. Boundaries that are linear
    between the nodes of these 19 cells would change it, because the tables are curved."""
    s, entropy = _front_solver()
    entropy[10:] = entropy[10]
    s.dSdt(0.0, entropy)
    melt, above = (
        np.ravel(s.state.phase_staggered.melt_fraction()),
        s.state._phi_sep_faces[1][9],
    )
    pressure = np.ravel(s.state.phase_basic.pressure)
    front = 9.0 + (1.0 - melt[9]) / (1.0 - melt[8])
    assert 9.1 < front < 9.9 and 0.0 < 1.0 - above < 0.1
    eos, at = s.state.phase_basic._eos, np.interp(front, np.arange(pressure.size), pressure)
    solidus, liquidus = (
        float(np.ravel(f(np.array([at])))[0])
        for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    assert solidus + above * (liquidus - solidus) == pytest.approx(entropy[10], abs=1e-8)
    line = np.interp(front, np.arange(pressure.size), s.state._S_liq_basic)
    assert abs(line - liquidus) > 0.5


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_no_flux_goes_against_gravity_next_to_a_neutral_pressure():
    """In the tables the melt is lighter than the crystals below 3.6 GPa from the surface and
    denser above that depth. A front between the 2 pressures gives a flux of the sign at the face
    or none, so the check of an output state accepts it."""
    s = _solver(mixing=False, n_nodes=41)
    s.parameters.energy.gravitational_separation = True
    s.parameters.energy.separation_subcell = True
    s.parameters.phase_mixed.separation_viscosity = 'mixture'
    s.initialize()
    entropy = _profile(s, np.append(np.full(38, 0.5), [0.85, 0.88]))
    s.dSdt(0.0, entropy)
    eos, pressure = s.state.phase_basic._eos, np.ravel(s.state.phase_basic.pressure)
    solid, liquid = (
        eos._lookup_at_phase_boundary('density', pressure, phase) for phase in ('solid', 'melt')
    )
    contrast, flux = (solid - liquid)[1:-1], s.state.jgrav_heat[1:-1]
    assert contrast.min() < 0.0 < contrast.max()
    assert np.all(flux * contrast >= 0.0) and np.any(flux > 0.0)


@pytest.mark.unit
def test_a_jax_factory_with_other_face_values_is_refused():
    """The 2 paths must take the same melt fractions, so the solver refuses a factory whose
    parameters carry the other value of the setting, and keeps the factory it had."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    solver = EntropySolver.__new__(EntropySolver)
    energy = SimpleNamespace(
        convective_threshold=PhaseParams().convective_threshold,
        mlt_switch_width=PhaseParams().mlt_switch_width,
        separation_subcell=True,
        separation_heat='phase',
        separation_follows_temperature=False,
    )
    walls = SimpleNamespace(inner_boundary_condition=1)
    mush = SimpleNamespace(melt_viscosity='constant', mush_buoyancy='mean')
    solver.parameters = SimpleNamespace(
        energy=energy, boundary_conditions=walls, phase_mixed=mush
    )
    solver._check_jax_factory_width(PhaseParams(separation_subcell=True))
    with pytest.raises(ValueError, match=r'separation_subcell \(False\) does not match'):
        solver._check_jax_factory_width(PhaseParams())
    solver.state, solver._inner_bc_kind = (
        SimpleNamespace(
            _mlt_switch_width=energy.mlt_switch_width,
            _convective_threshold=energy.convective_threshold,
            _cmb_from_node_1=False,
            _separation_subcell=False,
            _separation_heat='phase',
            _separation_follows_temperature=False,
            phase_basic=SimpleNamespace(_melt_viscosity='constant', _mush_buoyancy='mean'),
        ),
        1,
    )
    solver._check_jax_factory_width(PhaseParams())
    with pytest.raises(ValueError, match=r'separation_subcell \(True\) does not match'):
        solver._check_jax_factory_width(PhaseParams(separation_subcell=True))


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_the_heat_and_the_melt_stay_in_the_column():
    """With this flux alone, the sum of m T dS/dt over the cells is the heat through the walls,
    and the heat that the faces move sums to 0, to round-off of the largest term. The check of an
    output state takes the melt fractions at the faces, so it accepts the crystals that the clear
    cell over the front gives away; the cell means would refuse them."""
    s, entropy = _front_solver(conduction=False, convection=False)
    rate = np.ravel(s.dSdt(0.0, entropy)) / SECS_PER_YEAR
    check_no_missing_phase(s.state.jgrav_heat, *s.state._phi_sep_faces)
    melt = np.ravel(s.state.phase_staggered.melt_fraction())
    with pytest.raises(RuntimeError, match='basic node 10 .* 1 above'):
        check_no_missing_phase(s.state.jgrav_heat, melt[:-1], melt[1:])
    heat = rate * np.ravel(s.state.capacitance_staggered()) * s._volume_flat
    area = 4.0 * np.pi * s._r_basic_flat**2
    walls = np.ravel(s.state.heat_flux) * area
    assert heat.sum() == pytest.approx(walls[0] - walls[-1], abs=1e-12 * np.abs(heat).max())
    moved = np.diff(s.state.jgrav_heat * area)
    assert abs(moved.sum()) <= 1e-12 * np.abs(moved).max() and np.abs(moved).max() > 0.0


@pytest.mark.smoke
@needs_eos
def test_without_the_setting_the_faces_take_the_cell_means():
    """The default takes the melt fractions of the 2 cells on both paths, bit for bit on the
    numpy path, and the setting changes the flux of both."""
    pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    on, entropy = _front_solver()
    off, _ = _front_solver(separation_subcell=type(on.parameters.energy).separation_subcell)
    for params in (PhaseParams(), PhaseParams.from_parameters(off.parameters)):
        assert params.separation_subcell is False
    assert PhaseParams.from_parameters(on.parameters).separation_subcell
    for s in (on, off):
        s.dSdt(0.0, entropy)
    melt = np.ravel(off.state.phase_staggered.melt_fraction())
    np.testing.assert_array_equal(off.state._phi_sep_faces, (melt[:-1], melt[1:]))
    size = np.abs(off.state.jgrav_heat).max()
    assert np.abs(on.state.jgrav_heat - off.state.jgrav_heat).max() > 1e-3 * size
    for s in (on, off):
        args = (
            PhaseParams.from_parameters(s.parameters),
            MeshArrays.from_numpy_mesh(s.evaluator.mesh),
        )
        flux = compute_fluxes(entropy, 0.0, entropy_eos_jax(), *args, 0.0 * entropy).jgrav_heat
        np.testing.assert_allclose(flux, s.state.jgrav_heat, rtol=0, atol=1e-10 * size)


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
def test_the_interval_heat_multiplies_the_mass_flux_at_the_front(rheology):
    """With ``separation_heat = 'interval'`` a face carries the mass flux for the melt fractions
    at the front times the heat of the whole interval at its own pressure, to 1e-12. The JAX path
    gives the same heat flux to 1e-10 of the largest one."""
    pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s, entropy = _front_solver(rheology, separation_heat='interval')
    s.dSdt(0.0, entropy)
    law = s.state.separation_law(s.state._eta_eff_basic[1:-1] if rheology else None)
    faces, places = face_melt_fractions(
        np.ravel(s.state.phase_staggered.melt_fraction()),
        entropy,
        lambda place: s.state._phase_boundaries_at(place)[1:],
        s._r_basic_flat,
    )
    mass = face_flux(law, *faces, peak_melt_fraction(law, entropy.size - 1), *places)
    latent = np.ravel(s.state.phase_basic.latent_heat())[1:-1]
    heat = s.state.jgrav_heat[1:-1]
    assert heat[9] != 0.0
    np.testing.assert_allclose(heat, mass * latent, rtol=1e-12, atol=0)
    args = (
        PhaseParams.from_parameters(s.parameters),
        MeshArrays.from_numpy_mesh(s.evaluator.mesh),
    )
    fluxes = compute_fluxes(entropy, 0.0, entropy_eos_jax(), *args, 0.0 * entropy)
    on_jax = fluxes.jgrav_heat[1:-1]
    np.testing.assert_allclose(on_jax, heat, rtol=0, atol=1e-10 * np.abs(heat).max())


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_the_heat_belongs_to_the_melt_fraction_at_the_front():
    """The crystals that leave the clear melt carry the heat at the melt fraction at the height of
    the front, not at a cell mean: on the face over the front the heat flux over the mass flux
    gives that melt fraction back to 1e-9. Both paths give the same heat flux to 1e-10 of the
    largest one."""
    pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s, entropy = _front_solver(conduction=False, convection=False)
    s.dSdt(0.0, entropy)
    cells, law = np.ravel(s.state.phase_staggered.melt_fraction()), s.state.separation_law()
    boundaries = s.state._phase_boundaries_at
    faces, places = face_melt_fractions(
        cells, entropy, lambda place: boundaries(place)[1:], s._r_basic_flat
    )
    mass = face_flux(law, *faces, peak_melt_fraction(law, cells.size - 1), *places)
    heat = s.state.jgrav_heat[1:-1]
    pressure = np.ravel(s.state.phase_basic.pressure)[1:-1]
    first, last = heat_of_moving_melt(s.state.phase_basic._eos, pressure, 'phase')
    moves = mass != 0.0
    melt = np.full(mass.size, np.nan)
    melt[moves] = ((heat[moves] / mass[moves] - first[moves]) / (last - first)[moves]).round(12)
    below, above = s.state._phi_sep_faces
    off = [np.abs(melt - x) for x in (below, above, s.state._separation_peak)]
    assert np.all(np.min(off, axis=0)[moves] < 1e-3)
    assert melt[9] == pytest.approx(above[9], abs=1e-9)
    assert np.abs(cells[9:11] - melt[9]).min() > 1e-3
    args = (
        PhaseParams.from_parameters(s.parameters),
        MeshArrays.from_numpy_mesh(s.evaluator.mesh),
    )
    fluxes = compute_fluxes(entropy, 0.0, entropy_eos_jax(), *args, 0.0 * entropy)
    on_jax = np.asarray(fluxes.heat_flux)[1:-1]
    np.testing.assert_allclose(on_jax, heat, rtol=0, atol=1e-10 * np.abs(heat).max())
