"""Melt fractions at the faces from the profile inside the cells (``energy.separation_subcell``):
the height of a freezing front in its cell, the slope in a mush, a front that moves through a
column, and the use of these values on the numpy and on the JAX path.

Modules under test: ``aragog.separation``, ``aragog.solver.entropy_state``, ``aragog.jax.phase``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from scipy.integrate import solve_ivp

from aragog.rheology import SolidRheologyParams
from aragog.separation import check_no_missing_phase, face_flux, face_melt_fractions
from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.conftest import assert_figure_legend_below, entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile, _solver

pytestmark = pytest.mark.timeout(240)

GAP, BED = 400.0, 0.5  # entropy of melting [J/kg/K], melt fraction of a settled bed
fraction = st.floats(0.0, 1.0)


def _liquidus(r):
    """Liquidus entropy [J/kg/K] at the height ``r`` of a column of height 1."""
    return 3000.0 - 300.0 * r - 100.0 * r**2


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
    lie between the cell means."""
    radii = np.array([0.0, 1.0, 1.7, 3.0, 3.5])
    liquidus = 3000.0 - 40.0 * radii
    front = radii[1] + share * (radii[2] - radii[1])
    layer = 3000.0 - 40.0 * front - crystals * GAP
    mush = layer - (1.0 - bed - crystals) * GAP
    lowest = bed - 40.0 * (front - 0.5) / GAP  # at the middle of the cell of the bed
    melt = np.array([lowest, share * lowest + 1.0 - share, 1.0, 1.0])
    (below, above), places = face_melt_fractions(
        melt, np.array([mush, mush, layer, layer]), liquidus - GAP, liquidus, radii
    )
    assert above[1] == pytest.approx(1.0 - crystals, abs=1e-12)
    assert below[0] == pytest.approx(min(bed, melt[1]), abs=1e-12)
    assert melt[1] - 1e-15 <= below[1] <= 1.0
    assert (places[0][0], places[1][1]) == pytest.approx((1.0 + share,) * 2, abs=1e-12)


def _front_state(radii, front, crystals):
    """Arguments of ``face_melt_fractions`` for a mush up to the height ``front`` under a melt of 1
    entropy that holds ``crystals`` there."""
    middle, liquidus = 0.5 * (radii[1:] + radii[:-1]), _liquidus(radii)
    share = np.clip((front - radii[:-1]) / np.diff(radii), 0.0, 1.0)
    mush = _mean_liquidus(radii) - GAP * (0.6 - 0.2 * middle)
    entropy = share * mush + (1.0 - share) * (_liquidus(front) - crystals * GAP)
    melt = np.clip(1.0 + (entropy - _liquidus(middle)) / GAP, 0.0, 1.0)
    return melt, entropy, liquidus - GAP, liquidus, radii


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
    nodes = 2600.0 - 100.0 * radii, 3000.0 - 100.0 * radii
    entropy = 2600.0 - 100.0 * middle + GAP * smooth
    faces, _ = face_melt_fractions(smooth, entropy, *nodes, radii)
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
@given(melt=arrays(float, 6, elements=fraction), cell=st.integers(1, 4), gain=fraction)
def test_a_cell_that_melts_never_gives_less_melt_or_more_crystals(melt, cell, gain):
    """More heat in a cell never lowers the melt fraction that its 2 faces take from it, so a
    disturbance of the melt next to a front does not feed itself."""
    radii = np.linspace(0.0, 0.06, 7)
    middle, nodes = 0.5 * (radii[1:] + radii[:-1]), (_liquidus(radii) - GAP, _liquidus(radii))
    value = []
    for x in (melt[cell], melt[cell] + gain * (1.0 - melt[cell])):
        melt[cell] = x
        entropy = _liquidus(middle) - GAP * (1.0 - melt)
        (below, above), _ = face_melt_fractions(melt, entropy, *nodes, radii)
        value.append((below[cell], above[cell - 1]))
    assert np.all(np.subtract(*value) <= 1e-12)


FRONTS = np.linspace(0.3, 0.5, 161)  # heights at which the moving front is compared


def _freezing_column(cells, subcell):
    """Entropy error [J/kg/K] of the clear melt of a closed column of ``cells`` equal cells while
    it loses heat at its top at the rate 1 and the front rises through ``FRONTS``. Crystals settle
    onto a bed that locks at ``BED``, so the heat balance gives the exact height of the front, and
    the melt lies on the liquidus there, less the few crystals that carry the heat of the bed."""
    radii = np.linspace(0.0, 1.0, cells + 1)
    zero = _liquidus(1.0)  # entropies count from here: the solver takes its tolerance from them
    liquidus, mean = _liquidus(radii) - zero, _mean_liquidus(radii) - zero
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
            nodes = liquidus - GAP, liquidus
            faces, places = face_melt_fractions(melt, entropy, *nodes, radii)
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
    return end.y[-1] - exact


@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_freezing_column_converges_to_its_exact_solution(validation_plot, stored_marks):
    """While the front crosses a fifth of a closed column, the clear melt must stay on the liquidus
    at the front; the heat balance gives the exact height of the front. From 20 to 80 cells the
    mean error falls at order 1 with the cell means, which leave the melt too cold by a little
    less than half of the liquidus drop over 1 cell. With the profile inside the cells it falls at
    order 2 and is over 40 times smaller. The bed here is locked: its entropy falls upward."""
    grids = np.array([10, 20, 40, 80])
    runs = {on: [_freezing_column(n, on) for n in grids] for on in (False, True)}
    errors = {on: np.array([np.abs(e[1:]).mean() for e in run]) for on, run in runs.items()}
    order = {on: np.log2(e[1] / e[3]) / 2.0 for on, e in errors.items()}
    assert order[False] == pytest.approx(1.0, abs=0.05), order
    assert order[True] == pytest.approx(2.0, abs=0.25), order
    drop = np.ptp(_liquidus(FRONTS)) / 0.2 / grids  # over 1 cell
    assert np.all(np.abs(errors[False] / drop - 0.45) < 0.03), errors
    assert np.all(errors[True][1:] < errors[False][1:] / 40.0), errors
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
    nodes = liquidus - GAP, liquidus
    (below, above), places = face_melt_fractions(melt, entropy, *nodes, radii)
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


def _front_solver(rheology=False, **energy):
    """The table solver with a slope in its bed, a front in cell 9 of 19 and clear melt that holds
    0.2 % crystals at the height of the front; and the entropies of the cells. That of the melt
    falls slightly upward, as in convection, because the limited slope has a kink at a fall of 0."""
    s = _solver(mixing=False)
    for key, value in ({'separation_subcell': True} | energy).items():
        setattr(s.parameters.energy, key, value)
    s.parameters.energy.gravitational_separation = True
    s.parameters.phase_mixed.separation_viscosity = 'mixture'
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
def test_both_paths_take_the_same_flux_and_its_exact_slopes(rheology):
    """The numpy and the JAX flux agree to 1e-10 of the largest one, with crystals that leave the
    clear melt over the front. The slopes of the JAX flux are those of the numpy flux by finite
    differences, and a face reads only the 2 cells on each side of it."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s, entropy = _front_solver(rheology)

    def mass_flux(y):
        s.dSdt(0.0, y)
        return s.state._mass_flux.copy()

    args = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters)
    args = *args, MeshArrays.from_numpy_mesh(s.evaluator.mesh), np.zeros(s._n_stag)
    on_jax = jax.jit(lambda y: compute_fluxes(y, 0.0, *args).mass_flux)
    flux = mass_flux(entropy)
    size = np.abs(flux).max()
    np.testing.assert_allclose(on_jax(entropy), flux, rtol=0, atol=1e-10 * size)
    assert s.state.phase_staggered.melt_fraction()[10] == 1.0 and flux[10] > 1e-4 * size
    slopes = np.asarray(jax.jit(jax.jacrev(on_jax))(entropy))
    steps = 1e-3 * np.eye(entropy.size)
    central = [(mass_flux(entropy + d) - mass_flux(entropy - d)) / 2e-3 for d in steps]
    np.testing.assert_allclose(slopes, np.transpose(central), atol=1e-4 * np.abs(slopes).max())
    face, cell = np.nonzero(slopes)
    assert np.all((cell >= face - 2) & (cell <= face + 1))
    assert np.any(cell == face - 2)


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_the_heat_and_the_melt_stay_in_the_column():
    """With this flux alone, the sum of m T dS/dt over the cells is the heat through the walls,
    and the melt that the faces move sums to 0, to round-off of the largest term. The check of an
    output state takes the melt fractions at the faces, so it accepts the crystals that the clear
    cell over the front gives away; the cell means would refuse them."""
    s, entropy = _front_solver(conduction=False, convection=False)
    rate = np.ravel(s.dSdt(0.0, entropy)) / SECS_PER_YEAR
    check_no_missing_phase(s.state._mass_flux, *s.state._phi_sep_faces)
    melt = np.ravel(s.state.phase_staggered.melt_fraction())
    with pytest.raises(RuntimeError, match='basic node 10 .* 1 above'):
        check_no_missing_phase(s.state._mass_flux, melt[:-1], melt[1:])
    heat = rate * np.ravel(s.state.capacitance_staggered()) * s._volume_flat
    area = 4.0 * np.pi * s._r_basic_flat**2
    walls = np.ravel(s.state.heat_flux) * area
    assert heat.sum() == pytest.approx(walls[0] - walls[-1], abs=1e-12 * np.abs(heat).max())
    moved = np.diff(s.state._mass_flux * area)
    assert abs(moved.sum()) <= 1e-12 * np.abs(moved).max() and np.abs(moved).max() > 0.0


@pytest.mark.smoke
@needs_eos
def test_without_the_setting_the_faces_take_the_cell_means():
    """The default takes the melt fractions of the 2 cells, bit for bit, on both paths, and the
    setting changes the flux."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    on, entropy = _front_solver()
    off, _ = _front_solver(separation_subcell=type(on.parameters.energy).separation_subcell)
    for params in (PhaseParams(), PhaseParams.from_parameters(off.parameters)):
        assert params.separation_subcell is False
    assert PhaseParams.from_parameters(on.parameters).separation_subcell
    for s in (on, off):
        s.dSdt(0.0, entropy)
    melt = np.ravel(off.state.phase_staggered.melt_fraction())
    np.testing.assert_array_equal(off.state._phi_sep_faces, (melt[:-1], melt[1:]))
    assert np.any(on.state._mass_flux != off.state._mass_flux)
