"""Separation flux of the JAX path: the stored law, the slopes of the flux and the compiled programs.

Module under test: the separation functions of ``aragog.jax.phase``. The law itself and the flux of
whole columns are in tests/test_separation.py and tests/test_separation_flux_validation.py.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('jax')
eqx = pytest.importorskip('equinox')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import aragog.jax.phase as phase  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from aragog.separation import PEAK_ERROR, heat_of_moving_melt, peak_melt_fraction  # noqa: E402
from aragog.solver.cvode_jax import clear_jit_cache  # noqa: E402
from tests.conftest import entropy_eos_jax, make_mesh, needs_eos  # noqa: E402

pytestmark = [pytest.mark.unit, needs_eos, pytest.mark.timeout(240)]

N = 10
SOLID = jnp.linspace(3.0, 22.0, N - 1)  # log10 of the solid viscosity at the faces [Pa s]


def _params(rheology=True, phi_visc_single=0.5, viscosity_max_log10=40.0, **changes):
    settings = {'grav_sep': True, 'separation_viscosity': 'mixture', 'viscosity_liquid': 100.0}
    solid = SolidRheologyParams(
        enabled=rheology,
        phi_visc_single=phi_visc_single,
        viscosity_max_log10=viscosity_max_log10,
    )
    return phase.PhaseParams(**(settings | changes), rheology=solid)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('centre', [0.2, 0.4, 0.7])
def test_a_stored_law_has_the_peak_of_the_search(centre):
    """For the law x (1 - x) exp(a + b log10(eta)) with a viscosity that falls as a tanh around
    ``centre``, the peak from the stored a and b is that of the search on the law itself, and the
    flux there agrees to the accepted error of the peak. The peaks of the 41 viscosities move by
    more than 0.03."""
    log10_eta = jnp.linspace(0.0, 20.0, 41)

    def slope(x):
        return -0.5 * np.log(10.0) * (1.0 - jnp.tanh((x - centre) / 0.2))

    def law(x):
        return x * (1.0 - x) * jnp.exp(3.0 * x + slope(x) * log10_eta)

    x = np.linspace(0.0, 1.0, phase.STORED_INTERVALS + 1)[:, None] * np.ones(log10_eta.size)
    stored = jnp.stack([3.0 * x, slope(x)], axis=-1)
    found = phase.peak_of_stored_law(stored, log10_eta)
    exact = peak_melt_fraction(law, log10_eta.size, xp=jnp)
    np.testing.assert_allclose(found, exact, rtol=0, atol=3e-5)
    np.testing.assert_allclose(law(found[None]), law(exact[None]), rtol=PEAK_ERROR)
    assert np.ptp(exact) > 0.03


@pytest.mark.parametrize(
    'log_ratio',
    [
        lambda x: 900.0 * (x - 1.0),
        lambda x: -900.0 * x,
        lambda x: -4.0 * jnp.tanh((x - 0.4995) / 0.002),
    ],
    ids=['next to the clear melt', 'next to the solid', 'on a steep step'],
)
def test_a_sharp_peak_is_found_from_the_stored_values_around_it(log_ratio):
    """For the law x (1 - x) exp(log_ratio(x)) with a peak within 2 stored values of either end, or
    on a step 0.002 wide, the flux at the peak of the stored law is that of the full search to the
    accepted error."""

    def law(x):
        return x * (1.0 - x) * jnp.exp(log_ratio(x))

    x = jnp.linspace(0.0, 1.0, phase.STORED_INTERVALS + 1)[:, None]
    stored = jnp.stack([log_ratio(x), jnp.zeros_like(x)], axis=-1)
    found = phase.peak_of_stored_law(stored, jnp.zeros(1))
    exact = peak_melt_fraction(law, 1, xp=jnp)
    np.testing.assert_allclose(law(found[None]), law(exact[None]), rtol=PEAK_ERROR)


@pytest.mark.parametrize(
    'extreme',
    [
        {'viscosity_liquid': 0.99e-10},
        {'phi_visc_single': float(np.nextafter(0.5, 1.0))},
        {'matprop_smooth_width': float(np.nextafter(0.05, 1.0))},
        {'viscosity_max_log10': float(np.nextafter(50.0, 60.0))},
    ],
    ids=['thin melt', 'viscosity switch above 0.5', 'broad smoothing', 'very stiff solid'],
)
def test_a_law_that_the_stored_form_does_not_hold_is_searched_in_full(extreme):
    """The stored law needs a viscosity above the floor of the settling speed (1e-10 Pa s) and no
    step of the viscosity near the peak: ``phi_visc_single`` is at most 0.5 and the smoothing
    width at most 0.05. The peak of a solid above 1e50 Pa s can be too narrow for it. Outside these
    limits the mesh gets no stored law, and each evaluation searches the full one."""
    eos, mesh = entropy_eos_jax(), make_mesh(N=N)
    limits = _params(
        viscosity_liquid=1e-10, matprop_smooth_width=0.05, viscosity_max_log10=50.0
    )
    assert phase.with_separation_peak(mesh, eos, limits).separation_table is not None
    params = _params(**extreme)
    found = phase.with_separation_peak(mesh, eos, params)
    assert found.separation_table is None and found.separation_peak is None
    law = phase.separation_heat_law(eos, params, mesh, SOLID)
    peak = phase._find_peak(eos, params, mesh, SOLID)
    np.testing.assert_allclose(peak, peak_melt_fraction(law, N - 1, xp=jnp), rtol=1e-12)
    assert np.all(np.asarray(peak) > 0.4)


@pytest.mark.physics_invariant
def test_the_flux_has_the_slopes_of_its_law_in_every_argument():
    """The slopes in the melt fraction of both cells, in the solid viscosity and in the gravity
    equal those of the flux function without its own rule, per face to 1e-10, by forward and by
    reverse mode. Each of the 4 has faces where it is not 0."""
    eos, params, mesh = entropy_eos_jax(), _params(), make_mesh(N=N)
    below = jnp.array([0.9, 0.3, 0.2, 0.95, 0.4, 0.98, 0.5, 0.35, 0.99])
    above = jnp.array([0.1, 0.2, 0.9, 0.9, 0.3, 0.97, 0.1, 0.6, 0.85])
    peak = phase.peak_of_stored_law(phase.stored_separation_law(eos, params, mesh), SOLID)

    def slopes(flux, mode):
        def at(cells, gravity):
            faces = eqx.tree_at(lambda m: m.gravity, mesh, gravity)
            return flux(cells, peak, eos, params, faces)

        by_cell, by_gravity = mode(at, argnums=(0, 1))([below, above, SOLID], mesh.gravity)
        return [np.diag(s) for s in by_cell] + [np.diag(by_gravity[:, 1:-1])]

    right = slopes(phase._flux_between_cells, jax.jacfwd)
    for mode in (jax.jacfwd, jax.jacrev):
        for found, exact in zip(slopes(phase._separation_flux, mode), right, strict=True):
            np.testing.assert_allclose(found, exact, rtol=1e-10)
            assert np.count_nonzero(exact) >= 3


@pytest.mark.physics_invariant
def test_the_flux_has_the_slopes_of_each_other_argument_alone():
    """The slopes in a common factor on the peak, on the tables, on the parameters or on the mesh
    equal those of the flux function without its own rule, also when nothing else changes. The
    flux goes with the square of the grain size."""
    eos, params, mesh = entropy_eos_jax(), _params(), make_mesh(N=N)
    cells = [jnp.full(N - 1, 0.9), jnp.full(N - 1, 0.2), SOLID]
    fixed = (jnp.full(N - 1, 0.7), eos, params, mesh)

    def slope(flux, i):
        def scaled(factor):
            by_factor = jax.tree.map(lambda x: x * factor, fixed[i])
            return flux(cells, *fixed[:i], by_factor, *fixed[i + 1 :])

        return np.asarray(jax.jacfwd(scaled)(1.0))

    for i in range(len(fixed)):
        exact = slope(phase._flux_between_cells, i)
        np.testing.assert_allclose(slope(phase._separation_flux, i), exact, rtol=1e-10)
        assert np.count_nonzero(exact) >= 3

    def by_grain(size):
        grains = eqx.tree_at(lambda p: p.grain_size, params, size)
        return phase._separation_flux(cells, fixed[0], eos, grains, mesh)

    size = params.grain_size
    np.testing.assert_allclose(
        jax.jacfwd(by_grain)(size), 2.0 * by_grain(size) / size, rtol=1e-10
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['phase', 'interval'])
def test_a_peak_that_moves_adds_no_slope(mode):
    """With solid rheology the peak moves with the solid viscosity. The slope of the flux in that
    viscosity at a fixed peak, which the Jacobian takes, is that of the flux with a new search at
    each viscosity, by central differences, to 1e-4. This holds at a face whose flux is the peak
    value as at a face whose flux comes from a cell. With the peak of the mass flux it is off by
    more than 1e-3, unless the heat is the same at every melt fraction."""
    eos, params, mesh = entropy_eos_jax(), _params(separation_heat=mode), make_mesh(N=N)
    stored = phase.stored_separation_law(eos, params, mesh)

    def slopes(below, above, table):
        def flux(log10_eta):
            peak = jax.lax.stop_gradient(phase.peak_of_stored_law(table, log10_eta))
            cells = [jnp.full(N - 1, below), jnp.full(N - 1, above), log10_eta]
            return phase._separation_flux(cells, peak, eos, params, mesh)

        step = 1e-3
        by_steps = (flux(SOLID + step) - flux(SOLID - step)) / (2.0 * step)
        return np.diag(jax.jacfwd(flux)(SOLID)), np.asarray(by_steps)

    for cells in ((1.0, 0.0), (0.4, 0.4), (0.95, 0.95), (0.3, 0.2)):
        found, exact = slopes(*cells, stored)
        np.testing.assert_allclose(found, exact, rtol=1e-4)
        assert np.all(exact != 0.0)
    x = jnp.linspace(0.0, 1.0, phase.STORED_INTERVALS + 1)[:, None]
    first, last = heat_of_moving_melt(eos, mesh.P_basic[1:-1], mode)
    of_mass = stored.at[..., 0].add(-jnp.log(first + x * (last - first)))
    found, exact = slopes(1.0, 0.0, of_mass)
    assert (np.abs(found / exact - 1.0).max() > 1e-3) == (mode == 'phase')


def test_without_separation_the_flux_and_its_slopes_are_0():
    """With separation off the flux is 0 with slopes of 0, also at a solid viscosity that is not
    finite, where the law has none."""
    eos, mesh, x = entropy_eos_jax(), make_mesh(N=N), jnp.full(N - 1, 0.5)
    cells = [x, 0.9 * x, jnp.full(N - 1, jnp.nan)]

    def flux(cells, params):
        return phase._separation_flux(cells, x, eos, params, mesh)

    off = _params(grav_sep=False)
    assert np.all(np.asarray(flux(cells, off)) == 0.0)
    assert all(np.all(np.asarray(s) == 0.0) for s in jax.jacrev(flux)(cells, off))
    assert np.all(np.isnan(flux(cells, _params())))
    assert np.all(np.asarray(phase._find_peak(eos, off, mesh)) == 0.0)


@pytest.mark.parametrize('on', [False, True])
def test_the_flux_takes_cells_and_a_peak_in_single_precision(on):
    """Cells or a peak in single precision give the flux of the same values in double precision."""
    eos, params, mesh = entropy_eos_jax(), _params(grav_sep=on), make_mesh(N=N)
    double = ([jnp.full(N - 1, 0.75), jnp.full(N - 1, 0.25), SOLID], jnp.full(N - 1, 0.625))
    exact = phase._separation_flux(*double, eos, params, mesh)
    assert np.any(np.asarray(exact) != 0.0) == on
    for i in range(2):
        given = [jax.tree.map(jnp.float32, x) if k == i else x for k, x in enumerate(double)]
        found = phase._separation_flux(*given, eos, params, mesh)
        np.testing.assert_allclose(found, exact, rtol=1e-4)


@pytest.mark.physics_invariant
def test_the_search_without_a_state_uses_the_configured_viscosity():
    """Without the viscosity of a state the peak is that of the law at the configured solid."""
    eos, params, mesh = entropy_eos_jax(), _params(rheology=False), make_mesh(N=N)
    law = phase.separation_heat_law(eos, params, mesh, jnp.full(N - 1, params.log10_visc_solid))
    peak = phase.with_separation_peak(mesh, eos, params).separation_peak
    np.testing.assert_allclose(peak, peak_melt_fraction(law, N - 1, xp=jnp), rtol=1e-12)
    assert np.all(np.asarray(peak) > 0.5)


def test_a_clear_drops_the_programs_of_the_separation_law():
    """``clear_jit_cache`` drops the programs of the set-up also when no CVODE program exists."""
    clear_jit_cache()
    eos, mesh = entropy_eos_jax(), make_mesh(N=N)
    for rheology in (False, True):
        phase.with_separation_peak(mesh, eos, _params(rheology))
    held = [program._cache_size() for program in phase.SEPARATION_PROGRAMS]
    assert sum(held) >= 2
    clear_jit_cache()
    assert [program._cache_size() for program in phase.SEPARATION_PROGRAMS] == [0] * len(held)
