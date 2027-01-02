"""The heat that 1 kg of melt carries as it moves against crystals, on the real EOS tables.

Module under test: ``aragog.separation`` through the separation blocks of
``aragog.solver.entropy_state`` and ``aragog.jax.phase``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from aragog.separation import SEPARATION_HEAT_MODES as MODES
from aragog.separation import face_flux, heat_of_moving_melt, peak_melt_fraction
from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.conftest import EOS_DIR, entropy_eos_copy, entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile
from tests.test_separation_flux_validation import _separation_solver

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(240)]

PAIRS = (
    (0.8, 0.95),
    (0.3, 0.6),
    (0.6, 0.3),
    (0.2, 0.99),
    (0.99, 0.5),
    (0.05, 0.98),
    (1.0, 0.7),
    (0.78, 0.844789),  # the mass flux has its extremum at one cell, the heat flux at the other
)


@functools.lru_cache(maxsize=16)
def _table_file(name):
    """The first 5 lines of a table file and its columns in SI units."""
    path = EOS_DIR / f'{name}.dat'
    with path.open() as file:
        header = [next(file).strip('# ') for _ in range(5)]
    return header, np.loadtxt(path) * np.fromstring(header[4], sep=' ')


def _ends_from_the_files(pressure):
    """T [K] and c_p [J/kg/K] of crystals at the solidus and of melt at the liquidus, and the
    entropy between the 2 boundaries [J/kg/K], read from the table files and not with the EOS."""

    def boundary(name):
        return np.interp(pressure, *_table_file(f'{name}_P-S')[1].T)

    def table(quantity, phase, entropy):
        header, columns = _table_file(f'{quantity}_{phase}')
        n_p, n_s = (int(n) for n in header[0].split()[1:3])
        p, s, value = columns.T
        grid = RegularGridInterpolator((s[::n_p], p[:n_p]), value.reshape(n_s, n_p))
        return grid(np.column_stack([entropy, pressure]))

    at = {'solid': boundary('solidus'), 'melt': boundary('liquidus')}
    out = {
        f'{quantity}_{phase}': table(quantity, phase, entropy)
        for quantity in ('temperature', 'heat_capacity')
        for phase, entropy in at.items()
    }
    return SimpleNamespace(**out, gap=at['melt'] - at['solid'])


def _phase_heat(at, x):
    """Heat of 1 kg of moving melt at the melt fraction ``x`` [J/kg]: the heat T(x) dS that melts
    a mush at constant pressure, less the heat that only warms its crystals and its melt."""
    width = at.temperature_melt - at.temperature_solid
    bulk = (at.temperature_solid + x * width) * at.gap
    return bulk - width * (x * at.heat_capacity_melt + (1.0 - x) * at.heat_capacity_solid)


def _faces(s):
    """Pressures of the interior faces [Pa]."""
    return np.ravel(s.state.phase_basic.pressure)[1:-1]


def _laws(s, rheology=False):
    """The numpy law of the mass flux [kg/m^2/s] at the last state, with solid rheology at its
    solid viscosity, and the law of the heat flux [W/m^2] with the heat from the table files."""
    law = s.state.separation_law(s.state._eta_eff_basic[1:-1] if rheology else None)
    at = _ends_from_the_files(_faces(s))
    return law, lambda x: law(x) * _phase_heat(at, x)


def _picked(law, below, above):
    """Melt fraction at which a law is lowest (melt fraction rises upward) or highest (falls)
    between the 2 cells of each face, from 4001 evenly spaced melt fractions."""
    grid = np.linspace(0.0, 1.0, 4001)[:, None]
    x = below + grid * (above - below)
    x[-1] = above  # without round-off
    flux = law(x)
    k = np.where(above >= below, flux.argmin(axis=0), flux.argmax(axis=0))
    return x[k, np.arange(below.size)]


def _jax_parts(s, up=1.0, **overrides):
    """Tables, parameters and mesh of the JAX path of a solver, with the stored peak or law and
    the gravity times ``up``."""
    import equinox as eqx

    from aragog.jax.phase import MeshArrays, PhaseParams, with_separation_peak

    eos, params = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters, **overrides)
    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    mesh = eqx.tree_at(lambda m: m.gravity, mesh, up * mesh.gravity)
    return eos, params, with_separation_peak(mesh, eos, params)


def _jax_column():
    """Return a column with a surface heat loss of 100 W/m² and its JAX inputs."""
    from tests.test_cmb_closure_ledger import _jax_args

    s = _separation_solver()
    surface = s.parameters.boundary_conditions
    surface.outer_boundary_condition, surface.outer_boundary_value = 4, 100.0
    eos, _, mesh, walls, heating, _ = _jax_args(s)
    return s, eos, mesh, walls, heating


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', ['numpy', 'jax'])
def test_the_heat_follows_from_the_tables_at_the_solidus_and_the_liquidus(path):
    """At the faces of an Earth-size column the heat at 5 melt fractions equals that from the
    table files, read apart from the EOS, to 1e-10. With the 2 heat capacities exchanged, or at
    the mean temperature of the interval, the same formula is off by more than 1 %."""
    P = _faces(_separation_solver())
    eos = entropy_eos_copy(EOS_DIR) if path == 'numpy' else entropy_eos_jax()
    first, last = (np.asarray(v) for v in heat_of_moving_melt(eos, P, 'phase'))
    at = _ends_from_the_files(P)
    swapped = SimpleNamespace(**vars(at))
    swapped.heat_capacity_melt, swapped.heat_capacity_solid = (
        at.heat_capacity_solid,
        at.heat_capacity_melt,
    )
    for x in (0.0, 0.2, 0.5, 0.8, 1.0):
        found = first + x * (last - first)
        np.testing.assert_allclose(found, _phase_heat(at, x), rtol=1e-10)
        if x in (0.0, 1.0):
            assert np.abs(_phase_heat(swapped, x) / found - 1.0).max() > 0.01
            assert np.abs(_phase_heat(at, 0.5) / found - 1.0).max() > 0.01


@pytest.mark.physics_invariant
def test_the_heat_of_the_phase_change_and_of_the_warming_melt_the_whole_mush():
    """Melting 1 kg from the solidus to the liquidus takes ``latent_heat(P)``. That is the mean of
    the heat of the moving melt over the melt fraction plus the heat that warms crystals and
    melt over the interval; the heat of the moving melt alone is at least 10 % smaller."""
    P = _faces(_separation_solver())
    eos, at = entropy_eos_copy(EOS_DIR), _ends_from_the_files(P)
    width = at.temperature_melt - at.temperature_solid
    warming = 0.5 * width * (at.heat_capacity_solid + at.heat_capacity_melt)
    moving = 0.5 * sum(heat_of_moving_melt(eos, P, 'phase'))
    np.testing.assert_allclose(moving + warming, eos.latent_heat(P), rtol=1e-10)
    assert np.all(moving < 0.9 * eos.latent_heat(P))


@pytest.mark.physics_invariant
def test_a_narrow_melting_interval_gives_the_heat_of_the_whole_interval():
    """With the liquidus temperature ``D`` above the solidus and all else from the tables, the
    heat of the moving melt tends to that of the whole interval, linearly in ``D``: at half melt
    the difference is below 1e-3 at 0.1 K and 10 times larger at 1 K."""
    P = np.array([1e5, 1e9, 3e9, 1e10, 3e10, 6e10, 1e11, 1.3e11])
    real = entropy_eos_copy(EOS_DIR)

    def difference(width):
        def at(name, pressure, phase):
            hotter = width if (name, phase) == ('temperature', 'melt') else 0.0
            table = 'solid' if name == 'temperature' else phase
            return real._lookup_at_phase_boundary(name, pressure, table) + hotter

        eos = SimpleNamespace(
            _lookup_at_phase_boundary=at,
            solidus_entropy=real.solidus_entropy,
            liquidus_entropy=real.liquidus_entropy,
        )
        gap = real.liquidus_entropy(P) - real.solidus_entropy(P)
        whole = (at('temperature', P, 'solid') + 0.5 * width) * gap
        return 1.0 - 0.5 * sum(heat_of_moving_melt(eos, P, 'phase')) / whole

    small, large = difference(0.1), difference(1.0)
    assert np.all((small > 0.0) & (small < 1e-3))
    np.testing.assert_allclose(large / small, 10.0, rtol=2e-3)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
def test_equal_cells_carry_the_mass_flux_times_the_heat(rheology):
    """In a column with 1 melt fraction the heat flux is the mass flux law times the heat from the
    table files, to 1e-8, on every face and on both paths. The 41 melt fractions from 0.75 to 0.95
    lie on both sides of the peaks of the mass flux and of the heat flux."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import compute_fluxes

    s = _separation_solver(rheology)
    n, parts = s._n_stag, _jax_parts(s)
    rate = jax.jit(lambda y: compute_fluxes(y, 0.0, *parts, np.zeros(n)).jgrav_heat)
    for melt in np.linspace(0.75, 0.95, 41):
        y = _profile(s, np.full(n, melt))
        s.dSdt(0.0, y)
        exact = _laws(s, rheology)[1](np.full((1, n - 1), melt))[0]
        for found in (s.state.jgrav_heat, rate(y)):
            np.testing.assert_allclose(found[1:-1], exact, rtol=1e-8)


@pytest.mark.physics_invariant
def test_equal_cells_on_both_sides_of_the_heat_peak():
    """Equal cells carry j(x) L(x) at the face pressure, even between the two peaks.

    At the middle fraction the cap at the mass peak would change the flux by
    more than 1 part in 100 million on at least 1 face.
    """
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import compute_fluxes

    s = _separation_solver()
    n, parts = s._n_stag, _jax_parts(s)
    mass, heat = _laws(s)
    mass_peak, heat_peak = (peak_melt_fraction(law, n - 1) for law in (mass, heat))
    face = np.argmax(abs(mass_peak - heat_peak))
    middle = (mass_peak[face] + heat_peak[face]) / 2
    rate = jax.jit(lambda y: compute_fluxes(y, 0.0, *parts, np.zeros(n)).jgrav_heat)
    for x in (0.7, middle, 0.9):
        y = _profile(s, np.full(n, x))
        s.dSdt(0.0, y)
        exact = heat(np.full((1, n - 1), x))[0]
        if x == middle:
            assert abs(heat(mass_peak[None])[0, face] / exact[face] - 1) > 1e-8
        for found in (s.state.jgrav_heat, rate(y)):
            np.testing.assert_allclose(found[1:-1], exact, rtol=1e-12)


@pytest.mark.physics_invariant
def test_both_paths_agree_where_heat_supply_equals_intake():
    """Choose distinct cell fractions with equal heat fluxes at one face.

    Both solvers must return that flux to 1 part in 10^12. The mass
    fluxes differ, so a tie of the mass fluxes would test another state.
    """
    pytest.importorskip('jax')
    from scipy.optimize import brentq

    from aragog.jax.phase import compute_fluxes

    s = _separation_solver()
    n, face = s._n_stag, s._n_stag // 2
    mass, heat = _laws(s)
    peak = peak_melt_fraction(heat, n - 1)[face]

    def at(law, x):
        """Value of the law on the selected face at melt fraction x."""
        return law(np.full((1, n - 1), x))[0, face]

    lower = 0.9 * peak
    supply = at(heat, lower)
    upper = brentq(lambda x: at(heat, x) - supply, peak, 1.0, xtol=1e-15)
    assert lower < peak < upper and supply > 0
    assert abs(at(mass, upper) / at(mass, lower) - 1) > 1e-4
    y = _profile(s, np.where(np.arange(n) <= face, lower, upper))
    s.dSdt(0.0, y)
    on_jax = compute_fluxes(y, 0.0, *_jax_parts(s), np.zeros(n)).jgrav_heat
    fluxes = [s.state.jgrav_heat[face + 1], on_jax[face + 1]]
    np.testing.assert_allclose(fluxes, supply, rtol=1e-12)
    np.testing.assert_allclose(*fluxes, rtol=1e-12)


@pytest.mark.physics_invariant
def test_separation_leaves_a_settled_column_at_rest():
    """Solid below one mush cell and clear melt above it give no separation heat flux.

    Pressure varies with depth. Reversing the column allows both phases to move.
    """
    pytest.importorskip('jax')
    from aragog.jax.phase import compute_fluxes

    s, off = _separation_solver(), _separation_solver(gravitational_separation=False)
    n = s._n_stag
    assert np.all(np.diff(_faces(s)) < 0)
    x = np.sign(np.arange(n) - n // 2) + 0.5
    y = _profile(s, x)
    np.testing.assert_array_equal(s.dSdt(0.0, y), off.dSdt(0.0, y))
    parts = _jax_parts(s)
    for cells, settled in ((x, True), (x[::-1], False)):
        y = _profile(s, cells)
        s.dSdt(0.0, y)
        on_jax = compute_fluxes(y, 0.0, *parts, np.zeros(n)).jgrav_heat
        for flux in (s.state.jgrav_heat, on_jax):
            if settled:
                np.testing.assert_array_equal(flux, np.zeros(n + 1))
            else:
                assert np.max(flux) > 1.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
@pytest.mark.parametrize('pair', PAIRS)
def test_each_face_carries_the_extremum_of_the_heat_law(pair, rheology):
    """The heat flux of every face is the smallest or the largest value of the mass flux law times
    the heat from the table files between the 2 cells: to 1e-10 where it lies at a cell, to 1e-4
    at the peak. The mean heat of the 2 cells is off by more than 1e-3 on some face. So is the heat
    at the melt fraction of the mass flux, for the last pair at the fixed viscosity."""
    s = _separation_solver(rheology)
    x = np.where(np.arange(s._n_stag) % 2 == 0, *pair)
    s.dSdt(0.0, _profile(s, x))
    below, above, heat = x[:-1], x[1:], s.state.jgrav_heat[1:-1]
    mass_law, heat_law = _laws(s, rheology)
    picked, of_mass = (_picked(law, below, above) for law in (heat_law, mass_law))
    exact, moves = heat_law(picked[None])[0], heat != 0.0
    cell = (picked == below) | (picked == above)
    off = np.abs(heat[moves] / exact[moves] - 1.0)
    assert np.any(moves) and np.all(off <= np.where(cell[moves], 1e-10, 1e-4)), off.max()
    assert np.all(np.abs(exact[~moves]) == 0.0)
    at_mean = _phase_heat(_ends_from_the_files(_faces(s)), 0.5 * (below + above))
    mean = mass_law(of_mass[None])[0] * at_mean
    assert np.abs(mean[moves] / heat[moves] - 1.0).max() > 1e-3
    if pair == PAIRS[-1] and not rheology:
        assert np.abs(heat_law(of_mass[None])[0] / heat - 1.0).max() > 1e-3


@pytest.mark.physics_invariant
@pytest.mark.parametrize('up', [1.0, -1.0], ids=['melt rises', 'melt sinks'])
@pytest.mark.parametrize('pair', [(0.8, 0.95), (0.6, 0.3), (0.2, 0.99), PAIRS[-1]])
def test_the_heat_flux_has_the_slope_of_the_heat_law(pair, up):
    """The slope of the JAX heat flux in the melt fraction of the cell that sets it is that of the
    numpy law times the heat from the table files, by central differences, to 1e-6; in the other
    cell it is 0. Without the slope of the heat it is off by more than 1e-3."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    from aragog.jax.phase import _separation_flux

    s = _separation_solver()
    s.state.phase_basic._g = up * np.asarray(s.state.phase_basic._g)
    x = np.where(np.arange(s._n_stag) % 2 == 0, *pair)
    s.dSdt(0.0, _profile(s, x))
    (mass_law, heat_law), below, above = _laws(s), x[:-1], x[1:]
    picked, step = _picked(heat_law, below, above), 1e-5
    from_cell = (picked == below) | (picked == above)
    lower, upper = heat_law(np.array([picked - step, picked + step]))
    exact = (upper - lower) / (2.0 * step)
    slope_of_mass = np.diff(mass_law(np.array([picked - step, picked + step])), axis=0)[0]
    heat_of_1_kg = heat_law(picked[None])[0] / mass_law(picked[None])[0]
    without = slope_of_mass / (2.0 * step) * heat_of_1_kg
    parts = _jax_parts(s, up)

    def heat(cells):
        return _separation_flux(cells, parts[2].separation_peak, *parts)

    cells = [jnp.asarray(below), jnp.asarray(above)]
    assert np.all(up * heat(cells) > 0.0)
    slopes = jax.jacfwd(heat)(cells)
    slopes = np.array([np.diag(slope) for slope in slopes])
    of_picked = np.where(picked == below, *slopes)[from_cell]
    np.testing.assert_allclose(of_picked, exact[from_cell], rtol=1e-6)
    assert np.all(np.where(picked == below, *slopes[::-1])[from_cell] == 0.0)
    assert np.abs(without / exact - 1.0)[from_cell].max() > 1e-3


@pytest.mark.physics_invariant
def test_the_interval_setting_carries_the_heat_of_the_whole_interval():
    """With ``separation_heat = 'interval'`` the heat flux is the flux of the mass flux law times
    ``latent_heat(P)``, to round-off. The mixing flux is the same with both settings, and the
    default is ``'phase'``: at least 10 % less heat on every face."""
    default, phase, whole = (
        _separation_solver(mixing=True, **kw)
        for kw in ({}, {'separation_heat': 'phase'}, {'separation_heat': 'interval'})
    )
    n, x = default._n_stag, np.linspace(0.2, 0.9, default._n_stag)
    y = _profile(default, x)
    for s in (whole, default, phase):
        s.dSdt(0.0, y)
        np.testing.assert_array_equal(s.state._jmix_heat, whole.state._jmix_heat)
    assert np.abs(whole.state._jmix_heat).max() > 0.0
    np.testing.assert_array_equal(default.state.jgrav_heat, phase.state.jgrav_heat)
    law = whole.state.separation_law()
    mass = face_flux(law, x[:-1], x[1:], peak_melt_fraction(law, n - 1))
    latent = np.ravel(whole.state.phase_basic.latent_heat())[1:-1]
    np.testing.assert_allclose(whole.state.jgrav_heat[1:-1], mass * latent, rtol=1e-12)
    ratio = phase.state.jgrav_heat[1:-1] / whole.state.jgrav_heat[1:-1]
    assert np.all((ratio > 0.0) & (ratio < 0.9))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'mode, rheology, up',
    [
        *itertools.product(('phase', 'interval'), (False, True), (1.0,)),
        ('phase', False, -1.0),
    ],
)
def test_both_paths_give_the_same_heat_flux(mode, rheology, up):
    """On every face the separation flux of the JAX path equals that of the numpy path to 1e-10,
    for cells on both sides of the peak, and is exactly 0 on the same faces, those where a phase is
    missing. It is upward, and downward with the gravity reversed, as for a melt that sinks.
    Without conduction, convection and mixing it is the whole heat flux."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import compute_fluxes

    s = _separation_solver(rheology, separation_heat=mode)
    n, others = s._n_stag, dict.fromkeys(('conduction', 'convection', 'mixing'), False)
    s.state.phase_basic._g = up * np.asarray(s.state.phase_basic._g)
    eos, params, mesh = _jax_parts(s, up)
    assert params.separation_heat == mode
    alone = _jax_parts(s, **others)[1]
    rate = jax.jit(compute_fluxes)
    for pair in (*PAIRS, (0.0, 0.5), (0.5, 1.0)):
        y = _profile(s, np.where(np.arange(n) % 2 == 0, *pair))
        s.dSdt(0.0, y)
        heat = s.state.jgrav_heat
        found = rate(y, 0.0, eos, params, mesh, np.zeros(n))
        np.testing.assert_allclose(found.jgrav_heat, heat, rtol=1e-10)
        moves = n - 1 if 0.0 not in pair and 1.0 not in pair else 4
        assert np.count_nonzero(up * heat > 0.0) == np.count_nonzero(heat) == moves
        only = rate(y, 0.0, eos, alone, mesh, np.zeros(n))
        np.testing.assert_array_equal(only.heat_flux, only.jgrav_heat)
        np.testing.assert_allclose(only.jgrav_heat, heat, rtol=1e-10)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['phase', 'interval'])
def test_separation_only_moves_the_heat_of_a_closed_column(mode):
    """The heat rate ``rho T V dS/dt`` that separation adds to a cell, from the right-hand side of
    the solver with and without separation, is what comes in through its 2 faces less what
    leaves. Over the closed column the rates add up to 0. Both to 1e-12 of the heat that moves."""
    rates = []
    for on in (True, False):
        s = _separation_solver(
            convection=False, gravitational_separation=on, separation_heat=mode
        )
        n = s._n_stag
        rate = np.ravel(s.dSdt(0.0, _profile(s, np.linspace(-0.2, 1.2, n))))[:n]
        rates.append(np.ravel(s.state.capacitance_staggered()) * s._volume_flat * rate)
        if on:
            power = np.ravel(s.state.jgrav_heat) * 4.0 * np.pi * s._r_basic_flat**2
    gain, moved = (rates[0] - rates[1]) / SECS_PER_YEAR, np.abs(power).max()
    assert moved > 1e15 and power[0] == power[-1] == 0.0
    np.testing.assert_allclose(gain, -np.diff(power), rtol=0, atol=1e-12 * moved)
    assert abs(gain.sum()) < 1e-12 * np.abs(gain).sum()


@pytest.mark.parametrize('scale', [1.0, 5.0])
def test_the_setup_refuses_a_table_that_gives_no_heat_of_melting(scale):
    """A heat capacity of the melt 5 times too large leaves no heat for the phase change of the
    last crystals. ``initialize`` then stops and names the pressure. The unchanged table, the
    ``'interval'`` setting and a run without separation pass."""

    def build(**energy):
        s = _separation_solver(**energy)
        table = s.entropy_eos._tables['heat_capacity_melt']
        table['interp'].values[...] *= scale
        s.initialize()

    if scale == 1.0:
        build()
        return
    build(separation_heat='interval')
    build(gravitational_separation=False)
    with pytest.raises(ValueError, match=r'heat of moving melt .* GPa'):
        build()


def test_the_jax_setup_refuses_a_table_that_gives_no_heat_of_melting():
    """The JAX right-hand side has its own tables. A heat capacity of the melt 5 times too large in
    them stops both the CVODE factory and the JAX solver before the first rate. The unchanged
    tables, the ``'interval'`` setting and a run without separation pass."""
    pytest.importorskip('jax')
    import equinox as eqx

    from aragog.jax.phase import MeshArrays, PhaseParams, with_separation_peak
    from aragog.jax.solver import solve_entropy
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    s, eos, mesh, walls, heating = _jax_column()
    bad = eqx.tree_at(
        lambda e: e._heat_capacity_melt._values, eos, replace_fn=lambda values: 5.0 * values
    )
    params = PhaseParams.from_parameters(s.parameters)
    scales, start = s._build_nondim_scales(), _profile(s, np.full(s._n_stag, 0.5))
    with pytest.raises(ValueError, match=r'heat of moving melt .* GPa'):
        build_jax_rhs_and_jacobian(bad, params, mesh, walls, heating, scales, 'quasi_steady')
    with pytest.raises(ValueError, match=r'heat of moving melt .* GPa'):
        solve_entropy(start, 0.0, 1.0, bad, params, mesh, walls, heating)
    for change in ({'separation_heat': 'interval'}, {'grav_sep': False}):
        other = PhaseParams.from_parameters(s.parameters, **change)
        with_separation_peak(MeshArrays.from_numpy_mesh(s.evaluator.mesh), bad, other)
    with_separation_peak(mesh, eos, params)


def test_the_jax_solver_does_not_take_the_peak_of_another_heat():
    """A mesh that holds the peak of the other heat gives the same solution as a mesh without a
    peak, although the 2 heats give 2 solutions. The cells lie on both sides of the peak."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams, with_separation_peak
    from aragog.jax.solver import solve_entropy

    s, eos, mesh, walls, heating = _jax_column()
    own, foreign = (
        PhaseParams.from_parameters(s.parameters, separation_heat=heat) for heat in MODES
    )
    start = _profile(s, np.where(np.arange(s._n_stag) % 2 == 0, 0.95, 0.35))

    def end(params, start_mesh):
        args = eos, params, start_mesh, walls, heating
        return solve_entropy(start, 0.0, 1e-3, *args, method='tsit5').S_final

    found = end(own, with_separation_peak(mesh, eos, foreign))
    np.testing.assert_array_equal(found, end(own, mesh))
    assert np.abs(found - end(foreign, mesh)).max() > 0.0


def test_the_jax_solution_has_a_derivative_in_the_tables_of_the_heat():
    """The derivative in a factor on the heat capacity of the melt, which the heat of the last
    crystals holds: for the rate it equals the central difference, and for a solve of 1e-8 yr,
    where the rate changes by less than 1 %, it is the time times the one of the rate."""
    pytest.importorskip('jax')
    import equinox as eqx
    import jax

    from aragog.jax.phase import PhaseParams, with_separation_peak
    from aragog.jax.solver import dSdt, solve_entropy

    s, eos, mesh, walls, heating = _jax_column()
    params = PhaseParams.from_parameters(s.parameters)
    start = _profile(s, np.where(np.arange(s._n_stag) % 2 == 0, 0.95, 0.35))
    weight, years = np.arange(1.0, s._n_stag + 1.0), 1e-8

    def tables(factor):
        return eqx.tree_at(
            lambda e: e._heat_capacity_melt._values, eos, replace_fn=lambda v: factor * v
        )

    def rate(factor):
        peaked = with_separation_peak(mesh, tables(factor), params)
        args = tables(factor), params, peaked, walls, heating, lambda t: 0.0
        return weight @ dSdt(0.0, jax.numpy.asarray(start), args)

    def change(factor):
        args = tables(factor), params, mesh, walls, heating
        return weight @ (
            solve_entropy(start, 0.0, years, *args, method='tsit5').S_final - start
        )

    slope = float(jax.grad(rate)(1.0))
    np.testing.assert_allclose(slope, (rate(1.01) - rate(0.99)) / 0.02, rtol=1e-6)
    np.testing.assert_allclose(jax.grad(change)(1.0), years * slope, rtol=0.01)
    assert slope < 0.0  # a larger heat capacity leaves less heat for the phase change


def test_a_factory_with_the_other_heat_is_refused():
    """The JAX right-hand side of a solver must carry the same heat as its numpy path, also when
    it is registered before the setup of the solver."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    ready = _separation_solver(separation_heat='interval')
    early = type(ready)(ready.parameters, ready.entropy_eos)
    assert not hasattr(early, '_inner_bc_kind')
    for s in (early, ready):
        s._check_jax_factory_width(PhaseParams.from_parameters(s.parameters))
        other = PhaseParams.from_parameters(s.parameters, separation_heat='phase')
        with pytest.raises(ValueError, match='separation_heat'):
            s._check_jax_factory_width(other)


def test_interval_uses_the_mass_flux_before_multiplication():
    """The interval heat flux [W/m²] equals the compiled mass flux times the face latent heat."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    from aragog.jax.phase import compute_fluxes, separation_law

    @jax.jit
    def mass_flux(x, peak, eos, params, mesh):
        """Return the mass flux [kg/m²/s] between adjacent cells."""
        law = separation_law(eos, params, mesh)
        return face_flux(law, x[:-1], x[1:], peak, xp=jnp)

    solver = _separation_solver(separation_heat='interval')
    eos, params, mesh = _jax_parts(solver)
    y = _profile(solver, np.linspace(0.35, 0.95, solver._n_stag))
    x = eos.melt_fraction(mesh.P_stag, y)
    mass = mass_flux(x, mesh.separation_peak, eos, params, mesh)
    expected = mass * eos.latent_heat(mesh.P_basic)[1:-1]
    result = compute_fluxes(y, 0.0, eos, params, mesh, np.zeros_like(y))
    assert np.count_nonzero(expected) == len(expected)
    np.testing.assert_array_equal(result.jgrav_heat[1:-1], expected)


@pytest.mark.parametrize('rheology', [False, True])
def test_the_numpy_search_takes_the_mass_flux_for_the_interval_heat(monkeypatch, rheology):
    """With the interval heat the numpy path searches the peak of the mass flux [kg/m²/s] and
    multiplies afterwards. A product can round 2 neighbouring values to 1 and move the peak."""
    solver = _separation_solver(rheology, separation_heat='interval')
    laws = []

    def search(law, n_faces):
        """Keep the law that the state searches."""
        laws.append(law)
        return peak_melt_fraction(law, n_faces)

    monkeypatch.setattr('aragog.solver.entropy_state.peak_melt_fraction', search)
    solver.dSdt(0.0, _profile(solver, np.linspace(0.35, 0.95, solver._n_stag)))
    mass, _ = _laws(solver, rheology)
    x = np.linspace(0.1, 0.9, 9)[:, None] * np.ones(solver._n_stag - 1)
    assert np.all(mass(x) > 0.0)
    np.testing.assert_array_equal(laws[-1](x), mass(x))
    melt = np.ravel(solver.state.phase_staggered.melt_fraction())
    flux = face_flux(mass, melt[:-1], melt[1:], solver.state._separation_peak)
    heat = np.ravel(solver.entropy_eos.latent_heat(_faces(solver)))
    np.testing.assert_array_equal(solver.state.jgrav_heat[1:-1], flux * heat)


@pytest.mark.parametrize('rheology', [False, True])
def test_the_jax_search_takes_the_mass_flux_for_the_interval_heat(monkeypatch, rheology):
    """With the interval heat the search of the peak and the stored law of the JAX path take the
    mass flux [kg/m²/s] in every bit, and never build a law of the heat flux. Without compilation
    each call runs the Python code."""
    jax = pytest.importorskip('jax')
    from aragog.jax import phase

    solver = _separation_solver(rheology, separation_heat='interval')
    eos, params, mesh = _jax_parts(solver)
    phase_heat = phase.PhaseParams.from_parameters(solver.parameters, separation_heat='phase')
    x = np.linspace(0.1, 0.9, 9)[:, None] * np.ones(solver._n_stag - 1)
    found, mass = (
        law(eos, params, mesh)(x) for law in (phase._upwind_law, phase.separation_law)
    )
    np.testing.assert_array_equal(found, mass)

    def refuse(*args, **kwargs):
        """Stand for the law of the heat flux [W/m²]."""
        raise AssertionError('law of the heat flux')

    monkeypatch.setattr(phase, 'heat_flux_law', refuse)
    with jax.disable_jit():
        found = phase.with_separation_peak(mesh, eos, params)
        assert (found.separation_table is None) is not rheology
        assert (found.separation_peak is None) is rheology
        with pytest.raises(AssertionError, match='law of the heat flux'):
            phase.with_separation_peak(mesh, eos, phase_heat)


@pytest.mark.parametrize(
    'mode, enabled, peak_heat, peak_enabled',
    [
        ('phase', False, 'interval', False),
        ('phase', True, 'interval', True),
        ('interval', False, 'phase', False),
        ('interval', True, 'phase', True),
        ('phase', True, 'phase', False),
        ('phase', False, 'phase', True),
    ],
)
def test_direct_flux_uses_the_peak_of_the_current_law(mode, enabled, peak_heat, peak_enabled):
    """The direct flux must ignore a peak or a viscosity table that was found for the other heat
    law, or with the solid rheology on where it is off now, or the reverse."""
    pytest.importorskip('jax')
    from aragog.jax.phase import compute_fluxes

    solver = _separation_solver(enabled or peak_enabled)
    solid = solver.parameters.phase_solid.rheology
    y = _profile(solver, np.where(np.arange(solver._n_stag) % 2, 0.35, 0.95))
    eos, params, mesh = _jax_parts(
        solver, separation_heat=mode, rheology=replace(solid, enabled=enabled)
    )
    _, other, foreign = _jax_parts(
        solver, separation_heat=peak_heat, rheology=replace(solid, enabled=peak_enabled)
    )

    def heat(phase_params, on_mesh):
        """Return the separation heat flux [W/m²] on the given mesh."""
        return compute_fluxes(y, 0.0, eos, phase_params, on_mesh, np.zeros_like(y)).jgrav_heat

    expected = heat(params, mesh)
    assert np.max(np.abs(expected - heat(other, foreign))) > 0
    np.testing.assert_allclose(heat(params, foreign), expected, rtol=1e-10, atol=0)
