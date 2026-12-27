"""The heat that 1 kg of melt carries as it moves against crystals, on the real EOS tables.

Module under test: ``aragog.separation`` through the separation blocks of
``aragog.solver.entropy_state`` and ``aragog.jax.phase``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from aragog.separation import heat_of_moving_melt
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
)


def _ends_from_the_files(pressure):
    """T [K] and c_p [J/kg/K] of crystals at the solidus and of melt at the liquidus, and the
    entropy between the 2 boundaries [J/kg/K], read from the table files and not with the EOS."""

    def boundary(name):
        path = EOS_DIR / f'{name}_P-S.dat'
        scale = np.fromstring(path.read_text().split('\n')[4].strip('# '), sep=' ')
        return np.interp(pressure, *(np.loadtxt(path) * scale).T)

    def table(quantity, phase, entropy):
        path = EOS_DIR / f'{quantity}_{phase}.dat'
        header = path.read_text().split('\n')[:5]
        n_p, n_s = (int(n) for n in header[0].split()[2:4])
        p, s, value = (np.loadtxt(path) * np.fromstring(header[4].strip('# '), sep=' ')).T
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


def _law(s, rheology):
    """The numpy flux law of the last state: with solid rheology at its solid viscosity."""
    return s.state.separation_law(s.state._eta_eff_basic[1:-1] if rheology else None)


def _picked(law, below, above):
    """Melt fraction at which the flux law is lowest (melt fraction rises upward) or highest
    (falls) between the 2 cells of each face, from 4001 evenly spaced melt fractions."""
    grid = np.linspace(0.0, 1.0, 4001)[:, None]
    x = np.minimum(below, above) + grid * np.abs(above - below)
    flux = law(x)
    k = np.where(above >= below, flux.argmin(axis=0), flux.argmax(axis=0))
    return x[k, np.arange(below.size)]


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
    table files, to 1e-8, on every face. The 41 melt fractions from 0.75 to 0.95 lie on both sides
    of the peaks of the mass flux and of the heat flux."""
    s = _separation_solver(rheology)
    n, at = s._n_stag, _ends_from_the_files(_faces(s))
    for melt in np.linspace(0.75, 0.95, 41):
        s.dSdt(0.0, _profile(s, np.full(n, melt)))
        exact = _law(s, rheology)(np.full((1, n - 1), melt))[0] * _phase_heat(at, melt)
        np.testing.assert_allclose(s.state.jgrav_heat[1:-1], exact, rtol=1e-8)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
@pytest.mark.parametrize('pair', PAIRS)
def test_each_face_carries_the_heat_at_the_melt_fraction_of_its_flux(pair, rheology):
    """On every face between 2 cells the heat flux over the mass flux is the heat of the moving
    melt at the melt fraction that gave the mass flux: that of a cell to 1e-10, that of the peak
    of the law to 1e-4. The heat of the other cell is off by more than 1e-3 on some face. A face
    without mass flux carries exactly no heat."""
    s = _separation_solver(rheology)
    x = np.where(np.arange(s._n_stag) % 2 == 0, *pair)
    s.dSdt(0.0, _profile(s, x))
    mass, heat = (np.ravel(v)[1:-1] for v in (s.state._mass_flux, s.state.jgrav_heat))
    below, above, at = x[:-1], x[1:], _ends_from_the_files(_faces(s))
    picked, moves = _picked(_law(s, rheology), below, above), mass != 0.0
    cell = (picked == below) | (picked == above)
    ratio = heat[moves] / mass[moves]
    off = np.abs(ratio / _phase_heat(at, picked)[moves] - 1.0)
    assert np.all(off <= np.where(cell[moves], 1e-10, 1e-4)), off.max()
    other = np.where(picked == below, above, below)
    assert np.abs(ratio / _phase_heat(at, other)[moves] - 1.0).max() > 1e-3
    assert np.all(heat[~moves] == 0.0) and np.any(moves)
    assert np.all(np.sign(heat) == np.sign(mass))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('pair', [(0.8, 0.95), (0.6, 0.3), (0.2, 0.99)])
def test_the_heat_flux_has_the_slope_of_the_flux_times_the_heat(pair):
    """The slope of the JAX heat flux in the melt fraction of the cell that gave the mass flux is
    that of the numpy law times the heat from the table files, by central differences, to 1e-6;
    in the other cell it is 0. Without the slope of the heat it is off by more than 1e-3."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    from aragog.jax.phase import MeshArrays, PhaseParams, _separation_flux, with_separation_peak

    s = _separation_solver()
    x = np.where(np.arange(s._n_stag) % 2 == 0, *pair)
    s.dSdt(0.0, _profile(s, x))
    law, at, eos = _law(s, False), _ends_from_the_files(_faces(s)), entropy_eos_jax()
    below, above, params = x[:-1], x[1:], PhaseParams.from_parameters(s.parameters)
    picked, step = _picked(law, below, above), 1e-5
    from_cell = (picked == below) | (picked == above)
    lower, upper = law(np.array([picked - step, picked + step]))
    exact = upper * _phase_heat(at, picked + step) - lower * _phase_heat(at, picked - step)
    without = (upper - lower) * _phase_heat(at, picked)
    mesh = with_separation_peak(MeshArrays.from_numpy_mesh(s.evaluator.mesh), eos, params)

    def heat(cells):
        return _separation_flux(cells, mesh.separation_peak, eos, params, mesh)[1]

    slopes = jax.jacfwd(heat)([jnp.asarray(below), jnp.asarray(above)])
    slopes = np.array([np.diag(slope) for slope in slopes])
    of_picked = np.where(picked == below, *slopes)[from_cell]
    np.testing.assert_allclose(of_picked, exact[from_cell] / (2.0 * step), rtol=1e-6)
    assert np.all(np.where(picked == below, *slopes[::-1])[from_cell] == 0.0)
    assert np.abs(without / exact - 1.0)[from_cell].max() > 1e-3


@pytest.mark.physics_invariant
def test_the_interval_setting_carries_the_heat_of_the_whole_interval():
    """With ``separation_heat = 'interval'`` the heat flux is the mass flux times
    ``latent_heat(P)``, bit for bit. The mass flux and the mixing flux are the same with both
    settings, and the default is ``'phase'``: at least 10 % less heat on every face."""
    default, phase, whole = (
        _separation_solver(mixing=True, **kw)
        for kw in ({}, {'separation_heat': 'phase'}, {'separation_heat': 'interval'})
    )
    n = default._n_stag
    y = _profile(default, np.linspace(0.2, 0.9, n))
    for s in (default, phase, whole):
        s.dSdt(0.0, y)
    mass = np.ravel(whole.state._mass_flux)
    for s in (default, phase):
        np.testing.assert_array_equal(np.ravel(s.state._mass_flux), mass)
        np.testing.assert_array_equal(s.state._jmix_heat, whole.state._jmix_heat)
    assert np.abs(whole.state._jmix_heat).max() > 0.0
    np.testing.assert_array_equal(default.state.jgrav_heat, phase.state.jgrav_heat)
    latent = np.ravel(whole.state.phase_basic.latent_heat())
    np.testing.assert_array_equal(np.ravel(whole.state.jgrav_heat), mass * latent)
    moves = mass != 0.0
    assert moves.sum() == n - 1
    ratio = np.ravel(phase.state.jgrav_heat)[moves] / (mass * latent)[moves]
    assert np.all((ratio > 0.0) & (ratio < 0.9))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['phase', 'interval'])
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
def test_both_paths_give_the_same_heat_flux(mode, rheology):
    """On every face the mass flux and the heat flux of separation of the JAX path equal those of
    the numpy path to 1e-10 and their ratio, the heat of 1 kg, to 1e-12, for cells on both sides
    of the peak. Both are exactly 0 on the same faces, those where a phase is missing. In the total
    heat flux of the JAX path the separation part is that same flux."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    import aragog.jax.phase as module

    s = _separation_solver(rheology, separation_heat=mode)
    n, eos = s._n_stag, entropy_eos_jax()
    params = module.PhaseParams.from_parameters(s.parameters)
    assert params.separation_heat == mode
    mesh = module.MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    mesh = module.with_separation_peak(mesh, eos, params)
    off = module.PhaseParams.from_parameters(s.parameters, grav_sep=False)
    rate = jax.jit(module.compute_fluxes)
    for pair in (*PAIRS, (0.0, 0.5), (0.5, 1.0)):
        y = _profile(s, np.where(np.arange(n) % 2 == 0, *pair))
        s.dSdt(0.0, y)
        x, mass, heat = s.state._phi_sep_stag, s.state._mass_flux[1:-1], s.state._jgrav_heat
        solid = [jnp.log10(s.state._eta_eff_basic[1:-1])] if rheology else []
        peak = mesh.separation_peak
        if rheology:
            peak = module.peak_of_stored_law(mesh.separation_table, *solid)
        cells = [x[:-1], x[1:], *solid]
        found = np.asarray(module._separation_flux(cells, peak, eos, params, mesh))
        np.testing.assert_allclose(found, [mass, heat[1:-1]], rtol=1e-10)
        moves = mass != 0.0
        assert np.count_nonzero(moves) == (n - 1 if 0.0 not in pair and 1.0 not in pair else 4)
        ratio = found[1][moves] / found[0][moves]
        np.testing.assert_allclose(ratio, (heat[1:-1] / mass)[moves], rtol=1e-12)
        with_flux, without = (rate(y, 0.0, eos, p, mesh, np.zeros(n)) for p in (params, off))
        part = np.asarray(with_flux.heat_flux - without.heat_flux)
        total = np.abs(np.asarray(with_flux.heat_flux)).max()
        np.testing.assert_allclose(part, heat, rtol=0, atol=1e-12 * total)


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
    last crystals. ``initialize`` then stops and names the pressure. The unchanged table and the
    ``'interval'`` setting pass."""

    def build(**energy):
        s = _separation_solver(**energy)
        table = s.entropy_eos._tables['heat_capacity_melt']
        table['interp'].values[...] *= scale
        s.initialize()

    if scale == 1.0:
        build()
        return
    build(separation_heat='interval')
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
    from tests.test_cmb_closure_ledger import _jax_args

    s = _separation_solver()
    surface = s.parameters.boundary_conditions  # a constant heat loss needs no surface state
    surface.outer_boundary_condition, surface.outer_boundary_value = 4, 100.0
    eos, _, mesh, walls, heating, _ = _jax_args(s)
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


def test_a_factory_with_the_other_heat_is_refused():
    """The JAX right-hand side of a solver must carry the same heat as its numpy path."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    s = _separation_solver(separation_heat='interval')
    params = PhaseParams.from_parameters(s.parameters)
    s._check_jax_factory_width(params)
    other = PhaseParams.from_parameters(s.parameters, separation_heat='phase')
    with pytest.raises(ValueError, match='separation_heat'):
        s._check_jax_factory_width(other)
