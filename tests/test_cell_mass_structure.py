"""The mass of a mantle cell is the integral of the structure density over the cell.

The structure file of these tests holds a wet mantle: silicate of a density that differs from the
entropy tables by several per cent, plus water. The masses, powers and rates of the solver are
compared with integrals of the profile written here, not with the mesh of the solver.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.constants import Julian_year

from tests.conftest import EOS_DIR, entropy_eos_copy, needs_eos
from tests.test_entropy_solver_bc_dispatch_smoke import _build
from tests.test_subgrid_lid_solver import _heat

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600)]

R_CMB, R_SURF = 3.480e6, 6.371e6  # [m]
PROFILE = ('eos_radius', 'eos_pressure', 'eos_density', 'eos_gravity', 'eos_silicate_fraction')


def silicate_density(r):
    """Silicate density [kg/m^3] of the structure, curved in radius [m]."""
    x = (r - R_CMB) / (R_SURF - R_CMB)
    return 5300.0 - 1100.0 * x**2


def water_fraction(r, water):
    """Water mass fraction at radius ``r`` [m], rising outwards to ``water`` at the surface."""
    x = (r - R_CMB) / (R_SURF - R_CMB)
    return water * (0.5 + 0.5 * x)


def total_density(r, water):
    """Density [kg/m^3] of silicate and water together, at fixed silicate mass per volume."""
    return silicate_density(r) / (1.0 - water_fraction(r, water))


def write_structure(path, water=0.05, silicate_column=True, n=400, r=None):
    """Write the structure file: r, P, rho, g, T and, on request, the silicate mass fraction. The
    rows are at the radii ``r`` [m], or ``n`` equally spaced ones over the whole mantle."""
    r = np.linspace(R_CMB, R_SURF, n) if r is None else r
    fine = np.linspace(R_CMB, R_SURF, 20001)
    rho = total_density(fine, water)
    steps = 0.5 * (rho[1:] + rho[:-1]) * 9.81 * np.diff(fine)
    P = np.interp(r, fine, 1.0e5 + np.append(np.cumsum(steps[::-1])[::-1], 0.0))
    columns = [r, P, total_density(r, water), np.full(r.size, 9.81), np.full(r.size, 3000.0)]
    if silicate_column:
        columns.append(1.0 - water_fraction(r, water))
    np.savetxt(path, np.stack(columns, axis=1), fmt='%.17e')
    return path


def profile_masses(solver, water=0.05, density=total_density):
    """Mass [kg] of each cell of ``solver`` by a fine midpoint sum over the profile."""
    faces = solver._r_basic_flat
    dr = np.diff(faces) / 4000
    r = faces[:-1, None] + dr[:, None] * (np.arange(4000) + 0.5)
    return np.sum(4.0 * np.pi * r**2 * density(r, water), axis=1) * dr


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


@pytest.fixture
def wet_file(tmp_path):
    return write_structure(tmp_path / 'structure.dat')


def wet_solver(
    path,
    eos,
    core_bc='quasi_steady',
    inner_bc=None,
    heating=None,
    lid=False,
    mass=True,
    n_nodes=12,
):
    """A solver of ``n_nodes`` nodes on the structure file ``path``."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS

    if inner_bc is None:
        inner_bc = 2 if core_bc == 'quasi_steady' else 1
    p = _build(core_bc=core_bc, outer_bc=1, inner_bc=inner_bc, n_nodes=n_nodes, end_time=1.0)
    p = replace(
        p, mesh=replace(p.mesh, eos_method=2, eos_file=str(path), mass_coordinates=mass)
    )
    _heat(p, heating)
    p.boundary_conditions.subgrid_lid = lid
    if core_bc == 'core_module':
        p.boundary_conditions.core_module_params = CORE_MODULE_PARAMS
    p.boundary_conditions.normalize()
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(np.linspace(3050.0, 2950.0, s._n_stag))
    return s


def lid_state(s, thickness=300.0):
    """The start state of ``s`` with a lid of ``thickness`` [m] at the heat content of 1000 K."""
    y = s._S0.copy()
    y[-2:] = thickness, thickness * float(s._lid_hv.H(1000.0))
    return y


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('mass', [True, False], ids=['mass-spaced', 'radius-spaced'])
def test_the_cell_masses_are_the_integrals_of_the_structure_density(eos, wet_file, mass):
    """Each cell mass of the output is the profile integral over the cell to 1e-4, and their sum
    is the mantle mass. The table density gives masses that miss by more than 2 %."""
    s = wet_solver(wet_file, eos, mass=mass)
    s.solve()
    assert s.solution.status == 0, s.solution.message
    out = s.get_state()
    expected = profile_masses(s)
    table = np.asarray(eos.density(s._P_stag_flat, out.S_final)).ravel() * s._volume_flat
    assert np.abs(table / expected - 1.0).max() > 0.02
    np.testing.assert_allclose(out.mass_stag, expected, rtol=1e-4)
    np.testing.assert_allclose(out.rho_stag * out.vol, expected, rtol=1e-4)
    assert np.sum(out.mass_stag) == pytest.approx(out.M_mantle, rel=1e-10)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('core_bc', 'inner_bc'),
    [('quasi_steady', 2), ('quasi_steady', 1), ('energy_balance', 1), ('core_module', 1)],
)
def test_the_entropy_rate_is_the_cell_power_over_mass_and_temperature(
    eos, wet_file, core_bc, inner_bc
):
    """``m T dS/dt`` of each cell is the net inflow plus the tidal heat of its mass."""
    s = wet_solver(wet_file, eos, core_bc, inner_bc, heating='tidal')
    rate = np.asarray(s._dSdt_single(0.0, s._S0))[: s._n_stag] / Julian_year
    mass = profile_masses(s)
    T = np.ravel(s.state.phase_staggered.temperature())
    inflow = -np.diff(np.ravel(s.state.heat_flux) * s._area_flat)
    np.testing.assert_allclose(mass * T * rate, inflow + 3.0e-7 * mass, rtol=2e-4)


@needs_eos
@pytest.mark.physics_invariant
def test_the_core_and_the_bottom_cell_share_power_by_the_structure_mass(eos, wet_file):
    """The core-cooling flux splits the net power by the heat capacities of the core and of the
    bottom cell, whose capacity is its structure mass times ``c_p``."""
    s = wet_solver(wet_file, eos, 'quasi_steady', 1, heating='tidal')
    s._dSdt_single(0.0, s._S0)
    mass = profile_masses(s)[0]
    cell = mass * float(np.ravel(s.state.phase_staggered.heat_capacity())[0])
    area, flux = s._area_flat, np.ravel(s.state.heat_flux)
    net = flux[1] * area[1] - 3.0e-7 * mass
    expected = net / (1.0 + cell / (s._core_cap * s._core_tfac)) / area[0]
    assert flux[0] == pytest.approx(expected, rel=2e-4)


@needs_eos
@pytest.mark.physics_invariant
def test_the_cell_masses_stay_while_the_entropy_changes(eos, wet_file):
    """Between two structure updates the masses are fixed; the table density follows entropy."""
    s = wet_solver(wet_file, eos)
    masses, tables = [], []
    for S in (3050.0, 2400.0):
        s.set_initial_entropy(S)
        s.solve()
        assert s.solution.status == 0, s.solution.message
        out = s.get_state()
        masses.append(out.mass_stag)
        tables.append(np.ravel(eos.density(s._P_stag_flat, out.S_final)))
    assert np.abs(tables[1] / tables[0] - 1.0).max() > 0.02
    np.testing.assert_array_equal(masses[0], masses[1])


@needs_eos
@pytest.mark.physics_invariant
def test_the_compression_enthalpy_counts_the_masses_before_the_update(eos, wet_file):
    """A structure update that takes water away sums the enthalpy change over the old masses."""
    s = wet_solver(wet_file, eos)
    s.solve()
    assert s.solution.status == 0, s.solution.message
    S, P_old, old_mass = s.get_state().S_final, s._P_stag_flat.copy(), profile_masses(s)
    write_structure(wet_file, water=0.0)
    s.reset()
    h_new, h_old = (np.ravel(eos.specific_enthalpy(P, S)) for P in (s._P_stag_flat, P_old))
    change, delta_h = s._last_compression_J, h_new - h_old
    assert change == pytest.approx(np.dot(old_mass, delta_h), rel=1e-3)
    assert abs(change / np.dot(profile_masses(s, water=0.0), delta_h) - 1.0) > 0.01


@needs_eos
@pytest.mark.physics_invariant
def test_the_melt_fraction_and_heat_content_weigh_cells_by_mass(eos, wet_file):
    """The global melt fraction and the heat content change use the structure masses."""
    s = wet_solver(wet_file, eos)
    S_sol, S_liq = (
        np.ravel(f(s._P_stag_flat)) for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    s.set_initial_entropy(S_sol + np.linspace(0.2, 0.8, s._n_stag) * (S_liq - S_sol))
    s.solve()
    assert s.solution.status == 0, s.solution.message
    out, mass = s.get_state(), profile_masses(s)
    assert 0.05 < out.Phi_global < 0.95
    assert out.Phi_global == pytest.approx(np.dot(out.phi_stag, mass) / mass.sum(), rel=1e-4)
    h = np.ravel(eos.specific_enthalpy(s._P_stag_flat, out.S_final))
    assert out.E_state == out.E_state_cons == pytest.approx(np.dot(mass, h), rel=1e-4)
    start, end = np.full(s._n_stag, 3050.0), np.full(s._n_stag, 2950.0)
    path = np.linspace(3050.0, 2950.0, 4001)
    T = [
        np.trapezoid(np.ravel(eos.temperature(np.full(path.size, P), path)), path)
        for P in s._P_stag_flat
    ]
    assert s._step_heat_content(start, end) == pytest.approx(np.dot(mass, T), rel=3e-4)


@needs_eos
def test_the_melt_fraction_limit_starts_from_the_mass_weighted_mean(eos, wet_file):
    """A step with ``phi_step_cap`` ends when 1 cell has changed by the limit. The start mean of
    the mantle has mass weights: the plain mean of the cells is off by more than the limit."""
    s = wet_solver(wet_file, eos)
    cap = s.parameters.energy.phi_step_cap = 0.01
    S_sol, S_liq = (
        np.ravel(f(s._P_stag_flat)) for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    s.set_initial_entropy(S_sol + np.linspace(0.2, 0.8, s._n_stag) * (S_liq - S_sol))
    start, mass = np.ravel(eos.melt_fraction(s._P_stag_flat, s._S0)), profile_masses(s)
    assert abs(start.mean() - np.average(start, weights=mass)) > cap
    s.solve()
    out = s.get_state()
    assert np.abs(out.phi_stag - start).max() == pytest.approx(cap, rel=0.02)


def _jax_powers(s, rhs, t, y):
    """Powers [W] of the JAX callbacks ``rhs`` of ``s`` at ``t`` [yr] and the state ``y``."""
    from aragog.jax.solver import StepPowersAux

    aux = StepPowersAux(A_int=s._area_flat[-1], A_cmb=s._area_flat[0])
    return rhs.step_powers(np.array([t]), y[:, None], aux)[0]


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', ['numpy', 'jax'])
def test_radiogenic_power_stays_when_water_leaves_the_mantle(eos, wet_file, path):
    """The isotopes stay in the silicate: after a structure update that removes all water, the
    radiogenic power differs from the wet one by the decay alone, to 1e-10. The tidal power is
    per total mass and falls with the water."""
    if path == 'jax':
        pytest.importorskip('jax')
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs

    def powers(t):
        if path == 'numpy':
            return s._step_powers(t, s._S0)
        return _jax_powers(s, _factory_rhs(s, None)[0], t, s._S0)

    s = wet_solver(wet_file, eos, heating='radio_and_tidal')
    wet = powers(0.0)
    wet_mass = profile_masses(s).sum()
    write_structure(wet_file, water=0.0)
    s.reset()
    t = 5.0e8  # [yr], half of the half-life of the test isotope
    dry = powers(t)
    dry_mass = profile_masses(s, water=0.0).sum()
    assert dry_mass / wet_mass < 0.98
    for column in (2, 4):
        assert dry[column] / wet[column] == pytest.approx(0.5**0.5, rel=1e-10)
    for column in (3, 5):
        assert dry[column] == pytest.approx(3.0e-7 * dry_mass, rel=1e-4)
        assert wet[column] == pytest.approx(3.0e-7 * wet_mass, rel=1e-4)


@needs_eos
@pytest.mark.physics_invariant
def test_each_cell_heats_the_silicate_that_it_holds(eos, tmp_path):
    """With dry rock below and 30 % water above a boundary inside a cell, the radiogenic power
    of every cell is its own silicate mass times the heating; the mean fraction of the mantle
    misses by more than 10 %."""
    path = write_structure(tmp_path / 's.dat')
    table = np.loadtxt(path)
    edge = R_CMB + 0.4321 * (R_SURF - R_CMB)
    table[:, 5] = np.where(table[:, 0] < edge, 1.0, 0.7)
    np.savetxt(path, table, fmt='%.17e')
    s = wet_solver(path, eos, heating='radio', mass=False)
    s._dSdt_single(0.0, s._S0)
    power = np.ravel(s.state.heating_radio) * s._mass_flat
    heating = s.evaluator.radionuclides[0].get_heating(0.0)

    def silicate(r, water):
        return total_density(r, water) * np.interp(r, table[:, 0], table[:, 5])

    expected = heating * profile_masses(s, density=silicate)
    np.testing.assert_allclose(power, expected, rtol=1e-4)
    mean = s._mass_flat * expected.sum() / s._mass_flat.sum()
    assert np.abs(mean / expected - 1.0).max() > 0.1


@needs_eos
@pytest.mark.physics_invariant
def test_without_the_silicate_column_the_isotopes_fill_the_whole_mass(eos, tmp_path):
    """A structure file without the sixth column heats the total mass."""
    path = write_structure(tmp_path / 's.dat', silicate_column=False)
    s = wet_solver(path, eos, heating='radio')
    power = s._step_powers(0.0, s._S0)
    heating = s.evaluator.radionuclides[0].get_heating(0.0)
    assert power[2] == pytest.approx(heating * profile_masses(s).sum(), rel=1e-4)


@needs_eos
@pytest.mark.physics_invariant
def test_the_lid_and_the_fluid_fill_the_mass_of_the_top_cell(eos, wet_file):
    """The lid mass and the fluid mass sum to the top-cell mass at any lid thickness, so the
    heated mass and the entropy ledger do not depend on the lid."""
    s = wet_solver(wet_file, eos, heating='tidal', lid=True)
    mass = profile_masses(s)
    for thickness in (1.0, 300.0, 3000.0):
        powers = s._step_powers(0.0, lid_state(s, thickness))
        lid = s._lid_last
        fluid = mass[-1] * lid.V_fluid / s._volume_flat[-1]
        assert fluid + s._lid_area * lid.m_lid == pytest.approx(mass[-1], rel=1e-4)
        assert powers[3] == pytest.approx(3.0e-7 * mass.sum(), rel=1e-4)
        assert abs(powers[6]) <= 1e-12 * np.abs(powers[:6]).max()


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('core_bc', 'lid'),
    [
        ('quasi_steady', False),
        ('energy_balance', False),
        ('core_module', False),
        ('quasi_steady', True),
        ('core_module', True),
    ],
)
def test_the_jax_rates_equal_the_numpy_rates_on_a_wet_structure(wet_file, core_bc, lid):
    """The JAX right-hand side takes the same cell mass and silicate fraction: every rate agrees
    with NumPy to 1e-10, and so does every power of the energy ledger, with and without the lid
    and the core module."""
    pytest.importorskip('jax')
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

    tables = entropy_eos_copy(EOS_DIR, identity_alpha=core_bc == 'core_module')
    s = wet_solver(wet_file, tables, core_bc, heating='radio_and_tidal', lid=lid)
    rhs, _, _ = _factory_rhs(s, s.jax_lid_params() if lid else None)
    y = lid_state(s) if lid else s._S0.copy()
    got = _physical(rhs, s._build_nondim_scales())(y)
    want = np.asarray(s._dSdt_single(0.0, y))
    # the cells, and one by one the states of the core and the lid, which have other units
    for part in (slice(s._n_stag), *range(s._n_stag, y.size)):
        atol = 1e-13 * np.abs(want[part]).max()
        np.testing.assert_allclose(got[part], want[part], rtol=1e-10, atol=atol)
    powers, batch = s._step_powers(0.0, y), _jax_powers(s, rhs, 0.0, y)
    np.testing.assert_allclose(batch[:6], powers[:6], rtol=1e-10)
    assert abs(batch[6]) <= 1e-10 * np.abs(powers[:6]).max()


@needs_eos
@pytest.mark.physics_invariant
def test_the_residual_sees_a_source_that_the_rate_does_not_take(eos, wet_file, monkeypatch):
    """The energy residual compares the rate with the source powers, so a right-hand side that
    heats the water too leaves its excess in the residual."""
    from aragog.solver.entropy_state import EntropyState

    s = wet_solver(wet_file, eos, heating='radio')
    powers = s._step_powers(0.0, s._S0)
    assert abs(powers[6]) <= 1e-12 * np.abs(powers[:6]).max()
    rate = s.evaluator.radionuclides[0].get_heating(0.0)
    monkeypatch.setattr(EntropyState, 'heating', property(lambda q: np.full(s._n_stag, rate)))
    excess = rate * s._mass_flat.sum() - powers[2]
    assert excess > 0.02 * powers[2]
    assert s._step_powers(0.0, s._S0)[6] == pytest.approx(excess, rel=1e-6)


@needs_eos
def test_the_output_does_not_share_the_cell_volumes(eos, wet_file):
    """A caller that changes the volumes of an output leaves the solver as it was."""
    s = wet_solver(wet_file, eos)
    s.solve()
    assert s.solution.status == 0, s.solution.message
    volume = s.get_state().vol
    before = volume.copy()
    volume[:] = 0.0
    np.testing.assert_array_equal(s.get_state().vol, before)


@needs_eos
@pytest.mark.parametrize('shape', ['column', 'one', 'scalar', 'nodes'])
def test_the_jax_mesh_refuses_a_cell_array_of_another_shape(eos, wet_file, shape):
    """A cell array that would broadcast is refused, alone and when all have the same shape. The
    number of cells comes from the radii of the faces."""
    pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays

    mesh = MeshArrays.from_numpy_mesh(wet_solver(wet_file, eos).evaluator.mesh)
    n = mesh.volume.size
    bad = np.ones({'column': (n, 1), 'one': 1, 'scalar': (), 'nodes': n + 1}[shape])
    names = ('radii_stag', 'P_stag', 'volume', 'cell_density', 'silicate_fraction')
    changes = [{name: bad} for name in names]
    changes.append(dict.fromkeys(names, bad))
    for change in changes:
        with pytest.raises(ValueError, match='one value per cell'):
            replace(mesh, **change)


@pytest.mark.parametrize('bad', [0.0, -1000.0, float('nan'), float('inf')])
def test_a_refused_structure_file_leaves_the_settings(tmp_path, bad):
    """A density that is not positive and finite, or a bad silicate fraction, is refused, and
    the profile of the last good file stays."""
    from aragog.parser import read_structure_file

    path = write_structure(tmp_path / 's.dat', n=50)
    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    mesh = replace(mesh, eos_method=2, eos_file=str(path))
    read_structure_file(mesh)
    good = {k: v.copy() for k, v in vars(mesh).items() if k in PROFILE}
    assert len(good) == 5
    table = np.loadtxt(path)
    for column, match in ((2, 'density'), (5, 'silicate mass fraction')):
        broken = 1.1 * table
        broken[:, [0, 5]] = table[:, [0, 5]]
        broken[20, column] = bad
        np.savetxt(path, broken, fmt='%.17e')
        with pytest.raises(ValueError, match=match):
            read_structure_file(mesh)
        for name, value in good.items():
            np.testing.assert_array_equal(getattr(mesh, name), value)


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.one_of(
            st.floats(0.5, 1.0),
            st.floats(allow_nan=True, allow_infinity=True),
            st.sampled_from([0.0, -0.0, 1.0, 1.01, 1.02, float('nan'), float('inf')]),
        ),
        min_size=6,
        max_size=6,
    )
)
def test_the_silicate_column_is_read_or_refused(tmp_path_factory, column):
    """Any column with a value that is not a mass fraction is refused; a good one is stored."""
    from aragog.parser import read_structure_file

    path = tmp_path_factory.mktemp('column') / 's.dat'
    write_structure(path, n=6)
    table = np.loadtxt(path)
    table[:, 5] = column
    np.savetxt(path, table, fmt='%.17e')
    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    mesh = replace(mesh, eos_method=2, eos_file=str(path))
    good = np.all(np.isfinite(column)) and min(column) > 0.0 and max(column) <= 1.01
    if good:
        read_structure_file(mesh)
        np.testing.assert_array_equal(mesh.eos_silicate_fraction, column)
    else:
        with pytest.raises(ValueError, match='silicate mass fraction'):
            read_structure_file(mesh)


def _rows_with_a_gap(n, end, gap, stretch=1.0):
    """``n`` radii [m] of the mantle that stop ``gap`` times the row spacing at its ``end`` before
    that end. The lowest spacing is ``stretch`` times the highest."""
    steps = np.linspace(stretch, 1.0, n - 1)
    below, above = gap * steps[0] * (end == 'bottom'), gap * steps[-1] * (end == 'top')
    rows = below + np.append(0.0, np.cumsum(steps))
    return R_CMB + (R_SURF - R_CMB) * rows / (rows[-1] + above)


@pytest.mark.parametrize('end', ['bottom', 'top'])
@pytest.mark.parametrize(
    ('gap', 'refused'), [(0.0, False), (0.5, False), (0.999, False), (1.001, True), (5.0, True)]
)
def test_a_structure_file_must_reach_both_ends_of_the_mantle(tmp_path, end, gap, refused):
    """A file that stops more than 1 of its row spacings at an end of the mantle before that end
    is refused before any solve, and the profile of the last good file stays. The rows here are
    twice as far apart at the bottom as at the top."""
    from aragog.parser import read_structure_file

    path = write_structure(tmp_path / 's.dat', n=50)
    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    mesh = replace(mesh, eos_method=2, eos_file=str(path))
    read_structure_file(mesh)
    good = {name: getattr(mesh, name) for name in PROFILE}
    table = 0.99 * np.loadtxt(path)
    table[:, 0] = _rows_with_a_gap(len(table), end, gap, stretch=2.0)
    np.savetxt(path, table, fmt='%.17e')
    if refused:
        with pytest.raises(ValueError, match='does not reach'):
            read_structure_file(mesh)
        assert all(getattr(mesh, name) is value for name, value in good.items())
    else:
        read_structure_file(mesh)
        for name, column in zip(PROFILE, table[:, [0, 1, 2, 3, 5]].T):
            np.testing.assert_array_equal(getattr(mesh, name), column)


@pytest.mark.parametrize('end', ['bottom', 'top'])
def test_a_gap_of_exactly_one_row_spacing_is_accepted(tmp_path, end):
    """Rows that lack exactly the last one leave a gap equal to their spacing. The two numbers
    then differ by round-off, up or down with the number of rows; every such file is read."""
    from aragog.parser import read_structure_file

    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    for n in range(10, 60):
        path = write_structure(tmp_path / f'{n}.dat', r=_rows_with_a_gap(n, end, 1.0, 2.0))
        mesh = replace(mesh, eos_method=2, eos_file=str(path))
        read_structure_file(mesh)
        assert mesh.eos_radius.size == n


@pytest.mark.parametrize('row', [0, 20, -1])
@pytest.mark.parametrize('bad', ['nan', 'inf', '-inf', 'repeated', 'one row'])
def test_radii_that_are_not_finite_or_do_not_rise_are_refused(tmp_path, row, bad):
    """A radius that is no finite number or repeats another row is refused by name, as is a file
    of 1 row, and the profile of the last good file stays."""
    from aragog.parser import read_structure_file

    path = write_structure(tmp_path / 's.dat', n=50)
    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    mesh = replace(mesh, eos_method=2, eos_file=str(path))
    read_structure_file(mesh)
    good, table = mesh.eos_radius, np.loadtxt(path)
    if bad == 'one row':
        table = table[[row]]
    else:
        table[row, 0] = table[row - 1, 0] if bad == 'repeated' else float(bad)
    np.savetxt(path, table, fmt='%.17e')
    with pytest.raises(ValueError, match=r'the radii \(column 1\)'):
        read_structure_file(mesh)
    assert mesh.eos_radius is good


@needs_eos
@pytest.mark.parametrize('bad', ['gap', 'nan', 'three columns'])
def test_a_structure_update_with_a_bad_file_keeps_the_last_profile(eos, wet_file, bad):
    """``reset`` refuses the file, and all profile arrays of the settings stay."""
    s = wet_solver(wet_file, eos)
    good = {name: getattr(s.parameters.mesh, name) for name in PROFILE}
    table = np.loadtxt(wet_file)
    if bad == 'gap':
        table[:, 0] = _rows_with_a_gap(len(table), 'top', 1.5)
    elif bad == 'nan':
        table[-1, 0] = np.nan
    else:
        table = table[:, :3]
    np.savetxt(wet_file, table, fmt='%.17e')
    with pytest.raises(ValueError, match='structure.dat'):
        s.reset()
    assert all(getattr(s.parameters.mesh, name) is value for name, value in good.items())


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('end', ['bottom', 'top'])
def test_rows_at_the_cell_centres_book_no_compression(eos, tmp_path, end):
    """The same planet written with rows that stop half a row spacing before an end: the update
    keeps the pressures and books compression energy of the interpolation error only, 6e25 J
    (measured), 8 times less at twice the rows. A pressure held at the last row books 1.4e27 J
    or more."""
    path = write_structure(tmp_path / 's.dat', n=80)
    s = wet_solver(path, eos, n_nodes=120)
    s.solve()
    assert s.solution.status == 0, s.solution.message
    before = s._P_basic_flat.copy()
    write_structure(path, r=_rows_with_a_gap(80, end, 0.5))
    s.reset()
    np.testing.assert_allclose(s._P_basic_flat, before, atol=1e6)
    assert abs(s._last_compression_J) < 2e26


def test_a_structure_file_with_three_columns_is_refused(tmp_path):
    """A file without the gravity column is refused by name."""
    from aragog.parser import read_structure_file

    path = write_structure(tmp_path / 's.dat', n=6)
    np.savetxt(path, np.loadtxt(path)[:, :3])
    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    with pytest.raises(ValueError, match='at least 4 columns'):
        read_structure_file(replace(mesh, eos_method=2, eos_file=str(path)))


@pytest.mark.parametrize('text', ['true', 'x', ''])
def test_a_silicate_column_that_is_no_number_is_refused(tmp_path, text):
    """A word or a missing value in the column stops the read."""
    from aragog.parser import read_structure_file

    path = write_structure(tmp_path / 's.dat', n=6)
    rows = path.read_text().splitlines()
    rows[2] = ' '.join([*rows[2].split()[:5], text])
    path.write_text('\n'.join(rows))
    mesh = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2).mesh
    with pytest.raises(ValueError):
        read_structure_file(replace(mesh, eos_method=2, eos_file=str(path)))
