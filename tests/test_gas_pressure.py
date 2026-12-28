"""The mantle pressures follow the surface pressure between 2 structure solves.

Module under test: ``aragog.mesh.pressure_eos.UserDefinedEOS`` with ``mesh.gas_pressure_now``, and
the solver on it. Invariants: every node moves by the change of the surface pressure since the
solve, the core-mantle boundary too; masses, radii, gravity and dP/dr stay; no node lies below the
surface pressure; the core budget keeps the pressure of the solve.
"""

from __future__ import annotations

import copy
import gzip
import logging
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aragog.config.mesh import MeshConfig
from aragog.mesh import Mesh, derive_core_density_from_mesh
from aragog.parser import _MeshParameters, read_structure_file
from tests.conftest import write_ps_table
from tests.test_cell_mass_structure import R_CMB, R_SURF, write_structure
from tests.test_entropy_solver_bc_dispatch_smoke import _build

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

BAR = 1.0e5  # [Pa]
P_REF = 2.5e8 / 3.0  # surface pressure of the solve [Pa]; its decimal form needs 17 digits
RHO, CP, ALPHA = 4000.0, 1500.0, 3.0e-5  # material of the tables [kg/m^3, J/(kg K), 1/K]
LAST_LINE = 'surface_pressure_Pa = {:.17g}'
MESH = (R_SURF, R_CMB, 30, 'constant', 1.0e4)  # radii [m], nodes, mixing length, core density

many = settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def write_solve(path, source, pressure=P_REF, top=None):
    """Write the structure ``source`` to ``path`` as a solve at the surface pressure ``pressure``
    [Pa] and fixed masses gives it; ``top`` [Pa] replaces the pressure of the last row."""
    table = np.loadtxt(source)
    table[:, 1] += pressure - table[-1, 1]
    if top is not None:
        table[-1, 1] = top
    np.savetxt(path, table, fmt='%.17e', footer=LAST_LINE.format(pressure))
    return path


@pytest.fixture
def bare(tmp_path):
    """A structure file without the surface pressure of its solve; gravity falls with radius."""
    table = np.loadtxt(write_structure(tmp_path / 'bare.dat'))
    table[:, 3] = np.linspace(10.7, 9.8, len(table))
    np.savetxt(tmp_path / 'bare.dat', table, fmt='%.17e')
    return tmp_path / 'bare.dat'


@pytest.fixture
def solved(bare, tmp_path):
    """A structure file that was solved at the surface pressure ``P_REF``."""
    return write_solve(tmp_path / 'structure.dat', bare)


@pytest.fixture
def padded(bare, tmp_path):
    """The file of ``solved`` with 0 Pa in its surface row."""
    return write_solve(tmp_path / 'padded.dat', bare, top=0.0)


def parameters(path, now, core_bc='quasi_steady', n_nodes=30, **mesh):
    """Settings of a mantle on the structure file ``path`` at the surface pressure ``now`` [Pa]."""
    inner = 2 if core_bc == 'quasi_steady' else 1
    p = _build(core_bc=core_bc, outer_bc=1, inner_bc=inner, n_nodes=n_nodes)
    fields = dict(eos_method=2, eos_file=str(path), gas_pressure_now=now)
    return replace(p, mesh=replace(p.mesh, **{**fields, **mesh}))


def mesh_of(path, now=None, **mesh):
    return Mesh(parameters(path, now, **mesh))


def write_constant_tables(folder):
    """Entropy tables of one material with constant density, heat capacity and expansivity:
    ``T = 3000 K exp((S - 3000)/c_p + alpha P/(rho c_p))``, up to 150 GPa."""
    P, S = np.linspace(0.0, 1.5e11, 751), np.linspace(1000.0, 4000.0, 61)
    T = 3000.0 * np.exp((S - 3000.0) / CP + ALPHA * P[:, None] / (RHO * CP))
    values = {
        'temperature': T,
        'density': np.full_like(T, RHO),
        'heat_capacity': np.full_like(T, CP),
        'thermal_exp': np.full_like(T, ALPHA),
        'adiabat_temp_grad': ALPHA * T / (RHO * CP),
    }
    for phase in ('solid', 'melt'):
        for name, value in values.items():
            write_ps_table(folder / f'{name}_{phase}.dat', P, S, value)
    for name, s in (('solidus', 1100.0), ('liquidus', 1200.0)):
        (folder / f'{name}_P-S.dat').write_text(
            f'# 5 2\n#\n#\n#\n# 1 1\n{P[0]} {s}\n{P[-1]} {s}\n'
        )
    return folder


@pytest.fixture(scope='module')
def constant_eos(tmp_path_factory):
    from aragog.eos.entropy import EntropyEOS

    return EntropyEOS(write_constant_tables(tmp_path_factory.mktemp('constant')))


def start(p, eos):
    """A molten mantle with the settings ``p``; its start state stands for the end of a call."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS

    if p.boundary_conditions.core_bc == 'core_module':
        p.boundary_conditions.core_module_params = CORE_MODULE_PARAMS
    p.boundary_conditions.normalize()
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(np.linspace(3050.0, 2950.0, s._n_stag))
    s._solution = SimpleNamespace(y=s._S0[:, None], t=np.zeros(1))
    return s


def solver_of(path, eos, now, core_bc='quasi_steady', n_nodes=30, **mesh):
    return start(parameters(path, now, core_bc, n_nodes, **mesh), eos)


def next_row(s, now):
    """Move ``s`` to the surface pressure ``now`` [Pa] as a coupled row does; return the work of
    the pressure per mantle mass [J/kg]."""
    entropy = s.entropy_staggered[:, -1].copy()
    s.parameters.mesh.gas_pressure_now = now
    s.reset()
    s.set_initial_entropy(entropy)
    s._solution = SimpleNamespace(y=s._S0[:, None], t=np.zeros(1))
    return s._last_compression_J / np.sum(s._mass_flat)


def temperature(s):
    """Temperature [K] of each cell from the phase evaluator that the heat equation reads."""
    s.state.update(s._S0[: s._n_stag], 0.0)
    return np.ravel(s.state.phase_staggered.temperature()).copy()


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'change', [1.0e8, 1.0e9, -5.0e7], ids=['+1 kbar', '+10 kbar', '-500 bar']
)
@pytest.mark.parametrize('mass', [True, False], ids=['mass-spaced', 'radius-spaced'])
def test_every_node_moves_by_the_change_of_the_surface_pressure(solved, change, mass):
    """The core-mantle boundary, the cells and the surface all move by the same pressure; the
    masses, the radii and the slope dP/dr do not move. A shift that fades with depth, one that
    scales with the gravity, one that leaves out the core-mantle boundary, or one with the wrong
    sign fails."""
    at_solve = mesh_of(solved, mass_coordinates=mass)
    now = mesh_of(solved, P_REF + change, mass_coordinates=mass)
    for name in ('basic_pressure', 'staggered_pressure'):
        moved = getattr(now, name) - getattr(at_solve, name)
        np.testing.assert_allclose(moved, change, rtol=1e-6)  # round-off of 1e11 Pa is 2e-5 Pa
    assert now.basic_pressure[-1, 0] == pytest.approx(P_REF + change, abs=1.0)
    np.testing.assert_array_equal(now.basic.radii, at_solve.basic.radii)
    np.testing.assert_array_equal(
        now.staggered_effective_density, at_solve.staggered_effective_density
    )
    slope = [np.gradient(m.basic_pressure[:, 0], m.basic.radii[:, 0]) for m in (now, at_solve)]
    np.testing.assert_allclose(*slope, rtol=1e-9)


def test_no_change_of_the_surface_pressure_changes_no_bit(solved, padded, bare):
    """The pressures equal those without the option bit by bit when the surface pressure is that
    of the solve, also for a surface node that the solve left at 0 Pa. Without the option the last
    line changes no pressure."""
    for path in (solved, padded):
        today, same = mesh_of(path), mesh_of(path, P_REF)
        np.testing.assert_array_equal(same.basic_pressure, today.basic_pressure)
        np.testing.assert_array_equal(same.staggered_pressure, today.staggered_pressure)
        assert np.any(mesh_of(path, P_REF + 1.0).basic_pressure != today.basic_pressure)
    np.savetxt(bare, np.loadtxt(solved), fmt='%.17e')
    np.testing.assert_array_equal(mesh_of(solved).basic_pressure, mesh_of(bare).basic_pressure)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('now', [101325.0, 0.0, P_REF - 1.0, P_REF + 1.0e8])
@pytest.mark.parametrize('cell', [0.0, 10.0], ids=['uniform', '10 m surface cell'])
def test_no_node_lies_below_the_surface_pressure(padded, now, cell):
    """A surface node that the solve left at 0 Pa takes the surface pressure once that moves, a
    thin cell below it too, and a mantle that lost its gas has no negative pressure."""
    at_solve = mesh_of(padded, surface_cell_thickness=cell)
    mesh = mesh_of(padded, now, surface_cell_thickness=cell)
    assert mesh.basic_pressure[-1, 0] == now
    assert min(np.min(mesh.staggered_pressure), np.min(mesh.basic_pressure)) >= now
    if cell:  # without the lower bound the thin cell and its lower face stay below the gas
        for node in (at_solve.staggered_pressure[-1, 0], at_solve.basic_pressure[-2, 0]):
            assert node + now - P_REF < now - 1.0e7
    inner = np.ravel(mesh.basic_pressure)
    assert np.all(np.diff(inner[inner > now]) < 0.0)
    assert inner[0] - at_solve.basic_pressure[0, 0] == pytest.approx(now - P_REF, rel=1e-6)


def test_the_line_of_the_surface_pressure_leaves_the_other_readers_alone(solved, bare):
    """The last line gives the pressure of the solve to the last bit, and the core density and the
    table are read as from a file without the line."""
    mesh = _MeshParameters(*MESH, eos_file=str(solved))
    read_structure_file(mesh)
    assert mesh.eos_surface_pressure == P_REF
    assert np.loadtxt(solved).shape == (400, 6)
    m_core = 1.9e24
    assert derive_core_density_from_mesh(str(solved), m_core) == pytest.approx(
        m_core / (4.0 / 3.0 * np.pi * R_CMB**3), rel=1e-12
    )
    # a file that a later solve writes without the line does not keep the old value
    mesh.eos_file = str(bare)
    read_structure_file(mesh)
    assert mesh.eos_surface_pressure is None


def test_a_compressed_file_and_a_path_object_give_the_same_mesh(solved):
    """The file can be compressed, and its name a text or a ``Path``."""
    packed = solved.with_suffix('.dat.gz')
    packed.write_bytes(gzip.compress(solved.read_bytes()))
    now = P_REF + 1.0e8
    want = mesh_of(solved, now).basic_pressure
    for name in (str(packed), packed, solved):
        np.testing.assert_array_equal(mesh_of('', now, eos_file=name).basic_pressure, want)


@pytest.mark.parametrize('when', ['before', 'after'])
def test_the_file_is_read_once(solved, monkeypatch, when):
    """The profile and its last line come from one read, so a solve that replaces the file just
    before or just after the table is taken from it cannot mix 2 solves."""
    mesh, loadtxt = _MeshParameters(*MESH, eos_file=str(solved)), np.loadtxt

    def read_and_replace(*args, **kwargs):
        monkeypatch.undo()
        table = loadtxt(*args, **kwargs) if when == 'after' else None
        write_solve(solved, solved, 2.0 * P_REF)
        return loadtxt(*args, **kwargs) if table is None else table

    monkeypatch.setattr(np, 'loadtxt', read_and_replace)
    read_structure_file(mesh)
    assert mesh.eos_pressure[-1] == pytest.approx(P_REF, rel=1e-12)
    assert mesh.eos_surface_pressure == P_REF


def test_a_pressure_that_is_set_after_the_read_moves_the_first_mesh(solved, caplog):
    """A caller can set the surface pressure after the file is read: the first mesh follows it
    as the next ones do."""
    p = parameters(solved, None)
    p.mesh.gas_pressure_now = P_REF + 1.0e8
    first = Mesh(p).basic_pressure
    np.testing.assert_array_equal(first, mesh_of(solved, P_REF + 1.0e8).basic_pressure)
    assert first[-1, 0] == pytest.approx(P_REF + 1.0e8, abs=1.0)


def test_a_file_without_the_line_keeps_its_pressures_and_warns_once(constant_eos, bare, caplog):
    """Without the pressure of the solve no change is known: the pressures stay those of the file,
    and 1 warning names the missing line over several rows. The Adams-Williamson mesh reads no
    file and gives no warning."""
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        solver_of('', constant_eos, 1.0e8, eos_method=1)
        assert not [r for r in caplog.records if 'surface_pressure_Pa' in r.getMessage()]
        s = solver_of(bare, constant_eos, 1.0e8)
        works = [next_row(s, now) for now in (2.0e8, 3.0e8)]
    np.testing.assert_array_equal(s._P_basic_flat, np.ravel(mesh_of(bare).basic_pressure))
    assert works == [0.0, 0.0]
    assert sum('surface_pressure_Pa' in r.getMessage() for r in caplog.records) == 1


BAD = st.one_of(
    st.booleans(),
    st.text(max_size=5),
    st.sampled_from([float('nan'), float('inf'), float('-inf'), 10**400]),
    st.floats(max_value=-5e-324, allow_nan=False),
)


@given(now=BAD)
@many
def test_a_surface_pressure_that_is_no_pressure_is_refused(solved, now):
    """A truth value, a text, NaN, an infinity, a number beyond any float and a negative number
    are no surface pressure: the settings refuse them, and so does the mesh for a value that is
    set later."""
    fields = dict(zip(('outer_radius', 'inner_radius', 'number_of_nodes'), MESH))
    fields.update(mixing_length_profile='constant', core_density=1.0e4)
    for settings_class in (_MeshParameters, MeshConfig):
        with pytest.raises(ValueError, match='gas_pressure_now'):
            settings_class(**fields, gas_pressure_now=now)
    p = parameters(solved, 0)
    assert Mesh(p).basic_pressure[-1, 0] == pytest.approx(0.0, abs=1.0)
    p.mesh.gas_pressure_now = now
    with pytest.raises(ValueError, match='gas_pressure_now'):
        Mesh(p)


@pytest.mark.parametrize('kind', [np.float32, np.float16, np.int64, Fraction])
def test_the_number_type_of_the_surface_pressure_does_not_matter(bare, tmp_path, kind):
    """A change is taken in double precision: 500 Pa less than 100 kbar counts for a 4 byte
    float, and a half precision 0 does not overflow."""
    now = kind(0) if kind is np.float16 else kind(10**10)
    path = write_solve(tmp_path / 'high.dat', bare, 1.0e10 + 500.0)
    mesh = mesh_of(path, now)
    np.testing.assert_array_equal(mesh.basic_pressure, mesh_of(path, float(now)).basic_pressure)
    assert mesh.basic_pressure.dtype == np.float64
    moved = mesh.basic_pressure[0, 0] - mesh_of(path).basic_pressure[0, 0]
    assert moved == pytest.approx(float(now) - 1.0e10 - 500.0, abs=1.0e-3)


@pytest.mark.parametrize(
    'line',
    [f'# surface_pressure_Pa = {v}' for v in ('nan', '-inf', '-1.0', '', '1 bar', '1e5 2e5')]
    + [f'# surface_pressure_Pa{v}' for v in (' 1e5', ': 1e5', '# = 1e5', ' # = 1e5')],
)
def test_a_line_that_holds_no_pressure_is_refused(solved, tmp_path, line):
    """A damaged last line stops the read and leaves the arrays of the last file."""
    mesh = _MeshParameters(*MESH, eos_file=str(solved))
    read_structure_file(mesh)
    names = [name for name in vars(mesh) if name.startswith('eos_') and name != 'eos_file']
    before = [getattr(mesh, name) for name in names]
    damaged = tmp_path / 'damaged.dat'
    damaged.write_text(solved.read_text().rpartition('#')[0] + line + '\n')
    mesh.eos_file = str(damaged)
    with pytest.raises(ValueError, match='surface_pressure_Pa'):
        read_structure_file(mesh)
    assert len(names) >= 6 and mesh.eos_surface_pressure == P_REF
    assert all(getattr(mesh, name) is old for name, old in zip(names, before))


@pytest.mark.parametrize(
    'line, pressure',
    [
        ('#surface_pressure_Pa\t=\t1e5', 1.0e5),
        ('# previous_surface_pressure_Pa = 1e5', None),
        ('# end of the profile', None),
    ],
)
def test_the_last_line_is_known_by_its_whole_name(solved, tmp_path, line, pressure):
    """Any space around the name and the = is allowed, and a line of another name is a comment."""
    path = tmp_path / 'other.dat'
    path.write_text(solved.read_text().rpartition('#')[0] + line + '\n')
    mesh = _MeshParameters(*MESH, eos_file=str(path))
    read_structure_file(mesh)
    assert mesh.eos_surface_pressure == pressure


@given(ref=st.floats(0.0, 2.0e10), now=st.floats(0.0, 2.0e10))
@many
@pytest.mark.physics_invariant
def test_the_surface_and_the_core_boundary_move_alike_for_every_pressure(
    bare, tmp_path, ref, now
):
    """For every pair of surface pressures up to 200 kbar the surface node has the pressure of now
    and the core-mantle boundary moves by the difference."""
    path = write_solve(tmp_path / 'any.dat', bare, ref)
    at_solve, mesh = mesh_of(path), mesh_of(path, now)
    assert mesh.basic_pressure[-1, 0] == pytest.approx(now, abs=1.0)
    moved = mesh.basic_pressure[0, 0] - at_solve.basic_pressure[0, 0]
    assert moved == pytest.approx(now - ref, abs=1.0e-3)


def test_a_pressure_above_the_tables_is_refused(solved, constant_eos):
    """The tables end at 150 GPa. More gas than that leaves room for stops the solver, because
    the rock above the end of a table would get a temperature that is too low."""
    room = constant_eos.P_max - mesh_of(solved).basic_pressure[0, 0]
    s = solver_of(solved, constant_eos, P_REF + 0.99 * room)
    assert s._P_basic_flat[0] < constant_eos.P_max
    with pytest.raises(ValueError, match='gas_pressure_now.*entropy tables'):
        next_row(s, P_REF + 1.01 * room)


@pytest.mark.parametrize('grid', ['basic_pressure', 'staggered_pressure'])
@pytest.mark.parametrize('table', ['temperature_melt', 'density_solid'])
def test_each_node_and_each_table_counts_for_the_end_of_the_tables(
    solved, constant_eos, grid, table
):
    """The nodes and the cells must both stay below the end of the shortest table, here 146 GPa
    of the 150 GPa of the others."""
    s = solver_of(solved, constant_eos, P_REF)
    s.parameters.mesh.gas_pressure_now = P_REF + 1.0
    s.entropy_eos = copy.copy(constant_eos)
    short = constant_eos._tables[table]
    s.entropy_eos._tables = {
        **constant_eos._tables,
        table: {**short, 'P': short['P'][:-20]},
    }
    mesh = SimpleNamespace(basic_pressure=np.array([1.45e11]), staggered_pressure=1.45e11)
    s._check_gas_pressure(mesh)
    setattr(mesh, grid, np.array([1.47e11]))
    with pytest.raises(ValueError, match='tables end at 1.46'):
        s._check_gas_pressure(mesh)


@pytest.mark.physics_invariant
def test_a_refused_pressure_leaves_the_solver_as_it_was(solved, constant_eos):
    """After a pressure beyond the tables the next row counts its work from the last accepted
    pressure: 25,000 J/kg for 1 kbar, and not the fall from the refused one."""
    s = solver_of(solved, constant_eos, P_REF)
    before = s._P_stag_flat.copy()
    with pytest.raises(ValueError, match='entropy tables'):
        next_row(s, P_REF + 1.0e11)
    np.testing.assert_array_equal(s._P_stag_flat, before)
    assert next_row(s, P_REF + 1.0e8) == pytest.approx(25000.0, rel=1e-6)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('excess', [0.0, 1.0e8], ids=['at the gas', '1 kbar above the gas'])
def test_the_start_entropy_of_the_command_line_belongs_to_the_surface_pressure(
    bare, tmp_path, constant_eos, excess
):
    """A run that starts at 3000 K has 3000 K at the surface node under the gas of now, not under
    the gas of the settings key ``surface_pressure``, which gives 3015 K for 10 kbar. That node
    can lie above the pressure of the gas when the solve left it there."""
    from aragog.cli import _derive_initial_entropy_from_config

    solved = write_solve(tmp_path / 'structure.dat', bare, top=P_REF + excess)
    for now in (P_REF, P_REF + 1.0e9):
        s = solver_of(solved, constant_eos, now)
        assert s._P_basic_flat[-1] == pytest.approx(now + excess, rel=1e-12)
        s.parameters.initial_condition.surface_temperature = 3000.0
        entropy = _derive_initial_entropy_from_config(s)
        top = constant_eos.temperature_scalar(float(s._P_basic_flat[-1]), entropy)
        assert top == pytest.approx(3000.0, abs=0.01)
    s.parameters.mesh.gas_pressure_now = None
    entropy = _derive_initial_entropy_from_config(s)
    assert constant_eos.temperature_scalar(0.0, entropy) == pytest.approx(3000.0, abs=0.01)


@pytest.mark.physics_invariant
def test_two_steps_and_a_solve_count_each_pressure_once(solved, constant_eos):
    """2 rows with 500 bar more gas each add 1,000 bar and not 1,500. A solve at + 1,100 bar then
    adds only the last 100 bar. The work is 27,500 J/kg in all, dP/rho, and not 52,500 J/kg."""
    s = solver_of(solved, constant_eos, P_REF)
    at_start = s._P_stag_flat.copy()
    work = [next_row(s, P_REF + step * 500.0 * BAR) for step in (1, 2)]
    np.testing.assert_allclose(s._P_stag_flat - at_start, 1000.0 * BAR, rtol=1e-6)
    write_solve(solved, solved, P_REF + 1100.0 * BAR)
    work.append(next_row(s, P_REF + 1100.0 * BAR))
    np.testing.assert_allclose(s._P_stag_flat - at_start, 1100.0 * BAR, rtol=1e-6)
    np.testing.assert_allclose(work, [12500.0, 12500.0, 2500.0], rtol=1e-6)
    assert next_row(s, P_REF + 1100.0 * BAR) == 0.0


@pytest.mark.physics_invariant
def test_a_pulse_of_gas_leaves_no_heat(solved, constant_eos):
    """1,000 bar of gas that come and go warm the mantle by 1.5 K and cool it again: the entropy
    does not change, the temperature comes back to 1e-6 K and the work sums to 0."""
    s = solver_of(solved, constant_eos, P_REF)
    S, T = s._S0.copy(), temperature(s)
    up = next_row(s, P_REF + 1000.0 * BAR)
    warm = temperature(s) / T
    np.testing.assert_allclose(warm, np.exp(ALPHA * 1000.0 * BAR / (RHO * CP)), rtol=1e-6)
    down = next_row(s, P_REF)
    np.testing.assert_array_equal(s._S0, S)
    np.testing.assert_allclose(temperature(s), T, rtol=0.0, atol=1e-6)
    assert up == pytest.approx(25000.0, rel=1e-6)
    assert up + down == pytest.approx(0.0, abs=1e-3)


@pytest.mark.physics_invariant
def test_the_core_keeps_the_pressure_of_the_solve(solved, constant_eos):
    """The core budget is built with the pressure of the solve, also by a solver that starts under
    more gas, so more gas builds no new one, while the rock at the core-mantle boundary has the
    pressure of now; the next solve builds the core again."""
    p_cmb = float(mesh_of(solved).basic_pressure[0, 0])
    s = solver_of(solved, constant_eos, P_REF + 5.0e8, core_bc='core_module')
    budget = s._core_module_budget
    assert s.structure_pressure_cmb == p_cmb == budget.profiles.p_cmb
    assert s._P_basic_flat[0] - p_cmb == pytest.approx(5.0e8, rel=1e-6)
    for step in (1, 2, 3):
        next_row(s, P_REF + step * 1.0e8)
        assert s._core_module_budget is budget
        assert s.structure_pressure_cmb == p_cmb
        assert s._P_basic_flat[0] - p_cmb == pytest.approx(step * 1.0e8, rel=1e-6)
    write_solve(solved, solved, P_REF + 3.0e8)
    next_row(s, P_REF + 3.0e8)
    assert s.structure_pressure_cmb == s._P_basic_flat[0]
    assert s._core_module_budget.profiles.p_cmb == pytest.approx(p_cmb + 3.0e8, rel=1e-9)
