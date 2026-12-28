"""The mantle pressures follow the surface pressure between 2 structure solves.

Module under test: ``aragog.mesh.pressure_eos.UserDefinedEOS`` with ``mesh.gas_pressure_now``, and
the solver on it. Invariants: every node moves by the change of the surface pressure since the
solve, the core-mantle boundary too; masses, radii, gravity and dP/dr stay; no node lies below the
surface pressure; the core budget keeps the pressure of the solve.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aragog.mesh import Mesh, derive_core_density_from_mesh
from aragog.parser import _MeshParameters, read_structure_file
from tests.conftest import write_ps_table
from tests.test_cell_mass_structure import R_CMB, R_SURF, write_structure
from tests.test_entropy_solver_bc_dispatch_smoke import _build

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

BAR = 1.0e5  # [Pa]
P_REF = 2.5e8 / 3.0  # surface pressure of the solve [Pa]; its decimal form needs 17 digits
RHO, CP, ALPHA = 4000.0, 1500.0, 3.0e-5  # material of the tables [kg/m^3, J/(kg K), 1/K]


def set_surface_pressure(path, pressure, line='# surface_pressure_Pa = {:.17g}\n'):
    """Put the structure file ``path`` under the gas pressure ``pressure`` [Pa], as a solve at
    fixed masses does, with ``line`` at its end."""
    table = np.loadtxt(path)
    table[:, 1] += pressure - table[-1, 1]
    np.savetxt(path, table, fmt='%.17e')
    with open(path, 'a') as f:
        f.write(line.format(pressure))
    return path


@pytest.fixture
def solved(tmp_path):
    """A structure file that was solved at the surface pressure ``P_REF``."""
    return set_surface_pressure(write_structure(tmp_path / 'structure.dat'), P_REF)


def mesh_of(path, now=None, **changes):
    """The mesh on the structure file ``path`` while the surface pressure is ``now`` [Pa]."""
    p = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2, n_nodes=30)
    fields = dict(eos_method=2, eos_file=str(path), gas_pressure_now=now, **changes)
    return Mesh(replace(p, mesh=replace(p.mesh, **fields)))


def write_constant_tables(folder):
    """Entropy tables of one material with constant density, heat capacity and expansivity:
    ``T = 3000 K exp((S - 3000)/c_p + alpha P/(rho c_p))``."""
    P, S = np.arange(0.0, 1.5e11, 1.0e8), np.linspace(1000.0, 4000.0, 61)
    T = 3000.0 * np.exp((S - 3000.0) / CP + ALPHA * P[:, None] / (RHO * CP))
    one = np.ones_like(T)
    values = {
        'temperature': T,
        'density': RHO * one,
        'heat_capacity': CP * one,
        'thermal_exp': ALPHA * one,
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


def solver_of(path, eos, now, core_bc='quasi_steady', n_nodes=30):
    """A molten mantle on the structure file ``path`` with the surface pressure ``now`` [Pa]; its
    start state stands for the end of a call."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS

    inner = 2 if core_bc == 'quasi_steady' else 1
    p = _build(core_bc=core_bc, outer_bc=1, inner_bc=inner, n_nodes=n_nodes)
    fields = dict(eos_method=2, eos_file=str(path), gas_pressure_now=now)
    p = replace(p, mesh=replace(p.mesh, **fields))
    if core_bc == 'core_module':
        p.boundary_conditions.core_module_params = CORE_MODULE_PARAMS
    p.boundary_conditions.normalize()
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(np.linspace(3050.0, 2950.0, s._n_stag))
    s._solution = SimpleNamespace(y=s._S0[:, None], t=np.zeros(1))
    return s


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
    return np.ravel(s.entropy_eos.temperature(s._P_stag_flat, s._S0[: s._n_stag]))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'change', [1.0e8, 1.0e9, -5.0e7], ids=['+1 kbar', '+10 kbar', '-500 bar']
)
@pytest.mark.parametrize('mass', [True, False], ids=['mass-spaced', 'radius-spaced'])
def test_every_node_moves_by_the_change_of_the_surface_pressure(solved, change, mass):
    """The core-mantle boundary, the cells and the surface all move by the same pressure; the
    masses, the radii and the slope dP/dr do not move. A shift that fades with depth, one that
    leaves out the core-mantle boundary, or one with the wrong sign fails."""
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


def test_no_change_of_the_surface_pressure_changes_no_bit(solved, tmp_path):
    """The pressures equal those without the option bit by bit when the surface pressure is that
    of the solve, also for a surface node that the solve left at 0 Pa."""
    empty_top = np.loadtxt(solved)
    empty_top[-1, 1] = 0.0
    padded = tmp_path / 'padded.dat'
    np.savetxt(padded, empty_top, fmt='%.17e')
    with open(padded, 'a') as f:
        f.write(f'# surface_pressure_Pa = {P_REF:.17g}\n')
    for path in (solved, padded):
        today, same = mesh_of(path), mesh_of(path, P_REF)
        np.testing.assert_array_equal(same.basic_pressure, today.basic_pressure)
        np.testing.assert_array_equal(same.staggered_pressure, today.staggered_pressure)
        assert np.any(mesh_of(path, P_REF + 1.0).basic_pressure != today.basic_pressure)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('now', [101325.0, 0.0, P_REF - 1.0, P_REF + 1.0e8])
def test_no_node_lies_below_the_surface_pressure(solved, now):
    """A surface node that the solve left at 0 Pa takes the surface pressure once that moves, and a
    mantle that lost its gas has no negative pressure."""
    table = np.loadtxt(solved)
    table[-1, 1] = 0.0
    np.savetxt(solved, table, fmt='%.17e')
    with open(solved, 'a') as f:
        f.write(f'# surface_pressure_Pa = {P_REF:.17g}\n')
    mesh = mesh_of(solved, now)
    assert mesh.basic_pressure[-1, 0] == now
    assert np.min(mesh.staggered_pressure) >= now
    inner = np.ravel(mesh.basic_pressure)[:-1]
    assert np.all(np.diff(inner) < 0.0)
    assert inner[0] - mesh_of(solved).basic_pressure[0, 0] == pytest.approx(
        now - P_REF, rel=1e-6
    )


def test_the_line_of_the_surface_pressure_leaves_the_other_readers_alone(solved):
    """The last line gives the pressure of the solve to the last bit, and the core density and the
    table are read as from a file without the line."""
    mesh = _MeshParameters(R_SURF, R_CMB, 30, 'constant', 1.0e4, gas_pressure_now=0.0)
    mesh.eos_file = str(solved)
    read_structure_file(mesh)
    assert mesh.eos_surface_pressure == P_REF
    assert np.loadtxt(solved).shape == (400, 6)
    m_core = 1.9e24
    assert derive_core_density_from_mesh(str(solved), m_core) == pytest.approx(
        m_core / (4.0 / 3.0 * np.pi * R_CMB**3), rel=1e-12
    )
    # a file that a later solve writes without the line does not keep the old value
    np.savetxt(solved, np.loadtxt(solved), fmt='%.17e')
    read_structure_file(mesh)
    assert mesh.eos_surface_pressure is None


def test_a_file_without_the_line_keeps_its_pressures_and_warns_once(
    constant_eos, tmp_path, caplog
):
    """Without the pressure of the solve no change is known: the pressures stay those of the file,
    and 1 warning names the missing line over several rows."""
    path = write_structure(tmp_path / 'old.dat')
    today = mesh_of(path)
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        s = solver_of(path, constant_eos, 1.0e8)
        works = [next_row(s, now) for now in (2.0e8, 3.0e8)]
    np.testing.assert_array_equal(s._P_basic_flat, np.ravel(today.basic_pressure))
    assert works == [0.0, 0.0]
    assert sum('surface_pressure_Pa' in r.getMessage() for r in caplog.records) == 1


BAD = st.one_of(
    st.booleans(),
    st.text(max_size=5),
    st.sampled_from([float('nan'), float('inf'), float('-inf')]),
    st.floats(max_value=-5e-324, allow_nan=False),
)


@given(now=BAD)
@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_a_surface_pressure_that_is_no_pressure_is_refused(solved, now):
    """A truth value, a text, NaN, an infinity and a negative number are no surface pressure."""
    with pytest.raises(ValueError, match='gas_pressure_now'):
        mesh_of(solved, now)
    assert mesh_of(solved, 0).basic_pressure[-1, 0] == pytest.approx(0.0, abs=1.0)


@given(
    text=st.sampled_from(
        ['nan', 'inf', '-inf', '-1.0', '-1e-300', 'true', '', '1 bar', '1e5 2e5']
    )
)
@settings(
    max_examples=20, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
def test_a_line_that_holds_no_pressure_is_refused(solved, text):
    """A damaged value in the last line stops the read and leaves the arrays of the last file."""
    mesh = _MeshParameters(R_SURF, R_CMB, 30, 'constant', 1.0e4, gas_pressure_now=0.0)
    mesh.eos_file = str(solved)
    read_structure_file(mesh)
    before = mesh.eos_pressure
    good = solved.read_text()
    try:
        solved.write_text(good.rpartition('#')[0] + f'# surface_pressure_Pa = {text}\n')
        with pytest.raises(ValueError, match='surface_pressure_Pa'):
            read_structure_file(mesh)
    finally:
        solved.write_text(good)
    assert mesh.eos_pressure is before
    assert mesh.eos_surface_pressure == P_REF


@given(ref=st.floats(0.0, 2.0e10), now=st.floats(0.0, 2.0e10))
@settings(
    max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@pytest.mark.physics_invariant
def test_the_surface_and_the_core_boundary_move_alike_for_every_pressure(solved, ref, now):
    """For every pair of surface pressures up to 200 kbar the surface node has the pressure of now
    and the core-mantle boundary moves by the difference."""
    set_surface_pressure(solved, ref)
    at_solve, mesh = mesh_of(solved), mesh_of(solved, now)
    assert mesh.basic_pressure[-1, 0] == pytest.approx(now, abs=1.0)
    moved = mesh.basic_pressure[0, 0] - at_solve.basic_pressure[0, 0]
    assert moved == pytest.approx(now - ref, abs=1.0e-3)


@pytest.mark.physics_invariant
def test_two_steps_and_a_solve_count_each_pressure_once(solved, constant_eos):
    """2 rows with 500 bar more gas each add 1,000 bar and not 1,500. A solve at + 1,100 bar then
    adds only the last 100 bar. The work is 27,500 J/kg in all, dP/rho, and not 52,500 J/kg."""
    s = solver_of(solved, constant_eos, P_REF)
    start = s._P_stag_flat.copy()
    work = [next_row(s, P_REF + step * 500.0 * BAR) for step in (1, 2)]
    np.testing.assert_allclose(s._P_stag_flat - start, 1000.0 * BAR, rtol=1e-6)
    set_surface_pressure(solved, P_REF + 1100.0 * BAR)
    work.append(next_row(s, P_REF + 1100.0 * BAR))
    np.testing.assert_allclose(s._P_stag_flat - start, 1100.0 * BAR, rtol=1e-6)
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
    """The core budget is built with the pressure of the solve, so more gas builds no new one,
    while the rock at the core-mantle boundary has the pressure of now; the next solve builds the
    core again."""
    s = solver_of(solved, constant_eos, P_REF, core_bc='core_module')
    budget, p_cmb = s._core_module_budget, float(s._P_basic_flat[0])
    assert s.structure_pressure_cmb == p_cmb == budget.profiles.p_cmb
    for step in (1, 2, 3):
        next_row(s, P_REF + step * 1.0e8)
        assert s._core_module_budget is budget
        assert s.structure_pressure_cmb == p_cmb
        assert s._P_basic_flat[0] - p_cmb == pytest.approx(step * 1.0e8, rel=1e-6)
    set_surface_pressure(solved, P_REF + 3.0e8)
    next_row(s, P_REF + 3.0e8)
    assert s.structure_pressure_cmb == s._P_basic_flat[0]
    assert s._core_module_budget.profiles.p_cmb == pytest.approx(p_cmb + 3.0e8, rel=1e-9)
