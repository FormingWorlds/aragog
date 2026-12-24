"""Validation of the surface temperature above a stable layer: a top cell of constant entropy over
cooling cells, 34,400 yr of a coupled run, and a conductive shell in radiative balance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.constants import Julian_year, Stefan_Boltzmann

from aragog.eos.entropy import EntropyEOS
from aragog.mesh import Mesh
from aragog.solver.entropy_solver import EntropySolver

from .conftest import EOS_DIR, entropy_eos_copy, legend_outside, needs_eos, write_ps_table
from .test_phi_step_cap_armed_smoke import _build_mushy_parameters

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

S_0 = 3300.0  # entropy of the column at the start [J/kg/K]; mush at the centre of the top cell
RATE = 5.0e-3  # fall of the entropy below the top cell [J/kg/K/yr]
TOL = 1.0e-3  # [K]


def _at(table, P, S):
    return float(np.ravel(table(P, S))[0])


def _cooled_below(eos, years):
    """A CVODE call in which the top cell exchanges no heat and every cell below it loses heat at
    ``RATE``: no surface flux, no conduction, and no convection through the stable top face."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=24, end_time=years)
    p.boundary_conditions.outer_boundary_condition = 4
    p.boundary_conditions.outer_boundary_value = 0.0
    p.energy.conduction, p.energy.phi_step_cap, p.energy.tidal = False, 0.0, True
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    sink = -RATE / Julian_year * np.ravel(eos.temperature(s._P_stag_flat, np.full(23, S_0)))
    sink[-1] = 0.0
    p.energy.tidal_array = sink  # [W/kg]
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(np.full(23, S_0))
    s.solve()
    return s, s.get_state()


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_surface_keeps_its_temperature_while_the_cell_below_cools(validation_plot):
    """At fixed pressure dT = (T / c_p) dS, so a top cell of constant entropy has a constant
    surface temperature, whatever happens below it. The extrapolation of the top 2 cells to the
    surface warms it by D T / c_p with D the half step, 0.85 K after 2000 yr."""
    eos, rows = entropy_eos_copy(EOS_DIR), []
    for years in (250.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0, 1750.0, 2000.0):
        s, out = _cooled_below(eos, years)
        mesh, S = s.evaluator.mesh, np.asarray(out.S_final)
        P = float(np.ravel(mesh.basic_pressure)[-1])
        T_0, c_p = _at(eos.temperature, P, S_0), _at(eos.heat_capacity, P, S_0)
        assert S[-1] == pytest.approx(S_0, abs=1e-6)
        assert S[-2] - S_0 == pytest.approx(-RATE * years, rel=1e-2)
        assert out.T_magma == pytest.approx(T_0, abs=TOL)
        # The extrapolated surface misses the target by D T / c_p.
        S_x = float(mesh.quantity_at_basic_nodes(S)[-1])
        warm = _at(eos.temperature, P, S_x) - T_0
        assert warm == pytest.approx((S_x - S_0) * T_0 / c_p, rel=0.01)
        assert warm > 100 * TOL
        rows.append((years, S[-1] - S_0, S[-2] - S_0, out.T_magma - T_0, warm))

    def figure():
        import matplotlib.pyplot as plt

        # Differences at round-off depend on the platform; the plot shows 1e-5 J/kg/K and K.
        t, top_cell, below, T_s, T_x = np.round([(0.0,) * 5, *rows], 5).T + 0.0
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.0, 6.0), sharex=True)
        top.plot(t, top_cell, 'o-', ms=4, label='top cell')
        top.plot(t, below, 's-', ms=4, label='cell below')
        top.set(ylabel=r'$\Delta S$ [J/kg/K]')
        bottom.plot(t, T_s, 'o-', ms=4, label='Aragog')
        bottom.plot(t, T_x, 's--', ms=4, label='extrapolated')
        bottom.set(xlabel='time [yr]', ylabel=r'surface $\Delta T$ [K]')
        for ax in (top, bottom):
            legend_outside(fig, ax)
        return fig

    validation_plot(figure, 'surface_node_stable_layer')


RUN = Path(__file__).parent / 'validation' / 'data' / 'surface_node_stable_layer_run.npz'
PROPERTIES = ('temperature', 'heat_capacity', 'density', 'thermal_exp', 'adiabat_temp_grad')


def _write_tables(folder, P, phases, boundaries):
    """Tables of the 2 ``phases`` (name: entropy grid, values per property) and the phase
    ``boundaries`` (name: pressure, entropy) in the layout that ``EntropyEOS`` reads."""
    for phase, (S, values) in phases.items():
        for name in PROPERTIES:
            write_ps_table(folder / f'{name}_{phase}.dat', P, S, values[name])
    for name, (P_b, S_b) in boundaries.items():
        rows = '\n'.join(f'{p:.17g} {s:.17g}' for p, s in zip(P_b, S_b))
        (folder / f'{name}_P-S.dat').write_text(f'# 5 {len(P_b)}\n#\n#\n#\n# 1 1\n{rows}\n')
    return EntropyEOS(folder)


def _run_mesh(run):
    """The mesh of the coupled run, from its structure file (radius, pressure, density, g)."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=80, end_time=1.0)
    m, profile = p.mesh, run['structure'].T
    m.eos_method, m.eos_file, m.mass_coordinates = 2, 'structure', True
    m.eos_radius, m.eos_pressure, m.eos_density, m.eos_gravity = profile
    m.inner_radius, m.outer_radius = float(run['r_cmb']), float(profile[0, -1])
    m.surface_cell_thickness, m.cmb_cell_thickness = 'uniform', 3000.0
    return Mesh(p)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_surface_of_a_coupled_run_follows_its_top_cell(tmp_path, validation_plot):
    """34,400 yr of a PROTEUS run in which melt and crystals separate below the top cell, from
    the same start with this rule and with a line through the top 2 cells. The stored entropy of
    every cell, the mesh of the run and the corner of its entropy tables give the T_magma of both
    runs, and only the run with the rule changes its surface as T(P_s, S) of the top cell."""
    run = np.load(RUN)
    eos = _write_tables(
        tmp_path,
        run['P'],
        {
            phase: (run[f'S_{phase}'], {name: run[f'{name}_{phase}'] for name in PROPERTIES})
            for phase in ('solid', 'melt')
        },
        {name: (run[f'{name}_P'], run[f'{name}_S']) for name in ('solidus', 'liquidus')},
    )
    mesh = _run_mesh(run)
    P = float(np.ravel(mesh.basic_pressure)[-1])
    assert mesh.top_ratio == pytest.approx(0.9751, abs=1e-4)
    surface = {
        'rule': lambda S: mesh.entropy_at_basic_nodes(S)[-1],
        'line': lambda S: mesh.quantity_at_basic_nodes(S)[-1],
    }
    change, cell = {}, {}
    for arm, node in surface.items():
        S, T_run = run[f'{arm}_S'], run[f'{arm}_T_magma']
        T = np.array([_at(eos.temperature, P, node(row)) for row in S])
        np.testing.assert_allclose(T, T_run, rtol=0.0, atol=1e-3)
        T_cell = np.array([_at(eos.temperature, P, row[-1]) for row in S])
        change[arm], cell[arm] = T_run - T_run[0], T_cell - T_cell[0]
    np.testing.assert_allclose(change['rule'], cell['rule'], rtol=0.0, atol=0.1)
    # The line warms the surface although its top cell cools.
    assert np.all(change['line'][1:] - cell['line'][1:] > 0.1)
    assert change['line'][-1] > 2.0 and cell['line'][-1] < 0.0
    # Stored values: the solver residual of the run with the rule is not the larger one.
    residual = {arm: np.abs(run[f'{arm}_step_residual'][1:]).sum() for arm in surface}
    assert residual['rule'] <= residual['line'] < 1e-15 * np.abs(run['line_dE'][1:]).sum()

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        for arm, style, label in (('rule', 'o-', 'Aragog'), ('line', 's--', 'extrapolated')):
            t = (run[f'{arm}_time'] - run[f'{arm}_time'][0]) / 1e3
            ax.plot(t, change[arm], style, ms=4, label=label)
        t = (run['rule_time'] - run['rule_time'][0]) / 1e3
        ax.plot(t, cell['rule'], 'x', ms=8, label='top cell')
        ax.set(xlabel='time [kyr]', ylabel=r'surface $\Delta T$ [K]')
        legend_outside(fig, ax)
        return fig

    validation_plot(figure, 'surface_node_coupled_run')


T_SHELL = 1600.0  # [K]
ALPHA = 4.0e-5  # thermal expansivity [1/K]
C_P = 1000.0  # [J/kg/K]
RHO = 4000.0  # [kg/m^3]
G = 9.81  # gravity [m/s^2]
R_OUT, DEPTH = 6.371e6, 2.5e5  # outer radius and thickness of the shell [m]


def _shell_entropy(P):
    """Entropy at the shell temperature, dS = -(alpha/rho) dP along an isotherm [J/kg/K]."""
    return 1000.0 - ALPHA / RHO * np.asarray(P)


@pytest.fixture(scope='module')
def constant_property_eos(tmp_path_factory):
    """Tables of a solid with constant alpha, c_p and rho:
    T = T_SHELL exp((S - S(P, T_SHELL)) / c_p)."""
    d = tmp_path_factory.mktemp('constant_property_eos')
    P, S = np.linspace(0.0, 1.0e10, 21), np.arange(850.0, 1051.0)
    T = T_SHELL * np.exp((S[None, :] - _shell_entropy(P)[:, None]) / C_P)
    tables = {
        'temperature': T,
        'heat_capacity': np.full_like(T, C_P),
        'density': np.full_like(T, RHO),
        'thermal_exp': np.full_like(T, ALPHA),
        'adiabat_temp_grad': ALPHA * T / (RHO * C_P),
    }
    edges = {'solidus': (P, np.full(P.size, 3000.0)), 'liquidus': (P, np.full(P.size, 4000.0))}
    return _write_tables(d, P, {phase: (S, tables) for phase in ('solid', 'melt')}, edges)


def _shell(eos, n_cells, depth, years=1.0, inflow=None):
    """A conductive shell of the thickness ``depth`` [m] at T_SHELL and its start entropy; mode 1
    with surroundings at T_SHELL, or mode 4 with the ``inflow`` [W/m^2] of heat."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=n_cells + 1, end_time=years)
    p.mesh.outer_radius, p.mesh.inner_radius = R_OUT, R_OUT - depth
    p.mesh.mass_coordinates = False
    p.mesh.surface_density, p.mesh.gravitational_acceleration = RHO, G
    p.mesh.adiabatic_bulk_modulus = 1.0e15  # [Pa]; constant density to 1e-5
    bc = p.boundary_conditions
    bc.equilibrium_temperature = T_SHELL
    if inflow is not None:
        bc.outer_boundary_condition, bc.outer_boundary_value = 4, -inflow
    p.energy.convection, p.energy.phi_step_cap = False, 0.0
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    return s, _shell_entropy(s._P_stag_flat)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_conductive_shell_in_radiative_balance_has_a_cold_surface_of_first_order(
    constant_property_eos, validation_plot
):
    """The known limit of the surface node. In an isothermal hydrostatic shell dS/dr = alpha g > 0,
    so the surface node at the entropy of a top cell with its centre at depth L is at
    T exp(-alpha g L / c_p) in place of T: too cold by an error that halves with the cell. A line
    through the top 2 cells is exact here."""
    rows = []
    for n_cells in (4, 8, 16, 32):
        s, S = _shell(constant_property_eos, n_cells, DEPTH)
        assert np.ravel(constant_property_eos.temperature(s._P_stag_flat, S)) == pytest.approx(
            T_SHELL, abs=0.05
        )
        s.dSdt(0.0, S)
        T_s = float(np.ravel(s.state.top_temperature)[0])
        L = R_OUT - float(s._r_stag_flat[-1])
        exact = T_SHELL * np.exp(-ALPHA * G * L / C_P)
        assert T_s - T_SHELL == pytest.approx(exact - T_SHELL, rel=0.01)
        grey_body = Stefan_Boltzmann * (exact**4 - T_SHELL**4)  # heat flows in [W/m^2]
        assert np.ravel(s.state.heat_flux)[-1] == pytest.approx(grey_body, rel=0.01)
        S_x = float(s.evaluator.mesh.quantity_at_basic_nodes(S)[-1])
        T_x = _at(constant_property_eos.temperature, 0.0, S_x)
        assert T_x == pytest.approx(T_SHELL, abs=0.01)
        rows.append((L, T_s - T_SHELL, T_x - T_SHELL))
    L, error, _ = np.array(rows).T
    assert error[:-1] / error[1:] == pytest.approx(2.0, rel=0.02)

    def figure():
        import matplotlib.pyplot as plt

        L, cold, line = np.array(rows).T
        x = np.linspace(0.0, 1.05 * L[0], 100)
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ax.plot(x / 1e3, T_SHELL * np.expm1(-ALPHA * G * x / C_P), label='exact law')
        ax.plot(L / 1e3, cold, 'o', ms=5, label='Aragog')
        ax.plot(L / 1e3, line, 's', ms=5, mfc='none', label='extrapolated')
        ax.set(xlabel='depth of the top cell centre [km]', ylabel='surface error [K]')
        legend_outside(fig, ax)
        return fig

    validation_plot(figure, 'surface_node_conductive_shell')


@pytest.mark.physics_invariant
def test_a_conductive_shell_in_mode_1_settles_with_a_warm_top_cell(constant_property_eos):
    """The grey body brings the surface back to the temperature of the surroundings, so the error
    of the surface node moves to the top cell, which ends too warm by the same amount."""
    s, S = _shell(constant_property_eos, 4, DEPTH, years=100.0)
    s.parameters.solver.rtol, s.parameters.solver.atol = 1e-9, 1e-8  # for the last heat flow
    s.set_initial_entropy(S)
    s.solve()
    out = s.get_state()
    L = R_OUT - float(s._r_stag_flat[-1])
    warm = T_SHELL * np.expm1(ALPHA * G * L / C_P)  # 19.8 K
    T_cell = _at(constant_property_eos.temperature, s._P_stag_flat[-1], out.S_final[-1])
    assert out.T_magma == pytest.approx(T_SHELL, abs=0.01)
    assert T_cell - T_SHELL == pytest.approx(warm, rel=0.01)
    # Heat still flows in; the grey body gives it from the last 1.6e-4 K.
    assert np.ravel(s.state.heat_flux)[-1] == pytest.approx(-0.15, abs=0.02)


@pytest.mark.physics_invariant
def test_heat_into_a_conductive_shell_leaves_a_cold_surface_of_first_order(
    constant_property_eos,
):
    """A constant flux F into a half space warms its surface by 2 F sqrt(kappa t / pi) / k, the
    superposition of the flux k dT / sqrt(pi kappa t) after a step dT of the surface temperature
    (Turcotte and Schubert 2014, eq. 4.116). The surface node lacks the temperature step over
    half a cell, at most F dr / (2 k) plus that of the isothermal shell, and the error halves with
    the cell. The line through the top 2 cells is of second order."""
    flux, k, years, depth = 0.1, 4.0, 1.0e5, 1.0e5  # [W/m^2], [W/m/K], [yr], [m]
    exact = 2.0 * flux / k * np.sqrt(k / (RHO * C_P) * years * Julian_year / np.pi)
    error, line = [], []
    for n_cells in (100, 200, 400):
        s, S = _shell(constant_property_eos, n_cells, depth, years, inflow=flux)
        s.set_initial_entropy(S)
        s.solve()
        out, L = s.get_state(), 0.5 * depth / n_cells
        error.append(out.T_magma - T_SHELL - exact)
        largest = flux * L / k + (T_SHELL + exact) * ALPHA * G * L / C_P
        assert -largest < error[-1] < -0.8 * largest
        # The entropy of the top cell at the surface pressure; its own pressure adds 0.08 K or more.
        T_cell = T_SHELL * np.exp((out.S_final[-1] - _shell_entropy(0.0)) / C_P)
        assert out.T_magma == pytest.approx(T_cell, abs=0.01)
        assert (T_SHELL + exact) * ALPHA * G * L / C_P > 0.05
        S_x = float(s.evaluator.mesh.quantity_at_basic_nodes(out.S_final)[-1])
        line.append(_at(constant_property_eos.temperature, 0.0, S_x) - T_SHELL - exact)
    ratio = np.divide(error[:-1], error[1:])
    assert np.all((ratio > 1.8) & (ratio < 2.1))
    assert np.divide(line[:-1], line[1:]) == pytest.approx(4.0, abs=0.6)
