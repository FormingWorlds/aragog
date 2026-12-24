"""Validation of the surface temperature above a stable layer: a top cell of constant entropy over
cooling cells, and a conductive shell in radiative balance."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import Julian_year

from aragog.eos.entropy import EntropyEOS
from aragog.solver.entropy_solver import EntropySolver

from .conftest import EOS_DIR, entropy_eos_copy, legend_outside, needs_eos, write_ps_table
from .test_phi_step_cap_armed_smoke import _build_mushy_parameters

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

S_0 = 3300.0  # entropy of the column at the start [J/kg/K]; mush at the surface pressure
RATE = 5.0e-3  # fall of the entropy below the top cell [J/kg/K/yr]
TOL = 1.0e-3  # [K]


def _at(table, P, S):
    return float(np.ravel(table(P, S))[0])


def _extrapolated(mesh, S):
    """Surface entropy from a line through the top 2 cells [J/kg/K]."""
    return S[-1] + 0.5 * mesh.top_ratio * (S[-1] - S[-2])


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
        S_x = _extrapolated(mesh, S)
        warm = _at(eos.temperature, P, S_x) - T_0
        assert warm == pytest.approx((S_x - S_0) * T_0 / c_p, rel=0.01)
        assert warm > 100 * TOL
        rows.append((years, S[-1] - S_0, S[-2] - S_0, out.T_magma - T_0, warm))

    def figure():
        import matplotlib.pyplot as plt

        t, top_cell, below, T_s, T_x = np.array([(0.0,) * 5, *rows]).T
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


T_SHELL, ALPHA, C_P, RHO, G = (
    1600.0,
    4.0e-5,
    1000.0,
    4000.0,
    9.81,
)  # K, 1/K, J/kg/K, kg/m3, m/s2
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
    for phase in ('solid', 'melt'):
        for name, values in tables.items():
            write_ps_table(d / f'{name}_{phase}.dat', P, S, values)
    for name, s0 in (('solidus', 3000.0), ('liquidus', 4000.0)):
        rows = '\n'.join(f'{p:.17g} {s0:.17g}' for p in P)
        (d / f'{name}_P-S.dat').write_text(f'# 5 {P.size}\n#\n#\n#\n# 1 1\n{rows}\n')
    return EntropyEOS(d)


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
        p = _build_mushy_parameters(solver_method='cvode', n_nodes=n_cells + 1)
        p.mesh.outer_radius, p.mesh.inner_radius = R_OUT, R_OUT - DEPTH
        p.mesh.mass_coordinates = False
        p.mesh.surface_density, p.mesh.gravitational_acceleration = RHO, G
        p.mesh.adiabatic_bulk_modulus = 1.0e15  # [Pa]; constant density to 1e-5
        p.boundary_conditions.equilibrium_temperature = T_SHELL
        p.energy.convection = False
        s = EntropySolver(p, entropy_eos=constant_property_eos)
        s.initialize()
        S = _shell_entropy(s._P_stag_flat)
        assert np.ravel(constant_property_eos.temperature(s._P_stag_flat, S)) == pytest.approx(
            T_SHELL, abs=0.05
        )
        s.dSdt(0.0, S)
        T_s = float(np.ravel(s.state.top_temperature)[0])
        L = R_OUT - float(s._r_stag_flat[-1])
        exact = T_SHELL * np.exp(-ALPHA * G * L / C_P)
        assert T_s - T_SHELL == pytest.approx(exact - T_SHELL, rel=0.01)
        assert (
            float(np.ravel(s.state.heat_flux)[-1]) < 0.0
        )  # the balance is lost: heat flows in
        T_x = _at(constant_property_eos.temperature, 0.0, _extrapolated(s.evaluator.mesh, S))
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
