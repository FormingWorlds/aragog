"""Columns with known cooling laws for the surface flux with a slope (outer boundary 4).

The entropy tables have constant heat capacity and density, T = T_0 exp((S - S_0) / c_p), so a cell
follows C dT/dt = -F with the heat capacity C per surface area [J/m^2/K] of the inputs.
"""

from __future__ import annotations

import functools

import numpy as np

from aragog.eos.entropy import EntropyEOS
from aragog.solver.entropy_solver import EntropySolver

from .conftest import entropy_eos_jax, write_ps_table
from .test_phi_step_cap_armed_smoke import _build_mushy_parameters

C_P, S_0, T_0 = 1000.0, 2000.0, 2000.0  # [J/kg/K], [J/kg/K], [K]
R_OUT = 6.371e6  # [m]
RHO = 4000.0  # [kg/m^3]
YEAR = 3.15576e7  # Julian year [s]


def entropy(T):
    return S_0 + C_P * np.log(np.asarray(T, dtype=float) / T_0)


def temperature(S):
    return T_0 * np.exp((np.asarray(S, dtype=float) - S_0) / C_P)


def write_tables(folder):
    """Tables of a melt with constant density RHO, c_p and no expansion, 550 to 6000 K."""
    P, S = np.linspace(0.0, 2.0e10, 3), np.arange(700.0, 3101.0)
    T = np.tile(temperature(S), (P.size, 1))
    values = {
        'temperature': T,
        'heat_capacity': np.full_like(T, C_P),
        'density': np.full_like(T, RHO),
        'thermal_exp': np.zeros_like(T),
        'adiabat_temp_grad': np.zeros_like(T),
    }
    for phase in ('solid', 'melt'):
        for name, v in values.items():
            write_ps_table(folder / f'{name}_{phase}.dat', P, S, v)
    for name, edge in (('solidus', 100.0), ('liquidus', 200.0)):
        rows = '\n'.join(f'{p:.17g} {edge}' for p in P)
        (folder / f'{name}_P-S.dat').write_text(f'# 5 {P.size}\n#\n#\n#\n# 1 1\n{rows}\n')
    return folder


def counted(function, calls):
    """``function`` with its attributes; each evaluation adds 1 entry to the list ``calls``."""

    @functools.wraps(function)
    def evaluate(*args):
        calls.append(None)
        return function(*args)

    return evaluate


class Column:
    """A solver on the tables of :func:`write_tables`, called as a coupled model calls it.

    ``depth`` [m] is the width of each of the ``cells``. ``conductivity`` [W/m/K] 0 leaves the top
    cell alone with the surface flux. ``path`` is the right-hand side, 'numpy' or 'jax'.
    """

    def __init__(self, folder, cells=4, depth=40e3, conductivity=0.0, path='numpy', rtol=1e-10):
        self.folder, self.path = folder, path
        p = _build_mushy_parameters(solver_method='cvode', n_nodes=cells + 1, end_time=1.0)
        p.mesh.outer_radius, p.mesh.inner_radius = R_OUT, R_OUT - cells * depth
        p.mesh.mass_coordinates, p.mesh.surface_density = False, RHO
        p.mesh.adiabatic_bulk_modulus = 1.0e15  # [Pa]; constant density
        p.energy.convection, p.energy.phi_step_cap, p.energy.kappah_floor = False, None, 0.0
        p.energy.conduction = conductivity > 0.0
        p.phase_liquid.thermal_conductivity = conductivity
        p.solver.rtol = rtol
        p.energy.use_jax_jacobian = path == 'jax'
        self.bc, self.energy = p.boundary_conditions, p.energy
        self.bc.outer_boundary_condition = 4
        self.parameters = p
        self.solver = EntropySolver(p, entropy_eos=EntropyEOS(folder))
        self.solver.initialize()
        self.area = 4.0 * np.pi * R_OUT**2
        rho = np.ravel(self.solver.evaluator.mesh.staggered_effective_density)
        # heat capacity per surface area of each cell [J/m^2/K]
        self.C = rho * np.ravel(self.solver.evaluator.mesh.basic.volume) * C_P / self.area
        self.jax_calls = []  # 1 entry per evaluation of the JAX right-hand side
        if path == 'jax':
            self.solver.set_jax_cvode_factory(self._factory)

    def _factory(self, scales, mode, lid_params=None):
        from aragog.jax.phase import MeshArrays, PhaseParams
        from aragog.jax.solver import BoundaryParams
        from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

        b, n = self.bc, self.solver._n_stag
        rhs, jac, self.info = build_jax_rhs_and_jacobian(
            eos_jax=entropy_eos_jax(self.folder),
            phase_params=PhaseParams.from_parameters(self.parameters),
            mesh_arrays=MeshArrays.from_numpy_mesh(self.solver.evaluator.mesh),
            boundary_params=BoundaryParams(
                outer_bc_type=4,
                outer_bc_value=b.outer_boundary_value,
                emissivity=1.0,
                T_eq=0.0,
                inner_bc_type=2,
                inner_bc_value=b.inner_boundary_value,
                core_density=10500.0,
                core_heat_capacity=880.0,
                tfac_core_avg=1.147,
                surface_flux_slope=b.surface_flux_slope,
                surface_flux_reference_temperature=b.surface_flux_reference_temperature,
            ),
            heating_array=np.zeros(n),
            scales=scales,
            core_bc_mode=mode,
            lid_params=lid_params,
        )
        return counted(rhs, self.jax_calls), jac

    def layer(self, T_top, below=1000.0):
        """Cell temperatures [K] of 1 layer at ``T_top`` over cells that are colder, so that the
        surface node is the top cell."""
        return np.append(np.full(self.solver._n_stag - 1, below), T_top)

    def set_law(self, flux, slope=None, T_ref=None):
        """Set the surface flux [W/m^2], its ``slope`` [W/m^2/K] and ``T_ref`` [K]."""
        b = self.bc
        b.outer_boundary_value = float(flux)
        b.surface_flux_slope, b.surface_flux_reference_temperature = slope, T_ref

    def call(self, T, flux, years, slope=None, T_ref=None, start=0.0):
        """1 call from the cell temperatures ``T`` [K] at the time ``start`` [yr], with the law of
        :meth:`set_law`. Returns the output of the solver."""
        self.set_law(flux, slope, T_ref)
        s, t = self.solver, self.parameters.solver
        t.start_time, t.end_time = start, start + float(years)
        s.set_initial_entropy(entropy(T))
        self.jax_calls.clear()
        s.solve()
        assert bool(self.jax_calls) == (self.path == 'jax')
        out = s.get_state()
        assert out.status in (0, 1) and out.dt_actual > 0.0
        self.T = temperature(np.asarray(out.S_final))
        return out

    def mean_flux(self, out):
        """Heat that left the mantle over area and time [W/m^2], from the heat integral."""
        return -out.step_dE_F_int_J / (self.area * out.dt_actual * YEAR)
