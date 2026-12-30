# Usage

Aragog is primarily used as a Python library, either directly via `EntropySolver` or, in coupled simulations, through the PROTEUS framework wrapper. The standalone command-line interface is minimal and intentional: production runs go through the Python API.

## Running Aragog from Python

The minimal workflow is **load configuration → instantiate solver → set initial entropy → solve → read SolverOutput**.

```python
from pathlib import Path
from aragog.solver import EntropySolver

# Build a solver from a TOML configuration file and a directory
# of SPIDER-format pressure-entropy EOS tables.
solver = EntropySolver.from_file(
    filename="src/aragog/cfg/abe_solid.toml",
    eos_dir="path/to/eos_tables",
)

solver.initialize()

# When core_bc = "energy_balance", the CMB entropy gradient is part
# of the state vector. If you need to set its initial value explicitly,
# do it BEFORE set_initial_entropy; otherwise the solver derives it
# from S_init via one-sided finite differences.
# solver.set_initial_dSdr_cmb(0.0)

# Set the initial entropy profile at staggered nodes (J/kg/K).
# A scalar S_init produces a uniform isentropic profile.
solver.set_initial_entropy(2900.0)

solver.solve()

# Retrieve a SolverOutput dataclass with profiles, fluxes, and
# scalar diagnostics.
out = solver.get_state()
print(f"Status:           {out.status}")
if out.failed:
    raise RuntimeError(solver.solution.message)
print(f"T_magma:          {out.T_magma:.0f} K")    # surface temperature
print(f"T_core:           {out.T_core:.0f} K")
print(f"Phi_global:       {out.Phi_global:.4f}")
print(f"F_heat_total:     {out.F_heat_total:.3e} W/m^2")
```

`EntropySolver.from_file` is a convenience constructor; in PROTEUS, the wrapper builds `Parameters` and `EntropyEOS` programmatically and passes them to the constructor directly.

## What `SolverOutput` contains

`get_state()` returns a `SolverOutput` dataclass. Check `out.failed` before you use the step energy.

### Failed calls and early stops

A failed call can reach several output times before it stops. Its profiles describe the last state the solver kept, which can be the initial state. If the integrator fails, the solver keeps the outputs it returned. If the [EOS table guard](solver-method-tuning.md#eos-table-guard) rejects the call, it keeps the states before the first one outside the tables, or just the initial state if that state is already outside. Even when `dt_actual` is positive, the call has no usable energy budget.

For a failed call, the [step integrals](../Explanations/energy_diagnostics.md), `step_solver_residual_J`, `step_core_tol_J` and the mean core heat flux `F_cmb` are `NaN` in Python and in the standalone NetCDF file that `aragog run` writes. The local flux `heat_flux[0]` still describes the retained state. The separate `step_dE_compression_J` records work from the mesh change before integration.

A valid event keeps the integrals up to the stop. A successful call with zero duration gives zero integrals and uses `heat_flux[0]` for `F_cmb`.

### Output fields

The fields are flat NumPy arrays except where noted.

**Profiles (staggered nodes, length $N$):**

| Field | Unit | Description |
|-------|------|-------------|
| `S_final` | J/kg/K | Specific entropy at the end of the integration |
| `T_stag` | K | Temperature derived from $(P, S)$ via EOS |
| `phi_stag` | -- | Melt mass fraction |
| `rho_stag` | kg/m³ | Density |
| `visc_stag` | Pa·s | Mixture viscosity of solid and melt (see [Viscosity of the solid matrix](netcdf.md#viscosity-of-the-solid-matrix)) |
| `visc_solid_stag` | Pa·s | Melt-free, unyielded solid viscosity: the solid phase viscosity, or the diffusion-creep viscosity with `rheology.enabled` (see [Viscosity of the solid matrix](netcdf.md#viscosity-of-the-solid-matrix)) |

**Mesh geometry:**

| Field | Unit | Description |
|-------|------|-------------|
| `P_stag` | Pa | Pressure at staggered nodes |
| `r_basic` | m | Basic-node radii (length $N+1$) |
| `r_stag` | m | Staggered-node radii (length $N$) |
| `vol` | m³ | Cell volume per staggered node |
| `mass_stag` | kg | Mass per staggered cell |

**Per-component fluxes (basic nodes, length $N+1$):**

| Field | Unit | Description |
|-------|------|-------------|
| `jcond_b` | W/m² | Conductive flux |
| `jconv_b` | W/m² | Convective (MLT) flux |
| `jgrav_b` | W/m² | Gravitational-separation heat flux |
| `jmix_b` | W/m² | Chemical-mixing heat flux |
| `dSdr_b` | J/kg/K/m | Entropy gradient at basic nodes |
| `phi_basic` | -- | Melt mass fraction at basic nodes |
| `T_basic` | K | Temperature at basic nodes |
| `cp_basic` | J/kg/K | Heat capacity at basic nodes |
| `rho_basic` | kg/m³ | Density at basic nodes |
| `porosity_b` | -- | Density-derived porosity at basic nodes, not the melt fraction (see [NetCDF output](netcdf.md)) |
| `rho_solid_b` | kg/m³ | Solid density at the phase boundary at basic nodes |
| `rho_melt_b` | kg/m³ | Melt density at the phase boundary at basic nodes |
| `g_b` | m/s² | Gravitational acceleration at basic nodes |
| `visc_solid_b` | Pa·s | Melt-free, unyielded solid viscosity at basic nodes (see [Viscosity of the solid matrix](netcdf.md#viscosity-of-the-solid-matrix)) |
| `heat_flux` | W/m² | Total heat flux at basic nodes |
| `heating` | W/kg | Internal heating at staggered nodes (length $N$) |
| `eddy_diff` | m²/s | Thermal eddy diffusivity at basic nodes |
| `cap_stag` | kg K m⁻³ | Capacitance $\rho T$ at staggered nodes ([temperature](netcdf.md#staggered-node-profiles-length-n)) |

**Scalar diagnostics:**

| Field | Unit | Description |
|-------|------|-------------|
| `T_magma` | K | Top basic-node temperature (in modes 1 and 4 it [follows from the top 2 cells](../Explanations/surface_bc.md#the-surface-node-in-modes-1-and-4), with `core_bc = "gradient"` from the top cell and the surface gradient of the state; with a live [surface lid](../Explanations/surface_lid.md) on a mush base it is a blend of the lid base temperature and the top basic node, which counts at least as hot as the lid base). In coupled runs the atmosphere module gets this value, except with a live lid on a mush base, where it gets [another mean of these 2 temperatures](../Explanations/surface_lid.md#the-lid-under-an-atmosphere) |
| `T_core` | K | Bottom staggered-node temperature (or the integrated `T_core` state in the `bower2018` and `core_module` modes) |
| `Phi_global` | -- | Mass-weighted mean melt fraction (M_liq / M_mantle) |
| `Phi_global_vol` | -- | Volume-weighted mean melt fraction (V_liq / V_mantle) |
| `M_mantle` | kg | Total mantle mass |
| `M_mantle_liquid` | kg | Liquid mantle mass |
| `M_mantle_solid` | kg | Solid mantle mass |
| `RF_depth` | -- | Rheological front depth, $1 - r_\mathrm{rf}/R_\mathrm{surf}$ |
| `E_th` | J | Legacy thermal-energy proxy, $\sum m_i c_p(P_i, S_i) T_i$. Carries phase-dependent jumps in the mushy band; **not** suitable for energy-conservation residuals. Use the `step_dE_*` integrals for that ([Energy diagnostics](../Explanations/energy_diagnostics.md)). |
| `Cp_eff` | J/kg/K | Mass-weighted mean heat capacity |
| `F_heat_total` | W/m² | Internal heating (radiogenic and tidal) divided by the surface area; the surface flux is `heat_flux[-1]` |
| `dt_actual` | yr | Simulated time span integrated in this call |
| `time` | yr | Absolute time of the last state the solver kept |
| `status` | int | `0` for success (including a CVODE root), `1` for an event or floor stop. Any other status sets `failed` to true. |

## Driving Aragog from PROTEUS

When Aragog is invoked as a PROTEUS submodule, the wrapper (`proteus.interior_energetics.aragog.AragogRunner`) constructs `Parameters` from the PROTEUS config object and the current helpfile row, instantiates `EntropySolver` directly, sets the initial entropy from the previous step (or from a Zalmoxis-derived profile on the first iteration), runs `solve()`, and reads the results from `get_state()`.

PROTEUS handles:

- The mapping of PROTEUS config keys (`config.interior_energetics.*`, `config.interior_struct.*`) onto Aragog's `Parameters`.
- The choice of EOS table directory (`output/data/spider_eos/`, or for the tables that Zalmoxis generates the shared folder that `PROTEUS_PS_CACHE_DIR` names).
- The external mesh file with the columns r, P, rho and g, and optional columns 5 and 6 ([format](../Reference/data.md)) (`output/data/zalmoxis_output.dat` for Zalmoxis-coupled runs, `output/data/spider_mesh.dat` for `spider` or `dummy` structure modes) when `eos_method = 2`.
- A [retry ladder](../Explanations/proteus_coupling.md#3-retry-ladder) for failed calls, events without time advance and invalid core temperatures.

For an end-to-end coupled run, see the [PROTEUS documentation](https://proteus-framework.org/PROTEUS).

## Resetting and re-running the solver

To run multiple configurations or restart from a saved entropy profile, call `reset()` and then `set_initial_entropy()` again:

```python
solver.reset()                 # rebuilds the mesh and BCs from current parameters
# Optional in energy_balance mode (must be called BEFORE set_initial_entropy):
# solver.set_initial_dSdr_cmb(dSdr_cmb_new)
solver.set_initial_entropy(S_new)
solver.solve()
out = solver.get_state()
```

`reset()` does not change the parameters; mutate `solver.parameters` first if a different time window or boundary value is needed.

## NetCDF output

Standalone Aragog writes a NetCDF snapshot via `SolverOutput.to_netcdf(path)` (also exposed as `EntropySolver.write_netcdf(path)` and as `aragog run --out path.nc` on the CLI). The PROTEUS wrapper builds its own per-iteration `int.nc` snapshot from `SolverOutput` arrays for the PROTEUS analysis pipeline; that path is independent. See [Inspecting NetCDF output](netcdf.md) for the snapshot schema.

## Logging

`aragog.aragog_file_logger(log_dir=output_dir)` configures a console+file logger that writes `aragog.log` into the supplied directory. The logger is shared between the solver and the EOS layer; `aragog run` calls it. A Python script can call it too, or set up the Python `logging` module itself; without either, no log appears.

## Command-line interface

Aragog exposes the `aragog` console entry point with seven subcommands: `new`, `list-configs`, `validate`, `show-config`, `run`, `inspect`, and `vnv`.
The CLI is a thin wrapper over the Python API — anything it does is also reachable from `from aragog.solver import EntropySolver` — but it covers the recommended standalone-user loop without writing Python:

```bash
aragog new my_first --from abe_solid
aragog validate my_first.toml
aragog run my_first.toml --eos-dir $FWL_DATA/spider/lookup-fs
aragog inspect my_first.nc
```

`aragog run` derives the initial entropy from `[initial_condition].surface_temperature` when the bundled config provides it (the `abe_*` templates do); pass `--initial-entropy <S0>` to override. Repeatable `--set <key.path>=<value>` flags accept one-shot overrides without editing the TOML. The full subcommand reference, including the `--set` type-coercion rules, is in [Reference: CLI](../Reference/cli.md). PROTEUS-coupled runs bypass the CLI and call `EntropySolver` directly via `AragogRunner`.
