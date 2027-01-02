# Writing and inspecting NetCDF output

Aragog writes its own NetCDF4 snapshots in standalone use, and PROTEUS-coupled runs additionally produce a per-iteration interior snapshot via the framework wrapper.
The two paths are independent on purpose: the standalone schema holds the profiles and scalar diagnostics of the `SolverOutput` dataclass (without `lid_weight_max`, `step_dE_F_cmb_down_J` and the 3 `stable_mixing_*` fields), while the PROTEUS schema is a curated subset of that, written under a shorter variable-name convention that the PROTEUS post-processors and `read_last_Sfield` resume helper expect.

This page covers both: how to write a standalone snapshot, and how to inspect either.

## Standalone NetCDF write

`SolverOutput.to_netcdf` writes a self-contained file with the profiles and scalar diagnostics named above.
For convenience `EntropySolver.write_netcdf` calls `self.get_state().to_netcdf(...)` so a typical script reads:

```python
from pathlib import Path
from aragog.solver import EntropySolver

solver = EntropySolver.from_file(
    filename="src/aragog/cfg/abe_solid.toml",
    eos_dir="/path/to/eos/tables",
)
solver.initialize()
solver.set_initial_dSdr_cmb(0.0)        # only when core_bc is 'energy_balance' or 'core_module'
solver.set_initial_entropy(2900.0)
solver.solve()

# Single call: dumps the final state to a NetCDF4 file.
solver.write_netcdf(Path("output/snapshot.nc"), time=0.0,
                    description="Final state of abe_solid smoke run")
```

The writer mkdirs any missing parent directories, opens the file in `mode='w'` (overwriting any pre-existing file), and stamps the dataset with `aragog_version`, an ISO-8601 UTC `created_utc`, the user-supplied `description`, and the CF-1.8 conventions tag.
Every variable carries a `units` and a `long_name` attribute so the file is interpretable without consulting the source.

To dump an intermediate state (rather than the final), call `to_netcdf` directly on a `SolverOutput`:

```python
out = solver.get_state()
out.to_netcdf("output/snapshot.nc", time=t_yr)
```

When the `time` argument is omitted the writer stores `SolverOutput.time`, the absolute time of the returned state; the per-call integration duration is the separate `dt_actual` variable.

### Variables in the standalone schema

Variables are named verbatim after the `SolverOutput` field names, with their units in SI by default.

#### Staggered-node profiles (length $N$)

| Variable | Source field | Unit | Description |
|---|---|---|---|
| `r_stag` | `r_stag` | m | Staggered-node radii |
| `P_stag` | `P_stag` | Pa | Pressure at staggered nodes |
| `S_final` | `S_final` | J kg⁻¹ K⁻¹ | Specific entropy |
| `T_stag` | `T_stag` | K | Temperature |
| `phi_stag` | `phi_stag` | -- | Melt mass fraction |
| `rho_stag` | `rho_stag` | kg m⁻³ | [Cell mass](../Explanations/energy_equation.md#the-mass-of-a-cell) over cell volume; the table density at a face is `rho_basic` |
| `visc_stag` | `visc_stag` | Pa s | Mixture viscosity of solid and melt (see [Viscosity of the solid matrix](#viscosity-of-the-solid-matrix)) |
| `visc_solid_stag` | `visc_solid_stag` | Pa s | Melt-free, unyielded solid viscosity |
| `vol` | `vol` | m³ | Per-shell volume |
| `mass_stag` | `mass_stag` | kg | Per-shell mass from the planet structure |
| `heating` | `heating` | W kg⁻¹ | Internal heating (radiogenic + tidal) |
| `cap_stag` | `cap_stag` | kg K m⁻³ | Capacitance: `rho_stag` times the temperature that the solver blends between the phases; within the blending width of the solidus and the liquidus it differs from `T_stag` |

#### Basic-node profiles (length $N+1$)

| Variable | Source field | Unit | Description |
|---|---|---|---|
| `r_basic` | `r_basic` | m | Basic-node radii |
| `heat_flux` | `heat_flux` | W m⁻² | Total radial heat flux |
| `eddy_diff` | `eddy_diff` | m² s⁻¹ | Thermal eddy diffusivity ($\kappa_h$) |
| `jcond_b` | `jcond_b` | W m⁻² | Conductive flux |
| `jconv_b` | `jconv_b` | W m⁻² | Convective (MLT) flux |
| `jgrav_b` | `jgrav_b` | W m⁻² | Gravitational-separation flux |
| `jmix_b` | `jmix_b` | W m⁻² | Chemical-mixing flux |
| `dSdr_b` | `dSdr_b` | J kg⁻¹ K⁻¹ m⁻¹ | Radial entropy gradient |
| `phi_basic` | `phi_basic` | -- | Melt mass fraction at basic nodes |
| `T_basic` | `T_basic` | K | Temperature at basic nodes |
| `cp_basic` | `cp_basic` | J kg⁻¹ K⁻¹ | Heat capacity at basic nodes |
| `rho_basic` | `rho_basic` | kg m⁻³ | Density at basic nodes |
| `porosity_b` | `porosity_b` | -- | Density-derived porosity at basic nodes |
| `rho_solid_b` | `rho_solid_b` | kg m⁻³ | Solid density at the phase boundary, at the node pressure |
| `rho_melt_b` | `rho_melt_b` | kg m⁻³ | Melt density at the phase boundary, at the node pressure |
| `g_b` | `g_b` | m s⁻² | Gravitational acceleration at basic nodes: the configured scalar gravity broadcast over the nodes, or an external `eos_gravity` profile as given |
| `visc_solid_b` | `visc_solid_b` | Pa s | Melt-free, unyielded solid viscosity at basic nodes |

The `porosity_b`, `rho_solid_b`, `rho_melt_b` and `g_b` rows are for consumers that compute melt drainage. `porosity_b` is the porosity the gravitational-separation velocity uses, $(\rho_s - \rho)/(\rho_s - \rho_l)$ with $\rho$ = `rho_basic`, $\rho_s$ = `rho_solid_b` and $\rho_l$ = `rho_melt_b`, smoothly clipped to $[0, 1]$ with a width of $10^{-3}$. Its range is $[-2.5 \times 10^{-7}, 1]$ and it is $5.0 \times 10^{-4}$ where $\rho = \rho_s$. It can be negative, so floor it before a logarithm or a power. It is not the melt fraction: in a solid node it is near zero where the solid density is at least $\rho_s$, and tables whose solid density rises with entropy towards the solidus give larger values there, up to 1. Use `phi_basic` to decide whether a node holds melt. Where `rho_solid_b <= rho_melt_b` a mush is denser than `rho_solid_b`, so `porosity_b` is about 0 although the node holds melt: do not use it for melt drainage there, and test the sign of the contrast first. `Phi_global_vol` counts that melt, because it uses the unfloored ratio, hard-clipped, at the staggered nodes, with the harmonic mixture of the 2 phase densities at the staggered nodes, not `rho_stag`. The permeability over porosity that goes with it is `aragog.eos.mobility_function(porosity, grain_size, buoyancy)`, which floors it internally; pass the `separation_buoyancy` of the run configuration as `buoyancy` (the file does not record it), since the function defaults to `'solid'` and the solver to `'mixture'`. The denominator of `porosity_b` is floored at about 1 kg m⁻³, which acts where `rho_solid_b - rho_melt_b` is below that, including where the tables give a melt denser than the solid (the difference is negative). There `porosity_b` is $(\rho_s - \rho)/(1\ \mathrm{kg\,m^{-3}})$ clipped to $[0, 1]$: about 0 where `rho_basic` is at or above `rho_solid_b`, 1 where it is more than 1 kg m⁻³ below, and intermediate in between. With `const_properties` there is no phase contrast: both densities equal the constant density, and `porosity_b` is 1 without `rheology.enabled` and 0 with it.

#### Scalars

Time, surface and CMB temperatures, both averaging conventions of the global melt fraction, the energy-balance integrals, the solver status code, the raw CVODE return flag, and the per-solve core-temperature excursion:

`time`, `T_magma`, `T_core`, `Phi_global`, `Phi_global_vol`, `M_mantle`, `M_mantle_liquid`, `M_mantle_solid`, `RF_depth`, `E_th`, `E_state`, `E_state_cons`, `Cp_eff`, `F_heat_total`, `F_cmb`, `Q_radio_total`, `Q_tidal_total`, `step_dE_F_int_J`, `step_dE_F_cmb_J`, `step_dE_core_J`, `step_core_tol_J`, `step_dE_Q_radio_J`, `step_dE_Q_tidal_J`, `step_dE_Q_radio_cons_J`, `step_dE_Q_tidal_cons_J`, `step_solver_residual_J`, `step_dE_compression_J`, `step_dE_state_heat_J`, `dt_actual`, `cmb_melt_level`, `status` (i4), `cvode_flag` (i4), `tcore_change_max` (f8), `tcore_change_exceeded` (i4).

`step_dE_core_J` is the heat change of the core over the call. With `core_bc = "core_module"` it is the integral of the effective capacity over the T_core path. With `"bower2018"` it is the reservoir capacity times the change of T_core. On successful calls the other modes write 0.0 because they do not integrate the heat content of the core. `step_core_tol_J` \[J\] is the diagnostic error scale of `step_dE_core_J` for `core_bc = "core_module"` ([core closure](../Explanations/core_bc.md#energy-conservation-and-core-closure)). It is an order-of-magnitude scale summed over the nodes of the call, not a limit. It is NaN in the other modes, after a failed call and after a call that does not advance.

`cmb_melt_level` is the [melt level](../Explanations/phi_step_cap_rationale.md#melt-levels-of-the-lowest-cell) of the lowest mantle cell at which the call ended, from 1 (liquidus) to 0 (solidus), without a unit. It is NaN when the call names no level.

The `status` field records the solve outcome. Check [which energy fields you can use](usage.md#failed-calls-and-early-stops) before you use a snapshot.

`cvode_flag` is the raw integer flag CVODE returned for the same solve, kept distinct from `status` so that a `CV_TOO_MUCH_WORK` (-1) step-budget stop is told apart from a `CV_CONV_FAILURE` (-4) convergence failure; the scipy `solve_ivp` path reports 0. Its name is written as the string global attribute `cvode_flag_name`; a call that the [EOS table guard](solver-method-tuning.md#eos-table-guard) fails keeps its flag and has the name `EOS_TABLE_GUARD`, and its time is that of the last state kept. `tcore_change_max` is the largest change of the core temperature from the solve-entry value over the returned grid, in kelvin. `tcore_change_exceeded` is 1 when `tcore_change_limit` is set and that change exceeds it, or when any sampled core temperature is non-finite (a corrupted-solve signal, independent of the limit), else 0.

### Viscosity of the solid matrix

`visc_solid_stag` (staggered nodes) and `visc_solid_b` (basic nodes) give the shear viscosity of the solid matrix at the temperature and pressure of each node, without melt and without plastic yielding:

- with `rheology.enabled`, the diffusion-creep viscosity, capped smoothly at $10^{c}$ Pa s with $c$ = `viscosity_max_log10` (40 by default);
- without it, the constant solid phase viscosity.

The value has no melt-fraction term. It is set at every node, also at fully molten nodes. Both are written only when set; a `SolverOutput` built without them leaves them `None`.

Here $\phi$ is the melt mass fraction (`phi_stag`, `phi_basic`). With the equation-of-state (EOS) tables, the mixture viscosity `visc_stag` ($\eta$) is a blend in $\log_{10}$ of `visc_solid_stag` ($\eta_s$) and the melt viscosity $\eta_l$ across the [rheological transition](../Explanations/phase_transitions.md#rheological-transition):

$$
\log_{10}(\eta/\eta_s) = w(\phi)\,\log_{10}(\eta_l/\eta_s).
$$

$w$ is the weight of the melt viscosity: $\eta = \eta_s$ at $w = 0$ and $\eta = \eta_l$ at $w = 1$. In the mush, $w(\phi) = \tfrac{1}{2}[1 + \tanh((\phi - \phi_\mathrm{rheo})/\Delta_\mathrm{rheo})]$, with $\phi_\mathrm{rheo}$ = `rheological_transition_melt_fraction` and $\Delta_\mathrm{rheo}$ = `rheological_transition_width`.

- Above $\phi_\mathrm{rheo}$, $w$ exceeds 1/2.
- Below $\phi_\mathrm{rheo}$, $w$ is less than 1/2 and falls towards 0 as the melt fraction drops.
- Away from the solidus and the liquidus, $w$ is 0 at a solid node and 1 at a fully molten node.
- Near the solidus and the liquidus the solver blends this mush form of $w$ with a single-phase form over `matprop_smooth_width` (see [Width of the blend at the solidus and the liquidus](../Explanations/phase_transitions.md#width-of-the-blend-at-the-solidus-and-the-liquidus)). The single-phase form is $w = 0$ at a melt fraction at or below `rheology.phi_visc_single` (0.5 without the rheology) and $w = 1$ above.

With `const_properties` there is no mush, and `visc_stag` follows 1 of 2 rules:

- without `rheology.enabled`, the melt fraction is 1 at every node and `visc_stag` is the constant `10**const_log10visc`, which does not depend on `visc_solid_stag`;
- with `rheology.enabled`, the melt fraction is 0 and `visc_stag` equals `visc_solid_stag` to round-off.

At the basic nodes with `rheology.enabled`, the solver blends the yield-limited viscosity `eta_eff` of its [stress closure](../Explanations/solid_state_convection.md#8-stress-closure-modes) in place of `visc_solid_b`. The two are equal where no plastic yielding acts; with `stress_closure_mode = 'local'` `eta_eff` can be many orders of magnitude lower. The file holds neither `eta_eff` nor a mixture viscosity at the basic nodes.

### Solid viscosity for a compaction model

A compaction model needs the shear viscosity of the partially molten matrix. The exports have no melt-fraction term, so the model adds it:

1. At the basic nodes, convert the melt mass fraction `phi_basic` ($\phi$) to the melt volume fraction $\phi_v$ with `rho_solid_b` ($\rho_s$) and `rho_melt_b` ($\rho_l$); the file holds the phase densities only at the basic nodes:

    $$
    \phi_v = \frac{\phi\rho_s}{\phi\rho_s + (1 - \phi)\rho_l}.
    $$

2. Weaken the shear viscosity with $\phi_v$, for example to $\eta_s \exp(-\alpha\phi_v)$.
3. Take any compaction (bulk) viscosity from the model's own closure.

#### Values of the melt-weakening factor

- Scott & Kohlstedt (2006)[^cite-scott2006] use the melt volume fraction, $\phi_v$ here, in their flow law (Eq. 1). They tested anhydrous olivine with mid-ocean ridge basalt at 300 MPa and 1498 to 1556 K, and give 2 fits for $0 \le \phi_v \le 0.25$ at 1523 K:
    - $\alpha = 21 \pm 1$ in diffusion creep, from their fine-grained samples (grain size about 10 μm) and earlier data on the same materials, at stresses below 30 MPa;
    - $\alpha = 32 \pm 1$ in creep by dislocation-accommodated grain-boundary sliding, for a grain size of 50 μm and a stress of 80 MPa, with earlier data taken above 200 MPa extrapolated from 10 to 50 μm.
- Scott & Kohlstedt (2006) also note an earlier value of $\alpha = 30$ for diffusion creep in partially molten peridotite.
- Miyazaki (2026)[^cite-miyazaki2026] uses $\alpha = 26$ for the rheologically solid region of the mantle (its Eq. 5). The paper labels the melt fraction of its Fig. 2a as volumetric and does not say whether the $\phi$ of Eq. 5 is a mass or a volume fraction.

With `rheology.enabled` the exported field is a diffusion-creep viscosity, the mechanism of the fit with $\alpha = 21$. The flow law of Scott & Kohlstedt (2006) gives the factor $\exp(-\alpha\phi_v)$ on the viscosity at constant stress and $\exp(-\alpha\phi_v/n)$ at constant strain rate, with the stress exponent $n$: 1 in diffusion creep, where the two agree, and 3.5 in grain-boundary sliding.

Between $\phi_v = 0.25$ and $0.30$ the viscosity of their samples drops by more than 2 orders of magnitude (the value at 0.30 is an upper bound). They place the rheologically critical melt fraction there. It is a measured property of their samples, not the configured $\phi_\mathrm{rheo}$ of Aragog.

## Inspecting a snapshot

Either via the netCDF4 CLI, the Python netCDF4 library, or xarray:

```sh
ncdump -h output/snapshot.nc                     # header + variable list
ncdump output/snapshot.nc | less                 # full contents
```

```python
import xarray as xr

ds = xr.open_dataset("output/snapshot.nc")
print(ds)                                          # one-line summary
print(ds["Phi_global"].item())                     # scalar access
print(ds["S_final"].values.shape, ds["r_stag"].values.shape)
```

`ncdump` is bundled with most netCDF4 distributions; on macOS `brew install netcdf` provides it, on Linux `apt install netcdf-bin` or `dnf install netcdf`. `xarray` is the recommended tool for analysis-style work because it keeps coordinates and units alongside the data.

## Plotting from a snapshot

A minimal plot of temperature, melt fraction, and total heat flux versus pressure:

```python
import matplotlib.pyplot as plt
import xarray as xr

ds = xr.open_dataset("output/snapshot.nc")

fig, axes = plt.subplots(1, 3, figsize=(11, 4))
P_GPa = ds["P_stag"].values / 1e9

axes[0].plot(ds["T_stag"], P_GPa)
axes[0].set_xlabel("Temperature [K]")
axes[0].set_ylabel("Pressure [GPa]")
axes[0].invert_yaxis()

axes[1].plot(ds["phi_stag"], P_GPa)
axes[1].set_xlabel("Melt fraction")
axes[1].invert_yaxis()

axes[2].plot(ds["heat_flux"], ds["r_basic"].values / 1e3)
axes[2].set_xlabel(r"Total heat flux [W m$^{-2}$]")
axes[2].set_ylabel("Radius [km]")
axes[2].set_xscale("symlog", linthresh=1e-3)

fig.tight_layout()
fig.savefig("interior_snapshot.pdf")
```

The per-component flux decomposition lives in the same file as `jcond_b`, `jconv_b`, `jgrav_b`, `jmix_b`; overlay them on the heat-flux panel for the full Figure 2 of [Heat transport](../Explanations/heat_transport.md#decomposition-on-a-fully-mushy-state).

## PROTEUS-coupled snapshots

When Aragog is driven by PROTEUS, the framework wrapper (`proteus.interior_energetics.aragog.AragogRunner._write_output_ncdf`) writes a *separate*, more compact per-iteration snapshot at `output/data/<time>_int.nc` (the model time in years with 3 decimals and a `p` for the decimal point, for example `884p700_int.nc`), using shorter `*_s` and `*_b` variable names that the resume helper recognises.
This schema is independent of `SolverOutput.to_netcdf` so that PROTEUS post-processors and the resume path do not break when the standalone schema evolves.

### PROTEUS variable name convention

Always written:

| Variable | Source field | Unit | Description |
|---|---|---|---|
| `entropy_s` | `S_final` | J kg⁻¹ K⁻¹ | Specific entropy |
| `temp_s` | `T_stag` | K | Temperature derived from $(P, S)$ |
| `phi_s` | `phi_stag` | -- | Melt mass fraction |
| `density_s` | `rho_stag` | kg m⁻³ | Cell mass over cell volume |
| `log10visc_s` | $\log_{10}(\texttt{visc\_stag})$ | $\log_{10}$ Pa s | Base-10 logarithm of the mixture viscosity |
| `pres_s` | `P_stag / 1e9` | GPa | Pressure (note: GPa, not Pa) |
| `radius_s` | `r_stag / 1e3` | km | Staggered-node radii (km) |
| `mass_s` | `mass_stag` | kg | Cell mass |
| `Htotal_s` | `heating` | W kg⁻¹ | Per-node internal heating |
| `radius_b` | `r_basic / 1e3` | km | Basic-node radii (km) |
| `Ftotal_b` | `heat_flux` | W m⁻² | Total radial heat flux |
| `time` | -- | yr | Snapshot time |
| `phi_global` | `Phi_global` | -- | Mass-weighted mean melt fraction |

Written only when `interior_energetics.write_flux_diagnostics = true`:

| Variable | Source field | Unit | Description |
|---|---|---|---|
| `Jcond_b` | `jcond_b` | W m⁻² | Conductive flux |
| `Jconv_b` | `jconv_b` | W m⁻² | Convective (MLT) flux |
| `Jgrav_b` | `jgrav_b` | W m⁻² | Gravitational-separation flux |
| `Jmix_b` | `jmix_b` | W m⁻² | Chemical-mixing flux |
| `dSdr_b` | `dSdr_b` | J kg⁻¹ K⁻¹ m⁻¹ | Entropy gradient |
| `eddy_diff_b` | `eddy_diff` | m² s⁻¹ | Thermal eddy diffusivity ($\kappa_h$) |
| `phi_basic_b` | `phi_basic` | -- | Melt mass fraction at basic nodes |
| `T_basic_b` | `T_basic` | K | Temperature at basic nodes |
| `cp_basic_b` | `cp_basic` | J kg⁻¹ K⁻¹ | Heat capacity at basic nodes |
| `rho_basic_b` | `rho_basic` | kg m⁻³ | Density at basic nodes |

Per-iteration scalar diagnostics ($T_\mathrm{magma}$, $T_\mathrm{core}$, $\Phi_\mathrm{global}$, $E_\mathrm{th}$, $C_p^\mathrm{eff}$, $F_\mathrm{heat}^\mathrm{total}$, the four `step_dE_*_J` integrals) live in `output/runtime_helpfile.csv` rather than the snapshot, since PROTEUS aggregates them across all interior steps.

### Resuming from a PROTEUS snapshot

PROTEUS itself uses `proteus.interior_energetics.aragog.read_last_Sfield` to re-load the previous step's entropy field at the start of the next iteration. The same helper is the canonical way to resume a run from a saved snapshot:

```python
from proteus.interior_energetics.aragog import read_last_Sfield

S_prev = read_last_Sfield(output_dir="output", time=t_prev)
solver.set_initial_entropy(S_prev)
```

The helper reads `entropy_s` (PROTEUS schema) from the snapshot, validates the array length against the live mesh, and returns the entropy in J/kg/K.
For standalone snapshots written via `to_netcdf`, the equivalent field is `S_final` and you can re-load it with one line of `xarray` or `netCDF4`.

[^cite-scott2006]: T. Scott, D. L. Kohlstedt, *[The effect of large melt fraction on the deformation behavior of peridotite](https://doi.org/10.1016/j.epsl.2006.04.027)*, Earth and Planetary Science Letters, 246, 177-187, 2006. [SciX](https://scixplorer.org/abs/2006E%26PSL.246..177S/abstract).
[^cite-miyazaki2026]: Y. Miyazaki, *[Rapid solidification of the mushy magma ocean traps water in the mantle and suppresses chemical fractionation](https://doi.org/10.48550/arXiv.2612.07971)*, arXiv:2612.07971, 2026. [arXiv:2612.07971](https://arxiv.org/abs/2612.07971). [SciX](https://scixplorer.org/abs/2026arXiv261207971M/abstract).
