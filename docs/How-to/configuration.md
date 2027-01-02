# Configuration

Aragog reads its input from a single configuration file. Two formats are accepted: **TOML** (`.toml`, recommended for new work) and **INI** (`.cfg`).

When Aragog is invoked from PROTEUS the configuration is built programmatically by the PROTEUS wrapper and the file-based path is bypassed. PROTEUS has its own names for some keys: `interior_energetics.trans_mixing` sets `energy.mixing`, for example ([Coupling Aragog to PROTEUS](proteus_coupling.md#energy-transport-switches)). The values mean the same in both cases.

## TOML configuration

A TOML configuration file specifies all model parameters grouped by section. Below is a representative coupled-mantle setup; the reference tables that follow document the keys.

```toml
[solver]
start_time = 0
end_time = 1.0e9                  # yr
atol = 1e-9
rtol = 1e-9
tsurf_poststep_change = 30
cvode_output_points = 65          # dense-output grid per CVODE macro-step
max_steps = 100000                # internal CVODE steps per output interval
max_steps_per_call = 500000       # CVODE steps of one call over all its output intervals
# tcore_change_limit = 3000       # optional; flag a per-solve core-T change above this [K] (off by default)
# eos_domain_check = "warn"       # off, warn or raise: lookups outside the valid table window

[boundary_conditions]
outer_boundary_condition = 4      # 4 = prescribed flux (PROTEUS coupling)
outer_boundary_value = 280.0      # W/m^2
inner_boundary_condition = 1      # 1 = core cooling
inner_boundary_value = 0.0        # ignored when inner_bc=1
emissivity = 1.0
equilibrium_temperature = 273.0
core_heat_capacity = 880.0
tfac_core_avg = 1.147
param_utbl = false
param_utbl_const = 1.0e-7
core_bc = "energy_balance"        # CMB BC mode; default matches PROTEUS production

[mesh]
outer_radius = 6.371e6            # m
inner_radius = 3.480e6            # m
number_of_nodes = 200
mixing_length_profile = "constant"
core_density = 11000.0            # kg/m^3
surface_density = 4078.95095544   # kg/m^3 (PROTEUS production default; SPIDER -adams_williamson_rhos)
gravitational_acceleration = 9.81 # m/s^2 (scalar fallback)
adiabatic_bulk_modulus = 260e9    # Pa
adams_williamson_beta = 0.0
surface_pressure = 0.0            # Pa
mass_coordinates = true           # PROTEUS production default; SPIDER mesh layout
eos_method = 1                    # 1 = Adams-Williamson, 2 = external file
eos_file = ""                     # used when eos_method = 2

[energy]
conduction = true
convection = true
gravitational_separation = true
separation_subcell = false         # true: melt fractions at the faces from the profile inside the cells
separation_heat = "phase"          # or "interval", the heat of SPIDER
separation_follows_temperature = false  # limit latent heat transfer to colder cells
mixing = false                     # true adds Eq. 9 of Bower et al. (2018), a 2nd count of the latent heat
radionuclides = true
tidal = false
eddy_diffusivity_thermal = 1.0
eddy_diffusivity_chemical = 1.0
kappah_floor = 10.0                # PROTEUS production default; 0.0 = textbook MLT
convective_threshold = 0.0         # 0.0 = no shift; > 0 needs mlt_switch_width = 0: minimum drive gradient and floor band [J/kg/K/m]
mlt_switch_width = 1e-8            # width of the smooth switch at dS/dr = 0 [J/kg/K/m]; 0 = hard switch
phi_step_cap = 0.0                 # 0 = disabled; 0.05 caps per-call melt-fraction change in mushy band
cmb_transition_levels = 0          # 0 (default) = off; n = 2 to 200: end a call at each of n + 1 melt levels of the lowest cell
eos_floor_margin = 0.0             # 0 (default) = off; > 0: J/kg/K above the entropy table minimum, 100 tested
phase_boundary_cap = "rate"        # "rate" (default) or "fixed" (1 yr step near a phase boundary)
phase_boundary_max_step_yr = 100.0 # upper bound on the rate estimate with melt present [yr]
phase_smoothing = "tanh"           # "tanh" (default, SPIDER-parity) or "cubic_hermite"
solver_method = "cvode"            # "cvode" | "radau" | "bdf"
use_jax_jacobian = true
tidal_array = [0.0]

[initial_condition]
initial_condition = 1              # 1 or 3: uniform entropy from surface_temperature
surface_temperature = 3600.0       # K
basal_temperature = 4000.0         # K, not used
init_file = ""                     # loaded with initial_condition = 2, not used

[phase_solid]
density = "data/lookup/density_solid.dat"
heat_capacity = "data/lookup/heat_capacity_solid.dat"
melt_fraction = 0.0
thermal_conductivity = 4.0
thermal_expansivity = 1.0e-5
viscosity = 1.0e21

[phase_solid.rheology]
enabled = false
g_homologous = 25.0
stress_closure_mode = "lid"           # "lid" | "local"
lid_base_mode = "rheological"         # "rheological" | "fixed"
yield_stress_c = 50.0e6               # Pa
yield_stress_mu = 0.6
yield_stress_max = 500.0e6            # Pa

[phase_liquid]
density = "data/lookup/density_melt.dat"
heat_capacity = "data/lookup/heat_capacity_melt.dat"
melt_fraction = 1.0
thermal_conductivity = 4.0
thermal_expansivity = 1.0e-5
viscosity = 1.0e2

[phase_mixed]
latent_heat_of_fusion = 4.0e5
rheological_transition_melt_fraction = 0.4
rheological_transition_width = 0.15
solidus = "data/lookup/solidus.dat"
liquidus = "data/lookup/liquidus.dat"
phase = "composite"
phase_transition_width = 0.01
grain_size = 1.0e-3
matprop_smooth_width = 0.01
melt_viscosity = "constant"        # "constant" or "mgsio3"
separation_viscosity = "melt"      # "melt" or "mixture"
separation_buoyancy = "mixture"    # "mixture" or "solid"
cp_blend = "latent"                # "latent" or "linear"
mush_buoyancy = "mean"             # "mean" or "local"
const_properties = false

[radionuclide_K40]
name = "K40"
t0_years = 4.55e9
abundance = 1.1668e-4
concentration = 310.0
heat_production = 2.8761e-5
half_life_years = 1.248e9
```

Any number of `[radionuclide_*]` sections can be added; each section name must start with `radionuclide_`.
Each isotope heats at `heat_production * abundance * 1e-6 * concentration * 2**((t0_years - t) / half_life_years)` per kg, with `concentration` in ppm; an isotope whose amplitude is zero contributes no heating at any time.
With `radionuclides = true`, loading raises a `ValueError` when an isotope setting is not a number (for example `true`), when a half-life is not positive or is below the smallest normal float (about 2.2e-308 yr), when `heat_production`, `abundance` or `concentration` is negative, or when an isotope's heating is not finite at `start_time`.

## Configuration sections

A configuration file containing a `[scalings]` block is rejected at load time with a `ValueError`.
Aragog applies its internal nondimensionalisation around the integrator only (entropy reference $S_\mathrm{ref}$ and time reference $t_\mathrm{ref}$); it is not user-configurable.

### `[solver]`

Time-integration controls.

| Key | Unit | Description |
|-----|------|-------------|
| `start_time` | yr | Start of integration |
| `end_time` | yr | End of integration |
| `atol` | -- | Absolute tolerance, default $10^{-8}$ (floored at $10^{-8}$) |
| `rtol` | -- | Relative tolerance, default $10^{-8}$, the value at which `phase_boundary_cap = "rate"` is verified. Above $10^{-8}$ a CVODE run logs one warning: with the hard switch (`mlt_switch_width = 0`) a loose `rtol` can lock CVODE at the convective switch (the convective mask and the $\kappa_h$ floor), and at any width above 0, also the default, no lock rate is measured. The counts behind this warning were measured with the hard switch (`mlt_switch_width = 0`) on a 24-node standalone case; they are in [Lock measurements](solver-method-tuning.md#lock-measurements). Those runs did not cover a positive `convective_threshold` $D$, where CVODE also stalled at `1e-8` ([Heat transport](../Explanations/heat_transport.md#the-hard-switch-and-the-convective-threshold)). |
| `tsurf_poststep_change` | K | Maximum allowed surface-temperature change per coupling step (PROTEUS use) |
| `cvode_output_points` | -- | Number of points on the CVODE dense-output grid returned per macro-step (default 65, minimum 2). The per-call energy integrals take CVODE's accepted internal steps and these output points as nodes, so a coarse grid does not under-resolve them, and their cost follows the number of accepted steps, not this grid. The nodes are evaluated in chunks of 2048 while CVODE steps and are not stored; a node waits until CVODE has returned the output time after it, so the memory of a call grows with the steps of one output interval (at most `max_steps`), not with its step count. The core-temperature change check (`tcore_change_limit`) reads only the output points. The grid feeds back into CVODE stepping, so the accepted step count and the final state shift weakly with it. Used only when `solver_method = "cvode"`. |
| `max_steps` | -- | Maximum number of internal CVODE steps between two consecutive output times (SUNDIALS `mxstep`; default 100000, minimum 1). CVODE returns `CV_TOO_MUCH_WORK` and stops once one output interval reaches this count. With `phase_boundary_cap = "rate"` each CVODE segment applies the same per-interval limit. A stiff phase-change window can need more internal steps than the default budget; raise this value to let such a solve complete. Used only when `solver_method = "cvode"`. |
| `max_steps_per_call` | -- | Bound on the CVODE steps of one call, summed over its output intervals, its rate-cap segments and the repeats inside one `solve()` (default 500000, an integer of at least 1). A call may take this many steps; at the first step past it the call raises `AragogStepBoundError`, whose message names the call start and end, the time of the stop, the steps and the bound; `aragog run` exits with that message. A `max_steps` at or above this bound logs one warning, because one output interval can then use the whole bound. In PROTEUS the key is `interior_energetics.aragog.max_steps_per_call`, shared over the attempts of one coupling step ([When a CVODE call stalls](solver-method-tuning.md#when-a-cvode-call-stalls)). Used only when `solver_method = "cvode"`. |
| `tcore_change_limit` | K | Optional limit on the per-solve core-temperature change (unset by default; must be positive when set). Aragog always measures the largest change of the core temperature from the solve-entry value over the returned grid and reports it as `tcore_change_max`. When this limit is set and that change exceeds it, Aragog sets the `tcore_change_exceeded` flag on the result; the flag is also set whenever any sampled core temperature is non-finite, independent of whether a limit is set, since that signals a corrupted solve. The solve never raises. A caller can use the flag to reject a solve whose core temperature jumps as it crosses a phase boundary in a single accepted step, or whose core temperature is non-finite. |
| `strict_accepted_range` | bool | Raise `AcceptedStateRangeError` when an accepted cell leaves the global entropy range. With validity masks, also reject a solid below its local limit, a liquid above its limit or a missing pressure window at a cell or basic node. A flux lid can shield a cold top node if the stress closure does not use it. With the default false, a global violation returns status -1 with rheology off and raises with rheology on. See the [EOS table guard](solver-method-tuning.md#eos-table-guard). |
| `eos_domain_check` | -- | Check of the EOS lookup points of each call against the valid window of the tables, read from `valid_mask_melt.dat` and `valid_mask_solid.dat` next to the tables: `"off"`, `"warn"` (default; 1 WARNING per call that names the worst point) or `"raise"` (`EOSDomainError`). Off for tables with neither mask file; with only one, the first call raises `FileNotFoundError`, and a mask that breaks the rules of [Validity masks](../Reference/data.md#validity-masks) raises `ValueError`. The strict guard also reads the masks when this check is off. See [Lookups outside the valid window of the tables](solver-method-tuning.md#lookups-outside-the-valid-window-of-the-tables). |
| `eos_domain_tolerance_cells` | -- | Distance outside the window, in table entropy cells, beyond which a lookup point counts (default 5; must be finite and positive). |

### `[boundary_conditions]`

Thermal boundary conditions at the surface and CMB.

| Key | Unit | Description |
|-----|------|-------------|
| `outer_boundary_condition` | int | Surface BC mode. `1` = grey-body atmosphere, `4` = prescribed flux, `5` = prescribed temperature |
| `outer_boundary_value` | W/m² or K | Surface flux (mode `4`) or temperature (mode `5`, a positive finite value inside the range the phase evaluator reaches at the surface pressure; not used in mode `1`); see [Surface boundary conditions](../Explanations/surface_bc.md) |
| `inner_boundary_condition` | int | CMB BC mode. `1` = core cooling, `2` = prescribed flux, `3` = prescribed temperature, which the entropy solver does not impose. For `2` with `energy_balance`, set `use_jax_jacobian = false`. JAX cannot impose this flux. |
| `inner_boundary_value` | W/m² or K | CMB flux (mode `2`); not used in mode `1`, and without effect in mode `3` |
| `emissivity` | -- | Surface emissivity (used in mode `1`) |
| `equilibrium_temperature` | K | Radiative equilibrium temperature (mode `1`) |
| `core_heat_capacity` | J/kg/K | Core specific heat capacity; not used with `core_bc = "core_module"`, which takes `c_p`, or `core_cp_override` with `profile_source = "paleos"`, from `core_module_params` ([parameters](../Explanations/core_bc.md#parameters)) |
| `core_module_params` | table | Settings of `core_bc = "core_module"`, as `[boundary_conditions.core_module_params]` ([parameters](../Explanations/core_bc.md#parameters)) |
| `tfac_core_avg` | -- | Core adiabat correction factor (default 1.147; Bower et al. (2018)[^cite-bower2018] Table 2) |
| `param_utbl` | bool | Enable upper-thermal-boundary-layer parameterisation (default false) |
| `param_utbl_const` | K⁻² | UTBL constant in $\Delta T = b\,T^3$ |
| `core_bc` | str | CMB BC mode. `energy_balance` (SPIDER's formula with the entropy slope of the CMB node, length $N+1$, **default and PROTEUS production**), `quasi_steady` (alpha-factor, state length $N$), `gradient` (entropy gradient as state, length $N+2$, experimental), `bower2018` (parity-only, not recommended), or `core_module` (the core evolution module, length $N+2$ plus the shell cells with `stratification = true`, needs `inner_boundary_condition = 1`). Any other value is refused. |
| `top_node` | str | Entropy of the top basic node, the surface node. Where the entropy rises towards the surface, both values give it the entropy of the top cell ([Surface boundary conditions](../Explanations/surface_bc.md#the-surface-node-in-modes-1-and-4)). Where it falls, `linear` (default) extends the line through the top 2 cells to the surface; `limited` shortens that step smoothly near the lower edge of the EOS entropy table, so the node rises with the top cell and, with the top cell in the table, stays in the table (`aragog.mesh.top_node_entropy`). `limited` is refused on `core_bc = "gradient"`: when the config is read, on a later assignment of either key on a `BoundaryConfig`, and when the mesh is built, which also covers a parsed parameter object changed after loading. Any other value is refused. |
| `subgrid_lid` | bool | Carry a conductive crust thinner than the top cell as two extra states, its thickness and its energy per area (default false; see [Surface lid](../Explanations/surface_lid.md)). Needs `outer_boundary_condition = 1` or `5`, or `4` with `lid_mush_base`, and the EOS tables or the constant-property mode of [Surface lid](../Explanations/surface_lid.md#on-a-constant-property-column); refused on `core_bc = "gradient"` or `"bower2018"`, and with `param_utbl = true` because the lid replaces the surface flux that the correction acts on. A registered JAX factory must be built with the lid (`lid_params=solver.jax_lid_params()`, called again at each build); the constant-property mode and outer boundary 5 run on the NumPy right-hand side only. |
| `lid_delta_on` | m | Steady crust thickness above which the lid acts (default 1); finite and positive, and below 0.8 of the top-cell width, with `lid_mush_base` below its hand-over at 0.7 (checked at solver setup; a larger value is refused with the width named). |
| `lid_delta_lo` | m | Thickness of the hidden lid and of the melt-back stop (default `lid_delta_on / 2`); in (0, `lid_delta_on`). |
| `lid_mush_base` | bool | Crust base at the solidus, with the eddy-diffusivity floor as base flux (default false); set it for a molten start with the solid rheology. Needs `subgrid_lid`, the solid rheology and `kappah_floor` > 0; needs the EOS tables (refused in the constant-property mode), `lid_delta_on` below 0.7 of the top-cell width and a solidus of at least 1000 K at the top-cell pressure; the SPIDER and PALEOS MgSiO3 tables have 1439 K and 1421 K at the surface. Below 1000 K the heat-jump band of the lid start reaches past the floor gap (`LID_DH_MIN / LID_FLOOR_GAP`). A phantom start with a live lid below the top-cell floor ($S_\mathrm{sol}$ + 1 J/kg/K) is refused, a set or carried lid starts down to $S_\mathrm{sol}$ + 0.5 J/kg/K, and any start where the heat jump of the base is below 1000 J/kg is refused. |
| `lid_surface_flux_cap` | W/m² | Largest flux of the lid surface in a call; the caller sets it to the flux the atmosphere gave the lid (default none: no cap). Finite and positive; only with `surface_temperature`, `outer_boundary_condition = 4` and `lid_mush_base` |
| `lid_surface_flux_slope` | W/m²/K | Slope $F'$ of the atmosphere flux with the surface temperature; above the cap the lid surface carries `lid_surface_flux_cap` $+ F' (T_s -$ `surface_temperature`$)$ (default none: the cap alone, as 0). Finite and 0 or above; only with `lid_surface_flux_cap` |
| `surface_flux_slope` | W/m²/K | Slope $s$ of the atmosphere flux with the surface temperature: the surface flux follows the surface node through the call, `outer_boundary_value` $+ s (T_s -$ `surface_flux_reference_temperature`$)$ (default none: the flux is held; see [A surface flux that follows the surface temperature](../Explanations/surface_flux_slope.md)). Finite and 0 or above; only with `outer_boundary_condition = 4` and without `subgrid_lid`; set together with the next field |
| `surface_flux_reference_temperature` | K | Surface temperature at which the atmosphere gave `outer_boundary_value`, as in the output `T_magma` (default none). Finite and above 0; set together with `surface_flux_slope` |
| `surface_temperature` | K | Surface temperature of the planet, held through a call; the caller sets it between calls (default none). With `outer_boundary_condition = 4` and `lid_mush_base` the lid surface is held at it (none: the lid takes the flux value). With `core_bc = 'core_module'` the CMB law takes the contrast from the core to this surface, except with `outer_boundary_condition = 5`, which has its own surface temperature; without it the top mantle cell stands in. Finite and positive. The key `lid_surface_temperature` is a deprecated name of it: a TOML, INI or dict config with it loads with a FutureWarning (with the default warning filters, shown once per process for TOML and dict configs and once for INI configs), and a section with both names at 2 values is refused. In an INI config a value `none` of either name counts as unset. |
| `open_lid_flux` | W/m² | Flux $L$ that the last atmosphere balance gave the lid, per lid area; with the 3 fields below, the open part $1 - w$ of a lid surface ($w$ the lid weight) follows the atmosphere within a call (default none; see [Surface lid](../Explanations/surface_lid.md#the-open-part-within-a-call)). Finite, any sign. The 4 open-part fields are set together or not at all, only with `outer_boundary_condition = 4` and `lid_mush_base`; a partial set is refused, naming the missing fields. None of them: the open part carries $1 - w$ times the flux value |
| `open_surface_slope` | W/m²/K | Slope $F'$ of the atmosphere flux with the surface temperature, for the open part (default none). Finite and 0 or above; 0 keeps the open part at its start value $F_\mathrm{atm} - w L$ through the call. Set with the other 3 open-part fields: all 4 or none |
| `open_skin_conductance` | W/m²/K | Conductance $G$ of the skin of the open surface, from the melt to the surface (default none). Finite and above 0. Set with the other 3 open-part fields: all 4 or none |
| `open_lid_conductance` | W/m²/K | Conductance $G_l$ of the lid area, the drop of the lid flux per K of surface warming (default none). Finite and 0 or above. Set with the other 3 open-part fields: all 4 or none |
| `lid_handover_cells` | int | The lid hands over to the mesh when the lid-base isotherm of the solid rheology reaches the face below this many top cells, while the stagnant lid of the solid rheology is active and the top cell is below the rheological transition (default 3, at least 1; the mesh needs more than `lid_handover_cells` cells, checked at solver setup). Used with the solid rheology and `stress_closure_mode = 'lid'`. Without the rheology the lid hands over when the top cell cools to its solidus; with `lid_mush_base` it hands over at 0.7 of the top-cell width, with any closure, and does not use this field; with another closure and no mush base it never hands over. |
| `lid_ra_crit` | -- | Critical Rayleigh number of the boundary-layer flux under the lid (default 450); finite and positive. |

### `[mesh]`

Spatial discretisation and pressure-density profile.

| Key | Unit | Description |
|-----|------|-------------|
| `outer_radius` | m | Planet (mantle top) radius |
| `inner_radius` | m | CMB radius |
| `number_of_nodes` | -- | Number of basic-grid nodes (cell faces) |
| `mixing_length_profile` | str | `"nearest_boundary"` (distance to nearer mesh boundary) or `"constant"` (a fixed fraction of mantle thickness; see `mixing_length_constant_fraction` below). With `inner_boundary_condition = 1` and `core_bc` set to `"energy_balance"` or `"gradient"`, use `"constant"`. Aragog refuses `"nearest_boundary"` because it gives zero mixing length at the CMB. Neither core option with this inner boundary condition permits `outer_boundary_condition = 5`. For other combinations, boundary condition 5 requires zero mixing length at the surface (`"nearest_boundary"`, or `"constant"` with `mixing_length_constant_fraction = 0`) |
| `mixing_length_constant_fraction` | -- | Fraction of mantle thickness used as the mixing length when `mixing_length_profile = "constant"`. Ignored otherwise. Default 0.25 |
| `core_density` | kg/m³ | Mean core density; not used with `core_bc = "core_module"`, which takes the core density from the Gaussian profile keys of `core_module_params`, or from `core_profile_file` with `profile_source = "paleos"` ([parameters](../Explanations/core_bc.md#parameters)) |
| `eos_method` | int | `1` = analytic Adams-Williamson; `2` = external file (`eos_file`) |
| `surface_density` | kg/m³ | Surface mantle density (Adams-Williamson), from a fit to the lower mantle of the Earth. It sets the mass of each mantle cell when `eos_method = 1` (see [The mass of a cell](../Explanations/energy_equation.md#the-mass-of-a-cell)). Default 4078.95095544 (SPIDER `-adams_williamson_rhos`) |
| `gravitational_acceleration` | m/s² | Scalar gravity for Adams-Williamson; superseded by the per-node profile from `eos_file` when `eos_method = 2`. A scalar must be finite and positive; a per-node profile must be finite on every row and positive at every mesh node, or `initialize()` raises. Default 9.81 |
| `adiabatic_bulk_modulus` | Pa | $K_S$ in Adams-Williamson. Default 260e9 |
| `adams_williamson_beta` | -- | A-W exponent $\beta$; `0.0` derives it from $K_S$. Default 0.0 |
| `surface_pressure` | Pa | Atmospheric overburden added to the pressure integration. Default 0.0 |
| `mass_coordinates` | bool | If true, use a SPIDER-parity mass-coordinate grid with Newton-solved spatial radii. Default true (PROTEUS production); set false for uniform spacing in radius |
| `eos_file` | str | Path to the structure file (`r [m]`, `P [Pa]`, `rho [kg/m³]`, `g [m/s²]`, optionally the temperature and the silicate mass fraction; [columns](../Explanations/pressure_eos.md#standalone-use)) used when `eos_method = 2`. PROTEUS supplies a Zalmoxis-generated file via this key. A relative path resolves against the directory of the config file first, then the working directory. |
| `gas_pressure_now` | Pa | Current surface pressure, a finite number of at least 0. The pressures of `eos_file` move by its difference from the surface pressure of the structure solve ([Pressures that follow the atmosphere](../Explanations/pressure_eos.md#pressures-that-follow-the-atmosphere)). By default the key is not set, and the pressures stay those of the file. They also stay when the key is set and the file has no [last line](../Reference/data.md#external-mesh-file-eos_method-2) with the pressure of its solve; Aragog then logs 1 warning. With the key set, `aragog run` takes `surface_temperature` at the pressure of the surface node. Not used with `eos_method = 1` |
| `surface_cell_thickness` | m or `"uniform"` | Thickness of the outermost basic cell. `"uniform"` (default) makes it the top cell of the uniform mesh of the same coordinate mode. `0` leaves that end unset; otherwise a value of at least 2 m and below the uniform radial cell `(outer_radius - inner_radius) / (number_of_nodes - 1)`. With only one end set, the cells at the other end grow. See [Mesh refinement](mesh-refinement.md) |
| `cmb_cell_thickness` | m | Thickness of the innermost basic cell: `0` leaves that end unset, otherwise a finite value of at least 2 m. Default `3000.0`. A value at or above the bottom cell of the uniform mesh of the same coordinate mode gives no CMB refinement. With `0` here and `"uniform"` at the surface the mesh is the uniform mesh |

### `[energy]`

Heat-transport switches, transport parameters, and integrator selection.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `conduction` | bool | -- | Conductive flux $-k\,[(T/c_p)\partial S/\partial r + (\partial T/\partial P)_S\,\partial P/\partial r]$ |
| `convection` | bool | -- | Convective flux $\rho T\kappa_h(-\partial S/\partial r)$, driven when $\partial S/\partial r < 0$, with the floor up to `convective_threshold` |
| `gravitational_separation` | bool | -- | Rise of melt and settling of crystals; at each face the flux follows from the melt fractions of the 2 cells ([Settling of crystals](../Explanations/separation_flux.md)). The setup stops with an error where the tables give the flux law more than 1 peak |
| `separation_subcell` | bool | false | Melt fractions at the faces of the separation flux: `false` takes the means of the 2 cells, `true` the profile inside the cells, with the height of a freezing front in its cell ([Melt fractions at a face](../Explanations/separation_flux.md#melt-fractions-at-a-face)) |
| `separation_heat` | str | `"phase"` | Heat that 1 kg of melt carries as it moves against the crystals: `"phase"` is the heat of the phase change at the melt fraction of the flux, `"interval"` the heat that melts the rock from the solidus to the liquidus, as in SPIDER ([The heat that moves with the melt](../Explanations/separation_flux.md#the-heat-that-moves-with-the-melt)). With `"phase"` the setup stops with an error where the tables leave no heat for the phase change |
| `separation_follows_temperature` | bool | false | Limit the separation of melt and crystals so that latent heat moves only into colder rock. The [temperature limit](../Explanations/separation_flux.md#direction-of-the-heat-flux) uses cell means with either choice of `separation_subcell`. It has no effect without gravitational separation. |
| `mixing` | bool | -- | `true` adds the chemical mixing flux, Bower et al. (2018)[^cite-bower2018] Eq. 9 with the gradient of the cell melt fractions ([Two-phase flow](../Explanations/two_phase_flow.md#chemical-mixing-of-melt-fraction)). It counts the latent heat of a mush a second time, so a model of a planet uses `false` ([The heat flux of a mush](../Explanations/mush_heat_flux.md)) |
| `radionuclides` | bool | -- | Internal radiogenic heating from any `[radionuclide_*]` sections |
| `tidal` | bool | -- | Tidal heating from `tidal_array` |
| `eddy_diffusivity_thermal` | float | 1.0 | Scalar multiplier on $\kappa_h$. Negative values pin $\kappa_h$ to the absolute value (SPIDER convention); with `outer_boundary_condition = 5`, a negative, NaN or infinite value is refused |
| `eddy_diffusivity_chemical` | float | 1.0 | Factor on the mixing-length $\kappa_h$, before the floor and before `eddy_diffusivity_thermal`, that gives $\kappa_c$. A negative value sets $\kappa_c$ to its magnitude on every node, at every `mlt_switch_width`. With `mlt_switch_width` $w > 0$, a positive setting is multiplied by the weight $r$ of the [onset law](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient), 0 on a stable face. |
| `kappah_floor` | m²/s | 10.0 | Phase-modulated lower bound on $\kappa_h$. Default 10.0 (PROTEUS production); set 0.0 for textbook MLT |
| `convective_threshold` | J kg⁻¹ K⁻¹ m⁻¹ | 0 | Entropy gradient $D$: the mixing-length drive acts only where $\partial S/\partial r < 0$ and uses at least $D$ there, and the `kappah_floor` applies up to $\partial S/\partial r = D$, so nodes with $0 \le \partial S/\partial r < D$ get the floor alone. Finite and $\ge 0$; a value above 0 needs `mlt_switch_width = 0` and is refused at the default width. With `mlt_switch_width = 0` the default `0.0` gives the $\partial S/\partial r < 0$ switch of SPIDER; $D = 10^{-6}$ gives one end state in 3 replayed coupled calls that end in one of 2 states under that switch, but $D > 0$ can stall CVODE at a node whose gradient stays near 0, also at `rtol` = $10^{-8}$ ([When a CVODE call stalls](solver-method-tuning.md#when-a-cvode-call-stalls)). See [Heat transport](../Explanations/heat_transport.md#the-hard-switch-and-the-convective-threshold) for $D$ |
| `mlt_switch_width` | J kg⁻¹ K⁻¹ m⁻¹ | 1e-8 | Width $w$ of the onset of the mixing-length law at $\partial S/\partial r = 0$: with $x = -\partial S/\partial r$ the drive is $x^2/(x + w)$ for $x > 0$ and 0 otherwise, and the weight $r = s^2(3 - 2s)$, $s = \min(\max(x/w, 0), 1)$, multiplies the `kappah_floor` and a positive-setting $\kappa_c$. For positive eddy diffusivity factors and $w>0$, $\kappa_h$ and $\kappa_c$ vanish on stable faces, except where the CMB copies $\kappa_h$ from node 1 (inner mode 2 or 3). A negative thermal factor sets a constant before the weighted floor acts. `0` or a value from `1e-30` to `1e3`; `0` gives the hard switch, the only setting where `convective_threshold` can be above 0. See [Mixing-length theory](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient) |
| `phi_step_cap` | -- | none | Per-call $\Delta\Phi_\mathrm{global}$ cap. When `> 0` and at least one cell starts the call near or inside the melting interval or below its solidus, a SUNDIALS root function fires at the step where the mass-weighted global melt fraction $\Phi_\mathrm{global}$ or the melt fraction of one cell has changed by `cap` from its value at `solve()` entry. `0.05` is a useful value to study a 1 M$_\oplus$ run. Without the key, or with 0 or a negative value, there is no cap. |
| `surface_temperature_step_cap` | K | none | Ends a call where the surface temperature has cooled or warmed by this number since the start of the call; `dt_actual` gives the time reached. It acts at any melt fraction, as a SUNDIALS root function or an event of the SciPy methods. Finite and above 0, any other value is refused; refused on `core_bc = "gradient"` and with `subgrid_lid = true` ([why](../Explanations/surface_flux_slope.md#the-limit-on-the-change-of-the-surface-temperature)). |
| `cmb_transition_levels` | int | 0 | Number $n$ of equal melt intervals between the liquidus and the solidus of the lowest mantle cell. While that cell freezes, a call ends where its melt fraction reaches the next level $k/n$, and `SolverOutput.cmb_melt_level` gives the level. `0` (off) or an integer from 2 to 200. The gradient core and the JAX solver do not use it ([Melt levels of the lowest cell](../Explanations/phi_step_cap_rationale.md#melt-levels-of-the-lowest-cell)) |
| `temperature_step_cap` | K | none | As `phi_step_cap`, on the temperature change of one cell |
| `entropy_step_cap` | J kg⁻¹ K⁻¹ | none | As `phi_step_cap`, on the entropy change of one cell |
| `phase_boundary_entropy_margin` | J kg⁻¹ K⁻¹ | 200 | How near to a phase boundary a cell must be for the step limits to act |
| `eos_floor_margin` | J kg⁻¹ K⁻¹ | 0 | EOS floor margin $m$; the default 0 leaves the floor off, and a positive margin turns it on (100 is the tested value). With the floor off, a drain past the table minimum meets the [EOS table guard](solver-method-tuning.md#eos-table-guard): with the rheology off the call fails with status -1, and with the rheology on an invariant raises. With the floor on, a root function (CVODE) or a terminal event (scipy) ends the call when the smallest cell entropy, or the entropy of the top basic node where that is smaller, reaches the table minimum plus $m$, or plus $m/2$ when the call starts below the minimum plus $m$; the call returns a shorter step. The top basic node sets the surface temperature; with `top_node = "limited"` or `outer_boundary_condition = 5` the cells alone count. A call that starts at or below the minimum plus $m/2$ arms a level at half its distance to the minimum and does not advance (status 1) when its entropy falls fast enough to reach that level before the call ends, and a caller that retries with a shorter span, such as the PROTEUS retry ladder, can then advance. A start at the table minimum (within $2 \times 10^{-6} m$) does not advance on any fall at any span, and a start at or below the minimum, also of the extrapolated top node alone, or so close to it that no level fits between them, does not advance at all. A call whose stop lands below the minimum through the root location error, which grows with the call time, is discarded as a refusal (see the solver tuning page). A missing key keeps the default 0; `0` or a negative value disables it (`None` too, outside TOML, which has no `None`), and a margin as large as the entropy span of the tables is refused. PROTEUS has no key for it, so PROTEUS runs have the floor off. See [Solver method tuning](solver-method-tuning.md#eos-floor) |
| `phase_boundary_cap` | str | `"rate"` | Step-size cap near or inside the two-phase band. `"fixed"` uses 1 yr. `"rate"`, the default (also when unset), uses event-driven CVODE segments with `max_step` set to 0.1 of the shortest time to reach a phase boundary, clipped to `[1, phase_boundary_max_step_yr]` yr while melt is present. If the first limit of a call is below 90 yr, it can rise to at most 1/400 of the time since the call start, the last event or the last fall, and fall again ([details](../Explanations/phi_step_cap_rationale.md#how-the-limit-follows-the-state-inside-a-segment)). A segment that starts with the mantle at or below the solidus has no upper bound on its initial rate estimate and ends where a cell passes its solidus. Every segment that starts with the mantle at or below the solidus uses $\mathtt{rtol} \le 10^{-9}$ and $\mathtt{atol} \le 10^{-8}/\text{state\_scale}$. Inside the stiff zone ($\delta = \max(3w \max_j(S_{\mathrm{liq},j}-S_{\mathrm{sol},j}), 10\ \mathrm{J\,kg^{-1}\,K^{-1}})$, with $w = \mathtt{matprop\_smooth\_width}$), or above the solidus and below the rate floor, the estimate uses the distance to the nearer boundary, at least $0.5\,\delta$. The gradient core and the scipy integrators use 1 yr in both modes. On CVODE the segments of a `"rate"` call arm within the larger of `phase_boundary_entropy_margin` and $\delta$; the step caps, `"fixed"`, the gradient core and the scipy integrators use `phase_boundary_entropy_margin`. At the default `rtol` $= 10^{-8}$ and upper bound of 100 yr, `"rate"` stays within $2 \times 10^{-4}$ K of a `"fixed"` run at `rtol` $= 10^{-10}$ in the cases of the table on the [energy equation](../Explanations/energy_equation.md) page; an `rtol` above $10^{-7}$ makes the rate cap log one warning. |
| `phase_boundary_max_step_yr` | yr | 100 | Upper bound on the CVODE rate estimate with melt present and on increases between events. Values from 100 to 10000 yr are valid. A fully solid segment can start above this bound. It has no effect outside rate segments, including the fixed policy, the gradient core and SciPy integrators. |
| `phase_smoothing` | str | `"tanh"` | Weight in the gravitational separation law at melt fraction $x \in [0,1]$. `"tanh"` uses SPIDER's two-branch function with width `matprop_smooth_width` (default 0.01). Its weight is 0.5 at the solidus and the liquidus. `"cubic_hermite"` gives $16x^2(1-x)^2$. For either weight, the factor $x(1-x)$ makes the law zero at $x=0$ and $x=1$. The mixing flux has its own smooth clip of the cell melt fraction. |
| `solver_method` | str | `"cvode"` | ODE integrator. `"cvode"` selects SUNDIALS CVODE via `sundials4py` (default); `"radau"` and `"bdf"` use scipy `solve_ivp`. If the CVODE import fails, a stratified core uses BDF. Other cores use Radau. |
| `use_jax_jacobian` | bool | true | When `solver_method = "cvode"`, install a JAX-traced analytic Jacobian instead of the finite-difference Jacobian. Requires JAX and a registered factory (PROTEUS registers it); without a factory the solver uses the FD Jacobian. A registered factory falls back to the FD Jacobian only for `core_bc` `bower2018` or `gradient`; any other factory error, also a missing JAX, stops the solve. |
| `tidal_array` | array[float] | `[0.0]` | Per-staggered-node tidal heating in W/kg. Length must be `1` (broadcast scalar) or `number_of_nodes - 1` |

### `[initial_condition]`

Initial entropy profile (mapped from the temperature inputs via the EOS).

| Key | Unit | Description |
|-----|------|-------------|
| `initial_condition` | int | `1` (default) and `3`: `aragog run` starts from one uniform entropy, the one at which the EOS gives `surface_temperature` at the surface pressure. `2`: the file is read but not used, and `aragog run` needs `--initial-entropy`. For any other start, call `EntropySolver.set_initial_entropy(S)` from Python |
| `surface_temperature` | K | Top temperature for modes `1` and `3` |
| `basal_temperature` | K | Read, but not used by the entropy solver or by `aragog run` |
| `init_file` | str | Path to a table that is loaded when `initial_condition = 2`; the solver does not use it. A relative path resolves against the directory of the config file first, then the working directory. |

When the PROTEUS wrapper drives Aragog the initial entropy is supplied directly via `EntropySolver.set_initial_entropy()`; the section keys are still parsed but the values are overridden by the call.

### `[phase_liquid]` and `[phase_solid]`

End-member phase properties. Write numbers only. The parser also accepts the path of a lookup table for each key except `melt_fraction`, but the solver reads no such table.

| Key | Unit | Description |
|-----|------|-------------|
| `density` | kg/m³ | Reference density |
| `viscosity` | Pa·s | Dynamic viscosity |
| `heat_capacity` | J/kg/K | Specific heat capacity |
| `melt_fraction` | -- | Reference melt fraction (`0` for solid, `1` for liquid) |
| `thermal_conductivity` | W/m/K | Thermal conductivity |
| `thermal_expansivity` | 1/K | Thermal expansivity |
| `entropy` | J/kg/K | Optional reference entropy |

With EOS tables, as in every PROTEUS run, $\rho$, $c_p$, $\alpha$ and $T$ come from the tables, while `thermal_conductivity` and `viscosity` of each phase are still used. The solver does not use the other per-phase keys. The constant-properties path takes its values from the `const_*` keys of `[phase_mixed]`; with `[phase_solid.rheology]` enabled it does not use `const_log10visc`, and `viscosity` of `[phase_solid]` is the reference of the solid viscosity.

### `[phase_solid.rheology]`

Solid-state mantle rheology, Arrhenius creep, Byerlee yielding, stagnant-lid boundary layer stress closure, and mixing-length convection scaling. The optional saturating integral activation law couples `activation_energy`, `activation_volume`, and `activation_volume_decay_pressure` through $H(P) = E_a + V_0 P_\text{decay} (1 - \exp(-P / P_\text{decay}))$; activation_volume and a finite activation_volume_decay_pressure require activation_energy; with enabled = true, activation_energy must be positive. See [`docs/Explanations/solid_state_convection.md`](../Explanations/solid_state_convection.md) for theory and derivations.

<!-- rheology-config-reference:start -->
| Key | Type | Unit | Default | Range | Effect |
|-----|------|------|---------|-------|--------|
| `enabled` | `bool` | -- | `false` | `true` \| `false` | Enable solid-state mantle rheology and variable viscosity |
| `g_homologous` | `float` | -- | `25.0` | \[0, inf); (0, inf) when enabled and activation_energy is unset | Homologous temperature scaling factor in activation enthalpy H(P) |
| `t_sol_0` | `float` | K | `1400.0` | (0, inf) | Zero-pressure solidus temperature for linear solidus and enthalpy normalization |
| `dt_sol_dp` | `float` | K/Pa | `2.4e-08` | \[0, inf) | Linear solidus Clapeyron slope when table solidus is absent |
| `arrhenius_t_ref` | `float` | K | `1600.0` | (0, inf) | Reference temperature where mantle viscosity equals reference value at P=0 |
| `viscosity_max_log10` | `float` | log10(Pa·s) | `40.0` | (20, 300] | Logarithmic viscosity ceiling preventing numerical overflow in cold lithosphere |
| `water_prefactor` | `float` | -- | `1.0` | (0, inf) | Viscosity multiplier accounting for mantle hydration and volatile content |
| `yield_stress_c` | `float` | Pa | `50000000.0` | \[0, inf) | Cohesion intercept in Byerlee brittle frictional yielding criterion |
| `yield_stress_mu` | `float` | -- | `0.6` | \[0, inf) | Friction coefficient in Byerlee brittle frictional yielding criterion |
| `yield_stress_max` | `float` | Pa | `500000000.0` | (0, inf) | Maximum ductile yield stress ceiling capping frictional strength at depth |
| `stress_closure_mode` | `str` | -- | `"lid"` | `"lid"` \| `"local"` | Boundary-layer stress closure mode: "lid" for stagnant lid, "local" for local stress |
| `interior_flux_fraction` | `float` | -- | `0.05` | \[0.05, 0.5] | Threshold on the convective flux fraction F_conv/F_tot (f_conv,min) |
| `lid_base_mode` | `str` | -- | `"rheological"` | `"rheological"` \| `"fixed"` | Stagnant-lid base criterion: "rheological" for viscosity contrast, "fixed" for isotherm |
| `lid_base_temperature` | `float` | K | `1400.0` | (0, inf) | Prescribed temperature at stagnant-lid base when lid_base_mode is "fixed" |
| `lid_contrast_coeff` | `float` | -- | `2.2` | (0, inf) | Multiplier $c$ on rheological temperature contrast setting lid base isotherm $T_\text{lid,iso} = T_i - c \, \Delta T_\text{rh}$ |
| `lid_mask_width_cells` | `float` | cells | `1.0` | (0, inf) | Smoothing transition width at stagnant-lid base in cell units |
| `phi_visc_single` | `float` | -- | `0.5` | (0, 1) | Melt fraction above which the single-phase part of the [viscosity blend](../Explanations/phase_transitions.md#two-stage-spider-parity-blend) is the melt viscosity (`viscosity` in [`phase_liquid`](#phase_liquid-and-phase_solid)); at or below it, the solid-branch viscosity: the Arrhenius viscosity of this section, and in the mixing-length convection the effective viscosity of the stress closure. Read only with `enabled = true`; with `enabled = false` the threshold is 0.5 and the solid branch is the `viscosity` field of [`phase_solid`](#phase_liquid-and-phase_solid). The range is checked in both cases |
| `mlt_bottom_slope` | `float` | -- | `1.0` | (0, 1] | Mixing-length boundary slope factor at core-mantle boundary (bottom boundary); read only with `enabled = true`, see [Solid-state convection](../Explanations/solid_state_convection.md#viscosity-contrast-dependent-mixing-length-slope) |
| `s_top_inf` | `float` | -- | `0.22` | (0, 1] | Asymptotic top mixing-length slope at infinite viscosity contrast |
| `c_theta` | `float` | -- | `0.15` | \[0, inf) | Sensitivity of top mixing-length slope to rheological temperature contrast scale theta; no effect when stress_closure_mode is "local" |
| `activation_energy` | `float \| None` | J/mol | `null` | (0, inf) when enabled | Activation energy Ea in saturating integral enthalpy law; homologous scaling when unset |
| `activation_volume` | `float` | m³/mol | `0.0` | \[0, inf) | Zero-pressure activation volume V0 in saturating integral enthalpy law |
| `activation_volume_decay_pressure` | `float` | Pa | `inf` | (0, inf] | Pressure decay scale P_decay for activation volume saturation; linear when inf |
<!-- rheology-config-reference:end -->

### `[phase_mixed]`

Mixed-phase (mushy) parameters and the optional constant-properties analytical mode.

| Key | Unit | Default | Description |
|-----|------|---------|-------------|
| `latent_heat_of_fusion` | J/kg | -- | Required, but no mode uses it: the heats of the phase change come from the EOS tables |
| `rheological_transition_melt_fraction` | -- | -- | Critical melt fraction for the viscosity transition; finite under `ra_crit_cmb = "phase"`; at most 0.7 with the solid rheology, `gravitational_separation = true` and `separation_viscosity = "mixture"` ([limits](../Explanations/separation_flux.md#which-transitions-give-1-peak)) |
| `rheological_transition_width` | -- | -- | Width of the tanh viscosity blend; finite and above 0 under `ra_crit_cmb = "phase"`. With tabulated properties, `gravitational_separation = true` and `separation_viscosity = "mixture"` finite and at least 0.002, and 0.05 to 0.2 with the solid rheology ([limits](../Explanations/separation_flux.md#which-transitions-give-1-peak)) |
| `solidus` | str | -- | Path to a solidus reference (legacy T-based; not consumed by the entropy solver) |
| `liquidus` | str | -- | Path to a liquidus reference (legacy T-based) |
| `phase` | str | -- | Phase label |
| `phase_transition_width` | -- | -- | Legacy smoothing width |
| `grain_size` | m | none, required | Grain size $a$ in the melt-solid mobility $F(\zeta)=K(\zeta)/\zeta$, the radius of a crystal that settles alone. The speed of separation grows with $a^2$, so a smaller value gives slower sinking |
| `matprop_smooth_width` | -- | 0.01 | Width of the blend between the two-phase and the single-phase properties at the solidus and the liquidus, in units of the melt fraction ([Phase transitions](../Explanations/phase_transitions.md#width-of-the-blend-at-the-solidus-and-the-liquidus)); when the configuration is built, a value at or below 0, at or above 1, below 10⁻³⁰⁰, NaN, a bool or a string is refused, and a value outside \[0.001, 0.05\] logs a warning |
| `melt_viscosity` | str | `"constant"` | Viscosity of the melt: `"constant"` takes `viscosity` of `[phase_liquid]`, `"mgsio3"` a law in temperature and pressure for liquid MgSiO$_3$ ([The viscosity of the melt](../Explanations/melt_viscosity.md)). The law is refused with `const_properties = true` |
| `separation_viscosity` | str | `"melt"` | Drag viscosity in $v_\mathrm{rel} = (\rho_s - \rho_l) g F(\zeta)/\eta$: `"melt"` (viscosity of the melt, set by `melt_viscosity`; SPIDER parity with `"constant"`) keeps separation active below `phi_rheo`, which collapses the CMB temperature in coupled caps-off runs; `"mixture"` (rheological-transition-blended bulk viscosity) locks separation up below `phi_rheo` and avoids that collapse, which is why PROTEUS defaults to `"mixture"` |
| `separation_buoyancy` | str | `"mixture"` | Buoyancy reference of the separation mobility $F(\zeta)$ at the porosity $\zeta$: `"mixture"` (McKenzie (1984)[^cite-mckenzie1984]) multiplies the Blake-Kozeny-Carman and Rumpf-Gupte terms by $(1-\zeta)$, and the Stokes term keeps the plain contrast, as under `"solid"` (dilute limit); `"solid"` (Abe (1995)[^cite-abe1995], SPIDER) uses no factor. The Abe benchmarks and the SPIDER parity runs use `"solid"` |
| `mush_buoyancy` | str | `"mean"` | [Buoyancy of a mush](../Explanations/mush_buoyancy.md). For `"mean"`, NumPy follows `cp_blend` and JAX always uses the latent heat model. With the default `"latent"` it uses the density contrast and the mean temperature of the phase boundaries. `"local"` uses the specific volume contrast and the cell temperature. It requires `cp_blend = "latent"` and `const_properties = false`. |
| `cp_blend` | str | `"latent"` | `"latent"` (SPIDER parity) or `"linear"` for the mushy $C_p$ rule |
| `const_properties` | bool | false | Enable the analytic constant-properties path, in which the phase evaluator takes no property from the EOS tables. `EntropySolver(parameters, None)` runs without tables; `aragog run` still uses them for the output temperatures and the step control |
| `const_rho` | kg/m³ | 4000 | Constant density when `const_properties = true` |
| `const_Cp` | J/kg/K | 1000 | Constant heat capacity |
| `const_alpha` | 1/K | 1e-5 | Constant thermal expansivity |
| `const_cond` | W/m/K | 4.0 | Constant thermal conductivity |
| `const_log10visc` | -- | 2.0 | Constant log₁₀ viscosity |
| `const_T_ref` | K | 3500 | Reference temperature for $T(S) = T_\mathrm{ref}\exp((S - S_\mathrm{ref})/C_p)$ |
| `const_S_ref` | J/kg/K | 3000 | Reference entropy in the same expression |

## Loading configuration in Python

```python
from aragog.parser import Parameters

# From a TOML or INI file (auto-detected by suffix)
params = Parameters.from_file("path/to/config.toml")

# From a dictionary (used by PROTEUS via Config.from_dict)
from aragog.config import Config
params = Config.from_dict(config_dict)
```

Both calls return a `Parameters` dataclass; the `Config` facade exists primarily for the dict-driven path used by the PROTEUS wrapper.

`Parameters.from_file` dispatches on file suffix:

| Suffix | Loader | Semantics |
|---|---|---|
| `.toml` | stdlib `tomllib` | TOML: quoted strings (`"nearest_boundary"`) and `# ...` inline comments. Strings round-trip without surrounding quotes; comments are stripped before type coercion. |
| `.cfg`, `.ini`, others | `typed_configparser` | INI: bare unquoted strings (`nearest_boundary`). No inline comment support; values are read verbatim, quotes included. |

Use the format matching the file you are writing: a `.toml` file must use TOML conventions, an `.ini` / `.cfg` file must use INI conventions. Mixing the two (e.g. quoted strings in a `.cfg`) is a common cause of `Mixing length profile is unknown` errors.

## Legacy INI format

The legacy `.cfg` format is still parsed. Example files live under `src/aragog/cfg/`. Keys and section names match the TOML schema; only the surface syntax differs (no quotes around strings, no `#` inline comments).

[^cite-abe1995]: Y. Abe, *Basic equations for the evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Scientific Publishing Company, 215-230, 1995.

[^cite-mckenzie1984]: Dan McKenzie, *[The generation and compaction of partially molten rock](https://doi.org/10.1093/petrology/25.3.713)*, Journal of Petrology, 25, 713–765, 1984.

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
