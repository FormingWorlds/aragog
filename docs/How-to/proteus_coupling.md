# Coupling Aragog to PROTEUS

This page is the practical recipe for running Aragog as the interior-energetics module inside the PROTEUS framework.
The standalone Python API described in [Standalone usage](usage-paths.md) does *not* apply when Aragog is driven from PROTEUS.
PROTEUS bypasses Aragog's TOML loader entirely and builds the call-time configuration from its own `[interior_energetics]` and `[interior_energetics.aragog]` blocks.

For the theory behind this design, see [Coupling to PROTEUS (theory)](../Explanations/proteus_coupling.md).

!!! info "Audience"
    This guide assumes you already have a working PROTEUS install (see the [PROTEUS docs](https://proteus-framework.org/PROTEUS)) and a coupled atmosphere + interior + outgassing config.
    If you are running Aragog on its own, ignore this page and follow [Standalone usage](usage-paths.md).

---

## Minimal coupling block

In a PROTEUS TOML config, set Aragog as the energetics module with:

```toml
[interior_energetics]
module           = "aragog"
num_levels       = 80
rtol             = 1e-8
trans_conduction = true
trans_convection = true
trans_grav_sep   = true
trans_mixing     = false
heat_radiogenic  = true

[interior_energetics.aragog]
backend                     = "jax"          # CVODE + JAX analytic Jacobian
core_bc                     = "energy_balance"   # SPIDER formula, slope closure in the melt band
solver_method               = "cvode"
mass_coordinates            = true
atol_temperature_equivalent = 1e-8
```

This is the recommended pairing for a coupled run: SUNDIALS CVODE with the JAX-derived analytic Jacobian, the `energy_balance` core BC (SPIDER's formula with the entropy slope of the CMB node), and mass coordinates for SPIDER-equivalent meshing.

!!! tip "EOS table provenance"
    When `interior_struct.module = "zalmoxis"`, Zalmoxis writes the P-S tables of Aragog from the active PALEOS EOS into `<outdir>/data/spider_eos/`, or into the shared folder that `PROTEUS_PS_CACHE_DIR` names.
    Aragog reads them through its non-uniform grid loader; no manual pre-processing is needed.
    Phase-filtering the input PALEOS table breaks scipy's `RegularGridInterpolator`; the Zalmoxis-side generator writes the full rectangle, and you should not edit it between write and read.

---

## Solid-state convection in coupled runs

Solid-state mantle rheology (`[phase_solid.rheology]`: temperature-dependent Arrhenius creep, Byerlee yielding and stagnant-lid thermal resistance) is off by default in a coupled run. `interior_energetics.aragog.rheology.enabled = true` turns it on. See [Solid-state convection](../Explanations/solid_state_convection.md) for theory and benchmark verification.

---

## Backend selection

With `backend = "jax"` (default), PROTEUS registers a factory: a function that builds the rates and their [Jacobian](../Explanations/jax_jacobian_factory.md#how-the-jacobian-is-built) for CVODE.
Use it for coupled runs. It avoids the noise of a finite-difference Jacobian at production tolerances.

Use `backend = "numpy"` for development and for comparisons with SPIDER.
CVODE then estimates the Jacobian by finite differences of the NumPy rates.

```toml
[interior_energetics.aragog]
backend = "jax"     # production (default)
# backend = "numpy" # development / parity comparisons only
```

The `diffrax` direct-JAX integration path is research-only and is not exposed through the schema.

---

## Core boundary condition

Aragog supports five core-mantle boundary modes:

| Mode | When to use | Notes |
|---|---|---|
| `"energy_balance"` (default) | Production. SPIDER's formula, with the entropy slope of the CMB node in the melt band. | Implements the Bower et al. (2018)[^cite-bower2018] `bc.c::core_BC` formula. Adds `dSdr_cmb` as a state variable; conserves core enthalpy through the CMB. |
| `"quasi_steady"` | SPIDER parity tests only. | Alpha-factor heat-flux partition (heat-capacity-weighted). Gives a $\sim 19$% T_core offset against SPIDER on a typical Earth IC; do not use for new runs. |
| `"gradient"` | Numerical-experiment use. | Two boundary entropies promoted to state variables. |
| `"bower2018"` | Experimental. | Do not use for production. |
| `"core_module"` | Core evolution with inner-core growth. | The core evolution budget of `aragog.core` with a boundary-layer CMB flux; it does not use `core_density` and `core_heat_capacity`. See [Core BC modes](../Explanations/core_bc.md). |

```toml
[interior_energetics.aragog]
core_bc = "energy_balance"
```

The `energy_balance` mode requires `mass_coordinates = true` to avoid a basal-cell volume mismatch on the SPIDER mesh. Both flags default to production-correct values; do not change one without the other.

---

## Per-call melt-fraction cap (`phi_step_cap`)

Aragog has a SUNDIALS root function that limits the change of the melt fraction in one call. When `phi_step_cap > 0`, CVODE evaluates the change of the melt fraction since the start of the call at every internal step, and ends the call where the change of the mean or of one cell reaches the cap. A call that starts fully molten and well above the liquidus runs without it. [How it works](phi-step-cap.md#how-it-works) gives the function.

```toml
[interior_energetics.aragog]
phi_step_cap = 0.05      # a debugging control; off in a production run
# phi_step_cap = -1.0    # no cap, as without the key; an explicit 0.0 is refused at load
# phi_step_cap = 0.001   # very tight; only when oscillations show up early
```

With `phi_step_cap = -1.0`, or without the key, the root function is not registered. The scipy fallbacks (`solver_method = "radau"` or `"bdf"`) register the equivalent capping logic as a `solve_ivp` event with `terminal=True`, so the same TOML behaves consistently on all backends.

See the dedicated [`phi_step_cap` how-to](phi-step-cap.md) for tuning guidance.

---

## Phase-boundary step control

`interior_energetics.aragog.phase_boundary_cap` sets the step limit near a phase boundary. With its default `"rate"`, a call near a phase boundary is integrated as CVODE segments (see [energy equation](../Explanations/energy_equation.md)).
Set `phase_boundary_max_step_yr` in the same section to bound the rate estimate while melt is present and any increase between events.
PROTEUS accepts 100 to 10000 yr and requires Aragog support for any value except the default of 100 yr.

---

## Tolerances

Tolerances are set in two places: `interior_energetics.rtol` (the integrator side; Aragog does not use `interior_energetics.atol`) and `interior_energetics.aragog.atol_temperature_equivalent` (the temperature-scaled absolute tolerance Aragog converts internally to entropy units via $C_p / T$).

```toml
[interior_energetics]
rtol = 1e-8

[interior_energetics.aragog]
atol_temperature_equivalent = 1e-8
```

The `1e-8` temperature-equivalent default mirrors SPIDER's `atol = rtol = 1e-8` setting and eliminates the CVODE marginal-stability bifurcation that appeared at the first dt jump after equilibration with a looser `3e-7`. Tightening further has diminishing returns; loosening risks silent integration drift through the rheological transition.

---

## Energy-transport switches

Which heat transport processes should a coupled run have? In `[interior_energetics]` you switch each of the 4 transport terms and each source of internal heating on or off:

```toml
[interior_energetics]
trans_conduction = true     # solid conduction
trans_convection = true     # mixing-length convection
trans_mixing     = false    # mixing flux of Bower et al. (2018): a 2nd count of the latent heat
trans_grav_sep   = true     # gravitational separation flux: sinking crystals, rising melt
heat_radiogenic  = true     # heat of the isotopes of Ruedas (2017)
heat_tidal       = false    # off by default
```

For a planet, `trans_mixing = false` is the recommended setting, because the convective flux already carries the latent heat of a mush ([The heat flux of a mush](../Explanations/mush_heat_flux.md)). `true` adds Eq. 9 of Bower et al. (2018), to compare with that paper or with SPIDER.

PROTEUS refuses a configuration in which all 4 transport terms are off (`proteus.config._interior.valid_aragog`). `heat_radiogenic` adds the heat of each isotope for which the concentration of the element and the mass ratio of the isotope are both above 0. The rates come from Ruedas (2017)[^cite-ruedas2017] for ²⁶Al, ⁴⁰K, ⁶⁰Fe, ²³²Th, ²³⁵U and ²³⁸U.

---

## Radiogenic heating

When `heat_radiogenic = true`, Aragog reads abundances from the four PROTEUS-side keys:

```toml
[interior_energetics]
radio_tref = 4.567      # reference age [Gyr]; Earth formation (matches the schema default in proteus.config._interior)
radio_K    = 310        # K (all isotopes) at t = radio_tref [ppmw]
radio_U    = 0.031      # U (²³⁵+²³⁸) [ppmw]
radio_Th   = 0.124      # Th-232 [ppmw]
```

²⁶Al and ⁶⁰Fe are off by default, because `radio_Al26_abund` and `radio_Fe60_abund` (kg of the isotope per kg of the element) are 0. For PROTEUS coupled runs, the four-isotope $K/U/U/Th$ subset is sufficient unless you are modelling a $< 5$ Myr post-formation epoch where ²⁶Al matters.

The decay constants and specific-heat-production rates come from Ruedas (2017)[^cite-ruedas2017].

---

## External mesh handover (Zalmoxis)

When `interior_struct.module = "zalmoxis"`, Zalmoxis writes a five-column TSV (`r, P, rho, g, T`) to `<outdir>/data/zalmoxis_output.dat` on every successful re-solve. Aragog reads it inside `solver.reset()` to rebuild its mass-coordinate mesh; Aragog reads the first four columns and ignores the temperature column. An optional sixth column, the silicate mass fraction, limits the radiogenic heat to the silicate ([columns](../Explanations/pressure_eos.md#standalone-use)).

The handover is enforced by a schema check in `proteus.interior_struct.zalmoxis.validate_zalmoxis_output_schema`: top-of-mantle radius equality to relative tolerance $10^{-6}$, and mantle mass conservation to $5 \times 10^{-2}$. Aragog takes each new mesh in full: `interior_struct.zalmoxis.mesh_max_shift` limits the change of the radii only for the mesh file of SPIDER.

```toml
[interior_struct]
module          = "zalmoxis"
core_density    = "self"
core_heatcap    = "self"
```

For the full coupling theory see the [Coupling theory page](../Explanations/proteus_coupling.md#external-mesh-handover).

---

## Worked example: 1 $M_\oplus$ PROTEUS + Zalmoxis + Aragog

```toml
[planet]
mass_tot           = 1.0
temperature_mode   = "adiabatic_from_cmb"
tcmb_init          = 7199.0
tsurf_init         = 3830.0
tcenter_init       = 6000.0
ini_entropy        = 3900.0
prevent_warming    = false

[interior_struct]
module          = "zalmoxis"
core_frac       = 0.325
core_frac_mode  = "mass"
core_density    = "self"
core_heatcap    = "self"

[interior_struct.zalmoxis]
core_eos             = "PALEOS:iron"
mantle_eos           = "PALEOS-2phase:MgSiO3"
mushy_zone_factor    = 0.8
mantle_mass_fraction = 0.0
num_levels           = 150
outer_solver         = "newton"
update_interval      = 50000.0
update_dphi_abs      = 0.05
update_dtmagma_frac  = 0.05
equilibrate_init     = true
dry_mantle           = true

[interior_energetics]
module           = "aragog"
num_levels       = 80
rtol             = 1e-8
trans_conduction = true
trans_convection = true
trans_grav_sep   = true
trans_mixing     = false
heat_radiogenic  = true

[interior_energetics.aragog]
backend                     = "jax"
core_bc                     = "energy_balance"
solver_method               = "cvode"
mass_coordinates            = true
atol_temperature_equivalent = 1e-8
```

Run with:

```bash
nohup proteus start -c <this.toml> --offline > output/<run>/launch.log 2>&1 & disown
```

For numerically fragile anchors (wet 1 $M_\oplus$ at IW+4, reduced 1 $M_\oplus$ at IW-2), add `--deterministic`.

---

## Prioritised settings

The list below is the short version of "what actually matters" when you stand up a new coupled Aragog run.
Knobs are ordered from highest to lowest impact on results and stability.
Every default is read directly from `proteus.config._interior` (see `Aragog` and `Interior`); if a quoted default disagrees with the source, the source wins.

### 1. `interior_energetics.module`

**Default**: `"aragog"`. **Recommendation**: keep `"aragog"` for new production runs.

Pair Aragog with Zalmoxis (`interior_struct.module = "zalmoxis"`) for the production combination. The alternative `"spider"` energetics module is supported for parity comparisons but requires `core_frac_mode = "radius"` because SPIDER does not accept mass-mode core fractions.

### 2. `interior_energetics.aragog.backend`

**Default**: `"jax"`. **Recommendation**: stay on `"jax"`.

The analytic Jacobian from JAX has no finite-difference noise at production tolerances. The numpy path uses CVODE's finite-difference Jacobian and is for development and comparisons with SPIDER.

### 3. `interior_energetics.aragog.core_bc`

**Default**: `"energy_balance"`. **Recommendation**: keep `"energy_balance"`.

Implements Bower et al. (2018) `bc.c::core_BC`, with $1/(\partial T/\partial S)_P$ of the CMB node in place of $c_p/T$ ([the entropy slope at the CMB node](../Explanations/core_bc.md#the-entropy-slope-at-the-cmb-node)). The `"quasi_steady"` mode gives a $\sim 19$% T_core offset against SPIDER and is appropriate only for parity-test reproduction.

### 4. `interior_energetics.aragog.phi_step_cap`

**Default**: no cap. **Recommendation**: leave the key out in a production run.

The cap is a debugging control. Its SUNDIALS root function ends a call where the melt fraction has changed by the cap. At a normal freezing front it cuts the coupled step into many small ones, and the reported CMB heat flux can become negative for a short time. Set `0.05` to study a call that oversteps the rheological transition, and `0.001` to `0.01` if mushy-zone oscillations appear in the first few snapshots.

### 5. `planet.prevent_warming`

**Default**: `false`. **Recommendation**: leave at `false`.

When set to `true`, all atmosphere modules and termination checks enforce a `T_magma = min(T_new, T_prev)` clamp. This is energy-non-conserving in any regime where the integrator transiently warms the magma, producing an apparent T_magma plateau with an energy-leak signature. All bundled coupled configs default to `prevent_warming = false`.

### 6. `interior_energetics.{rtol, atol}` and `interior_energetics.aragog.atol_temperature_equivalent`

**Defaults**: `rtol = 1e-8` for Aragog when unset (`1e-10` for SPIDER), `atol = 1e-10` (not used by Aragog), `atol_temperature_equivalent = 1e-8` (the atol Aragog receives).
**Recommendation**: keep production defaults.

The PROTEUS retry rungs that loosen `rtol` or raise the absolute-tolerance scale cannot loosen `phase_boundary_cap = "rate"` segments that start with every cell at or below the solidus beyond `rtol` $= 10^{-9}$ and a physical atol of $10^{-8}$.

In coupled runs, loosening to `1e-7` brings back the CVODE marginal-stability bifurcation at iteration $\sim 9$ and silent drift through the rheological transition; this coupled-run observation is separate from the CVODE lock at the convective switch (the convective mask and the $\kappa_h$ floor), for which Aragog logs one warning when `rtol` is above `1e-8`. The counts behind this warning were measured with the hard switch (`mlt_switch_width = 0`) on a 24-node standalone case; they are in [Lock measurements](solver-method-tuning.md#lock-measurements). Those runs did not cover a positive `convective_threshold` $D$, where CVODE also stalled at `1e-8` ([Heat transport](../Explanations/heat_transport.md#the-hard-switch-and-the-convective-threshold)). Above `rtol` `1e-7` the rate phase-boundary cap also logs a warning. With `rtol` at `1e-8`, the `CV_TOO_MUCH_WORK` retry ladder relaxes it to `2e-8`, `5e-8` and `1e-7`, above the limit; the warning is logged once per solver, so it names the first relaxed value and later rungs stay silent. Tightening below `1e-10` has diminishing returns.

### 7. `interior_energetics.num_levels`

**Default**: `80`. **Recommendation**: keep at `80`.

This matches the SPIDER reference and keeps CVODE matrix factorisations cheap. Halving does not save wall time linearly because the dominant cost is per-cell EOS evaluation; raising rarely pays off.

### 8. `interior_energetics.aragog.mass_coordinates`

**Default**: `true`. **Recommendation**: keep `true`.

Uniform spacing in mass-coordinate space gives larger cells at the surface where density is lower, matching SPIDER's mesh. Required for the `energy_balance` core BC; do not change one without the other.

#### Summary table

| Setting | Default | Recommended | Why it matters |
|---|---|---|---|
| `interior_energetics.module` | `"aragog"` | `"aragog"` | CVODE + JAX analytic Jacobian, robust at production tolerances. |
| `interior_energetics.aragog.backend` | `"jax"` | `"jax"` | Eliminates FD-Jacobian noise at the rheological transition. |
| `interior_energetics.aragog.core_bc` | `"energy_balance"` | `"energy_balance"` | SPIDER's formula with the slope closure; correct T_core. |
| `interior_energetics.aragog.phi_step_cap` | no cap | leave out | Debugging control: a SUNDIALS rootfn caps the per-call $|\Delta\Phi|$ excursion. |
| `planet.prevent_warming` | `false` | `false` | The clamp is energy-non-conserving in warming sub-steps. |
| `interior_energetics.rtol` / `atol` | `1e-8` / `1e-10` | `1e-8` / `1e-10` | Defaults for Aragog; the `atol` key is not used, Aragog takes its atol from `atol_temperature_equivalent` (`1e-8`). Do not loosen `rtol` above `1e-8`. |
| `interior_energetics.aragog.atol_temperature_equivalent` | `1e-8` | `1e-8` | Matches SPIDER `atol = rtol = 1e-8`. |
| `interior_energetics.num_levels` | `80` | `80` | SPIDER reference resolution. |
| `interior_energetics.aragog.mass_coordinates` | `true` | `true` | Required by `energy_balance` core BC. |

---

## Common pitfalls

- **Setting an Aragog-side TOML in a PROTEUS config does nothing.** Aragog's TOML loader is the standalone path; PROTEUS reads its own `[interior_energetics.aragog]` block. The two paths are mutually exclusive.
- **`core_bc = "energy_balance"` without `mass_coordinates = true`** is a silent basal-cell volume mismatch. The schema does not yet enforce the pairing; keep both at production defaults.
- **`phi_step_cap = 0.0`** is refused when PROTEUS reads the configuration. Leave the key out, or write `-1.0`, for a run without the cap. If a call on a hot wet super-Earth oversteps the rheological transition, `0.05` shows where.
- **Disabling all four `trans_*` flags** is rejected by `valid_aragog`. At least one transport term must be active.
- **`backend = "numpy"` at production tolerances** can trip Aragog's T_core-jump retry guard at the first dt jump. Switch to `"jax"` (or loosen tolerances explicitly, knowing this will silently drift through the rheological transition).

For the why behind these, see the [Coupling to PROTEUS theory page](../Explanations/proteus_coupling.md).

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-ruedas2017]: T. Ruedas, *[Radioactive heat production of six geologically important nuclides](https://doi.org/10.1002/2017GC006997)*, Geochemistry, Geophysics, Geosystems, 18, 3530–3541, 2017. [SciX](https://scixplorer.org/abs/2017GGG....18.3530R/abstract).
