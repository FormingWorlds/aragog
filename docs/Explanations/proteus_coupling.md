# Coupling to PROTEUS

This page is the **theory** of how Aragog plugs into a PROTEUS coupled run: where the energetics solver sits in the per-iteration sequence, what the wrapper does on init and on every time step, which `hf_row` keys it consumes and produces, and where the known landmines live. For the practical TOML recipe, see the [PROTEUS coupling how-to](../How-to/proteus_coupling.md).

When Aragog runs inside PROTEUS, the coupling is at the **function-call level**, not at the file level. PROTEUS does not write an Aragog TOML, does not invoke Aragog's standalone CLI, and does not read Aragog's NetCDF snapshots through the standalone path. The wrapper in `proteus/interior_energetics/aragog.py` builds an `EntropySolver` instance from the PROTEUS configuration, drives it forward by `interior_o.dt` per iteration, and reads the resulting `SolverOutput` back into the shared `hf_row` dictionary. State exchange across iterations happens through `hf_row`, the per-iteration NetCDF snapshot under `<outdir>/data/`, and (when Zalmoxis is the structure module) the external mesh file `zalmoxis_output.dat`.

## Where Aragog sits in the iteration

PROTEUS's main loop in `src/proteus/proteus.py` walks each module in a fixed order. Aragog is invoked twice per loop family: once on init (a one-shot `solve()` call to set up the entropy IC and warm any caches), and on every main-loop iteration as the interior thermal step. The relevant slice is:

```python
# Per main-loop iteration

# 1. Interior thermal evolution: SPIDER, Aragog, or dummy
run_interior(self.directories, self.config, self.hf_all,
             self.hf_row, self.interior_o, write_data=is_snapshot)

# 2. Advance simulation time using the achieved interior dt
self.hf_row['Time']     += self.interior_o.dt
self.hf_row['age_star'] += self.interior_o.dt

# 3. Optional structure refresh (Zalmoxis, gated)
update_structure_from_interior(...)

# 4. Orbit, stellar flux, escape, outgassing, atmosphere
...
```

Two ordering details matter for how the wrapper reads `hf_row`. First, the atmosphere step writes `F_atm` *before* Aragog runs, so Aragog's outer-boundary flux comes from the most recent atmosphere solve. Second, `Time` is advanced *after* Aragog returns its achieved `dt`, so any per-iteration time bookkeeping must distinguish between "PROTEUS time at solve entry" (`hf_row['Time']`) and "PROTEUS time at solve exit" (`hf_row['Time'] + dt`).

## What the PROTEUS wrapper does

The wrapper is split between two files. `src/proteus/interior_energetics/aragog.py` builds the `EntropySolver`, sets up the EOS-table directory, drives the per-iteration `solve()`, and writes the per-iteration NetCDF snapshot. `src/proteus/interior_energetics/wrapper.py` contains the orchestration shared with SPIDER (initial structure solve, equilibration loop, fall-back logic, mass-anchor check, mesh blending). The split is functional, not modular: the energetics-side file is the lower-level Aragog adapter, and the orchestration wrapper is the glue that ties Aragog to whichever structure module is active.

### 1. Initial setup

`AragogRunner.__init__` (`interior_energetics/aragog.py`) constructs the `EntropySolver`, loads the pressure-entropy tables ([EOS tables](#eos-tables)), and configures all of Aragog's `Parameters` from the PROTEUS schema. The outer-boundary mode is set by `interior_energetics.surface_bc_mode`: `'flux'` (default) selects mode 4, where Aragog takes `hf_row['F_atm']` as the surface flux (with a live lid the flux can change inside the step, and PROTEUS books its mean); `'grey_body'` selects mode 1, where Aragog re-evaluates $\varepsilon\sigma(T_\mathrm{top}^4 - T_\mathrm{eqm}^4)$ on every CVODE sub-step from the live mantle surface temperature. The atmosphere module gives `F_atm`, and the star module gives `T_eqm`, in either case.

On the first call `planet.temperature_mode` sets the initial entropy ([Initial condition](model.md#initial-condition)). Later calls take the entropy field that the solver holds from the previous call. A resumed run reads it from the snapshot (`read_last_Sfield(<outdir>, t)`). The CMB radius prefers `hf_row['R_core']` (set by Zalmoxis or SPIDER) when present and falls back to `core_frac * R_int` otherwise.

### 2. Per-iteration solve

Before each solve, `AragogRunner.setup_or_update_solver` sets:

- `start_time = hf_row['Time']`
- `end_time   = hf_row['Time'] + dt`
- `outer_boundary_value = hf_row['F_atm']`
- `equilibrium_temperature = hf_row['T_eqm']`
- `outer_radius = hf_row['R_int']`
- `gravitational_acceleration = hf_row['gravity']`
- `gas_pressure_now`, the surface pressure in Pa, where the pressures [follow the atmosphere](pressure_eos.md#pressures-that-follow-the-atmosphere)

The surface pressure of an Adams-Williamson mesh is set once, at the first setup of the solver, from `hf_row['P_surf']` (converted from bar to Pa); a resumed run takes it from the snapshot.

`AragogRunner.run_solver` then calls `solver.solve()` and packs the achieved `dt_actual = sol.t[-1] - sol.t[0]` plus surface fluxes back into the wrapper's `Interior_t` state. The achieved `dt` may be shorter than the requested window when the SUNDIALS root function fires for `phi_step_cap` or [`surface_temperature_step_cap`](surface_flux_slope.md). PROTEUS advances `Time` by the achieved step.

Solid-state mantle rheology (`[phase_solid.rheology]`), with stagnant-lid growth and temperature-dependent viscosity, is off by default in a coupled run. `interior_energetics.aragog.rheology.enabled = true` turns it on. See [Solid-state convection](solid_state_convection.md) for stagnant-lid boundary layer physics.

### 3. Retry ladder

PROTEUS retries a [failed integration](../How-to/usage.md#failed-calls-and-early-stops). It also retries an event with `status = 1` if `dt_actual` is zero or negative, since the coupled model needs time to advance. Other reasons for a retry are a non-finite core temperature or a core temperature change above $\max(3000\ \mathrm{K}, 1500\ \mathrm{K} \times M/M_\oplus)$.

Each retry starts from the state at the start of the call. PROTEUS usually allows 6 attempts. A `CV_TOO_MUCH_WORK` stall extends this limit to 8. PROTEUS counts these stalls separately and first raises the CVODE step budget and loosens the relative tolerance.

For other failures, PROTEUS halves the requested interval once per failure of this kind and scales the absolute tolerance. It never increases the current interval. If a stall already shortened the interval, the next attempt can repeat that interval.

If an accepted state lies outside the EOS tables, `solver.solve()` raises `AcceptedStateRangeError`. This counts towards the same interval reductions as other non-stiff failures, but the retry uses the original solver tolerances and step budget. If this error occurs on the last attempt, PROTEUS stops the run with status 21.

For an ordinary integration failure that exhausts the retries, or a `CMBClosureError`, PROTEUS skips the interior step. It keeps the previous interior state, sets the energies of the call to 0 and advances the other modules. On the first call of a fresh start or a resume there is no state to keep, and the run stops with the error. The third consecutive skipped step stops the run (`_ARAGOG_MAX_CONSECUTIVE_FAILS` in `proteus/interior_energetics/wrapper.py`). A successful call resets the count to zero.

### 4. NetCDF snapshot

When `write_data = True` (snapshot iteration), the wrapper writes `<outdir>/data/<time>_int.nc` for plots and for a resume. `<time>` is the model time in years with 3 decimals and a `p` for the decimal point, for example `884p700_int.nc`. The snapshot holds the entropy, temperature and melt fraction of each cell, the total heat flux and the states that a resume needs. The energy integrals of each call are in `runtime_helpfile.csv` ([Energy diagnostics](energy_diagnostics.md)).

## State exchange (`hf_row` reads and writes)

Aragog reads the current planet boundary state from `hf_row`, runs its time step, and writes back the time-evolved interior scalars.

### Reads from `hf_row`

| Key | Meaning | Used for |
|---|---|---|
| `Time` | Current PROTEUS time [yr] | `solver.parameters.solver.start_time`. |
| `F_atm` | Atmosphere outer-boundary flux [W m$^{-2}$] | `outer_boundary_value`, mode 4 (prescribed flux). |
| `T_eqm` | Equilibrium temperature [K] | Stefan-Boltzmann reference for outer-BC scaling. |
| `R_int` | Top-of-mantle radius [m] | `mesh.outer_radius`. |
| `R_core` | CMB radius [m] | `mesh.inner_radius`; falls back to `core_frac * R_int`. |
| `gravity` | Surface gravity [m s$^{-2}$] | `mesh.gravitational_acceleration` when `eos_method != 2`. |
| `P_surf` | Atmospheric pressure [bar] | `mesh.surface_pressure` at setup (converted to Pa). With `interior_struct.zalmoxis.gas_pressure = "follow"` PROTEUS also gives the current pressure in Pa as [`mesh.gas_pressure_now`](pressure_eos.md#pressures-that-follow-the-atmosphere) before each interior step. This is `P_surf` where it is positive. Before the first outgassing it is the estimate of the starting gas that the structure solve uses, and once all gas is lost it is 1 atm. |
| `core_density`, `core_heatcap` | Core thermal properties | Energy-balance core BC; not used with `core_bc = "core_module"` ([parameters](core_bc.md#parameters)). |

The initial entropy is not in this table: on the first call it follows from the `[planet]` settings ([Initial condition](model.md#initial-condition)).

### Writes to `hf_row`

| Key | Meaning |
|---|---|
| `T_magma` | Temperature of the top basic node [K], which is never above the top cell in entropy ([Surface boundary conditions](surface_bc.md#the-surface-node-in-modes-1-and-4)); with a live lid and the mush base, a blend with the melt temperature at the lid base (see [Surface lid](surface_lid.md)); with validity masks next to the tables, the [EOS domain check](../How-to/solver-method-tuning.md#lookups-outside-the-valid-window-of-the-tables) warns when the top node reads filled table values |
| `Phi_global` | Global melt fraction [0, 1], mass-weighted |
| `F_int` | Top-of-mantle energy flux [W m$^{-2}$] |
| `F_radio` | Radiogenic surface-equivalent flux [W m$^{-2}$] |
| `F_tidal` | Tidal surface-equivalent flux [W m$^{-2}$] (when `heat_tidal = true`) |
| `Cp_eff` | Mean specific heat of the mantle cells [J/(kg K)], weighted by their masses |
| `E_state_cons_J` | Equal to `E_state_J` [J], diagnostic only |
| `step_dE_*_J` | Per-call energy budget integrals [J]: `F_int_J`, `F_cmb_J`, `Q_radio_J`, `Q_tidal_J`, `compression_J`, the entropy-transported heat `state_heat_J`, the giant-impact re-melt heat `impact_J` (zero unless the accretion handler sets it), plus `Q_radio_cons_J` and `Q_tidal_cons_J`, which equal `Q_radio_J` and `Q_tidal_J`; the entropy-equation residual is `step_solver_residual_J` |

PROTEUS subtracts the cumulative energy from boundary fluxes and sources (`dE_predicted_cons_J`) from the cumulative heat from entropy changes and impacts (`E_state_heat_cons_J`). Both totals include impact heat. The difference is `E_residual_cons_J`. See [Energy diagnostics](energy_diagnostics.md) for the fractional residual `E_residual_cons_frac` and the separate entropy equation check `solver_residual_J`.

The full set of `hf_row` keys produced by Aragog is the dict that `proteus.interior_energetics.aragog.AragogRunner._build_helpfile_output` returns, which `run_solver` hands back and the interior wrapper copies into `hf_row` key by key: `M_mantle`, `M_core`, `T_magma`, `Phi_global`, `RF_depth`, `F_int`, `M_mantle_liquid`, `M_mantle_solid`, `Phi_global_vol`, `T_pot`, `T_cmb`, `T_cmb_node`, `E_th_mantle`, `Cp_eff`, `F_radio`, `F_tidal`, `E_state_J`, `E_state_cons_J`, `F_cmb`, `Q_radio_W`, `Q_tidal_W`, the `step_*` integrals above and `boundary_layer_thickness`, which repeats the value of the atmosphere configuration. Aragog does not write `T_surf`, which the atmosphere wrapper sets, nor `dt_actual`: `run_solver` returns the new model time, from which PROTEUS takes the achieved step. PROTEUS has no `dilatation` option for Aragog; a configuration that sets `interior_energetics.aragog.dilatation` is refused as an unknown key.

## Initial-condition contract

A coupled run's first iteration is the hardest. Aragog and the structure module must agree on $T(r)$, $P(r)$, $R_\mathrm{cmb}$, and $M_\mathrm{core}$ before the first time step. PROTEUS supports several IC modes (see the [Zalmoxis coupling theory page](https://proteus-framework.org/Zalmoxis/Explanations/proteus_coupling.html#initial-condition-anchors) for the full list); from Aragog's perspective, the contract is:

1. **Mesh consistency**: `mesh.inner_radius` and `mesh.outer_radius` must agree with the EOS-table $r$-range to relative tolerance $\max(1\,\mathrm{m},\ 10^{-9} \cdot \mathrm{span})$. Resumed runs sometimes hit single-ULP drift; if you see `External EOS radius range [..., ...] m inconsistent with mesh bounds [..., ...] m`, regenerate the mesh by re-running the structure module.
2. **Entropy IC**: the `set_initial_entropy()` value must lie inside the EOS table's S-range at the prevailing P. The [EOS table guard](../How-to/solver-method-tuning.md#eos-table-guard) of the solver stops a state outside the tables. With generated PALEOS tables, `AragogRunner._verify_entropy_ic` also compares the initial temperatures with a separately integrated adiabat and logs the difference.
3. **F_atm sign**: PROTEUS sign convention is positive outward. A negative `F_atm` (atmosphere absorbing heat) is supported but rare; check the atmosphere module if it appears outside an active stellar-driven heating regime.

## External mesh handover

When `interior_struct.module = "zalmoxis"` and `interior_energetics.module = "aragog"`, Zalmoxis writes a five-column TSV (`r`, `P`, `rho`, `g`, `T`) to `<outdir>/data/zalmoxis_output.dat` on every successful re-solve. Aragog reads it inside `solver.reset()` to rebuild its mass-coordinate mesh and the [mass of each cell](energy_equation.md#the-mass-of-a-cell). An optional sixth column gives the [silicate mass fraction](pressure_eos.md#the-silicate-column).

The per-node gravity profile from the file overrides the scalar `gravity` value for `eos_method = 2`. This matters most for super-Earths, where the gravity profile is non-trivial across the mantle: the scalar surface-value override loses up to $\sim 30$% accuracy in the deep-mantle conductive flux estimate.

Aragog takes each new mesh in full. The option `mesh_max_shift` of `interior_struct.zalmoxis`, which limits the change of the radii in one update, acts on the mesh file of SPIDER only.

!!! note "Resume + ULP radius drift"
    `_validate_eos_radius_range` in `aragog/src/aragog/solver/entropy_solver.py` checks the EOS-table radius range against the live mesh bounds with relative tolerance $\max(1\,\mathrm{m},\ 10^{-9} \cdot \mathrm{span})$. When resuming from a saved snapshot, Zalmoxis recomputes mesh bounds from the live planet state while the EOS table radii are frozen at the launch-time mesh. A single-ULP mismatch is possible on a hot resume; regenerate the mesh by re-running the structure module rather than tightening this tolerance.

## EOS tables

The entropy solver reads pressure-entropy (P-S) tables. With the Zalmoxis structure and a PALEOS mantle, Zalmoxis generates them for the run, in `<outdir>/data/spider_eos/` or in the shared folder that `PROTEUS_PS_CACHE_DIR` names. `EntropyEOS` loads their `thermal_exp` files when they exist, but the solver does not use them: it derives the expansivity from the other tables ([thermal expansivity of a single phase](phase_transitions.md#thermal-expansivity-of-a-single-phase)).

The wrapper also writes pressure-temperature (P-T) tables to `<outdir>/data/aragog_pt/`. For every PALEOS mantle, also the unified `"PALEOS:MgSiO3"`, `generate_aragog_pt_tables_2phase` of `zalmoxis.eos_export` writes `{density, heat_capacity, thermal_exp, entropy}_{melt, solid}.dat` from the 2-phase PALEOS tables, from $10^5$ Pa to the smaller of $10^{13}$ Pa and $(1.5\,M/M_\oplus + 2) \times 10^{11}$ Pa. They fill the per-phase settings of the configuration; the entropy solver does not take its properties from them.

!!! warning "Aragog tables must be strictly rectangular"
    Aragog's loader builds a `RegularGridInterpolator` over the (P, S) grid ([Reference: data](../Reference/data.md)). Phase-filtering the input PALEOS table (for example, masking out points inside the mushy zone before writing) breaks the rectangular grid that the loader needs, and the table can then not be read. The Zalmoxis-side generators write the full rectangle for both solid and melt files; do not inject a phase mask between them and disk.

The two-phase variant (`PALEOS-2phase:MgSiO3`) takes separate solid and liquid PALEOS tables and lets Aragog handle the latent-heat blend internally via the `mushy_zone_factor`. The unified-fallback path uses a single PALEOS table for both phases.

## Coupling pitfalls

The function-call coupling is robust at the file boundary, but several edges have known traps. New code paths should re-check these before claiming behavioural neutrality.

!!! warning "`prevent_warming` clamp is energy non-conserving"
    `config.planet.prevent_warming` (default `false`) gates an early ratchet `T_magma = min(new, prev)` in `interior_energetics/wrapper.py`. The clamp suits strictly-cooling regimes but **silently destroys the warming half of any heat-pump cycle** in a coupled interior dynamics run, producing an apparent "T_magma plateau" that is in fact an energy-leak bug. The clamp must remain at the `false` default for production runs. A separate runaway-T fallback (`interior_o.ic == 2` recovery path) remains active independently and is not affected. If you see `T_magma` byte-pinned across hundreds of consecutive iterations with any per-call energy residual growing without bound, check the `prevent_warming` flag first.

### `core_density` echo-back

The PROTEUS Aragog wrapper recomputes the average core density from the on-disk Zalmoxis mantle mesh and the live ``hf_row['M_core']`` at every solve entry, and writes the corrected value back to ``hf_row['core_density']`` so downstream modules see the actually-used density.

Mechanism:

1. ``aragog.mesh.derive_core_density_from_mesh(<outdir>/data/zalmoxis_output.dat, hf_row['M_core'])`` reads $R_\mathrm{cmb}$ from the first row of the Zalmoxis-written mesh file and returns $\rho_\mathrm{core} = M_\mathrm{core} / (\tfrac{4}{3} \pi R_\mathrm{cmb}^3)$.
2. The PROTEUS-side ``proteus.interior_energetics.aragog.resolve_core_density`` wraps this helper with the configuration-aware fall-back: when no Zalmoxis mesh file is present, or ``hf_row['M_core'] <= 0``, or the mesh file is corrupt, the wrapper falls back to the cached ``hf_row['core_density']`` (or the numeric value from ``config.interior_struct.core_density``) without raising.
3. At each call the wrapper (`AragogRunner.update_structure`) derives $\rho_\mathrm{core}$ again from the mesh file of Zalmoxis and keeps the previous value when the result is outside 1000 to 30000 kg/m³, so a Zalmoxis re-solve that shifts $R_\mathrm{cmb}$ reaches `solver.parameters.mesh.core_density` and `hf_row['core_density']` before the next time step. `EntropySolver.reset()` reads the mesh file again.

This mirrors the SPIDER wrapper's ``-rho_core`` re-derivation in ``proteus/interior_energetics/spider.py``: it survives mesh-blending fall-backs and stale-cache cases where ``hf_row['core_density']`` has drifted from the on-disk mesh state. Without the echo-back, a Zalmoxis re-solve that shifts $R_\mathrm{cmb}$ would silently leave the energy-balance core BC using the stale init-time density in the basal-cell flux balance.

Failure modes that the echo-back handles defensively (each falls back to the cached baseline rather than raising):

- ``zalmoxis_output.dat`` missing (fresh init before Zalmoxis has written it).
- ``hf_row['M_core'] = 0`` or absent (very-first init call).
- Empty or unparseable mesh file (truncated I/O, write race).
- Non-positive $R_\mathrm{cmb}$ in the first row.

The corresponding heat-capacity field is not echoed back: ``core_heatcap`` is treated as a configuration constant (Dulong-Petit iron, 450 J/kg/K, when ``config.interior_struct.core_heatcap = "self"``) rather than as a structure-derived quantity.

### Backend mismatch

`interior_energetics.aragog.backend = "numpy"` at production tolerances (`rtol = atol = 1e-8`) can trip Aragog's T_core-jump retry guard at the first dt jump. The CVODE finite-difference Jacobian carries enough noise that the BDF predictor occasionally overshoots and the retry ladder fires on what is otherwise a healthy step. The analytic Jacobian of the JAX path has no such noise. If you must use the numpy backend (for SPIDER-parity comparisons or on a JAX-incompatible machine), expect occasional retry events and budget wall time accordingly.

### `phi_step_cap` and atmosphere step size

The SUNDIALS root function for `phi_step_cap` returns at the exact zero-crossing, which can leave the integrator at a $dt_\mathrm{actual}$ much smaller than the requested window. PROTEUS's outer dt control reads `dt_actual` and shrinks the next-iteration request accordingly, but the atmosphere module (AGNI/JANUS) sees the same shrunk window and may need to re-equilibrate its temperature profile from a smaller flux differential. This is normal during the rheological transition while the cap is on. PROTEUS leaves the cap off by default.

### Determinism

Coupled runs occasionally hit a class of numerical-fragility failures where the same config produces different results across launches: $\sim 10^{-7}$ floating-point noise in early helpfile rows compounds through Aragog's tight tolerances and lands the solver on a wrong P-S branch within $\sim 15$ iterations. PROTEUS pins BLAS thread counts at `cli.py` import time (`OMP_NUM_THREADS=1`, etc.); BLAS is not the only source of reduction-order non-determinism, JAX/XLA has its own threading model independent of OpenBLAS. The `--deterministic` flag intercepts itself in raw `sys.argv` *before* any heavy imports, sets `JAX_ENABLE_X64=1` and `XLA_FLAGS=--xla_cpu_enable_fast_math=false`, and self-re-execs once with a sentinel env var to prevent infinite re-exec.

Use sparingly: the flag has a small per-step cost (XLA fast-math disabled) and most coupled runs converge cleanly without it. It is intended for configs that show noise-floor divergence between launches, typically wet 1 $M_\oplus$ at IW+4 or reduced 1 $M_\oplus$ at IW-2.

## See also

- [PROTEUS coupling how-to](../How-to/proteus_coupling.md): TOML recipe and parameter reference.
- [Energy equation](energy_equation.md): the entropy-form RHS that Aragog integrates.
- [Energy diagnostics](energy_diagnostics.md): per-call energy-budget integrals (`step_dE_*_J`) and cumulative conservation residuals (`E_residual_cons_J`, `solver_residual_J`).
- [Aragog vs SPIDER](spider_comparison.md): formulation differences and parity guarantees.
- [Core BC modes](core_bc.md): the five core-mantle boundary conditions, with the `energy_balance` closure and the entropy slope of its CMB node.
- [PROTEUS framework documentation](https://proteus-framework.org/PROTEUS): top-level entry.

The wrapper itself lives in the PROTEUS repository, not in Aragog. The single source of truth for the symbol-level API is rendered from PROTEUS source via mkdocstrings:

- [`proteus.interior_energetics.aragog`](https://proteus-framework.org/PROTEUS/): `AragogRunner`, the per-iteration solve, NetCDF snapshot writers.
- [`proteus.interior_energetics.wrapper`](https://proteus-framework.org/PROTEUS/): `solve_structure`, `update_structure_from_interior`, the mass-anchor and fall-back logic shared with SPIDER.
- [`proteus.config._interior`](https://proteus-framework.org/PROTEUS/): the attrs schema for `[interior_energetics]` and `[interior_energetics.aragog]`. Every TOML key from the [coupling how-to](../How-to/proteus_coupling.md) maps to a field here.
