# `aragog.solver`

The `aragog.solver` package contains the time-integration driver, the per-RHS state container, the boundary-condition handler, and the output dataclass.

The public surface re-exported from `aragog.solver` is:

| Name | Role |
|------|------|
| `EntropySolver` | The ODE driver. Owns the integrator dispatch (Radau / BDF / CVODE), the nondimensionalisation layer, the retry-ladder hooks, and the `SolverOutput` post-processing. |
| `EntropyState` | Per-RHS state container. Computes phase, density, $T$, $c_p$, $\alpha$, $k$, the four flux contributions, and the internal heating at each call. |
| `BoundaryConditions` | Holds the BC settings that `EntropySolver` reads, plus a standalone flux dispatch: surface (grey-body, UTBL, prescribed flux/T) and inner (prescribed flux/T). Core cooling (`inner_boundary_condition = 1`) is applied inside `EntropySolver`. |
| `SolverOutput` | Dataclass returned by `EntropySolver.get_state()`. Carries the staggered-node profiles, basic-node fluxes, scalar diagnostics, the per-call energy integrals (`step_dE_F_int_J`, `step_dE_F_cmb_J`, `step_dE_Q_radio_J`, `step_dE_Q_tidal_J`, plus frozen-mass `step_dE_Q_radio_cons_J`/`step_dE_Q_tidal_cons_J` and the entropy-ODE solver residual `step_solver_residual_J`), the downward CMB energy `step_dE_F_cmb_down_J` and the end-state stable-face values `stable_mixing_faces`, `stable_mixing_flux_max` and `stable_mixing_jmix_max` ([Stable-face mixing of a call](../../Explanations/energy_diagnostics.md#stable-face-mixing-of-a-call)), the conservation-grade integrated mantle enthalpy `E_state_cons` (frozen-mass), and the integration status flag. See [Energy diagnostics](../../Explanations/energy_diagnostics.md) for the conservation-residual interpretation. |
| `SECS_PER_YEAR` | Module-level constant `scipy.constants.Julian_year` ($31{,}557{,}600$ s). The ODE is integrated in years; converting flux divergence (J/kg/K/s) to per-year requires this factor. |

The solver checks the CMB closure of each `energy_balance`, `gradient` and `core_module` call ([ledger check of the CMB closure](../../Explanations/core_bc.md#ledger-check-of-the-cmb-closure)):

- `aragog.solver.entropy_solver.CMBClosureError`, a `RuntimeError`, is raised when the node slope $(\partial T/\partial S)_P$ is not finite and positive.
- Its subclass `CMBLedgerMissError` is raised for a ledger miss above 10 times its bound in 2 cases: `solver.rtol` is below $10^{-9}$ (no repeat), or the one repeat of the call from its start at `rtol = 1e-10` is not kept; a repeat that CVODE fails is not kept.
    - The run keeps the repeat only when its check ran and did not skip the call, and its miss is at most 10 times the bounds of both attempts ([what happens after a miss](../../Explanations/core_bc.md#what-happens-after-a-miss)).
    - The solver rejects a repeat that stops early. If the repeat raises `CMBClosureError`, `MLTDiffusivityError` or `AcceptedStateRangeError`, the solver raises `CMBLedgerMissError` with that error as its `__cause__`. Other errors propagate unchanged.
    - Each repeat that ends logs one warning line with the refused miss and its outcome. An interrupt (`KeyboardInterrupt`) in the repeat logs no line and is not counted as a failed repeat.
- After either error, and after any other error of the repeat, the solver puts back the solution it held at the start of the call. After a repeat that is not kept it also puts back the `rtol`, the tolerances, `stop_early`, the ledger counts and the surface lid diagnostics from the refused attempt (the lid state vector, the active flag and the last evaluation).
- A `RuntimeError` is raised in place of the repeat when the refused attempt changed the start state.
- `EntropySolver.cmb_ledger` is a dict with the terms of the last checked call: `r` and `bound` (J in `energy_balance` and `gradient`, K in `core_module`), `rel` (dimensionless: the term $\epsilon_\text{tab}$ of the [bound](../../Explanations/core_bc.md#ledger-check-of-the-cmb-closure)) and `excluded` (true when the check was skipped). After a kept repeat it also holds `repeat_of`, the terms and the `rtol` of the refused solve, and the solution has `cmb_ledger_repeat` set to `True`. After a repeat that is not kept it holds the refused terms with their `rtol`, and the terms of the repeat under `repeat` (None when its check did not run). It is `None` after a call that the check does not cover.

Six more errors stop a call. After each one the solver holds the solution of the call start:

- `aragog.solver.entropy_solver.AragogStepBoundError`, a `RuntimeError`, is raised when the CVODE steps of one call, summed over its segments and its repeat, go past `solver.max_steps_per_call` (default 500000). Its attributes `t_start`, `t_end` and `t_stop` (yr) give the call span and the stop time; `steps` and `bound` give the steps of the call and the bound ([when a CVODE call stalls](../../How-to/solver-method-tuning.md#when-a-cvode-call-stalls)).
- `RuntimeError` with the message `More than 32 lid folds in one call` stops the call at the 33rd [fold](../../Explanations/surface_lid.md#two-stable-covers-for-one-melt).
- `aragog.solver.entropy_solver.LostLidError`, a `RuntimeError`, is raised when [a thick crust is lost](../../Explanations/surface_lid.md#a-thick-crust-that-is-lost) under open melt. Its message gives the thickness (m) and the heat (J/m²) of the lid, the temperature change of the top cell and its limit (K), the width of the cell (m), the surface temperature (K) and the net loss (W/m²).
- `aragog.solver.entropy_solver.PartialLidError`, a `RuntimeError`, is raised when a cold lid [opens only in part](../../Explanations/surface_lid.md#limits-of-the-open-part) and no profile holds its heat. Its message gives the stored heat and the miss (J/m²), the thickness (m), the base temperature (K), the cover and the shape of the lid. It is a subclass of `aragog.lid_balance.LidFluxError`, which a call raises for every other lid without a stable cover or a profile for its heat.
- `aragog.solver.entropy_solver.LidRangeError`, also a subclass of `LidFluxError`, is raised when the surface of a call starts at or beyond a limit of [`open_surface_range`](../../Explanations/surface_lid.md#limits-of-the-open-part), or reaches it without a step in time. For a start beyond a limit its message gives the temperatures of the surface and of the atmosphere column (K).
- `aragog.solver.entropy_state.MLTDiffusivityError`, a `RuntimeError`, is raised when a finite state gives a negative or non-finite mixing-length $\kappa_h$ or $\kappa_c$, or, under the [onset law](../../Explanations/mixing_length.md#no-eddy-flux-on-a-stable-face) with a positive `eddy_diffusivity_thermal` or `eddy_diffusivity_chemical`, a value other than 0 of that diffusivity on a face with $\partial S/\partial r \ge 0$ ($\kappa_h$ of node 0 below an unstable node 1 excepted, with `inner_boundary_condition = 2` and `3`). The check `check_mlt_diffusivities` runs in the NumPy `EntropyState.update`, not inside the JAX right-hand side. Outside a ledger repeat, the caller receives `MLTDiffusivityError` after CVODE stops if the NumPy right-hand side raises it. An exception inside a registered JAX CVODE right-hand side can reach the caller as `SystemError`. A raise in the energy replay of a scipy call ends the call, and the solver puts back the solution of the call start. A call that CVODE fails for another reason, outside the ledger repeat, does not raise: it returns its failure status with NaN energy integrals and logs each error that a check of the call stored.

## Surface lid outputs

With the [surface lid](../../Explanations/surface_lid.md) enabled and `lid_mush_base` off, `lid_handover_time` gives the time in years when the lid transfers to the mesh. With `lid_mush_base` the lid stays in the top cell and the value is `NaN`, except in a restart of a run whose lid had handed over before, which keeps the time it is given, or `NaN` without one. So `NaN` alone does not tell a live lid from a lid that is gone: a live lid has `lid_delta` above 0.

With the [supply law](aragog.lid_supply.md), `lid_F_base` is the heat flux lost by the remaining cell at the covered base (W/m²).
The Boolean `lid_stop_with_melt` is true if the thickness limit restricts growth over melt at any accepted state of the call.
It resets at the next call, even if the solver has already issued a warning.
The first such accepted state also gives a warning with the time (yr), thickness (m) and melt fraction.
The NetCDF snapshot stores 1 for true and 0 for false. With the supply law off the flag is `None` and the snapshot omits it.

### Outputs of the open part

With the [open part of the surface](../../Explanations/surface_lid.md#the-open-part-within-a-call) the solver reports, for each call:

| Name | Unit | Meaning |
|------|------|---------|
| `EntropySolver.solution.lid_events` | | One entry for each detected change between the 2 stable covers: the time (yr), the cover before and the cover after |
| `EntropySolver.solution.lid_surface_stop` | | True where the call ended at a limit of `open_surface_range`. Only a call with a live lid sets it |
| `lid_weight_max` | 1 | Largest cover over the accepted states |
| `lid_remnant_nodes` | 1 | Number of accepted states with a [cold remnant](../../Explanations/surface_lid.md#a-cold-remnant) |
| `lid_remnant_time` | yr | Time with a cold remnant |
| `lid_remnant_heat` | J/m² | Largest heat outside its profile so far of the remnant at the end of the call, 0 without one |
| `lid_lost` | 1 | Number of [lids lost](../../Explanations/surface_lid.md#a-thick-crust-that-is-lost) to a remnant |
| `lid_lost_heat` | J/m² | Heat that the remnants gained in the call, each above its largest heat so far |

`SolverOutput` holds all of them except `lid_events` and `lid_surface_stop`; the NetCDF output holds the last 5. `lid_weight_max` is also set without the open part; it is NaN with the lid off. `EntropySolver.lid_structure_change` holds the relative changes of the top-cell pressure and of the surface flux at the last [structure update](../../Explanations/surface_lid.md#a-structure-update), 0 for both without a live lid and NaN where the old or the new structure has no surface for it.

## State after a call of `solve()`

If `solve()` raises, the solver restores the state listed below. This includes an interrupt and an exception when the solver repeats the call after the core energy check fails.

- The solution and the hand-over time (yr) return to their values at entry. If the first call raises, the solver has no solution.
- If the preceding solution used the [open part of the surface](../../Explanations/surface_lid.md#the-open-part-within-a-call), the solver restores the melt temperature (K) at the start of that solution. The flux through the open part depends on the melt temperature at the state that `get_state()` reports.
- A lid supplied with `set_initial_lid()` remains available to the next `set_initial_entropy()` call. A `reset()` in between moves it to the new structure with its mass and heat.

If `solve()` returns, it consumes the supplied lid even when the integration reports a failure. After a successful solve, `lid_handover_time` is `NaN` if the lid remains active. After a [restart](../../Explanations/surface_lid.md#restarting-a-run) with the lid already on the mesh, the solver reports the supplied time or `NaN` if the time is unknown.

## Energy integrals and node checks

`aragog.solver.energy_stream` evaluates the per-call energy integrals and the node checks over every accepted CVODE step in chunks of 2048 nodes while the solve runs. A node is passed on once CVODE has returned the output time after it, so the memory of a call grows with the steps of one output interval (at most `max_steps`), not with its step count.

## Melt fraction of the mixing flux

The mixing flux of `EntropyState` and of the JAX right-hand side takes the melt fraction of each cell from `aragog.utilities.mixing_melt_fraction` ([Chemical mixing of melt fraction](../../Explanations/two_phase_flow.md#chemical-mixing-of-melt-fraction)). Three constants of `aragog.utilities` set its form, in the lever-rule coordinate $g = (S - S_\mathrm{sol})/(S_\mathrm{liq} - S_\mathrm{sol})$:

- `MIX_CLIP_EPS` = $10^{-3}$: the width of the smooth clip of $g$ to $[0, 1]$.
- `MIX_TAIL_START` = 0.01 and `MIX_TAIL_END` = 0.02: the cubic join to exactly 1 runs from $g = 1.01$ to $g = 1.02$, and the cubic join to exactly 0 from $g = -0.01$ to $g = -0.02$; the value and the slope are continuous at the ends of each join, the second derivative is not.

The result:

- lies in $[0, 1]$ and never falls when $g$ grows;
- is exactly 0 for $g \le -0.02$ and exactly 1 for $g \ge 1.02$;
- is NaN for a NaN or infinite $g$, and for $|g|$ above about $10^{154}$, where $g^2$ overflows.

`phase_smoothing` does not act on the mixing flux.

::: aragog.solver

::: aragog.utilities.mixing_melt_fraction

::: aragog.solver.entropy_state.check_mlt_diffusivities

::: aragog.solver.entropy_state.MLTDiffusivityError

::: aragog.solver.entropy_state.stable_face_mixing

::: aragog.solver.energy_stream
