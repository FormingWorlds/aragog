# Capping melt-fraction steps with `phi_step_cap`

The `energy.phi_step_cap` parameter limits the per-call change in the mass-weighted mean melt fraction $\Phi_\mathrm{global}$ and in the melt fraction of each cell. It is implemented as a SUNDIALS root function that stops the integrator where the larger of these changes first reaches the cap. Use it when the rheological transition is being traversed quickly enough that the integrator's adaptive step would otherwise overshoot a physically meaningful melt-fraction excursion in a single call. The last example uses a second stop, `energy.cmb_transition_levels`, which ends a call at set melt fractions of the lowest mantle cell.

## When to enable it

| Situation | Recommended `phi_step_cap` |
|-----------|----------------------------|
| Standard PROTEUS run (1 to 10 $M_\oplus$) | no cap (leave the key out) |
| A call that oversteps the rheological transition | `0.05` |
| Mushy-zone oscillations in early snapshots | `0.001` to `0.01` |
| Static-Zalmoxis parity diagnostic | no cap |
| Pure cooling with smooth solidus crossing | no cap |

The default in `src/aragog/parser.py` is `None` (cap disabled; 0.0 and negative values also disable it). In PROTEUS the cap is off by default too, because at a normal freezing front it cuts the coupled step into many small ones. PROTEUS refuses an explicit `0.0`: leave the key out or write `-1.0`.

## How it works

When `phi_step_cap > 0` and at least one cell starts the call near or inside the melting interval or below its solidus, `EntropySolver._solve_cvode` registers a `_PhiCapRootFunction` (see `src/aragog/solver/entropy_solver.py`) on the CVODE call. The function evaluates

$$
g(t, y) = \mathrm{cap} - \max\!\left(|\Phi_\mathrm{global}(t, y) - \Phi_\mathrm{global}(t_\mathrm{start})|,\; \max_i |\phi_i(t, y) - \phi_i(t_\mathrm{start})|\right)
$$

at every internal CVODE step, where $\phi_i$ is the melt fraction of cell $i$. CVODE returns at the zero crossing (flag `CV_ROOT_RETURN`), so the change stays at the cap within the root tolerance of CVODE. This tolerance is about 100 times the round-off of the time, so it grows with the age of the planet: at $14\ \mathrm{Gyr}$ it is $3 \times 10^{-4}\ \mathrm{yr}$. The change can pass the cap by what the mantle cools in this time.

The scipy fallbacks (`Radau`, `BDF`) register the equivalent logic as a `solve_ivp` event with `terminal=True` and `direction=-1`. Both paths see the same TOML config and behave consistently up to integrator class.

The check of the start profile (`near_liq`, `near_sol`, `in_mushy` and `below_solidus` in `EntropySolver._solve_call`) leaves the root function out for a mantle that is molten and further than `phase_boundary_entropy_margin` from its liquidus. It looks at the start of the call only: such a call can cool into the melting interval and change the melt fraction by more than the cap. Use shorter calls or a larger margin if this can happen. The gradient core does not support the cap.

## Picking a value

`0.05` is a useful value to study a call that oversteps the rheological transition of a 1 $M_\oplus$ planet: one CVODE call then holds a manageable change of the state. At a normal freezing front it cuts the coupled step into many small ones. Tighten to `0.01` or `0.001` only if the first few snapshots show melt-fraction oscillations that suggest mushy-zone overshoot.

Leave the cap off for standard runs, for static-Zalmoxis diagnostics where the structure is held fixed and the integrator's native step control is sufficient, or for runs where you specifically want to characterise the unconstrained step distribution.

## Diagnostic logging

When the cap fires, the solver logs an INFO line with the firing time and, on the CVODE path, the cap and the $\Phi_\mathrm{global}$ at the start of the call. The cap ends the call, so it fires at most once per call. With a fire in many calls in a row, the logs make the rheological-transition traversal visually obvious in `aragog.log`.

## Common pitfalls

- With `phi_step_cap = 0.05` and loose tolerances (`atol = rtol = 1e-5`), CVODE may take a step that passes over a short crossing, so that the cap does not fire. Use `rtol` and `atol` of `1e-8` for cap-driven runs (a smaller `atol` is raised to `1e-8`).
- In a call that starts far above the liquidus the cap is not registered, so the value has no effect in that call, also when the mantle reaches the melting interval before the call ends. On a fully solid mantle the cap is registered, but it does not fire while the mantle cools, because the melt fraction stays 0.
- Under the PROTEUS retry ladder, if `solve()` returns a partial trajectory because the cap fired, the PROTEUS wrapper accepts that as a successful step and continues. The cap is not a failure mode.
- The cap does not limit the change of the surface temperature. For this, see [the limit on the change of the surface temperature](../Explanations/surface_flux_slope.md#the-limit-on-the-change-of-the-surface-temperature).

## Runnable example: cooling through the solidus with `phase_boundary_cap = 'rate'`

In addition to `phi_step_cap`, `energy.phase_boundary_cap = 'rate'` (the default) segments CVODE steps as cells cross the liquidus and solidus and relaxes the step ceiling (100 yr by default) in a segment that starts with every cell at or below the solidus, until a cell passes its solidus (see [Why `phi_step_cap` is a SUNDIALS root function](../Explanations/phi_step_cap_rationale.md#how-phase_boundary_cap-rate-segments-steps-through-the-solidus)).

The script below initializes a 12-node Earth-sized mantle from `src/aragog/cfg/abe_solid.toml` on the SPIDER phase-boundary lookup tables (`ARAGOG_TEST_EOS_DIR`), sets the initial entropy uniformly to $S_{\mathrm{sol}}[-1] + 5.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$ ($880.54\ \mathrm{J\,kg^{-1}\,K^{-1}}$, so the outermost cell starts $5.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$ above its solidus $875.54\ \mathrm{J\,kg^{-1}\,K^{-1}}$ while deeper cells are already below their solidus up to $1364.69\ \mathrm{J\,kg^{-1}\,K^{-1}}$), and integrates for $200\ \mathrm{kyr}$ under a prescribed surface heat flux of $200.0\ \mathrm{W\,m^{-2}}$:

```python
import dataclasses
import os
import numpy as np
from aragog.eos.entropy import EntropyEOS
from aragog.parser import Parameters
from aragog.solver import EntropySolver

eos_dir = os.environ['ARAGOG_TEST_EOS_DIR']
eos = EntropyEOS(eos_dir)
params = Parameters.from_file('src/aragog/cfg/abe_solid.toml')
params.solver = dataclasses.replace(
    params.solver, start_time=0.0, end_time=2.0e5, atol=1.0e-8, rtol=1.0e-8, max_steps=1500
)
params.mesh = dataclasses.replace(
    params.mesh, inner_radius=3480000.0, number_of_nodes=12, eos_method=1
)
params.boundary_conditions = dataclasses.replace(
    params.boundary_conditions,
    outer_boundary_condition=4,
    outer_boundary_value=200.0,
    inner_boundary_condition=2,
    inner_boundary_value=0.0,
    core_bc='quasi_steady',
)
params.energy = dataclasses.replace(
    params.energy,
    solver_method='cvode',
    phase_boundary_cap='rate',
    phase_boundary_max_step_yr=100.0,
    phi_step_cap=None,
    convective_threshold=0.0,
    radionuclides=False,
)
params.phase_mixed.matprop_smooth_width = 0.0  # sharp phase boundaries, see below

solver = EntropySolver(params, entropy_eos=eos)
solver.initialize()
p_stag = np.asarray(solver.evaluator.mesh.staggered_pressure).ravel()
s_sol = np.asarray(eos.solidus_entropy(p_stag)).ravel()
solver.set_initial_entropy(np.full_like(s_sol, float(s_sol[-1] + 5.0)))
solver.solve()
state = solver.get_state()
sol = solver.solution
print(f'status={state.status}, steps={sol.get("cvode_nst")}, segments={len(sol.segments)}')
print(f'first_cap={sol.segments[0][2]:.1f} yr, second_cap={sol.segments[1][2]:.2f} yr, final_cap={sol.segments[-1][2]}')
print(f'S_end in [{state.S_final.min():.2f}, {state.S_final.max():.2f}] J/(kg K), T_end in [{state.T_stag.min():.2f}, {state.T_stag.max():.2f}] K')
```

Set `phase_boundary_max_step_yr=1000.0` to allow longer steps. The first limit rises from 100 to 209.3 yr and the step count falls from 848 to 839.
The final temperature ranges agree to the 2 decimal places that the example prints. This comparison checks the effect on the step size. It does not measure the error against a reference solution.
In PROTEUS, set the same key under `[interior_energetics.aragog]`.

The public `SolverOutput` returned by `solver.get_state()` exposes the final physical state (`status`, `S_final`, `T_stag`, `phi_stag`, `P_stag`), while no dedicated accessor exists on `SolverOutput` for the per-segment root records (`segments`) or cumulative CVODE step count (`cvode_nst`), which are read from the public `solver.solution` `OptimizeResult` property.
The script sets `matprop_smooth_width = 0`, so the stiff zone around each boundary has its smallest half-width, $\delta = 10\ \mathrm{J\,kg^{-1}\,K^{-1}}$.
Running this script prints `status=0, steps=848, segments=12`, with `first_cap=100.0 yr` in the initial segment (while the top cell is still above its solidus, $\phi_{\max} = 0.000896$), `second_cap=214.17 yr` at $t = 2117.43\ \mathrm{yr}$ once the top cell crosses the solidus ($\phi_{\max} = 0.0$) and the $100\ \mathrm{yr}$ ceiling relaxes inside the solidus stiff zone, and `final_cap=inf` over the final 9 sub-solidus segments (ending with $S_{\mathrm{end}} \in [608.98,\; 880.33]\ \mathrm{J\,kg^{-1}\,K^{-1}}$ and $T_{\mathrm{end}} \in [1763.62,\; 3351.79]\ \mathrm{K}$).
Without the width line, the script runs at the default width 0.01 and prints `status=0, steps=1133, segments=3`, `second_cap=8839.11 yr` and a finite `final_cap=25502.82`: the ceiling is lifted, but the last segment still has a finite step limit.

### The step limit after a sudden change

The same script shows [how the limit follows the state](../Explanations/phi_step_cap_rationale.md#how-the-limit-follows-the-state-inside-a-segment) after a sudden change.
Keep the line `params.phase_mixed.matprop_smooth_width = 0.0`, set `end_time=4.0e3`, `max_steps=5000` and `outer_boundary_value=1.0e4`, and replace the lines from `solver.set_initial_entropy(...)` on with a mushy start whose top cell has $60\ \mathrm{J\,kg^{-1}\,K^{-1}}$ less entropy than the others:

```python
s_liq = np.asarray(eos.liquidus_entropy(p_stag)).ravel()
s_0 = np.full_like(s_sol, 0.5 * float(s_sol[-1] + s_liq[-1]))
s_0[-1] -= 60.0
solver.set_initial_entropy(s_0)
solver.solve()
sol = solver.solution
print(f'steps={sol.get("cvode_nst")}')
for time, event, limit in sol.get('segments', []):
    print(f'{time:7.1f} yr  {event:8s}  step limit {limit:.1f} yr')
```

It prints 2095 steps and the segments below; with `phase_boundary_cap='fixed'` the same call takes 4390 steps of at most $1\ \mathrm{yr}$ and has no segments.
The name `rate` marks a segment that starts because the limit has changed.
The [validation case](../Validation/numerics.md#steps-after-a-sudden-change-of-the-state) uses another sudden change and other solver settings, so its step counts differ.

```text
    0.0 yr  start     step limit 1.0 yr
  800.0 yr  rate      step limit 2.0 yr
 1600.0 yr  rate      step limit 4.0 yr
 3200.0 yr  rate      step limit 8.0 yr
```

## Runnable example: 1 state per melt level of the lowest cell

`energy.cmb_transition_levels = n` ends a call when the freezing lowest cell reaches the next of $n + 1$ melt levels, $1/n$ of its melting interval apart ([how it works](../Explanations/phi_step_cap_rationale.md#melt-levels-of-the-lowest-cell)).
Use it when you study how the base of the mantle freezes, because one long call can pass over this time.
The script cools a 12-node mantle by $3 \times 10^5\ \mathrm{W\,m^{-2}}$ through its surface.
It starts each call from the end of the one before and asks each time for the whole rest of the $25\,000\ \mathrm{yr}$:

```python
import dataclasses
import os

import numpy as np

from aragog.eos.entropy import EntropyEOS
from aragog.parser import Parameters
from aragog.solver import EntropySolver

eos = EntropyEOS(os.environ['ARAGOG_TEST_EOS_DIR'])
params = Parameters.from_file('src/aragog/cfg/abe_solid.toml')
params.solver = dataclasses.replace(params.solver, end_time=2.5e4, atol=1.0e-8, rtol=1.0e-8)
params.mesh = dataclasses.replace(params.mesh, inner_radius=3.48e6, number_of_nodes=12)
params.boundary_conditions = dataclasses.replace(
    params.boundary_conditions,
    outer_boundary_condition=4,
    outer_boundary_value=3.0e5,
    core_bc='energy_balance',
)
params.energy = dataclasses.replace(
    params.energy, radionuclides=False, cmb_transition_levels=10
)

solver = EntropySolver(params, entropy_eos=eos)
solver.initialize()
p_low = np.ravel(solver.evaluator.mesh.staggered_pressure)[:1]
s_sol, s_liq = eos.solidus_entropy(p_low)[0], eos.liquidus_entropy(p_low)[0]
s_start = s_liq + 0.08 * (s_liq - s_sol)  # above the liquidus at the base
solver.set_initial_entropy(np.full(params.mesh.number_of_nodes - 1, s_start))
while params.solver.start_time < params.solver.end_time:
    solver.solve()
    state = solver.get_state()
    assert not state.failed
    print(
        f'{state.time:7.0f} yr  level {state.cmb_melt_level:.1f}  '
        f'lowest cell {state.T_stag[0]:.0f} K'
    )
    params.solver.start_time = state.time
    solver.set_initial_dSdr_cmb(solver.get_current_dSdr_cmb())
    solver.set_initial_entropy(state.S_final)
```

With the [CI test tables](../Reference/data.md) in `ARAGOG_TEST_EOS_DIR` it prints:

```text
   3404 yr  level 1.0  lowest cell 6114 K
   7173 yr  level 0.9  lowest cell 5961 K
  10769 yr  level 0.8  lowest cell 5807 K
  14246 yr  level 0.7  lowest cell 5653 K
  17610 yr  level 0.6  lowest cell 5500 K
  20876 yr  level 0.5  lowest cell 5346 K
  24080 yr  level 0.4  lowest cell 5192 K
  25000 yr  level nan  lowest cell 5150 K
```

The first call ends at the liquidus.
The next levels are $1/n$ apart in melt fraction, so the states lie closer in time when the cell freezes faster.
The last call reaches the end of the run before the next level, so its level is `nan`.
A larger $n$ gives more states, and each one costs a restart of the integrator.

## Cross-references

- [Solver method tuning](solver-method-tuning.md): the integrator selection that determines which rootfn / event backend is used.
- [Heat-transport explainer](../Explanations/heat_transport.md): the mushy-zone smoothing that motivates the cap.
- [Configuration: `[energy]`](configuration.md#energy): the full `phi_step_cap` schema entry.
