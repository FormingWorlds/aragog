# `aragog.core.iron_snow`

The `aragog.core.iron_snow` module follows falling iron crystals in a core with sulfur (`freezing = 'fall'`). `SnowShells` holds the shells of the core, `SnowPath` steps them down in the core temperature, and `CoreSnow` keeps their state between the calls of the solver. The [explanation](../../Explanations/core_iron_snow.md) gives the model, and the [tutorial](../../Tutorials/core_iron_snow.md) a worked example.

These errors stop a run. All are `ValueError`s, so a caller that repeats a call after a `RuntimeError` does not skip them.

| Error | Cause |
|---|---|
| `EutecticError` | A liquid shell reaches its eutectic composition. |
| `SulfurBudgetError` | The liquid holds too little sulfur for the freezing compositions of its shells. |
| `ShellStateError` | A step has no valid state, or a call has more than 100 crystal events. |
| `DensityFactorError` | The sulfur of a liquid shell takes the density factor $1 - \beta x$ below 0.8. |
| `MeltOrderError` | A call ends with iron of the inner core more than 5 K above its melting point. |
| `CoreHeatError` | The heat that the core lost in a call differs from the heat that flowed out of it. |

## Valid shell states

At the start of each step the code checks that the liquid, the sulfur, the inner core and the potential hold only finite values. At the end of each step it checks them again, and that each shell keeps its mass, that iron and sulfur close, that no liquid shell or zone is cold or holds more sulfur than the one above it, that the shell on the inner core is not a zone, and that the liquid on a growing inner core holds no more sulfur than the $F$ that stopped the front. A failed check stops the run with a `ShellStateError`. The rules assume a column that a step of the model reaches. From other columns, such as liquid under a leaner zone or a zone above its $F$, a step can stop with the check of the front. It can also end without a stop in a state that passes every check but differs from the end state of the same column with its runs of liquid mixed first, because the sweep can let a zone use a shell of a run of liquid before that run mixes.

The shell on the inner core is the front shell whatever its label: a zone there takes part in the step at the inner core as liquid, so its label never changes the result, and the code ends each step with that shell liquid. For a zone above it, the label is part of the state: a zone and a liquid shell with the same composition can end a step differently.

### The direct solve

The passes can approach a state without reaching it. Every 200 passes the code looks at the kinds of the shells. When no shell changed its kind in the last 100 passes, it solves all zones, runs of liquid and the inner core directly with these kinds. The solution counts only when 1 more pass changes nothing. Otherwise the passes go on, and the run stops after 100,000 passes. No core path in the tests stops this way.

### Too little sulfur

When the lowest shell that is not solid is at or above the melting point of pure iron, its $F$ is 0 and the inner core cannot grow. Here $i$ and $j$ count the shells, $\Delta m_i$ is the mass of a shell, $\chi_i$ its solid and $F_i$ its freezing composition. Each shell must hold at least its $F$ and no more sulfur than the shell above it, which needs at least $\sum_i (\Delta m_i - \chi_i) \max_{j \le i} F_j$, summed from that shell up. With a shortfall above the summed tolerance of the rules, $10^{-13} \sum_k (k + 1)(\Delta m_k - \chi_k)$ with $k = 0$ at that shell, the run stops and gives the sulfur held and needed. A smaller shortfall can stop it with the closure check of sulfur, or after 100,000 passes.

## The table of a call

The table of a call ends 1 step before its last step. Below the last step it gives the values of that step and does not extrapolate. When the solver tries a state below the last step, the right-hand side returns a recoverable failure and CVODE retries a shorter step, so the heat of every accepted step comes from the table. Only the root function, which finds the end of the table, reads the values below the last step. The code also checks the states that a call returns: one below the last step stops the run with an error.

The table reaches 50 K below the lowest core temperature, so a step ahead of the core can reach the eutectic, run short of sulfur or pass the density bound ([bounds](../../Explanations/core_iron_snow.md#bounds-and-what-happens-outside-them)). The table then ends 2 steps above that step, and the run stops when the core reaches that end; with fewer than 3 valid steps, it stops at once. A step with no end state stops the run at once.

## Calls and restarts

The model keeps the state of the shells in memory. After a call that grew crystals, the next call must start at the end of that call or at its start, bit for bit; when both have the same temperature, it starts from the end. A start below the lowest temperature reached stops the run, because it would skip the heat of the crystals between them. A restart needs the 6 numbers that `CoreSnow.save` gives and builds the steps again from them; it refuses the numbers of a core with another composition, profile, latent heat or expansivity.

A crystal event is a point inside a call where the core reaches its lowest temperature or turns there, its inner core starts or stops melting, or the table ends. The solver starts again there from the same state with the settings that it had; its step size and order start again. When a step cap falls on the same time, the call ends there. When the end of a segment or the hand-over of the lid falls on the same time, the call goes on from there as it does without a crystal event. A crystal event does not change the [step limit](../../Explanations/phi_step_cap_rationale.md#how-the-limit-follows-the-state-inside-a-segment) that the call has there. A call with more than 100 crystal events stops the run.

## API

::: aragog.core.iron_snow
