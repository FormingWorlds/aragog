# EOS sanity checks at load time

`EntropySolver.initialize()` scans the loaded EOS tables and warns once per table if any quantity sits close to a runtime floor. The motivation is to surface a misconfigured or partially-loaded EOS *before* the integrator starts, so that a silently biased flux contribution is not blamed on the solver later.

This page explains what the checks are, why they exist, and how to interpret a warning.

## Two runtime floors

The hot-path numpy and JAX implementations clamp two quantities from below to keep the flux assembly numerically well-defined.

- **Heat capacity floor**: `c_p` is clamped at $100\;\mathrm{J\,kg^{-1}\,K^{-1}}$ before division. The conduction superadiabatic term reads $-k\,\frac{T}{c_p}\,\partial S/\partial r$, so a stray $c_p \to 0^+$ in a corrupt or partially-loaded table would otherwise blow up the conductive flux. The specific heat of a crystal falls towards zero with its temperature, so a table that goes down to 100 K holds values below the floor: with the PALEOS table of solid MgSiO$_3$ (release 2.0.0) up to 154 K at pressures to 135 GPa, and up to 293 K at pressures to 1500 GPa. A mantle does not get that cold. Above 1340 K that table stays above $1000\;\mathrm{J\,kg^{-1}\,K^{-1}}$ up to 1500 GPa.
- **Phase-boundary spread floor**: $\Delta S \equiv S_\mathrm{liq}(P) - S_\mathrm{sol}(P)$ is clamped at $1\;\mathrm{J\,kg^{-1}\,K^{-1}}$ before being used as a denominator in the melt fraction $\phi = (S - S_\mathrm{sol}) / \Delta S$ of the mixing flux. In the EOS lookup, which also gives the melt fraction of the separation flux, the floor of $\Delta S$ is $10^{-10}\;\mathrm{J\,kg^{-1}\,K^{-1}}$ and $\phi$ is clipped to $[0, 1]$. A vanishing $\Delta S$ would push $\phi$ unbounded; the floor makes the lever rule degenerate gracefully to a single-phase lookup.

These floors are *guards*, not physical assumptions. They should never act at a state that a run reaches.

## What `_check_eos_floors` does

`EntropySolver._check_eos_floors` runs at the end of `initialize()`. It:

1. Walks `eos._tables['heat_capacity_solid']` and `eos._tables['heat_capacity_melt']` and takes the lowest `c_p` across both, with its pressure and temperature.
2. Walks the solidus and liquidus arrays, restricting to the *intersection* of their P ranges, and computes $\Delta S$ at every solidus pressure.
3. Emits one `WARNING`-level log line per offending quantity and table if a statistic sits inside its warn band: `c_p < 200` (2x the 100 J/kg/K floor) or $\Delta S < 10$ (10x the 1 J/kg/K floor). The bands are deliberately asymmetric; see *Tuning the warn thresholds* below.

The check is skipped only when no EOS tables are loaded (`entropy_eos` is `None`).

## Why a separate scan instead of relying on the runtime clamp

In the JAX rates the clamp is silent: it replaces a too-small value and continues. The NumPy rates also log one warning per state object and flux, which names the heat-capacity tables. If the EOS table has a few corrupt cells in the high-P tail of the liquid phase, the integrator will run, the clamp will fire on every RHS call that touches those cells, and the conductive flux in that region will be biased by an unknown amount. In a JAX run nothing in the standard log output points back at the EOS.

The load-time scan turns that silent bias into one upfront warning. The user sees:

```
EntropySolver EOS check: min Cp = 44.1 J/kg/K in the solid table at
107.9 GPa and 109.9 K (tables in <folder>), within 2x of the 100 J/kg/K
runtime floor. The conduction superadiabatic term is biased where Cp
clips. If a run can reach this temperature, verify the EOS
heat-capacity tables.
```

before any time-stepping starts. A coupled run sets up a solver at each step; the line comes back only when the tables change. That is enough to:

- decide whether to abort and regenerate the table,
- correlate later artefacts in `aragog.log` (a flat conductive flux profile, an unphysical CMB residual) with a known-good or known-suspect EOS,
- distinguish a true physics question from a table-quality issue.

## Tuning the warn thresholds

The warn thresholds are intentionally `2x` and `10x` the clamp floors, not equal to them. A table that touches the floor exactly is already a problem; one that sits within $2\times$ is on a trajectory toward the problem and is worth investigating before it lands. Outside the warn band the check stays silent so a clean table does not produce noise.

The thresholds live in `_check_eos_floors` as local constants (`cp_warn_threshold = 200.0`, `ds_warn_threshold = 10.0`). They are deliberately not exposed as config: the floors themselves are runtime-internal, and exposing the warn thresholds invites users to silence warnings instead of fixing tables.

## Related runtime guards

A separate, narrower runtime guard fires inside `EntropyState.update` and `aragog.jax.phase` if a $\Delta S$ value drops below the integration-time floor *during* a solve (e.g. a P excursion outside the loaded grid). That guard is also documented in the source comments at those sites; it is independent of the load-time scan and serves as the last-line defence against a runtime regression.

A table can also hold values with no EOS data behind them. Zalmoxis fills each node of a P-S table that has no EOS value (outside the temperature window of the phase) from the nearest node of the same pressure column that has a value of that property, and a column with no such node from the nearest such node of the grid, so that the table has no gap; it marks the nodes without a complete EOS value 0 in the validity masks. A lookup on a filled node returns that copied value, not the EOS value at its entropy. On the PALEOS tables of PROTEUS runs, the temperature changes by hundreds to thousands of kelvin over the 5 nodes below the upper edge of a window, so a filled value a few nodes out can be far from the EOS temperature. After each call the solver compares the lookup points of the call with the valid windows and warns, or raises, when a point lies more than 5 table cells outside; see [Lookups outside the valid window of the tables](../How-to/solver-method-tuning.md#lookups-outside-the-valid-window-of-the-tables).

For the broader EOS architecture and the table file format see [Pressure EOS](pressure_eos.md) and [Phase transitions](phase_transitions.md).
