# Energy-conservation diagnostics

Aragog emits a **two-track** energy-conservation diagnostic on every solver call:

1. A **physical conservation budget** that compares the integrated mantle enthalpy against the cumulative time integral of the boundary fluxes and volumetric sources.
2. A **solver-correctness check** that verifies the entropy ODE itself was integrated to its stated tolerance, independent of any thermodynamic-frame considerations.

The first track answers _did the simulation conserve energy as a physical principle_, the second answers _did CVODE solve its ODE accurately_. Both are exposed as columns in the PROTEUS `runtime_helpfile.csv` and as fields on Aragog's [`SolverOutput`](../Reference/api/aragog.solver.md) dataclass.

## Per-call integrals (`SolverOutput`)

Every call to `EntropySolver.solve()` returns a [`SolverOutput`](../Reference/api/aragog.solver.md) with the energy-related integrals computed over the actual CVODE sub-step trajectory.

| Field [J] | Definition | Sign convention |
|---|---|---|
| `step_dE_F_int_J` | $-\int F_\text{int}\,A_\text{int}\,dt$ | Negative when the mantle loses heat to the atmosphere |
| `step_dE_F_cmb_J` | $+\int F_\text{cmb}\,A_\text{cmb}\,dt$ | Positive when the core delivers heat to the mantle |
| `step_dE_F_cmb_down_J` | $\int \min(F_\text{cmb}\,A_\text{cmb}, 0)\,dt$ | At most 0: the heat that flows into the core. It equals `step_dE_F_cmb_J` when the CMB flux stays at or below 0 over the call, and it is 0 when the flux stays at or above 0 |
| `step_dE_Q_radio_J` | $+\int Q_\text{radio}\,dt$ (state-mass) | Non-negative; uses time-varying $\rho(P,S)\,V$; with a live lid, the fluid part of the top cell at the fluid density, plus the lid mass |
| `step_dE_Q_tidal_J` | $+\int Q_\text{tidal}\,dt$ (state-mass) | Non-negative; uses time-varying $\rho(P,S)\,V$; with a live lid, the fluid part of the top cell at the fluid density, plus the lid mass |
| `step_dE_Q_radio_cons_J` | $+\int Q_\text{radio}\,dt$ (frozen mass) | Non-negative; uses fixed $\rho_\text{struct}\,V$ |
| `step_dE_Q_tidal_cons_J` | $+\int Q_\text{tidal}\,dt$ (frozen mass) | Non-negative; uses fixed $\rho_\text{struct}\,V$ |
| `step_solver_residual_J` | $\int (\text{LHS} - \text{RHS})\,dt$ | $\sim 0$ at machine precision |

### How the integrals are evaluated

All integrals except `step_dE_F_cmb_down_J` use the trapezoidal rule on the integrator's accepted sub-steps and output points. On the CVODE path they are evaluated while CVODE steps, in chunks of 2048 nodes, and the nodes are not stored: the integrals are running trapezoid sums. A node waits until CVODE has returned the output time after it, so a failed call books no state past its last returned output; the memory of a call grows with the steps of one output interval (at most `max_steps`), not with its step count, while the cost follows the number of accepted CVODE steps, not `cvode_output_points` (`aragog.solver.energy_stream`). A failed call reports zero. When running CVODE with the JAX right-hand side factory, the per-node powers of a chunk are evaluated with a compiled JAX batch function. On other paths (SciPy, CVODE without the JAX factory, or boundary modes without a JAX RHS), the powers are evaluated node by node in Python using NumPy; on the SciPy path the nodes are the accepted steps that `solve_ivp` returns. Integrating over the actual CVODE trajectory rather than between end-of-step snapshots is required because a single CVODE phase-boundary spike on a coarse end-of-step interpolation can shift the integral by orders of magnitude.

`step_dE_F_cmb_down_J` integrates the negative part of the CMB power, linear between the nodes: a step where the power stays at or below 0 adds its trapezoid, and a step where it goes from $-a$ to $+b$ (or back) adds $-a^2\Delta t/(2(a+b))$, the part on the negative side of the crossing.

### State-mass and frozen-mass sources

The two surface-flux integrals (`step_dE_F_int_J` and `step_dE_F_cmb_J`) are area-weighted only and have no mass-weighting variant. The volumetric source integrals come in two flavours, distinguished by the mass weighting on $Q_\text{radio} = \rho\,h_\text{radio}\,V$ and $Q_\text{tidal} = \rho\,h_\text{tidal}\,V$:

- **State-mass**: $\rho_\text{state} = \rho(P_\text{stag},\,S(t))$, evolves with the solver state. Used for instantaneous power diagnostics. With a live [sub-grid lid](surface_lid.md) the top cell counts the mass of its fluid part, at the fluid density, plus the mass of the lid. This is the mass that the solver heats where the table density equals the phase density; in the mush the two densities differ.
- **Frozen mass**: $\rho_\text{struct}\,V$ from `mesh.staggered_effective_density × mesh.basic.volume`, fixed at IC. It does not change with a lid. Used in the conservation-grade integrated enthalpy `E_state_cons` (see below).

### Stable-face mixing of a call

Where does the mixing-length law carry heat down a stable entropy gradient during a call? Each call reports 3 fields for its end state, not for the call as a whole:

- `stable_mixing_faces`: the number of interior faces with $\partial S/\partial r > 0$ where the convective flux is larger than the conductive flux.
- `stable_mixing_flux_max` (W m$^{-2}$): the largest $|J_\text{conv}|$ on any stable interior face, counted or not. $J_\text{conv}$ is the convective flux $F_\mathrm{conv}$ of [Heat transport](heat_transport.md#convection-mixing-length-theory) at a face.
- `stable_mixing_jmix_max` (W m$^{-2}$): the largest phase-mixing flux $|J_\text{mix}|$ on a stable interior face ([Chemical mixing of melt fraction](heat_transport.md#chemical-mixing-of-melt-fraction)).

With the [smooth switch](mixing_length.md#the-switch-at-zero-entropy-gradient) of width $w$ (`mlt_switch_width`), stable faces near $\partial S/\partial r = 0$ carry heat down the entropy gradient. The count depends on the settings:

- With $w = 0$, a convective threshold $D$ (`convective_threshold`) of 0 and a positive `eddy_diffusivity_thermal`, the count is 0, because the drive and the floor are 0 on a stable face.
- With $D > 0$ the floor also mixes the faces with $0 \le \partial S/\partial r < D$.
- A negative `eddy_diffusivity_thermal` sets $\kappa_h$ to its magnitude on every node, so at every width a stable face mixes once that magnitude is above the conductive diffusivity.

2 faces are not counted:

- the CMB face, which takes the eddy diffusivity of node 1 at every width ([Eddy diffusivity at the CMB node](heat_transport.md#eddy-diffusivity-at-the-cmb-node)); the heat it carries into the core is `step_dE_F_cmb_down_J`;
- the surface face, whose gradient the surface boundary condition sets.

Each solve logs one INFO line, at its first `get_state()`, with the count, the number of stable interior faces, the 2 largest fluxes, the convective flux and gradient of the CMB face, and the CMB heat into the core as a positive number. The CMB convective flux in this line is 0 with `core_bc = 'core_module'`, whose CMB node carries the conductive closure. The 3 fields and `step_dE_F_cmb_down_J` are in `SolverOutput` and in this line; the NetCDF snapshot does not hold them.

## Reported CMB flux column

`SolverOutput.F_cmb`, written to the `F_cmb` column of `runtime_helpfile.csv`, is the conserved step-average of the core-mantle-boundary heat flux over the solver call, not an end-of-step snapshot. It is the same trapezoidal time-mean the energy budget uses,

$$
F_\text{cmb} = \frac{\texttt{step\_dE\_F\_cmb\_J}}{A_\text{cmb}\,\Delta t_\text{call}},
$$

with $\Delta t_\text{call}$ the total time integrated over the call in seconds (the sum of the accepted CVODE sub-step durations; the trajectory time is stored in years and converted with the Julian year). When an entropy equation of state is attached, which holds for every run that uses tabulated pressure-entropy data, $F_\text{cmb}\,A_\text{cmb}\,\Delta t_\text{call}$ equals `step_dE_F_cmb_J` by construction, so the reported flux and the closed-mantle energy budget agree. A constant-properties run has no entropy equation of state, so `step_dE_F_cmb_J` is zero and the column falls back to the instantaneous basic-node-0 flux (see below); the identity does not hold in that mode.

When CVODE runs with the JAX factory, the per-call diagnostics come directly from the JAX right-hand side that CVODE integrates. The core-mantle-boundary heat flux $F_\text{cmb}$ and its time integral differ from the NumPy evaluation by up to $1.7\times 10^{-6}$ relative. This difference arises because the NumPy equation of state evaluates thermal expansivity $\alpha$ from tabulated grids, whereas the JAX equation of state derives $\alpha$ from the thermodynamic Maxwell identity. The physical evolution trajectory does not change.

On a call where the flux varies smoothly the step-average and the end-of-step value agree to the sub-step resolution. When a step cap fires a solver root, the call and its integrals end at that root. On a call that spans a sharp transient the two differ by design. Over the first integrated step of a magma-ocean start the mean flux can exceed the end-of-step value by more than an order of magnitude. At a phase-boundary crossing the end-of-step interpolation can collapse toward zero at an internal spike while the conserved step-average tracks the physical flux. Reporting the step-average keeps the column consistent with `step_dE_F_cmb_J` and free of that interpolation artefact.

For an insulating core ($F_\text{cmb} = 0$ boundary condition) the column reports the boundary-consistent zero. When no time is integrated over the call ($\Delta t_\text{call} = 0$, a duplicate output row) the column falls back to the instantaneous basic-node-0 flux. The flux the boundary condition applies at the end of the call is available as `heat_flux[0]` on `SolverOutput`; a prescribed CMB temperature (`inner_boundary_condition = 3`) imposes no flux, and there `heat_flux[0]` is the flux computed with the entropy gradient of the first interior basic node.

## State-heat and compression terms

Two further `SolverOutput` fields describe where the mantle's internal energy sits and how it moves. They are easy to conflate because both carry units of joules and both go through the equation of state, but only one enters the conservation budget.

`step_dE_state_heat_J` is the change in the mantle's Lagrangian heat content over the call,

$$
\Delta E_\text{state-heat}
= \sum_i V_i \int_{S_i(t_0)}^{S_i(t_f)} \rho(P_i, S)\,T(P_i, S)\,dS,
$$

evaluated by direct EOS quadrature along each staggered cell's entropy path with its pressure $P_i$ held fixed over the call. This is the **state side** of the conservation budget: the capacitance weighting $\rho T$ is exactly what the entropy ODE transports, so the coupler differences its cumulative sum against the integrated boundary fluxes and volumetric sources. It is deliberately not an enthalpy change. The two-phase EOS specific enthalpy does not satisfy $dh = T\,dS$ across the mushy zone, so an enthalpy-snapshot difference carries a spurious flow-work term and cannot close the budget. Sign: negative when the mantle cools.

`step_dE_compression_J` is the adiabatic compression work from the structure re-solve that precedes the call,

$$
\Delta E_\text{compression}
= \sum \text{mass}\,\bigl(h(P_\text{new}, S) - h(P_\text{old}, S)\bigr),
$$

taken at fixed entropy $S$ and frozen mass: the enthalpy change each mass element sees when the static pressure at its position shifts between the old and new equilibrium structures. It is informational only and is deliberately not added to the predicted energy, for two reasons.

- The conservation residual already closes against the state-heat term $\sum \rho T\,dS$, which carries the same thermodynamic content as the $P\,dV$ work; adding compression to the predicted side would double-count it.
- The two-phase specific enthalpy does not satisfy $dh = T\,dS$ across the mushy zone, so an enthalpy-snapshot difference cannot close the budget on its own in any case.

`step_dE_compression_J` is zero for a static structure, where the pressures are unchanged, and for the first solve, where there is no prior mesh to difference against.

## Cumulative conservation residuals (PROTEUS helpfile)

The PROTEUS coupling layer (`proteus.utils.coupler._populate_energy_residual`) accumulates the per-call integrals into running cumulative columns on `runtime_helpfile.csv`:

| Column [J or 1] | Definition |
|---|---|
| `E_state_cons_J` | $\sum_\text{cells} h(P,S(t))\,\rho_\text{struct}\,V$ (frozen-mass integrated enthalpy) |
| `dE_predicted_cons_J` | Cumulative sum over rows of `step_dE_F_int_J` + `step_dE_F_cmb_J` + `step_dE_Q_radio_cons_J` + `step_dE_Q_tidal_cons_J` |
| `E_residual_cons_J` | $\Delta E_\text{state,cons} -$ `dE_predicted_cons_J`, with $\Delta E_\text{state,cons} = E_\text{state,cons}(t) - E_\text{state,cons}(0)$ |
| `E_residual_cons_frac` | `E_residual_cons_J` $/\,\max(\lvert\Delta E_\text{state,cons}\rvert,\,1\,\text{J})$ |
| `solver_residual_J` | Cumulative sum over rows of `step_solver_residual_J` (cumulative entropy-ODE LHS-RHS) |

`E_residual_cons_J` is the **physical conservation residual**: the difference between the actual change in mantle enthalpy and the integrated boundary-and-source budget. `solver_residual_J` is the **solver-correctness residual**: by construction the entropy ODE satisfies $\sum_\text{cells}\rho T\,(\partial S/\partial t)\,V = -F_\text{int}\,A_\text{int} + F_\text{cmb}\,A_\text{cmb} + Q_\text{radio} + Q_\text{tidal}$ at every accepted CVODE sub-step, so any drift in `solver_residual_J` flags real CVODE step rejection or atol/rtol issues.

## Closed-mantle energy balance

Aragog's closed-mantle energy balance is

$$
\frac{d E_\text{mantle}}{dt}
= -F_\text{int}\,A_\text{int}
+ F_\text{cmb}\,A_\text{cmb}
+ Q_\text{radio} + Q_\text{tidal}.
$$

A volumetric-work source $\Phi_\text{vol}$ does **not** appear in this budget: the volumetric work done when a melt of different density is transported across a pressure gradient is already implicit in the divergence of the $\Delta h$-weighted mass-flux contributions to `_heat_flux`. By definition $\Delta h = \Delta u + P\,\Delta v$, and on a hydrostatic column $\partial \Delta h/\partial r \supset \Delta v\,\partial P/\partial r = -\rho g\,\Delta v$, so $-\partial/\partial r(j\,\Delta h)$ already carries the volumetric-work term. A separate $\Phi_\text{vol}$ source would double-count (Bower et al. 2018[^cite-bower2018] §3, SPIDER `energy.c`); a negative regression test in `tests/test_jax_no_phi_vol_source.py` enforces the absence.

## Why frozen-mass weighting

`E_state_cons_J` integrates the EOS-consistent specific enthalpy $h(P,S)$ table against a **frozen** mass-per-shell profile $\rho_\text{struct}\,V$ taken once from the equilibrium structure at IC, not against the time-varying state-dependent mass $\rho(P,S(t))\,V$.

The reason is dimensional consistency with the entropy ODE's frame. The entropy ODE evolves in fixed-volume Eulerian coordinates with state-dependent $\rho(P,S(t))$. Its per-cell discretisation gives

$$
\rho_i\,T_i\,(\partial S_i/\partial t)\,V_i
= F_i\,A_i - F_{i+1}\,A_{i+1}
+ H_i\,\rho_i\,V_i,
$$

and summing over cells yields the surface telescope $\sum \rho_i T_i (\partial S_i/\partial t)\,V_i = -F_\text{int}\,A_\text{int} + F_\text{cmb}\,A_\text{cmb} + Q_\text{radio} + Q_\text{tidal}$. The mass weighting in this identity is $\rho(t)\,V$ at every instant.

If the conservation diagnostic uses **state-dependent** mass too, the actual integrated enthalpy is

$$
E_\text{state}(t)
= \sum_\text{cells} h(P,S(t))\,\rho(P,S(t))\,V
= \sum_\text{cells} h\,\rho_\text{state}\,V,
$$

whose time derivative picks up an $h\,\partial\rho/\partial t$ cross term that **does not** appear in the divergence-of-flux + sources budget on the right-hand side:

$$
\frac{d E_\text{state}}{dt}
= \underbrace{\sum \rho\,(\partial h/\partial t)\,V}_{\text{matches entropy budget}}
+ \underbrace{\sum h\,(\partial \rho/\partial t)\,V}_{\text{frame artefact}}.
$$

The frame artefact grows with mantle cooling because $\rho(P,S(t))$ increases as the mantle solidifies. On a static-Zalmoxis dry $a_1$ benchmark, a state-mass residual reaches **51 % of total cooling** at 100 kyr, a non-physical signal that masks any real conservation drift.

`E_state_cons_J` uses the frozen mass-per-shell, eliminating $h\,\partial\rho/\partial t$ from the diagnostic side. The same trajectory closes to **5.3 % of total cooling** at 100 kyr, an order of magnitude smaller and physically meaningful. `E_residual_cons_J` and `E_residual_cons_frac` are therefore the canonical conservation columns.

## Why two diagnostics

The frozen-mass residual `E_residual_cons_frac` answers a slightly different question than the solver residual `solver_residual_J`. Both are useful:

- **`E_residual_cons_frac`** quantifies the gap between the physical enthalpy change and the integrated divergence-of-flux + sources budget. Part of it is a frame-correction component: because $\rho_\text{struct}\,V \ne \rho(t)\,V$, the frozen-mass enthalpy time-derivative is not exactly the entropy-budget LHS. That component is expected accounting from the frozen-mass convention, not lost energy, and it grows as the mantle solidifies. While cooling is fast the frame correction stays small and the fraction dilutes as cumulative cooling accumulates; a fraction that grows over that fast-cooling span signals a real conservation regression.

- **`solver_residual_J`** is the cumulative integral of the per-substep mismatch between $\sum \rho T\,(\partial S/\partial t)\,V$ and the entropy-budget RHS, evaluated at the same state-dependent $\rho$. By construction the entropy ODE satisfies this identity at every accepted CVODE step; any drift here is purely the gap between the trapezoidal accumulation Aragog uses for diagnostics and CVODE's own internal step accuracy. Closes to ~10⁻⁷ of total cooling on the verified benchmark, at the machine-precision noise floor. A non-trivial drift here flags real solver issues (step rejection, atol/rtol problems, hidden NaN propagation).

In production CHILI runs you should monitor both columns. `E_residual_cons_frac` is the headline "is the simulation conserving energy?" check; `solver_residual_J` is the gate that catches numerical pathologies before they show up as a misleading conservation drift.

## Verification

Reference smoke runs on a static-Zalmoxis dry $a_1$ ($1\,M_\oplus$, no atmosphere, no radio, no tidal) trajectory starting from a fully molten mantle at $T_\text{magma} \approx 4244\,\text{K}$:

| $t_\text{max}$ | Final $T_\text{magma}$ | Final $\Phi$ | `E_residual_cons_frac` | `solver_residual_J / dE_actual` |
|---|---|---|---|---|
| 10 kyr | 3393 K | 0.97 | 11.5 % | $1.6\times10^{-7}$ |
| 100 kyr | 2331 K | 0.73 | 5.3 % | $3.4\times10^{-7}$ |

The frozen-mass residual is largest early and dilutes as cumulative cooling accumulates; the solver residual sits at the floating-point noise floor across the same span. The frame correction starts near zero at the molten IC and grows only as the mantle solidifies, so at $\Phi = 0.97$ it is far too small to set the 11.5 % residual seen there: the large early fraction is the residual divided by a still-small cumulative cooling, not a frame effect. Two points constrain the dilution over this fast-cooling span but not how the residual splits between the frame correction and the non-frame error that dominates it; the trend past 100 kyr is not captured here.

## Worked example

For a single 100 kyr coupled step with surface flux $F_\text{int} \sim 10^3\,\text{W/m}^2$ on an Earth-sized planet:

- $A_\text{int} \approx 5 \times 10^{14}\,\text{m}^2$, so $\sim 10^3 \cdot 5 \times 10^{14} \cdot 3.16 \times 10^{12} = 1.6 \times 10^{30}\,\text{J}$.
- `step_dE_F_int_J` should land near $-1.6 \times 10^{30}\,\text{J}$ for that step.
- `step_dE_F_cmb_J` is order $10^{27}\text{-}10^{28}\,\text{J}$ depending on core thermal state.
- `step_dE_Q_radio_J` and `step_dE_Q_tidal_J` are typically order $10^{25}\text{-}10^{27}\,\text{J}$ for primordial Earth.

While cooling is fast, an `E_residual_cons_frac` that grows instead of diluting, with `solver_residual_J / |dE_actual|` still at its ~10⁻⁷ floor, points to a missing energy contribution. As the mantle solidifies the frame correction grows, so a later plateau or slow rise in the fraction can be that expected accounting rather than a leak; the solver residual carries no frame correction and is the reliable gate there. A `solver_residual_J / |dE_actual|` above ~10⁻⁵ points to an integrator-tolerance problem. Plot both columns over time using `tools/plot_energy_balance.py` (PROTEUS-side):

```bash
python tools/plot_energy_balance.py output/<run_dir> --label <run_label>
# writes output_files/energy_balance/<label>_balance.pdf and _powers.pdf
```

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
