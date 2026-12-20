# Energy-conservation diagnostics

PROTEUS compares the heat from changes in mantle entropy with the energy from boundary fluxes and internal sources.
A separate diagnostic measures how closely the terms of the entropy equation balance at the solver nodes.

## Per-call integrals (`SolverOutput`)

After `EntropySolver.solve()`, call `get_state()` and [check the solve outcome](../How-to/usage.md#failed-calls-and-early-stops). The integrals below apply to successful calls with an entropy equation of state or a [sub-grid lid](surface_lid.md) in a constant-property model. Without either, the solver skips the energy calculation. The zeros in the integral fields then indicate unavailable data, even for a nonzero prescribed flux.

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

### Integration over a call

All integrals except `step_dE_F_cmb_down_J` use the trapezoidal rule on the integrator's accepted sub-steps and output points. On the CVODE path they are evaluated while CVODE steps, in chunks of 2048 nodes, and the nodes are not stored: the integrals are running trapezoid sums. A node waits until CVODE has returned the output time after it, so a failed call books no state past its last returned output; the memory of a call grows with the steps of one output interval (at most `max_steps`), not with its step count, while the cost follows the number of accepted CVODE steps, not `cvode_output_points` (`aragog.solver.energy_stream`). When running CVODE with the JAX right-hand side factory, the per-node powers of a chunk are evaluated with a compiled JAX batch function. On other paths (SciPy, CVODE without the JAX factory, or boundary modes without a JAX RHS), the powers are evaluated node by node in Python using NumPy; on the SciPy path the nodes are the accepted steps that `solve_ivp` returns. Integrating over the actual CVODE trajectory rather than between end-of-step snapshots is required because a single CVODE phase-boundary spike on a coarse end-of-step interpolation can shift the integral by orders of magnitude.

`step_dE_F_cmb_down_J` integrates the negative part of the CMB power, linear between the nodes: a step where the power stays at or below 0 adds its trapezoid, and a step where it goes from $-a$ to $+b$ (or back) adds $-a^2\Delta t/(2(a+b))$, the part on the negative side of the crossing.

### State-mass and frozen-mass sources

The two surface-flux integrals (`step_dE_F_int_J` and `step_dE_F_cmb_J`) are area-weighted only and have no mass-weighting variant. The volumetric source integrals come in two flavours, distinguished by the mass weighting on $Q_\text{radio} = \rho\,h_\text{radio}\,V$ and $Q_\text{tidal} = \rho\,h_\text{tidal}\,V$:

- **State-mass**: $\rho_\text{state} = \rho(P_\text{stag},\,S(t))$, evolves with the solver state. Used for instantaneous power diagnostics. With a live [sub-grid lid](surface_lid.md) the top cell counts the mass of its fluid part, at the fluid density, plus the mass of the lid. This is the mass that the solver heats where the table density equals the phase density; in the mush the two densities differ.
- **Frozen mass**: $\rho_\text{struct}\,V$ from `mesh.staggered_effective_density × mesh.basic.volume`, fixed at IC. It does not change with a lid. Used in the conservation-grade integrated enthalpy `E_state_cons` (see below).

### Stable-face mixing of a call

Where does the mixing-length law carry heat down a stable entropy gradient during a call? Each call reports 3 fields for its end state, not for the call as a whole:

- `stable_mixing_faces`: the number of interior faces with $\partial S/\partial r > 0$ where the magnitude of the convective flux exceeds that of the conductive flux.
- `stable_mixing_flux_max` (W m$^{-2}$): the largest $|J_\text{conv}|$ on any stable interior face, counted or not. $J_\text{conv}$ is the convective flux $F_\mathrm{conv}$ of [Heat transport](heat_transport.md#convection-mixing-length-theory) at a face.
- `stable_mixing_jmix_max` (W m$^{-2}$): the largest phase-mixing flux $|J_\text{mix}|$ on a stable interior face ([Chemical mixing of melt fraction](heat_transport.md#chemical-mixing-of-melt-fraction)).

The count depends on the settings:

- With a positive `eddy_diffusivity_thermal` and either the [onset law](mixing_length.md#no-eddy-flux-on-a-stable-face) ($w$ = `mlt_switch_width` above 0) or $w = 0$ with a convective threshold $D$ (`convective_threshold`) of 0, the count is 0, because the drive and the floor are 0 on a stable face.
- With $D > 0$ the floor also mixes the faces with $0 \le \partial S/\partial r < D$.
- A negative `eddy_diffusivity_thermal` sets a constant diffusivity before the floor acts. The count compares flux magnitudes. Conductive flux includes the adiabatic temperature gradient, so a larger eddy diffusivity alone does not imply a counted face.

2 faces are not counted:

- the CMB face, whose gradient the CMB boundary condition sets ([Eddy diffusivity at the CMB node](heat_transport.md#eddy-diffusivity-at-the-cmb-node)); the heat it carries into the core is `step_dE_F_cmb_down_J`;
- the surface face, whose gradient the surface boundary condition sets.

Each solve logs one INFO line, at its first `get_state()`, with the count, the number of stable interior faces, the 2 largest fluxes, the convective flux and gradient of the CMB face, and the CMB heat into the core as a positive number. The CMB convective flux in this line is 0 with `core_bc = 'core_module'`, whose CMB node carries the conductive closure. The 3 fields and `step_dE_F_cmb_down_J` are in `SolverOutput` and in this line; the NetCDF snapshot does not hold them.

## Mean specific heat

What does `Cp_eff` measure?
It is the mean specific heat in J/(kg K). Multiply each cell specific heat by the cell mass, add the products and divide by the total cell mass.
In partly molten cells the default blend includes latent heat. It can differ from $T/(\partial T/\partial S)_P$ for the blended temperature $T$ at entropy $S$ and pressure $P$.
The mean uses the full cell masses in `mass_stag`, even when the heating calculation treats the lid separately.
The mean is undefined unless the total cell mass is positive. The NetCDF file uses NaN for a missing mean.

**Where this is checked.** [Mean specific heat of the mantle](../Validation/numerics.md#mean-specific-heat-of-the-mantle).

## Reported CMB flux column

`SolverOutput.F_cmb`, written to the `F_cmb` column of `runtime_helpfile.csv`, is the conserved step-average of the core-mantle-boundary heat flux over the solver call, not an end-of-step snapshot. It is the same trapezoidal time-mean the energy budget uses,

$$
F_\text{cmb} = \frac{\texttt{step\_dE\_F\_cmb\_J}}{A_\text{cmb}\,\Delta t_\text{call}},
$$

with $\Delta t_\text{call}$ the total time integrated over the call in seconds (the sum of the accepted CVODE sub-step durations; the trajectory time is stored in years and converted with the Julian year). When an entropy equation of state is attached, which holds for every run that uses tabulated pressure-entropy data, $F_\text{cmb}\,A_\text{cmb}\,\Delta t_\text{call}$ equals `step_dE_F_cmb_J` by construction, so the reported flux and the closed-mantle energy budget agree. A successful constant-properties run without a lid has no entropy equation of state, so `step_dE_F_cmb_J` is zero and the column falls back to the instantaneous basic-node-0 flux (see below); the identity does not hold in that mode.

When CVODE runs with the JAX factory, the per-call diagnostics come directly from the JAX right-hand side that CVODE integrates. The core-mantle-boundary heat flux $F_\text{cmb}$ and its time integral differ from the NumPy evaluation by up to $1.7\times 10^{-6}$ relative. This difference arises because the NumPy equation of state evaluates thermal expansivity $\alpha$ from tabulated grids, whereas the JAX equation of state derives $\alpha$ from the thermodynamic Maxwell identity. The physical evolution trajectory does not change.

### Mean and local fluxes

On a call where the flux varies smoothly the step-average and the end-of-step value agree to the sub-step resolution. When a step cap fires a solver root, the call and its integrals end at that root. On a call that spans a sharp transient the two differ by design. Over the first integrated step of a magma-ocean start the mean flux can exceed the end-of-step value by more than an order of magnitude. At a phase-boundary crossing the end-of-step interpolation can collapse toward zero at an internal spike while the conserved step-average tracks the physical flux. Reporting the step-average keeps the column consistent with `step_dE_F_cmb_J` and free of that interpolation artefact.

After a successful call with an insulating core ($F_\text{cmb} = 0$ boundary condition) the column reports the boundary-consistent zero. When a successful call spans no time ($\Delta t_\text{call} = 0$, a duplicate output row) the column falls back to the instantaneous basic-node-0 flux. The flux the boundary condition applies at the end of the call is available as `heat_flux[0]` on `SolverOutput`. With `inner_boundary_condition = 3`, the entropy solver retains the calculated flux. For a core without a gradient in the state vector, it uses the nearest interior slope in $\xi$ and converts it with $d\xi/dr$ at the core face.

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

In `runtime_helpfile.csv`, PROTEUS starts the cumulative columns at zero on the first row.
For each subsequent row with a finite, non-zero `E_state_cons_J`, `proteus.utils.coupler._populate_energy_residual` updates the budget as follows.

| Column | Definition |
|---|---|
| `E_state_heat_cons_J` | Cumulative sum of `step_dE_state_heat_J` and `step_dE_impact_J` |
| `dE_predicted_cons_J` | Cumulative sum of `step_dE_F_int_J`, `step_dE_F_cmb_J`, `step_dE_Q_radio_J`, `step_dE_Q_tidal_J` and `step_dE_impact_J` |
| `E_residual_cons_J` | `E_state_heat_cons_J` minus `dE_predicted_cons_J` |
| `E_residual_cons_frac` | `E_residual_cons_J` divided by the larger of the absolute value of `E_state_heat_cons_J` and 1 J |
| `solver_residual_J` | Cumulative sum of `step_solver_residual_J`, the integrated difference between the two sides of the entropy equation |

The radiogenic and tidal source terms use the live density of the heated material.
The frozen-mass source integrals and the enthalpy snapshot `E_state_cons_J` are separate diagnostics.
PROTEUS adds impact heat to both sides of the heat budget, so it cancels in the residual in joules but can change the denominator of the fractional residual.

When a run resumes with a non-zero predicted total but a missing or non-finite state heat total, PROTEUS starts both heat sums from zero before it adds the next row. It carries the previous `solver_residual_J` forward.

## Closed-mantle energy balance

Aragog's closed-mantle energy balance is

$$
\frac{d E_\text{mantle}}{dt}
= -F_\text{int}\,A_\text{int}
+ F_\text{cmb}\,A_\text{cmb}
+ Q_\text{radio} + Q_\text{tidal}.
$$

A volumetric-work source $\Phi_\text{vol}$ does **not** appear in this budget: the volumetric work done when a melt of different density is transported across a pressure gradient is already implicit in the divergence of the $\Delta h$-weighted mass-flux contributions to `_heat_flux`. By definition $\Delta h = \Delta u + P\,\Delta v$, and on a hydrostatic column $\partial \Delta h/\partial r \supset \Delta v\,\partial P/\partial r = -\rho g\,\Delta v$, so $-\partial/\partial r(j\,\Delta h)$ already carries the volumetric-work term. A separate $\Phi_\text{vol}$ source would double-count (Bower et al. (2018)[^cite-bower2018] §3, SPIDER `energy.c`); a negative regression test in `tests/test_jax_no_phi_vol_source.py` enforces the absence.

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
= \underbrace{\sum \rho\,(\partial h/\partial t)\,V}_{\text{enthalpy change at fixed mass}}
+ \underbrace{\sum h\,(\partial \rho/\partial t)\,V}_{\text{frame artefact}}.
$$

Weighting enthalpy by a fixed mass removes the term from density changes on a fixed mesh.
Neither enthalpy snapshot supplies the state side of the PROTEUS heat budget.

## Why two diagnostics

`E_residual_cons_frac` compares changes in the state with independently integrated powers.
The table density used for the source terms can differ from the phase density near a phase boundary.
The entropy equation uses the phase density on both sides.
Its residual, `solver_residual_J`, can therefore be small even when the heat budget shows a difference.

## Worked example

For a single 100 kyr coupled step with surface flux $F_\text{int} \sim 10^3\,\text{W/m}^2$ on an Earth-sized planet:

- $A_\text{int} \approx 5 \times 10^{14}\,\text{m}^2$, so $\sim 10^3 \cdot 5 \times 10^{14} \cdot 3.16 \times 10^{12} = 1.6 \times 10^{30}\,\text{J}$.
- `step_dE_F_int_J` should land near $-1.6 \times 10^{30}\,\text{J}$ for that step.
- `step_dE_F_cmb_J` is order $10^{27}\text{-}10^{28}\,\text{J}$ depending on core thermal state.
- `step_dE_Q_radio_J` and `step_dE_Q_tidal_J` are typically order $10^{25}\text{-}10^{27}\,\text{J}$ for primordial Earth.

If the heat budget and the entropy equation give different residuals, check the density in the source terms and the energy that crosses each boundary.
To compare the residuals over time, run this command in PROTEUS.

```bash
python tools/plot_energy_balance.py output/<run_dir> --label <run_label>
# writes output_files/energy_balance/<label>_balance.pdf and _powers.pdf
```

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
