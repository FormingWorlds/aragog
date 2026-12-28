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
| `step_dE_Q_radio_J` | $+\int Q_\text{radio}\,dt$ | Non-negative; the silicate mass of the cells times the radiogenic heating |
| `step_dE_Q_tidal_J` | $+\int Q_\text{tidal}\,dt$ | Non-negative; the mass of the cells times the tidal heating |
| `step_dE_Q_radio_cons_J`, `step_dE_Q_tidal_cons_J` | repeat the 2 rows above | as above |
| `step_solver_residual_J` | $\int (\text{LHS} - \text{RHS})\,dt$ | $\sim 0$ at machine precision |

### Integration over a call

All integrals except `step_dE_F_cmb_down_J` use the trapezoidal rule on the integrator's accepted sub-steps and output points. On the CVODE path they are evaluated while CVODE steps, in chunks of 2048 nodes, and the nodes are not stored: the integrals are running trapezoid sums. A node waits until CVODE has returned the output time after it, so a failed call books no state past its last returned output; the memory of a call grows with the steps of one output interval (at most `max_steps`), not with its step count, while the cost follows the number of accepted CVODE steps, not `cvode_output_points` (`aragog.solver.energy_stream`). When running CVODE with the JAX right-hand side factory, the per-node powers of a chunk are evaluated with a compiled JAX batch function. On other paths (SciPy, CVODE without the JAX factory, or boundary modes without a JAX RHS), the powers are evaluated node by node in Python using NumPy; on the SciPy path the nodes are the accepted steps that `solve_ivp` returns. Integrating over the actual CVODE trajectory rather than between end-of-step snapshots is required because a single CVODE phase-boundary spike on a coarse end-of-step interpolation can shift the integral by orders of magnitude.

`step_dE_F_cmb_down_J` integrates the negative part of the CMB power, linear between the nodes: a step where the power stays at or below 0 adds its trapezoid, and a step where it goes from $-a$ to $+b$ (or back) adds $-a^2\Delta t/(2(a+b))$, the part on the negative side of the crossing.

### Mass in the source powers

Which mass do the radiogenic and the tidal power count? They count the [mass of each cell](energy_equation.md#the-mass-of-a-cell), which the planet structure sets and which stays the same during a call. A live [sub-grid lid](surface_lid.md) shares the mass of the top cell with the fluid below it, so it does not change the powers. The radiogenic power counts the silicate part of that mass. The 2 boundary integrals need areas only.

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
The masses are those in `mass_stag`; the mass of the top cell includes a lid.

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

After a successful call with an insulating core ($F_\text{cmb} = 0$ boundary condition) the column reports the boundary-consistent zero. When a successful call spans no time ($\Delta t_\text{call} = 0$, a duplicate output row) the column falls back to the instantaneous basic-node-0 flux. The flux the boundary condition applies at the end of the call is available as `heat_flux[0]` on `SolverOutput`; a prescribed CMB temperature (`inner_boundary_condition = 3`) imposes no flux, and there `heat_flux[0]` is the flux computed with the entropy gradient of the first interior basic node.

## State-heat and compression terms

Two further `SolverOutput` fields describe where the mantle's internal energy sits and how it moves. They are easy to conflate because both carry units of joules and both go through the equation of state, but only one enters the conservation budget.

`step_dE_state_heat_J` is the change in the heat content of the mantle over the call,

$$
\Delta E_\text{state-heat}
= \sum_i m_i \int_{S_i(t_0)}^{S_i(t_f)} T(P_i, S)\,dS,
$$

with $m_i$ the mass of cell $i$. The integral reads the temperature table along the entropy path of the cell at its fixed pressure $P_i$. With a live [surface lid](surface_lid.md) the code adds the heat change of the crust and takes away the part that the sum counts as melt in the volume of the crust. This is the **state side** of the conservation budget: the entropy equation transports exactly the heat $m\,T\,dS$, so the coupler compares its cumulative sum with the integrated boundary fluxes and sources. It is not an enthalpy change. The two-phase EOS specific enthalpy does not satisfy $dh = T\,dS$ across the mushy zone, so a difference of 2 enthalpy snapshots cannot close the budget. Sign: negative when the mantle cools.

`step_dE_compression_J` compares the enthalpy before and after the structure update that precedes the call,

$$
\Delta E_\text{compression}
= \sum_i m_i\,\bigl(h(P_{i,\text{new}}, S_i) - h(P_{i,\text{old}}, S_i)\bigr),
$$

with the masses $m_i$ and entropies $S_i$ of the cells before the update. Cell $i$ of the new mesh is compared with cell $i$ of the old one. On a mesh whose cells keep their material, this is the compression enthalpy of that material. An update can also change the mass coordinate of a cell, for example when water leaves the mantle or when the mantle mass changes. The 2 pressures then belong to different material, and the sum is not the enthalpy change of the material.

The term is for information only and is not part of the predicted energy, because the state-heat term already holds the heat that the entropy equation moves. It is zero for the first solve, which has no earlier mesh, and where no pressure changes. The pressures can change while the radii and the masses stay: where they [follow the atmosphere](pressure_eos.md#pressures-that-follow-the-atmosphere), the term also holds the enthalpy that the changed gas pressure adds at fixed entropy.

**Where this is checked.** [The rock warms along its adiabat](../Validation/gas_pressure.md#the-rock-warms-along-its-adiabat).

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

The heat content and the source terms use the same cell masses.
The enthalpy snapshot `E_state_cons_J` is a separate diagnostic.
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

## The enthalpy snapshot

`E_state` is the sum over the cells of the cell mass times the specific enthalpy $h(P,S)$ of the EOS table. `E_state_cons`, and the PROTEUS column `E_state_cons_J`, hold the same number.

The cell masses do not change during a call, so a difference of 2 snapshots within one structure is an enthalpy change at fixed mass. It still does not supply the state side of the heat budget, because $dh = T\,dS$ does not hold for the table across the mushy zone.

## Why two diagnostics

The 2 residuals find different faults:

- `solver_residual_J` compares both sides of the entropy equation at the solver nodes. It is near zero by construction. A larger value shows a fault in how the code assembles the fluxes.
- `E_residual_cons_frac` compares the heat content at the start and the end of each call with the integrated powers. It also shows the errors of the time integration and of the integrals over the call.

Neither residual shows a wrong cell mass, because it enters both sides alike. Neither shows a change between 2 calls, for example when a structure update changes the cell masses. The [validation of the cell mass](../Validation/cell_mass.md) checks the masses against the structure itself.

## Worked example

For a single 100 kyr coupled step with surface flux $F_\text{int} \sim 10^3\,\text{W/m}^2$ on an Earth-sized planet:

- $A_\text{int} \approx 5 \times 10^{14}\,\text{m}^2$, so $\sim 10^3 \cdot 5 \times 10^{14} \cdot 3.16 \times 10^{12} = 1.6 \times 10^{30}\,\text{J}$.
- `step_dE_F_int_J` should land near $-1.6 \times 10^{30}\,\text{J}$ for that step.
- `step_dE_F_cmb_J` is order $10^{27}\text{-}10^{28}\,\text{J}$ depending on core thermal state.
- `step_dE_Q_radio_J` and `step_dE_Q_tidal_J` are typically order $10^{25}\text{-}10^{27}\,\text{J}$ for primordial Earth.

If the heat budget and the entropy equation give different residuals, check the energy that crosses each boundary and the output interval.
To compare the residuals over time, run this command in PROTEUS.

```bash
python tools/plot_energy_balance.py output/<run_dir> --label <run_label>
# writes output_files/energy_balance/<label>_balance.pdf and _powers.pdf
```

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
