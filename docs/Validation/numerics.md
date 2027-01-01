# First-principles verification

## What this page checks

This page checks the numerical solvers and physical conservation laws in Aragog.
Aragog solves the coupled equations of energy conservation, hydrostatic pressure, and mantle convection to simulate magma-ocean cooling and solid-mantle thermal evolution.
Validation here means running the solver on cases where another source provides the known answer.
The test then checks that the code matches that answer inside a stated numerical tolerance.
Known answers come from analytical limits, physical conservation laws, published benchmark studies, or independent second code paths.
If these numerical methods are wrong, the mantle calculates incorrect temperatures, melt fractions, and boundary heat fluxes.
Those errors then propagate directly into atmospheric outgassing, planet contraction, and orbital evolution in PROTEUS.
The page has 6 groups of checks: the [Jacobian of the mantle rates](#the-jacobian-of-the-mantle-rates), the [local entropy limits](#local-entropy-limits) of the equation of state, the [solver and conservation tests](#test-categories), the [phase-boundary rate controller](#phase-boundary-rate-controller-verification), the [smooth switch of the mixing-length law](#the-switch-at-zero-entropy-gradient) at zero entropy gradient, and the [slopes in entropy on the solidus and the liquidus](#slopes-in-entropy-on-the-solidus-and-the-liquidus).
A case that opens with **Why this check exists.** also states what it tests, how we know the right answer, and why it matters.
Its box "Test details" gives the reference, the tolerance, the test id, and the test command.

## The Jacobian of the mantle rates

**Why this check exists.** Aragog computes several columns of the Jacobian together.
If 2 variables in the same group affect one rate, the sum can hide a derivative.
CVODE can then need extra iterations or reject a step.

**What it tests.** The test compares the [grouped matrix](../Explanations/jax_jacobian_factory.md#how-the-jacobian-is-built) with the dense matrix on a mesh of 320 cells.
Melt separates from the crystals, and tidal and radiogenic heating are on.
The test runs 2 core boundaries: `energy_balance` evolves the entropy gradient at the core-mantle boundary, and `core_module` also evolves the core temperature.
It uses 6 entropy profiles:

- `molten`: melt at every depth.
- `front`: a mush in the 4 lowest cells and melt above.
- `half molten`: a mush whose melt fraction falls from the base to the top.
- `solid`: solid at every depth.
- `disturbed`: `half molten` with random noise.
- `all phases`: from melt at the base to solid at the top, with random noise.

**How we know the right answer.** Reverse differentiation of the same rates gives each matrix entry without any assumption about which cells exchange heat.
The test checks the grouping. Both calculations share the same physical laws.

**Why it matters.** A wrong derivative can slow the Newton iteration that advances the mantle temperature and melt fraction.

![Maximum relative error of the Jacobian for each entropy profile](../assets/validation/cvode_mantle_jacobian.svg#only-light)
![Maximum relative error of the Jacobian for each entropy profile](../assets/validation/cvode_mantle_jacobian_dark.svg#only-dark)

**How to read the plot.** Each row of the plot represents one entropy profile.
The symbols distinguish the 2 core boundaries.
Filled symbols show the grouped matrix.
Hollow symbols show the matrix that results when cells in contact share a group: the largest entry of a row then adds to the entry of its neighbour, and the error is 1.
For each matrix row, divide the largest absolute difference by the largest absolute reference entry.
The horizontal axis gives the largest of these dimensionless errors.
An error below $10^{-13}$ is round-off, which differs between processors; the plot draws it at $10^{-13}$.
All filled symbols must lie on or to the left of the dashed line.

??? info "Test details"
    - Reference: the full reverse derivative of the nondimensional rates, computed with `jax.jacrev`.
    - Tolerance: $10^{-12}$ of the largest absolute reference entry in each row. A zero row must match exactly.
    - Test id: `tests/test_cvode_jax_local.py::test_grouped_mantle_rates_against_reverse_mode`.
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_cvode_jax_local.py -m reference_pinned --validation-plots`.

## The Jacobian with the lid stress law

**Why this check exists.** A cold, stiff layer, the lid, can form at the top of a solid mantle, and its [stress law](../Explanations/jax_jacobian_factory.md#the-lid-stress-law) ties every rate to the whole mantle through 7 numbers.
With `core_bc = "core_module"` and `lid_base_mode = "rheological"`, Aragog builds the Jacobian from 2 terms: the effect of the few states that a rate uses directly, and the effect of the 7 numbers.
If a term misses a dependence, CVODE gets a wrong matrix.

**What it tests.** The test compares this grouped matrix with a reference matrix on a mesh of 80 cells with the `core_module` core boundary.
Melt separates from the crystals and mixes with them, and the lid yields at a low stress.
It uses the 6 entropy profiles of the case above and 2 profiles with a cold top:

- `yielding`: a solid mantle that convects below a cold lid, and this lid yields.
- `hot`: a lid on a partly molten mantle.

The heat sources are off in this case; a second test on 10 cells has them on.

**How we know the right answer.** Forward differentiation of the same rates by 1 state at a time gives each column of the matrix without groups and without the split into 2 terms.
Both calculations share the same physical laws.

**Why it matters.** A wrong derivative can slow the Newton iteration.
With the JAX functions, `core_module` runs with the lid stress law and `lid_base_mode = "rheological"` use this matrix, unless a mesh of fewer than 3 cells or a stratified core selects the dense one.

![Maximum relative error of the Jacobian with the lid stress law for each entropy profile](../assets/validation/cvode_lid_stress_jacobian.svg#only-light)
![Maximum relative error of the Jacobian with the lid stress law for each entropy profile](../assets/validation/cvode_lid_stress_jacobian_dark.svg#only-dark)

**How to read the plot.** Each row of the plot represents one entropy profile.
Filled symbols show the grouped matrix.
Hollow symbols show the matrix without the effect of the 7 numbers.
For each row of the matrix, the test divides the largest error by the largest absolute reference entry of that row.
The horizontal axis is the largest of these ratios over all rows, without a unit.
An error below $10^{-10}$ is drawn at $10^{-10}$.
All filled symbols must lie on or to the left of the dashed line, the limit of $10^{-9}$.
A hollow symbol far to the right shows that the 7 numbers matter for this profile, and the test requires more than 0.1 for `yielding`.
They have almost no effect in `molten` and `front`, whose interior has the viscosity of the melt, and in `solid`, where the law gives the convection almost no weight.

??? info "Test details"
    - Reference: the full forward derivative of the nondimensional rates, computed with `jax.jacfwd`.
    - Tolerance: $10^{-9}$ of the largest absolute reference entry in each row. A zero row must match exactly.
    - Test id: `tests/test_cvode_jax_lid_stress.py::test_lid_stress_jacobian_against_the_full_derivative`.
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_cvode_jax_lid_stress.py -m reference_pinned --validation-plots`.
    - Test with heat sources: `tests/test_cvode_jax_lid_stress.py::test_internal_heating_keeps_the_full_jacobian` has the same reference and tolerance on 10 cells, with tidal and radiogenic heating of about $10^{-11}$ W/kg each. Its command is `ARAGOG_TEST_EOS_DIR=... pytest tests/test_cvode_jax_lid_stress.py -k internal_heating`.

## The Jacobian with a sub-grid lid

**Why this check exists.** With [`subgrid_lid = true`](../Explanations/surface_lid.md), the surface lid carries its own thickness and heat.
Together with the solid cells below it, it conducts heat as 1 crust.
The [grouped matrix](../Explanations/jax_jacobian_factory.md#the-sub-grid-lid) must hold each link between this crust and the mantle.
Some links act only in rare states, such as a partly covered surface, so a normal run does not test them.

**What it tests.** The test compares the grouped matrix with a reference matrix on 10 cells using `core_module` and the lid stress law.
It runs 9 states of the lid that reach the different branches of its equations:

- `open`: a thin lid over hot melt, and the lid covers almost none of the surface.
- `partial cover`: the lid covers about half of the surface.
- `least drop`: a lid of 19 mm with a surface less than 1 K colder than its base.
- `growth by melt`: the conduction into the lid takes up all the melt that arrives.
- `growth with crystals`: more melt arrives than can freeze, and crystals join the crust.
- `melt back`: the melt below makes the lid thinner.
- `thickness limit`: the lid is nearly as thick as the limit of 0.8 of the top cell allows.
- `partly solid crust`: the cells below the lid freeze, and 3 of them are partly solid.
- `handed over`: a lid of thickness 0, which no longer grows. The 4 top cells and their crust weights are those of `partly solid crust`.

Three of the states use a mesh with a cell of 250 m at the core and of 1 km at the surface.

**How we know the right answer.** Forward differentiation of the same rates by 1 state at a time gives each column of the matrix.
It needs no groups and no separate term for the crust weights, whose dependence on the state is part of these rates.
Both calculations share the same physical laws.
A second test checks that each state is in the branch of its name.

**Why it matters.** On a mesh of 320 levels, the solver spends most of its time on this matrix if it is dense.
A wrong grouped matrix would slow the Newton iteration, or make the run fall back to the dense matrix.

![Maximum relative error of the Jacobian with a sub-grid lid for each state of the lid](../assets/validation/cvode_lid_matrix.svg#only-light)
![Maximum relative error of the Jacobian with a sub-grid lid for each state of the lid](../assets/validation/cvode_lid_matrix_dark.svg#only-dark)

**How to read the plot.** Each row shows 1 state of the lid.
Filled symbols show the grouped matrix, and hollow symbols omit the crust-weight derivatives (which link each face to all cells above it).
The dimensionless horizontal axis shows the maximum over all rows of each row's largest error divided by its largest absolute reference entry.
Errors below $10^{-10}$ are drawn at $10^{-10}$; the test asserts that all filled symbols lie on or left of the dashed $10^{-9}$ line.
The test also asserts that the hollow symbol of `partly solid crust` lies above $10^{-3}$, because only there a lid lies on cells that are within 0.5 J/(kg K) of the solidus.
After the handover the same weights act on no flux, so the hollow symbol of `handed over` must also lie on or left of the dashed line.
The other hollow symbols are context.

**Known limit.** With a partial cover, 2 entries of the lid rates fall below the limit of the [check in every call](../Explanations/jax_jacobian_factory.md#the-check-in-every-call).
Only this comparison guards them.

??? info "Test details"
    - Reference: the full forward derivative of the nondimensional rates, computed with `jax.jacfwd`.
    - Tolerance: $10^{-9}$ of the largest absolute reference entry in each row. A zero row must match exactly.
    - Test id: `tests/test_cvode_jax_lid_matrix.py::test_lid_matrix_against_the_full_derivative`.
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_cvode_jax_lid_matrix.py -m reference_pinned --validation-plots`.
    - Other tests in this file check the matrix without the lid-base supply law (including partly solid top cells and no mush base). They also check random states of the top 4 cells and the lid, meshes of 3 and 4 cells, and the derivative of the growth rate against a central difference. One test removes entries of the matrix 1 at a time, and the whole term of the crust weights.

## Local entropy limits

**Why this check exists.** Outside the valid temperature range, a table can repeat its last valid temperature.
A cold solid can then lose entropy while its reported temperature stays constant.
A limit displaced by a single table row can admit such a state.

**What it tests.** The test uses 11 pressure columns from the PALEOS equation of state tables for MgSiO3.
A [validity mask](../Reference/data.md#validity-masks) marks the rows that contain data for each phase.
The test supplies the phase and calls the [strict guard](../How-to/solver-method-tuning.md#eos-table-guard) at the lowest valid solid entropy and the highest valid liquid entropy.
It repeats the check one table row outside each limit.
It does not test how the solver chooses the phase.

**How we know the right answer.** In each column, the first pair of unequal temperatures marks the end of the lower plateau.
The last unequal pair marks the start of the upper plateau.
The test finds both edges independently of the masks.

**Why it matters.** A wrong limit can stop a valid step or let the atmosphere use a temperature from a row filled with the last valid temperature.

![Solid and liquid entropy limits against pressure](../assets/validation/eos_local_limits.svg#only-light)
![Solid and liquid entropy limits against pressure](../assets/validation/eos_local_limits_dark.svg#only-dark)

**How to read the plot.** The pressure axis is linear up to 2 GPa and logarithmic above it.
The vertical axis gives specific entropy in J/(kg K).
Panel (a) shows the lower solid limit and panel (b) the upper liquid limit.
Each circle from the temperature scan must lie on the line from the mask at that pressure.
The lines connect the sampled columns.

??? info "Test details"
    - Reference: Zalmoxis pressure and entropy tables for PALEOS MgSiO3, [Zenodo record 19680050](https://doi.org/10.5281/zenodo.19680050). The column indices and file hashes are in `tests/validation/data/paleos_outer_limits.json`.
    - Tolerance: exact grid indices. The guard accepts the edge and rejects a point 1 entropy interval beyond it.
    - Test id: `tests/test_eos_domain.py::test_local_limits_match_temperature_plateaux`
    - Command: `pytest tests/test_eos_domain.py -m reference_pinned --validation-plots`

## Test categories

The tests are organised by the layer they cover:

### EOS unit tests (`tests/test_entropy_pytest.py`)

Exercise `EntropyEOS` and `EntropyPhaseEvaluator`:

- Property lookups (temperature, density, heat capacity, thermal expansivity, isentropic temperature gradient) at on-grid and off-grid $(P, S)$ points.
- Solidus and liquidus entropy lookups against the reference `solidus_P-S.dat` and `liquidus_P-S.dat` files.
- Melt fraction $\phi(P, S)$: inside $[0, 1]$ at the sampled pressures. The slopes of the properties on the solidus and the liquidus have [their own cases](#slopes-in-entropy-on-the-solidus-and-the-liquidus).
- The two-stage SPIDER-parity blend (cubic-Hermite or tanh smoothing followed by `combine_matprop`) for density, heat capacity, and viscosity.
- The latent-blend $c_p$ method against the linear blend.

![EOS bilinear-interpolation Jacobian](../figures/vv/fig_03_eos_bilinear_jacobian.png)

**Figure 1.** JAX-traced bilinear interpolation of the EOS table reproduces the numpy reference to float-64 machine precision and supplies finite, non-zero derivatives via `jax.jacrev` at on- and off-grid $(P, S)$ points. The agreement is the prerequisite for the analytic Jacobian path used by CVODE.

### Phase evaluator tests

Test the SPIDER-parity behaviour of `EntropyPhaseEvaluator`:

- Phase identification at $(P, S)$ in pure solid, pure liquid, and mushy regimes.
- Viscosity tanh blend through the rheological transition $\phi_\mathrm{rheo}$.
- Gravitational-separation velocity in viscous and inviscid regimes.
- Pressure-dependent latent heat $L(P) = \frac{1}{2}[T_\mathrm{sol}(P) + T_\mathrm{liq}(P)] [S_\mathrm{liq}(P) - S_\mathrm{sol}(P)]$.

### Solver integration tests

Drive `EntropySolver` through short integrations and check the resulting profiles:

- Standalone grey-body cooling: a fully-molten initial state cools toward the equilibrium temperature without status flag failures.
- The `set_initial_entropy`, `set_initial_dSdr_cmb`, and `set_initial_core_temperature` paths produce the expected state-vector layouts for each of the five `core_bc` modes.
- The retry-ladder hooks (`get_current_dSdr_cmb`, `_atol_sf`) round-trip cleanly.

### Conservation tests (`tests/test_entropy_verification.py`)

The conservation tests are the strongest class of verification because they hold under any valid run, not just specific test scenarios:

- **Energy conservation.** $E_\mathrm{th}$ change over a closed integration matches the time-integrated surface flux within solver tolerance.
- **Mass conservation.** Mantle mass remains constant through phase changes.
- **Grey-body cooling.** Surface flux follows $\varepsilon\sigma(T_\mathrm{top}^4 - T_\mathrm{eqm}^4)$ inside tolerance once the radiative regime is established.

![Mass-coordinate Jacobian sanity](../figures/vv/fig_07_mass_coord_jacobian.png)

**Figure 2.** Mass-coordinate mesh Jacobian. The root search that maps from mass coordinate to spatial radius (used when `mass_coordinates = true`) is monotone, smooth, and consistent with the analytic Adams-Williamson density profile. Departures here would propagate to mis-aligned cell volumes and a spurious mass-conservation residual in the integrator.

![Radioactive decay](../figures/vv/fig_06_radio_decay.png)

**Figure 3.** Radioactive heating $H_\mathrm{radio}(t)$ per unit mass from Solar System formation to the present. (a) The 6 nuclides and their total from the NumPy and the JAX code: the long-lived $^{40}\mathrm{K}$, $^{232}\mathrm{Th}$, $^{235}\mathrm{U}$ and $^{238}\mathrm{U}$ with the present-day values of the bundled configuration (Ruedas (2017)[^cite-ruedas2017]) decayed back to formation, and the short-lived $^{26}\mathrm{Al}$ and $^{60}\mathrm{Fe}$ from the initial ratios $^{26}\mathrm{Al}/^{27}\mathrm{Al} = 5.25 \times 10^{-5}$ and $^{60}\mathrm{Fe}/^{56}\mathrm{Fe} = 1.0 \times 10^{-8}$ in a bulk silicate Earth with 2.36 wt % Al and 6.26 wt % Fe, close to the values of Jacobsen et al. (2008)[^cite-jacobsen2008], Tang & Dauphas (2012)[^cite-tangdauphas2012] and McDonough & Sun (1995)[^cite-mcdonoughsun1995]. (b) Relative difference of the JAX total from the NumPy total: at most $2.91 \times 10^{-16}$, near the float64 machine precision. The figure compares the heating per kilogram. How the solver turns it into a power is checked in [the radiogenic power stays when water leaves](cell_mass.md#the-radiogenic-power-stays-when-water-leaves).

### Mean specific heat of the mantle

**Why this check exists.** The mean specific heat tells how much heat the mantle needs to warm by 1 K. Partly molten cells have a large specific heat, because it includes the latent heat. A mean over the cell volumes counts the light cells near the surface too much.

**What it tests.** The tests check the mean for partly molten cells with the latent heat blend and for a uniform specific heat of 1000 J/(kg K). They also check that the cell masses add up to the mantle mass of the structure. The case with the uniform specific heat has a constant density of its own, and its cells hold that density times their volume.

**How we know the right answer.** For cell masses $m_i$ and specific heats $C_{p,i}$, the mean is $\sum_i m_i C_{p,i}/\sum_i m_i$. For a uniform specific heat the mean equals the common value.

**Why it matters.** The mean over the cell volumes is 28,494 J/(kg K) in the partly molten case, 0.8 % below the mean over the cell masses of 28,716 J/(kg K). Both values lie within the range of the cells, so only a direct check finds the wrong weight. This scalar identity has no external curve to plot.

??? info "Test details"
    - Reference: the mass-weighted mean of the cell specific heats.
    - Tolerance: relative $10^{-12}$ for the mean and $10^{-3}$ for the sum of the cell masses. The mean over the cell volumes must differ by more than 0.1 % in the partly molten case.
    - Test id: `tests/test_entropy_solver_core_module_smoke.py::test_heat_capacity_is_the_mass_weighted_cell_mean` and `tests/test_cell_heat_capacity.py::test_cell_mass_normalisation_at_zero_duration`.
    - Command: With `ARAGOG_TEST_EOS_DIR` set to the SPIDER test tables, run `pytest tests/test_entropy_solver_core_module_smoke.py::test_heat_capacity_is_the_mass_weighted_cell_mean tests/test_cell_heat_capacity.py`.

### JAX path tests (`tests/test_jax_entropy.py`)

Verify that the JAX-backed `EntropyEOS_JAX` and `compute_fluxes` agree with the numpy path:

- EOS parity: `EntropyEOS_JAX` returns the same temperature, density, heat capacity, thermal expansivity, $\partial T/\partial P|_S$, and conductivity as `EntropyEOS` on the same $(P, S)$ inputs.
- Phase evaluator parity: the JAX two-stage blend matches `EntropyPhaseEvaluator` to within floating-point tolerance.
- JIT and `vmap` compatibility: the JAX flux assembly is differentiable in full with `jax.grad`/`jax.jacrev` and survives JIT compilation without recompilation hot-spots.
- Boundary-copy tests: `dSdr` boundary values copy from the nearest interior node (SPIDER `ic.c:450` parity) instead of being extrapolated.
- Solver parity: integrating the same problem with the JAX-RHS-driven CVODE path and the numpy RHS produces matching trajectories.

### Numpy ↔ JAX RHS parity at representative magma-ocean states

![Numpy ↔ JAX RHS parity](../figures/vv/fig_01_rhs_parity.png)

**Figure 4.** Numpy $\leftrightarrow$ JAX RHS parity on an 80-cell Earth mesh at three representative magma-ocean states. *Top row, panels (a-c)*: per-cell **absolute** residual $|\dot S_\text{numpy} - \dot S_\text{jax}|$ in J/kg/K/yr; the dotted line is $\epsilon_\mathrm{mach}\,\max|\dot S|$ (the floating-point round-off floor expected on a single FP operation). *Bottom row, panels (d-f)*: per-cell **relative** residual $|\dot S_\text{numpy} - \dot S_\text{jax}|/|\dot S_\text{numpy}|$; the dotted line is float-64 machine epsilon. The three states are (a/d) initial condition (full magma ocean, $S \approx 3900$ J/kg/K, dimensionally uniform), (b/e) mid-solidification ($S = 3300 \to 3700$ J/kg/K from CMB to surface), (c/f) near-solid ($S = 3000 \to 3300$ J/kg/K).

Per-panel residuals:

- **Mid-solidification (b, e) and near-solid (c, f).** Interior cells sit at the float-64 round-off floor. Maximum absolute residual $\sim 3\times 10^{-7}$ J/kg/K/yr, dominated by a single spike at the surface boundary cell where the BC assembly is re-derived independently between numpy and JAX. Median relative error $\le 3\times 10^{-5}$.
- **Uniform-entropy IC (a, d).** Absolute residual $\sim 1$ J/kg/K/yr. Both paths run EOS lookup, lever-rule, and table interpolation on a uniform input; the arithmetic differs at the interpolation level. The relative error inflates because $|\dot S|$ itself is small in equilibrium.

Numpy and JAX paths are independent re-derivations, not a bit-exact port.

![UTBL Cardano-formula consistency](../figures/vv/fig_05_utbl_cardano.png)

**Figure 5.** Surface-temperature correction from the upper-thermal-boundary-layer parameterisation (`solver/boundary.py::_utbl_tsurf`). The Cardano-formula solution to $b x^3 + x - T_\mathrm{int} = 0$ recovers $T_\mathrm{surf} < T_\mathrm{int}$ for the entire physical range and matches the cubic-equation residual to floating-point tolerance. Verifies the analytic surface boundary condition used when `param_utbl = true`.

### Mesh tests (`tests/test_jax_mesh_gravity_fallback.py`)

Verify that when the external mesh file (`eos_method = 2`) supplies an `eos_gravity` column, the JAX path interpolates the per-node gravity profile onto the basic grid rather than broadcasting a single scalar.

### Numpy <-> JAX RHS parity

**Why this check exists.** Aragog implements the right-hand side of the energy equation in both NumPy and JAX. The NumPy right-hand side is the reference implementation, and CVODE evaluates the compiled JAX right-hand side to integrate planet cooling. If the two paths differ in their rheology formulas or flux assembly, CVODE will integrate a different physical system than the reference equations. This test catches discrepancies in homologous temperature parameters on active-solid states (`abe_solid_kappah_floor_0`), where the JAX homologous perturbation probe produces relative differences in $[8.332 \times 10^{-3}, 1.0582 \times 10^{-2}]$ and fails the $10^{-6}$ tolerance by a factor of 8332 to 10582 ($> 8000\times$). It catches missing plastic yielding in JAX on yielded states (`abe_solid_yield_active`), where disabling plastic yielding produces relative differences in $[8.531 \times 10^{-5}, 1.341 \times 10^{-4}]$ and fails tolerance by a factor of 85 to 134 ($> 80\times$). The default state set (`abe_solid_default`) does not show either fault. The test also catches a missing or weakened viscosity law: on `abe_solid_kappah_floor_0` the law alone shifts the right-hand side by $[8.412 \times 10^{-3}, 1.0677 \times 10^{-2}]$, and the law-only guard requires $[4 \times 10^{-3}, 2 \times 10^{-2}]$ on the stored states and $[5 \times 10^{-3}, 2 \times 10^{-2}]$ on the live state ($1.037 \times 10^{-2}$). A law-cut mutant (rheology on with the rheology-off viscosity and mixing-length factor) gives 0 and fails it.

**What it tests.** With solid-state rheology enabled (`[phase_solid.rheology] enabled = true`), the right-hand side evaluates the rate of specific entropy change $\dot{S} = \partial S/\partial t$ in both `EntropyState.update` (NumPy) and `aragog.jax.phase.compute_fluxes` (JAX). The test reads a stored sweep of 100 cooling states on three state sets (`tests/reference/ssc_solver_wiring_benchmarks.json`, made by `tools/verification/generate_ssc_solver_wiring_benchmarks.py`) and evaluates one live profile per set:

1. Default configuration `src/aragog/cfg/abe_solid.toml`: initial entropy $S_\text{init} = 2900\text{ J/(kg K)}$, eddy-diffusivity floor $\kappa_{h,\text{floor}} = 10.0\text{ m}^2/\text{s}$, and solid reference viscosity $\eta_\text{solid} = 1.0\times 10^{21}\text{ Pa s}$. Solid rheology alters basic-node viscosity with solid blend weight $1 - w(\phi) > 0$ at all 100 basic nodes, with effective viscosity $\eta_\text{eff} = \eta_\text{diff}$ across all states ($n_\text{states}(\eta_\text{eff} \ne \eta_\text{diff}) = 0$). Rheology on vs off changes the right-hand side by $[8.101 \times 10^{-5}, 1.268 \times 10^{-3}]$. This change comes mostly from the solid-cell floor switch, not from the viscosity law: with rheology on, a fully solid cell gets no $\kappa_{h,\text{floor}}$.
2. Active-solid Arrhenius variant `abe_solid_kappah_floor_0`: $S_\text{init} = 2500\text{ J/(kg K)}$, bottom entropy $S_\text{bot} \in [1850, 2500]\text{ J/(kg K)}$, $\kappa_{h,\text{floor}} = 0.0\text{ m}^2/\text{s}$, $\eta_\text{solid} = 1.0\times 10^{18}\text{ Pa s}$, cohesion $c = 1.0\times 10^7\text{ Pa}$, friction coefficient $\mu = 0.1$, and maximum yield stress $\tau_{y,\text{max}} = 1.0\times 10^8\text{ Pa}$. Homologous Arrhenius strengthening ($\eta_\text{diff} \ge 10^{22}\text{ Pa s}$) keeps Pass 1 convective flux below conductive flux through the column ($f_\text{conv} < 0.5$), so `has_lid = False` and $n_\text{nodes}(\eta_\text{eff} \ne \eta_\text{diff}) = 0$ in all 100 states while Arrhenius strengthening changes the RHS by $[8.412 \times 10^{-3}, 1.0677 \times 10^{-2}]$ (and $0.99467$ along the integrated 100-yr trajectory on 60 basic nodes).
3. Yield-active state set `abe_solid_yield_active`: warm sub-solidus interior $S_\text{init} = 2150\text{ J/(kg K)}$, $S_\text{bot} \in [1950, 2150]\text{ J/(kg K)}$, $\Delta S \in [1620, 1820]\text{ J/(kg K)}$, $\kappa_{h,\text{floor}} = 0.0\text{ m}^2/\text{s}$, $\eta_\text{solid} = 3.0\times 10^{17}\text{ Pa s}$, $c = 150.0\text{ Pa}$, $\mu = 0.0$, and $\tau_{y,\text{max}} = 1.0\times 10^8\text{ Pa}$. Pass 1 interior convection exceeds conduction ($f_\text{conv} > 0.5$) beneath a cold conductive upper boundary layer (`has_lid = True` in all 100 states), generating driving stress $\tau_{d,\text{lid}} \gg \tau_{y,\text{lid}} = 150\text{ Pa}$ so plastic yielding reduces $\eta_\text{eff} < \eta_\text{diff}$ in 9 to 13 nodes in all 100 states. Yielding shifts the RHS relative to yield-off by $[8.531 \times 10^{-5}, 1.341 \times 10^{-4}]$ (median $9.522 \times 10^{-5}$). At the default `matprop_smooth_width = 0.01` the blend gives the two solid nodes above the solidus the small two-phase thermal expansivity of the test tables, so their mixing-length diffusivity is near 0 with and without yield.

When single-phase thermal expansivity $\alpha$ is harmonised between both paths (`identity_alpha = True`), `abe_solid_kappah_floor_0` is unchanged because two-phase latent-blend node 98 ($\phi = 0.5567$, $\rho_\text{sol} < \rho_\text{liq}$) uses `alpha_mixed` exclusively (`flux_vs_rhs_diagnostic`): a $1\text{ ULP}$ `jax.jit` division rounding difference in negative unclamped $\alpha_\text{mixed}$ ($-3.559 \times 10^{-4}\text{ K}^{-1}$) is amplified by cancellation in the smooth positivity clamp $\alpha = \frac{1}{2}(a + \sqrt{a^2 + \epsilon_\alpha^2})$ ($\epsilon_\alpha = 10^{-8}\text{ K}^{-1}$) into a $3.859 \times 10^{-7}$ relative shift in $\alpha_{98} = 7.024 \times 10^{-14}\text{ K}^{-1}$ and a maximum relative right-hand side difference of $4.584 \times 10^{-10}$ (median $3.521 \times 10^{-16}$, interior heat-flux relative difference $\le 5.095 \times 10^{-8}$; eager JAX at state 0 agrees with NumPy to $8.066 \times 10^{-16}$), asserted by the smoke test to within $10^{-9}$ ($2.18\times$ above $4.584 \times 10^{-10}$, corresponding to $2\text{ ULP}$ in unclamped $\alpha_\text{mixed}$). On `abe_solid_yield_active` and `abe_solid_default`, NumPy and JAX right-hand sides agree to floating-point round-off: $\le 1.097 \times 10^{-15}$ (median $2.823 \times 10^{-16}$, interior heat-flux relative difference $\le 9.510 \times 10^{-14}$) on `abe_solid_yield_active`, and $\le 4.998 \times 10^{-15}$ (median $2.127 \times 10^{-15}$, interior heat-flux relative difference $\le 1.669 \times 10^{-14}$) on `abe_solid_default`. Both paths take the single-phase $\alpha$ from the thermodynamic identity, so the comparison without `identity_alpha` gives the same values. Live evaluation of a single profile verifies parity to within $2.5 \times 10^{-13}$ relative error.

**How we know the right answer.** The NumPy and JAX implementations are independent code paths that derive from the same physical formulas. They must yield identical right-hand side rates within floating-point round-off.

**Why it matters.** The integrator relies on the JAX right-hand side for speed and differentiability. Discrepancies between NumPy and JAX would mean that model predictions depend on which code path is active.

![NumPy <-> JAX RHS parity with solid rheology](../assets/validation/ssc_rhs_parity.svg#only-light){ width="80%" }
![NumPy <-> JAX RHS parity with solid rheology](../assets/validation/ssc_rhs_parity_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The top row shows absolute differences between NumPy and JAX right-hand sides along mantle radius for the three state sets. The bottom row shows relative differences. The plot shows the stored 100-state sweep. A pass means that all points lie below the dashed tolerance line at $10^{-6}$.

??? info "Test details"
    - Reference: NumPy `EntropySolver.dSdt` two-pass implementation on `abe_solid_kappah_floor_0` (`s_init = 2500`, `kappah_floor = 0`, `viscosity_solid = 1e18`), `abe_solid_yield_active` (`s_init = 2150`, `kappah_floor = 0`, `viscosity_solid = 3e17`, `yield_stress_c = 150 Pa`), and inert default `abe_solid_default` (`s_init = 2900`, `kappah_floor = 10`, `viscosity_solid = 1e21`).
    - Tolerance: $\max_i |\dot{S}_{\text{NumPy}, i} - \dot{S}_{\text{JAX}, i}| / \max(|\dot{S}_{\text{NumPy}, i}|, 10^{-30}) \le 10^{-6}$ for all 100 states of each state set (asserted to $\le 10^{-9}$ for harmonised active-solid RHS parity); active-solid on-vs-off relative difference in $[4 \times 10^{-3}, 2 \times 10^{-2}]$ (live state $[5 \times 10^{-3}, 2 \times 10^{-2}]$) and yield-active yield-on vs yield-off relative difference $\ge 10^{-5}$ at every state (live state $\ge 5 \times 10^{-5}$).
    - Test id: `tests/test_rheology_solver_wiring_smoke.py::test_rhs_numpy_jax_parity_rheology_on`
    - Command: `pytest tests/test_rheology_solver_wiring_smoke.py -k test_rhs_numpy_jax_parity_rheology_on` (add `--validation-plots` to write the plot pair)

### Round-off perturbation spread with solid rheology

**Why this check exists.** Nonlinear rheology coupling can cause numerical instability where tiny floating-point round-off errors grow exponentially. This check verifies that microscopic initial perturbations do not cause divergent trajectory spreads during planetary thermal evolution.

**What it tests.** Five perturbed initial entropy profiles $S_0^{(k)}(r) = S_0(r)\left(1 + k \cdot 10^{-12}\right)$ ($k \in \{-2, -1, 0, +1, +2\}$) are integrated forward for 100 years on the active-solid variant (`s_init = 2500 J/(kg K)`, `kappah_floor = 0.0 m^2/s`, `viscosity_solid = 1.0e18 Pa s`) and the default `src/aragog/cfg/abe_solid.toml` (`s_init = 2900 J/(kg K)`, `kappah_floor = 10.0 m^2/s`, `viscosity_solid = 1.0e21 Pa s`). The spread $\Delta T(r) = \max_k T_k(r) - \min_k T_k(r)$ over all 100 basic nodes and all 99 staggered nodes measures trajectory sensitivity:

1. Active-solid variant (`abe_solid_kappah_floor_0`): solid rheology alters final temperatures by $\max_r |T_\text{on}(r, t_\text{end}) - T_\text{off}(r, t_\text{end})| = 7.9874\text{ K}$ ($T_\text{surf} = 482.079\text{ K}$ vs $481.618\text{ K}$, relative difference at the surface $(T_\text{on,surf} - T_\text{off,surf}) / T_\text{off,surf} = 9.570 \times 10^{-4}$, relative difference normalized by peak mantle temperature $\max_r |T_\text{on} - T_\text{off}| / \max_r T_\text{off} = 2.205 \times 10^{-3}$, RHS relative difference $7.656 \times 10^{-2}$, `visc_on != visc_off` at all 100 basic nodes, and $\kappa_{h,\text{on}} \ne \kappa_{h,\text{off}}$ at 60 basic nodes). Microscopic round-off perturbations yield maximum radial spread with rheology enabled of $\max_r \Delta T_\text{on}(r) = 2.128 \times 10^{-5}\text{ K}$ ($\Delta T_{\text{on,surf}} = 2.128 \times 10^{-5}\text{ K}$, $\Delta T_{\text{on,cmb}} = 1.232 \times 10^{-9}\text{ K}$, $\max_r \Delta T_{\text{on,stag}}(r) = 2.178 \times 10^{-5}\text{ K}$) against $\max_r \Delta T_\text{off}(r) = 1.232 \times 10^{-5}\text{ K}$ ($\Delta T_{\text{off,surf}} = 1.232 \times 10^{-5}\text{ K}$, $\Delta T_{\text{off,cmb}} = 1.255 \times 10^{-9}\text{ K}$, $\max_r \Delta T_{\text{off,stag}}(r) = 1.433 \times 10^{-5}\text{ K}$). The measured ratio $\max_r \Delta T_\text{on} / \max_r \Delta T_\text{off}$ is $1.727$; the deciding bounds are taken directly from the measurement, with the active-solid spread bounded by the $3.5 \times 10^{-5}\text{ K}$ ceiling ($1.64\times$ margin over the measured basic spread).
2. Default configuration `src/aragog/cfg/abe_solid.toml`: solid rheology alters final basic temperatures by $\max_r |T_\text{on}(r, t_\text{end}) - T_\text{off}(r, t_\text{end})| = 7.5340\text{ K}$, relative difference $2.052 \times 10^{-3}$, RHS relative difference $9.789 \times 10^{-2}$, with $\max_r \Delta T_\text{on}(r) = 5.946 \times 10^{-7}\text{ K}$ and $\max_r \Delta T_\text{off}(r) = 1.089 \times 10^{-6}\text{ K}$ ($\Delta T_\text{surf} = 5.946 \times 10^{-7}\text{ K}$). A run with the solid-cell floor switch and without the viscosity law changes the temperatures by $7.485\text{ K}$. Adding the viscosity law to that run changes them by at most $0.199\text{ K}$ more. Both are maxima over the radius, so they do not add up to $7.534\text{ K}$.

**How we know the right answer.** Trajectories with rheology enabled must remain stable: their perturbation spread must not exceed the deciding bound set from the measured spread with a stated margin ($3.5 \times 10^{-5}\text{ K}$ for active solid, $2.0 \times 10^{-6}\text{ K}$ for default).

**Why it matters.** Unstable numerical behaviour causes planetary thermal evolution simulations to diverge or crash during multi-gigayear coupled runs.

![End-time temperature profiles and 5-start radial spread profiles Delta T(r)](../assets/validation/ssc_perturbed_spread.svg#only-light){ width="80%" }
![End-time temperature profiles and 5-start radial spread profiles Delta T(r)](../assets/validation/ssc_perturbed_spread_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The top panel shows end-time radial temperature profiles for rheology on and off on the active-solid variant. The bottom panel shows the radial perturbation spreads $\Delta T(r)$ from the stored runs. A pass means the active-solid curves with rheology on (basic and staggered nodes) stay below the dash-dot line ($3.5 \times 10^{-5}\text{ K}$) and the default curve stays below the dotted line ($2.0 \times 10^{-6}\text{ K}$). The active-solid staggered curve comes closest to its bound: its margin is $1.61\times$.

??? info "Test details"
    - Reference: 5 perturbed trajectories with `rheology.enabled = false` on the active-solid variant and default `src/aragog/cfg/abe_solid.toml` (`tests/reference/ssc_solver_wiring_benchmarks.json`, runs at $w = 0$).
    - Tolerance: $\Delta T_\text{on}(r) \le 3.5 \times 10^{-5}\text{ K}$ (margin $1.64\times$ over the measured basic spread $2.128 \times 10^{-5}\text{ K}$ and $1.61\times$ over the staggered spread $2.178 \times 10^{-5}\text{ K}$) on the active-solid variant and $\Delta T_\text{on}(r) \le 2.0 \times 10^{-6}\text{ K}$ on default, with active-solid on-vs-off relative difference $\ge 10^{-4}$.
    - Test id: `tests/test_rheology_solver_wiring.py::test_perturbed_starts_spread`
    - Command: `pytest tests/test_rheology_solver_wiring.py -k test_perturbed_starts_spread` (add `--validation-plots` to write the plot pair)

### Two-pass solid rheology RHS cost

**Why this check exists.** Solid rheology calculations execute inside the innermost loop of the differential equation solver. Redundant lookups or repeated compilation would make simulations run slowly. This check counts kernel executions and reads the stored execution times to confirm that two-pass solid rheology adds only the expected kernel calls and that the recorded JAX wall-time ratio stays below 1.5.

**What it tests.** Enabling two-pass solid rheology (`rheology.enabled = true`) reuses the basic-node solidus temperature $T_\text{sol}(P)$ already evaluated during phase lookup, skips staggered-node rheology viscosity via `defer_rheology_viscosity = True` (NumPy) and `include_rheology = False` (JAX), and calls the validation-free `_core` kernels directly inside the RHS. The test measures the call-count deltas live and reads the recorded wall times:

| Per-RHS item | Expected delta (`on - off`) | Measured `'lid'` delta (NumPy / JAX) | Measured `'local'` delta (NumPy / JAX) | Difference (`'lid'` - expected) | Reason |
|:---|:---:|:---:|:---:|:---:|:---|
| EOS lookups (solidus temperature) | `0` | `0 / 0` (`5 - 5` / `6 - 6`) | `0 / 0` | `0` | `T_sol(P)` is cached on basic nodes during phase evaluation and reused without extra EOS lookups. |
| `compute_arrhenius_viscosity` | `+2` | `+2 / +2` | `+1 / +1` | `0` | In `'lid'` mode: `1` vector call on $N_b$ basic nodes in phase evaluation plus `1` scalar call at $(T_i, P_i)$ inside `_compute_stagnant_lid_state_core` (`+2`). In `'local'` mode: `1` vector call on $N_b$ basic nodes (`+1`). |
| `compute_yield_stress` | `+2` | `+2 / +2` | `+1 / +1` | `0` | In `'lid'` mode: `1` vector call on $N_b$ basic nodes in phase evaluation plus `1` scalar call at $P_\text{lid,base}$ inside `_compute_stagnant_lid_state_core` (`+2`). In `'local'` mode: `1` vector call on $N_b$ basic nodes (`+1`). |
| `compute_stagnant_lid_state` | `+1` | `+1 / +1` | `0 / 0` | `0` | In `'lid'` mode: `1` call per RHS between Pass 1 (unyielded probe) and Pass 2 (`+1`). In `'local'` mode: active when `stress_closure_mode == 'lid'` (`0`). |
| `compute_effective_viscosity` | `+1` | `+1 / +1` | `+1 / +1` | `0` | `1` vector call on $N_b$ basic nodes in Pass 2 (`+1` in both `'lid'` and `'local'` modes). |
| `viscous_mixing_length_factor` | `+2` | `+2 / +2` | `+2 / +2` | `0` | Relative to `rheology.enabled = false` (`0` calls), Pass 1 (`theta = None`) and Pass 2 (`theta = lid_state['theta']` in `'lid'` mode, `None` in `'local'` mode) each invoke `_viscous_mixing_length_factor_core` once, giving `+2` calls per RHS in both NumPy and JAX. |

Each wall time is the minimum over 7 blocks of 1000 RHS evaluations on the 100-basic-node `src/aragog/cfg/abe_solid.toml` mesh (`tests/reference/ssc_solver_wiring_benchmarks.json`). The JIT-compiled JAX RHS wall-time ratio is $1.260\times$ in `'lid'` mode ($646.82\,\mu\text{s}$ vs $513.27\,\mu\text{s}$ per call) and $1.027\times$ in `'local'` mode ($527.22\,\mu\text{s}$ vs $513.27\,\mu\text{s}$ per call). The bound of $1.5\times$ applies to this recorded ratio: the test and the generator's `--check` read it from the stored benchmark, so a slowdown of the code is detected only when the benchmark is regenerated. It is not a performance target. On the eager NumPy path, the two-pass RHS wall-time ratio is $1.685\times$ in `'lid'` mode ($2402.31\,\mu\text{s}$ vs $1425.36\,\mu\text{s}$) and $1.150\times$ in `'local'` mode ($1639.43\,\mu\text{s}$ vs $1425.36\,\mu\text{s}$). The generator's `--check` accepts NumPy ratios in $[0.8, 2.5]$. The test sets no bound on them.

**How we know the right answer.** The expected call numbers come directly from code design: Pass 1 calculates unyielded convection and Pass 2 applies lid geometry and yielding. Wall times are measured by the benchmark generator against identical runs with rheology disabled and stored in the JSON; the test reads them.

**Why it matters.** Coupled planetary simulations run tens of thousands of solver steps. In the recorded benchmark, the JAX ratio of $1.260$ in `'lid'` mode means that solid-state convection adds about $26\%$ to the cost of the right-hand side. The ratios depend on the machine load at generation time. The test checks the recorded benchmark, so a new measurement needs a regeneration of the benchmark file.

![Per-RHS kernel call-count deltas and wall-time ratios](../assets/validation/ssc_rhs_cost.svg#only-light){ width="80%" }
![Per-RHS kernel call-count deltas and wall-time ratios](../assets/validation/ssc_rhs_cost_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The top panel shows call counts for the six kernel components. Points show expected deltas, measured NumPy deltas, and measured JAX deltas (matching across all components). The bottom panel shows wall-time ratios for JAX (solid line) and NumPy (dashed line). A pass means JAX ratios remain below the dotted guard line at $1.5$.

??? info "Test details"
    - Reference: `rheology.enabled = false` per-RHS call counts and 1000-call wall time on `src/aragog/cfg/abe_solid.toml`.
    - Tolerance: per-RHS call-count deltas $(0, +2, +2, +1, +1, +2)$ in `'lid'` mode and $(0, +1, +1, 0, +1, +2)$ in `'local'` mode on both NumPy and JAX; JIT-compiled JAX wall-time ratio $\le 1.5$ (minimum over 7 blocks of 1000 calls, read from the stored benchmark).
    - Test id: `tests/test_rheology_solver_wiring.py::test_rhs_call_counts_and_cost`
    - Command: `pytest tests/test_rheology_solver_wiring.py -k test_rhs_call_counts_and_cost` (add `--validation-plots` to write the plot pair)

## Running the verification suite

The standalone suite uses `pytest`:

```sh
# Run the entire suite
pytest tests/

# Run a specific category
pytest tests/test_entropy_pytest.py
pytest tests/test_entropy_verification.py
pytest tests/test_jax_entropy.py

# Mark-filtered subsets
pytest -m unit tests/             # unit tests only
pytest -m smoke tests/            # smoke tests only
```

The standard installation includes CVODE. Some tests also require the SPIDER-format EOS table directory; they look in `ARAGOG_TEST_EOS_DIR`, then in `$FWL_DATA/aragog/spider_eos`, then in a parity cache next to the repository (`tests/conftest.py`), and skip when none of them exists.

## Physical constraints checked

The solver tests assert the following physical invariants:

1. **Temperature positivity.** $T > 0$ everywhere at all integration times. EOS lookups outside the table are held at the table edge. A call that accepts a state outside the table fails; with the solid rheology off, up to 10⁻³ J/kg/K past the table end is allowed. For tables with `valid_mask_*.dat` files, `eos_domain_check = "raise"` also stops the run where the lookups leave the valid window by more than `eos_domain_tolerance_cells` (default 5 cells of the table).
2. **Melt fraction bounds.** $0 \le \phi \le 1$ at every staggered node, by the clip.
3. **Pressure positivity and monotonicity.** $P(r)$ is positive and decreases monotonically from CMB to surface.
4. **Entropy gradient continuity.** $\partial S/\partial r$ and the resulting fluxes are $C^0$ through the solidus and liquidus crossings (the smoothing functions enforce this).
5. **Energy conservation.** Within the integrator tolerance, $\Delta E_\mathrm{th}$ matches the time-integrated boundary fluxes plus internal heating sources.
6. **Mass conservation.** Total mantle mass is preserved under gravitational separation and chemical mixing (the segregation flux is divergence-free in mass).

## Phase-boundary rate controller verification

### What this section checks

This section verifies the event-driven phase-boundary rate controller (`phase_boundary_cap = "rate"`).
The controller regulates time steps in the CVODE solver near phase boundaries (solidus and liquidus) and during solid mantle cooling.
We verify the temperature accuracy of rate segmentation against a high-resolution reference ($1\text{ yr}$ steps at rtol $10^{-10}$): the bound is $2 \times 10^{-4}\text{ K}$ for the 4 accuracy cases and $1.3 \times 10^{-4}\text{ K}$ for the later cases that compare with this reference.
Tolerances in this section are given as the relative tolerance rtol.
The solver keeps the absolute tolerance atol at $10^{-8}$ or above, in the unit of each state entry.
It multiplies atol by 10 when the mean melt fraction at the start of a call is at most 0.01.
A case states where it sets atol another way.
We also report the round-off envelope of the controller cases and verify non-stalling behavior during mantle solidification; 2 coupled PROTEUS cases compare runs with and without the rules of the controller.
The cases below evaluate accuracy, stiff-zone boundary landing, post-solidification stepping, and coupled behavior.

### Accuracy of event-driven rate segmentation at phase boundaries

**Why this check exists.**
Near phase boundaries, latent heat release causes sharp changes in effective heat capacity.
If time steps are too large near a phase boundary, the numerical integrator incurs large local truncation errors or step rejections.

**What it tests.**
Four test cases (Cases A, B, C, D) cover two core boundary conditions and 16 to 24 nodes.
Cases A, C and D start in the mushy zone; Case B starts $230\text{ J/(kg K)}$ above the liquidus.
Cases A, B and D use the smoothing width $w = 0.01$, Case C uses $w = 0$.
The test compares the temperature profile $T(r)$ from `phase_boundary_cap = "rate"` at rtol $10^{-8}$ against a high-resolution reference (`phase_boundary_cap = "fixed"` at rtol $10^{-10}$, with a $1\text{ yr}$ ceiling on `max_step` in every CVODE solve).

**How we know the right answer.**
A $1\text{ yr}$ ceiling on `max_step` at rtol $10^{-10}$ resolves the phase boundaries.
The `rate` run at rtol $10^{-10}$ ends within $2.6 \times 10^{-6}\text{ K}$ of this reference in every case (6 starts each that differ by a relative $10^{-10}$).

**Why it matters.**
Accurate temperatures near phase boundaries set the timing and depth of magma ocean crystallization in planetary evolution models.

??? info "Test details"
    - Reference: $1\text{ yr}$ ceiling on `max_step` at rtol $10^{-10}$
    - Tolerance: $\max_i |T_{\text{rate}, 10^{-8}, i} - T_{\text{fixed}, 10^{-10}, i}| \le 2 \times 10^{-4}\text{ K}$ for each of 6 starts that differ by a relative $10^{-10}$ (smallest and largest error observed: Case A $2.4 \times 10^{-6}$ and $1.0 \times 10^{-5}\text{ K}$, Case B $1.6 \times 10^{-4}\text{ K}$ for all starts, Case C $1.5 \times 10^{-6}$ and $2.5 \times 10^{-6}\text{ K}$, Case D $2.4 \times 10^{-6}$ and $2.8 \times 10^{-5}\text{ K}$)
    - Test id: V1 (rate segmentation accuracy): the command below; no pytest case runs it
    - Command: `ARAGOG_TEST_EOS_DIR=... python tools/verification/run_phase_boundary_cap_accuracy.py --check --starts=6`

### Stiff-zone boundary landing under slow cooling

**Why this check exists.**
When a cell cools slowly near the boundary, its cooling rate $|\dot{S}|$ can approach zero while the distance to the boundary remains small.
Without a floor on the effective progress distance, the step cap could collapse to the $1\text{ yr}$ minimum step bound, causing many tiny steps.

**What it tests.**
A 12-node column on the CI test table cools for $15\,000\text{ yr}$ under a prescribed surface flux $F = 20\text{ W/m}^2$, with `matprop_smooth_width` $= 0$, so that the stiff-zone half-width is $\delta = 10\text{ J/(kg K)}$.
Cells 4 and 5 start $11$ and $12.5\text{ J/(kg K)}$ above the solidus, just outside the stiff zone; the other cells start $15\text{ J/(kg K)}$ below it, off the edge of the stiff zone.
This case checks the step controller only; it is not a model of a planet.
The flux is chosen for the entropy range of the CI test table.
The stiff-zone landing rule ($d_{\text{eff}} = \max(d_{\text{near}}, 0.5\,\delta)$) sets the step while these cells land on the solidus.
The tool counts the slow-landing segments: segments whose step is set by a cell closer than $0.5\,\delta$ to a boundary, with its rate (floored at the mass-weighted mean rate) below $0.05\,\delta$ per year.

**How we know the right answer.**
The reference solve uses $1\text{ yr}$ steps at rtol $10^{-10}$ with a physical atol of at most $10^{-10}$ (set through `solver._atol_sf`).
The error is the largest temperature difference to the reference at the end.
Five starts with relative round-off perturbations of $10^{-12}$ give the round-off envelope $\Delta_{\text{pert}}$, the largest difference to the unperturbed run.
The error and $\Delta_{\text{pert}}$ are separate numbers: the error must stay below the bound.

**Why it matters.**
Slow cooling near the solidus occurs in long runs.
Without the distance floor, a cell that starts a segment almost on its solidus limits the step to $1\text{ yr}$; the [known limit near $96\text{ Myr}$](#full-solidification-without-solver-stalling) shows one such interval in a long run.

??? info "Test details"
    - Reference: $1\text{ yr}$ steps at rtol $10^{-10}$ and physical atol at most $10^{-10}$; 5 round-off starts
    - Tolerance: $\|T_{\text{rate}}^{(0)} - T_{\text{fixed}, 10^{-10}}\|_\infty \le 1.3 \times 10^{-4}\text{ K}$ (observed: $3.23 \times 10^{-5}\text{ K}$, envelope $\Delta_{\text{pert}} = 4.4 \times 10^{-9}\text{ K}$; 224 steps in 11 segments, 4 of them slow landings; the reference takes 15002 steps). With `--check` the case also fails above 250 steps: without the distance floor it takes 272
    - Test id: V3-R3 (slow landing at the solidus): the command below; `tests/test_step_cap_validation_runs.py::test_v3_rate_run_counts_its_segments_inside_the_step_ceiling[v3_r3]` runs the rate run at $m = 0$
    - Command: `ARAGOG_TEST_EOS_DIR=... python tools/verification/run_step_cap_validation.py --case v3_r3 --check`

### Sub-solidus upper-bound relaxation and tolerance tightening

**Why this check exists.**
Once the entire mantle cools below the solidus, no phase boundary lies ahead in the cooling direction.
Imposing a $100\text{ yr}$ step ceiling on sub-solidus cooling slows down computation.
Removing the $100\text{ yr}$ ceiling without tightening tolerances could degrade solution accuracy.

**What it tests.**
A 12-node column on the CI test table cools for $200\,000\text{ yr}$ under a prescribed surface flux $F = 200\text{ W/m}^2$, with `matprop_smooth_width` $= 0$.
Every cell starts at the solidus entropy of the top cell plus $5\text{ J/(kg K)}$: the top cell starts above its solidus, the deeper cells start $306$ to $485\text{ J/(kg K)}$ below theirs.
This case checks the step controller only; it is not a model of a planet.
The flux is chosen so that every cell stays inside the entropy range of the CI test table.
A segment that starts with all cells at or below the solidus has no upper step bound; it ends where a cell passes its solidus.
Every segment that starts with all cells at or below the solidus uses the tighter tolerances $\mathtt{rtol} \le 10^{-9}$ and $\mathtt{atol} \le 10^{-8}/\text{scale}$.

**How we know the right answer.**
The reference and the round-off starts are those of the case above.
The run must stay within $1.3 \times 10^{-4}\text{ K}$ of the reference.

**Why it matters.**
Solid-state cooling after the magma ocean covers billions of years.
The relaxed step bound lets such runs finish in reasonable time; this case checks that the error stays inside the tolerance below.
The physical case for this regime is the [full solidification check](#full-solidification-without-solver-stalling): a 100-node mantle on the PALEOS low-temperature table.

**Not checked.**
A stiff-zone cell that cools at a segment start and heats inside a relaxed segment.
A segment that starts with a cell heating within $\delta$ of the solidus. No segment of this case starts that way; [Heated sub-solidus segment that ends at the solidus](#heated-sub-solidus-segment-that-ends-at-the-solidus) checks one that reaches the solidus.

??? info "Test details"
    - Reference: $1\text{ yr}$ steps at rtol $10^{-10}$ and physical atol at most $10^{-10}$; 5 round-off starts
    - Tolerance: $\|T_{\text{rate}}^{(0)} - T_{\text{fixed}, 10^{-10}}\|_\infty \le 1.3 \times 10^{-4}\text{ K}$ (observed: $7.50 \times 10^{-5}\text{ K}$ in 1033 steps, with 11 sub-solidus segments; the reference takes 200001 steps; envelope $\Delta_{\text{pert}} = 1.03 \times 10^{-6}\text{ K}$, where 2 of the 5 starts take one sub-solidus segment less and 1030 steps). With `--check` the case also fails above 1500 steps or without a segment with an infinite step bound: without the distance floor it takes 2671 steps, with the $100\text{ yr}$ ceiling kept 2083 steps and no infinite bound
    - Test id: V3-R4 (sub-solidus relaxation): the command below; `tests/test_step_cap_validation_runs.py::test_v3_rate_run_counts_its_segments_inside_the_step_ceiling[v3_r4]` runs the rate run at $m = 0$
    - Command: `ARAGOG_TEST_EOS_DIR=... python tools/verification/run_step_cap_validation.py --case v3_r4 --check`

### Heated sub-solidus segment that ends at the solidus

**Why this check exists.**
A segment that starts with every cell at or below the solidus has no $100\text{ yr}$ step ceiling, and the step rule is read only at the start of a segment.
A cell that heats and passes its solidus inside such a segment would melt with the large step ceiling and the tight sub-solidus tolerances.
Without the solidus root this case fails: the run stays one segment without the $100\text{ yr}$ ceiling.

**What it tests.**
A 12-node column (11 cells) on the CI test table is heated through its surface by $400\text{ W/m}^2$ for $10\,000\text{ yr}$, with `convective_threshold` $= 0$.
The default `matprop_smooth_width` $= 0.01$ sets the stiff-zone half-width $\delta = 251.8\text{ J/(kg K)}$.
The top cell starts $2\text{ J/(kg K)}$ below its solidus, closer than $0.5\,\delta$; the other cells start $300\text{ J/(kg K)}$ below theirs.
This case checks the step controller only; it is not a model of a planet.
The first segment must have a step ceiling (`max_step`) above $100\text{ yr}$ and end at the solidus root, an event that CVODE watches during the segment.
The next segment starts with the top cell just above its solidus, so its step ceiling is at most $100\text{ yr}$ and it uses the caller's tolerances.
The case checks this segment structure; its largest CVODE step before the solidus is $135\text{ yr}$, so the accuracy of much longer steps is the [next case](#long-steps-while-a-cell-heats-to-the-solidus).

**How we know the right answer.**
The reference solve uses $1\text{ yr}$ steps (`phase_boundary_cap = 'fixed'`) at rtol $10^{-10}$ and a physical atol of $10^{-10}$.
A $1\text{ yr}$ step at rtol $10^{-10}$ resolves the solidus crossing on its own, so the reference does not depend on the step controller.
The error is the largest temperature difference to the reference over the output times that both runs share.
Five starts with relative round-off perturbations of $10^{-12}$ give the round-off envelope $\Delta_{\text{pert}}$, the largest difference of a perturbed run from the unperturbed run.
The bound is the $1.3 \times 10^{-4}\text{ K}$ of the sub-solidus case above.

**Why it matters.**
A cooled mantle can heat and melt again; once a cell melts, the solver must return to the $100\text{ yr}$ ceiling.
The temperatures alone do not show it: without the solidus root this case still meets the bound at the end ($9.75 \times 10^{-5}\text{ K}$), so the segment structure is checked by itself.

![Entropy of the top cell above its solidus against time, for the rate run and the 1 yr reference](../assets/validation/rate_cap_subsolidus_solidus_root.svg#only-light){ width="70%" }
![Entropy of the top cell above its solidus against time, for the rate run and the 1 yr reference](../assets/validation/rate_cap_subsolidus_solidus_root_dark.svg#only-dark){ width="70%" }

**How to read the plot.**
The horizontal axis is time in years, linear up to $100\text{ yr}$ and logarithmic above.
The vertical axis is the entropy of the top cell minus its solidus entropy; the top cell is partly molten above the line at zero.
The solid line is the $1\text{ yr}$ reference, the dashed line the rate run; the dots are the segment starts.
The first dot lies $2\text{ J/(kg K)}$ below the line at zero; the second lies on it, where the solidus root ends the first segment.
A pass shows the two lines on top of each other and a segment start at zero; a run without the root also gives two such lines, but no dot at zero.

**Known limit: start gap and heat flux.**
Over start gaps of 0, 0.5, 2 and $10\text{ J/(kg K)}$ and heat fluxes of 200 and $800\text{ W/m}^2$, the error over time is $4.67 \times 10^{-5}$ to $1.39 \times 10^{-4}\text{ K}$.
At a start gap of $0.5\text{ J/(kg K)}$ it is above the bound: $1.39 \times 10^{-4}\text{ K}$ at $2659\text{ yr}$, long after the solidus root at $76.5\text{ yr}$ (at the end $8.27 \times 10^{-5}\text{ K}$).
The error comes from the mushy segment after the root, which runs at the caller's rtol $10^{-8}$, as every mushy segment does.
The code without the solidus root integrates this whole call at rtol $10^{-9}$, because its only segment starts sub-solidus.

**Known limit: a heated cell that stays below the solidus.**
With the top cell 80, 100 or 120 J/(kg K) below its solidus, the run stays sub-solidus and the error over time is $2.90 \times 10^{-4}$, $3.44 \times 10^{-4}$ and $3.52 \times 10^{-4}\text{ K}$.
The code without the relaxed step ceiling gives the same end temperatures, so the ceiling does not cause these errors.
The sub-solidus tolerance rtol $10^{-9}$ does: with the rate run at rtol $10^{-10}$ the error at 100 J/(kg K) falls to $2.74 \times 10^{-5}\text{ K}$.

**Not checked.**
The same case on the PALEOS low-temperature table; this case uses the CI test table.

??? info "Test details"
    - Reference: $1\text{ yr}$ steps at rtol $10^{-10}$ and a physical atol of $10^{-10}$; 5 round-off starts $S_0 (1 + m \cdot 10^{-12})$, $m = -2, \dots, 2$
    - Tolerance: $\max_t \|T_{\text{rate}} - T_{\text{fixed}, 10^{-10}}\|_\infty \le 1.3 \times 10^{-4}\text{ K}$ over the shared output times (observed: $7.60 \times 10^{-5}\text{ K}$, $5.83 \times 10^{-5}\text{ K}$ at the end; 118 steps in 2 segments; the first segment has a step ceiling of $1915\text{ yr}$ and ends at the solidus root at $304.9\text{ yr}$; the reference takes 10002 steps; envelope $\Delta_{\text{pert}} = 5.9 \times 10^{-9}\text{ K}$)
    - Test id: `tests/test_phase_boundary_cap.py::test_rate_mode_ends_a_subsolidus_segment_at_the_solidus`
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_phase_boundary_cap.py -k test_rate_mode_ends_a_subsolidus_segment_at_the_solidus` (add `--validation-plots` to write the plot pair); the numbers of this case and of its known limits: `python tools/verification/run_subsolidus_heating_cases.py --case heated --check`, `--case sweep` and `--case limit`

### Long steps while a cell heats to the solidus

**Why this check exists.**
The relaxed step ceiling saves time only when CVODE takes steps far above $100\text{ yr}$ while a cell heats towards its solidus.
In the [case above](#heated-sub-solidus-segment-that-ends-at-the-solidus) the largest such step is $135\text{ yr}$, so it does not check the accuracy of long steps.
This case does: it fails if a step of at least $1000\text{ yr}$ is not taken before the solidus, or if the error leaves the bound.

**What it tests.**
A 12-node column (11 cells) on the CI test table starts at one temperature, with the top cell $2\text{ J/(kg K)}$ below its solidus and every other cell further below its own.
Internal heating of $10^{-8}\text{ W/kg}$ warms every cell, the surface is insulated, and the run lasts $15\,000\text{ yr}$, with `convective_threshold` $= 0$ and the default `matprop_smooth_width`.
This case checks the step controller only; it is not a model of a planet.
CVODE must take a step of at least $1000\text{ yr}$ before the top cell reaches its solidus; then the solidus root ends the segment, and the next segment has a step ceiling of at most $100\text{ yr}$.
The code that keeps the $100\text{ yr}$ ceiling for a heating cell within $\delta$ of the solidus cannot take such a step.

**How we know the right answer.**
The reference and the bound are those of the case above: $1\text{ yr}$ steps at rtol $10^{-10}$ and a physical atol of $10^{-10}$, and $1.3 \times 10^{-4}\text{ K}$ at every output time that both runs share.

**Why it matters.**
In a long run the speed-up of a solid mantle comes from such long steps, also when a cell heats slowly towards its solidus.

![Entropy of the top cell above its solidus against time, with the CVODE step ends before the solidus](../assets/validation/rate_cap_subsolidus_long_steps.svg#only-light){ width="70%" }
![Entropy of the top cell above its solidus against time, with the CVODE step ends before the solidus](../assets/validation/rate_cap_subsolidus_long_steps_dark.svg#only-dark){ width="70%" }

**How to read the plot.**
The horizontal axis is time in years; the vertical axis is the entropy of the top cell minus its solidus entropy.
The solid line is the $1\text{ yr}$ reference and the dashed line the rate run.
The short vertical marks are the ends of the CVODE steps before the top cell reaches its solidus at the line at zero.
The step ends depend on the platform round-off (12 marks on macOS arm64, 13 on the Linux CI runner), so the marks come from a stored macOS arm64 run in `tests/validation/data/rate_cap_subsolidus_long_steps.json`; the test checks the long step on every platform.
A pass shows the two lines on top of each other and marks several thousand years apart.

??? info "Test details"
    - Reference: $1\text{ yr}$ steps (`phase_boundary_cap = 'fixed'`) at rtol $10^{-10}$ and a physical atol of $10^{-10}$
    - Tolerance: $\max_t \|T_{\text{rate}} - T_{\text{fixed}, 10^{-10}}\|_\infty \le 1.3 \times 10^{-4}\text{ K}$ over the shared output times, and a step of at least $1000\text{ yr}$ before the solidus (observed: $4.69 \times 10^{-7}\text{ K}$, $2.61 \times 10^{-7}\text{ K}$ at the end; largest step before the solidus $4589\text{ yr}$; solidus root at $13\,448\text{ yr}$; 28 steps against 15002 for the reference; round-off envelope $\Delta_{\text{pert}} = 2.2 \times 10^{-6}\text{ K}$ over 5 starts $S_0 (1 + m \cdot 10^{-12})$, so the error lies inside the round-off spread)
    - Test id: `tests/test_phase_boundary_cap.py::test_rate_mode_takes_long_steps_while_a_cell_heats_to_the_solidus`
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_phase_boundary_cap.py -k test_rate_mode_takes_long_steps_while_a_cell_heats_to_the_solidus` (add `--validation-plots` to write the plot pair); the numbers: `python tools/verification/run_subsolidus_heating_cases.py --case long_steps --check`; the stored marks: add `--step-ends tests/validation/data/rate_cap_subsolidus_long_steps.json`

### Steps after a sudden change of the state

**Why this check exists.**
After a sudden change the rates are high for a short time, and the solver starts with a step limit near $1\text{ yr}$.
If the limit never grows, a long call takes one step per year.
If it grows too fast, the temperatures drift away from the right answer.

**What it tests.**
A 12-node mushy column loses $10^4\text{ W/m}^2$ at its surface for $100\text{ yr}$.
Then the entropy of its top cell drops by $5\text{ J/(kg K)}$ at once, and the run continues for $4000\text{ yr}$.
The limit must double at $800$, $1600$ and $3200\text{ yr}$, the times at which $1/400$ of the time since the change reaches $2$, $4$ and $8\text{ yr}$.
Steps as long as the limit would number $800 + 400 + 400 + 100 = 1700$ instead of $4000$.
CVODE takes some shorter steps in both runs, so the test checks the difference of $2300$.
More tests in the same file check the limit when the cooling speeds up, and 3 kinds of calls that must not change at all: a call that starts at $90\text{ yr}$ or more, a call that ends before the first raise, and a call whose rates permit no raise.

**How we know the right answer.**
The times and the number of saved steps follow from the rule by hand.
The temperatures come from the same column with a $1\text{ yr}$ limit for the whole call and an rtol of $10^{-9}$.
The surface flux is prescribed, so the column must lose $4 \pi R^2 F t$ through its surface.

**Why it matters.**
In a coupled PROTEUS run each new mesh or surface flux is such a change, so this limit sets both the cost and the error of the next call.

![CVODE step and temperature error against the time since a sudden change, with a fixed limit and with the limit that follows the state](../assets/validation/rate_cap_steps_after_a_change.svg#only-light){ width="70%" }
![CVODE step and temperature error against the time since a sudden change, with a fixed limit and with the limit that follows the state](../assets/validation/rate_cap_steps_after_a_change_dark.svg#only-dark){ width="70%" }

**How to read the plot.**
The horizontal axis is the time since the change in years.
The upper panel shows the length of the CVODE steps in years; the dotted line is $1/400$ of the time, or $1\text{ yr}$ if that is larger.
A pass shows a red staircase that stays below the dotted line.
The lower panel shows the largest temperature error over the depth in kelvin, in the same colours.
Up to $800\text{ yr}$ both runs take the same steps, so the short peak at the start, the sudden change itself, belongs to both.
From $800\text{ yr}$ on both curves must stay below the dashed tolerance line. The test also checks the error at the 3 raises, which the plot does not mark.
The drawn points come from a stored run, because the step positions and errors near round-off differ between platforms; the test itself checks the live run.

??? info "Test details"
    - Reference: closed form of the raise times and the saved steps; $1\text{ yr}$ steps at rtol $10^{-9}$ for the temperatures. The 2 compared runs use rtol $10^{-6}$. All 3 runs use a Newton coefficient of $10^{-4}$ and a new linear solver setup in each step, so that the limit sets the step
    - Tolerance: raise times $10^{-3}\text{ yr}$, steps saved $2300 \pm 2\,\%$, $\|T - T_{\text{ref}}\|_\infty < 10^{-5}\text{ K}$ at the 3 raises and at the output times from $800\text{ yr}$ on, equal states bit by bit before. The surface heat equals $4 \pi R^2 F t$ to $10^{-12}$. The heat error is the difference between the change of the heat content and this heat, divided by this heat. With $1\text{ yr}$ steps the round-off picks the order, so the bound is the error of order 1, $\frac{\Delta t}{2} \left|\frac{\mathrm{d}}{\mathrm{d}t} \ln \sum_i m_i T_i\right| = 1.5 \times 10^{-7}$ for cells of mass $m_i$ and temperature $T_i$ (observed $1.1 \times 10^{-7}$). With the growing limit the heat error can be at most $10^{-8}$ larger than with $1\text{ yr}$ steps (observed $3.7 \times 10^{-8}$, which is smaller)
    - Test id: `tests/test_step_limit_smoke.py::test_steps_after_a_sudden_change_follow_the_closed_form_count`
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_step_limit_smoke.py` (add `--validation-plots` to write the plot pair and the drawn solver points in `tests/validation/data/rate_cap_steps_after_a_change.json`)

**Why the growing limit needs order 2.**
The rule has two parts: the limit grows with the time since the change, and the solver keeps CVODE at order 2 while the limit sets the steps ([Why the solver keeps order 2 at the limit](../Explanations/phi_step_cap_rationale.md#why-the-solver-keeps-order-2-at-the-limit)).
The first part alone is not accurate enough.
The steps then have the same length, and round-off decides whether CVODE takes them at order 1 or at order 2.
Runs that start from almost the same state can then end with very different errors.
The table shows this for 3 stored calls of coupled PROTEUS runs, each repeated from 5 starts that differ only by round-off.
The error is the largest absolute difference over the cells between the cell temperatures at the end of the call and those of the same call with $1\text{ yr}$ steps and 10 times smaller tolerances. The table gives the smallest and largest value over the 5 starts.
The last column gives the steps with a $1\text{ yr}$ limit at the tolerances of the run: for the first 2 calls from the unchanged start, for the third the range of this call in 5 coupled runs that differ only by round-off.
The accepted error for these calls is $2 \times 10^{-6}\text{ K}$.

| Stored call | Error with the growing limit alone [K] | Error with order 2 kept [K] | Steps with order 2 kept | Steps with the $1\text{ yr}$ limit |
|---|---|---|---|---|
| GJ 9827 d, $100\text{ kyr}$ | $1.5 \times 10^{-6}$ to $7.5 \times 10^{-6}$ | $3.3 \times 10^{-8}$ to $4.7 \times 10^{-8}$ | 3981 to 3984 | 100 342 |
| 1 Earth mass, $4\text{ kyr}$ | $3.6 \times 10^{-7}$ to $3.2 \times 10^{-5}$ | $3.4 \times 10^{-7}$ to $4.1 \times 10^{-7}$ | 1831 to 1833 | 4117 |
| 1 Earth mass, $58.6\text{ kyr}$ | $2.2 \times 10^{-7}$ to $2.1 \times 10^{-5}$ | $5.7 \times 10^{-8}$ to $6.1 \times 10^{-8}$ | 3363 to 3364 | 58 717 to 58 726 |

The limit also grows in 4 more stored calls of $4\text{ kyr}$, repeated from 3 starts each.
Their accepted error is $10^{-5}\text{ K}$, the tolerance of the test above. In 3 of them it is met:

- 0.5 Earth masses, mean melt fraction $0.05$: $7.5 \times 10^{-8}$ to $9.2 \times 10^{-8}\text{ K}$.
- 1 Earth mass, mean melt fraction $0.05$: $1.8 \times 10^{-7}$ to $2.4 \times 10^{-7}\text{ K}$.
- 1 Earth mass, mean melt fraction $0.17$ with melt at every depth: $2.4 \times 10^{-6}$ to $5.0 \times 10^{-6}\text{ K}$. The $1\text{ yr}$ limit gives $8.5 \times 10^{-7}$ to $9.4 \times 10^{-7}\text{ K}$ there.

The fourth call, 10 Earth masses at a mean melt fraction of $0.76$, does not meet it, with or without the growing limit: the error is $3.8 \times 10^{-2}$ to $4.0 \times 10^{-2}\text{ K}$ with it and $3.7 \times 10^{-2}$ to $5.7 \times 10^{-2}\text{ K}$ without it.
Without the growing limit the error is still small when the first segment ends at $1342\text{ yr}$; it builds up afterwards, where the rates permit steps of up to $100\text{ yr}$.

The stored states are not part of the test suite. Three tests in `tests/test_cvode.py` check the order: `test_order_can_change_at_the_largest_step` and `test_a_forcing_in_phase_with_the_limit_keeps_order_two` on equations with a known solution, and `test_every_step_sets_the_limit_and_the_growth_bounds` from 200 different starts.

### Crossing a phase boundary after the limit has grown

**Why this check exists.**
The rates change sharply where a cell starts or stops melting.
A step of up to $100\text{ yr}$ could pass such a zone in one stride, and the solver would never see it.

**What it tests.**
A 12-node column gets a short cooling pulse, so the call starts with a $1\text{ yr}$ limit. It then cools slowly for $42\text{ kyr}$, and the limit grows to $99\text{ yr}$.
Around this time the cooling speeds up smoothly, to about 1000 times its former rate, and the column crosses the solidus, or in a second run the liquidus.
Near the boundary the cooling slows down smoothly, over a scale of $5\text{ J/(kg K)}$, and is 20 times slower at the boundary itself; this holds the column there for some decades.
The test uses 4 start distances for each boundary, because the steps then land at different places.

**How we know the right answer.**
The cooling is prescribed: $\mathrm{d}S/\mathrm{d}t = -r(t)\, w(S - S_b)$. Here $S_b$ is the entropy of a cell at the boundary, $r > 0$ is the loss rate in J/(kg K) per year, and $w$ is the share of this rate at the distance $S - S_b$ from the boundary.
Time and entropy separate, so

$$
\int_{S(t)}^{S(0)} \frac{\mathrm{d}S}{w(S - S_b)} = \int_0^t r(u)\,\mathrm{d}u .
$$

The right side is known in closed form.
The test sums the left side on a grid of $0.001\text{ J/(kg K)}$ and reads $S(t)$ from it, without the solver.

**Why it matters.**
A run that misses such a zone solidifies too early, and its heat loss is wrong from there on.

![Entropy above the solidus and above the liquidus against time, from the integral and from CVODE with and without the events that end a segment](../assets/validation/rate_cap_crossing_after_a_raise.svg#only-light){ width="70%" }
![Entropy above the solidus and above the liquidus against time, from the integral and from CVODE with and without the events that end a segment](../assets/validation/rate_cap_crossing_after_a_raise_dark.svg#only-dark){ width="70%" }

**How to read the plot.**
The horizontal axis is the time in years since the cooling speeds up.
The vertical axis is the entropy above the solidus (top) and above the liquidus (bottom) in J/(kg K); the dashed line is the boundary.
The calls start $42\text{ kyr}$ earlier, $230\text{ J/(kg K)}$ above the boundary in both panels.
The line is the integral above, with an almost flat part where the cooling is slow.
The red points should lie on the line. The test checks the end state and the time of the crossing for every cell and all 4 start distances; the plot shows one of them.
The yellow squares show the same run when the limit cannot fall and no segment ends near a boundary: a long step jumps over the flat part, and the column is then about $59\text{ J/(kg K)}$ too cold.
Whether this happens depends on where the steps land, so only some start distances give the jump; the test runs 8 of them for each boundary without the events.
The drawn points come from a stored run; the test itself checks the live run.

**Known limit.**
A layer of slow cooling that is much narrower than the stiff zone fits inside one step, with or without the growing limit.
At the default smoothing width, a layer with a half-width of $2.5\text{ J/(kg K)}$ was passed in one step in tests, and one of $5\text{ J/(kg K)}$ was not.

??? info "Test details"
    - Reference: the prescribed cooling above, with a closed form in time and a numerical integral in entropy
    - Tolerance: end state $0.1\text{ J/(kg K)}$ (observed $0.012$ at the solidus, $0.040$ at the liquidus), time of the crossing $0.05\text{ yr}$ (observed $0.006$ and $0.015\text{ yr}$); at each boundary at least 1 run without the events must be wrong by more than $30\text{ J/(kg K)}$
    - Test id: `tests/test_step_limit_smoke.py::test_no_step_jumps_over_a_zone_at_a_phase_boundary`
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_step_limit_smoke.py -k jumps_over` (add `--validation-plots` to write the plot pair and the drawn solver points in `tests/validation/data/rate_cap_crossing_after_a_raise.json`)

### Full solidification without solver stalling

**Why this check exists.**
A 100-node run must stay cheap through the slow final stages of solidification.
With stagnant-lid rheology (`rheo_on`), deep cells stay close to the phase boundary for hundreds of millions of years.
If the controller ties the step to their small distance from the boundary, the step size collapses.
Without rheology (`rheo_off`), the mantle is fully solid after about $0.1\text{ Myr}$.
A $100\text{ yr}$ step ceiling would then need about $10^6$ steps to reach $107.575\text{ Myr}$.
The code without the rules near and below the solidus stops after $10^5$ steps in one output interval (`solver.max_steps`).
Those 2 runs store their time once every 1000 right-hand-side evaluations, and each stops after its last stored time.
The check uses these last stored times as stall points: $83.684\text{ Myr}$ with rheology and $107.575\text{ Myr}$ without it.

**What it tests.**
A 100-node mantle on the PALEOS low-temperature equation of state tables cools from $S_0 = 3165.90\text{ J/(kg K)}$ under a grey-body surface ($T_{\text{eq}} = 273\text{ K}$), once with stagnant-lid rheology (`rheo_on`, until full solidification, $\phi_{\max} = 0$) and once without it (`rheo_off`, to $120\text{ Myr}$).

**How we know the right answer.**
Each run must pass its stall point and reach $\phi_{\max} = 0$ with status 0.
Its entropy must stay inside the table.

**Why it matters.**
Long planetary evolution runs require robust integration from magma ocean through complete mantle solidification into solid-state convection.

**Known limit.**
The `rheo_on` run stops at full solidification; the `rheo_off` run stops at $120\text{ Myr}$.
Neither run integrates to $10^9\text{ yr}$.
The `rheo_on` run installs the JAX CVODE factory, as coupled PROTEUS runs do.

**Known limit: accuracy near $96\text{ Myr}$.**
In the `rheo_on` run, the second cell from the top sits about $10^{-10}\text{ J/(kg K)}$ below its solidus near $96\text{ Myr}$ while it still cools.
Without the rules near and below the solidus, this small distance limits the step to $1\text{ yr}$.
The stiff-zone landing rule floors the distance at $0.5\,\delta$, so the step can grow to $100\text{ yr}$.
From $96.08$ to $96.54\text{ Myr}$ the run takes $4598$ steps instead of $459\,767$.
At rtol $= 10^{-9}$, the temperature at the end of this interval then differs by up to $8.4 \times 10^{-4}\text{ K}$ from the run without these rules (at rtol $10^{-9}$ and $10^{-10}$ that run gives the same state bitwise). The two runs end $9.3\text{ yr}$ apart; the comparison moves one end state to the time of the other with its own $\mathrm{d}S/\mathrm{d}t$ (first- and second-order steps agree; without the shift the difference is $6.1 \times 10^{-4}\text{ K}$).
At rtol $= 10^{-10}$ to $10^{-12}$ (atol stays at $10^{-7}$ by the convention above), the result changes by less than $5.5 \times 10^{-7}\text{ K}$ and stays within $4.3 \times 10^{-6}\text{ K}$ of the run without these rules.
The difference at $10^{-9}$ is thus an integration error of the larger steps.
From $96$ to $99\text{ Myr}$, the run stays $2.2$ to $2.8 \times 10^{-3}\text{ K}$ from the mean of 5 runs at rtol $= 10^{-10}$.
This is up to 2.9 times the spread of those 5 runs.
The offset is already $2.8 \times 10^{-3}\text{ K}$ at $96.08\text{ Myr}$, before the interval above.
At $100.9$ and $103.5\text{ Myr}$ the offset is inside the spread again.

??? info "Test details"
    - Reference: Stall points at the last stored times, $83.684\text{ Myr}$ (`rheo_on`) and $107.575\text{ Myr}$ (`rheo_off`)
    - Tolerance: Each run passes its stall point and reaches $\phi_{\max} = 0$ with status 0; the entropy stays inside the table
    - Test id: V4 (full solidification): the commands below; `tests/test_step_cap_validation_runs.py::test_v4_rheo_on_runs_with_the_jax_factory` runs $10\text{ yr}$ of the `rheo_on` path on the CI test table
    - Command: `python tools/verification/run_step_cap_validation.py --case v4_rheo_off --eos-dir <PALEOS low-T table directory> --check`; the same with `--case v4_rheo_on`

### Coupled planetary evolution under super-solidus conditions

**Why this check exists.**
Coupling Aragog to the PROTEUS framework exchanges heat fluxes and boundary temperatures with the atmosphere model (JANUS).
The rules of the controller act only in a call that arms the rate cap: a call that starts within the arming margin of the liquidus or the solidus, or in the mushy band.
A coupled run that stays far above the liquidus must therefore give the same state with and without the rules.

**What it tests.**
PROTEUS couples Aragog and JANUS for 5 iterations from $T_{\text{surf}} = 4000\text{ K}$ (the PROTEUS default of `planet.tsurf_init`).
The run stays above the solidus ($\Phi_{\text{global}} = 1$ at the end).

**How we know the right answer.**
The end state is bitwise equal to that of the same run without the rules of the controller near and below the solidus.
This holds for the 9 tracked helpfile columns and for the staggered temperature and entropy profiles.

**Why it matters.**
This case checks that a coupled run above the liquidus gives the same state with and without the rules.

**Not checked.**
How many calls of this run arm the rate cap (not measured).
A coupled run that cools through the liquidus, where the stiff-zone landing rule acts above the solidus (see the effect on the second accuracy case in [the energy equation](../Explanations/energy_equation.md)).

??? info "Test details"
    - Reference: The same coupled run with the Aragog commit without the rules of the controller near and below the solidus
    - Tolerance: Bitwise equality of `Time`, `T_magma`, `T_surf`, `F_int`, `F_atm`, `Phi_global`, `M_mantle_liquid`, `M_mantle_solid`, `R_int` and the staggered profiles
    - Test id: V5 (coupled run above the solidus): the commands below; `tests/test_compare_v5_runs.py` tests the comparison
    - Config: `tools/verification/data/v5_aragog_janus.toml`; its header records the PROTEUS commit of the case and the Aragog commit of the second run
    - Command: `proteus start --offline -c tools/verification/data/v5_aragog_janus.toml` with this Aragog, then again with the Aragog commit of the config header, each run with its own output folder (set `params.out.path` in a copy of the config); then `python tools/verification/compare_v5_runs.py --case v5 RUN MAIN`. The script checks both versions against the config header and writes them to its result file

### Coupled planetary evolution crossing the solidus into the solid regime

**Why this check exists.**
When a coupled PROTEUS planet cools below the critical melt fraction into the solid regime, every cell of the interior ends up at or below its solidus.
The coupled run must cross the solidus and execute solid-state steps smoothly.

**What it tests.**
PROTEUS couples Aragog and CALLIOPE from the mushy zone ($T_{\text{surf}} = 1750\text{ K}$).
The run stops at the 3rd coupling step with a global melt fraction of zero.

**How we know the right answer.**
A strict reference integrates every CVODE call of the run with a $1\text{ yr}$ ceiling on `max_step` at rtol $10^{-10}$ and a physical atol of $10^{-10}$, so its step size and tolerances do not depend on the step controller (its segment roots still split each call).
The check compares the error of the run against that reference with the error of the same run on the Aragog code without the rules of the controller near and below the solidus.
It uses 11 columns: the 9 tracked helpfile columns and the staggered temperature and entropy profiles.
A column passes when the error of the run is not larger than that of the run without the rules, plus a round-off floor.
The floor is the largest change of a column when either run starts from $S_0 (1 \pm 10^{-12})$.

**Why it matters.**
This case measures the cost of the rules at the solidus in a coupled run: on 4 of the 11 columns the error of the run is larger than without the rules (see the known limit), and the comparison tool exits with status 1.

**Known limit.**
The run passes on 7 columns and fails on 4: `T_magma`, `T_surf`, `F_int` and `F_atm`.
Its `T_magma` error is $1.01 \times 10^{-3}\text{ K}$, against $7.5 \times 10^{-4}\text{ K}$ without the rules; the gap of $2.6 \times 10^{-4}\text{ K}$ is 7.8 times the round-off floor of $3.3 \times 10^{-5}\text{ K}$.
The fluxes show the same ratio: `F_int` $4.14 \times 10^{-2}$ against $3.07 \times 10^{-2}\text{ W/m}^2$.
For the staggered profiles the error of the run is smaller: $2.6 \times 10^{-3}\text{ K}$ against $3.3 \times 10^{-3}\text{ K}$ in temperature.
The run takes 5856 CVODE steps, the run without the rules 5336.
At rtol $10^{-11}$ the reference moves by $3.4 \times 10^{-5}\text{ K}$ in `T_magma`, and the 4 columns still fail.
Which rule causes the gap in this run is not measured; near $96\text{ Myr}$ in the [full solidification check](#full-solidification-without-solver-stalling), a gap of this kind comes from larger steps next to a cell close to its solidus.

??? info "Test details"
    - Reference: $1\text{ yr}$ ceiling on `max_step` at rtol $10^{-10}$ and physical atol $10^{-10}$ in every CVODE call; the same coupled run with the Aragog commit without the rules of the controller near and below the solidus; 4 round-off runs for the floor
    - Tolerance: On each of the 11 columns, the error against the reference is not larger than that of the run without those rules plus the round-off floor (observed: 7 columns pass; `T_magma`, `T_surf`, `F_int` and `F_atm` fail, see the known limit)
    - Test id: V5b (coupled run through the solidus): the commands below; `tests/test_compare_v5_runs.py` tests the comparison and `tests/test_step_cap_validation_tool.py` the driver
    - Config: `tools/verification/data/v5b_aragog_calliope.toml`; its header records the PROTEUS commit of the case and the Aragog commit of the second run
    - Command: `python tools/verification/run_v5b_proteus.py --output-dir RUN` with this Aragog, `--reference --output-dir REF` for the reference, `--s0-eps=1e-12 --output-dir RUN_P` and `--s0-eps=-1e-12 --output-dir RUN_M` for the floor; the same runs `MAIN`, `MAIN_P` and `MAIN_M` with the Aragog commit of the config header; then `python tools/verification/compare_v5_runs.py --case v5b RUN MAIN --reference REF --floor RUN_P RUN_M MAIN_P MAIN_M`


## The switch at zero entropy gradient

The mixing-length law turns convection on where the entropy gradient $\partial S/\partial r$ becomes negative.
By default it does so over a small width $w$ = `energy.mlt_switch_width` ($10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$) on the unstable side only, with the onset drive $x^2/(x + w)$ and the weight $r$ on the floor and on $\kappa_c$ of [Mixing-length theory](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient).
The cases below check that formula, its approach to the hard switch far from 0, the hard switch at $w = 0$, and the agreement of the NumPy and JAX code inside the switch.
In this section $x = -\partial S/\partial r$, and $a$ is the factor of the inviscid branch, $\kappa_h = a\,x^{1/2}$ with the hard switch.

### The onset law against its closed form and the hard switch

**Why this check exists.** A wrong sign, a wrong factor or a lost term in the drive or the weight changes the eddy diffusivity near every adiabatic face, and with it the heat flux of a convecting melt. A law that leaves a small eddy diffusivity on a stable face carries heat down the entropy gradient.

**What it tests.** The JAX `compute_mlt` computes $\kappa_h$ and $\kappa_c$ (the thermal and chemical eddy diffusivities) on 1301 gradients with $x$ from $-3w$ to $10w$ and on 401 gradients with $|x|$ from $10^{-3}w$ to $10^6 w$, on the inviscid and the viscous branch, with the floor off and on. Further tests check that:

- a stable face ($x \le 0$) has $\kappa_h = \kappa_c = 0$ exactly, with the floor on;
- the slope of the convective flux at $x = 0^+$ falls to 0 with $x$, so the flux is continuously differentiable at the onset;
- from $x = w$ on, $\kappa_h$ and $\kappa_c$ are the hard-switch values times $(x/(x + w))^{p}$, with $p = 1/2$ on the inviscid and 1 on the viscous branch, on the JAX and on the NumPy path;
- the derivative of $\kappa_c$ by automatic differentiation equals a central difference inside and next to the ramp.

**How we know the right answer.** The closed form of the law, written out in the test with its own drive and weight functions, gives every value. On the inviscid branch $\kappa_h = a\,d^{1/2}$, so $\kappa_h/\kappa_{h,0} = (x/(x+w))^{1/2}$; on the viscous branch $\kappa_h$ is proportional to the drive, so the ratio is $x/(x+w)$. Both differ from 1 by at most $w/x$.

**Why it matters.** Every convecting face of a run uses this law, so a wrong drive or weight changes the heat flux of a magma ocean. Far from the switch the law must approach the hard law. A convecting layer can sit near the switch: on the inviscid branch the hard-switch gradient that carries a flux $F$ is $x = [F/(\rho T a)]^{2/3}$, which is $0.75w$ at $F = 10^3$ W m$^{-2}$ for the melt cell of [Mixing-length theory](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient) and $70w$ at $9 \times 10^5$ W m$^{-2}$.

![Eddy diffusivity and convective flux against x/w for the hard switch and the onset law](../assets/validation/mlt_onset_law.svg#only-light){ width="90%" }
![Eddy diffusivity and convective flux against x/w for the hard switch and the onset law](../assets/validation/mlt_onset_law_dark.svg#only-dark){ width="90%" }

**How to read the plot.** The x axis of both panels is $x/w$, from $-3$ to 10. The left panel shows $\kappa_h/(a w^{1/2})$ on the inviscid branch, the right panel the convective flux $J = \rho T \kappa_h x$ in units of $\rho T a w^{3/2}$. The dashed lines are the hard switch: $\kappa_h$ starts at $x = 0$ with an infinite slope. The solid lines are the onset law: $\kappa_h$ starts with a finite slope, and $J$ leaves 0 with a slope of 0. Both laws are 0 for $x \le 0$.

![Relative difference of the onset law from the hard switch against x/w on log axes](../assets/validation/mlt_onset_law_tail.svg#only-light){ width="70%" }
![Relative difference of the onset law from the hard switch against x/w on log axes](../assets/validation/mlt_onset_law_tail_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The x axis is $x/w$ from 1 to $10^6$ and the y axis $1 - \kappa_h/\kappa_{h,0}$, both on log scales. The 2 solid lines are the inviscid and the viscous branch; the dotted line is $w/x$. The viscous deficit is $w/(x+w)$, equal to $1/2$ at $x=w$. For $x\gg w$ the viscous line approaches $w/x$ and the inviscid line approaches $w/(2x)$. The test asserts the closed-form ratio at every point and that no point lies above $w/x$.

??? info "Test details"
    - Reference: the closed form of the onset drive and the weight $r$
    - Tolerance: relative $10^{-12}$ against the closed form; exactly 0 on a stable face; the slope ratio of the flux at $x = 0^+$ is 10 per decade of $x$ to 5 %; the Jacobian diagonal to $10^{-6}$ of its largest value
    - Test id: `tests/test_mlt_onset_law.py::test_the_onset_law_matches_its_closed_form`, `tests/test_mlt_onset_law.py::test_a_stable_face_carries_no_convective_flux`, `tests/test_mlt_onset_law.py::test_the_convective_flux_is_c1_at_the_onset`, `tests/test_mlt_onset_law.py::test_the_onset_law_against_the_hard_switch`, `tests/test_mlt_switch_width.py::test_the_law_from_one_width_is_the_hard_switch_at_the_drive`, `tests/test_mlt_switch_width.py::test_the_numpy_law_matches_its_closed_form_against_the_hard_switch`, `tests/test_kappa_c_onset_weight.py::test_jax_kappa_c_derivative_in_the_band_matches_a_finite_difference`
    - Command: `pytest tests/test_mlt_onset_law.py tests/test_mlt_switch_width.py tests/test_kappa_c_onset_weight.py`

### Zero width gives the hard switch

**Why this check exists.** With $w = 0$ the law must be the hard switch of older Aragog versions, so that older results stay comparable. With `inner_boundary_condition = 1` this code differs from it in $\kappa_h$ at the CMB node (below); with `2` and `3` the CMB node has the rule of the older versions. The surface node also differs where the entropy rises towards the surface (below). Where the solver takes the CMB flux from that node with `inner_boundary_condition = 1` (`core_bc = 'energy_balance'` or `'gradient'`), a run at $w = 0$ can differ from an older run.

**What it tests.** At $w = 0$ the JAX `compute_mlt` runs on 14 gradients from $-1$ to $10^{-4}$, with $D = 0$ and $D = 10^{-6}$, in 3 regimes. The NumPy right-hand side of a 15-node solver runs on 9 entropy profiles, with inner boundary conditions 1 and 3. The test compares 90 arrays: $\kappa_h$, $\kappa_c$, the Reynolds number, the viscous velocity, $\mathrm{d}S/\mathrm{d}t$ and $\partial S/\partial r$.

**How we know the right answer.** The stored arrays come from an Aragog commit that has the hard switch only (`source_commit` in the file), made with the builder script in `tests/reference/` run in a checkout of that commit. That code sets $\kappa_h$ at the CMB node to the larger of the mixing-length value of node 1 and the floor of node 0. With inner boundary condition 1 this code takes the law of the CMB node's own gradient also at $w = 0$, and with 3 the rule of that commit ([Eddy diffusivity at the CMB node](../Explanations/heat_transport.md#eddy-diffusivity-at-the-cmb-node)). The 2 codes give the same 82 arrays (bitwise on macOS arm64). They differ in the NumPy $\kappa_h$ at the CMB node of 4 profiles of inner boundary condition 1, and the test holds both values. They also differ in $\mathrm{d}S/\mathrm{d}t$ of the surface cell of the 2 rising profiles, with either boundary condition (below). In these profiles the mixing length of the CMB node is 0 (`mixing_length_profile = 'nearest_boundary'`), so this code gives the floor of that node, or 0 where the floor does not apply ($d = 0$); `tests/test_cmb_eddy_diffusivity.py` tests the rule with a mixing length above 0:

| Entropy step $d$ of the profile [J kg$^{-1}$ K$^{-1}$] | Stored $\kappa_h$ at the CMB node [m$^2$ s$^{-1}$] | $\kappa_h$ of this code [m$^2$ s$^{-1}$] |
|---|---|---|
| 0 | $2.57 \times 10^{-19}$ | 0 |
| $-2 \times 10^{-3}$ | 25.8 | 9.97 |
| $-2 \times 10^{-2}$ | 81.6 | 9.97 |
| $-20$ | 2581 | 9.97 |

The surface node also differs where the entropy rises towards the surface ($d$ = 2 × 10⁻³ and 2 × 10⁻²). This code gives it the entropy of the top cell, and the stored code extends the line through the top 2 cells ([The surface node in modes 1 and 4](../Explanations/surface_bc.md#the-surface-node-in-modes-1-and-4)). The grey-body flux is then lower by a relative 4.5 × 10⁻⁷ and 4.5 × 10⁻⁶, and so is the rate of the top cell, because the flux through its lower face is below 10⁻⁸ of the surface flux; the test expects the stored rate times the ratio of the 2 surface fluxes.

**Why it matters.** The hard switch stays available for comparisons with SPIDER and for runs that set `convective_threshold`.

![Eddy diffusivity at zero width against the unstable entropy gradient, new build and stored arrays, for 3 regimes](../assets/validation/mlt_switch_zero_width_kappa_h.svg#only-light){ width="80%" }
![Eddy diffusivity at zero width against the unstable entropy gradient, new build and stored arrays, for 3 regimes](../assets/validation/mlt_switch_zero_width_kappa_h_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the unstable entropy gradient $-\partial S/\partial r$ and the y axis the JAX $\kappa_h$ at $D = 0$, both on log scales. Each colour is one regime of mixing length $l$ and viscosity $\nu$; lines are the new build at $w = 0$ and open circles the stored arrays. The floor-resolving and viscous values are equal up to a gradient of $10^{-4}$, so their curves differ only in the last segment. The circles sit on the lines; the test asserts the residual of each array.

??? info "Test details"
    - Reference: `tests/reference/mlt_switch_width_w0.npz` (builder `tests/reference/build_mlt_switch_width_w0.py`); the 4 CMB-node values in `CMB_NODE_KH` of the test file; the grey-body law for the top cell of the 2 rising profiles
    - Tolerance: relative $10^{-12}$ for the JAX arrays; for the NumPy arrays $5 \times 10^{-10}$ in $\mathrm{d}S/\mathrm{d}t$, $10^{-10}$ in $\kappa_h$ and $\kappa_c$ and $5 \times 10^{-11}$ in $\partial S/\partial r$, above the $1.19 \times 10^{-10}$ between Linux x86-64 and macOS in $\mathrm{d}S/\mathrm{d}t$. For cell 0 of the 4 conductive NumPy profiles with `inner_boundary_condition = 3`, the relative tolerance on $\mathrm{d}S/\mathrm{d}t$ is about $1.523 \times 10^{-9}$ because the net heating power there is the difference of two nearly equal heat flows.
    - Test id: `tests/test_mlt_switch_width.py::test_zero_width_is_the_stored_law_except_at_the_cmb_node`
    - Command: `pytest tests/test_mlt_switch_width.py -k zero_width`

### The NumPy and JAX right-hand sides inside the switch

**Why this check exists.** Aragog has 2 codes of the right-hand side, NumPy and JAX, and `use_jax_jacobian` selects the one a CVODE run uses. A width or a formula that differs between them gives 2 different laws.

**What it tests.** The test builds a `core_module` solver state whose interior gradients all lie within $\pm 3.5w$, on both sides of 0. Both right-hand sides run on this state at the default $w$ and at $3w$, each with the floor on and off, and the test compares their rates.

**How we know the right answer.** The 2 implementations are independent codes of the same law. On the same state with the hard switch they differ by $1.3 \times 10^{-10}$ relative, because each rate is a small difference of large face fluxes.

**Why it matters.** A run must give the same result on either path, also where many gradients sit near 0, as in a convecting melt.

![Entropy rate per node on the NumPy and JAX paths at the default width](../assets/validation/mlt_switch_numpy_jax_rhs_1w.svg#only-light){ width="80%" }
![Entropy rate per node on the NumPy and JAX paths at the default width](../assets/validation/mlt_switch_numpy_jax_rhs_1w_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis gives node radius in km. The y axis gives the entropy rate $\mathrm{d}S/\mathrm{d}t$ in J kg$^{-1}$ K$^{-1}$ yr$^{-1}$ on a symmetric log scale, linear below $10^{-7}$, with the floor on, at the default $w$ (the test writes the same plot at $3w$). The interior rates are at most $1.4 \times 10^{-6}$ in size and the surface rate is $-6.9$. The wide NumPy curve and the dashed JAX curve overlap; the test asserts their residual. On the same state the test asserts that the NumPy rate at $w = 0$ differs by more than $10^{-3}$ of itself, so the comparison is not empty.

??? info "Test details"
    - Reference: the NumPy right-hand side
    - Tolerance: relative $5 \times 10^{-10}$; the width must change the NumPy rates by more than $10^{-3}$ relative on this state
    - Test id: `tests/test_mlt_switch_width_slow.py::test_numpy_and_jax_rhs_agree_inside_the_band`
    - Command: `pytest tests/test_mlt_switch_width_slow.py -k rhs_agree_inside_the_band`

??? note "A residual drive on the NumPy path with the hard switch"
    With $w = 0$, for $0 \le \partial S/\partial r$ below about $10^{-22}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ the NumPy path keeps a residual drive ($5 \times 10^{-31}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ at 0, falling to 0 near $10^{-22}$) from the smoothing of $|\partial S/\partial r|$. It gives $\kappa_c$ (and $\kappa_h$ when the floor is off) of order $10^{-18}$ m$^2$ s$^{-1}$ or less in a mush and $10^{-8}$ to $10^{-7}$ m$^2$ s$^{-1}$ in a liquid in test states; the value depends on the EOS tables and the mixing length, and the JAX path gives 0.

## Slopes in entropy on the solidus and the liquidus

A property of a cell has a kink where the entropy $S$ crosses the solidus or the liquidus: the slope in $S$ on the side of the mixture differs from the slope on the side of the pure phase.
The solver needs one value exactly on a boundary, and with a positive blend width [it takes the side of the pure phase](../Explanations/phase_transitions.md#slopes-in-entropy-on-the-solidus-and-the-liquidus).
The first case checks the JAX derivative of the property lookups, which the implicit solver uses.
The second case checks the slope that turns the cooling rate of the core into the entropy rate of the node at the core-mantle boundary (CMB).
In this section $S_b$ is the entropy of the boundary and $\Delta S = S_\mathrm{liq} - S_\mathrm{sol}$ the width of the melting interval, both in J kg$^{-1}$ K$^{-1}$.

### The JAX derivative of the property lookups

**Why this check exists.** The melt fraction is a clip to $[0, 1]$. The JAX derivative of a plain `jnp.clip` is $\tfrac{1}{2}$ at both bounds. The slope of the temperature on a boundary is then wrong: at the 2 pressures of the plot it lies outside the slopes of both sides, and on the solidus it can even have the wrong sign.

**What it tests.** `jax.grad` in $S$ of 4 lookups of `EntropyEOS_JAX` (temperature, density, heat capacity, $(\partial T/\partial P)_S$) exactly on the solidus and on the liquidus, at 3, 8 and 140 GPa. Two more tests compare JAX derivatives with one-sided differences: one for the lookups and the blended properties at 8 and 140 GPa, and one for the rates of the solver with the bottom cell on a boundary.

**How we know the right answer.** The tables are bilinear in $P$ and $S$. The slope in $S$ inside a table cell therefore follows from its 4 nodes. The test computes it in NumPy from the raw nodes, without the Aragog lookup and without automatic differentiation.

**Why it matters.** With the JAX Jacobian in use, these derivatives enter the implicit time steps of CVODE. A wrong slope does not change the equations, but it can cost extra iterations or a smaller step while a cell sits on a boundary.

![Slope of the temperature in entropy around the solidus at 3 GPa and the liquidus at 8 GPa, from the raw tables and from JAX](../assets/validation/jax_phase_boundary_slope.svg#only-light){ width="80%" }
![Slope of the temperature in entropy around the solidus at 3 GPa and the liquidus at 8 GPa, from the raw tables and from JAX](../assets/validation/jax_phase_boundary_slope_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the distance of the entropy from the boundary in thousandths of the melting interval. The y axis is the slope of the temperature lookup. The solid line is the slope of the pure-phase table, the dashed line that of the mixture. The circles are the JAX derivative. At 0 the circle must lie on the solid line.

??? info "Test details"
    - Reference: the slope of the bilinear table cell from the 4 raw nodes of the SPIDER-format test tables
    - A plain clip adds $\mp T_b/(2\,\Delta S)$ to the slope of the pure phase (minus on the solidus, plus on the liquidus, $T_b$ the temperature on the boundary in K). For $(\partial T/\partial S)_P$ in K$^2$ kg J$^{-1}$:

        | Boundary | Pressure | Pure side | Mixture side | Plain clip |
        |---|---|---|---|---|
        | solidus | 3 GPa | 0.026 | 0.114 | $-0.182$ |
        | liquidus | 8 GPa | 0.359 | 0.117 | 0.599 |

    - Tolerance: $10^{-9}$ of the larger of the 2 one-sided slopes; the slope of the mixture and the mean of both sides miss the pure slope by more than $10^{-3}$. The one-sided differences agree to $10^{-3}$. At 8 GPa on the solidus and at 140 GPa on both boundaries the cell of the pure-phase table is constant in $S$, so the right slope there is 0
    - Test id: `tests/test_jax_phase_boundary_slope.py::test_jax_lookup_slopes_on_a_phase_boundary_are_those_of_the_raw_table`, `tests/test_jax_phase_boundary_slope.py::test_property_slopes_at_a_phase_boundary_are_those_of_the_pure_phase`, `tests/test_jax_phase_boundary_slope.py::test_core_module_rate_slope_at_a_phase_boundary_is_that_of_the_pure_phase`, `tests/test_phase_boundary_slope_unit.py::test_the_jax_lookup_has_the_slope_of_the_pure_table_on_a_phase_boundary`
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_jax_phase_boundary_slope.py tests/test_phase_boundary_slope_unit.py`

### The slope that links the core to its boundary node

**Why this check exists.** The CMB node must cool at the rate of the core. The boundary condition divides that rate by the slope $(\partial T/\partial S)_P$ of the blended temperature to get the entropy rate of the node. The slope is the sum of a mixture term and a pure-phase term. If both terms count on a boundary, the sum is too large: 0.2126 instead of 0.1542 K$^2$ kg J$^{-1}$ on the liquidus at 8 GPa, which makes the entropy rate of the node 27 % too small.

**What it tests.** `temperature_slope` of the NumPy evaluator and of the JAX phase state exactly on the solidus and on the liquidus, at 3, 8 and 140 GPa, with the default blend width of 0.01. A second test puts the CMB node of a solver on each boundary and divides the core cooling rate by the entropy rate of the node. A third test uses synthetic tables and also covers a width of 0.

**How we know the right answer.** On a boundary the pure phase has the weight $\tfrac{1}{2}$, and the mixture temperature is constant on the pure side. So the limit from the pure side is $T/(2\,c_p)$, with the temperature $T$ in K and the heat capacity $c_p$ in J kg$^{-1}$ K$^{-1}$. The test reads both from the raw nodes of the pure-phase table. On the synthetic tables $T/c_p$, the slope of the table and the slope of the mixture are 3 different known numbers.

**Why it matters.** This slope is part of the equations: a wrong value changes the rate of the entropy gradient at the CMB, and with it the heat flow out of the core in later steps. It acts only while the melt coordinate of the CMB node is exactly 0 or 1.

![Slope of the blended temperature around the solidus and the liquidus at 8 GPa, in the NumPy and the JAX code, with the raw-table value on the boundary](../assets/validation/phase_boundary_temperature_slope.svg#only-light){ width="80%" }
![Slope of the blended temperature around the solidus and the liquidus at 8 GPa, in the NumPy and the JAX code, with the raw-table value on the boundary](../assets/validation/phase_boundary_temperature_slope_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is that of the plot above, over 4 blend widths on each side. The y axis is `temperature_slope`. The lines are the NumPy slope: one on the side of the mixture, one on the side of the pure phase, which includes the boundary itself. The circles are the JAX slope. The cross is $T/(2\,c_p)$ from the raw table. At 0 the pure-phase line and the circle must meet the cross. A few widths into the pure phase the slope is close to $T/c_p$.

??? info "Test details"
    - Reference: $T/(2\,c_p)$ from the raw nodes of the SPIDER-format test tables; the weight $\tfrac{1}{2}$ is that of SPIDER `get_smoothing` (`util.c`) at melt coordinates 0 and 1. The synthetic tables have $T = a(P) + k S$ with $k = 0.2$, $c_p = T/0.3$ and a melt that is 1000 K hotter, over a melting interval of 3000 J kg$^{-1}$ K$^{-1}$
    - Tolerance: relative $10^{-9}$ in both codes, and $10^{-5}$ for the ratio of the 2 rates of the solver; the slope from the side of the mixture and the sum of both sides miss it by more than 1 %
    - Limit: $T/c_p$ can differ from the slope of the temperature table ([limits of the slope closure](../Explanations/core_bc.md#limits-of-the-slope-closure)). On the liquidus at 8 GPa half the slope of the table is 0.180 and $T/(2\,c_p)$ is 0.154 K$^2$ kg J$^{-1}$
    - Test id: `tests/test_jax_phase_boundary_slope.py::test_temperature_slope_on_a_phase_boundary_is_that_of_the_pure_phase_table`, `tests/test_jax_phase_boundary_slope.py::test_the_boundary_node_follows_the_core_with_the_pure_phase_slope`, `tests/test_phase_boundary_slope_unit.py::test_the_blend_has_one_slope_on_a_phase_boundary`
    - Command: `ARAGOG_TEST_EOS_DIR=... pytest tests/test_jax_phase_boundary_slope.py tests/test_phase_boundary_slope_unit.py`

[^cite-ruedas2017]: T. Ruedas, *[Radioactive heat production of six geologically important nuclides](https://doi.org/10.1002/2017GC006997)*, Geochemistry, Geophysics, Geosystems, 18, 3530–3541, 2017. [SciX](https://scixplorer.org/abs/2017GGG....18.3530R/abstract).
[^cite-jacobsen2008]: B. Jacobsen, Q.-Z. Yin, F. Moynier, Y. Amelin, A. N. Krot, K. Nagashima, I. D. Hutcheon, H. Palme, *[26Al-26Mg and 207Pb-206Pb systematics of Allende CAIs: Canonical solar initial 26Al/27Al ratio reinstated](https://doi.org/10.1016/j.epsl.2008.05.003)*, Earth and Planetary Science Letters, 272, 353-364, 2008. [SciX](https://scixplorer.org/abs/2008E%26PSL.272..353J/abstract).
[^cite-tangdauphas2012]: H. Tang, N. Dauphas, *[Abundance, distribution, and origin of 60Fe in the solar protoplanetary disk](https://doi.org/10.1016/j.epsl.2012.10.011)*, Earth and Planetary Science Letters, 359-360, 248-263, 2012. [SciX](https://scixplorer.org/abs/2012E%26PSL.359..248T/abstract).
[^cite-mcdonoughsun1995]: W. F. McDonough, S.-s. Sun, *[The composition of the Earth](https://doi.org/10.1016/0009-2541%2894%2900140-4)*, Chemical Geology, 120, 223-253, 1995. [SciX](https://scixplorer.org/abs/1995ChGeo.120..223M/abstract).
