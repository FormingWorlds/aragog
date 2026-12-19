# CMB eddy flux

## What this page checks

This page checks the eddy diffusivity at the core-mantle boundary (CMB) node, and with it the convective heat flux from the core into the mantle.
The CMB node (node 0) follows the law of every other node: the mixing-length eddy diffusivity of its own entropy gradient, or its own floor, whichever is larger ([Eddy diffusivity at the CMB node](../Explanations/heat_transport.md#eddy-diffusivity-at-the-cmb-node)).
We call this the CMB node rule; Aragog uses it with `inner_boundary_condition = 1`, and the cases run with it; the continuity test also runs the rule of `inner_boundary_condition = 2` and `3`. The cases compare it with the copy rule, where the CMB node copies the floored value of node 1, the node above it. With `inner_boundary_condition = 2` and `3` the CMB node takes the mixing-length value of node 1, or its own floor, whichever is larger.
If this part were wrong, the heat flow out of the core could jump between 2 values when the entropies of the 2 lowest cells cross, or depend on a node that does not touch the CMB.
The core would then cool at the wrong rate, and the energy check of the core can stop the run.
A low CMB flux is not always a fault. Over a stable CMB gradient the CMB node has no eddy diffusivity, and heat crosses the CMB by conduction only.

## How the cases are checked

Validation here means that we run the code on a case where we know the right answer, and check that the code gives that answer.
The right answer comes from 2 sources:

- the rule written out by hand in the test;
- a second implementation: the NumPy update and the JAX function `compute_mlt`.

Each case says why the check exists, what it tests, how we know the right answer and why it matters; then it shows a plot or a table, and the test details.

## Symbols and terms

- $S_0$ and $S_1$ are the entropies of the 2 lowest cells, and $\partial S/\partial r$ is the entropy gradient at a node.
- The floor is the minimum eddy diffusivity that `kappah_floor` and the melt fraction set on a node ([Phase-modulated floor](../Explanations/heat_transport.md#phase-modulated-floor)). With `mlt_switch_width` $w = 0$ it acts on nodes with $\partial S/\partial r < D$; with the default $w > 0$ it is weighted by the weight $r$ of the [onset law](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient), which is 0 on a stable node. A node is on its floor when its mixing-length value is below the floor.
- $\kappa_h^\mathrm{mlt}[i]$ is the mixing-length eddy diffusivity of node $i$ before the floor, $\kappa_h^\mathrm{floor}[0]$ is the floor of the CMB node, and $D$ is `energy.convective_threshold` (0 unless set).
- The CMB heat flux is in W m$^{-2}$.
- The energy check is the [ledger check of the CMB closure](../Explanations/core_bc.md#ledger-check-of-the-cmb-closure): in each solver call the change of the core heat must match the CMB heat of the call.

## The CMB flux has no step where node 1 changes sign

**Why this check exists.** Under the copy rule a stable CMB gradient carries a downward floor flux while $S_1 < S_0$ and none while $S_1 > S_0$. The flux out of the core then jumps each time $S_1 - S_0$ changes sign, by about $2.9 \times 10^3$ W m$^{-2}$ in the test state.

**What it tests.** A mush of 30 cells at a melt fraction of 0.4, built with the SPIDER test tables, with a stable CMB gradient of $2.36 \times 10^{-5}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$, $D = 0$ and node 1 on its floor. The test sets $S_1 - S_0$ to $\pm 10^{-9}$, $\pm 10^{-12}$ and $\pm 10^{-17}$ J kg$^{-1}$ K$^{-1}$ and compares the CMB flux on the 2 sides. With the CMB node rule the 2 sides must agree exactly; with the rule of inner boundary conditions 2 and 3 the difference must shrink with the step, by at least a factor of 100 from $10^{-9}$ to $10^{-12}$. With both rules it must stay below $10^{-5}$ of the step of the copy rule. The test runs with the `nearest_boundary` and the `constant` mixing length, on the NumPy update and the JAX `compute_mlt`.

**How we know the right answer.** Over a stable CMB gradient the convective CMB flux under the CMB node rule is $-\rho T \kappa_h^\mathrm{mlt}[0]\,\partial S/\partial r$, which is 0, and the conductive part follows Bower et al. (2018)[^cite-bower2018]. The test evaluates both from the material properties at node 0 and compares them with the code. Node 1 does not enter the CMB flux, so the flux has no step. Under the rule of inner boundary conditions 2 and 3 the convective part takes $\kappa_h^\mathrm{mlt}[1]$, which is linear in the gradient of node 1 here, so the step falls with $S_1 - S_0$.

**Why it matters.** A CMB flux that jumps with the sign of $S_1 - S_0$ makes the core heat of a call depend on round-off. The energy check of the core then refuses the call, and the run stops.

![CMB heat flux against S1 minus S0 on a symmetric log axis, for the CMB node rule and the copy rule](../assets/validation/cmb_eddy_flux_continuity.svg#only-light){ width="70%" }
![CMB heat flux against S1 minus S0 on a symmetric log axis, for the CMB node rule and the copy rule](../assets/validation/cmb_eddy_flux_continuity_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is $S_1 - S_0$ in J kg$^{-1}$ K$^{-1}$, the vertical axis the CMB heat flux in W m$^{-2}$; both are on symmetric log scales. The plot shows the CMB node rule (inner boundary condition 1). The dots are the CMB node rule: the conductive flux of $7 \times 10^{-4}$ W m$^{-2}$ on both sides. The squares are the copy rule, shown for context: they differ by about $2.9 \times 10^3$ W m$^{-2}$ between the 2 sides.

??? info "Test details"
    - Reference: the convective flux $-\rho T \kappa_h^\mathrm{mlt}[0]\,\partial S/\partial r$ and the conductive flux of Bower et al. (2018)[^cite-bower2018], from the properties at node 0; the JAX `compute_mlt`.
    - Tolerance: formulas 1e-12 relative; NumPy against JAX 1e-10 relative (absolute 1e-25 m$^2$ s$^{-1}$, the residual drive of the NumPy path at $w = 0$); the side difference is 0 with the CMB node rule and, with the rule of inner boundary conditions 2 and 3, shrinks by at least 100 from a step of 1e-9 to 1e-12 J/kg/K; it stays below 1e-5 of the copy-rule step at every step, and below 1e-6 of the CMB flux at 1e-17 J/kg/K; in the plot test, below 1e-10 of the copy-rule step.
    - Test id: `tests/test_cmb_eddy_diffusivity.py::test_cmb_flux_is_continuous_where_node_1_changes_sign`, `tests/test_cmb_eddy_diffusivity.py::test_cmb_flux_across_s1_equal_s0`
    - Command: `pytest tests/test_cmb_eddy_diffusivity.py` (add `--validation-plots` to write the plot pair)

## The rule in each kind of CMB state

**Why this check exists.** The rule must give the right value in each kind of state the CMB can be in. A CMB node that takes a value of node 1, or the floor of node 1, changes the CMB flux in some kinds only, so each kind is checked on its own.

**What it tests.** 5 built states on the JAX `compute_mlt`, with the gradient and the melt fraction $\phi$ of nodes 0 and 1 set by hand, $D = 0$, $w = 0$ and a mixing length of 100 km. With the floor parameter `kappah_floor` = 10 m$^2$ s$^{-1}$, the floor is $10 f(\phi)$ m$^2$ s$^{-1}$, with $f$ the tanh weight around the melt fraction 0.4. Further tests check that:

- $\kappa_h[0] = \max(\kappa_h^\mathrm{mlt}[0], \kappa_h^\mathrm{floor}[0])$ in each kind, for a scaled and a constant `eddy_diffusivity_thermal`;
- $\kappa_h[0]$ does not change when node 1 moves, and equals node 2 bit for bit when node 2 has the gradient and the melt fraction of node 0;
- with the solid rheology on, the floor of node 0 uses the zero-anchored weight of its own melt fraction (0.298 m$^2$ s$^{-1}$ at 0.15, against 0.344 with the plain tanh weight);
- for $D > 0$, the CMB node holds its floor just below $\partial S/\partial r[0] = D$ and loses it at $D$, on both paths;
- the NumPy update gives the same rule, with node 1 moved across 0 and $D$.

**How we know the right answer.** The rule written out by hand: the test takes $\kappa_h^\mathrm{mlt}[0]$ from the same state without the floor and evaluates the floor of node 0 from its melt fraction.

**Why it matters.** Kind b is the state where the copy rule stops runs: a stable CMB with node 1 on its floor. Kinds c and d occur in long runs, where node 1 can turn stable over an unstable CMB gradient.

| Kind | $\partial S/\partial r$ at nodes 0, 1 | $\phi_0$, $\phi_1$ | $\kappa_h^\mathrm{mlt}[0]$ | floor of node 0 | floor of node 1 | $\kappa_h[0]$ | $\kappa_h^\mathrm{mlt}[1]$ (SPIDER) | copy rule |
|---|---|---|---|---|---|---|---|---|
| a: both nodes above their floors | $-10^{-4}$, $-10^{-4}$ | 0.6, 0.4 | 857759 | 9.35031 | 5 | 857759 | 857759 | 857759 |
| b: stable CMB, node 1 on its floor | $10^{-4}$, $-10^{-31}$ | 0.6, 0.4 | 0 | 0 | 5 | 0 | $3.6 \times 10^{-15}$ | 5 |
| c: unstable CMB, node 1 on its floor | $-10^{-4}$, $-10^{-31}$ | 0.6, 0.4 | 857759 | 9.35031 | 5 | 857759 | $3.6 \times 10^{-15}$ | 5 |
| d: unstable CMB, node 1 stable | $-10^{-4}$, $10^{-4}$ | 0.6, 0.4 | 857759 | 9.35031 | 0 | 857759 | 0 | 0 |
| e: both nodes on their floors | $-10^{-31}$, $-10^{-31}$ | 0.4, 0.4 | $3.6 \times 10^{-15}$ | 5 | 5 | 5 | $3.6 \times 10^{-15}$ | 5 |

The table gives eddy diffusivities in m$^2$ s$^{-1}$ and gradients in J kg$^{-1}$ K$^{-1}$ m$^{-1}$. The floor of a node counts only on its unstable side. This case has no plot: it checks the rule on 5 single states, and the table holds every compared value.

??? info "Test details"
    - Reference: $\max(\kappa_h^\mathrm{mlt}[0], \kappa_h^\mathrm{floor}[0])$ evaluated in the test.
    - Tolerance: 1e-12 relative; bit-equal for the node-2 comparison.
    - Test id: `tests/test_jax_kappah_floor_mask.py::test_cmb_node_known_answer_in_each_kind`, `tests/test_jax_kappah_floor_mask.py::test_cmb_node_does_not_depend_on_node_1`, `tests/test_jax_kappah_floor_mask.py::test_cmb_node_equals_an_interior_node_of_the_same_state`, `tests/test_jax_kappah_floor_mask.py::test_cmb_node_takes_its_own_zero_anchored_floor_with_rheology`, `tests/test_jax_kappah_floor_mask.py::test_cmb_flux_steps_where_the_cmb_gradient_crosses_d`, `tests/test_entropy_state_kappah_floor_mask.py::test_numpy_cmb_node_takes_its_own_floor_whatever_node_1`, `tests/test_entropy_state_kappah_floor_mask.py::test_numpy_cmb_node_without_floor_keeps_its_own_mixing_length_value`, `tests/test_entropy_state_kappah_floor_mask.py::test_numpy_cmb_node_floor_steps_where_the_cmb_gradient_crosses_d`
    - Command: `pytest tests/test_jax_kappah_floor_mask.py tests/test_entropy_state_kappah_floor_mask.py`

## The rule on random states

**Why this check exists.** The hand-built states cover 5 points. A fault that acts only for some melt fractions, thresholds or diffusivity modes, or a NumPy path that differs from the JAX path, would pass them.

**What it tests.** 300 random states drawn by the Hypothesis package: the gradients at nodes 0 and 1 (signed, from $10^{-12}$ to $10^{-2}$), the melt fractions of the 2 lowest cells, $D$ (0 or from $10^{-9}$ to $10^{-5}$), a scaled or constant `eddy_diffusivity_thermal` and `kappah_floor` (0 or from 0.1 to 100 m$^2$ s$^{-1}$). Each state runs through the NumPy update and the JAX `compute_mlt`.

**How we know the right answer.** The rule written out in the test, with the floor of node 0 from the melt fraction that the NumPy update gives at node 0.

**Why it matters.** With `use_jax_jacobian = true` (the default) and a JAX CVODE factory, as PROTEUS sets with `backend = "jax"`, the solver integrates with the JAX right-hand side and evaluates the energy replay of each call with the JAX batch, both with `compute_mlt`. The NumPy update gives the end state of each call and the output arrays. Without the factory every part uses the NumPy update. Both paths must give the same CMB value.

This case has no plot: each of the 300 states is a single comparison of 2 numbers.

??? info "Test details"
    - Reference: the rule evaluated in the test; the JAX `compute_mlt` for the NumPy path.
    - Tolerance: the rule 1e-12 relative (JAX); NumPy against JAX 1e-10 relative.
    - Test id: `tests/test_cmb_eddy_diffusivity.py::test_cmb_rule_holds_on_random_states`
    - Command: `pytest tests/test_cmb_eddy_diffusivity.py -k random`

## The diffusivity check in the code

**Why this check exists.** A fault in the mixing-length code can leave a negative or non-finite eddy diffusivity, or a small eddy diffusivity on a stable face that carries heat down the entropy gradient. Such a fault changes the CMB flux and the interior fluxes without a visible error.

**What it tests.** The NumPy `EntropyState.update` calls `check_mlt_diffusivities` on every update with convection on. The check raises `MLTDiffusivityError` when, on a state with finite inputs:

- $\kappa_h$ or $\kappa_c$ is negative or not finite on a face;
- under the onset law ($w > 0$) with a positive `eddy_diffusivity_thermal`, $\kappa_h$ is not 0 on a face with $\partial S/\partial r \ge 0$, other than node 0 below an unstable node 1 with `inner_boundary_condition = 2` and `3`;
- under the onset law with a positive `eddy_diffusivity_chemical`, $\kappa_c$ is not 0 on such a face.

The tests give the check each fault, confirm that the update passes it the flags of its own settings, and confirm that a state with a non-finite temperature is not checked. 2 solver tests make the check fail inside a solve.

**How we know the right answer.** The onset law gives exactly 0 on a stable face for a positive setting ([No eddy flux on a stable face](../Explanations/mixing_length.md#no-eddy-flux-on-a-stable-face)); a negative setting is a constant and is not checked for 0.

**Why it matters.** On the JAX path the check sees the end state of each call, the states of the max-step rule of `phase_boundary_cap = "rate"`, and every state of the energy replay when the JAX factory gives no batch powers; on the NumPy path (scipy, or CVODE without the JAX factory) it also sees every state of the energy replay and of the right-hand side. A fault in the NumPy CVODE right-hand side ends the call, and a fault in the energy replay of a call that CVODE completes puts the solver back to the solution held at the call start; a call that CVODE fails keeps its states with NaN step energies and logs the fault.

This case has no plot: each test is a single pass or refusal.

??? info "Test details"
    - Reference: the bounds above.
    - Tolerance: exact.
    - Test id: `tests/test_mlt_switch_width.py::test_negative_or_non_finite_diffusivity_is_refused`, `tests/test_mlt_switch_width.py::test_a_state_with_a_non_finite_temperature_is_not_checked`, `tests/test_mlt_switch_width.py::test_state_update_checks_the_diffusivities`, `tests/test_mlt_switch_width.py::test_update_hands_the_onset_law_to_the_diffusivity_check`, `tests/test_mlt_switch_width.py::test_a_stable_face_with_onset_diffusivity_is_refused`, `tests/test_cmb_eddy_diffusivity.py::test_a_flux_fault_in_the_cvode_rhs_reaches_the_caller`, `tests/test_cmb_eddy_diffusivity.py::test_a_flux_fault_keeps_the_last_accepted_state`
    - Command: `pytest tests/test_mlt_switch_width.py tests/test_cmb_eddy_diffusivity.py -k "diffusivit or fault or checked"`

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
