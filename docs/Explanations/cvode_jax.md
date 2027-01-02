# CVODE with JAX-derived Jacobians

The default integrator in Aragog is SUNDIALS CVODE via [`sundials4py`](https://pypi.org/project/sundials4py/7.9.0/). CVODE uses Newton iteration to solve the implicit equations at each step.

The Jacobian describes how the rates of change respond to changes in the state variables, including mantle entropy and, for `core_module`, core temperature. Aragog can supply an analytic Jacobian through JAX or let CVODE estimate it by finite differences.

## Why CVODE

The mantle equations are stiff. Near the rheological transition, at melt fraction $\phi \approx 0.4$, the heat flux can change rapidly. Conductive cells far from the transition can evolve much more slowly.

## Newton settings

At each step, CVODE improves its guess of the new state with a series of corrections $\delta$. The iteration stops when

$$\lVert\delta\rVert\,\min(1, c) \le \frac{\mathtt{NonlinConvCoef}}{C_\mathrm{err}}.$$

The norm $\lVert\delta\rVert$ is the root mean square of the corrections of all state variables, each divided by the tolerance $\mathtt{rtol}\,|y| + \mathtt{atol}$ of its variable. $c$ estimates the convergence rate. A setup of the linear solver resets it to 1. The first iteration of a step keeps its value, and each later iteration replaces it by the larger of $0.3\,c$ and the ratio of the norms of the last two corrections.

After the iteration, CVODE tests the local error of the step: the norm of the sum of the corrections, times $C_\mathrm{err}$, must be at most 1. $C_\mathrm{err}$ depends on the order and on the recent step sizes.

Both tests see only the corrections, not the remaining error of the equations. CVODE can therefore accept a wrong state and report success. There are two ways:

- **The rate estimate is too small.** $c$ can fall by a factor of 0.3 per iteration, and by default up to 20 steps pass before a setup resets it. The iteration then stops too early.
- **The Jacobian is old and too stiff.** When convection stops at a node, the rates there fall by orders of magnitude, but an old Jacobian still holds the large rates. For one variable that decays at the rate $\lambda$, the correction is too small by the factor $(1 + \gamma\lambda)/(1 + \gamma\lambda_\mathrm{old})$, where $\gamma$ is the step size times a constant of the method.

Aragog therefore requests a setup on every step (`LSetupFrequency = 1`) in all calls. The other two settings depend on the Jacobian and on the core:

| Jacobian | Core | Convergence coefficient | Largest number of steps between Jacobians (`JacEvalFrequency`) |
|----------|------|-------------------------|---------------------------------------------------------------|
| Analytic | No stratified layer | `1e-6` | 1 |
| Finite differences | No stratified layer | `1e-4` | 50 |
| Analytic | Stratified layer | `min(1e-2, 1e-11 K / atol)` | 1 |
| Finite differences | Stratified layer | `0.1` (CVODE default) | 10 |

- **Finite differences.** Each Jacobian costs [several evaluations of the right-hand side](#why-jax), so CVODE keeps it for some steps. If the iteration does not converge with an old Jacobian, CVODE computes a new one earlier.
- **The coefficient `1e-4`.** A small coefficient limits the error from an old Jacobian but does not exclude it. In a test equation whose rate falls to zero, `1e-4` gave the right result for a stiffness $\gamma\lambda_\mathrm{old}$ of $5 \times 10^{6}$ and a wrong one, with the success flag, for $5 \times 10^{11}$. A smaller coefficient can be very slow: at a relative tolerance of $10^{-9}$, the first 100 yr of `abe_mixed_lookup.cfg` took 3 minutes with `1e-4` and more than 20 minutes with `1e-5`.
- **A stratified layer with an analytic Jacobian.** Here `atol` is the largest absolute tolerance of the shell temperatures in the call. The limit for the norm of the correction, in the condition above, is proportional to the coefficient. The coefficient times `atol` is therefore the scale of the error in a shell temperature, and the rule keeps it at or below $10^{-11}\ \mathrm{K}$. The error of one cell can be larger, because the norm is a mean over all state variables.
    - *The reason for this scale.* The shell convects where its temperature relative to the adiabat falls towards the CMB, and it can do so on a very small difference. In a coupled run of 1 Earth mass at 598 kyr, this difference is $2 \times 10^{-9}\ \mathrm{K}$ between the two uppermost cells, and under a smaller CMB heat flow of 20 TW it is $6 \times 10^{-10}\ \mathrm{K}$. An error of that size switches the convection off and on, and the step size collapses.
    - *The value in a call.* With the default tolerances, `atol` is $10^{-8}\ \mathrm{K}$ and the coefficient `1e-3`. In a call that starts with a melt fraction of at most 1 %, as the plain mean over the mantle cells, `atol` is $10^{-7}\ \mathrm{K}$ and the coefficient `1e-4`. The [segments of the rate cap that start below the solidus](energy_equation.md#phase-aware-step-size-control) keep $10^{-8}\ \mathrm{K}$.
    - *A larger coefficient stalls.* The core of that run conducts 18.2 TW along its adiabat. We solved a call of the core alone under nine CMB heat flows from 18.16 to 23 TW, each from 10 starts that differ by up to $10^{-10}\ \mathrm{K}$, on three processors. All 540 calls ended: in at most 782 steps under 18.16 and 18.2 TW, and in at most 101 steps under the other heat flows. With a fixed `1e-2`, 112 of the 270 calls at $10^{-7}\ \mathrm{K}$ and 17 of the 270 at $10^{-8}\ \mathrm{K}$ had not ended after 1500 steps.
    - *An eroding layer needs the rule too.* We gave the same core a stable layer of 97 km, which is 16 K warmer than the adiabat at the CMB. The mantle of the run removes so much heat that the layer is 2 km thinner after 10 kyr. This call ended in 452 to 475 steps from all 4 starts at $10^{-7}\ \mathrm{K}$; with `1e-2` it had not ended after 5000 steps from any of them.
    - *A smaller coefficient stalls at tight tolerances.* At $10^{-11}\ \mathrm{K}$, the call of the core alone under 20 and 32.1 TW ended from all starts with `1e-2` and from none with `1e-3`. This is the reason for the upper limit of `1e-2`. A configured tolerance does not reach this range, because the solver raises it to at least $10^{-8}$.
    - *A large change in one call can still stall.* CVODE adds to `atol` the relative tolerance times the change of the temperature since the start of the call. After a change of 100 K at $10^{-8}$, this makes the scale of the error $10^{-9}\ \mathrm{K}$, and 4 of 5 calls of the core alone under 20 TW had not ended after 1500 steps. After a change of 30 K all calls ended. A shorter call avoids this.
- **A stratified layer with finite differences.** Aragog keeps the coefficient of 0.1 here, because two tests of a stratified core exceeded their limits of 30 and 45 minutes with `1e-6`. An old Jacobian by finite differences can then give a wrong state. We measured this on two stored calls of a mantle without a layer, each from 14 starts that differ by a relative $10^{-10}$. With a new Jacobian every 50 steps, all 14 starts of the first call ended outside its error bound of 0.004 to 0.007 J/kg/K. With a new one every 10 steps, the mantle cells of all 14 starts of the first call ended inside this bound. Of the second call, 3 starts ended inside its bound. Another 8 ended outside it with the success flag, by up to 0.5 J/kg/K in a cell and 7.4 J/kg/K at the core boundary node; 2 stopped with an error, and 1 did not end in 95 s.

!!! warning "Use the analytic Jacobian for a stratified core"
    Aragog logs a warning when a stratified core uses finite differences. In addition to the error of an old Jacobian, the finite-difference increment of a layer temperature can be too small. Aragog integrates the change of this temperature since the start of the call. While the change is near zero, its increment can be below the spacing of floating-point numbers near 5000 K, about $10^{-12}$ K, and is lost when Aragog adds the start temperature. These columns of the Jacobian are then zero or inaccurate. A 4000 yr call over a partially molten mantle did not end within 900 s, neither with these settings nor with the CVODE defaults.

To use other settings, call `solver.set_cvode_newton_options()` before `solve()`. CVODE checks the Jacobian interval only when it sets up the linear solver, so a new Jacobian on every step needs both `lsetup_frequency=1` and `jac_eval_frequency=1`. After a rejected step, CVODE can still use the Jacobian of the rejected attempt. With finite differences this is the most expensive setting, and it does not correct an increment that is too small.

## Effect and cost of the Newton settings

The 20 yr call of `tests/test_step_bound.py` uses finite differences and starts in a partially molten mantle. We repeated it from 14 starts that differ by a relative $10^{-10}$. With the CVODE defaults, 12 starts ended with the success flag, but the entropy of the lowest cell was 0.6 to 115 J/kg/K away from a solution at a relative tolerance of $10^{-10}$. The other 2 starts did not end within 240 s. With the settings in the table, all 14 starts took 645 steps and ended within 0.02 J/kg/K of that solution.

The cost depends on the state. On one CPU, the three solves of the [solid-state convection tutorial](../Tutorials/solid_state_convection.md) took 17.3 s of CPU time with rheology off and 37.7 s with rheology on, against 12.2 s and 28.5 s with the CVODE defaults. The first 100 yr of the partially molten example `abe_mixed_lookup.cfg` took 131 s, against 532 s with the CVODE defaults.

## If the CVODE binding is missing

If Aragog cannot import `sundials4py`, the entropy solver uses SciPy `BDF` for a stratified core and `Radau` otherwise. The import warning names Radau in both cases. The next solver message at `INFO` level gives the method in use. A stratified core rejects an explicit request for `energy.solver_method = "radau"`.

## Why JAX

Without an analytic Jacobian, CVODE uses finite differences. The cost depends on the matrix:

- **Banded.** The `quasi_steady` core couples only cells that are at most 2 apart. CVODE perturbs several variables together and needs at most 5 evaluations of the right-hand side.
- **Dense.** The other core boundary conditions, a sub-grid lid and the lid stress law of the solid rheology need the full matrix. For $N$ state variables, CVODE perturbs one variable at a time and needs $N$ evaluations.

With a registered factory, JAX differentiates the rates, so there is no finite-difference step to choose.
JAX builds the matrix in passes: a forward pass is the derivative of all rates along 1 direction, and a reverse pass is the derivative of 1 number by all state variables.
The cost again depends on the case.
The first 2 cases below need a mesh of at least 3 cells, and 1 more forward pass checks their matrix:

- **No sub-grid lid, no stratified core and no lid stress law.** [3 to 7 forward passes](jax_jacobian_factory.md#how-the-jacobian-is-built) give the matrix.
- **The lid stress law** in `core_module` with `lid_base_mode = "rheological"`, without a sub-grid lid or a stratified core. [14 forward and 7 reverse passes](jax_jacobian_factory.md#the-lid-stress-law) give the matrix.
- **All other cases with a JAX factory**, also a mesh of fewer than 3 cells. JAX uses 1 reverse pass for each rate: $N$ passes for $N$ state variables.

## How the factory plumbing works

PROTEUS registers a JAX factory on the solver instance before calling `solve()`:

```python
from aragog import EntropySolver
from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

solver = EntropySolver.from_file(config_path, eos_dir)
solver.initialize()
solver.set_initial_entropy(...)


def factory(scales, core_bc_mode):
    rhs, jac, _info = build_jax_rhs_and_jacobian(
        eos_jax, phase_params, mesh_arrays, boundary_params, heating, scales,
        core_bc_mode=core_bc_mode,
        radio_isotope_params=radio,
        core_module_budget=getattr(solver, '_core_module_budget', None),
        core_module_q_radio=float(getattr(solver, '_core_module_q_radio', 0.0)),
        core_module_ra_crit_cmb=getattr(solver, '_core_module_ra_crit_cmb', None),
    )
    return rhs, jac


solver.set_jax_cvode_factory(factory)
solver.solve()
```

`eos_jax`, `phase_params`, `mesh_arrays` and `boundary_params` are the JAX pytrees of the EOS tables, the phase parameters, the mesh and the boundary conditions (`EntropyEOS_JAX`, `PhaseParams`, `MeshArrays`, `BoundaryParams`), `heating` is the internal heating per cell that does not change with time \[W/kg\] (tidal), and `radio` is the 5-tuple `(heat_prod, abundance, concentration, t0_years, half_life_years)` of the isotopes, or `()`, so that the trace evaluates the radiogenic heating at the integrator time; the 3 `core_module` arguments are needed only for `core_bc = "core_module"`. The PROTEUS wrapper rebuilds the mesh and boundary pytrees from the live solver on every call. With [a flux that follows the surface](surface_flux_slope.md), `solve()` compares the slope, the reference temperature and the flux value of `boundary_params` with its own settings and refuses a stale one with a `ValueError`. `solve()` calls `factory(scales, core_bc_mode)` and hands the pair `(rhs, jac)` to CVODE; `build_jax_rhs_and_jacobian` also returns a dict of diagnostics. CVODE calls `rhs(t, y, ydot)` and `jac(t, y, fy, J)` on nondimensional time and state. Both callables are JIT-compiled on first call; subsequent calls hit the compiled binary directly.

When `use_jax_jacobian = true` but no factory is registered (e.g. standalone Aragog tests), CVODE uses finite differences with the matching [Newton settings](#newton-settings). A registered factory that raises `UnsupportedCoreBCError` (`core_bc` `bower2018` or `gradient`, which have no JAX right-hand side) gives the same fallback after a warning; any other factory error stops the solve.

## When to opt out

Use `use_jax_jacobian = false` when:

- Debugging an integrator divergence and you want a numerical Jacobian as a sanity reference.
- Comparing two runs that both use finite differences. Match the Newton settings and tolerances as well.

Use `solver_method = "bdf"` (or `"radau"` for a core without a stratified layer) when:

- `sundials4py` cannot load on the host.
- Bisecting a regression: scipy paths are simpler to instrument and have fewer hidden caches.
- Running short pure-numpy unit tests where CVODE setup overhead dominates.

## Verification

The JAX RHS must produce the same numerical result as the numpy `EntropyState.update` to floating-point precision. The verification suite asserts this for every public flux contribution; see [first-principles verification](../Validation/numerics.md) for the parity tests and [code architecture](code_architecture.md) for the file-level layout.
