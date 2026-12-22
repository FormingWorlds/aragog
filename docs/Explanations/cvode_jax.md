# CVODE with JAX-derived Jacobians

The default integrator in Aragog is SUNDIALS CVODE via [`sundials4py`](https://pypi.org/project/sundials4py/7.9.0/). CVODE uses Newton iteration to solve the implicit equations at each step.

The Jacobian describes how the rates of change respond to changes in the state variables, including mantle entropy and, for `core_module`, core temperature. Aragog can supply an analytic Jacobian through JAX or let CVODE estimate it by finite differences.

## Why CVODE

The mantle equations are stiff. Near the rheological transition, at melt fraction $\phi \approx 0.4$, the heat flux can change rapidly. Conductive cells far from the transition can evolve much more slowly.

## Newton settings

With finite differences or a stratified core, the entropy solver uses the CVODE defaults for the Newton convergence coefficient, the interval between linear solver setups and the interval between Jacobian updates. For example, in the `abe_mixed_lookup.cfg` run with finite differences, a coefficient of `1e-6` led to repeated convergence failures. In the first 100 failed attempts, the Newton correction decreased but remained too large after 10 iterations. In a stratified core, round-off in neighbouring shell temperatures can change the heat flux enough to keep the Newton correction above a strict convergence threshold. This effect can cause repeated step reductions as the integration tolerances decrease.

With an analytic Jacobian and no stratified core, the entropy solver uses a dimensionless convergence coefficient of `1e-6` (`NonlinConvCoef`) and requests a linear solver setup every step (`LSetupFrequency = 1`). It also requests a fresh Jacobian every step (`JacEvalFrequency = 1`).

CVODE checks the Jacobian interval when it sets up the linear solver. To request a fresh Jacobian at each step with any core model, call `solver.set_cvode_newton_options(lsetup_frequency=1, jac_eval_frequency=1)` before `solve()`.

In the [solid-state convection tutorial](../Tutorials/solid_state_convection.md), the three solves on one CPU used finite differences. With a convergence coefficient of `1e-6` and a linear solver setup every step, they took 1330 s with a Jacobian update every step and 100 s with a 50-step interval. Both runs gave the same 15 lines of output. A separate reference run with the CVODE defaults for all three controls took 68 s. The reference used a sharp switch for the onset of convection. The printed peak convective heat flux differed both with rheology off and with rheology on. The printed peak eddy diffusivity differed only with rheology off. The reference time cannot isolate the effect of the Newton settings.

## If the CVODE binding is missing

If Aragog cannot import `sundials4py`, the entropy solver uses SciPy `BDF` for a stratified core and `Radau` otherwise. The import warning names Radau in both cases. The next solver message at `INFO` level gives the method in use. A stratified core rejects an explicit request for `energy.solver_method = "radau"`.

## Why JAX

Without a registered JAX factory, CVODE computes the dense Jacobian by finite differences. For $N$ state variables it perturbs one variable at a time, so each Jacobian costs $O(N)$ evaluations of the right-hand side.

With a registered factory, Aragog uses `jax.jacrev` to differentiate the right-hand side with respect to the state. This avoids the choice of a finite-difference step for each variable.

## How the factory plumbing works

PROTEUS registers a JAX factory on the solver instance before calling `solve()`:

```python
from aragog import EntropySolver
from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

solver = EntropySolver.from_file(config_path)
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
result = solver.solve()
```

`eos_jax`, `phase_params`, `mesh_arrays` and `boundary_params` are the JAX pytrees of the EOS tables, the phase parameters, the mesh and the boundary conditions (`EntropyEOS_JAX`, `PhaseParams`, `MeshArrays`, `BoundaryParams`), `heating` is the internal heating per cell that does not change with time \[W/kg\] (tidal), and `radio` is the 5-tuple `(heat_prod, abundance, concentration, t0_years, half_life_years)` of the isotopes, or `()`, so that the trace evaluates the radiogenic heating at the integrator time; the 3 `core_module` arguments are needed only for `core_bc = "core_module"`. The PROTEUS wrapper rebuilds the mesh and boundary pytrees from the live solver on every call. `solve()` calls `factory(scales, core_bc_mode)` and hands the pair `(rhs, jac)` to CVODE; `build_jax_rhs_and_jacobian` also returns a dict of diagnostics. CVODE calls `rhs(t, y, ydot)` and `jac(t, y, fy, J)` on nondimensional time and state. Both callables are JIT-compiled on first call; subsequent calls hit the compiled binary directly.

When `use_jax_jacobian = true` but no factory is registered (e.g. standalone Aragog tests), CVODE uses finite differences. The Newton coefficient and both update intervals then take their CVODE defaults. A registered factory that raises `UnsupportedCoreBCError` (`core_bc` `bower2018` or `gradient`, which have no JAX right-hand side) gives the same fallback after a warning; any other factory error stops the solve.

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
