# The JAX Jacobian factory pattern

Aragog's production integrator path is SUNDIALS CVODE with an analytic Jacobian built by JAX. The design choice that makes this practical is the **factory pattern**: the solver does not own the JAX trace itself but accepts a callable that *constructs* the (RHS, Jacobian) pair from the bound mesh, EOS, phase parameters, and boundary conditions at solve time.

This page explains why the factory is the unit of separation and what its consequences are.

## What the factory returns

`build_jax_rhs_and_jacobian` (in `aragog.solver.cvode_jax`) takes the runtime state of an `EntropySolver`:

- the staggered + basic mesh arrays,
- the JAX-friendly EOS (`EntropyEOS_JAX`),
- the bound `PhaseParams`,
- the bound `BoundaryParams`,
- the radiogenic + tidal heating closures,

and returns a tuple `(rhs, jac, info)`:

- `rhs(t, y, ydot)` writes the rate of each state into `ydot`,
- `jac(t, y, fy, J)` writes the derivative of each rate with respect to each state into the full matrix `J`,
- `info` is a dict of diagnostics, such as the number of calls.

Both callables run compiled JAX programs. CVODE calls them like any other right-hand side and Jacobian; it never sees the JAX layer directly.

## How the Jacobian is built

How does the solver get a matrix of 320 by 320 derivatives without 320 derivative passes? Most of its entries are 0, because a cell exchanges heat only through its 2 faces. The solver therefore computes many columns at once, with 3 to 5 passes for any number of cells. One more pass checks the matrix.

### Columns that share a pass

A forward product is the derivative of all rates along one direction in state space. It costs a few evaluations of the right-hand side. Along the direction of 1 state it gives 1 column of the Jacobian. Along the sum of several states it gives the sum of their columns. If no rate depends on 2 of these states, each entry of the sum belongs to exactly 1 column, so nothing is lost[^cite-gebremedhin2008].

The entropy of cell $i$ changes the rates of cells $i-1$, $i$ and $i+1$. So every third cell can share a pass, and 3 passes cover a column of any length. The states of the core boundary change this at the lowest cell only:

| `core_bc` | States after the $N$ cells | What the lowest cell and the core states depend on | Passes |
|---|---|---|---|
| `quasi_steady` | none | the 2 lowest cells | 3 |
| `energy_balance` | the entropy gradient at the core-mantle boundary (CMB) | the 2 lowest cells and the gradient | 3 |
| `core_module` | the gradient and the core temperature | the 2 lowest cells, the top cell and both core states | 5 |

With `core_module` the CMB flux takes a critical Rayleigh number that depends on the temperature difference across the mantle. The temperature of the top cell sets this difference, so the top cell reaches the lowest rates and needs a pass of its own.

For 320 cells with `energy_balance`, 1 matrix takes about 4 ms on 1 thread of an Intel Xeon Gold 6148, with the check below. The dense form takes about 32 ms there.

`_local_support` in `aragog.solver.cvode_jax` is the only place that holds these dependencies. A new term that couples other cells must be added there.

### The check in every call

A term that couples distant cells but is missing in `_local_support` would give a wrong matrix. Each call therefore takes 1 more forward product, of the complete right-hand side along a random direction $v$, and compares it with the matrix times $v$. For each rate the 2 numbers must agree within $10^{-6}$ of the largest entry of its row (`JAC_CHECK_TOL`). Round-off alone stays below this limit. It gives at most $2 \times 10^{-15}$ of the row in the steps of a planet run and $3 \times 10^{-8}$ in a mantle of 320 cells with a random entropy in each cell. A false alarm would cost only time, because the dense matrix is correct too.

- **The difference is too large.** A rate depends on a distant state. The solver replaces the matrix by the dense one in the same call, keeps the dense form until the end of the solve and logs 1 warning that names the rate.
- **The state holds a NaN or an infinity.** CVODE can try such a state and reject it. The solver takes the dense matrix for this call only, without a warning.

A wrong Jacobian does not change the equations. It makes the Newton iteration of CVODE converge slowly or fail, and the steps get shorter.

### When the matrix is dense

3 options couple many cells, so their Jacobian has no such structure: the sub-grid surface lid, the stably stratified layer of the core (`stratification = true`) and the lid stress law of the solid rheology (`stress_closure_mode = "lid"`). A mesh of fewer than 3 cells has no 3 groups. In these cases `jax.jacrev` builds the dense matrix by reverse-mode differentiation, with 1 pass per rate. JAX compiles this program only when a call needs it.

**Where this is checked.** `tests/test_cvode_jax_local.py` compares the matrix with `jax.jacrev` on molten, mushy, solid and mixed mantles, within $10^{-12}$ of the largest entry of the row, and adds a distant dependence that the check must find.

## Why a factory and not a method

The Jacobian depends on more than just `(t, y)`. It depends on the EOS tables, the mesh geometry, the radiogenic heating closure, the boundary-condition mode, and the phase parameters. All of these are *constants* over a single `solve()` call but vary across calls (PROTEUS rebuilds the mesh on every Zalmoxis re-solve).

Three competing designs were considered:

1. **Make `EntropySolver` own the JAX trace.** The solver would import JAX at module load time and build the trace for every solve, also on the scipy paths that do not use it.

2. **Build the trace lazily inside `solve()`.** The trace then has to walk into `self.parameters`, which is a `Parameters` dataclass with numpy arrays and Python floats. JAX cannot trace through `Parameters` directly; it would have to be unpacked at every call. The unpacking is non-trivial (e.g. `mesh.basic_radii`, `eos._tables['temperature_solid']`) and would couple the solver class to the JAX representation.

3. **Factory pattern (the chosen design).** The solver exposes a `set_jax_cvode_factory` hook. PROTEUS (or any caller that has JAX installed) imports `build_jax_rhs_and_jacobian` and registers it once. Inside `solve()`, the solver calls the factory with the already-unpacked mesh / EOS / params and gets back the two callables. The solver class does not build the JAX trace itself. The factory function lives in a module that is only imported by callers who explicitly opt in.

The third option keeps the JAX trace out of the solver class and lets the factory be the only place that knows the trace shape. Refactors of the JAX layer (e.g. splitting `compute_fluxes` into smaller pieces, adding a new flux contribution) only touch `cvode_jax.py` and `aragog.jax.phase`; the solver is unaffected.

## What "registered before solve()" means

`EntropySolver.set_jax_cvode_factory(factory)` stores the factory on the instance: a callable `factory(scales, core_bc_mode)` that calls `build_jax_rhs_and_jacobian` with the bound runtime objects and returns its first 2 items (example in [CVODE and JAX](cvode_jax.md)). When `solve()` runs with `solver_method = 'cvode'` and `use_jax_jacobian = true`, it:

1. Calls `factory(scales, core_bc_mode)`,
2. Hands the resulting `(rhs, jac)` to CVODE,
3. Lets CVODE drive the integration.

If the factory is not registered, the solver silently falls back to CVODE's built-in finite-difference Jacobian. This is intentional: a caller that registers no factory still gets a working (slower) path. A registered factory that raises `UnsupportedCoreBCError` (`core_bc` `bower2018` or `gradient`) gives the same path after a warning; any other exception from the factory propagates out of `solve()`.

The fallback is deliberate: a standalone run that registers no factory still solves. The cost is that a misconfigured environment (JAX installed, factory not registered) silently runs at FD-Jacobian speed instead of failing loudly. Mitigations:

- The CLI emits a one-line `INFO` at solve time naming the active Jacobian path.
- `aragog --versions` lists JAX, so a bug report on slow integration can be diagnosed remotely.
- With `backend = 'jax'`, the PROTEUS wrapper registers the factory when JAX imports and the install succeeds. When either step fails, it registers none and logs a warning (with `PROTEUS_CI_NIGHTLY=1` the failure is an error); a separation buoyancy that differs from the config stops the run. Standalone users who care about speed read the docs.

## Bit-parity with the numpy path

Every flux contribution in `aragog.jax.phase` is constructed to match the numpy `EntropyState.update` to floating-point precision. The verification suite asserts equality on a per-component basis (conduction, convection, gravitational separation, mixing) for representative `(P, S, T, mesh)` tuples; see [first-principles verification](../Validation/numerics.md).

Bit-parity is the contract that lets the JAX path be the production default without breaking a regression that was tuned against numpy. If the numpy path is being used as a "ground truth" and the JAX trace diverges, the parity tests catch the drift before it lands.

## When the factory itself is the problem

A run that hits unexpected divergence under JAX but converges under FD points to a problem in the trace, not in CVODE. Diagnostic loop:

1. Set `use_jax_jacobian = false`, rerun. If it converges, the bug is in the trace.
2. Add a print of `jac(t, y)` at the failing step to the factory; compare against a numerical Jacobian computed by FD. The 2 must agree within the error of the finite difference.
3. If they do not match, suspect a non-differentiable branch (a tanh switch with too-narrow width, a `where` over a NaN, a JAX-unfriendly clip).

For broader CVODE+JAX rationale and the full integrator dispatch decision tree see [CVODE and JAX](cvode_jax.md). For the actual flux assembly under each path see [Heat transport](heat_transport.md).

[^cite-gebremedhin2008]: A. H. Gebremedhin, A. Pothen, A. Walther, *[Exploiting Sparsity in Jacobian Computation via Coloring and Automatic Differentiation: A Case Study in a Simulated Moving Bed Process](https://doi.org/10.1007/978-3-540-68942-3_29)*, Advances in Automatic Differentiation, 327-338, 2008.
