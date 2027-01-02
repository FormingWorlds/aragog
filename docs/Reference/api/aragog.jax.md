# `aragog.jax`

The `aragog.jax` package contains JAX-traceable replicas of the EOS, phase evaluator, and dSdt right-hand side. They are used to build an [analytic Jacobian](../../Explanations/jax_jacobian_factory.md#how-the-jacobian-is-built) and feed it to SUNDIALS CVODE through the registered factory in `aragog.solver.cvode_jax`.

Every solve imports this package, through `aragog.jax.nondim`, so JAX and equinox are core dependencies. The numpy path in `aragog.solver.entropy_state` remains the reference implementation and is exercised by the standalone tests; both must agree to numerical precision (see [first-principles verification](../../Validation/numerics.md)).

For when and why to opt into the JAX path, see [CVODE and JAX-derived Jacobians](../../Explanations/cvode_jax.md).

| Submodule | Role |
|-----------|------|
| [`aragog.jax.eos`](#aragogjaxeos) | `EntropyEOS_JAX`, the JAX-traceable P-S table loader, and `PhaseState`, the per-cell phase cache. It holds the lookups of `aragog.eos.EntropyEOS` that the solver needs. |
| [`aragog.jax.phase`](#aragogjaxphase) | `PhaseParams`, `MeshArrays`, `PhaseProperties`, `FluxOutput`, `compute_fluxes`, `compute_mlt`, `evaluate_phase`. SPIDER-parity two-stage blend, mixing-length convection, and pure-functional flux assembly. |
| [`aragog.jax.solver`](#aragogjaxsolver) | `BoundaryParams`, `SolveResult` and the rates that JAX differentiates. CVODE uses both the rates and their Jacobian. |
| [`aragog.jax.nondim`](#aragogjaxnondim) | `NonDimScales`. Reference scales used to non-dimensionalise state and time before passing them to the integrator. |

## `aragog.jax.eos`

JAX-traceable P-S equation of state. Loads SPIDER-format two-phase tables and provides `temperature`, `density`, `melt_fraction`, and the latent-heat / phase-boundary derivatives via `jax.jit`-compatible bilinear interpolation.

The interpolation is linear between the table nodes, so its derivative in entropy jumps at a node. Exactly at an entropy node inside the table, JAX returns the slope of the cell above the node. If the solidus lies exactly on a node of the solid table, that cell is not the one of the pure solid. At the first and the last entropy of a table JAX returns half the slope of the adjacent cell.

::: aragog.jax.eos
    options:
      members:
        - EntropyEOS_JAX
        - PhaseState

## `aragog.jax.phase`

`PhaseParams.mush_buoyancy` sets the [buoyancy law](../../Explanations/mush_buoyancy.md) at compile time. Use `PhaseParams.from_parameters` to pass the solver settings to JAX. The solver rejects a compiled right-hand side with a different law. A right-hand side without a declared law counts as `"mean"`.

Phase-aware property evaluation and flux assembly. `evaluate_phase` performs the SPIDER two-stage tanh blend at one cell; `compute_fluxes` is a pure function that returns the heat flux, mass flux and eddy diffusivity at the basic nodes and the internal heating at the staggered nodes; `aragog.jax.solver` forms the right-hand side from them.

::: aragog.jax.phase
    options:
      members:
        - PhaseParams
        - MeshArrays
        - PhaseProperties
        - FluxOutput
        - compute_fluxes
        - compute_mlt
        - evaluate_phase

## `aragog.jax.solver`

`solve_entropy` serves the parity tests and gradient-based sensitivity studies. With CVODE, `aragog.solver.entropy_solver` controls the integration and the factory supplies the rates and their Jacobian.

::: aragog.jax.solver
    options:
      members:
        - BoundaryParams
        - SolveResult

## `aragog.jax.nondim`

Reference scales used internally to non-dimensionalise the state vector and time before they enter the integrator. The triplet `(state_scale, rhs_scale, t_ref)` is built from `EntropySolver._S_ref`, `_dSdr_ref`, and `_t_ref_yr`; it is not user-configurable.

::: aragog.jax.nondim
    options:
      members:
        - NonDimScales
