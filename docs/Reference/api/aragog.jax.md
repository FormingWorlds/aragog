# `aragog.jax`

The `aragog.jax` package contains JAX-traceable replicas of the EOS, phase evaluator, and dSdt right-hand side. They are used to build an [analytic Jacobian](../../Explanations/jax_jacobian_factory.md#how-the-jacobian-is-built) and feed it to SUNDIALS CVODE through the registered factory in `aragog.solver.cvode_jax`.

Every solve imports this package, through `aragog.jax.nondim`, so JAX and equinox are core dependencies. The numpy path in `aragog.solver.entropy_state` remains the reference implementation and is exercised by the standalone tests; both must agree to numerical precision (see [first-principles verification](../../Validation/numerics.md)).

For when and why to opt into the JAX path, see [CVODE and JAX-derived Jacobians](../../Explanations/cvode_jax.md).

| Submodule | Role |
|-----------|------|
| [`aragog.jax.eos`](#aragogjaxeos) | `EntropyEOS_JAX`, the JAX-traceable P-S table loader, and `PhaseState`, the per-cell phase cache. Mirrors the public surface of `aragog.eos.EntropyEOS`. |
| [`aragog.jax.phase`](#aragogjaxphase) | `PhaseParams`, `MeshArrays`, `PhaseProperties`, `FluxOutput`, `compute_fluxes`, `compute_mlt`, `evaluate_phase`. SPIDER-parity two-stage blend, mixing-length convection, and pure-functional flux assembly. |
| [`aragog.jax.solver`](#aragogjaxsolver) | `BoundaryParams`, `SolveResult`. The standalone JAX solve path used by the verification suite; in production the JAX path supplies only the Jacobian and CVODE drives the integration. |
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

Phase-aware property evaluation and flux assembly. `evaluate_phase` performs the SPIDER two-stage tanh blend at one cell; `compute_fluxes` is the pure-functional RHS that returns heat flux at basic nodes, internal heating at staggered nodes, eddy diffusivity, and capacitance.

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

Standalone JAX solve path used by the verification suite. The production path uses CVODE driven by `aragog.solver.entropy_solver` and only borrows the right-hand side and its Jacobian from JAX; this module's `solve_entropy` is kept for parity tests and gradient-based sensitivity studies.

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
