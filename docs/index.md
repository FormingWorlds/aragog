# Aragog

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Docs](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/docs.yaml?branch=main&label=Docs)](https://proteus-framework.org/aragog/)
[![Coverage](https://img.shields.io/codecov/c/github/FormingWorlds/aragog?label=coverage&logo=codecov)](https://app.codecov.io/gh/FormingWorlds/aragog)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/ci_tests.yml?branch=main&label=Unit%20Tests)](https://github.com/FormingWorlds/aragog/actions/workflows/ci_tests.yml)
[![Integration Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/nightly.yml?branch=main&label=Integration%20Tests)](https://github.com/FormingWorlds/aragog/actions/workflows/nightly.yml)

**Aragog** is a 1-D, two-phase, spherically symmetric interior dynamics solver with a mixing-length convective closure, part of the [PROTEUS](https://proteus-framework.org/PROTEUS) coupled atmosphere-interior evolution framework.

Two design choices define Aragog's approach:

- **[Mixing-length theory](Explanations/mixing_length.md) (MLT)** closes the convective heat flux *locally* at every radial node. The full radial entropy profile $S(r,t)$ is the prognostic variable, so solidification fronts, retained melt pockets, and EOS-resolved adiabats are recovered without an assumed reference state.
- **[Two-phase flow](Explanations/two_phase_flow.md)** represents the mushy mantle as a coexisting solid + melt mixture at every node. Gravity can separate melt and solid there, and the lever rule includes the latent heat continuously through the partial-melt regime. The convective flux carries this latent heat too ([The heat flux of a mush](Explanations/mush_heat_flux.md)).

Together, MLT and two-phase flow let Aragog resolve the partial-melt window between first crystallisation and final solidification, where atmospheric outgassing, surface volatile budgets, and the timing of solidification are shaped by the coupled mantle-atmosphere evolution.
The mantle is integrated as a stiff initial-value problem with SUNDIALS CVODE (default), which can use a Jacobian derived by JAX; scipy `Radau` and `BDF` are available as fall-backs; conduction, convection (MLT), gravitational separation, radiogenic heating, and tidal heating each contribute as configurable flux or source terms.

!!! note "Forming Worlds fork"
    This documentation describes the version of Aragog integrated into the [PROTEUS framework](https://proteus-framework.org/PROTEUS). For the original project, see [ExPlanetology](https://aragog.readthedocs.io).

!!! tip "New to Aragog?"
    See the **[Getting Started guide](getting_started.md)** for installation, first run, and basic usage.

!!! info "Standalone or PROTEUS-integrated?"
    Aragog is used in two distinct ways: as a standalone Python library, or as the interior energetics module inside the PROTEUS coupled framework. The two paths share the same numerical core but differ at the configuration boundary. See [Standalone usage](How-to/usage-paths.md) or [Coupling Aragog to PROTEUS](How-to/proteus_coupling.md) before picking a How-to or Tutorial.

## Features

- **Entropy formulation**: the prognostic variable is specific entropy $S(r,t)$. $(P, S)$ EOS tables give the properties of the pure phases and the phase boundaries. The melt fraction follows from the entropy by the lever rule, and the mush properties from both phases, so the latent heat enters through the entropy difference of solidus and liquidus.
- **Staggered finite-volume mesh**: entropy at cell centres (staggered nodes), fluxes at cell faces (basic nodes). The mesh is built in radius or in mass coordinate and can be refined at both ends. In mass coordinate a bracketed root search gives the radii.
- **Stiff implicit time integration**: SUNDIALS CVODE via `sundials4py` is the default (`solver_method = "cvode"`). Aragog sets up the linear solver on every step and chooses the other [Newton settings](Explanations/cvode_jax.md#newton-settings) from the Jacobian and the core. SciPy `Radau` and `BDF` are available as fall-backs (`solver_method = "radau"` / `"bdf"`). A phase-aware `max_step` reduction caps the step size near solidus and liquidus crossings.
- **Multiple core boundary conditions**: ``quasi_steady`` (heat-capacity-weighted flux partition, state vector length $N$), ``energy_balance`` (SPIDER-parity ODE evolution of the CMB entropy gradient, length $N+1$), ``gradient`` (entropy gradient as the primary state field, length $N+2$), a ``bower2018`` mode for parity testing, and a ``core_module`` mode that evolves the core with inner-core growth (length $N+2$). A stratified core layer and the subgrid lid add further states.
- **Single phase evaluator backed by P-S tables**: `EntropyPhaseEvaluator` wraps the loaded `EntropyEOS` and reproduces SPIDER's ``EOSEval_Composite_TwoPhase`` blending rules between solid, mixed, and liquid regimes via tanh smoothing across the phase boundaries.
- **Configurable heat transport**: conduction, convection (MLT with smooth viscous/inviscid blend at $Re_\mathrm{crit} = 9/8$), gravitational separation of melt, radiogenic heating, and tidal heating; the mixing flux of Bower et al. (2018)[^cite-bower2018] Eq. 9 is an option for comparisons. Each is independently switchable.
- **JAX analytic Jacobian**: JAX can derive the [Jacobian for CVODE](Explanations/jax_jacobian_factory.md#how-the-jacobian-is-built) from the right-hand side. Where each rate depends only on a few cells, 3 to 7 forward passes, each a derivative of all rates along 1 direction, give the matrix of a mesh with at least 3 cells.
- **TOML configuration**: TOML config files, checked at load. The INI (`.cfg`) format is also accepted; TOML is recommended for new work.
- **Programmatic output via `SolverOutput`**: a dataclass returned by `EntropySolver.get_state()` carries the staggered-node profiles ($S$, $T$, $\phi$, $\rho$, $\eta$), basic-node fluxes ($F_\mathrm{cond}$, $F_\mathrm{conv}$, $F_\mathrm{grav}$, $F_\mathrm{mix}$, $\partial S/\partial r$), scalar diagnostics ($T_\mathrm{magma}$, $T_\mathrm{core}$, $\Phi_\mathrm{global}$, $E_\mathrm{th}$, $C_p^\mathrm{eff}$, $F_\mathrm{heat}^\mathrm{total}$), and the integration status flag used by the PROTEUS retry ladder.

!!! info "PROTEUS framework"
    When used within PROTEUS, Aragog is called at every coupling timestep to update the mantle temperature profile, surface temperature, and heat fluxes. The documentation for PROTEUS can be found [here](https://proteus-framework.org/PROTEUS).

## Quick links

<div class="grid cards" markdown>

-   :material-download: **Install**

    [Go to installation guide](How-to/installation.md)

-   :material-tune: **Configure**

    [Go to configuration](How-to/configuration.md)

-   :material-rocket-launch: **Use Aragog**

    [Go to usage](How-to/usage.md)

-   :material-book-open-variant: **Understand the model**

    [Go to model overview](Explanations/model.md)

-   :material-code-braces: **Browse the API**

    [Go to API reference](Reference/api/index.md)

-   :material-github: **Contribute / browse code**

    [Go to source code](https://github.com/FormingWorlds/aragog)

-   :material-bug: **Raise an issue**

    [Go to issues](https://github.com/FormingWorlds/aragog/issues)

-   :material-email: **Get in touch**

    [Go to contact](Community/contact.md)

</div>

## Citation

If you use Aragog in published work, please cite the original numerical method paper and, where applicable, the PALEOS multiphase EOS framework that supplies the production-run $(P, S)$ tables:

- the numerical method: Bower et al. (2018)[^cite-bower2018];
- the PALEOS equations of state: Attia et al. (2026)[^cite-attia2026].

## Code availability

- [PROTEUS distribution (Forming Worlds)](https://github.com/FormingWorlds/aragog)
- [Upstream repository (ExPlanetology)](https://github.com/ExPlanetology/aragog)

If you plan to contribute to Aragog, please read our [Code of Conduct](Community/CODE_OF_CONDUCT.md) and [contributing guidelines](Community/CONTRIBUTING.md).
If you are running into problems, please do not hesitate to raise an [Issue](https://github.com/FormingWorlds/aragog/issues).

## License

Apache License 2.0. See [the included license](https://github.com/FormingWorlds/aragog/blob/main/LICENSE).

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [arXiv:2605.03741](https://arxiv.org/abs/2605.03741). [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
