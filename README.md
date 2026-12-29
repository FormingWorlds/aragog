# Aragog

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Docs](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/docs.yaml?branch=main&label=Docs)](https://proteus-framework.org/aragog)
[![codecov](https://img.shields.io/codecov/c/github/FormingWorlds/aragog?label=coverage&logo=codecov)](https://app.codecov.io/gh/FormingWorlds/aragog)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/ci_tests.yml?branch=main&label=Unit%20Tests)](https://github.com/FormingWorlds/aragog/actions/workflows/ci_tests.yml)
[![Integration Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/nightly.yml?branch=main&label=Integration%20Tests)](https://github.com/FormingWorlds/aragog/actions/workflows/nightly.yml)

**1-D two-phase interior dynamics solver with mixing-length convective closure.**

Aragog integrates the spherically symmetric specific-entropy equation for a partially molten silicate mantle from the core-mantle boundary to the surface. Two design choices define Aragog's approach:

- **Mixing-length theory (MLT)** closes the convective heat flux *locally* at every radial node. The full radial entropy profile $S(r,t)$ is the prognostic variable, so solidification fronts, retained melt pockets, and EOS-resolved adiabats are recovered without an assumed reference state. See [Mixing-length theory](https://proteus-framework.org/aragog/Explanations/mixing_length).
- **Two-phase flow** treats the mushy mantle as a coexisting solid + melt mixture at every node. This activates gravitational separation of melt and solid and a continuous (lever-rule) treatment of latent heat through the partial-melt regime. See [Two-phase flow in Aragog](https://proteus-framework.org/aragog/Explanations/two_phase_flow).

Together, MLT and two-phase flow let Aragog resolve the partial-melt window between first crystallisation and final solidification, where atmospheric outgassing, surface volatile budgets, and the timing of solidification are shaped by the coupled mantle-atmosphere evolution.
Aragog is part of the [PROTEUS](https://proteus-framework.org/PROTEUS) coupled atmosphere-interior evolution framework and is its production interior-energetics backend.

- Documentation: <https://proteus-framework.org/aragog>
- Source code: <https://github.com/FormingWorlds/aragog>

## Features

- **Entropy-form, two-phase interior dynamics solver.** Specific entropy $S(r,t)$ at staggered nodes is the main state variable (the core boundary and the surface lid can add further ones, and `core_bc = "gradient"` integrates the entropy gradient instead); $T$, $\rho$, $c_p$ and $(\partial T/\partial P)_S$ are read from PALEOS or SPIDER-format pressure-entropy tables, and $\phi$ and $\alpha$ follow from them. Lever-rule blending and gravitational separation enter the energy budget continuously across the solidus and liquidus.
- **Mixing-length theory with smooth viscous-to-inviscid blend.** Convective eddy diffusivity $\kappa_h$ is built per cell from the local entropy gradient, gravity, density, viscosity, and a mixing length $l(r)$, with a tanh blend at $\mathrm{Re}_\mathrm{crit} = 9/8$. Captures both the laminar and turbulent regimes inside one closure.
- **Time integration.** The entropy solver uses SUNDIALS CVODE via `sundials4py` by default. It uses an analytic Jacobian when `use_jax_jacobian = true` and a compatible JAX factory is registered. If Aragog cannot import `sundials4py`, the entropy solver uses SciPy `BDF` for a stratified core and `Radau` otherwise.
- **SPIDER bit-parity boundary conditions.** Default `core_bc = "energy_balance"` evolves $dS/dr|_\mathrm{cmb}$ as an extra ODE state, mirroring SPIDER's `bc.c:76-131`. Four other modes are available: `quasi_steady`, `gradient` and `bower2018` for parity testing and quick exploration, and `core_module`, which evolves the core with inner-core growth.
- **Per-call mass-weighted $\Delta\Phi$ cap.** SUNDIALS root function returns at the exact step where the change of the global melt fraction, or of the melt fraction of one cell, first reaches the configured limit; required at the rheological transition where any rate estimate from $t = 0$ overshoots within the call window and stalls the adaptive $dt$.
- **Coupling to Zalmoxis.** The mesh, the density and the per-node gravity profile of the structure solver are accepted via `eos_method = 2` and `mass_coordinates = true`, and the P-S tables come from `eos_dir`, so the interior dynamics solve and the structure solve share a single self-consistent mantle.
- **Configurable radiogenic and tidal heating.** Six radionuclides ($^{40}\mathrm{K}$, $^{232}\mathrm{Th}$, $^{235}\mathrm{U}$, $^{238}\mathrm{U}$ for present-day heating; $^{26}\mathrm{Al}$ and $^{60}\mathrm{Fe}$ for early-Solar-System studies) plus a per-staggered-node tidal-heating array.

## Quick start

### Install

```sh
git clone git@github.com:FormingWorlds/aragog.git
cd aragog
pip install -e ".[test,docs]"
```

The standard installation includes CVODE, JAX and Equinox. The `test` and `docs` extras install the test and documentation tools. For the [supported platforms](https://proteus-framework.org/aragog/How-to/installation), see the installation guide.

```sh
pip install fwl-aragog
aragog --versions
```


### Equation-of-state tables

Aragog requires SPIDER-format pressure-entropy lookup tables on disk. Inside a PROTEUS coupled run the tables are produced on the fly by Zalmoxis from PALEOS; for standalone use, point `eos_dir` at any directory containing the ten required files (see [Reference: data](https://proteus-framework.org/aragog/Reference/data) for the schema and the canonical file list).

`FWL_DATA` is honoured as the default data root if it is set:

```sh
export FWL_DATA=/your/data/path
```

### Run a smoke integration

```python
from pathlib import Path

from aragog import aragog_file_logger
from aragog.solver import EntropySolver

aragog_file_logger(log_dir=str(Path.cwd()))

solver = EntropySolver.from_file(
    filename="src/aragog/cfg/abe_solid.toml",
    eos_dir="path/to/eos/tables",
)
solver.parameters.solver.end_time = 1.0e4  # years
solver.initialize()
solver.set_initial_entropy(2900.0)
solver.solve()

out = solver.get_state()
print(f"Status: {out.status}")
print(f"T_magma: {out.T_magma:.0f} K, T_core: {out.T_core:.0f} K, Phi: {out.Phi_global:.4f}")
```

`EntropySolver.from_file` builds `Parameters` from the TOML file and loads the EOS tables in one call. The example ends after 10 kyr with status 0. Over the full 1 Gyr span of `abe_solid.toml`, the mantle with the CI test tables (release asset `test-data-v1`) reaches the entropy floor of the EOS tables near 2.7 Myr, and the run stops with status -1. The bundled configs in `src/aragog/cfg/` are short standalone smoke setups; for a full walkthrough including the `SolverOutput` dataclass fields, see the [first-run tutorial](https://proteus-framework.org/aragog/Tutorials/firstrun). The production-tolerance defaults that PROTEUS uses (CVODE + JAX, `core_bc = "energy_balance"`, `mass_coordinates = true`, `phase_smoothing = "tanh"`, `kappah_floor = 10` m$^2$/s, the six-isotope radionuclide cocktail) are set on the PROTEUS side, not in `abe_solid.toml` or `abe_mixed.cfg`.

## Test suite

```sh
pytest -m unit                           # ~2 min on a workstation
pytest -m "unit or smoke or integration or slow"   # the nightly selection: hours in one process, needs the EOS tables
```

Coverage is enforced at 90% by `[tool.coverage.report]` in `pyproject.toml`. The nightly uploads the coverage to Codecov; the push CI uploads only the test results.

## PROTEUS integration

When PROTEUS drives Aragog, the configuration lives in PROTEUS's TOML schema, not in `src/aragog/cfg/abe_mixed.cfg`. The PROTEUS-side attrs class is `proteus.config._interior.Aragog`; the wrapper at `src/proteus/interior_energetics/aragog.py` translates PROTEUS settings into Aragog `Parameters` and, with `backend = "jax"`, registers the JAX CVODE factory.

Recommended PROTEUS-side knobs (in priority order):

1. `interior_struct.module = "zalmoxis"` + `interior_energetics.module = "aragog"` for new production runs.
2. `interior_energetics.aragog.core_bc = "energy_balance"` (default).
3. `interior_energetics.aragog.backend = "jax"` (default; the wrapper translates to `use_jax_jacobian = true`).
4. `interior_energetics.aragog.solver_method = "cvode"` (default).
5. `interior_energetics.aragog.phi_step_cap`: leave the key out (no cap) for a production run; a positive value such as 0.05 is a debugging control.

Full theory and the prioritised-settings table live in [`docs/Explanations/`](https://proteus-framework.org/aragog/Explanations/).

## Citation

If you use Aragog (or the original [SPIDER code](https://github.com/djbower/spider)) please cite:

- [Bower et al. (2018)](https://scixplorer.org/abs/2018PEPI..274...49B/abstract). Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets. *Physics of the Earth and Planetary Interiors*, **274**, 49 to 62.

The PALEOS pressure-entropy tables used by the production path are described in [Attia et al. (2026)](https://scixplorer.org/abs/2026arXiv260503741A/abstract), *PALEOS: Multiphase Equations of State and Mass-Radius Relations for Exoplanet Interiors* (submitted to A&A; arXiv:2605.03741).
