# Aragog vs SPIDER

Aragog is a deliberate descendant of SPIDER (Bower et al. (2018)[^cite-bower2018]) and shares its formulation: a 1-D spherically symmetric finite-volume mantle with specific entropy as the prognostic variable, modified-Newton BDF time integration, and SPIDER-style two-branch tanh smoothing across phase boundaries. The two codes diverge in implementation language, in the way the Jacobian is built, in the EOS tables they consume by default, and in how they connect to the outside world.

This page compares the equations, material properties and boundary conditions in the 2 codes.

## Summary table

| Feature | SPIDER | Aragog |
|---------|--------|--------|
| Implementation language | C with PETSc (serial) | Python with JAX |
| Primary state variable | Specific entropy $S$ at staggered nodes | Specific entropy $S$ at staggered nodes |
| Extra ODE state at CMB | $dS/dr\vert_\mathrm{cmb}$ via the `bc.c:76-131` formula | $dS/dr\vert_\mathrm{cmb}$ via the same formula in `core_bc = energy_balance`, with $1/(\partial T/\partial S)_P$ of the node in place of $c_p/T$ ([explanation](core_bc.md#the-entropy-slope-at-the-cmb-node)) |
| Time integrator | SUNDIALS CVODE/BDF via PETSc `TSSUNDIALS` (`main.c:86-95`) | SUNDIALS CVODE/BDF via `sundials4py`; scipy `Radau`/`BDF` fallbacks |
| Linear solver inside Newton | Dense (`TSSundialsSetUseDense`) | CVODE dense (default) |
| Jacobian source | Finite difference (CVODE-internal) | JAX analytic (default), CVODE finite difference (fallback) |
| Phase-boundary smoothing | `get_smoothing` two-branch tanh, `matprop_smooth_width` (`util.c:245-265`) | Identical two-branch tanh, `matprop_smooth_width = 0.01` (default) |
| Pressure-EOS profile | Adams-Williamson (`eos_adamswilliamson.c`) or external mesh file | Adams-Williamson (`eos_method = 1`) or external mesh file (`eos_method = 2`) |
| Thermodynamic EOS tables | P-S lookup tables, bilinear interpolation (`eos_lookup.c`), Wolf & Bower (2018)[^cite-wolfbower2018] by default | P-S lookup tables, bilinear interpolation, PALEOS (Attia et al. (2026)[^cite-attia2026]) by default; Wolf & Bower (2018) tables for parity runs |
| Default core BC | `bc.c:76-131` $dS/dr$ ODE | `core_bc = energy_balance` (SPIDER's formula; equal to SPIDER while the CMB node is in a single phase outside the melt band and its smoothing bands); `quasi_steady` for fast standalone exploration |
| Step-size control during phase change | CVODE adaptive control with user tolerances | CVODE adaptive control plus an Aragog-only SUNDIALS root function `phi_step_cap` that bounds $\lvert\Delta\Phi_\mathrm{global}\rvert$ per call |
| Atmosphere coupling | Built-in atmosphere module: grey-body, Zahnle steam, Jeans/Zahnle escape, volatile speciation (`atmosphere.c`) | Surface BC modes 1, 4, 5 only (grey-body, prescribed flux, prescribed temperature); volatile chemistry handled by JANUS / AGNI / Atmodeller through PROTEUS |
| Mass of a mantle cell | Table density at the current state times the cell volume (`matprop.c`) | Integral of the structure density over the cell, fixed between 2 structure updates ([The mass of a cell](energy_equation.md#the-mass-of-a-cell)) |
| Mass-coordinate option | `MASS_COORDINATES` flag (`mesh.c`) | `mass_coordinates = true` |
| Output format | JSON timesteps via cJSON (`monitor.c`) | NetCDF via xarray (PROTEUS-side writer in `proteus/interior_energetics/aragog.py`) |
| Restart from checkpoint | `IC_INTERIOR = 2`, `restart.json` | `EntropySolver.set_initial_entropy`, NetCDF reload via the wrapper |
| Solid mantle rheology | Constant solid end-member viscosity | Arrhenius creep, Byerlee yielding, stagnant lid (`[phase_solid.rheology]`) |

## Numerical differences that matter

### Jacobian source

SPIDER's `main.c:86-95` registers `TSSUNDIALS` with a dense linear solver but does not register an analytic RHS Jacobian.
The Newton iteration inside CVODE therefore builds the Jacobian by finite difference at every refresh, with cost $O(N)$ RHS evaluations per build for an $N$-cell mesh.
With `use_jax_jacobian = true` and a registered factory (PROTEUS registers one for `backend = "jax"`), Aragog uses an analytic Jacobian that JAX derives from the same right-hand side.
JAX builds the matrix in passes, each a derivative along 1 direction or of 1 number.
For at least 3 cells, their number does not grow with $N$ where each rate depends only on a few cells.
The same holds for the lid stress law with `core_bc = "core_module"` and `lid_base_mode = "rheological"`.
A sub-grid lid, a stratified core and [some other options](jax_jacobian_factory.md#when-the-matrix-is-dense) need the dense matrix.

Where this matters in practice is at the rheological transition.
The mushy-band fluxes $j_\mathrm{grav}$, $F_\mathrm{mix}$, and the smoothing weight $\mathrm{smth}(\phi)$ are highly non-linear in $S$ on a narrow band around the solidus and liquidus.
Finite-difference Jacobians can lose accuracy when the FD step size sits near the smoothing skirt, forcing CVODE to refresh the Jacobian more often or to shrink the time step.
The analytic Jacobian removes that source of step-size pressure but does not change the underlying physics.
See [CVODE and JAX](cvode_jax.md) for the implementation details.

### JAX-traced RHS

The JAX RHS in `aragog.jax` and the numpy RHS in `aragog.solver.entropy_state` evaluate the same algebraic flux assembly.
Floating-point evaluation order differs, so bit-for-bit identity is not the right comparison; in float-64 the two paths agree to within machine epsilon on the diagnostic flux components (see `tests/test_jax_no_phi_vol_source.py` and the per-component flux verification in `Heat transport`, Figure 2).
On the assembled $\partial S/\partial t$ the two paths agree to $\sim 10^{-12}$ relative tolerance for typical magma-ocean states.

### `phi_step_cap` (Aragog only)

`energy.phi_step_cap` registers a SUNDIALS root function $g(t, y) = \mathrm{cap} - |\Phi_\mathrm{global}(t,y) - \Phi_\mathrm{global}(t_\mathrm{start})|$ that returns CVODE control at the step where the mass-weighted mean melt fraction first changes by `cap`.
SPIDER has no equivalent; in SPIDER the step size at the rheological transition is left entirely to CVODE's tolerance-based adaptive control.
See [Phi step cap](../How-to/phi-step-cap.md) for tuning guidance.

## Where the two codes should agree

In `core_bc = energy_balance` mode, with `mlt_switch_width = 0`, `convective_threshold = 0`, matching `matprop_smooth_width` and the SPIDER-bundled P-S tables, the formulas below agree with those of SPIDER. The eddy diffusivity of the 2 boundary nodes can differ, because the 2 codes take it from different nodes ([Convective threshold](#convective-threshold)), and while the CMB node is inside the melt band or its smoothing bands the closure factors also differ ([the entropy slope at the CMB node](core_bc.md#the-entropy-slope-at-the-cmb-node)). No test of the test suite runs both codes on one planet and compares the evolution.

- The bit-parity helper-formula tests in `tests/test_entropy_pytest.py::TestEnergyBalanceCoreBC::test_energy_balance_rhs_bit_parity_prescribed_inputs` reproduce the SPIDER `bc.c:76-131` evaluation to machine precision on hand-computed inputs. The test passes the heat capacity directly, so it checks the formula, not the factor the solver passes in the mush.
- The Adams-Williamson density profile in `eos_method = 1` matches the exponential form $\rho(z) = \rho_s \exp(\beta z)$ that SPIDER uses (`eos_adamswilliamson.c:104`) when the same $\beta$ is configured; the `adams_williamson_beta` config knob accepts $\beta$ directly so that the two codes share an unambiguous scale.
- The `get_smoothing` two-branch tanh in `util.c:245-265` is reproduced by Aragog's `phase_smoothing = "tanh"` with the same width parameter.
- Six-isotope radiogenic heating with the Ruedas (2017)[^cite-ruedas2017] cocktail produces the same present-day $H_\mathrm{radio}$ in both codes when the same isotope abundances and half-lives are configured.
- Per-component heat fluxes ($F_\mathrm{cond}$, $F_\mathrm{conv}$, $F_\mathrm{grav}$, $F_\mathrm{mix}$) reconstruct the total to floating-point round-off in Aragog (Figure 2 of [Heat transport](heat_transport.md#decomposition-on-a-fully-mushy-state)), which is the same numerical relation SPIDER enforces in `energy.c`.

## Where they intentionally diverge

### Mass of a mantle cell

Both codes divide the net heating of a cell by $m T$, the mass times the temperature, to get $\partial S/\partial t$. They take the mass $m$ from different densities.
SPIDER multiplies the volume of the cell with the density of the entropy tables at the current state.
Aragog integrates the density of the planet structure over the cell and keeps this mass until the next structure update.
The 2 masses are equal only when the structure uses the density of the tables.
They differ in 2 cases:

- a wet mantle, where the tables do not know the dissolved water;
- a run with the Adams-Williamson profile, which has 1 fixed density curve while the table density changes with the entropy.

At the same net heating and temperature, the rates $\partial S/\partial t$ of the 2 codes then differ by the ratio of the 2 masses, so a comparison of the 2 codes must use the same mass or state this difference.

### Buoyancy of a mush

To match the two-phase buoyancy formula in SPIDER, use the Aragog defaults `mush_buoyancy = "mean"` and `cp_blend = "latent"`.
Aragog also offers the [local law](mush_buoyancy.md), which uses the specific volume contrast and evaluates the heat capacity for flow at the cell temperature.

### Convective threshold

SPIDER switches convection on at $\partial S/\partial r = 0$ with a hard switch.
Aragog adds 3 things that SPIDER does not have:

- by default it turns the drive, the floor and the chemical eddy diffusivity $\kappa_c$ on over a width $w$ = `energy.mlt_switch_width` ($10^{-8}$ J kg⁻¹ K⁻¹ m⁻¹) on the unstable side of $\partial S/\partial r = 0$ ([The switch at zero entropy gradient](mixing_length.md#the-switch-at-zero-entropy-gradient)); $w = 0$ gives the SPIDER switch;
- with $w = 0$ it can drive an unstable node by at least a small gradient $D$ (`energy.convective_threshold`, default 0);
- its `kappah_floor`, which acts up to $\partial S/\partial r = D$ when $w = 0$ and is weighted by the onset weight by default.

Apart from the floor and the 2 velocity laws near the critical Reynolds number, which SPIDER selects by Re and Aragog blends with a tanh ([Mixing length](mixing_length.md)), the 2 codes therefore differ at unstable interior nodes by a relative amount of at most $w/|\partial S/\partial r|$ by default, and at interior nodes with $-D < \partial S/\partial r < 0$ when $w = 0$. With a positive `energy.eddy_diffusivity_thermal`, neither code has a mixing-length diffusivity on a stable interior node; with $w = 0$ the floor of Aragog still acts there for $0 \le \partial S/\partial r < D$.
At the CMB node SPIDER takes the mixing-length eddy diffusivity of the node above (`energy.c`), also where the CMB gradient is stable. Aragog does the same with `inner_boundary_condition = 2` and `3`, and with `1` it applies the law of the CMB node itself ([Heat transport](heat_transport.md#eddy-diffusivity-at-the-cmb-node)), so the 2 codes can differ there.
At the surface node SPIDER takes the eddy diffusivity of the node below, and Aragog evaluates the law at the surface node itself.
With $w = 0$ and the default $D = 0$, Aragog has the SPIDER switch except at the 2 boundary nodes; see [Heat transport](heat_transport.md#the-hard-switch-and-the-convective-threshold).

### Separation flux

Both codes use the same law for the flux of melt against crystals. They evaluate it differently at the face between 2 cells, and they give the melt a different heat:

- **SPIDER** (`GetGravitationalHeatFlux`, `energy.c:512-533`) takes the law at the melt fraction of the face and multiplies it by the phase-boundary weight of the cell below. The comment in its source says that this weight is "only appropriate for bottom-up crystallisation".
- **Aragog** takes the smallest or the largest value of the law of the heat flux between the melt fractions of the 2 cells ([Settling of crystals](separation_flux.md)).

The 2 codes therefore differ at the top of a mush below clear melt. SPIDER still sends crystals down out of the clear melt, and the latent heat goes up into it. In Aragog the flux at this face is 0.

The heat of 1 kg of moving melt is not the same:

- **SPIDER** (`energy.c:514-518`) takes the temperature halfway between solidus and liquidus times the entropy between them, at every melt fraction. This heat melts the rock from the solidus to the liquidus, so it also contains the heat that only warms the rock.
- **Aragog** takes the heat of the phase change alone, which depends on the melt fraction ([The heat that moves with the melt](separation_flux.md#the-heat-that-moves-with-the-melt)). For the PALEOS tables it is 0.59 to 0.62 of the heat of SPIDER at 5 GPa and 0.70 to 0.78 at 60 GPa, for melt fractions of 0.05 to 0.95.

To compare the 2 codes, set `separation_heat = "interval"` in the `[energy]` section, and `separation_viscosity = "melt"` and `separation_buoyancy = "solid"` in the `[phase_mixed]` section. Aragog then has the heat, the drag and the buoyancy of SPIDER. The flux at the face stays different ([The flux between 2 cells](separation_flux.md#the-flux-between-2-cells)).

### Surface node

SPIDER (`bc.c`, `energy.c`) extends the line through the top 2 cells to the surface for both signs of the entropy gradient. Aragog does this only where the entropy falls towards the surface. Where it rises, as above a stable layer, Aragog gives the surface the entropy of the top cell. The surface temperatures of the 2 codes then differ by about $\Delta S\,T/c_p$, with $\Delta S$ \[J/kg/K\] the change of the line from the top cell centre to the surface, $T$ \[K\] the temperature and $c_p$ \[J/kg/K\] the heat capacity ([The surface node in modes 1 and 4](surface_bc.md#the-surface-node-in-modes-1-and-4)).

### Mixing flux

SPIDER with its option `-MIXING 1` and Aragog with `energy.mixing = true` add Eq. 9 of Bower et al. (2018)[^cite-bower2018] to the convective flux. This counts the latent heat of a mush 2 times ([The heat flux of a mush](mush_heat_flux.md)). To compare the 2 codes, use the same setting in both.

Both codes evaluate Eq. 9 with the mean of the solidus and liquidus temperatures. They calculate the gradient of the melt fraction in 2 ways:

- **SPIDER** (`GetMixingHeatFlux`, `energy.c:267-328`) writes $\Delta S_\mathrm{fus}\,\partial\phi/\partial r$ as the bracket $\partial S/\partial r - (\phi\,\partial S_\mathrm{liq}/\partial P + (1-\phi)\,\partial S_\mathrm{sol}/\partial P)\,\partial P/\partial r$, with the melt fraction $\phi$ at the face. It multiplies the flux by the phase-boundary weight $\mathrm{smth}$ of the face.
- **Aragog** takes $\partial\phi/\partial r$ from the melt fractions of the 2 cells next to the face, without a phase-boundary weight. With `mlt_switch_width` $w > 0$, a positive `eddy_diffusivity_chemical` gives a $\kappa_c$ with the onset weight $r$ of the [switch](mixing_length.md#no-eddy-flux-on-a-stable-face).

Inside a mush, the 2 gradients are equal in the continuum when the phase boundaries are not smoothed. Next to a phase boundary they differ. The tanh weight of SPIDER turns the flux on at a face while the cell above is still melt, and it carries a flux between 2 cells of pure melt ([Why the flux uses the cell melt fractions](two_phase_flow.md#why-the-flux-uses-the-cell-melt-fractions)).

### CMB closure in the melt band

SPIDER turns the core cooling rate into the entropy rate of the CMB node with $c_p/T$ of the node. Aragog divides by the slope $(\partial T/\partial S)_P$ of its own $T(P, S)$, so that the core loses the heat that crosses the CMB. While the node is in a single phase outside the melt band and its smoothing bands, that slope is $T/c_p$ of the tables, so the 2 factors are the same; the miss that remains there comes from the difference between $T/c_p$ and the slope of the tabulated $T$ ([limits of the slope closure](core_bc.md#limits-of-the-slope-closure)). Inside the band, $c_p/T$ makes the node cool faster or slower than the core: along the calls of [the CMB closure ledger across the melt band](../Validation/core.md#16-the-cmb-closure-ledger-across-the-melt-band) it would miss by up to 20 % of the CMB heat at the starts in the mush and by 41 % at the start in the smoothing band below the solidus ($g = -0.02$). See [the entropy slope at the CMB node](core_bc.md#the-entropy-slope-at-the-cmb-node).

### Default thermodynamic tables

SPIDER ships with the Wolf & Bower (2018) RTpress liquid EOS as the default mantle EOS.
Aragog's default path uses PALEOS (Attia et al. (2026)) two-phase P-S tables.
PALEOS extends the entropy axis to 0 K and uses a phase-aware blend of independent solid and liquid sub-tables joined through the lever rule on $\phi$; this gives a usable EOS down to fully solid late-stage mantle states where the original Wolf-Bower table extrapolates.
Aragog can still consume Wolf & Bower (2018) tables via `phase_solid` / `phase_liquid` if exact SPIDER reproduction is the goal.

### Atmosphere chemistry and escape

SPIDER's `atmosphere.c` carries its own model for grey-body radiation, Zahnle steam atmosphere, Jeans escape, Zahnle XUV escape, and volatile speciation between melt, solid, and gas phases.
Aragog deliberately does none of this; it implements only the surface boundary modes 1, 4, and 5 (grey-body with optional UTBL correction, prescribed flux, prescribed temperature; see [Surface boundary conditions](surface_bc.md)).
In a PROTEUS run the atmospheric climate is owned by JANUS or AGNI, and the volatile speciation / outgassing is owned by Atmodeller or CALLIOPE; in standalone use Aragog is run with mode 4 (prescribed flux) or mode 5 (prescribed temperature) as the upper BC.
This is a separation-of-concerns choice, not a missing feature: it lets Aragog be paired with whichever climate and outgassing modules PROTEUS configures.

### JAX path

SPIDER's analytic Jacobian was never derived; the C+PETSc stack uses CVODE finite differences.
Aragog's JAX path enables an analytic Jacobian for production runs without giving up bit-level reproducibility against the numpy reference (see [CVODE and JAX](cvode_jax.md)).

### Output format

SPIDER writes one JSON file per output time via cJSON (`monitor.c`); Aragog writes a single NetCDF per call via the PROTEUS-side wrapper (`proteus.interior_energetics.aragog.write_netcdf`).
The downstream PROTEUS plotting and analysis tooling consumes NetCDF.

### Solid mantle rheology and stagnant lids

SPIDER models mantle viscosity using a constant solid end-member viscosity. Aragog provides an optional solid-state convection module (`[phase_solid.rheology]`) with Arrhenius temperature-dependent creep, Byerlee brittle yielding, stagnant-lid boundary layer stress closures, and viscosity-contrast mixing-length slope scaling. See [Solid-state convection](solid_state_convection.md) for the formulation and benchmark verification.

For the configuration details that map between the two codes, see [Configuration](../How-to/configuration.md) and [Standalone vs PROTEUS-integrated](../How-to/usage-paths.md).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [arXiv:2605.03741](https://arxiv.org/abs/2605.03741). [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-ruedas2017]: T. Ruedas, *[Radioactive heat production of six geologically important nuclides](https://doi.org/10.1002/2017GC006997)*, Geochemistry, Geophysics, Geosystems, 18, 3530–3541, 2017. [SciX](https://scixplorer.org/abs/2017GGG....18.3530R/abstract).
[^cite-wolfbower2018]: A. S. Wolf, D. J. Bower, *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO3 melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59–74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
