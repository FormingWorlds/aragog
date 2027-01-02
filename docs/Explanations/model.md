# Aragog

Aragog is a 1-D (radial), spherically symmetric thermal evolution model for rocky planetary mantles in solid, fully molten, or partially molten states. The state of the mantle is represented by a single prognostic variable: the **specific entropy $S(r,t)$** at staggered nodes. Temperature, density, melt fraction, heat capacity, thermal expansivity, and the adiabatic gradient are diagnostic quantities derived from $(P, S)$ via a tabulated equation of state. This formulation absorbs the latent heat of fusion into the entropy axis of the EOS table rather than expressing it as a $c_p$ spike across the solidus and liquidus, and so handles phase boundaries without an effective heat-capacity divergence.

## What Aragog solves

### Entropy balance in integral form

The mantle is treated as a spherical shell between the core-mantle boundary (CMB) at $r = r_\mathrm{cmb}$ and the surface at $r = r_\mathrm{top}$. The integral entropy balance over a control volume $V$ with boundary $\partial V$ is

$$
\int_V \rho T \left.\frac{\partial S}{\partial t}\right|_{\xi}\, dV
= -\int_{\partial V} \mathbf{F}\cdot\mathbf{n}\, dS
+ \int_V \rho H\, dV,
$$

where $\mathbf{F}$ is the radial heat flux $[\mathrm{W\,m^{-2}}]$, $H$ is the internal heating rate per kilogram of the cell $[\mathrm{W\,kg^{-1}}]$ and $\rho$ is the density of the planet structure. The entropy tables give a second density, which convection, phase separation and the lid closures use ([the mass of a cell](energy_equation.md#the-mass-of-a-cell)). The capacitance multiplying $\partial S/\partial t$ is $\rho T$, not $\rho c_p$: the thermodynamic identity $T\,dS = c_p\,dT - (\alpha T/\rho)\,dP$ is enforced by the EOS lookups rather than by an explicit $c_p$ in the time-derivative term. Each finite-volume cell coincides with a material volume of constant mass; species fluxes (melt vs solid) may exist internally but their net mass flux through cell faces is zero.

### Semi-discrete finite-volume form

Discretising the mantle into $N$ radial shells produces, for each staggered node $i$,

$$
m_i T_i \left.\frac{\partial S}{\partial t}\right|_i
= -F_{i+1/2}\,A_{i+1/2} + F_{i-1/2}\,A_{i-1/2} + m_i H_i,
$$

with $A_{i\pm 1/2} = 4\pi r_{i\pm 1/2}^2$ and $m_i$ the [mass of the cell](energy_equation.md#the-mass-of-a-cell), the integral of the structure density over the cell. Entropy is held at the $N$ staggered nodes (cell centres), fluxes at the $N+1$ basic nodes (cell faces), and $T$ is read from the EOS at the staggered pressures.

For the `quasi_steady` core BC the unknown vector is $[S_0, \ldots, S_{N-1}]$ of length $N$. The `energy_balance` mode appends the boundary entropy gradient $\partial S/\partial r |_\mathrm{cmb}$ as an additional ODE state variable (length $N+1$), the `gradient` mode replaces the entropy block with its gradient and adds the surface entropy as a closure (length $N+2$), and the `core_module` mode appends the boundary entropy gradient and the core temperature (length $N+2$, plus the shell temperatures of a stratified core).

## Coordinates and geometry

### Radial symmetry

All fields vary with radius only; vector quantities reduce to their radial component.

### Optional mass coordinate $\xi$

Aragog builds its mesh in radius (`mass_coordinates = false`) or in the mass coordinate $\xi$ (`mass_coordinates = true`). The mass coordinate is defined by

$$
\xi(r) = \left( 3\int_{r_\mathrm{cmb}}^{r} \frac{\rho^*(r')}{\rho^*_\mathrm{mantle}}\,r'^2\,dr' + \xi_\mathrm{cmb}^3 \right)^{1/3},
$$

where $\rho^*(r)$ is a pseudo-density profile derived from the configured pressure-density relation and $\rho^*_\mathrm{mantle}$ is its mean over the mantle, from the CMB to the surface. In mass-coordinate mode the spatial radii at the basic nodes are recovered by a bracketed root search (Brent) at construction time. $\xi$ is uniformly spaced when neither end of the mesh is refined; by default the CMB end is. Spatial gradients are then converted via

$$
\frac{\partial \psi}{\partial r}
= \frac{\rho^*(r)}{\rho^*_\mathrm{mantle}}\left(\frac{r}{\xi}\right)^2 \frac{\partial \psi}{\partial \xi}.
$$

When `mass_coordinates = false`, $\xi$ is identified with $r$ and the chain rule above reduces to the identity.

In both modes the default mesh has a 3000 m CMB cell and the top cell of the uniform mesh; `surface_cell_thickness` and `cmb_cell_thickness` change this ([Mesh refinement](mesh_refinement.md)).

## Heat fluxes

The total radial heat flux at each basic node is the sum of four configurable contributions:

$$
F_\mathrm{tot} = F_\mathrm{cond} + F_\mathrm{conv} + F_\mathrm{grav} + F_\mathrm{mix}.
$$

### Conduction

Aragog writes the Fourier flux with the entropy gradient. It uses $T/c_p$ for $(\partial T/\partial S)_P$ and the isentropic temperature gradient $\partial T/\partial P |_S$ of the EOS:

$$
F_\mathrm{cond}
= -k\left[\frac{T}{c_p}\,\frac{\partial S}{\partial r} + \left.\frac{\partial T}{\partial P}\right|_S \frac{\partial P}{\partial r}\right].
$$

The pressure gradient $\partial P/\partial r$ is taken from the configured pressure profile (Adams-Williamson or external mesh file). When the entropy gradient vanishes the conduction flux reduces to the adiabatic part alone. Inside a mush, Aragog builds both slopes from the properties of melt and solid at the phase boundaries. They can differ from the slopes of the temperature that Aragog uses there ([The entropy slope at the CMB node](core_bc.md#the-entropy-slope-at-the-cmb-node)).

### Convection (mixing-length theory)

Convection is parameterised as eddy diffusion of entropy:

$$
F_\mathrm{conv} = -\rho T \kappa_h \frac{\partial S}{\partial r}.
$$

By default the mixing-length $\kappa_h$, the `kappah_floor` and the chemical eddy diffusivity $\kappa_c$ turn on smoothly over a few $w$ around $\partial S/\partial r = 0$, the instability criterion in the entropy formulation. Here $w$ is `energy.mlt_switch_width`, $10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ by default ([Mixing-length theory](mixing_length.md#the-switch-at-zero-entropy-gradient)). A width $w > 0$ needs the convective threshold $D$ (`energy.convective_threshold`) to be 0.

With $w = 0$ the switches of the mixing-length $\kappa_h$ and of the floor are hard masks, and $\kappa_c$ takes no weight. The mixing-length $\kappa_h$ is above 0 only where $\partial S/\partial r < 0$ (for a positive `eddy_diffusivity_thermal`), and for $D > 0$ the drive there uses at least the gradient $D$. The `kappah_floor` acts up to $\partial S/\partial r = D$ (`energy.convective_threshold`, default 0), so with $D > 0$ near-adiabatic liquid nodes keep a floor diffusivity (see [Heat transport](heat_transport.md#the-hard-switch-and-the-convective-threshold)).

The eddy diffusivity $\kappa_h$ is computed from a mixing length $l(r)$ and a regime-dependent velocity scale. The viscous and inviscid limits of Abe (1993)[^cite-abe1993] are blended via a $\tanh$ on the cell Reynolds number around $Re_\mathrm{crit} = 9/8$, the critical value Aragog inherits via Abe (1995)[^cite-abe1995] and documented in Bower et al. (2018)[^cite-bower2018] §2.1:

$$
\kappa_h = l\,\Big[(1-w_\mathrm{Re})\,v_\mathrm{visc} + w_\mathrm{Re}\,v_\mathrm{inv}\Big],\qquad
w_\mathrm{Re} = \tfrac{1}{2}\Big[1 + \tanh\!\big((\mathrm{Re} - Re_\mathrm{crit})/\Delta\big)\Big],
$$

with a narrow blend width $\Delta = 0.01\,Re_\mathrm{crit}$. A configurable floor `kappah_floor` sets a phase-modulated lower bound on $\kappa_h$. Mixing lengths are either the distance to the nearest boundary (`mixing_length_profile = "nearest_boundary"`) or a constant fraction of the mantle thickness.

When solid mantle rheology is enabled (`[phase_solid.rheology]`), solid viscosity follows Arrhenius creep and Byerlee brittle yielding, and boundary layer closures govern stagnant-lid growth and mixing-length top slope. See [Solid-state convection](solid_state_convection.md) for the complete formulation of solid mantle dynamics.

### Gravitational separation of melt

In the partially molten regime, melt and solid separate vertically by gravity. The separation mass flux is

$$
j_\mathrm{grav} = \rho\,\phi(1-\phi)\,v_\mathrm{rel}\,\mathrm{smth}(\phi),\qquad
v_\mathrm{rel} = \frac{(\rho_s - \rho_m)\,g\,F(\zeta)}{\eta_\mathrm{drag}},
$$

with $g > 0$. A melt denser than the solid does not drain, because the porosity $\zeta$ is then about 0 ([Two-phase flow](two_phase_flow.md)). $\eta_\mathrm{drag}$ is the viscosity that `separation_viscosity` selects (Pa s): that of the melt, $\eta_m$, for `"melt"`, or that of the mixture, $\eta$, for `"mixture"`. $F(\zeta)$ is the melt-solid mobility (the permeability over porosity) set by the configured `grain_size` and `separation_buoyancy`, and $\mathrm{smth}(\phi)$ is a smoothing function that weakens the flux next to the solidus and the liquidus. Two forms are configurable: the production setting is `phase_smoothing = "tanh"` (SPIDER's two-branch `get_smoothing` of width `matprop_smooth_width = 0.01`); the fallback is `phase_smoothing = "cubic_hermite"` ($16\,\phi^2(1-\phi)^2$), kept for residual-EOS-mismatch debugging. The corresponding heat flux is

$$
F_\mathrm{grav} = j_\mathrm{grav}\,L_\mathrm{m}(P, \phi),
$$

with $L_\mathrm{m}$ (J kg$^{-1}$) the heat that turns crystals into melt, from the EOS tables at the pressure of the face ([The heat that moves with the melt](separation_flux.md#the-heat-that-moves-with-the-melt)). At a face the flux follows from the melt fractions of both cells, so a cell gives away only a phase that it holds ([Settling of crystals](separation_flux.md)).

### Chemical mixing of melt fraction

With `energy.mixing = true`, Aragog adds the chemical mixing flux, Eq. 9 of Bower et al. (2018), with the fusion temperature $T_\mathrm{fus}$ and the chemical eddy diffusivity $\kappa_c$:

$$
F_\mathrm{mix} = -\kappa_c\,\rho\,T_\mathrm{fus}\,\Delta S_\mathrm{fus}\,\frac{\partial\phi}{\partial r},
$$

with $\partial\phi/\partial r$ at a face from the melt fractions of the 2 cells next to it; 2 cells of melt, or 2 cells of solid, exchange no mixing heat once both are more than 0.02 of the melting interval away from the mush ([The flux at a face](two_phase_flow.md#the-flux-at-a-face)). The convective flux already contains this latent heat, so a model of a planet sets `mixing = false` ([The heat flux of a mush](mush_heat_flux.md)).

## Internal heating

The specific heating $H$ at staggered nodes is the sum of two contributions:

$$
H = H_\mathrm{radio} + H_\mathrm{tidal}.
$$

- **Radiogenic heating.** A sum over user-configured isotopes,

    $$
    H_\mathrm{radio} = \sum_i \chi_i\,\varphi_i\,\exp\!\left(-\ln 2\,\frac{t-t_0}{\tau_{1/2,i}}\right),
    $$

    with mass fraction $\chi_i$, specific power $\varphi_i$, and half-life $\tau_{1/2,i}$.

- **Tidal heating.** A user-supplied scalar or per-node array passed through the `tidal_array` configuration key.

The volumetric work associated with phase segregation is carried implicitly by the divergence of the $\Delta h$-weighted mass-flux contributions to `_heat_flux` and is not added as a separate volumetric source; see [Heat transport](heat_transport.md#internal-heating).

## Boundary conditions

### Outer (surface) boundary

Three outer BC modes are implemented in the entropy solver. The parser also accepts mode 2, for which the NumPy path applies no surface condition (the surface face carries the flux of the gradient copied from the cell below) and the JAX path reads `outer_boundary_value` as a flux, so do not use it; mode 3 is refused.

| Mode | Description |
|------|-------------|
| 1 | Grey-body atmosphere: $F_\mathrm{top} = \varepsilon\sigma(T_\mathrm{top}^4 - T_\mathrm{eqm}^4)$ with optional UTBL correction |
| 4 | Prescribed flux, updated per coupling step from the helpfile; with `surface_flux_slope` it [follows the surface temperature within the call](surface_flux_slope.md) |
| 5 | Prescribed temperature: the surface node takes the entropy of $T_s$, and the face flux is the half-cell conduction ([Surface boundary conditions](surface_bc.md)) |

### Inner (CMB) boundary

| Mode | Description |
|------|-------------|
| 1 | Core cooling: flux determined by the selected `core_bc` formulation |
| 2 | Prescribed flux |
| 3 | Prescribed temperature |

The `core_bc` selector chooses how the core energy balance is closed when `inner_boundary_condition = 1`:

| Mode | State vector | Formulation |
|------|--------------|-------------|
| `quasi_steady` | length $N$ | Alpha-factor heat-flux partition between the bottom mantle cell and the core, weighted by heat-capacity ratio. Available for SPIDER parity runs. |
| `energy_balance` | length $N+1$ | The CMB entropy gradient is an ODE state variable evolved by SPIDER's `bc.c:76-131` formula, with $1/(\partial T/\partial S)_P$ of the node in place of $c_p/T$ ([the entropy slope at the CMB node](core_bc.md#the-entropy-slope-at-the-cmb-node)). It equals SPIDER while the node is in a single phase outside the melt band and its smoothing bands. **Default and PROTEUS production**. |
| `gradient` | length $N+2$ | Entropy gradient as the primary state field; $S$ is reconstructed by cumulative integration from the surface inward. |
| `bower2018` | length $N+1$ | $T_\mathrm{core}$ as an ODE state with conduction-only $F_\mathrm{cmb}$. Available for parity testing only; not recommended. |
| `core_module` | length $N+2$, plus the shell cells with `stratification = true` | The CMB flux is a boundary-layer law in the core-mantle temperature contrast, and the core temperature follows the core evolution budget of `aragog.core`, with inner-core growth. See [Core BC modes](core_bc.md). |

## Pressure and density profiles

Pressure $P(r)$ is treated as time-invariant. Two options are provided:

- **Adams-Williamson (`eos_method = 1`).** A pseudo-density $\rho^*(r) = \rho^*_\mathrm{top}\exp(\beta(r_\mathrm{s}-r))$, which is $\rho^* = \rho^*_\mathrm{top} + \beta (P - P_\mathrm{surf})/g$ with $P_\mathrm{surf}$ the surface pressure, closed against $dP/dr = -\rho^*g$ yields a closed-form $P(r)$. $\beta$ is `adams_williamson_beta` or, without it, $\rho^*_\mathrm{top}\,g/K_S$. The bulk modulus $K_S$ and surface density are configurable.
- **External mesh file (`eos_method = 2`).** A file with the columns radius $r$, pressure $P$, density $\rho$ and gravity $g$, and optionally the silicate mass fraction ([columns](pressure_eos.md#standalone-use)), is loaded at construction time and interpolated onto the basic and staggered nodes. This is the path used by PROTEUS for Zalmoxis-derived structure: the per-node gravity profile from the file replaces the scalar `gravitational_acceleration`, and the MLT buoyancy cascade picks up the radial dependence of $g$ automatically.

## Numerical methods

### Spatial discretisation

- Staggered finite-volume mesh on $N+1$ basic nodes and $N$ staggered nodes.
- The entropy gradient at basic nodes is the SPIDER-parity centred difference of staggered $S$ in $\xi$-space, then chain-ruled through $d\xi/dr$. Boundary values copy from the nearest interior node; in the `energy_balance` and `core_module` modes the CMB boundary value is overridden by the state-vector entry.
- The gravitational-separation flux at a face is the smallest or the largest value of its law between the melt fractions of the 2 cells ([Settling of crystals](separation_flux.md)). The law is 0 in solid rock and in clear melt, and a configurable smoothing function weakens it next to these 2 ends. The default is `phase_smoothing = "tanh"` (SPIDER-parity, two-branch tanh of width `matprop_smooth_width`); `phase_smoothing = "cubic_hermite"` is available as an alternative.

### Time integration

The default integrator is SUNDIALS CVODE via `sundials4py` (`solver_method = "cvode"`). With `use_jax_jacobian = true` and a registered JAX factory that supports the core boundary condition, Aragog supplies an analytic Jacobian. Without a registered factory, CVODE uses finite differences. The [Newton settings](cvode_jax.md#newton-settings) depend on the Jacobian and on whether the core is stratified.

If Aragog cannot import `sundials4py`, the entropy solver uses SciPy `BDF` for a stratified core and `Radau` otherwise. You can also select SciPy BDF with `solver_method = "bdf"`.

The state and time are nondimensionalised internally before being passed to the integrator (entropy reference $S_\mathrm{ref}$ and time reference $t_\mathrm{ref}$) to avoid precision loss in the BDF tolerance control. Physical units are restored on output.

A phase-aware step-size policy adjusts `max_step` whenever any cell is within `phase_boundary_entropy_margin` (default $200~\mathrm{J\,kg^{-1}\,K^{-1}}$) of a phase boundary or sits inside the mushy band. Under `phase_boundary_cap = "fixed"`, `max_step` is tightened to one year. Under `phase_boundary_cap = "rate"`, the default, a CVODE run (the `gradient` core and the SciPy integrators use one year) goes in event-driven segments with `max_step` scaled by the time cells require to approach phase boundaries, clipped to $[1, 100]~\mathrm{yr}$ (without the upper limit when every cell is at or below its solidus); in a CVODE call whose first limit is below 90 yr, the limit [follows the state inside a segment](phi_step_cap_rationale.md#how-the-limit-follows-the-state-inside-a-segment); with CVODE these segments also start when a cell is within the stiff-zone half-width of a boundary and that half-width exceeds the margin. In a call that starts with a mean $\phi$ of 0.01 or less, the absolute tolerance is 10 times larger to avoid integrator stalling, except in the segments of `"rate"` at or below the solidus, which use [tighter tolerances](phi_step_cap_rationale.md#how-phase_boundary_cap-rate-segments-steps-through-the-solidus).

### Initial condition

`aragog run` starts from one uniform entropy, that is from an adiabat. The value comes from `--initial-entropy`. Without this option it is the entropy at which the EOS gives `surface_temperature` at the surface pressure (`initial_condition` 1 or 3).

A Python script can start from any profile $S(r)$: pass it to `EntropySolver.set_initial_entropy()`.

In coupled PROTEUS runs the wrapper calls the same method with one entropy, and `planet.temperature_mode` sets where it comes from:

| `planet.temperature_mode` | Initial entropy |
|---|---|
| `"liquidus_super"` (default) | the coolest adiabat that lies at least `planet.delta_T_super` above the liquidus at every depth |
| `"isentropic"` | `planet.ini_entropy` |
| `"adiabatic_from_cmb"` | the entropy at the CMB pressure and `planet.tcmb_init` |
| other modes | the entropy at 1 bar and the start temperature of the surface |

`planet.ini_dsdr` adds a small slope in radius.

## Assumptions

Aragog is intended as a fast 1-D mantle thermal evolution model. The core simplifications are:

- Spherical symmetry (1-D radial).
- Local thermal equilibrium between solid and melt (single entropy field).
- Time-invariant pressure and gravity profiles (set at construction; not co-evolved).
- Parameterised convection via mixing-length eddy diffusion of entropy, not explicit momentum equations.
- Mixed-phase physics through a [melt fraction](phase_transitions.md#melt-fraction) $\phi(P, S)$ clipped to $[0, 1]$ from the equation of state. Mixing uses the heat of the whole interval $L(P)$. By default separation uses only the heat of the phase change $L_\mathrm{m}(P,\phi)$. The gravitational-separation flux has the phase-boundary smoothing of SPIDER (with the default `tanh` phase smoothing); the [chemical-mixing flux](two_phase_flow.md#chemical-mixing-of-melt-fraction) uses the gradient of a separate, smoothly clipped melt fraction of the cells.

## Symbols and units

| Symbol | Unit | Meaning |
|---|---|---|
| $r$ | m | Radius |
| $\xi$ | m | Mass coordinate (uniform-mass mesh option) |
| $t$ | s | Time |
| $S$ | J/kg/K | Specific entropy (prognostic) |
| $T$ | K | Temperature (diagnostic from EOS) |
| $P$ | Pa | Pressure |
| $\rho$ | kg/m³ | Density |
| $\rho_s$, $\rho_m$ | kg/m³ | Solid, liquid densities |
| $c_p$ | J/kg/K | Specific heat capacity |
| $\alpha$ | 1/K | Thermal expansivity |
| $k$ | W/m/K | Thermal conductivity |
| $g$ | m/s² | Gravitational acceleration |
| $F$ | W/m² | Radial heat flux (basic-node) |
| $F_\mathrm{cond}$, $F_\mathrm{conv}$, $F_\mathrm{grav}$, $F_\mathrm{mix}$ | W/m² | Per-component radial heat fluxes |
| $H$ | W/kg | Specific internal heating |
| $\phi$ | -- | Melt mass fraction |
| $S_\mathrm{sol}(P)$, $S_\mathrm{liq}(P)$ | J/kg/K | Solidus and liquidus entropies |
| $L(P)$ | J/kg | Heat that melts 1 kg from the solidus to the liquidus |
| $L_\mathrm{m}(P, \phi)$ | J/kg | Heat of the phase change, which 1 kg of moving melt carries |
| $\Delta S_\mathrm{fus}$ | J/kg/K | Entropy of fusion, $S_\mathrm{liq} - S_\mathrm{sol}$ |
| $T_\mathrm{fus}$ | K | Fusion temperature, $L/\Delta S_\mathrm{fus}$ |
| $\kappa_h$, $\kappa_c$ | m²/s | Thermal and chemical eddy diffusivities |
| $l$ | m | Mixing length |
| $\eta$, $\eta_m$ | Pa·s | Dynamic viscosity (mixture, melt) |
| $j_\mathrm{grav}$ | kg/m²/s | Gravitational-separation mass flux |
| $F(\zeta)$ | m² | Melt-solid mobility (permeability over porosity) at the porosity $\zeta$ |
| $K_S$ | Pa | Adiabatic bulk modulus (Adams-Williamson) |
| $\varepsilon$ | -- | Surface emissivity |
| $\sigma$ | W/m²/K⁴ | Stefan-Boltzmann constant |
| $\mathrm{smth}(\phi)$ | -- | Phase-boundary smoothing function (tanh by default; cubic-Hermite fallback) |

## Code mapping

The formulation maps to the following source modules:

| Component | Source module |
|-----------|---------------|
| Mesh, $\xi$ transform, A-W and external pressure profiles | `aragog.mesh` |
| EOS lookup tables (`EntropyEOS`) and phase evaluator (`EntropyPhaseEvaluator`) | `aragog.eos` |
| Boundary conditions (grey-body, UTBL, prescribed flux/T) | `aragog.solver.boundary` |
| Time integration, CVODE/Radau dispatch, retry-ladder hooks | `aragog.solver.entropy_solver` |
| Per-RHS flux assembly, MLT, gravitational separation, mixing | `aragog.solver.entropy_state` |
| JAX-traceable phase and flux for the analytic Jacobian path | `aragog.jax` |
| Configuration parsing | `aragog.parser`, `aragog.config` |
| Diagnostic helpers (rheological front, integrated enthalpy, volume average) | `aragog.output.diagnostics` |

For the package layout in detail, see [Code architecture](code_architecture.md). For the public API, see the [API reference](../Reference/api/index.md).

[^cite-abe1993]: Yutaka Abe, *[Thermal evolution and chemical differentiation of the terrestrial magma ocean](https://doi.org/10.1029/GM074p0041)*, Geophysical Monograph 74, AGU, 41–54, 1993. [SciX](https://scixplorer.org/abs/1993GMS....74...41A/abstract).
[^cite-abe1995]: Y. Abe, *Basic equations for the evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Scientific Publishing Company, 215-230, 1995.
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
