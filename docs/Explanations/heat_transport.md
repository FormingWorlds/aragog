# Heat transport

The difference between the heat that enters a shell and the heat that leaves it changes its entropy. Aragog assembles the total radial heat flux at each basic node from 4 contributions that the configuration switches on or off:

$$
F_\mathrm{tot} = F_\mathrm{cond} + F_\mathrm{conv} + F_\mathrm{grav} + F_\mathrm{mix}.
$$

Each term is switched on or off by a boolean in the `[energy]` section (`conduction`, `convection`, `gravitational_separation`, `mixing`); a flux that is switched off is exactly zero. A model of a planet uses the first 3 terms: $F_\mathrm{mix}$ counts the latent heat of a mush a second time ([The heat flux of a mush](mush_heat_flux.md)). Internal heating sources (radiogenic, tidal) are documented separately in [Energy equation](energy_equation.md).

The conduction and convection fluxes use the entropy gradient $\partial S/\partial r$ as their driver. The gravitational-separation and mixing fluxes depend on the melt fraction $\phi$ (see their sections). Temperature, density, heat capacity, thermal expansivity, and the isentropic temperature gradient $(\partial T/\partial P)_S$ are looked up from the EOS at $(P, S)$ on every RHS evaluation.

## Conduction

Aragog writes the Fourier flux with the entropy gradient. It uses $T/c_p$ for $(\partial T/\partial S)_P$ and the isentropic temperature gradient of the EOS:

$$
F_\mathrm{cond}
= -k\left[\frac{T}{c_p}\,\frac{\partial S}{\partial r} + \left.\frac{\partial T}{\partial P}\right|_S \frac{\partial P}{\partial r}\right].
$$

The pressure gradient is the configured profile (Adams-Williamson or external mesh file). When the entropy gradient vanishes (an isentropic profile) the conduction flux reduces to the adiabatic part alone, which is non-zero because the EOS provides $(\partial T/\partial P)_S$ directly. Inside a mush, Aragog builds both slopes from the properties of melt and solid at the phase boundaries. They can differ from the slopes of the temperature that Aragog uses there ([The entropy slope at the CMB node](core_bc.md#the-entropy-slope-at-the-cmb-node)).

Inside a mush, the conductivity $k$ is the blend of `phase_solid.thermal_conductivity` and `phase_liquid.thermal_conductivity` with the melt fraction. Next to a phase boundary, the [smoothing weight](two_phase_flow.md#phase-boundary-smoothing) blends this value with the conductivity of the pure phase.

In a mush, [`mush_buoyancy`](mush_buoyancy.md) sets the adiabatic part of the flux.
With `cp_blend = "latent"`, both laws use the mixture term $c_p=T_\mathrm{fus}\Delta S/\Delta T$ in the factor $T/c_p$ on the entropy gradient.
The [phase boundaries](mush_buoyancy.md) set the mean temperature $T_\mathrm{fus}$ and intervals $\Delta S$ and $\Delta T$.

## Convection (mixing-length theory)

Convection is parameterised as eddy diffusion of entropy:

$$
F_\mathrm{conv} = -\rho T \kappa_h \tfrac{\partial S}{\partial r}.
$$

In a mush, $S$ is the entropy of melt plus crystals, so this flux carries the latent heat too ([The heat flux of a mush](mush_heat_flux.md)).

There is no explicit "superadiabatic gradient" subtraction in the entropy formulation: the adiabat corresponds to $\partial S/\partial r = 0$, so the entropy gradient itself measures departures from the adiabat.

For positive `eddy_diffusivity_thermal`, the switch width controls where $\kappa_h$ is positive on faces that use their own gradient. Let $w$ = `energy.mlt_switch_width`:

- With the default $w > 0$ the drive, the floor and (for positive `eddy_diffusivity_chemical`) $\kappa_c$ turn on over a width $w$ on the unstable side of $\partial S/\partial r = 0$, so $\kappa_h > 0$ only on unstable nodes, as with the hard switch. [Mixing-length theory](mixing_length.md#the-switch-at-zero-entropy-gradient) gives the law.
- With $w = 0$, $\kappa_h > 0$ only on unstable nodes and on nodes with the floor. The [next subsection](#the-hard-switch-and-the-convective-threshold) is about this hard switch, which a positive `convective_threshold` $D$ needs.

A negative `eddy_diffusivity_thermal` sets $\kappa_h$ to its magnitude on every node and raises it to the floor where the floor acts. With inner boundary condition 2 or 3 the CMB node takes $\kappa_h$ of node 1 before the floor acts ([Eddy diffusivity at the CMB node](#eddy-diffusivity-at-the-cmb-node)).

### The hard switch and the convective threshold

With $w = 0$ the mixing-length drive acts only where $\partial S/\partial r < 0$, the usual instability criterion and the switch of SPIDER (except at the 2 boundary nodes, see [Eddy diffusivity at the CMB node](#eddy-diffusivity-at-the-cmb-node) and [Convective threshold](spider_comparison.md#convective-threshold)), and there it uses $\max(|\partial S/\partial r|, D)$: for $D > 0$ an unstable node next to the adiabat gets at least the eddy diffusivities $\kappa_h$ and $\kappa_c$ of a gradient $D$, while $F_\mathrm{conv}$ still goes to zero with $\partial S/\partial r$. The phase-modulated [floor](#phase-modulated-floor) applies wherever $\partial S/\partial r < D$, where $D$ is `energy.convective_threshold` (default 0; the numbers below use $D = 10^{-6}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$). For $D > 0$ a node just on the stable side ($0 \le \partial S/\partial r < D$) therefore keeps the floor diffusivity and no mixing-length diffusivity, so a near-zero stable gradient still diffuses; a node with a stable gradient above $D$ gets neither. Both are hard masks, and the default $D = 0$ gives the $\partial S/\partial r < 0$ switch with no minimum drive and no floor band.

$D > 0$ can stall CVODE at a node whose gradient stays near 0 ([When a CVODE call stalls](../How-to/solver-method-tuning.md#when-a-cvode-call-stalls)).

#### The threshold against the gradients of a run

$D = 10^{-6}$ sits between the gradients of a liquid layer and of a mush. In one coupled 1 $M_\oplus$ run with 80 mesh levels (the run is not in the repository), the median $|\partial S/\partial r|$ is $2$ to $4 \times 10^{-7}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ in the liquid layer, while the mush has at least $3 \times 10^{-5}$ and a crystallisation front $2 \times 10^{-3}$ to $0.1$. So $D$ acts mainly on liquid nodes near the adiabat; a mush or front node is in the band $0 \le \partial S/\partial r < D$ only while its gradient passes through it. A solid node in the band gets $4.8 \times 10^{-3}$ of the floor, 0.048 m$^2$ s$^{-1}$ at `kappah_floor` = 10, and a downward flux of at most $4.8 \times 10^{-3}\,\rho T\,\kappa_h^\mathrm{floor} D$, about 1 W m$^{-2}$ for $\rho T = 2 \times 10^7$ kg K m$^{-3}$. These floor values hold with the rheology off. With `rheology.enabled = true` the floor in a fully solid cell ($\phi = 0$) is exactly 0 ([Solid-state convection, Section 7](solid_state_convection.md#7-interaction-with-the-eddy-diffusivity-floor)).

#### The flux on the stable side below the threshold

In the band $0 \le \partial S/\partial r < D$ the flux is $-\rho T \kappa_h^\mathrm{floor}(\phi)\, \partial S/\partial r$, downward and at most $\rho T \kappa_h^\mathrm{floor} D$, about $2 \times 10^2$ W m$^{-2}$ for $\rho T = 2 \times 10^7$ kg K m$^{-3}$, `kappah_floor` = 10 m$^2$ s$^{-1}$ and $D = 10^{-6}$. Where $(\partial T/\partial P)_S > 0$, the temperature still falls upward in the band (the superadiabatic part $(T/c_p)\,D$ is far below the adiabatic gradient), so this flux runs against the temperature gradient and lowers the total entropy; the bound above limits that term. The flux drops to zero at $D$, a jump of at most the same size, and the flux law is anti-diffusive at that point: a stable gradient close to $D$ is pushed away from $D$. For a positive `eddy_diffusivity_chemical`, the chemical eddy diffusivity $\kappa_c$ is built from the mixing-length value, which is zero in the band, so the [mixing flux](#chemical-mixing-of-melt-fraction) does not act there (a negative value sets $\kappa_c$ on every node; a [residual drive on the NumPy path](../Validation/numerics.md#the-numpy-and-jax-right-hand-sides-inside-the-switch) is of order $10^{-18}$ m$^2$ s$^{-1}$ or less in a mush). For a positive `eddy_diffusivity_chemical` and $D > 0$ the mixing flux of a mush jumps at $\partial S/\partial r = 0$; a [Known limit of the Validation page](../Validation/mixing_flux.md#a-moving-front-under-the-mixing-length-eddy-diffusivity) gives its size on a test state. At the CMB basic node the [rule of that node](#eddy-diffusivity-at-the-cmb-node) applies. With `quasi_steady` $F_\mathrm{cmb}$ follows the total flux of the node above (its floor jump at $D$, and for a positive `eddy_diffusivity_chemical` its mixing-flux jump at 0 in a mush), scaled by the split of heat capacity between the core and the first cell; with `core_module` and `bower2018` the core model sets $F_\mathrm{cmb}$.

### Eddy diffusivity

$\kappa_h$ is the product of a mixing length $l(r)$ and a regime-dependent velocity scale. Following Abe (1993)[^cite-abe1993], Aragog blends the viscous and inviscid limits via a $\tanh$ on the cell Reynolds number:

$$
v_\mathrm{visc} = \frac{\alpha\,g\,T\,(-\partial S/\partial r)\,l^3}{18\,\nu\,c_\mathrm{flow}},\qquad
v_\mathrm{inv} = \left[\frac{\alpha\,g\,T\,(-\partial S/\partial r)\,l^2}{16\,c_\mathrm{flow}}\right]^{1/2},
$$

The heat capacity for flow $c_\mathrm{flow}$ (J/kg/K) equals $c_p$ under `"mean"`.
In a mush the [local law](mush_buoyancy.md) uses the cell temperature for $c_\mathrm{flow}$ and the specific volume contrast for expansivity $\alpha$.

$$
\kappa_h = l\,[(1-w_\mathrm{Re})\,v_\mathrm{visc} + w_\mathrm{Re}\,v_\mathrm{inv}],\qquad
w_\mathrm{Re} = \tfrac{1}{2}\Big[1 + \tanh\!\big((\mathrm{Re} - Re_\mathrm{crit})/\Delta\big)\Big],
$$

with $\mathrm{Re} = v_\mathrm{visc}\,l / \nu$ and a narrow blend width $\Delta = 0.01\,Re_\mathrm{crit}$. The critical Reynolds number $Re_\mathrm{crit} = 9/8$ that Aragog inherits comes via Abe (1995)[^cite-abe1995] and is documented in Bower et al. (2018)[^cite-bower2018] §2.1. The narrow blend keeps inviscid mixing confined to the convecting regime; widening it leaks inviscid $\kappa_h$ into the solid phase and induces $T_\mathrm{core}$ bistability.

### Mixing length profile

| `mixing_length_profile` | Formula |
|-------------------------|---------|
| `"nearest_boundary"` | $l(r) = \min(r_\mathrm{top} - r,\ r - r_\mathrm{cmb})$ |
| `"constant"` | $l$ = configured fraction of mantle thickness |

When solid-state mantle rheology is enabled (`[phase_solid.rheology]`), the top boundary mixing-length slope $s_\mathrm{top}$ scales with the viscosity contrast in the upper thermal boundary layer, and a stagnant lid can suppress convective transport near the surface. See [Solid-state convection](solid_state_convection.md) for rheology laws, stagnant-lid stress closures, and boundary slope scalings.

### Phase-modulated floor

A phase-aware floor on $\kappa_h$ is set by `kappah_floor`:

$$
\kappa_h \;\to\; \max\!\big(\kappa_h,\ \kappa_h^\mathrm{floor}(\phi)\big),
$$

where $\kappa_h^\mathrm{floor}(\phi)$ follows the melt fraction $\phi$ across the rheological ramp:

- about `kappah_floor` in a liquid, half of it at the ramp centre, and $4.8 \times 10^{-3}$ of it in a solid (0.048 m$^2$ s$^{-1}$ at `kappah_floor` = 10), with the rheology off;
- exactly 0 in a fully solid cell ($\phi = 0$) with `rheology.enabled = true` ([Solid-state convection, Section 7](solid_state_convection.md#7-interaction-with-the-eddy-diffusivity-floor)).

With $w = 0$ the floor acts only on cells with $\partial S/\partial r < D$, and it is zero in layers with a stable gradient above $D$. The default $w > 0$ weights it by the weight $r$ of the [onset law](mixing_length.md#the-switch-at-zero-entropy-gradient): 0 on a stable face, 1 for $-\partial S/\partial r \ge w$. So the floor lifts $\kappa_h$ on unstable cells only. SPIDER carries no eddy-diffusivity floor, so $\kappa_h^\mathrm{floor}=0$ in stratified layers is the SPIDER-consistent limit. Removing the floor on steep stable gradients keeps a just-frozen, stably-stratified front cell from receiving a spurious sign-flipped convective flux that would otherwise pin it below its solidus. The thermal and chemical eddy diffusivities also accept independent scale factors:

| Key | Meaning |
|-----|---------|
| `eddy_diffusivity_thermal` | Factor on the mixing-length $\kappa_h$, before the floor. A negative value sets $\kappa_h$ to its magnitude on every node (the SPIDER convention). |
| `eddy_diffusivity_chemical` | Factor on the mixing-length $\kappa_h$, before the floor and before `eddy_diffusivity_thermal`, that gives $\kappa_c$. A negative value sets $\kappa_c$ to its magnitude on every node. With `mlt_switch_width` $w > 0$, a positive setting is multiplied by the weight $r$ of the [onset law](mixing_length.md#the-switch-at-zero-entropy-gradient). |

### Eddy diffusivity at the CMB node

What eddy diffusivity does the core-mantle boundary (CMB) node get, and how much heat does convection then carry out of the core?

With `inner_boundary_condition = 1` the CMB node (node 0) follows the same rule as every other node: the mixing-length eddy diffusivity from its own entropy gradient, or its own [floor](#phase-modulated-floor), whichever is larger,

$$
\kappa_h[0] = \max\!\big(\kappa_h^\mathrm{mlt}[0],\ \kappa_h^\mathrm{floor}[0]\big).
$$

Here $\kappa_h^\mathrm{mlt}[0]$ is the mixing-length value of node 0 and $\kappa_h^\mathrm{floor}[0]$ its floor (its own melt fraction; with `mlt_switch_width` $w = 0$ only where $\partial S/\partial r[0] < D$, with $w > 0$ times the weight $r$ of the [onset law](mixing_length.md#the-switch-at-zero-entropy-gradient)).
So $\kappa_h[0]$ does not depend on node 1, and over a stable CMB gradient it is 0 (for a positive `eddy_diffusivity_thermal` and $D = 0$).
Heat then crosses the CMB face by conduction only.
With `inner_boundary_condition = 2` and `3` node 0 takes the mixing-length value of node 1 instead, also over a stable CMB gradient, as SPIDER does at the CMB node (`energy.c`); the floor of node 0, which SPIDER does not have, still acts: $\kappa_h[0] = \max(\kappa_h^\mathrm{mlt}[1],\ \kappa_h^\mathrm{floor}[0])$.
Bower et al. (2018) do not use the node law at the CMB: they set the CMB flux from the energy balance of the lowest cell.

The eddy diffusivity of node 0 sets the CMB flux with `inner_boundary_condition = 3`, which keeps the computed flux of node 0, and with `inner_boundary_condition = 1` and `core_bc` `energy_balance` or `gradient`.
With the `nearest_boundary` profile the mixing length is 0 at the CMB, so for the second case Aragog refuses `nearest_boundary` with a `ValueError` when the solver is built; with `inner_boundary_condition = 3` node 0 takes the value of node 1, and both profiles are allowed, except that `outer_boundary_condition = 5` needs the mixing length 0 at the surface node (`nearest_boundary`, or `constant` with `mixing_length_constant_fraction = 0`).
With `quasi_steady` $F_\mathrm{cmb}$ follows the total flux of the node above, scaled by the split of heat capacity between the core and the first cell; with `core_module` and `bower2018` the core model sets $F_\mathrm{cmb}$.

**Where this is checked.** [CMB eddy flux](../Validation/cmb_eddy_flux.md); worked example in the [tutorial](../Tutorials/cmb_eddy_diffusivity.md).

## Gravitational separation of melt

In the partially molten regime, melt and solid separate vertically by gravity. The mass flux is

$$
j_\mathrm{grav} = \rho\,\phi(1-\phi)\,v_\mathrm{rel}\,\mathrm{smth}(\phi),\qquad
v_\mathrm{rel} = \frac{(\rho_s - \rho_m)\,g\,F(\zeta)}{\eta_\mathrm{mix}},
$$

with $g > 0$ the gravity magnitude (a melt denser than the solid does not drain: a mush density between $\rho_s$ and $\rho_l$ is then at or above $\rho_s$, so the porosity is floored and $v_\mathrm{rel}$ is about 0, see [Two-phase flow](two_phase_flow.md)), $F(\zeta)$ the melt-solid mobility at the porosity $\zeta$ (the permeability over porosity, detailed below; `separation_buoyancy` sets its form, see [Two-phase flow](two_phase_flow.md)) and $\eta_\mathrm{mix}$ the drag viscosity selected by `separation_viscosity`.
The default, `"melt"`, is the [viscosity of the melt](melt_viscosity.md), a constant or a law; with the constant it matches SPIDER's `GetGravitationalHeatFlux`.
The alternative, `"mixture"`, is the rheological-transition-blended mixture viscosity: liquid near and above `phi_rheo`, ramping smoothly to the solid viscosity below it, so settling locks up through the same transition that sets the bulk rheology.
The corresponding heat flux is

$$
F_\mathrm{grav} = j_\mathrm{grav}\,L_\mathrm{m}(P, \phi),
$$

where $L_\mathrm{m}$ (J kg$^{-1}$) is the heat that turns crystals into melt, from the EOS tables at the pressure of the face. The heat flux between 2 cells is the extremum of this product ([The heat that moves with the melt](separation_flux.md#the-heat-that-moves-with-the-melt)).

### Melt-solid mobility across the three Abe regimes

The factor that sets the relative velocity, $v_\mathrm{rel} = F(\zeta)\,(\rho_s-\rho_m)\,g/\eta_\mathrm{mix}$, is the melt-solid mobility $F(\zeta)$: the permeability $K(\zeta)$ divided by the porosity $\zeta = (\rho_s-\rho)/(\rho_s-\rho_m)$, with $\rho$ the density of the mixture, clipped to $[0, 1]$. The porosity is the volume fraction of melt; the melt fraction $\phi$ is a mass fraction.
Following Abe (1995)[^cite-abe1995] and Bower et al. (2018)[^cite-bower2018] §2.1, with $a$ the grain size set by `grain_size`, its three regimes are

$$
F(\zeta) = \frac{K(\zeta)}{\zeta} = a^2
\begin{cases}
\dfrac{2}{9} & \zeta > 0.771462 \quad\text{(Stokes settling)} \\[2mm]
\dfrac{5}{7}\,\zeta^{4.5} & 0.0769452 \le \zeta \le 0.771462 \quad\text{(Rumpf-Gupte)} \\[2mm]
10^{-3}\,\dfrac{\zeta^2}{(1-\zeta)^2} & \zeta < 0.0769452 \quad\text{(Blake-Kozeny-Carman)}
\end{cases}
$$

The permeability itself is $K(\zeta) = \zeta\,F(\zeta)$, which recovers the Stokes ($K \propto \zeta$), Rumpf-Gupte ($K \propto \zeta^{5.5}$), and Blake-Kozeny-Carman ($K \propto \zeta^3/(1-\zeta)^2$) forms; the extra power of porosity that separates $K$ from $F$ is the Darcy $1/\zeta$ in the relative velocity.
Aragog evaluates a $\tanh$-blended composite of the three branches rather than the hard piecewise switch, so that $F(\zeta)$ and its porosity derivative stay continuous for the JAX Jacobian.
The equations above and Figure 1 are the `separation_buoyancy = "solid"` form; the default `"mixture"` multiplies the Blake-Kozeny-Carman and Rumpf-Gupte branches by $(1-\zeta)$ ([Two-phase flow](two_phase_flow.md)).
Figure 1 plots the dimensionless mobility $F(\zeta)/a^2$: the three individual branches (dashed) and the blended composite of the `"solid"` form (solid line), as the verification script computes it.

![Melt-solid mobility F(porosity)](../figures/vv/fig_04_permeability.png)

**Figure 1.** The gravitational-separation mobility $F(\zeta) = K(\zeta)/\zeta$ (the permeability divided by porosity), shown as the dimensionless $F(\zeta)/a^2$ against porosity. Dashed lines: the three regime branches considered individually, namely Blake-Kozeny-Carman (BKC), Rumpf-Gupte (RG), and Stokes settling, following Abe (1995)[^cite-abe1995] and Bower et al. (2018)[^cite-bower2018] §2.1. Solid black: the smooth tanh-blended composite of the `separation_buoyancy = "solid"` form, with regime-switch porosities $\zeta_1=0.0769452$ (BKC to RG) and $\zeta_2=0.771462$ (RG to Stokes). (a) Linear axis showing the smooth crossover. (b) Log-log axis showing the BKC regime extending to vanishingly small porosity. The script's numpy and JAX copies of the formula agree to within float-64 machine epsilon ($\max|\Delta F|=1.1\times 10^{-16}$ in absolute units).

### Phase-boundary smoothing

The factor $\phi(1 - \phi)$ makes the gravitational-separation flux 0 at the solidus and at the liquidus. The smoothing function $\mathrm{smth}(\phi)$ weakens the flux next to these 2 ends. It does not act on the [mixing flux](#chemical-mixing-of-melt-fraction). Two forms are configurable:

| `phase_smoothing` | Formula |
|-------------------|---------|
| `"tanh"` (default) | SPIDER-style two-branch $\mathrm{get\_smoothing}$ with width `matprop_smooth_width = 0.01`; $\mathrm{smth}(\phi) \approx 1$ across $[0.05, 0.95]$ and 0.5 at the solidus and at the liquidus |
| `"cubic_hermite"` | $\mathrm{smth}(\phi) = 16\,\phi^2(1 - \phi)^2$ (intermediate-$\phi$ damping; fallback for residual EoS mismatch) |

Here $\phi$ is the melt fraction at which the law is evaluated.

### The flux between 2 cells

At a face, $F_\mathrm{grav}$ is the smallest value of its law between the melt fractions of the 2 cells where the upper cell holds more melt, and the largest value where it holds less. So a cell gives away only a phase that it holds: a mush below clear melt sends no heat up, and a solid below a mush gives no melt. [Settling of crystals](separation_flux.md) explains the rule and its limits.

## Chemical mixing of melt fraction

With `energy.mixing = true`, Aragog adds a flux of latent heat for the parcels that convection mixes in a mush, Eq. 9 of Bower et al. (2018)[^cite-bower2018]:

$$
F_\mathrm{mix} = -\kappa_c\,\rho\,T_\mathrm{fus}\,\Delta S_\mathrm{fus}\,\frac{\partial \phi}{\partial r},
$$

with $\partial\phi/\partial r$ at a face from the melt fractions of the 2 cells next to it. Here $\kappa_c$ is the chemical eddy diffusivity (m$^2$ s$^{-1}$; `eddy_diffusivity_chemical` in the [table](#phase-modulated-floor)), $\rho$ the density (kg m$^{-3}$) and $\Delta S_\mathrm{fus}$ the entropy of fusion (J kg$^{-1}$ K$^{-1}$). $T_\mathrm{fus}$ (K) is the mean of the solidus and liquidus temperatures; the EOS defines the latent heat $L = T_\mathrm{fus}\,\Delta S_\mathrm{fus}$. The cell melt fraction and the reason for the cell form are in [Chemical mixing of melt fraction](two_phase_flow.md#chemical-mixing-of-melt-fraction).

The convective flux already contains this latent heat, so the sum of both fluxes counts it 2 times. The option is there to compare with Bower et al. (2018) and with SPIDER; `mixing = false` gives the physical law ([The heat flux of a mush](mush_heat_flux.md)).

**Where this is checked.** [Mixing flux](../Validation/mixing_flux.md); worked example in the [tutorial](../Tutorials/mixing_flux.md).

## Internal heating

Internal heating contributes to the entropy equation through the source term $\rho H$ in the integral balance. Two contributions are tracked; the radiogenic-decay model and the per-isotope configuration are discussed in [Energy equation](energy_equation.md). Per-call energy integrals (`step_dE_Q_radio_J`, `step_dE_Q_tidal_J`) are documented in [Energy diagnostics](energy_diagnostics.md).

- **Radiogenic.** $H_\mathrm{radio} = \sum_i \chi_i \varphi_i \exp(-\ln 2\,(t - t_0)/\tau_{1/2,i})$, time-dependent and (typically) space-uniform.
- **Tidal.** Per-staggered-node array supplied through `tidal_array`; broadcast scalar or length-$N$ array.

The volumetric work done when melt of different density is transported across a pressure gradient is *not* added as an explicit volumetric source. By definition the enthalpy contrast $\Delta h = \Delta u + P\,\Delta v$, and on a hydrostatic column $\partial \Delta h/\partial r \supset \Delta v\,\partial P/\partial r = -\rho g\,\Delta v$, so $-\partial/\partial r(j\,\Delta h) \supset +\rho g\,\Delta v\,j$ already carries the same quantity through the divergence of the $\Delta h$-weighted mass-flux contributions to `_heat_flux`. Adding it explicitly would double-count (Bower et al. (2018)[^cite-bower2018] §3, SPIDER `energy.c`).

## Per-component flux output

The basic-node flux contributions are exposed individually on `SolverOutput`:

| Field | Component |
|-------|-----------|
| `jcond_b` | $F_\mathrm{cond}$ |
| `jconv_b` | $F_\mathrm{conv}$ |
| `jgrav_b` | $F_\mathrm{grav}$ |
| `jmix_b` | $F_\mathrm{mix}$ |
| `heat_flux` | $F_\mathrm{tot}$ |
| `dSdr_b` | $\partial S/\partial r$ at basic nodes |

Per-staggered-node heating is in `heating` (sum of the two contributions); the split is in the totals `Q_radio_total` and `Q_tidal_total` [W]. The arrays `heating_radio` and `heating_tidal` are properties of `EntropyState`.

### Decomposition on a fully-mushy state

![Heat-flux decomposition](../figures/vv/fig_02_flux_decomposition.png)

**Figure 2.** (a) Magnitude of the four heat-flux components $F_\text{cond}$, $F_\text{conv}$, $F_\text{grav}$, $F_\text{mix}$ and their sum on an 80-cell Earth mesh, evaluated at a fully-mushy state where the entropy on each cell is the midpoint of the local solidus and liquidus values plus a small surface-ward gradient. Open triangles mark cells where the signed flux is negative. The four components reconstruct $F_\text{tot}$ to floating-point round-off ($\max|F_\text{tot}-\sum F_i|/|F_\text{tot}| < 10^{-15}$). (b) Internal volumetric heating sources $H_\text{radio}$, $H_\text{tidal}$ at the staggered nodes for the same state, with the bundled radionuclide cocktail at $t=0$.

[^cite-abe1993]: Yutaka Abe, *[Thermal evolution and chemical differentiation of the terrestrial magma ocean](https://doi.org/10.1029/GM074p0041)*, Geophysical Monograph 74, AGU, 41–54, 1993. [SciX](https://scixplorer.org/abs/1993GMS....74...41A/abstract).
[^cite-abe1995]: Y. Abe, *Basic equations for the evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Scientific Publishing Company, 215-230, 1995.
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49–62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
