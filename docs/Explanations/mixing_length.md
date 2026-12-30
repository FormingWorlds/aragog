# Mixing-length theory

Magma-ocean convection cannot be resolved as 3-D unsteady flow inside a 1-D thermal evolution code, so the convective heat flux must be closed by a parameterisation.
Two closures dominate the published literature on terrestrial and exoplanet magma oceans.

1. **Mixing-length theory** (MLT) is a *local* closure: at every radial node an eddy diffusivity $\kappa_h$ is built from the local entropy gradient, gravity, density, viscosity, and a mixing length $l(r)$.
   The radial entropy profile $S(r,t)$ is the prognostic variable and the heat flux at each basic node follows from the local state.
   Aragog and [SPIDER](https://github.com/FormingWorlds/SPIDER) (Bower et al. (2018)[^cite-bower2018]) use MLT.
   Earlier MLT-style magma-ocean work goes back to Abe (1993)[^cite-abe1993].

2. **Boundary-layer theory** (BLT), also called *parameterised convection*, is a *global* closure: the interior is taken to be well mixed and near isentropic, and the heat flux out of the layer is fixed by a Nusselt-Rayleigh (Nu-Ra) scaling across a thin thermal boundary layer (TBL) at the surface (and sometimes the core-mantle boundary).
   The radial structure collapses to one or two state variables (a potential temperature, optionally a melt-fraction front).
   This closure underlies the magma-ocean models of Elkins-Tanton (2008)[^cite-elkinstanton2008], Hamano et al. (2013)[^cite-hamano2013], Schaefer et al. (2016)[^cite-schaefer2016], and the parameterised lineage reviewed by Solomatov (2007)[^cite-solomatov2007].

This page describes what MLT does inside Aragog, what BLT does in those companion codes, and where the two approaches make different physical statements.
For the algebraic formulas of the four heat flux components Aragog assembles, see [Heat transport](heat_transport.md).
For the SPIDER cross-check, see [Aragog vs SPIDER](spider_comparison.md).

## Mixing-length theory inside Aragog

MLT was developed for stellar interiors by Vitense (1953)[^cite-vitense1953] and adapted to terrestrial magma oceans by Abe (1993); the critical Reynolds number $\mathrm{Re}_\mathrm{crit} = 9/8$ is that of Abe (1993), Eq. 15, and is documented in Bower et al. (2018) §2.1.
The convective heat flux at a basic node is parameterised as eddy diffusion of entropy:

$$
F_\mathrm{conv} = -\rho\,T\,\kappa_h\,\frac{\partial S}{\partial r}.
$$

The flux is driven where $\partial S/\partial r < 0$; by default the drive, the floor below and the chemical eddy diffusivity $\kappa_c$ turn on over a width $w$ = `energy.mlt_switch_width` ([next section](#the-switch-at-zero-entropy-gradient)).
With $w = 0$ the switches are hard: the drive acts only where $\partial S/\partial r < 0$ and uses at least the threshold $D$ = `energy.convective_threshold` there, the floor acts where $\partial S/\partial r < D$ ([Heat transport](heat_transport.md#the-hard-switch-and-the-convective-threshold)), and $\kappa_c$ takes no weight.
The buoyancy driver is the locally *superadiabatic* entropy gradient.
In Aragog's entropy form there is no explicit subtraction of an adiabat: the adiabatic state is $\partial S/\partial r = 0$ by definition, so the entropy gradient itself measures the deviation from the adiabat.

The eddy diffusivity $\kappa_h$ is the product of $l$ and a velocity scale that blends a viscous and an inviscid limit on the cell Reynolds number ([Heat transport](heat_transport.md#eddy-diffusivity)).
The viscous limit recovers the laminar Stokes-like scaling $\kappa_h \propto l^4/\nu$ at low Re, the inviscid limit recovers the free-fall scaling $\kappa_h \propto l^2 (\alpha g T \,|\partial S/\partial r|/c_p)^{1/2}$ at high Re.
This is the Abe (1993) two-regime form; SPIDER implements it as a hard `if/else` on Re, Aragog as a tanh blend so the JAX Jacobian stays smooth.

A phase-modulated diffusivity floor `kappah_floor` is an Aragog addition. It lifts the eddy diffusivity in unstable cells by an amount that follows the melt fraction. SPIDER has no such floor, so the 2 codes agree only where the floor is off ([Heat transport](heat_transport.md#phase-modulated-floor)).

The [comparison inside the switch](../Validation/numerics.md#the-numpy-and-jax-right-hand-sides-inside-the-switch) tests the rates from NumPy (`EntropyState.update`) and JAX (`aragog.jax.phase.compute_mlt`).

When solid-state mantle rheology is enabled, the mixing-length profile boundary slopes depend on the viscosity contrast in the boundary layer. See [Solid-state convection](solid_state_convection.md) for the slope scaling and parameterization.

## The switch at zero entropy gradient

How does the mixing-length law turn on where the entropy gradient changes sign?
Aragog smooths the onset on the unstable side only. Consider a hard switch at $D=0$ and approach it from $x=-\partial S/\partial r>0$. Without a floor the inviscid limit gives $\kappa_h\propto\sqrt{x}$ with an infinite slope at zero. The viscous limit gives $\kappa_h\propto x$ with a finite slope. A nonzero floor introduces a step.
The default transition has a width $w$ (`energy.mlt_switch_width`, default $10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$).
A face with $\partial S/\partial r \ge 0$ carries no eddy flux (exceptions: [No eddy flux on a stable face](#no-eddy-flux-on-a-stable-face)), as with the analytic hard switch and its JAX code at `convective_threshold` = 0; the NumPy hard switch keeps a residual drive at $\partial S/\partial r = 0$.

With $x = -\partial S/\partial r$, the drive $d$ and the weight $r$ of the floor and of $\kappa_c$ are

$$
d(x) = \frac{x^2}{x + w}\ (x > 0), \quad d(x) = 0\ (x \le 0), \qquad r(x) = s^2 (3 - 2 s), \quad s = \min\!\big(\max(x/w, 0), 1\big).
$$

$d$ replaces $\max(x, 0)$ in the viscous and inviscid velocity scales $v_\mathrm{visc}$ and $v_\mathrm{inv}$ ([Heat transport](heat_transport.md#eddy-diffusivity)).
$r$ multiplies the floor and the scaled chemical eddy diffusivity $\kappa_c$: it is 0 for $x \le 0$, rises with a continuous slope, and is 1 for $x \ge w$.
So the convective flux and its derivative with respect to the gradient are continuous at $x = 0$, which the Jacobian of the solver needs.
The maximum of the mixing-length value and the floor keeps a kink where the 2 are equal, as with the hard switch.

### How close the law comes to the hard switch

For $x \gg w$ the law approaches the hard switch, but only as fast as $w/x$:

$$
\frac{\kappa_h}{\kappa_{h,0}} = \left(\frac{x}{x + w}\right)^{1/2}\ \text{(inviscid branch)}, \qquad \frac{\kappa_h}{\kappa_{h,0}} = \frac{x}{x + w}\ \text{(viscous branch)},
$$

with $\kappa_{h,0}$ the hard-switch value at the same gradient.

On the inviscid branch $\kappa_h = a\,d^{1/2}$, with $a = l\,[\alpha g T l^2/(16 c_p)]^{1/2}$.
For a melt cell with $l = 10^5$ m, $\alpha = 3\times10^{-5}$ K$^{-1}$, $g = 9.81$ m s$^{-2}$, $T = 4000$ K and $c_p = 1000$ J kg$^{-1}$ K$^{-1}$:

- at $x \le 0$, $\kappa_h$ and the flux are 0, as with the analytic hard switch at `convective_threshold` = 0;
- at $x = w$, $\kappa_h$ is 6065 m$^2$ s$^{-1}$, 0.707 times the hard-switch value of 8578 m$^2$ s$^{-1}$;
- at $x = 5w$ the ratio is 0.913, at $x = 100w$ it is 0.995.

**Known limit.** The ratio $\kappa_h/\kappa_{h,0}$ is above 0.9 only for $x > 4.26w$ on the inviscid branch and $x > 9w$ on the viscous branch, and above 0.99 only for $x > 49.3w$ and $x > 99w$.
Faces with gradients of a few $w$ carry less heat than with the hard switch.
On the viscous branch of a steady solid-state convection case, the largest relative change of $\kappa_h$ is $2.1 \times 10^{-5}$, consistent with the maximum of $w/(x+w)$ over its faces ([Validation](../Validation/numerics.md#the-switch-at-zero-entropy-gradient)).

Limits:

- $w$ must be 0 or a number from $10^{-30}$ to $10^{3}$; any other value raises `ValueError` when the configuration loads. The upper limit is far above the entropy gradients of magma ocean runs, which stay below about 2 J kg⁻¹ K⁻¹ m⁻¹ in the runs we checked; a wider switch spans every face.
- $w > 0$ with `convective_threshold` above 0 raises `ValueError`, because the onset law replaces the shift by $D$.
- $w = 0$ gives the hard switch.

**Where this is checked.** [Validation: the switch at zero entropy gradient](../Validation/numerics.md#the-switch-at-zero-entropy-gradient).

## No eddy flux on a stable face

Does convection carry heat down a stable entropy gradient?
No, under the onset law ($w > 0$), with one exception at the CMB: with a positive `eddy_diffusivity_thermal`, $\kappa_h$ is 0 on every other face with $\partial S/\partial r \ge 0$.
The drive and the weight $r$ are both 0 there, so neither the mixing-length value nor the floor acts.
With a positive `eddy_diffusivity_chemical`, $\kappa_c$ is 0 on every face with $\partial S/\partial r \ge 0$, the CMB face included, so the chemical mixing flux $F_\mathrm{mix}$ ([Two-phase flow](two_phase_flow.md#chemical-mixing-of-melt-fraction)) does not act across a stable face.
Heat then crosses a stable face by conduction, and by gravitational separation where that is on ([Gravitational separation of melt](heat_transport.md#gravitational-separation-of-melt)).
The exception is node 0 with `inner_boundary_condition = 2` and `3`: it takes the mixing-length value of node 1, so a stable CMB face below an unstable node 1 has the mixing-length $\kappa_h$ of node 1, or the floor of node 0 where that is larger ([Eddy diffusivity at the CMB node](heat_transport.md#eddy-diffusivity-at-the-cmb-node)).
The hard switch ($w = 0$) differs: its floor term acts on every face with $\partial S/\partial r < D$ except a surface held at its temperature (`outer_boundary_condition = 5`), so a stable face below `convective_threshold` has the floor term ([The hard switch and the convective threshold](heat_transport.md#the-hard-switch-and-the-convective-threshold)), and the NumPy path keeps a residual drive near $\partial S/\partial r = 0$ ([The NumPy and JAX right-hand sides inside the switch](../Validation/numerics.md#the-numpy-and-jax-right-hand-sides-inside-the-switch)).

Each right-hand-side evaluation of the NumPy path checks this.
`check_mlt_diffusivities` raises `MLTDiffusivityError` when a stable face has a $\kappa_h$ or $\kappa_c$ other than 0 under the onset law (the $\kappa_h$ of that CMB node excepted), so a fault stops the call instead of passing.

Negative settings are constants, not laws:

- a negative `eddy_diffusivity_thermal` sets $\kappa_h$ to its magnitude on every face, raised to the floor where the floor acts;
- a negative `eddy_diffusivity_chemical` sets $\kappa_c$ to its magnitude on every face, with no weight.

Each solver call reports where stable faces mix above conduction and how much heat flows into the core ([Energy diagnostics](energy_diagnostics.md#stable-face-mixing-of-a-call)).

**Where this is checked.** [The switch weight on the mixing flux](../Validation/mixing_flux.md#the-switch-weight-on-the-mixing-flux).

## The mixing-length profile and the core-mantle boundary

Which mixing length does Aragog use near the boundaries, and which eddy diffusivity does the CMB node take?

Aragog offers 2 profiles: `nearest_boundary`, which goes to 0 at both boundaries, and `constant`.
Aragog itself has no default profile: each configuration sets `mixing_length_profile`.
PROTEUS runs Aragog with `constant` unless its configuration sets `interior_energetics.mixing_length = "nearest"`.
The `nearest_boundary` profile is

$$
l(r) = \min(r_\mathrm{top}-r,\ r - r_\mathrm{cmb}),
$$

the classical bounded-eddy profile that vanishes at both boundaries and reaches half the layer thickness at mid-mantle.
Bower et al. (2018) §2.1 motivates this distance-to-nearest-boundary choice as the form for which the calculated convective heat flux fits experimental measurements (Fig. 3 in Abe (1995)[^cite-abe1995]; Stothers & Chin (1997)[^cite-stothers1997]).
The `constant` profile is a uniform fraction of the mantle thickness, `mixing_length_constant_fraction` (0.25 unless set, the value SPIDER uses); see [Heat transport](heat_transport.md#mixing-length-profile).

With `inner_boundary_condition = 1` every node, the CMB node (node 0) included, takes the law of its own face: the mixing-length value from its own entropy gradient, or its floor, whichever is larger ([Heat transport](heat_transport.md#eddy-diffusivity-at-the-cmb-node)).
With `inner_boundary_condition = 2` and `3` node 0 takes the mixing-length value of node 1, or its own floor, whichever is larger.
With `nearest_boundary` the mixing length at the CMB is 0, so with `inner_boundary_condition = 1` node 0 has no mixing-length value and only its floor can carry heat by eddy diffusion.
With `inner_boundary_condition = 1` and `core_bc` `energy_balance` or `gradient`, the eddy diffusivity of node 0 is part of the CMB heat flux $F_\mathrm{cmb}$.
For that combination Aragog refuses `nearest_boundary` with a `ValueError` when the solver is built; use `constant` with a positive fraction or another `core_bc`. A zero constant fraction is accepted outside surface mode 5 but removes the mixing-length contribution throughout the mantle.
With `inner_boundary_condition = 3` node 0 sets $F_\mathrm{cmb}$ with the mixing-length value of node 1; with `2`, and with `1` and the other `core_bc` settings, node 0 does not set $F_\mathrm{cmb}$. Both profiles are allowed in these cases.

**Where this is checked.** [CMB eddy flux](../Validation/cmb_eddy_flux.md) checks the CMB rule as the entropy difference between the lowest cells changes sign.
The [PROTEUS validation page](https://proteus-framework.org/PROTEUS/Validation/interior_energetics/aragog.html) shows both profiles on several meshes.

## Boundary-layer theory in companion codes

BLT replaces the radial profile with one (or a few) lumped variables.
PROTEUS ships a Nu-Ra BLT closure as a standalone interior-energetics module, `boundary` (`interior_energetics.module = "boundary"`, class `BoundaryRunner`), based on Schaefer et al. (2016).
It evolves a coupled ODE in $(T_\mathrm{p}, T_\mathrm{surf})$ on a 0-D mantle plus an atmospheric column, with the convective heat flux closed as $q_\mathrm{m} = \mathrm{Nu}\,k\,(T_\mathrm{p} - T_\mathrm{surf})/d_\mathrm{mantle}$ and the thermal boundary-layer thickness $\delta_\mathrm{TBL} = d_\mathrm{mantle}/\mathrm{Nu}$ with $\mathrm{Nu} = (\mathrm{Ra}/\mathrm{Ra}_\mathrm{crit})^{\beta}$.
Three viscosity options are available: constant, an aggregate solid-melt logarithmic blend, and an Arrhenius solid mantle paired with a Vogel-Fulcher-Tammann magma-ocean branch.
The other two options for `interior_energetics.module` are `spider` and `dummy`, where `dummy` is a 0-D lumped $T_\mathrm{magma}(t)$ cooling model (no Nu-Ra scaling, no surface-flux closure).
The `param_utbl` setting in PROTEUS turns on an *ultra-thin thermal boundary-layer correction* on the surface temperature (Bower et al. (2018) Eq. 18) inside the MLT solver itself; it is a thin-BL correction *inside* MLT, not a separate BLT closure, and is independent of the `boundary` module.
The classical magma-ocean closure (Solomatov (2007), reviewing Solomatov & Stevenson (1993)[^cite-solomatovstevenson1993] and earlier scalings) writes the surface flux as

$$
F_\mathrm{surf} \;=\; k\,\frac{T_\mathrm{pot} - T_\mathrm{surf}}{\delta_\mathrm{TBL}},\qquad \delta_\mathrm{TBL} = \frac{H}{\mathrm{Nu}},
$$

with $k$ the thermal conductivity, $\delta_\mathrm{TBL}$ the thickness of the thermal boundary layer and $\mathrm{Nu}$ the Nusselt number, set by Nu-Ra scaling

$$
\mathrm{Nu} = c\,\mathrm{Ra}^{\beta},\qquad \mathrm{Ra} = \frac{\alpha g \Delta T H^3}{\kappa\,\nu},
$$

with $H$ the layer thickness and $\beta = 1/3$ for soft turbulence and $\beta \to 2/7$ for hard turbulence in the laboratory regime; for internally heated layers an $\mathrm{Ra}_H$ form is used.
The bulk magma-ocean temperature evolves through a single energy balance,

$$
\rho V c_p\,\frac{dT_\mathrm{pot}}{dt} \;=\; -A\,F_\mathrm{surf} + Q_\mathrm{int},
$$

with $F_\mathrm{surf}$ set by the BL closure (and the atmospheric column above), $Q_\mathrm{int}$ the integrated radiogenic and tidal heating, and the radial structure reconstructed from the assumed adiabat.
Elkins-Tanton (2008) couples this lumped magma-ocean evolution to a grey-body atmosphere with volatile build-up; Schaefer et al. (2016) uses an equivalent closure and adds water photolysis and hydrogen escape on top.
Both treat the magma ocean's interior as one cell.

## What the two closures actually assume

The conceptual difference is not "MLT vs BLT" as alternative formulas for the same quantity.
The two closures resolve different physical states.

| | MLT (Aragog, SPIDER) | BLT / parameterised (Elkins-Tanton (2008), Schaefer et al. (2016)) |
|---|---|---|
| State variable | $S(r,t)$ on a radial mesh | Bulk $T_\mathrm{pot}(t)$ (sometimes plus a solidification front) |
| Where convection is closed | Per cell, locally | Across the upper TBL, globally |
| Adiabaticity of interior | Emerges from the solution; not assumed | Imposed by closure |
| Phase boundaries | Resolved per cell, smoothed at solidus/liquidus | Read from depth-T table along the assumed adiabat |
| Viscous transition | Captured (viscous + inviscid blend on Re) | Usually outside the assumed scaling regime |
| Computational class | Stiff PDE in $S(r,t)$ | Lumped ODE in $T_\mathrm{pot}(t)$ |
| Ra-Nu interpretation | Implicit, recovered as a diagnostic | Explicit, imposed as the closure |
| Required input | $l(r)$, local $\alpha$, $\nu$, $c_p$, $\partial S/\partial r$ | Global Ra (or $T_\mathrm{surf}$ and $\delta_\mathrm{TBL}$) |

A more fundamental difference, also worth noting: MLT closes the convective heat transport on a *single* representative wavenumber of the convective spectrum (typically the most unstable mode, or the one carrying the most energy at saturation), so it captures the contribution of one mode and ignores the rest of the inertial range.
BLT, by contrast, closes the surface heat flux globally through the upper thermal boundary layer thickness, which is set by the *integrated* turbulent transport across all wavenumbers.
As a consequence, MLT typically *under*-estimates the true convective flux (it misses the integrated contribution of the secondary modes) while BLT typically *over*-estimates it (it lumps all transport into a single Ra-Nu scaling that cannot resolve the partial-melt regime).
The two errors point in opposite directions, and there is no general theorem that says either one bounds the truth from the same side throughout the entire magma-ocean parameter regime.

In the high-$\mathrm{Ra}$, fully-molten, isoviscous limit MLT and BLT converge: MLT in the inviscid regime recovers the same free-fall surface-flux scaling that BLT applies as a single boundary condition.
The two closures stop agreeing when:

- partial melt rheology becomes important (the rheological transition near $\phi \approx 0.4$ has a viscosity jump of $\sim 10^{15}$, well outside any single Ra-Nu fit);
- gravitational separation of melt and solid carries non-negligible mass and entropy flux ($F_\mathrm{grav}$ in [Heat transport](heat_transport.md#gravitational-separation-of-melt));
- the lower BL evolves on the same timescale as the interior (a coupled core-mantle thermal evolution where $T_\mathrm{cmb}$ and the mantle adiabat coevolve);
- the EOS-driven adiabat is non-trivial and an assumed reference adiabat is no longer accurate.

## Advantages of MLT

- **Resolved radial structure.** The full $S(r,t)$ profile is solved for, so solidification fronts, retained melt pockets, partial-melt rheology, and EOS-resolved adiabats are recovered without an assumed reference state.
- **Native handling of phase transitions.** Solidus and liquidus are smoothed per cell within the same flux assembly, so partial-melt physics enters the heat budget continuously rather than as a switch between regimes.
- **Per-component flux diagnostics.** Conduction, convection, gravitational separation, and chemical mixing fluxes ($F_\mathrm{cond}$, $F_\mathrm{conv}$, $F_\mathrm{grav}$, $F_\mathrm{mix}$) are exposed individually and reconstruct the total to floating-point round-off.
- **Two-way coupling to a multi-phase mantle.** Multi-Myr atmosphere-interior runs in which mantle composition feeds back on the lower boundary remain self-consistent because the radial structure that the lower BL sees is the solved mantle, not an imposed adiabat.
- **Captures the viscous transition.** Both viscous (laminar) and inviscid (turbulent) limits are handled inside the same closure via the smooth blend on Re, so the parameterisation extends throughout the full range from solid to fully molten without piecing together separate scaling fits.

## Advantages of BLT

- **Cheap.** A single ODE in $T_\mathrm{pot}(t)$ runs in seconds, which makes parameter sweeps over many planets and atmosphere-led parameter studies tractable where a stiff PDE solve is not.
- **Direct contact with laboratory scalings.** The Nu-Ra closure matches the form of Rayleigh-Bénard experiments and high-Ra simulations, so closure choices and uncertainties translate directly into experimentally measured exponents.
- **Defensible in the fully-molten high-Ra limit.** When the magma ocean is well-mixed and isoviscous, the BLT closure is the one MLT itself converges to in the inviscid limit, so BLT is as accurate as MLT in that regime at a small fraction of the cost.
- **Compact coupling interface.** A single bulk temperature is easier to hand to an atmospheric model than a full radial profile, which simplifies coupling pipelines where the magma ocean is one element of a larger system.

The two formulations are complementary, not competing.
BLT makes a defensible high-Ra assumption that an MLT solution can validate or invalidate by inspection of the radial profile, and most published MLT runs (including Aragog's) sit deep inside the parameter regime where BLT is also defensible during the fully-molten phase.
MLT becomes necessary, not just preferable, in the partial-melt regime and through the rheological transition.

## Aragog-specific choices

The version of MLT in Aragog inherits seven concrete choices that distinguish it from a textbook stellar-interior MLT and from a different magma-ocean MLT implementation.

- **Entropy form, not temperature form.**
  The buoyancy driver is the entropy gradient (with $w = 0$, $\max(|\partial S/\partial r|, D)$ on unstable nodes; by default the onset drive $x^2/(x+w)$, see [The switch at zero entropy gradient](#the-switch-at-zero-entropy-gradient)), not the superadiabatic temperature gradient.
  The two are equivalent through the thermodynamic identity $\partial T/\partial r - (\partial T/\partial r)_S = (T/c_p)\,\partial S/\partial r$, but the entropy form keeps the EOS-tabulated $(P,S)$ lookup as the only thermodynamic call inside the RHS.
  Aragog does not use a temperature-only prognostic equation: the entropy form couples directly to the SPIDER-format P-S property tables and blends correctly across the mushy zone by the lever rule, which outweighs the small gain in readability of a $T(r,t)$ state vector.
  For analytic benchmarks the `const_properties` mode (matching SPIDER's `-use_const_properties` flag) gives the phase evaluator constant properties in place of the EOS tables: it still evolves $S$, with $T = T_\mathrm{ref}\exp((S-S_\mathrm{ref})/c_p)$. Only a solver built without tables uses none at all ([Phase transitions](phase_transitions.md#constant-properties-analytical-mode)). It is not the production path.

- **Smooth viscous-to-inviscid blend.**
  SPIDER implements the Abe (1993) two-regime form as a hard `if/else` on Re, while Aragog blends the regimes through a $\tanh$ on Re with a narrow width ($\Delta = 0.01\,\mathrm{Re}_\mathrm{crit}$).
  The narrow width keeps the inviscid contribution confined to the convecting regime without leaking into solid layers; a wider blend gave $T_\mathrm{core}$ bistability in test runs.

- **Mixing-length profile.**
  Aragog offers the `nearest_boundary` and `constant` profiles ([The mixing-length profile and the core-mantle boundary](#the-mixing-length-profile-and-the-core-mantle-boundary)).

- **Onset law.**
  By default the drive, the floor and $\kappa_c$ turn on over a width $w$ on the unstable side of $\partial S/\partial r = 0$; SPIDER has the hard switch, $w = 0$ ([The switch at zero entropy gradient](#the-switch-at-zero-entropy-gradient)), except at the 2 boundary nodes, where it takes the eddy diffusivity of the next interior node ([Eddy diffusivity at the CMB node](heat_transport.md#eddy-diffusivity-at-the-cmb-node), [Convective threshold](spider_comparison.md#convective-threshold)).

- **Convective threshold.**
  With $w = 0$, a gradient $D$ (`energy.convective_threshold`, default 0) sets a minimum drive on unstable nodes and the upper edge of the floor ([Heat transport](heat_transport.md#the-hard-switch-and-the-convective-threshold)).

- **Phase-modulated diffusivity floor.**
  `kappah_floor` lifts the eddy diffusivity in unstable cells by an amount that follows the melt fraction, and SPIDER has no such floor ([Heat transport](heat_transport.md#phase-modulated-floor)).

- **Per-component flux diagnostics.**
  Aragog reports $F_\mathrm{conv}$ separately from the conduction, gravitational-separation, and chemical-mixing fluxes, with reconstruction of the total to floating-point round-off (Figure 2 of [Heat transport](heat_transport.md)).
  This component-wise decomposition is not natural in a BLT formulation, where the single closed-form $F_\mathrm{surf}$ is the only flux available for diagnostics.

[^cite-abe1993]: Y. Abe, *[Thermal evolution and chemical differentiation of the terrestrial magma ocean](https://doi.org/10.1029/GM074p0041)*, Geophysical Monograph 74, AGU, 41-54, 1993. [SciX](https://scixplorer.org/abs/1993GMS....74...41A/abstract).
[^cite-abe1995]: Y. Abe, *Basic equations for the evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Scientific Publishing Company, 215-230, 1995.
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-elkinstanton2008]: L. T. Elkins-Tanton, *[Linked magma ocean solidification and atmospheric growth for Earth and Mars](https://doi.org/10.1016/j.epsl.2008.03.062)*, Earth and Planetary Science Letters, 271, 181-191, 2008. [SciX](https://scixplorer.org/abs/2008E%26PSL.271..181E/abstract).
[^cite-hamano2013]: K. Hamano, Y. Abe, H. Genda, *[Emergence of two types of terrestrial planet on solidification of magma ocean](https://doi.org/10.1038/nature12163)*, Nature, 497, 607-610, 2013. [SciX](https://scixplorer.org/abs/2013Natur.497..607H/abstract).
[^cite-schaefer2016]: L. Schaefer, R. D. Wordsworth, Z. Berta-Thompson, D. Sasselov, *[Predictions of the atmospheric composition of GJ 1132b](https://doi.org/10.3847/0004-637X/829/2/63)*, The Astrophysical Journal, 829, 63, 2016. [SciX](https://scixplorer.org/abs/2016ApJ...829...63S/abstract).
[^cite-solomatov2007]: V. S. Solomatov, *Magma oceans and primordial mantle differentiation*, in Treatise on Geophysics, vol. 9 (Evolution of the Earth), 91-119, 2007. [SciX](https://scixplorer.org/abs/2007evea.book...91S/abstract).
[^cite-solomatovstevenson1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
[^cite-stothers1997]: R. B. Stothers, C. Chin, *[The mixing length in convective stellar envelopes is proportional to distance from the convective boundary](https://doi.org/10.1086/310552)*, The Astrophysical Journal, 478, L103-L106, 1997. [SciX](https://scixplorer.org/abs/1997ApJ...478L.103S/abstract).
[^cite-vitense1953]: E. Vitense, *Die Wasserstoffkonvektionszone der Sonne*, Zeitschrift für Astrophysik, 32, 135-164, 1953. [SciX](https://scixplorer.org/abs/1953ZA.....32..135V/abstract).
