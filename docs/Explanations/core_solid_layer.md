# Heat flow through a frozen core

How fast can a core lose heat when its iron is frozen? Liquid iron flows easily, so it brings heat to the core-mantle boundary (CMB) as fast as the mantle takes it. Solid iron moves by slow creep. A cold layer forms at the top of a frozen core, and the heat must pass this layer before it reaches the mantle.

The option `solid_creep` of the [core module](core_bc.md#core_module) adds this layer. In the example of this page the heat flux falls from 33,500 to 425 W m$^{-2}$. The default, `solid_creep = "none"`, leaves the layer out: the mantle then touches iron at the core temperature, frozen or not.

## Two layers in series

The heat passes 2 thin layers at the CMB. The lower one is solid iron, the upper one is the [boundary layer of the mantle](core_bc.md#cmb-heat-flux-law). The iron surface between them has the temperature $T_s$, which is lower than the core temperature $T_\text{cmb}$ and higher than the mantle temperature $T_m$.

Both layers carry the same heat, because the layers store none. This fixes $T_s$:

$$
q_\text{iron}(T_\text{cmb} - T_s) = q_\text{mantle}(T_s),
$$

with the heat fluxes $q$ in W m$^{-2}$. The mantle flux is the flux law of the core module with $T_s$ in the place of $T_\text{cmb}$. The solver finds $T_s$ with a root search at each evaluation of the rates.

## How much heat the iron carries

A cold layer of solid iron is heavier than the hot iron below it, so it sinks when it is thick enough. It then stays at the limit where convection starts. This limit is a fixed value of the Rayleigh number, which compares the drive of the convection with the 2 effects that stop it:

$$
\frac{\alpha \rho g\, x\, d^3}{\kappa\, \eta} = 20 .
$$

Here $x = T_\text{cmb} - T_s$ is the temperature contrast in the iron (K) and $d$ the thickness of the layer (m). The iron has the expansivity $\alpha$ (K$^{-1}$), the density $\rho$ (kg m$^{-3}$), the thermal diffusivity $\kappa$ (m$^2$ s$^{-1}$) and the viscosity $\eta$ (Pa s), and $g$ is the gravity at the CMB (m s$^{-2}$). The value 20 gives the mean temperature of a sphere that is heated from within and has a constant viscosity (Deguen et al. (2013)[^cite-deguen2013], Fig. 11a).

The viscosity of a creeping solid depends on the stress. The weight of the cold layer gives the stress $s = \alpha \rho g\, x\, d$ (Pa), and the iron deforms at the rate $B s^n$ (s$^{-1}$), with $B$ in s$^{-1}$ Pa$^{-n}$. So $\eta = s / (B s^n)$, the Rayleigh number fixes $d$, and the flux $k x / d$ with the conductivity $k$ (W m$^{-1}$ K$^{-1}$) becomes

$$
q_\text{iron} = k \left(\frac{B}{20\, \kappa}\right)^{1/(n+2)} (\alpha \rho g)^{n/(n+2)}\, x^{(2n+2)/(n+2)} .
$$

## The creep laws

| `solid_creep` | Stress exponent $n$ | Rate factor $B$ | Flux grows as |
|---|---|---|---|
| `"none"` | no layer | no layer | the mantle flux alone |
| `"nishihara2023"` | 4 | $A \exp(-15.8\, T_\text{melt} / \bar{T})$ | $x^{5/3}$ at a small contrast |
| `"constant"` | 1 | 1 / `solid_viscosity` | $x^{4/3}$ |

The creep law is that of Nishihara et al. (2023)[^cite-nishihara2023], Eq. 5 and Table 2. They deformed solid iron at 16 to 23 GPa in its hexagonal close-packed form, the form of iron in deep cores. $A$ is $10^{12.50}$ s$^{-1}$ GPa$^{-4}$, which is $10^{-23.50}$ s$^{-1}$ Pa$^{-4}$. $T_\text{melt}$ is the melting point of the core at the CMB pressure and $\bar{T}$ the mean temperature of the layer. The law depends on pressure only through $T_\text{melt}$: under the same stress, iron at the same fraction of its melting point deforms at the same rate.

**A largest flux.** At a very large contrast the cold part of the layer is too stiff to move. More contrast then adds stiff iron and no heat flow. The code keeps the flux at its largest value from there on, as if only the hot part of the layer moves below a cold lid. This is the idea of Solomatov (1995)[^cite-solomatov1995], Eqs. 48 to 50. With a constant viscosity there is no such limit.

**An example.** Take a planet of 8 Earth masses. Its core is at 11,490 K at the CMB, 10 K below the melting point of its iron, and 556 K hotter than the mantle above it. We take a mantle that accepts 33,500 W m$^{-2}$ from a surface at the core temperature, so this is the flux without the layer. With the creep law the iron surface cools to 10,955 K, 21 K above the mantle, and the flux falls to 425 W m$^{-2}$. The layer is 164 m thick and has a viscosity of $6 \times 10^{13}$ Pa s. The [tutorial](../Tutorials/core_solid_layer.md) computes these numbers.

## Where the layer starts and ends

The layer needs iron that is frozen at the CMB. The core freezes from its centre outwards, so this is the case when the whole core is solid: $T_\text{cmb}$ is at or below the melting point at the CMB.

In the example the flux would fall 79 times at once there, which the solver cannot follow. The layer therefore builds up over the 0.01 K above the melting point. The balance becomes

$$
q_\text{iron}(T_\text{cmb} - T_s) = w^{(2n+2)/(n+2)}\, q_\text{mantle}(T_s),
$$

with a weight $w$ that rises smoothly from 0 at the top of these 0.01 K to 1 at the melting point. The heat that leaves the core and enters the mantle is $q_\text{mantle}(T_s)$ at each $w$, except on a jump of the mantle flux (see below). A weight below 1 only makes the iron resist less. The same rule works in the other direction, when a heat source inside the core melts the iron again.

These states have no layer, and the core gets the flux of the mantle law:

- iron that is more than 0.01 K above its melting point at the CMB;
- a mantle that is as hot as the core or hotter. Heat then flows into the core, and the iron at the CMB is warm, not cold.

The mantle flux has small jumps where the mean temperature of its layer passes a phase boundary ([Flux at the phase boundaries](core_bc.md#flux-at-the-phase-boundaries)). When the balance falls on such a jump, $T_s$ stays at the jump. The flux is then $q_\text{iron} / w^{(2n+2)/(n+2)}$, which lies between the 2 mantle fluxes at the jump.

## What the solver does

The layer has no heat capacity and adds no state, so a restart needs no extra data. The core temperature `T_core` stays the temperature below the layer, and `core_T_top` in the output is $T_s$.

A frozen core cools slowly, by less than 1 K in a short call. The energy balance of the call needs this small change with many correct digits. With a law for the solid iron, the solver therefore holds the core temperature to an absolute tolerance of $10^{-10}$ K. Only a repeat of a failed call loosens it, by up to 5 times in PROTEUS. A run with a law can therefore take more solver steps, also while the core is liquid.

Each evaluation checks the balance of the 2 layers to $10^{-8}$ and fails the call when the check does not hold.

## Limits

- **The laboratory is far away.** The creep law was measured at 16 to 23 GPa and below 930 K. A core of 8 Earth masses is at about 1000 GPa and 11,000 K. The step between them rests on the melting point alone. Nishihara et al. (2023) take the same step for the inner core of the Earth.
- **We know no convection run with $n = 4$.** The step from a constant viscosity to creep is tested with runs at $n = 3$ ([validation](../Validation/core_solid_layer.md#runs-with-creep-that-depends-on-the-stress)).
- **Squeezed iron and flowing iron.** The laboratory squeezes the iron, and the code uses its stress and rate as they are. A conversion to shear flow would give 1.58 times more flux at the same contrast. The runs at $n = 3$ support the form in the code. They give their creep law in shear, so the test converts it to squeezed iron first. The code then gives 0.82 to 1.01 of their heat flow. Without this conversion it gives 1.27 to 1.57.
- **The number 20 belongs to a sphere heated from within.** The core here cools at its top, which drives the same cold layer.
- **A core with almost no heat flow.** When the mantle takes about 1000 times less heat than from a liquid core, the heat of a short call can miss the flux by up to $4 \times 10^{-5}$ of this small flow.
- **Refused settings.** The layer needs a conductivity `k_core` and 1 core temperature. A resolved stable layer (`stratification`), an enriched alloy core, a tabulated core (`profile_source = "paleos"`) and the legacy capacity are refused together with a law.

**Where this is checked.** [Heat flow through a frozen core](../Validation/core_solid_layer.md) on the Validation tab.

[^cite-deguen2013]: R. Deguen, T. Alboussière, P. Cardin, *[Thermal convection in Earth's inner core with phase change at its boundary](https://doi.org/10.1093/gji/ggt202)*, Geophysical Journal International, 194, 1310-1334, 2013.
[^cite-nishihara2023]: Y. Nishihara, S. Doi, N. Tsujino, D. Yamazaki, K. N. Matsukage, Y. Tsubokawa, T. Yoshino, A. R. Thomson, Y. Higo, Y. Tange, *[Rheology of Hexagonal Close-Packed (hcp) Iron](https://doi.org/10.1029/2022JB026165)*, Journal of Geophysical Research: Solid Earth, 128, e2022JB026165, 2023.
[^cite-solomatov1995]: V. S. Solomatov, *[Scaling of temperature- and stress-dependent viscosity convection](https://doi.org/10.1063/1.868624)*, Physics of Fluids, 7, 266-274, 1995.
