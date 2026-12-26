# The viscosity of the melt

How easily does molten rock flow, and how does this change from the surface of a planet to its core?

The viscosity of the melt decides how fast crystals sink in a magma ocean, and so where they collect when the mantle freezes. Hot melt is thin and flows easily; a high pressure makes it stiffer.

Aragog offers 2 choices. `melt_viscosity = "constant"`, the default, takes the `viscosity` of [`phase_liquid`](../How-to/configuration.md#phase_liquid-and-phase_solid) everywhere, for example 100 Pa s. `melt_viscosity = "mgsio3"` takes the law below at the temperature and pressure of each node.

## The law

The law is a fit to simulated liquid MgSiO$_3$. It gives the dynamic viscosity $\eta$ \[Pa s\] at the temperature $T$ \[K\] and the pressure $P$ \[GPa\]. Its form is that of Vogel, Fulcher and Tammann, a common choice for silicate melts: the logarithm of the viscosity goes with $1/(T - T_0)$, so the melt stiffens faster and faster as it cools towards $T_0$.

$$
\ln \eta = A(P) + B(P)\,\frac{1000\ \mathrm{K}}{T - T_0},
$$

$$
A(P) = a_0 + a_1 x + a_2 x^2, \qquad
B(P) = b_0 + b_1 x + b_2 x^2 + b_3 \exp\!\left(-\frac{P}{3\ \mathrm{GPa}}\right), \qquad
x = \ln\!\left(1 + \frac{P}{50\ \mathrm{GPa}}\right).
$$

- $T_0$ = 1000 K is the temperature at which the formula has no finite value. It is a number of the fit, not a melting point.
- $A$ is the logarithm of the viscosity of a very hot melt. $B$ says how strongly the viscosity depends on temperature.
- $x$ grows more and more slowly with pressure, so the fit stays smooth up to the core of a large rocky planet.

| Coefficient | $a_0$ | $a_1$ | $a_2$ | $b_0$ | $b_1$ | $b_2$ | $b_3$ |
|---|---|---|---|---|---|---|---|
| Value | -8.1295 | -0.36216 | 0.34437 | 4.05829 | 14.40374 | -2.63263 | 2.35196 |

### Why the viscosity first falls with pressure

The term with $b_3$ acts only in the first few GPa. There the viscosity falls with pressure before it rises: at 2000 K it has a minimum of 0.09 Pa s near 3 GPa. The simulations show the same turn below 3000 K, near 6 GPa at 2200 K. Luo et al. (2021)[^cite-luo2021] explain it with the packing of the SiO$_4$ units, which reaches its limit there. At 3500 K and above the simulated viscosity rises from the surface on. The law still has a shallow minimum there: at 4000 K and below 8 GPa it gives 0.74 to 1.35 times the simulated values.

### Where the numbers come from

The 7 coefficients come from 91 simulated states at 0 to 1160.784 GPa and 2200 to 14,000 K, by Luo et al. (2021)[^cite-luo2021] and Luo & Deng (2025)[^cite-luodeng2025]. The fit is our own. The papers give separate formulas for separate ranges of temperature, which do not join. The formula for 3500 to 5000 K, for example, gives only 0.4 of the measured viscosity at 1 bar and 2000 K.

![Viscosity of liquid MgSiO3 against pressure at 4 temperatures, law and simulated states](../assets/validation/melt_viscosity_fit.svg#only-light){ width="80%" }
![Viscosity of liquid MgSiO3 against pressure at 4 temperatures, law and simulated states](../assets/validation/melt_viscosity_fit_dark.svg#only-dark){ width="80%" }

The lines are the law and the points are simulated states near each temperature. The [Validation page](../Validation/melt_viscosity.md) explains the plot and checks the law against data that the fit did not see.

## An example

How thin is a magma ocean? These values are in Pa s. A dash marks a state far below the melting point.

| Temperature | 0 GPa | 10 GPa | 25 GPa | 60 GPa | 135 GPa |
|---|---|---|---|---|---|
| 2000 K | 0.18 | 0.22 | - | - | - |
| 2500 K | 0.021 | 0.024 | 0.15 | - | - |
| 3000 K | 0.0073 | 0.0079 | 0.031 | 0.27 | - |
| 4000 K | 0.0025 | 0.0026 | 0.0063 | 0.027 | 0.15 |
| 6000 K | 0.0011 | 0.0011 | 0.0018 | 0.0043 | 0.013 |

At the surface and 2000 K the melt flows about as easily as motor oil, and at 3000 K it is 25 times thinner. A constant of 100 Pa s is 560 times too high at 2000 K at the surface, and 7600 times too high at 135 GPa and 6000 K, the base of a very hot mantle of the Earth.

A magma ocean is hotter at depth, so temperature and pressure work against each other. On the way down the viscosity changes far less than along one row of the table.

## Where the viscosity acts

### In partly molten rock

Partly molten rock has a viscosity between that of the solid and that of the melt. Aragog mixes the logarithms of the 2 with a smooth weight that follows the melt fraction ([rheological transition](phase_transitions.md#rheological-transition)). The law replaces the melt side of this mix. The temperature is that of the node, not that of the liquidus. The mix itself and the solid side do not change.

### In the separation of melt and crystals

Crystals sink through melt at a speed that goes with 1 over the drag viscosity ([two-phase flow](two_phase_flow.md#gravitational-separation-of-melt-and-solid)). With `separation_viscosity = "melt"` the drag viscosity is that of the melt, so with the law it is the law. With `"mixture"` it is the mix above. At 100 Pa s crystals sink so slowly that a thick part of the mantle turns into mush. In a thin melt they sink at once and collect at the base. The plot shows a column of rock after 300 yr of cooling, with both viscosities and the drag of the mixture.

![Melt fraction and viscosity against pressure in a cooling column, for 100 Pa s and for the law](../assets/validation/melt_viscosity_column.svg#only-light){ width="100%" }
![Melt fraction and viscosity against pressure in a cooling column, for 100 Pa s and for the law](../assets/validation/melt_viscosity_column_dark.svg#only-dark){ width="100%" }

Each mark is 1 cell, and the base of the mantle is at the bottom. Both columns started as clear melt and lost the same heat. With 100 Pa s (squares) 17 of the 20 cells hold crystals. With the law (circles) the crystals fill the 5 lowest cells, and the rest is clear melt. The [tutorial](../Tutorials/melt_viscosity.md) makes this run.

### Above the core and in clear melt

**The boundary layer above the core.** With `core_bc = "core_module"` the heat flux out of the core passes a thin layer at the base of the mantle, whose thickness goes with the cube root of its viscosity ([CMB heat flux law](core_bc.md#cmb-heat-flux-law)). A thin melt makes this layer thinner, so a core that is hotter than the melt above it cools faster. The effect is weaker where the [critical Rayleigh number](core_bc.md#critical-rayleigh-number-of-the-layer) of the layer itself depends on the viscosity of the mantle.

**The convection of clear melt hardly changes.** The mixing-length law has 2 limits ([heat transport](heat_transport.md#eddy-diffusivity)). Molten rock convects in the inviscid limit, where the speed of an eddy follows from buoyancy alone. The viscosity decides only which limit holds, so 0.01 or 100 Pa s give the same heat flux as long as both lie on the inviscid side.

## Limits

### The range of the law

- **Below 1400 K** the law keeps its value at 1400 K. The formula has no meaning near $T_0$.
- **Between 1400 and 1800 K** the law is an extrapolation without data. The simulations start at 2200 K and the laboratory data of the [Validation page](../Validation/melt_viscosity.md) at 1823 K. A fit with $T_0$ = 800 K matches the simulations as well and differs by a factor of 8 at 1500 K. A mantle this cold is almost solid, so the solid side of the mix decides.
- **Above 1160.784 GPa** the law extrapolates beyond the pressure data. With `mgsio3`, the solver reports the excess pressure in Pa. The law still gives a finite value that falls with temperature, up to 15,000 GPa. In melt below about 8600 K the formula stops rising with pressure at some depth and falls again. The peak lies near 1000 GPa at 2000 K and above 3000 GPa at 4000 K, where rock this cold is solid.
- **Negative pressures** count as 0. A temperature or pressure that is not a number gives a viscosity that is not a number.

### What the law leaves out

- **Only MgSiO$_3$.** Molten peridotite, which is closer to the mantle of the Earth, is thinner. The simulations of Huang et al. (2024)[^cite-huang2024] give 0.07 to 0.27 of the law at 2200 K up to 31 GPa, and 0.28 to 1.4 of it at 3000 to 6000 K up to 160 GPa.
- **No dissolved water.** Ghosh & Karki (2017)[^cite-ghoshkarki2017] find that 10 % of water by mass makes liquid MgSiO$_3$ 3 to 10 times thinner.
- **No crystals.** The law is the viscosity of the melt between the crystals. The rheological transition adds the effect of the crystals.
- **Not with constant properties.** With `const_properties = true` Aragog sets its own viscosity and refuses the law.

### How fast do crystals settle in a thin melt?

The [settling speed](two_phase_flow.md#gravitational-separation-of-melt-and-solid) in Aragog is that of slow, creeping flow around a crystal. This holds as long as the Reynolds number of the crystal, the ratio of inertia to friction in the flow around it, is below about 1. Above that the true speed is lower than the calculated one.

The Stokes formula uses `grain_size` as the grain radius $a$. The Reynolds number is $2a\rho |v|/\eta$, where $v$ is the relative speed and $\rho$ and $\eta$ are the density and viscosity of the mixture. At a given melt fraction the speed scales with $a^2$, so the Reynolds number scales with $a^3$.

At 1 mm, the default radius, the speed from this formula is an upper limit in thin melt. For example, take the SPIDER tables at 25, 60 and 130 GPa, an entropy 99 % of the way from the solidus to the liquidus and a gravity of 10 m s$^{-2}$. With a solid viscosity of $10^{22}$ Pa s and a smoothing width of 0.01, `mgsio3` gives Reynolds numbers of 103 to 231. A constant melt viscosity of 100 Pa s gives values below 0.000002 in all 3 cases.

Solomatov & Stevenson (1993)[^cite-solomatovstevenson1993], for example, use a separate drag law for each range of the Reynolds number. The runs below compare viscosities at the same grain size. They do not test how a different drag law would change the distribution of crystals.

## What it costs

A thin melt makes a run slower, whether the low viscosity comes from the law or from a constant. The reason is the freezing front. In a stiff melt many cells hold mush at the same time, and 1 solver step serves all of them. In a thin melt the crystals leave each cell faster than the front moves. The front is then 1 or 2 cells thick, and the cells get their crystals one after another. The solver must follow each of them with steps of its own.

This table shows the column of the [tutorial](../Tutorials/melt_viscosity.md), 20 cells that cool for 300 yr:

| Viscosity of the melt | Solver steps | Cells with crystals at the end | Temperature at the top |
|---|---|---|---|
| 100 Pa s | 270 | 17 | 3290 K |
| 10 Pa s | 346 | 17 | 3298 K |
| 1 Pa s | 1528 | 15 | 3434 K |
| 0.1 Pa s | 2529 | 10 | 3574 K |
| 0.02 Pa s | 2891 | 9 | 3589 K |
| the law | 2853 | 9 | 3591 K |

In this hot column the law and a constant of 0.02 Pa s give the same number of cells with crystals and a temperature at the top that differs by 2 K. Both need about 11 times as many steps as 100 Pa s. This is why the constant is the default.

The cost depends on the run. Take 2 whole planets that cool under an atmosphere in [PROTEUS](https://proteus-framework.org/PROTEUS/), from 95 to 50 % melt. With 1 Earth mass and 80 mantle levels, the law needs 0.7 times as many steps as 100 Pa s. In a planet close to its star, with 320 mantle levels, it needs 15 times as many.

Use the law when the place where the crystals end up, or the time at which the mantle freezes, matters.

## Try it

The tutorial [The viscosity of a magma ocean](../Tutorials/melt_viscosity.md) evaluates the law and runs a column with and without it. The function is described in the [API reference](../Reference/api/aragog.rheology_melt.md).

**Where this is checked.** The [Validation page of the melt viscosity](../Validation/melt_viscosity.md) compares the law with laboratory data, with the simulations of the fit and with 4 sets of data outside it, and checks its slope, the mix in the mush and the 2 codes.

[^cite-ghoshkarki2017]: D. B. Ghosh, B. B. Karki, *[Transport properties of carbonated silicate melt at high pressure](https://doi.org/10.1126/sciadv.1701840)*, Science Advances, 3, e1701840, 2017. [SciX](https://scixplorer.org/abs/2017SciA....3E1840G/abstract).
[^cite-huang2024]: D. Huang, Y. Li, M. Murakami, *[Low viscosity of peridotite liquid: implications for magma ocean dynamics](https://doi.org/10.1029/2023GL107608)*, Geophysical Research Letters, 51, e2023GL107608, 2024. [SciX](https://scixplorer.org/abs/2024GeoRL..5107608H/abstract).
[^cite-luo2021]: H. Luo, B. B. Karki, D. B. Ghosh, H. Bao, *[Anomalous behavior of viscosity and electrical conductivity of MgSiO$_3$ melt at mantle conditions](https://doi.org/10.1029/2021GL093573)*, Geophysical Research Letters, 48, e2021GL093573, 2021. [SciX](https://scixplorer.org/abs/2021GeoRL..4893573L/abstract).
[^cite-luodeng2025]: H. Luo, J. Deng, *[Thermophysical states of MgSiO$_3$ liquid up to terapascal pressures: implications for magma oceans in super-Earths and sub-Neptunes](https://doi.org/10.1029/2024JE008678)*, Journal of Geophysical Research: Planets, 130, e2024JE008678, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008678L/abstract).
[^cite-solomatovstevenson1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
