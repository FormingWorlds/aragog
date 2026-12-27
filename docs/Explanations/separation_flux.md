# Settling of crystals and rise of melt

How much heat do sinking crystals and rising melt move between 2 cells of a magma ocean?

Aragog gives each face between 2 cells the flux that follows from the melt fractions of both cells. Where the melt is lighter than the crystals, melt rises out of the lower cell and crystals sink out of the upper cell. The lower cell must then hold melt, and the upper cell must hold crystals. So a mush below clear melt gets no crystals from above and sends no heat into the clear melt. Where the melt is denser, the 2 cells change roles.

This page explains the flux between 2 cells. The flux law itself, with the settling speed and the drag, is in [Two-phase flow](two_phase_flow.md#gravitational-separation-of-melt-and-solid).

## The flux law has 1 peak

At the pressure of a face, the mass flux of melt against crystals depends only on the melt fraction $x$. Write it as $j(x)$, in kg m$^{-2}$ s$^{-1}$, positive for melt that rises:

$$
j(x) = \rho(x)\,x\,(1-x)\,v_\mathrm{rel}(x)\,\mathrm{smth}(x).
$$

- $\rho$ is the density of the mush (kg m$^{-3}$).
- $v_\mathrm{rel}$ is the speed of the melt against the crystals (m s$^{-1}$).
- $\mathrm{smth}$ is the weight of the [phase-boundary smoothing](two_phase_flow.md#phase-boundary-smoothing), between 0 and 1.

A solid ($x = 0$) has no melt that can rise, and a clear melt ($x = 1$) has no crystals that can sink. So $j$ is 0 at both ends. In between it has 1 peak: with few crystals little mass moves, and with many crystals the mush locks up. Kynch (1952)[^cite-kynch1952] built the theory of sedimentation on such a law, a flux that depends on the concentration alone.

## The flux between 2 cells

Let $a$ be the melt fraction of the cell below a face and $b$ that of the cell above it, both limited to $[0, 1]$. The flux at the face is

$$
J = \begin{cases}
\min_{a \le x \le b}\, j(x) & a \le b, \\
\max_{b \le x \le a}\, j(x) & a > b.
\end{cases}
$$

This is Eq. 9 of Bürger et al. (2012)[^cite-burger2012], who use it for settling tanks. Because $j$ has 1 peak, the smallest or largest value is at $a$, at $b$ or at the peak. Aragog finds the peak with a search and compares the 2 ends with the peak, where the peak lies between them. The heat flux follows the same rule ([The heat that moves with the melt](#the-heat-that-moves-with-the-melt)).

Four cases show what the rule does when melt is the lighter phase:

- **Mush below clear melt** ($b = 1$): $J = j(1) = 0$. The clear melt has no crystals to give.
- **Solid below mush** ($a = 0$): $J = j(0) = 0$. The solid has no melt to give.
- **Clear melt below mush** ($a = 1$): $J$ is the largest value of $j$ between $b$ and 1. Crystals rain out of the mush into the melt.
- **Locked mush below a mush with more melt**: $J$ is about $j(a)$. The bed cannot take more crystals than the melt that it can press out.

No mass crosses the core-mantle boundary or the surface.

## The heat that moves with the melt

How much heat does 1 kg of melt carry when it rises past the crystals?

It carries the heat that turns crystals into melt. It does not carry the heat that only warms the crystals and the melt.

At the pressure of a face the tables give 3 pairs of values:

- $T_\mathrm{s}$ is the solidus temperature and $D$ the difference between the liquidus and the solidus temperature (K).
- $S_\mathrm{s}$ is the solidus entropy and $A$ the difference between the liquidus and the solidus entropy (J kg$^{-1}$ K$^{-1}$).
- $c_\mathrm{s}$ and $c_\mathrm{l}$ are the heat capacities of crystals at the solidus and of melt at the liquidus (J kg$^{-1}$ K$^{-1}$).

The temperature and the entropy of a mush rise linearly with the melt fraction $x$: $T = T_\mathrm{s} + x\,D$ and $S = S_\mathrm{s} + x\,A$. To raise $x$ by a small step $\mathrm{d}x$ takes the heat $T A\,\mathrm{d}x$ per kg. This step also makes the mush hotter by $D\,\mathrm{d}x$, so a part of the heat only warms the 2 phases. The rest changes the phase, and this is the heat that moving melt carries, in J kg$^{-1}$:

$$
L_\mathrm{m}(x) = T(x)\,A - D\,\left[x\,c_\mathrm{l} + (1-x)\,c_\mathrm{s}\right].
$$

So the heat flux has its own law, $q(x) = j(x)\,L_\mathrm{m}(x)$ in W m$^{-2}$. It is 0 in a solid and in a clear melt, and it has 1 peak in between. The heat flux at a face follows the rule of the mass flux, with $q$ in place of $j$: the smallest value of $q$ between the melt fractions of the 2 cells where the melt fraction rises upward, and the largest value where it falls.

Only this heat flux changes the entropy of a cell, so Aragog takes the rule for $q$ and not for $j$. The 2 peaks lie at slightly different melt fractions, because $L_\mathrm{m}$ changes with $x$. The heat flux over the mass flux is always between the values of $L_\mathrm{m}$ in the 2 cells. For 2 cells with the same $x$ it is $L_\mathrm{m}(x)$.

For the PALEOS tables at 60 GPa, $T_\mathrm{s} = 3862$ K, $D = 957$ K, $A = 1569$, $c_\mathrm{s} = 1391$ and $c_\mathrm{l} = 2328$ J kg$^{-1}$ K$^{-1}$. So $L_\mathrm{m}$ rises from 4.7 MJ kg$^{-1}$ at the solidus to 5.3 MJ kg$^{-1}$ at the liquidus. To melt 1 kg from the solidus to the liquidus takes $L(P) = (T_\mathrm{s} + D/2)\,A = 6.8$ MJ kg$^{-1}$, because this also warms the rock by 957 K.

The setting `separation_heat` selects the heat:

- **`"phase"`**, the default, is $L_\mathrm{m}(x)$.
- **`"interval"`** is $L(P)$ at every melt fraction, as in SPIDER. Use it to compare with SPIDER or to repeat a run that has it.

The [mixing flux](two_phase_flow.md#chemical-mixing-of-melt-fraction) has $L(P)$ with both settings: Aragog takes the temperature in Eq. 9 of Bower et al. (2018)[^cite-bower2018] at the middle of the melting interval. On the faces of a [stored interior](../Validation/separation_flux.md#one-answer-for-the-grid-and-the-start) with clear magma over a mush, $L_\mathrm{m}$ is 22 % to 24 % smaller than $L(P)$.

**Where this is checked.** [Moving melt carries the heat of the phase change](../Validation/separation_flux.md#moving-melt-carries-the-heat-of-the-phase-change).

## What a mush of 1 composition leaves out

- **Freezing on arrival.** The mush of Aragog has 1 composition, so its melt is colder than a clear layer above it. A part of the melt freezes as it enters the layer: 29 % to 48 % for a mush with a melt fraction of 0.3 to 0.9 between 5 and 130 GPa, with the PALEOS tables that the tests store. This is an estimate at constant pressure, for a mush that ends directly at the clear layer. In a rock of 2 components the melt has its own composition and stays liquid.
- **Curvature.** In Aragog the entropy of the mush is linear in $x$. In a simple rock of 2 components the enthalpy is linear instead. For such a rock with a melting interval of 963 K below 4814 K, $L_\mathrm{m}$ is right at $x = 0.5$, 7.2 % too small at 0.3 and 7.2 % too large at 0.7 ([Validation](../Validation/separation_flux.md#melt-in-a-rock-of-2-components-carries-the-same-heat)).
- **Crystal structure.** Between 9 and 11 GPa the crystals of the PALEOS functions for MgSiO$_3$ change from high-pressure clinoenstatite to enstatite inside the melting interval. This takes about 50 to 160 kJ kg$^{-1}$, the enthalpy step of these functions between the solidus and the liquidus. The linear mush has no such step, so $L_\mathrm{m}$ does not contain it.

**Where this is checked.** [Growth of a clear layer](../Validation/separation_flux.md#a-clear-layer-grows-at-the-speed-of-its-heat-balance) and [a rock of 2 components](../Validation/separation_flux.md#melt-in-a-rock-of-2-components-carries-the-same-heat).

## A worked example

The [tutorial](../Tutorials/separation_flux.md) puts a mush with a melt fraction of 0.8 below one cell and raises the melt fraction of that cell. The heat flux of separation at the face between them is:

| Melt fraction of the upper cell | Heat flux (W m$^{-2}$) |
|---|---|
| 0.6 | $4.2 \times 10^5$ |
| 0.8 | $4.2 \times 10^5$ |
| 0.95 | $1.6 \times 10^5$ |
| 1 | 0 |

A flux that takes 1 melt fraction at the face does not stop. When the upper cell has just become clear, the mean of the 2 cells is 0.9, so a flux at this mean still takes crystals out of a melt that has none. The heat of the melt then warms the clear melt from below. One stored step of a coupled run has a nearly clear top cell over a mush with a melt fraction of 0.47, and takes the flux at the melt fraction of the entropy between the 2 cells, with the heat $L(P)$. The entropy of the top cell rises by 309 J kg$^{-1}$ K$^{-1}$ in 3,200 yr, although the planet loses heat at the surface. With the rule above, the same cell loses 71.8 J kg$^{-1}$ K$^{-1}$, which agrees with the surface loss alone to 1 part in 1,000 ([Validation](../Validation/separation_flux.md#a-nearly-clear-cell-over-a-mush-loses-only-the-surface-flux)).

## Do crystals sink or stay suspended?

Aragog lets crystals sink. It has no term for turbulence that holds them up.

Solomatov & Stevenson (1993)[^cite-solomatov1993] compare the power that settling crystals release with the heat that convection carries (pp. 5377 and 5388). When the ratio is above 1, crystals settle completely. Below about 0.01 they can stay suspended. This value is uncertain: it rests on 1 suspension experiment and on experiments on the erosion of chemical layers. In between, settling and suspension compete.

For the mush of an Earth-mass planet with crystals of 1 mm radius, a drag viscosity of 100 Pa s and a surface loss of 3,761 W m$^{-2}$, the settling power is 2,304 W m$^{-2}$. The ratio is then 0.61 with their Eq. 8, for deep layers, and 1.05 with their Eq. 7. So this state is close to complete settling and 60 to 100 times above the limit for suspension.

The literature does not agree on the outcome:

- Patočka et al. (2020)[^cite-patocka2020] expect that a magma ocean freezes by fractional crystallisation, so crystals leave the melt.
- Bower et al. (2022)[^cite-bower2022] assume that vigorous convection keeps most crystals in suspension.
- Abe (1995)[^cite-abe1995] adds a flux of crystals in eddies to the settling (Eq. 56 to 59), and calls it an upper bound.

The settling speed grows with the square of the crystal radius `grain_size`. So a smaller `grain_size` gives slower sinking: crystals of 0.1 mm sink 100 times more slowly than crystals of 1 mm in the same mush.

## Which transitions give 1 peak

With `separation_viscosity = "mixture"` the viscosity of the mush falls from that of the solid to that of the melt as the melt fraction rises through the rheological transition. A lower viscosity means a larger flux. If the viscosity falls fast at a melt fraction where the flux already decreases, the flux rises again and the law has a second peak.

With a fixed viscosity of the solid the setup checks this 1 law. The width of the transition (`rheological_transition_width`) must be finite and at least 0.002, because the check does not resolve a narrower one, and the viscosity of the solid must be finite and above 0.

With the solid rheology the viscosity of the solid changes in each step, so the law changes too. The setup then allows only transitions that give 1 peak for every solid that is not softer than the melt:

| Setting | Allowed with the solid rheology |
|---|---|
| `rheological_transition_melt_fraction` | at most 0.7 |
| `rheological_transition_width` | 0.05 to 0.2 |
| viscosity of the solid | at least that of the melt; checked at setup and in `get_state` |

The limits come from a scan of the law with 4 sets of equation-of-state tables, both forms of `phase_smoothing` and of `separation_buoyancy`, `matprop_smooth_width = 0.01`, and solids up to $10^{40}$ times as viscous as the melt. The next table gives the smallest and the largest ratio of the viscosities of solid and melt at which at least 1 of these laws has a second peak. A dash means that no law has one. The scan takes 5 to 9 pressures per set of tables and the ratio in steps of 12 % up to $10^4$ and of a factor of 3 to 10 above, so a limit in the table is good to about 1 step.

| Centre | width 0.01 | width 0.02 | width 0.05 to 0.2 | width 0.25 | width 0.3 |
|---|---|---|---|---|---|
| 0.2 to 0.5 | - | - | - | - | - |
| 0.6 | - | - | - | - | $10^{30}$ to $10^{32}$ |
| 0.65 | - | - | - | $10^{31}$ to $10^{32}$ | $10^{22}$ to $10^{24}$ |
| 0.7 | 1.3 to 80 | 1.3 | - | $10^{22}$ | $10^{17}$ to $10^{40}$ |
| 0.8 | 1.3 to $10^{40}$ | 1.3 to $10^{40}$ | 1.6 to $10^{37}$ | $3 \times 10^{11}$ to $10^{34}$ | $3 \times 10^{9}$ to $10^{33}$ |
| 0.9 | 1.3 to $10^{40}$ | 1.6 to $10^{40}$ | 2.5 to $10^{40}$ | $3 \times 10^{6}$ to $10^{22}$ | $3 \times 10^{6}$ to $10^{24}$ |

- **On the left** the transition is narrow and its centre lies near or above the peak of the law, which is at a melt fraction of 0.66 to 0.82 for a constant viscosity. The viscosity then falls where the flux already decreases.
- **On the right** the transition is wide or high, so the viscosity has not reached that of the melt at the liquidus. The [smoothing of the properties](phase_transitions.md) next to the liquidus then closes the gap within a melt fraction of about 0.01, and the flux rises again there.

2 cases lie outside these limits, and the setup does not check for them with the solid rheology:

- **Equal densities.** The velocity takes a density contrast below about 1 kg m$^{-3}$ as 1 kg m$^{-3}$. With `phase_smoothing = "cubic_hermite"` and `separation_buoyancy = "mixture"` the law then has a second peak at a contrast of 0.88 to 0.95 kg m$^{-3}$. 2 of the 4 sets of tables have such a layer, at 5.4 GPa and 0.6 to 1.6 MPa thick. The error is at most 1.3 W m$^{-2}$ for a melt of 100 Pa s and crystals of 1 mm, and it grows as the melt viscosity falls.
- **`phi_visc_single` above 0.5.** The single-phase viscosity switches from solid to melt at this melt fraction, 0.5 by default. Close to 1 the switch lies within the smoothing next to the liquidus, and the flux can then be wrong by more than $10^4$ W m$^{-2}$. Keep it at 0.5 or below with the solid rheology and `separation_viscosity = "mixture"`.

## Limits

- **Accuracy.** The flux is first order in the cell size where the melt fraction is smooth. The mean error of a settling column falls at an order of 0.6 to 0.75, because the exact solution has jumps ([Validation](../Validation/separation_flux.md#a-settling-column-converges-to-its-exact-solution)).
- **1 peak.** At setup the solver takes the law of each face at about 1,000 melt fractions. It stops with a `ValueError` that names the pressure if a value is not finite or if one of 2 errors of the mass flux is too large. The check gives both errors in W m$^{-2}$: the error of the mass flux times the largest $L_\mathrm{m}$ at the face. A dip between 2 peaks can be at most $10^{-3}$ W m$^{-2}$. The search can miss the height of the peak by at most $10^{-6}$ of it plus $10^{-3}$ W m$^{-2}$. Both limits hold at the sampled melt fractions, so the check does not see a dip that lies between 2 of them. It leaves out that $L_\mathrm{m}$ changes a little when the search misses the melt fraction of the peak.
- **Tables without heat for the phase change.** $L_\mathrm{m}$ is linear in $x$, so it is positive in the whole mush if it is positive at both ends. The setup stops with a `ValueError` that names the pressure if an end is 0, negative or not finite. The JAX path checks its own tables in the same way.
- **Rheological transition.** With `separation_viscosity = "mixture"` the drag changes with the melt fraction at the rheological transition, which can give the law a second peak ([Which transitions give 1 peak](#which-transitions-give-1-peak)). The setup refuses a transition that it cannot check.
- **Large crystals.** With crystals of 0.1 m a cell can lose its last melt within 1 step of the time integration, and a loose tolerance then accepts a step below the solidus. A test column of 15 cells that cools from the liquidus for 500 yr reached a melt position of $g = -0.57$ (0 at the solidus, 1 at the liquidus) with CVODE at `rtol` $10^{-4}$ and `atol` 0.1 J kg$^{-1}$ K$^{-1}$, and stayed at $g \ge 0$ with $10^{-6}$ and 0.001. For crystals of centimetres or more keep `rtol` at $10^{-6}$ or below and `atol` at 0.01 J kg$^{-1}$ K$^{-1}$ or below.
- **Missing phase.** `get_state` raises a `RuntimeError` if a face takes a phase out of a cell that holds none, or if mass crosses a wall.
- **Entropy.** At a face between 2 mush cells the upper cell can be the warmer one, because the temperature of a mush rises with its melt fraction. Rising melt then moves heat from cold to warm. This comes from the tables and not from the rule, and the solver does not check for it. It cannot happen next to a solid or a clear melt.
- **Continued runs.** A run that continues from a snapshot with another separation flux takes this flux from its first step, so the flux from the mush can change there.
- **SPIDER.** The 2 codes differ at the top of a mush and in the heat of the melt ([Aragog vs SPIDER](spider_comparison.md#separation-flux)).

**Where this is checked.** [Separation flux](../Validation/separation_flux.md).

[^cite-abe1995]: Y. Abe, *Basic equations for evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Sci. Pub. Com., Tokyo, 215-230, 1995.
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-bower2022]: D. J. Bower, K. Hakim, P. A. Sossi, P. Sanan, *[Retention of water in terrestrial magma oceans and carbon-rich early atmospheres](https://doi.org/10.3847/PSJ/ac5fb1)*, The Planetary Science Journal, 3, 93, 2022. [SciX](https://scixplorer.org/abs/2022PSJ.....3...93B/abstract).
[^cite-burger2012]: R. Bürger, S. Diehl, S. Farås, I. Nopens, *[On reliable and unreliable numerical methods for the simulation of secondary settling tanks in wastewater treatment](https://doi.org/10.1016/j.compchemeng.2012.02.016)*, Computers & Chemical Engineering, 41, 93-105, 2012.
[^cite-kynch1952]: G. J. Kynch, *[A theory of sedimentation](https://doi.org/10.1039/TF9524800166)*, Transactions of the Faraday Society, 48, 166-176, 1952.
[^cite-patocka2020]: V. Patočka, E. Calzavarini, N. Tosi, *[Settling of inertial particles in turbulent Rayleigh-Bénard convection](https://doi.org/10.1103/PhysRevFluids.5.114304)*, Physical Review Fluids, 5, 114304, 2020.
[^cite-solomatov1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research: Planets, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
