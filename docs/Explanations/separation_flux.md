# Settling of crystals and rise of melt

How much heat do sinking crystals and rising melt move between 2 cells of a magma ocean?

In a mush, melt rises and crystals sink. Aragog gives each face between 2 cells the flux that follows from the melt fractions of both cells. The lower cell must hold melt that can rise, and the upper cell must hold crystals that can sink. So a mush below clear melt gets no crystals from above and sends no heat into the clear melt.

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

This is Eq. 9 of Bürger et al. (2012)[^cite-burger2012], who use it for settling tanks. Because $j$ has 1 peak, the smallest or largest value is at $a$, at $b$ or at the peak. Aragog finds the peak of $|j|$ with a search and compares the 2 ends with the peak, where the peak lies between them. The heat flux is $J\,L(P)$, with $L$ the latent heat at the pressure of the face (J kg$^{-1}$).

Four cases show what the rule does when melt is the lighter phase:

- **Mush below clear melt** ($b = 1$): $J = j(1) = 0$. The clear melt has no crystals to give.
- **Solid below mush** ($a = 0$): $J = j(0) = 0$. The solid has no melt to give.
- **Clear melt below mush** ($a = 1$): $J$ is the largest value of $j$ between $b$ and 1. Crystals rain out of the mush into the melt.
- **Locked mush below a mush with more melt**: $J$ is about $j(a)$. The bed cannot take more crystals than the melt that it can press out.

No mass crosses the core-mantle boundary or the surface.

## A worked example

The [tutorial](../Tutorials/separation_flux.md) puts a mush with a melt fraction of 0.8 below one cell and raises the melt fraction of that cell. The heat flux of separation at the face between them is:

| Melt fraction of the upper cell | Heat flux (W m$^{-2}$) |
|---|---|
| 0.6 | $4.9 \times 10^5$ |
| 0.8 | $4.9 \times 10^5$ |
| 0.95 | $1.8 \times 10^5$ |
| 1 | 0 |

A flux that takes 1 melt fraction at the face does not stop. At a clear upper cell the mean of the 2 cells is 0.9, so a flux at this mean still takes crystals out of a melt that has none. The latent heat then warms the clear melt from below. One stored step of a coupled run has a nearly clear top cell over a mush with a melt fraction of 0.47, and takes the flux at the melt fraction of the entropy between the 2 cells. The entropy of the top cell rises by 309 J kg$^{-1}$ K$^{-1}$ in 3,200 yr, although the planet loses heat at the surface. With the rule above, the same cell loses 70.9 J kg$^{-1}$ K$^{-1}$, which agrees with the surface loss alone to 1 part in 1,000 ([Validation](../Validation/separation_flux.md#a-nearly-clear-cell-over-a-mush-loses-only-the-surface-flux)).

## Do crystals sink or stay suspended?

Aragog lets crystals sink. It has no term for turbulence that holds them up.

Solomatov & Stevenson (1993)[^cite-solomatov1993] compare the power that settling crystals release with the heat that convection carries (pp. 5377 and 5388). When the ratio is above 1, crystals settle completely. Below about 0.01 they can stay suspended. This value is uncertain: it rests on 1 suspension experiment and on experiments on the erosion of chemical layers. In between, settling and suspension compete.

For the mush of an Earth-mass planet with crystals of 1 mm radius, a drag viscosity of 100 Pa s and a surface loss of 3,761 W m$^{-2}$, the settling power is 2,304 W m$^{-2}$. The ratio is then 0.61 with their Eq. 8, for deep layers, and 1.05 with their Eq. 7. So this state is close to complete settling and 60 to 100 times above the limit for suspension.

The literature does not agree on the outcome:

- Patočka et al. (2020)[^cite-patocka2020] expect that a magma ocean freezes by fractional crystallisation, so crystals leave the melt.
- Bower et al. (2022)[^cite-bower2022] assume that vigorous convection keeps most crystals in suspension.
- Abe (1995)[^cite-abe1995] adds a flux of crystals in eddies to the settling (Eq. 56 to 59), and calls it an upper bound.

The settling speed grows with the square of the crystal radius `grain_size`. So a smaller `grain_size` gives slower sinking: crystals of 0.1 mm sink 100 times more slowly than crystals of 1 mm in the same mush.

## Limits

- **Accuracy.** The flux is first order in the cell size where the melt fraction is smooth. The mean error of a settling column falls at an order of 0.6 to 0.75, because the exact solution has jumps ([Validation](../Validation/separation_flux.md#a-settling-column-converges-to-its-exact-solution)).
- **1 peak.** At setup the solver checks the law at each face. It stops with a `ValueError` that names the pressure if a second peak, or a peak that the search misses, changes a heat flux by more than $10^{-3}$ W m$^{-2}$, or if a value is not finite. A narrow rheological transition at a high melt fraction can give such a law: with the solid rheology, a transition of width 0.01 at a melt fraction of 0.9 stops the setup and one at 0.4 does not. With the solid rheology and `separation_viscosity = 'mixture'` the law moves with the viscosity of the solid, so the setup checks 13 viscosities and `get_state` checks the output state. With the drag of the mixture `rheological_transition_width` must be at least 0.002, because the check does not resolve less, and the viscosity of the solid must be finite and above 0.
- **Large crystals.** With crystals of 0.1 m a cell can lose its last melt within 1 step of the time integration, and a loose tolerance then accepts a step below the solidus. A test column of 15 cells that cools from the liquidus for 500 yr reached a melt position of $g = -0.57$ (0 at the solidus, 1 at the liquidus) with CVODE at `rtol` $10^{-4}$ and `atol` 0.1 J kg$^{-1}$ K$^{-1}$, and stayed at $g \ge 0$ with $10^{-6}$ and 0.001. For crystals of centimetres or more keep `rtol` at $10^{-6}$ or below and `atol` at 0.01 J kg$^{-1}$ K$^{-1}$ or below.
- **Missing phase.** `get_state` raises a `RuntimeError` if a face takes a phase out of a cell that holds none, or if mass crosses a wall.
- **Entropy.** At a face between 2 mush cells the upper cell can be the warmer one, because the temperature of a mush rises with its melt fraction. Rising melt then moves heat from cold to warm. This comes from the tables and not from the rule, and the solver does not check for it. It cannot happen next to a solid or a clear melt.
- **Continued runs.** A run that continues from a snapshot with another separation flux takes this flux from its first step, so the flux from the mush can change there.
- **SPIDER.** The 2 codes differ at the top of a mush ([Aragog vs SPIDER](spider_comparison.md#separation-flux)).

**Where this is checked.** [Separation flux](../Validation/separation_flux.md).

[^cite-abe1995]: Y. Abe, *Basic equations for evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Sci. Pub. Com., Tokyo, 215-230, 1995.
[^cite-bower2022]: D. J. Bower, K. Hakim, P. A. Sossi, P. Sanan, *[Retention of water in terrestrial magma oceans and carbon-rich early atmospheres](https://doi.org/10.3847/PSJ/ac5fb1)*, The Planetary Science Journal, 3, 93, 2022. [SciX](https://scixplorer.org/abs/2022PSJ.....3...93B/abstract).
[^cite-burger2012]: R. Bürger, S. Diehl, S. Farås, I. Nopens, *[On reliable and unreliable numerical methods for the simulation of secondary settling tanks in wastewater treatment](https://doi.org/10.1016/j.compchemeng.2012.02.016)*, Computers & Chemical Engineering, 41, 93-105, 2012.
[^cite-kynch1952]: G. J. Kynch, *[A theory of sedimentation](https://doi.org/10.1039/TF9524800166)*, Transactions of the Faraday Society, 48, 166-176, 1952.
[^cite-patocka2020]: V. Patočka, E. Calzavarini, N. Tosi, *[Settling of inertial particles in turbulent Rayleigh-Bénard convection](https://doi.org/10.1103/PhysRevFluids.5.114304)*, Physical Review Fluids, 5, 114304, 2020.
[^cite-solomatov1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research: Planets, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
