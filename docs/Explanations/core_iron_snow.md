# Falling iron crystals in a core with sulfur

## What this is and why it matters

Where does iron freeze in a liquid core that holds sulfur, and how much heat does that give the mantle?

Where the melting point of pure iron rises with pressure faster than the core temperature, iron freezes first at the centre and the inner core grows outward. Sulfur lowers the melting point. In a core with sulfur, the liquid can reach its melting point first near the core-mantle boundary (CMB). Iron crystals then form in the upper core and fall, as in the iron snow regime of Breuer et al. (2015)[^cite-breuer2015] and Rückriemen et al. (2015)[^cite-ruckriemen2015].

With `freezing = 'fall'`, Aragog follows such a core shell by shell. Iron freezes wherever the liquid is below its freezing composition, falls, and melts deeper down or joins the inner core. The default, `freezing = 'centre'`, lets iron freeze only at the centre ([core boundary condition modes](core_bc.md#inner-core-growth-and-the-melting-curve)). The [tutorial](../Tutorials/core_iron_snow.md) runs the model on an Earth-like core.

The mode changes 2 results of a run: the size of the inner core, and the heat that the core gives off as it cools.

## The freezing composition of a shell

The core is divided into shells of equal width, from the centre to the CMB. Shell $i$ has the mass $\Delta m_i$ \[kg\], the pressure $P_i$ \[Pa\] and the gravitational potential $\psi_i$ \[J/kg\] at its centre.

The core follows an adiabat that scales with the CMB temperature $T_\mathrm{cmb}$ \[K\]. Shell $i$ has the temperature

$$
T_i = a_i \, T_\mathrm{cmb},
$$

where $a_i$ is the ratio of the adiabatic temperature of the shell to $T_\mathrm{cmb}$.

The freezing composition $F_i$ is the sulfur mass fraction at which the Fe-S liquidus at the shell pressure equals the shell temperature:

$$
T_\mathrm{liq}(P_i, F_i) = T_i .
$$

The liquidus falls with sulfur ([core alloy liquidus](core_alloy_liquidus.md)), so liquid with less sulfur than $F_i$ is below its melting point. We call such liquid cold. It forms iron crystals until it holds $F_i$. The crystals take no sulfur.

$F_i$ has 2 limits:

- At and above the melting point of pure iron, $T_\mathrm{Fe}(P_i)$, the freezing composition is 0: no liquid is cold.
- At and below the eutectic temperature, $F_i$ is the eutectic composition. There, iron and an iron sulfide crystallise together, which this model does not cover.

## Shells, the inner core and the 3 kinds of shell

Solid iron collects at the centre as the inner core of mass $m_\mathrm{ic}$ \[kg\]. Shell $i$ holds the solid

$$
\chi_i = \min\!\left(\max(m_\mathrm{ic} - Q_i, \, 0), \, \Delta m_i\right),
$$

where $Q_i$ is the mass of all shells below shell $i$. The rest of the shell, $\Delta m_i - \chi_i$, is liquid. Each shell keeps its mass: when liquid leaves a shell, the same mass of liquid or solid takes its place.

Shell $i$ holds the sulfur mass $s_i$ in its liquid, so its composition is $x_i = s_i / (\Delta m_i - \chi_i)$. Each shell is one of 3 kinds:

- solid: all of it is inner core;
- liquid: it holds liquid that is not crystallising;
- zone: it crystallises and holds its liquid at its freezing composition. A zone that gains sulfur stays a zone until it holds more than $10^{-6}$ above its $F$, until the shell below it holds more sulfur, or until its $F$ is 0; then it mixes again.

## The rules of one cooling step

The model moves $T_\mathrm{cmb}$ down in steps of 0.125 K, from the temperature where the first shell reaches its freezing composition. At each step it applies these rules to all shells until no rule acts:

In the rule text, a run is a group of adjacent liquid shells, F is the freezing composition, and rain is the iron that falls out of a layer.

> Each run of liquid shells mixes to one composition before the shells are checked for cold liquid. Liquid below its F crystallises, the iron falls, and the light element stays in the mixed layer. The layer reaches from the cold shell down to the shell with the highest F before F falls downward (the peak; of 2 shells with the same F, the deeper one), and up to the first shell that holds more sulfur than the F of the peak. It ends at the F of the peak, which the peak holds as a zone. Rain melts in the nearest liquid below or joins the inner core. A cold zone whose F falls outward is the base of a layer with the liquid above it. A liquid shell or a zone mixes with the liquid shell or zone directly below it when that one holds more sulfur, and the upper shell is then liquid. After each change the rules apply again, so a peak that becomes solid gives way to a new peak. At the end of a step, no liquid shell or zone holds more sulfur than the liquid shell or zone directly above it.

When the peak lies directly on another zone, the code marks it as liquid. In the tested columns, this label changes neither the inner core, nor the sulfur, nor the heat.

### Three more rules

The rule text above comes with 3 more rules:

- Supercooled liquid crystallises at once: no liquid ends a step below its F.
- Each shell keeps its mass.
- The shell on the inner core freezes first. The lowest liquid shell and the run above it mix. While their composition is below the F of that shell, the inner core takes the iron that brings it there. A shell that freezes whole hands its sulfur to the liquid above it. The next shell is then the new lowest shell, with its own F as the limit.

## How the code applies the rules

The code applies the rules in passes (`aragog.core.iron_snow.advance`): the step at the inner core, a sweep from the top, the mixing of each run, and the volume rule, which moves liquid to the shells that have room. The sweep mixes each run of liquid shells before it checks the run for cold liquid. The layer of a cold shell ends below the first shell that holds more sulfur than the $F$ of its peak, so that shell stays outside the layer.

### What the code checks in each step

At the start of each step the code checks that the liquid, the sulfur, the inner core and the potential hold only finite values. At the end of each step it checks them again, and that each shell keeps its mass, that iron and sulfur close, that no liquid shell or zone is cold or holds more sulfur than the one above it, that the shell on the inner core is not a zone, and that the liquid on a growing inner core holds no more sulfur than the $F$ that stopped the front. A failed check stops the run with a `ShellStateError`. The rules assume a column that a step of the model reaches. From other columns, such as liquid under a leaner zone or a zone above its $F$, a step can stop with the check of the front. It can also end without a stop in a state that passes every check but differs from the end state of the same column with its runs of liquid mixed first, because the sweep can let a zone use a shell of a run of liquid before that run mixes.

The shell on the inner core is the front shell whatever its label: a zone there takes part in the step at the inner core as liquid, so its label never changes the result, and the code ends each step with that shell liquid. For a zone above it, the label is part of the state: a zone and a liquid shell with the same composition can end a step differently.

## A worked example on 7 shells

Take 7 shells of mass 1, 10, 1, 1, 1, 1 and 1 (any unit). Shell 0 is inner core. Shell 1 is a zone at its F of 0.031. Shells 2 to 6 hold liquid with $x = 0.02$. The freezing compositions of shells 1 to 6 are 0.031, 0.030, 0.031, 0.025, 0.040 and 0.035.

The front step acts first. Shell 1 is the front shell, so it acts as liquid: the liquid of shells 1 to 6 mixes to $0.41 / 15 \approx 0.027$, below the F of shell 1, and iron freezes onto the inner core until the liquid holds 0.031, which takes the inner core from 1 to $1 + 15 - 0.41 / 0.031 \approx 2.774$. The top shell is then cold ($0.031 < 0.035$). Its layer reaches down to the peak, shell 5 with $F = 0.040$, because $F$ falls below it to 0.025. Shells 5 and 6 end at 0.040, and shell 5 holds it as a zone. Their iron melts in the liquid below, which again lies below 0.031, so the front step acts again in the next passes. The liquid settles at 0.031, the F of shell 1, because no shell from 1 to 4 has a higher F. The inner core takes the rest of the iron.

The sulfur balance gives the inner core directly. The core holds $0.31 + 5 \times 0.02 = 0.41$ of sulfur. Shells 5 and 6 keep $2 \times 0.040$, and the liquid at 0.031 holds the rest:

$$
m_\mathrm{ic} = 16 - 2 - \frac{0.41 - 2 \times 0.040}{0.031} = \frac{104}{31} \approx 3.3548 .
$$

## The heat that the crystals release

How can falling crystals release heat before the inner core grows? Crystals release latent heat when they form and take it back when they melt deeper down, while sulfur that rises as iron sinks releases gravitational energy. Between 2 steps the shells release the heat

$$
\Delta H = L \, \Delta m_\mathrm{ic} + \beta \, \Delta \sum_i \psi_i s_i ,
$$

where $L$ \[J/kg\] is the latent heat of iron, and $\beta$ is the compositional expansivity of sulfur. The first term is the latent heat of the iron that joins the inner core. The second term is the gravitational energy that the core releases when sulfur rises and iron sinks.

All new solid sinks out of the layer where it forms within the step and melts below it, as in the fast-remelting approximation of Davies & Pommier (2018)[^cite-daviespommier2018], after Rückriemen et al. (2015). In this model, solid that reaches the inner core joins it. With a constant latent heat, iron that freezes in a shell and melts again deeper down then adds no net latent heat: the latent heat counts only the iron that reaches the inner core. The secular heat of the cooling core comes on top of $\Delta H$ ([core energy budget](core_bc.md#core-energy-budget)).

## The path of steps and the solver

The steps form a fixed grid in $T_\mathrm{cmb}$ that starts at the first crystals, so the steps do not depend on where the solver starts or ends a call: 10 short calls build the same steps as 1 long call. The model stores the released heat $H$ at each step. The solver reads it as a smooth table (a monotone cubic interpolant) in the cooling $u = T_\mathrm{first} - T_\mathrm{cmb}$, where $T_\mathrm{first}$ is the temperature of the first crystals. The core heat capacity is the secular capacity plus $\mathrm{d}H/\mathrm{d}u = -\mathrm{d}H/\mathrm{d}T_\mathrm{cmb}$ below the lowest temperature reached, and the secular capacity alone above it.

The rules freeze a shell at the $F$ of its centre, so their inner core grows in steps of 1 shell. A run uses a smooth surface instead: it lies between the shell centres, where the liquid on it is on its liquidus, as in Labrosse (2015)[^cite-labrosse2015] Eqs. 12 to 14. It is at most half a shell width from the surface of the rules. Where zones lie on the inner core, their sulfur sets its size without steps, and the run uses the inner core of the rules. The heat $H$ belongs to the inner core that the run uses.

After each call the solver compares the heat that the core lost with the heat that flowed out of it. A difference above 0.1 % of the heat flows stops the run with a `CoreHeatError`.

The table of a call ends 1 step before its last step. Below the last step it gives the values of that step and does not extrapolate. When the solver tries a state below the last step, the right-hand side returns a recoverable failure and CVODE retries a shorter step, so the heat of every accepted step comes from the table. Only the root function, which finds the end of the table, reads the values below the last step. The code also checks the states that a call returns: one below the last step stops the run with an error.

The table reaches 50 K below the lowest core temperature, so a step ahead of the core can reach the eutectic, run short of sulfur or pass the density bound (see below). The table then ends 2 steps above that step, and the run stops when the core reaches that end; with fewer than 3 valid steps, it stops at once. A step with no end state stops the run at once.

## When the core warms

What happens to the crystals when the core heats up again? The solid inner core stays until pure iron melts at its surface. Then it shrinks from the surface, and it takes back the latent heat that it released.

Iron at radius $r$ melts when the core temperature reaches

$$
T^*(r) = \frac{T_\mathrm{Fe}(P(r))}{a(r)},
$$

where $a(r)$ is the ratio of the adiabatic temperature at $r$ to $T_\mathrm{cmb}$. The inner core at $T_\mathrm{cmb}$ is the iron with $T^*(r) > T_\mathrm{cmb}$, but never more than at the lowest temperature reached. Sulfur lowers the temperature at which the inner core freezes, not the one at which its pure iron melts. So a core with sulfur must warm by a finite interval before its inner core melts. For the core with 2 wt% S of the [tutorial](../Tutorials/core_iron_snow.md#4-the-same-core-when-it-warms), cooled 100 K below its first crystals, this interval is 702 K.

The melt is pure iron. It is denser than the liquid with sulfur above it, so it stays at the bottom and no shell changes its sulfur. The core takes the latent heat $L \, \Delta m_\mathrm{ic}$ and no gravitational energy. Above the lowest temperature reached, the inner core and the heat are functions of $T_\mathrm{cmb}$ alone: a core that cools again freezes on the same curve. A full cycle leaves the gravitational energy of the layered sulfur as the only net heat.

## Bounds and what happens outside them

- **Eutectic.** The budget refuses a bulk sulfur mass fraction at or above the lowest eutectic composition of the shells. A liquid shell that reaches its eutectic composition stops the run: iron and an iron sulfide would crystallise together, and the model does not follow complete freezing.
- **Too little sulfur.** When the lowest shell that is not solid is at or above the melting point of pure iron, its $F$ is 0 and the inner core cannot grow. Each shell must then hold at least its $F$ and no more sulfur than the shell above it, which needs at least $\sum_i (\Delta m_i - \chi_i) \max_{j \le i} F_j$, summed from that shell up. With a shortfall above the summed tolerance of the rules, $10^{-13} \sum_k (k + 1)(\Delta m_k - \chi_k)$ with $k = 0$ at that shell, the run stops and gives the sulfur held and needed. A smaller shortfall can stop it with the closure check of sulfur, or after 100,000 passes.
- **Density bound.** The core alloy density law holds for $1 - \beta x \geq 0.8$. A bulk composition below it is refused, and a liquid shell that passes it stops the run.
- **No end state.** The passes can approach a state without reaching it. Every 200 passes the code tries to solve each block of zones over a run of liquid directly; when that gives no state, the passes go on, and a column with no end state stops after 100,000 passes. A check on many columns of 4 shells with hard patterns of $F$ finds such columns, and a test holds one of 3 shells; no core path in the tests stops this way.
- **Warming.** The first call that starts above the lowest temperature reached gives a warning with the temperature at which the inner core starts to melt. In a small core with a large thermal expansivity, $T^*$ can rise outward, so the centre melts first. A call that ends with iron in the inner core more than 5 K above its melting point stops with a `MeltOrderError`.
- **Traces of sulfur.** With 0.01 wt% S, a step of 0.125 K changes $F$ by a tenth of itself. In a core whose $T^*$ is almost flat near the centre, the step can then freeze more iron than the front can hold. The check of the front stops such a run with a `ShellStateError`. A smaller step gives the right inner core.
- **Start below the first crystals.** Such a run has no shell history and stops.

## Limits

- Only sulfur. Other light elements must be 0, and sulfur does not enter the crystals ($D_S = 0$).
- A constant latent heat.
- No stable layer (`stratification`), and only `capacity_mode = 'profile'` with `profile_source = 'gaussian'`.
- The model needs the CVODE solver. Set `use_jax_jacobian = false`: the model refuses the JAX right-hand side where one is available.
- With `w_S = 0` and no other light element, the run uses the `'centre'` model with the alloy melting curve, and the other limits of this list do not apply.
- The shells are built once, from the core structure at the start of the run. A new core structure after the first crystals stops the run.
- The model keeps the state of the shells in memory. After a call that grew crystals, the next call must start at the end of that call or at its start, bit for bit; when both have the same temperature, it starts from the end. A start below the lowest temperature reached stops the run, because it would skip the heat of the crystals between them.
- With sulfur, the shells hold the inner core. So the budget raises an error for the inner-core radius, the onset and freeze-out temperatures, the superheat, the nucleation factor, the regime code and the entropy margin of the inner core at the centre, and `CoreModule` refuses the budget.
- The model leaves out the slow dissolution of solid iron below its melting point and any mixing of the layers while the core is warm.
- The shells assume that convection keeps each run of liquid shells mixed. Where the core conducts more heat than the CMB removes, this is an assumption.

**Where this is checked.** [Falling iron crystals](../Validation/core_iron_snow.md).

[^cite-breuer2015]: D. Breuer, T. Rueckriemen, T. Spohn, *[Iron snow, crystal floats, and inner-core growth: modes of core solidification and implications for dynamos in terrestrial planets and moons](https://doi.org/10.1186/s40645-015-0069-y)*, Progress in Earth and Planetary Science, 2, 39, 2015. [SciX](https://scixplorer.org/abs/2015PEPS....2...39B/abstract).
[^cite-ruckriemen2015]: T. Rückriemen, D. Breuer, T. Spohn, *[The Fe snow regime in Ganymede's core: A deep-seated dynamo below a stable snow zone](https://doi.org/10.1002/2014JE004781)*, Journal of Geophysical Research: Planets, 120, 1095-1118, 2015. [SciX](https://scixplorer.org/abs/2015JGRE..120.1095R/abstract).
[^cite-labrosse2015]: S. Labrosse, *[Thermal evolution of the core with a high thermal conductivity](https://doi.org/10.1016/j.pepi.2015.02.002)*, Physics of the Earth and Planetary Interiors, 247, 36-55, 2015. [SciX](https://scixplorer.org/abs/2015PEPI..247...36L/abstract).
[^cite-daviespommier2018]: C. J. Davies, A. Pommier, *[Iron snow in the Martian core?](https://doi.org/10.1016/j.epsl.2017.10.026)*, Earth and Planetary Science Letters, 481, 189-200, 2018. [SciX](https://scixplorer.org/abs/2018E%26PSL.481..189D/abstract).
