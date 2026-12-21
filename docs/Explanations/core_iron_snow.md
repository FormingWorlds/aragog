# Falling iron crystals in a core with sulfur

## What this is and why it matters

Where does iron freeze in a liquid core that holds sulfur, and how much heat does that give the mantle?

In a core of pure iron, the melting point rises with pressure faster than the core temperature, so iron freezes first at the centre and the inner core grows outward. Sulfur lowers the melting point. In a core with sulfur, the liquid can reach its melting point first near the core-mantle boundary (CMB). Iron crystals then form in the upper core and fall, as in the iron snow regime of Breuer et al. (2015)[^cite-breuer2015] and Rückriemen et al. (2015)[^cite-ruckriemen2015].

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
- At and below the eutectic temperature, $F_i$ is the eutectic composition. There, iron and FeS crystallise together, which this model does not cover.

## Shells, the inner core and the 3 kinds of shell

Solid iron collects at the centre as the inner core of mass $m_\mathrm{ic}$ \[kg\]. Shell $i$ holds the solid

$$
\chi_i = \min\!\left(\max(m_\mathrm{ic} - Q_i, \, 0), \, \Delta m_i\right),
$$

where $Q_i$ is the mass of all shells below shell $i$. The rest of the shell, $\Delta m_i - \chi_i$, is liquid. Each shell keeps its mass: when liquid leaves a shell, the same mass of liquid or solid takes its place.

Shell $i$ holds the sulfur mass $s_i$ in its liquid, so its composition is $x_i = s_i / (\Delta m_i - \chi_i)$. Each shell is one of 3 kinds:

- solid: all of it is inner core;
- liquid: it holds liquid that is not crystallising;
- zone: it crystallises and holds its liquid at its freezing composition.

## The rules of one cooling step

The model moves $T_\mathrm{cmb}$ down in steps of 0.125 K, from the temperature where the first shell reaches its freezing composition. At each step it applies these rules to all shells until no rule acts:

> Each run of liquid shells mixes to one composition before the shells are checked for cold liquid. Liquid below its F crystallises, the iron falls, and the light element stays in the mixed layer. The layer reaches from the cold shell down to the shell with the highest F before F falls downward (the peak; of 2 shells with the same F, the deeper one), and up to the first shell that holds more sulfur than the F of the peak. It ends at the F of the peak, which the peak holds as a zone. Rain melts in the nearest liquid below or joins the inner core. A cold zone whose F falls outward is the base of a layer with the liquid above it. A liquid shell or a zone mixes with the liquid shell or zone directly below it when that one holds more sulfur, and the upper shell is then liquid. After each change the rules apply again, so a peak that becomes solid gives way to a new peak. At the end of a step, no liquid shell or zone holds more sulfur than the liquid shell or zone directly above it.

Here, a run is a group of adjacent liquid shells, and F is the freezing composition.

### Three more rules

The rule text above comes with 3 more rules:

- Supercooled liquid crystallises at once: no liquid ends a step below its F.
- Each shell keeps its mass.
- The shell on the inner core freezes first. The lowest liquid shell and the run above it mix. While their composition is below the F of that shell, the inner core takes the iron that brings it there. A shell that freezes whole hands its sulfur to the liquid above it. The next shell is then the new lowest shell, with its own F as the limit.

## How the code applies the rules

The code applies the rules in passes (`aragog.core.iron_snow.advance`): the step at the inner core, a sweep from the top, the mixing of each run, and the volume rule, which moves liquid to the shells that have room.

At the end of each step the code checks that each shell keeps its mass, that iron and sulfur close, that no liquid shell or zone is cold or holds more sulfur than the one above it, and that the liquid on a growing inner core holds no more sulfur than the $F$ that stopped the front. A failed check stops the run with an error.

In one case the code keeps a shell liquid where the rule text says zone: a peak at the base of its liquid run, for example on the inner core. Both readings give the same masses and compositions; on the cores of the [full-path case](../Validation/core_iron_snow.md#the-full-path-against-an-independent-program), the code and an independent program that holds the zone agree to $2 \times 10^{-12}$ of the core mass in each shell and to $2 \times 10^{-10}$ in sulfur mass fraction.

## A worked example on 7 shells

Take 7 shells of mass 1, 10, 1, 1, 1, 1 and 1 (any unit). Shell 0 is inner core. Shell 1 is a zone at its F of 0.031. Shells 2 to 6 hold liquid with $x = 0.02$. The freezing compositions of shells 1 to 6 are 0.031, 0.030, 0.031, 0.025, 0.040 and 0.035.

The top shell is cold ($0.02 < 0.035$). Its layer reaches down to the peak, shell 5 with $F = 0.040$, because $F$ falls below it to 0.025. Shells 5 and 6 end at 0.040, and shell 5 holds it as a zone. Their iron melts in the liquid below. That liquid then settles at 0.031, the F of shell 1, because no shell from 1 to 4 has a higher F. The inner core takes the rest of the iron.

The sulfur balance gives the inner core directly. The core holds $0.31 + 5 \times 0.02 = 0.41$ of sulfur. Shells 5 and 6 keep $2 \times 0.040$, and the liquid at 0.031 holds the rest:

$$
m_\mathrm{ic} = 16 - 2 - \frac{0.41 - 2 \times 0.040}{0.031} = \frac{104}{31} \approx 3.3548 .
$$

## The heat that the crystals release

Between 2 steps the shells release the heat

$$
\Delta H = L \, \Delta m_\mathrm{ic} + \beta \, \Delta \sum_i \psi_i s_i ,
$$

where $L$ \[J/kg\] is the latent heat of iron, and $\beta$ is the compositional expansivity of sulfur. The first term is the latent heat of the iron that joins the inner core. The second term is the gravitational energy that the core releases when sulfur rises and iron sinks.

Iron that freezes in a shell and melts again deeper down adds no latent heat: the latent heat counts only the iron that reaches the inner core. This follows the fast-remelting approximation of Davies & Pommier (2018)[^cite-daviespommier2018], after Rückriemen et al. (2015): at each time step, all new solid sinks out of the layer where it forms and melts below it. The secular heat of the cooling core comes on top of $\Delta H$ ([core energy budget](core_bc.md#core-energy-budget)).

## The path of steps and the solver

The steps form a fixed grid in $T_\mathrm{cmb}$ that starts at the first crystals, so the result does not depend on where the solver starts or ends a call. Ten short calls give the same shells as 1 long call. The model stores the released heat at each step. The solver reads it as a smooth table in $T_\mathrm{cmb}$ (a monotone cubic interpolant), so the core heat capacity is the secular capacity plus the slope of that table.

The model keeps the lowest core temperature that a run has reached. Heat is released only below it.

## Bounds and what happens outside them

- **Eutectic.** A liquid shell at its eutectic composition stops the run with an error: iron and FeS would crystallise together.
- **Too little sulfur.** When the lowest liquid shell is above the melting point of pure iron, the inner core cannot grow. If the core then holds too little sulfur for every shell to hold its F, the run stops. The message gives the sulfur held and needed.
- **No end state.** Some columns of shells reach no end state: the passes approach a state but never finish. The code acts after 200 passes for 2 known cases, a zone on the inner core under leaner liquid and a block of zones it can solve directly. Other columns stop after 100,000 passes with the message that the rules reach no end state. In a test set of 1,145 columns of 4 shells with hard patterns of $F$, 109 stop with this message. No such stop occurred in the 4 test cores, in 2,240 steps.
- **Warming.** The model does not melt the crystals or mix the zones when the core warms. A call that starts above the lowest temperature reached gives a warning once per warming and keeps the shells as they are until the core cools below that temperature again.
- **Start below the first crystals.** A run that starts below the first crystals has no shell history and stops with an error.

## Limits

- Only sulfur. Other light elements must be 0, and sulfur does not enter the crystals ($D_S = 0$).
- A constant latent heat.
- No stable layer (`stratification`), and only `capacity_mode = 'profile'` with `profile_source = 'gaussian'`.
- The model refuses the JAX right-hand side (`use_jax_jacobian = true`) and needs the CVODE solver.
- The shells hold the inner core. So the budget raises an error for the inner-core radius, the onset and freeze-out temperatures, the superheat, the nucleation factor, the regime code and the entropy margin of the inner core at the centre, and `CoreModule` refuses the budget.
- The shells assume that convection keeps each run of liquid shells mixed. Where the core conducts more heat than the CMB removes, this is an assumption.

**Where this is checked.** [Falling iron crystals](../Validation/core_iron_snow.md).

[^cite-breuer2015]: D. Breuer, T. Rueckriemen, T. Spohn, *[Iron snow, crystal floats, and inner-core growth: modes of core solidification and implications for dynamos in terrestrial planets and moons](https://doi.org/10.1186/s40645-015-0069-y)*, Progress in Earth and Planetary Science, 2, 39, 2015. [SciX](https://scixplorer.org/abs/2015PEPS....2...39B/abstract).
[^cite-ruckriemen2015]: T. Rückriemen, D. Breuer, T. Spohn, *[The Fe snow regime in Ganymede's core: A deep-seated dynamo below a stable snow zone](https://doi.org/10.1002/2014JE004781)*, Journal of Geophysical Research: Planets, 120, 1095-1118, 2015. [SciX](https://scixplorer.org/abs/2015JGRE..120.1095R/abstract).
[^cite-daviespommier2018]: C. J. Davies, A. Pommier, *[Iron snow in the Martian core?](https://doi.org/10.1016/j.epsl.2017.10.026)*, Earth and Planetary Science Letters, 481, 189-200, 2018. [SciX](https://scixplorer.org/abs/2018E%26PSL.481..189D/abstract).
