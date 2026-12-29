# The heat flux of a mush

How much heat do eddies carry through a partly molten mantle, and does the latent heat need a flux of its own?

In a mush, melt and crystals are in the same place. An eddy that rises carries both. Its heat flux follows from 1 quantity, the entropy $S$ of melt plus crystals:

$$
F_\mathrm{conv} = -\rho\,T\,\kappa\,\frac{\partial S}{\partial r}.
$$

$S$ already contains the latent heat, so this flux carries it too. No other eddy flux is needed. The mixing flux of Bower et al. (2018)[^cite-bower2018], their Eq. 9, adds the latent heat a second time. So the latent heat counts 2 times when both fluxes are on, in full only if both have the same eddy diffusivity. The setting `energy.mixing` switches the mixing flux on or off.

## Symbols

- $S$ is the entropy of melt plus crystals (J kg$^{-1}$ K$^{-1}$), $S_\mathrm{sol}$ that of the solid at the solidus and $S_\mathrm{liq}$ that of the melt at the liquidus. $\Delta S = S_\mathrm{liq} - S_\mathrm{sol}$ is the entropy of melting.
- $\phi$ is the melt mass fraction, 0 for solid rock and 1 for clear melt.
- $r$ is the radius (m). A prime is a derivative along $r$: $S' = \partial S/\partial r$.
- $T$ is the temperature (K) and $\rho$ the density (kg m$^{-3}$).
- $\kappa$ is the eddy diffusivity (m$^2$ s$^{-1}$): the mean of the speed of a parcel times the distance that it has moved.
- $A = \phi\,S_\mathrm{liq}' + (1 - \phi)\,S_\mathrm{sol}'$ is the change of the entropy along $r$ at a constant melt fraction. It is negative where the solidus and liquidus entropies fall upward.

## The heat that an eddy carries

A parcel starts at one level and arrives at another one, a distance $\xi$ higher. It exchanges no heat and has no friction on the way, so it keeps its entropy. At the new level its entropy differs from that of its surroundings by $\delta S = -\xi\,S'$.

The heat flux through a level is the enthalpy that the parcels bring. All parcels at one level have the same pressure. There a small change of the enthalpy $h$ is

$$
\delta h = T\,\delta S + \mu\,\delta\phi,
$$

where $\mu$ (J kg$^{-1}$) is the change of the enthalpy with the melt fraction at a constant entropy. Where melt and crystals are in equilibrium, $\mu = 0$. So $\delta h = T\,\delta S$, and the mean over all parcels gives $F_\mathrm{conv} = -\rho\,T\,\kappa\,S'$. This is Eq. 3 of Bower et al. (2018).

To first order in $\xi$, it does not matter how much the crystals melt during the rise. A parcel whose crystals do not melt also keeps its entropy, and $\mu = 0$ still holds for its surroundings. The 2 cases differ by a term in $\xi^2$. For equal masses that change places over the same distance, this term is equal in both parcels, so it cancels.

## Where the latent heat is

The lever rule gives $S = S_\mathrm{sol} + \phi\,\Delta S$. Its derivative along $r$ is $S' = A + \Delta S\,\phi'$. Put into the flux, this gives

$$
F_\mathrm{conv} = -\rho\,\kappa\,T\,\Delta S\,\left[\phi' - \phi'_\mathrm{is}\right],
\qquad \phi'_\mathrm{is} = -\frac{A}{\Delta S}.
$$

$T\,\Delta S$ is the latent heat (J kg$^{-1}$; in Aragog it contains some sensible heat too, see [Limits](#limits)). It is in the flux once. $\phi'_\mathrm{is}$ is the gradient of the melt fraction along an isentrope, a profile with 1 entropy.

So the part $\phi'_\mathrm{is}$ of the gradient, which belongs to the isentrope, moves no heat. The rest, $\phi' - \phi'_\mathrm{is}$, carries the whole flux. Where $A = 0$, $\phi'_\mathrm{is}$ is 0 and the rest is the whole gradient. Where $A < 0$, the melt fraction rises upward along an isentrope, because the pressure falls. A parcel that rises there melts by just that amount, and arrives with the melt fraction of its surroundings.

**Example.** Take the column of the [Validation page](../Validation/mush_heat_flux.md), with an entropy of 3500 J kg$^{-1}$ K$^{-1}$ at all depths. At 51 GPa it has $\phi = 0.24$, $T = 3900$ K, $\rho = 4320$ kg m$^{-3}$, $\Delta S = 1560$ J kg$^{-1}$ K$^{-1}$ and $A = -1.07 \times 10^{-4}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$. The melt fraction there rises upward, with a local gradient of 0.07 per 1000 km, and the heat flux is 0. For a flux of $10^6$ W m$^{-2}$ at $\kappa = 10^6$ m$^2$ s$^{-1}$, a gradient of $S' = -5.9 \times 10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ is enough.

## What the mixing flux adds

What changes when the mixing flux is added to the convective flux?

Take both fluxes with the same $\kappa$ and the same $T$. Eq. 9 of Bower et al. (2018) is a second flux of the same eddies, $F_\mathrm{mix} = -\rho\,\kappa\,T\,\Delta S\,\phi'$. The sum of both is

$$
F_\mathrm{conv} + F_\mathrm{mix} = -\rho\,\kappa\,T\,(2\,S' - A).
$$

The term $T\,\Delta S\,\phi'$ is in this sum 2 times. For $\kappa > 0$ the sum is 0 at $S' = A/2$. Where $A < 0$, this has 4 effects:

- **The mush becomes too steep.** A convecting mush settles close to $S' = A/2$, also when it carries very little heat. In the example, $A/2$ is 900 times the gradient that carries $10^6$ W m$^{-2}$.
- **A closed column unmixes itself.** Between $S' = A/2$ and 0 the heat flows down, from cold to hot, and the entropy of the column falls. The second law of thermodynamics forbids this in a model without power from outside.
- **Small changes grow.** In a mush of low viscosity, the mixing-length $\kappa$ rises as the square root of $-S'$. For $-S'$ below $|A|/6$, a steeper gradient then carries more heat *down*. This is diffusion with a negative sign, and it grows faster on a finer mesh.
- **Heat can flow down along an isentrope.** At $S' = 0$ the sum is $\rho\,\kappa\,T\,A$. With a fixed $\kappa$ of $10^6$ m$^2$ s$^{-1}$, this is $-1.8 \times 10^9$ W m$^{-2}$ in the example. The mixing-length $\kappa$ of the default law is 0 on an isentrope, so there both fluxes are 0.

Aragog differs from this calculation in 2 points:

- **The mixing flux.** It has the chemical eddy diffusivity $\kappa_c$ and the mean of the solidus and liquidus temperatures in place of $T$ ([Chemical mixing of melt fraction](two_phase_flow.md#chemical-mixing-of-melt-fraction)). With $\kappa_c = \kappa$, the zero of the sum moves by a few percent from $A/2$. Otherwise the second count is about $\kappa_c/\kappa$ times the first.
- **The eddy diffusivity.** The default [onset law](mixing_length.md#the-switch-at-zero-entropy-gradient) makes $\kappa$ smaller at a small gradient. In a mush of low viscosity it takes away 29 % at $-S' = 10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$, 7.5 % at $5.9 \times 10^{-8}$, and less than 1 % above $5 \times 10^{-7}$.

## Where the second count comes from

Why did a second flux look necessary?

Abe (1995)[^cite-abe1995] splits the eddy heat flux into 2 parts:

- **Sensible heat.** This part has the heat capacity $C_p$ (J kg$^{-1}$ K$^{-1}$) of the phases, without melting, times the difference between the temperature gradient and the adiabat (Eq. 47).
- **Latent heat.** This part is the melt that the eddies move, times the enthalpy difference of melt and solid (Eq. 56 to 58). For melt and solid of 1 composition and 1 temperature in equilibrium, this difference is $T\,\Delta S$, and the part is $F_\mathrm{mix}$ above.

The adiabat of the first part decides whether the 2 parts add up. Where the phases melt at 1 temperature at each pressure, the entropy of a mush changes as

$$
T\,\mathrm{d}S = C_p\,\mathrm{d}T - \frac{\alpha\,T}{\rho}\,\mathrm{d}P + T\,\Delta S\,\mathrm{d}\phi,
$$

with the thermal expansivity $\alpha$ (K$^{-1}$) and the pressure $P$ (Pa). The first 2 terms on the right are the sensible heat. With a melting interval, as in Aragog, the split into these 3 terms does not hold. $\Delta S$ is then the entropy difference between melt at the liquidus and solid at the solidus, which have different temperatures. This $\Delta S$ already contains the heating from the solidus to the liquidus, which $C_p\,\mathrm{d}T$ would count again. For 1 melting temperature, there are 2 choices for the adiabat:

- **Without melting** (Eq. 49). The 2 parts add up to $-\rho\,T\,\kappa\,S'$, the flux of this page.
- **With melting** (Eq. 53 and 54). Abe uses it for a mush. The sensible part is then 0 on an isentrope, so the latent part must be 0 there too. For this it needs $\phi' - \phi'_\mathrm{is}$ in place of $\phi'$. With $\phi'$ alone, a latent flux stays on an isentrope where $\kappa > 0$ and $A \neq 0$. The $\kappa$ of Abe (Eq. 59) is 0 there.

### The entropy gradient in the heat flux

Bower et al. (2018) write the first part as $-\rho\,T\,\kappa\,S'$ and keep the second part. In a single phase, $-\rho\,T\,\kappa\,S'$ is the sensible part. In a mush it is not: $S$ contains the latent heat, and the sensible heat does not. So the sum has the latent heat 2 times.

The [derivation notes of SPIDER](https://github.com/djbower/spider/tree/7324dc2e700f02aa7508a119bf41fdb84eacf29a/notes) show the same step in detail. They call $J_q$ the sensible heat flux and write it with the heat capacity $c_p$ and the adiabat of the mush. In their mush, $c_p = T_\mathrm{fus}\,\Delta S/(T_\mathrm{liq} - T_\mathrm{sol})$, the latent heat divided by the melting interval, with $T_\mathrm{fus}$ the temperature halfway between solidus and liquidus. Their adiabat contains the heat of fusion too. Take $T$ in place of $T_\mathrm{fus}$ and the exact isentrope of the mush. The eddy part of $J_q$, without conduction, is then $-\rho\,\kappa\,T\,\Delta S\,[\phi' - \phi'_\mathrm{is}]$, so it carries the latent heat and the sensible heat together. The notes compute the adiabat from the temperature and the entropy halfway between solidus and liquidus. This gives the same flux at $\phi = 1/2$, or where $(T_\mathrm{liq} - T_\mathrm{sol})/\Delta S$ does not change with pressure. Added to the mixing flux, $-\rho\,\kappa\,T\,A$ gives this eddy part.

Zhang & Rogers (2022)[^cite-zhangrogers2022] derive the heat flux from the melt fraction of a parcel against that of its surroundings (Eq. B19 and B27 of [their preprint](https://arxiv.org/abs/2208.06523)). They find $-\rho\,T\,\kappa\,S'$, and they add no second flux.

## Which setting to use

- `mixing = false` gives the law of this page. Use it for a model of a planet.
- `mixing = true` adds Eq. 9 of Bower et al. (2018). Use it to compare with that paper or with a SPIDER run that has the flux on ([Aragog vs SPIDER](spider_comparison.md#mixing-flux)).

In a PROTEUS run, `interior_energetics.trans_mixing` sets this value ([Coupling Aragog to PROTEUS](../How-to/proteus_coupling.md#energy-transport-switches)).

The heat of melt that rises through the crystals, and of crystals that sink, is a different flux. It comes from the motion of one phase against the other, not from eddies that carry both. This setting does not change it ([Gravitational separation of melt](heat_transport.md#gravitational-separation-of-melt)).

## Limits

- **1 eddy diffusivity.** Melt, crystals and heat move with the same eddies.
- **Equilibrium.** In the mean state, melt and crystals are in equilibrium at each depth.
- **1 bulk composition.** A gradient of the bulk composition would add a flux of its own. It is not Eq. 9.
- **Melting interval.** Aragog interpolates between solid at the solidus and melt at the liquidus, 2 states with different temperatures. So $T\,\Delta S$ contains the latent heat and some sensible heat. The flux carries both 1 time.
- **Stable layers.** Where $S' > 0$, eddies need power from outside. The mixing-length $\kappa$ is 0 there ([No eddy flux on a stable face](mixing_length.md#no-eddy-flux-on-a-stable-face)). A fixed $\kappa$ (a negative `eddy_diffusivity_thermal`) still mixes such a layer.

**Where this is checked.** [Heat flux of a mush](../Validation/mush_heat_flux.md) checks the law and shows how the sum of both fluxes fails. The [tutorial](../Tutorials/mush_heat_flux.md) runs a heated column with each setting.

[^cite-abe1995]: Y. Abe, *Basic equations for the evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Scientific Publishing Company, 215-230, 1995.
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal evolution and magnetic history of rocky planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
