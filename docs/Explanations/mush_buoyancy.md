# Buoyancy of partially molten rock

What makes a parcel of partly molten rock rise?

At the same pressure, a parcel with more entropy contains more melt.
Where melt is less dense than the crystals, the parcel occupies more space for the same mass.
Its density falls, so it rises.
The buoyancy coefficient measures this expansion.
Aragog offers two laws for this coefficient, `"mean"` (default) and `"local"`.

## The volume change at fixed pressure

The solidus is where melting starts and the liquidus is where the last crystal melts.
At pressure $P$ (Pa), let the subscripts $\mathrm{s}$ and $\mathrm{l}$ denote the solid and melt on these two boundaries.
The melt mass fraction $\phi$ runs from 0 to 1.
Both specific volume $v$ (m³/kg) and specific entropy $S$ (J/kg/K) vary linearly with $\phi$.

$$
v = \frac{1-\phi}{\rho_\mathrm{s}}+\frac{\phi}{\rho_\mathrm{l}},
\qquad S = S_\mathrm{s} + \phi\,\Delta S,
\qquad \Delta S=S_\mathrm{l}-S_\mathrm{s}.
$$

Here $\rho=1/v$ is density (kg/m³).
The buoyancy coefficient $a$ (kg K/J) measures the fractional increase in volume per unit increase in entropy.
Dividing the two slopes in $\phi$ gives

$$
a=\rho\left(\frac{\partial v}{\partial S}\right)_P
=\frac{\rho}{\Delta S}
\left(\frac{1}{\rho_\mathrm{l}}-\frac{1}{\rho_\mathrm{s}}\right).
$$

This is the coefficient of Zhang & Rogers (2022)[^cite-zhangrogers2022], equations B21, B24 and B27 in [the preprint](https://arxiv.org/abs/2208.06523v1).
Where $a>0$, for a given outward decrease in entropy, the speed of a parcel in viscous flow is proportional to $a$.
In free fall it is proportional to $\sqrt{a}$.

## How the solver uses the coefficient

Set `mush_buoyancy` in [`phase_mixed`](../How-to/configuration.md#phase_mixed).
The solver forms $a=\alpha T/c_\mathrm{flow}$ from thermal expansivity $\alpha$ (1/K), temperature $T$ (K) and a heat capacity $c_\mathrm{flow}$ (J/kg/K).
The table applies to the default heat capacity model, `cp_blend = "latent"`.
Let $\Delta T=T_\mathrm{l}-T_\mathrm{s}$ and $T_\mathrm{fus}=(T_\mathrm{s}+T_\mathrm{l})/2$.

| Law | Expansivity | Heat capacity for flow |
|---|---|---|
| `"mean"` (default) | $(\rho_\mathrm{s}-\rho_\mathrm{l})/(\rho\,\Delta T)$ | $T_\mathrm{fus}\,\Delta S/\Delta T$ |
| `"local"` | $\rho(1/\rho_\mathrm{l}-1/\rho_\mathrm{s})/\Delta T$ | $T\,\Delta S/\Delta T$ |

With `cp_blend = "linear"`, the NumPy solver instead interpolates expansivity and heat capacity linearly in melt fraction between the two phase boundaries.
Only `"mean"` permits this choice.
The compiled JAX evaluator uses the latent heat model even if `cp_blend = "linear"`.
Use `cp_blend = "latent"` for agreement between the two evaluators.

Before the phase blend, the local law gives the volume derivative above.
The local heat capacity for flow is $T(\partial S/\partial T)_P$ because temperature and entropy both vary linearly with melt fraction.
At half melt the two temperatures agree, but the two expansivities can still differ.
Try [the same parcel at three melt fractions](../Tutorials/mush_buoyancy.md).

### Convection, conduction and the lids

Convection depends on both the expansivity and the heat capacity for flow.
In the mixture the solver also uses $a/\rho$ for the adiabatic temperature gradient in pressure (K/Pa).
This assumption affects [conduction](heat_transport.md#conduction) and the entropy gradient at a fixed surface temperature.
An independent temperature table can give a different slope along a line of constant entropy.

The mantle evolves in entropy. At fixed pressure the heat per unit mass is $T\,dS$ for an entropy change $dS$.
The solver retains the mean-temperature approximation for $c_p$ in the latent heat model.
It uses this value in $T/c_p$ on the entropy gradient in conduction, in the quasi-steady division of heat between core and mantle and in the thermal energy diagnostic.
This keeps the change of law specific to buoyancy and the adiabat.
The core boundary layer in `core_module` uses the expansivity of the phases without the phase change term.

The stagnant lid stress and the heat flux into the base of a surface lid both use the expansivity of the cell after the phase blend.
The buoyancy law sets the mixture term in this blend.
Their thermal diffusivity keeps the same $c_p$ as conduction.

### What the choice changes

The two forms give the same melt fraction, heat content and density for a given entropy. The buoyancy coefficient affects how strongly a melt-rich parcel rises and sets the adiabatic part of the conductive flux. Relative to `"mean"`, the `"local"` form is multiplied by $\rho^2 / (\rho_\mathrm{l} \rho_\mathrm{s}) \times T_\mathrm{fus} / T$, where $T_\mathrm{fus}$ is the mean of the solidus and liquidus temperatures. The factor depends on the melt fraction and on the contrast in density and temperature between melt and solid in the tables. In the examples below it is above 1 in nearly solid rock, close to 1 at 50 % melt and below 1 in melt-rich rock. With the tables of the tutorial, at 20 GPa, `"local"` is 41 % larger than `"mean"` at 5 % melt, 2 % smaller at 50 % melt and 26 % smaller at 90 % melt. With the tables of the simulations below, between 1 and 120 GPa, it is 15 to 35 % larger at 5 % melt and 11 to 23 % smaller at 90 % melt.

### Cooling times

These model comparisons illustrate how the effect depends on what limits the heat loss.
The ages refer to the first downward crossing of each global melt fraction.

**Without an atmosphere** the mantle itself limits the heat loss once it is nearly solid, and `"local"` shortens the time to reach low melt fractions.

| Global melt fraction | 1 Earth mass | about 0.7 Earth masses |
|---|---|---|
| 10 % | 0.0 % | 0.0 % |
| 5 % | -1.4 % | -1.8 % |
| 3 % | -5.8 % | -5.5 % |
| 1 % | -4.7 % | -8.4 % |

The numbers are the change in the time to reach the given melt fraction, `"local"` relative to `"mean"`, with a grey surface flux. The largest change at 1 Earth mass is -8.7 %, near 4 % melt, where the melt fraction falls slowly with time.

**With an atmosphere that limits the heat loss** we compare two planets of about 0.7 and 8 Earth masses coupled to a radiative-convective atmosphere.
For each planet we compare the age under `"local"` with the age under `"mean"`.
We assume that the first pair of stored states on opposite sides of each melt fraction contains the first descent through that value.
At 5 % and 2 % melt the interpolated ages differ by less than 0.1 %.
The time differences are smaller than the intervals between stored states.
For each planet at each melt fraction, the stored states give an interval for the percentage change in age.
The lower limit compares the earliest possible age under `"local"` with the latest under `"mean"`.
The upper limit compares the latest under `"local"` with the earliest under `"mean"`.
All 4 intervals include zero and together span -1.2 % to +0.8 %.

At 8.53 % melt the smaller planet illustrates a difference that the stored states can resolve.
Under the same assumption about the first descent, this planet reaches 8.53 % melt between 0.6 % and 2.8 % earlier under `"local"`.
Linear interpolation gives a decrease in age of 2.2 %.

We expect a planet that loses its atmosphere while some melt is left to lie between these cases, because its last melt freezes under a bare surface.

## Limits

- `"local"` requires `cp_blend = "latent"` and `const_properties = false`. The solver rejects other combinations.
- The table gives the mixture terms before [the phase blend](phase_transitions.md#width-of-the-blend-at-the-solidus-and-the-liquidus) and numerical bounds. Near a phase boundary the pure phase contributes too.
- Wherever the mixture contributes, even weakly, the local law requires $\Delta S \ge 10^{-10}$ J/kg/K and $\Delta T \ge 10^{-10}$ K.
  Each density must be at least 1 kg/m³ and the heat capacity for flow at least 100 J/kg/K.
  Below these limits a numerical floor can change the volume derivative.
  At each new mesh the solver checks both ends of the melt interval at every cell and face pressure, even for pure phases.
  For separation inside a cell, NumPy checks the mixture at the interpolated pressure during the step.
  If a mixture property fails the mesh check, the error identifies the law, grid, node and pressure.
  With `strict_range=True`, a phase boundary entropy outside its table raises `RuntimeError` during lookup.
  When the local law rejects a table during reset, the solver retains the previous mesh and tables. Supply valid tables and reset the solver before the next step.
  During a step NumPy raises `ValueError` and the compiled phase evaluator returns non-finite values at the affected nodes.
- The volume derivative can be negative where melt is denser than solid. The mixture term in the adiabat retains this sign. For convection the solver maps a negative expansivity to a small positive value. This numerical bound suppresses the flow driven by buoyancy. The convective heat flux can remain positive and also depends on the lower limit on thermal diffusivity.
- The coefficient governs [convection](heat_transport.md#convection-mixing-length-theory). The relative motion of melt and crystals has a separate [separation law](two_phase_flow.md).

**Where this is checked.** [The derivative of the volume and both flow regimes](../Validation/mush_buoyancy.md).

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal evolution and magnetic history of rocky planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
