# A surface flux that follows the surface temperature

An atmosphere module gives Aragog the heat flux of one surface temperature. How does the heat loss change while Aragog cools the surface away from this temperature? The answer decides if the surface temperature of a coupled run swings in long calls, and how much heat a magma ocean loses.

**Short answer.** By default the flux does not change: Aragog holds it through the whole call. With `surface_flux_slope` and `surface_flux_reference_temperature` the flux follows the surface along a straight line. With the slope of the atmosphere, a long call then ends near its balance, where a held flux passes it. The setting `surface_temperature_step_cap` limits how far the surface moves before the caller asks for a new flux.

This page is about mode 4 of the [surface boundary conditions](surface_bc.md), the mode that PROTEUS uses.

## Why a held flux fails in a long call

The top cell has the heat capacity $C = \rho c_p \Delta r$ per surface area \[J/m²/K\], with $\rho$ its density \[kg/m³\], $c_p$ its heat capacity \[J/kg/K\] and $\Delta r$ its width \[m\]. Let the flux of the atmosphere rise by $\lambda$ \[W/m²/K\] for each kelvin of surface warming. A top cell with no heat supply then approaches its balance temperature with the response time

$$\tau = \frac{C}{\lambda}.$$

For $\Delta r$ = 40 km, $\rho c_p$ = 4 × 10⁶ J/m³/K and $\lambda$ = 100 W/m²/K this is 1.6 × 10⁹ s, about 50 years.

A held flux takes away the same heat in each second of the call. A call of length $\Delta t$ therefore multiplies the distance to balance by $1 - \Delta t / \tau$. After more than 1 response time the surface is on the other side of its balance. After more than 2 the distance grows from call to call, and the surface swings between too hot and too cold.

## The line that the flux follows

Aragog sets the flux through the surface to

$$F_\mathrm{top}(t) = F + s\,\bigl(T_s(t) - T_\mathrm{ref}\bigr).$$

- $F$ is `outer_boundary_value` \[W/m²\], the flux that the atmosphere gave at the surface temperature $T_\mathrm{ref}$.
- $T_\mathrm{ref}$ is `surface_flux_reference_temperature` \[K\], the output `T_magma` for which the atmosphere was solved.
- $s$ is `surface_flux_slope` \[W/m²/K\].
- $T_s(t)$ is the temperature of the [surface node](surface_bc.md#the-surface-node-in-modes-1-and-4), read again at each evaluation of the right-hand side.

Some atmospheres solve a thin layer on top of the melt, and their outer surface is colder than `T_magma`. Both $T_\mathrm{ref}$ and $s$ then belong to the melt below this layer, not to the outer surface.

Take $T_\mathrm{ref}$ from the same surface node, because the node of a top cell that does not convect is [too cold near balance](surface_bc.md#known-limit). The call then starts at $F$. With the true balance temperature as $T_\mathrm{ref}$, the line would push heat into the mantle until the top cell is too warm by the error of the node. For a melt at 2050 K this error is 0.4 K with a cell of 1 km and grows in proportion to the width of the cell.

With a slope above 0 the surface loses less heat as it cools. Take a layer with no heat supply under an atmosphere whose flux is linear in the temperature. With the slope of this atmosphere the layer goes to its balance and not past it. In a mantle, heat from below also changes the surface temperature. The surface can then pass the temperature at which the atmosphere flux is 0, and this is no error of the line.

### How much heat did the mantle lose?

The surface value of `heat_flux` is the flux at the end of the call. The field `step_dE_F_int_J` holds the heat of the call as $E_\mathrm{int}$ \[J\], negative when the mantle loses heat ([energy diagnostics](energy_diagnostics.md)). The mean flux of the call is therefore

$$\bar F = -\frac{E_\mathrm{int}}{4\pi R^2\,\Delta t},$$

with $R$ the outer radius \[m\] and $\Delta t$ the achieved time, `dt_actual` converted from years to seconds. The mean flux is not the flux value $F$. In the constant-properties mode the heat fields are 0, because there is no heat integral.

The heat integral is a sum over the solver steps. With CVODE, `rtol` = 10⁻⁸ and calls of 0.5 to 200 response times its error reaches 0.02 % when the surface falls by 10 K, and 0.6 % for a fall of 0.1 K. The SciPy methods take fewer steps: with Radau the error reaches 0.4 % and 3 %.

## Which slope to give

The slope is the change of the atmosphere flux when only the surface temperature changes. Everything that the atmosphere module holds fixed stays fixed. Aragog does not know the atmosphere, so the caller must give the slope.

Take 1 top cell with no heat supply, a surface at the temperature of this cell, an atmosphere whose flux rises by $\lambda$ per kelvin, and the slope $s = r\lambda$ with $r$ above 0. A call of length $\Delta t$ then multiplies the distance to balance by

$$g = 1 - \frac{1 - e^{-r \Delta t / \tau}}{r}.$$

| Slope | What a long call does |
|---|---|
| $r < 0.5$ | $g$ can fall below -1: the surface swings and the swing grows, as with a held flux |
| $0.5 \le r < 1$ | the surface can pass its balance, but the swing does not grow |
| $r = 1$ | $g = e^{-\Delta t / \tau}$, the exact cooling law, for each length of the call |
| $r > 1$ | no swing, but the mantle loses too little heat: in a long call only $1/r$ of the right amount |

In a column the limits also depend on the surface node and on the conduction. Take a held flux and cells of equal width. Without conduction, and with the surface node on the line through the top 2 cells, the longest stable call is 1.3 response times and not 2, because this node moves 1.5 times as fast as the top cell. Conduction makes the call longer, up to 3.8 for calls of 10 diffusion times of a cell ([check](../Validation/surface.md#a-conducting-column-at-its-longest-stable-step)).

The slope of a black body, $4F/T_s$, is right only where the flux through the surface is the radiation of a black body. A steam atmosphere at its radiation limit has a slope near 0. Take a layer of 1.6 × 10¹¹ J/m²/K at 1490 K that loses 280 W/m². There the black body slope would hold back a quarter of the heat in a call of 4000 years ([check](../Validation/surface.md#the-heat-of-a-long-call)).

## The limit on the change of the surface temperature

The flux of a real atmosphere is a curve and not a line. Take a black body with the line drawn at 2000 K, and let a call last as long as the true cooling needs for a given fall. The line then takes too little heat:

| Fall of the surface | Missing heat |
|---|---|
| 100 K | 0.5 % |
| 300 K | 5 % |
| 400 K | 10 % |

The line of a black body also crosses 0 after a fall by a quarter of $T_\mathrm{ref}$.

With `surface_temperature_step_cap` \[K\] Aragog ends the call when the surface has cooled or warmed by this number. The output `dt_actual` gives the time that the call reached. The caller then asks the atmosphere for a new flux and calls again. With a cap of 100 K, the heat of a black body that falls from 2800 K to 1700 K is right to 0.2 %.

The solver compares the surface with the cap at the end of each of its internal steps, at any melt fraction. It finds the time of the stop to about 2 × 10⁻¹⁴ of the age of the planet, 10 minutes at 1 billion years, and the surface passes the cap by its change in this time. The [melt-fraction cap](phi_step_cap_rationale.md) `phi_step_cap` acts only when a cell starts the call near the melting interval, inside it or below it. Where several caps are set, the nearest ends the call.

## Allowed values of the line and the cap

- `surface_flux_slope` is a finite number of 0 or above, and `surface_flux_reference_temperature` a finite number above 0. Set both or neither. Anything else stops with a `ValueError`. A slope of 0 gives the results of a held flux.
- The line needs mode 4. It is refused with `subgrid_lid`, which has [its own surface flux](surface_lid.md).
- `surface_temperature_step_cap` is a finite number above 0. It is refused on `core_bc = 'gradient'`, whose state holds entropy gradients, and with `subgrid_lid`, where the top node of the mesh is not the surface.
- With this cap, the call raises a `SurfaceChangeError` in 2 cases, and the solver keeps the state of the call start:
    - **The integrator missed the stop.** This cap did not end the call, and the surface has changed by more than 1.001 times the cap. A shorter call can pass.
    - **The age of the planet does not resolve the time of the stop.** This cap, or another one except the EOS floor, ended the call at its start time, or this cap ended it after a change of more than 1.05 times the cap. A shorter call does not pass; only a larger cap helps. A caller must therefore limit how often it tries again.
- With a slope, the flux value `outer_boundary_value` must be finite.
- Each `solve` checks the 3 settings again, because a coupled run changes them between calls.
- On the JAX path the 2 fields of the line go into `BoundaryParams` under the same names. The solver refuses a right-hand side that was built with another flux value, slope or reference temperature than its settings.

**Where this is checked.** [Surface boundary](../Validation/surface.md#a-layer-that-goes-to-balance) compares the line with exact cooling laws for 1 layer and for a column, for the heat of long calls and for a fall of 1100 K. The [tutorial](../Tutorials/surface_temperature.md#6-a-flux-that-follows-the-surface) shows a held flux and the line side by side.
