# Surface boundary conditions

How does the entropy solver close the heat flow at the top of the mantle?

**Short answer.** Modes 1 and 4 set the heat flux through the surface, and the surface temperature follows from the top 2 cells. In mode 4 the flux can also [follow the surface temperature within a call](#a-flux-that-follows-the-surface-mode-4). Mode 5 sets the surface temperature, and the flux follows.

The setting `outer_boundary_condition` in `[boundary_conditions]` picks the mode. The entropy solver implements 3 modes: 1, 4 and 5. The parser also accepts mode 2, for which the NumPy path applies no surface condition (the surface face carries the flux of the gradient copied from the cell below) and the JAX path reads `outer_boundary_value` as a flux, so do not use it; mode 3 is refused. Modes 1 and 4 set the heat flux through the surface. Mode 5 sets the temperature at the surface, and the heat flux then follows from the temperature difference between the surface and the top cell. The other surface values (`outer_boundary_value`, `emissivity`, `equilibrium_temperature`, `param_utbl`) are inputs of these modes.

## The three modes

| `outer_boundary_condition` | What it sets | `outer_boundary_value` | Typical use |
|---|---|---|---|
| 1 | Grey-body flux $F = \varepsilon \sigma (T_\mathrm{top}^4 - T_\mathrm{eq}^4)$ from the temperature of the surface node | not used | standalone runs with a simple atmosphere |
| 4 | The surface flux itself | flux \[W/m²\] | PROTEUS coupling: the atmosphere module gives the flux |
| 5 | The surface temperature | temperature \[K\] | benchmarks with a fixed surface temperature, such as stagnant-lid scaling cases |

Here $\varepsilon$ is the emissivity, $\sigma$ the Stefan-Boltzmann constant, $T_\mathrm{top}$ the temperature of the surface node and $T_\mathrm{eq}$ the equilibrium temperature. With `subgrid_lid = true` (mode 1 only), a crust thinner than the top cell sits on the surface and the grey body radiates from the crust surface; see [Surface lid](surface_lid.md). The [UTBL parameterisation](../How-to/utbl-parameterisation.md) only acts in mode 1, and the lid refuses it. PROTEUS uses mode 4 (or mode 1); it does not use mode 5.

## The surface node in modes 1 and 4

Which temperature does Aragog give the surface when it sets the flux and not the temperature?

**Short answer.** The surface gets an entropy from the top 2 cells, and the equation of state turns it into a temperature at the surface pressure. Where the entropy falls towards the surface, Aragog extends the line through the 2 cells. Where it rises, the surface gets the entropy of the top cell. The surface is therefore never above its cell in entropy.

The mantle has $N$ cells, numbered from 0 at the bottom, and the solver keeps the entropy at the cell centres. The surface node is the outermost cell face. Let $S_{N-1}$ be the entropy of the top cell and $S_{N-2}$ that of the cell below it \[J/kg/K\]. The line through the 2 cell centres changes by

$$D = \frac{r}{2}\,(S_{N-1} - S_{N-2})$$

from the top cell centre to the surface. Here $r$ is the width of the top cell divided by the distance between the 2 centres, both in the coordinate of the mesh. This is the radius or, with `mass_coordinates = true`, the [mass coordinate](model.md). The entropy of the surface node is

$$S_s = S_{N-1} + \min(D, 0).$$

With `top_node = "limited"` a falling line is shortened near the lower edge of the entropy table ([Configuration](../How-to/configuration.md)). In no case is the surface node above its cell. With `core_bc = "gradient"` the state holds its own surface gradient, and $D$ is the step of this gradient over the half cell. It starts from the top 3 cells and can keep an offset from the 2-cell line for the whole run, so on this core the surface can also be below a top cell that is above its neighbour. `get_state` stops with a `RuntimeError` if the surface node of a result lies above its cell.

### Why the surface is never above its cell

The entropy rises towards the surface when a stable layer lies below the top cell. When the cells below cool, the line gets steeper, and it would warm the surface by $D\,T / c_p$ although no cell warms ($T$ \[K\] the temperature, $c_p$ \[J/kg/K\] the heat capacity). But a top cell that loses its heat at the surface mixes, so its surface cannot have a higher entropy than the cell. The rule does not read the sign of the surface flux.

In mode 4 the surface node sets `T_magma`, which PROTEUS gives to the atmosphere module; the flux stays the prescribed one. In mode 1 the surface node sets `T_magma` and also the grey-body flux. A live [surface lid](surface_lid.md) changes both the temperature and the flux: on a mush base `T_magma` is a blend with the temperature of the lid base, and under a held surface temperature the lid computes its own heat loss. The stagnant-lid parameters of the [solid rheology](solid_state_convection.md) read the same temperature.

### Known limit

The rule assumes that the top cell mixes. In a cell that only conducts the entropy can rise to the surface, and the surface node is then too cold:

- Close to radiative balance the error is $T\,[1 - \exp(-\alpha g L / c_p)]$, with $\alpha$ \[1/K\] the thermal expansivity, $g$ \[m/s²\] the gravity and $L$ \[m\] the depth of the top cell centre. For $T$ = 1600 K, $L$ = 31.25 km, $g$ = 9.81 m/s² and $c_p$ = 1000 J/kg/K it is 19.5 K at $\alpha$ = 4 × 10⁻⁵ 1/K and 24 K at 5 × 10⁻⁵ 1/K. It halves when the cell is half as thick. It needs a surface flux below $k \alpha g T / c_p$, about 0.003 W/m² for a conductivity $k$ of 4 W/m/K. In mode 1 the grey body turns this error into a flux: a shell in balance takes up heat, 17.8 kW/m² at the start for 1600 K and the first value of $\alpha$, until its surface is back at $T_\mathrm{eq}$. The surface is then right, and the top cell stays too warm by the same 20 K.
- When heat flows into the mantle through the surface, the top cell does not mix either. The error then grows with the flux $F$ \[W/m²\] towards $|F| L / k$, the temperature step of steady conduction through the upper half of the cell. For $F$ = -0.1 W/m² and the same cell this is 780 K. Only thinner top cells reduce it, in proportion to their width. For $10^5$ yr of this flux into a conductive shell, top cells of 1000, 500 and 250 m give a surface that is 11.8, 6.1 and 3.1 K too cold; the line through the 2 cells misses by 2.8, 0.7 and 0.2 K there.

### Other codes

Bower et al. (2018)[^cite-bower2018] (Eqs. 34 and 35) also take the temperature of the top cell, without an extension to the surface. The SPIDER code extends the line for both signs of $D$ ([Comparison with SPIDER](spider_comparison.md#surface-node)).

**Where this is checked.** [Surface boundary](../Validation/surface.md#a-top-cell-of-constant-entropy-over-cooling-cells) follows the surface over cooling cells, [compares it with a coupled run](../Validation/surface.md#a-coupled-run-with-a-stable-layer) and [measures the known limit](../Validation/surface.md#a-conductive-shell-in-radiative-balance). The [tutorial](../Tutorials/surface_temperature.md#5-the-surface-temperature-in-the-flux-mode) shows the rule in 1 run.

## A flux that follows the surface (mode 4)

An atmosphere module gives Aragog the heat flux of one surface temperature. How does the heat loss change while Aragog cools the surface away from this temperature?

**Short answer.** By default it does not change: Aragog holds the flux through the whole call. With `surface_flux_slope` and `surface_flux_reference_temperature` the flux follows the surface along a straight line. A long call then ends near the balance of the atmosphere, where a held flux passes it. The setting `surface_temperature_step_cap` ends a call before the line leaves the true flux by much.

### Why a held flux fails in a long call

The top cell has the heat capacity $C = \rho c_p \Delta r$ per surface area \[J/m²/K\], with $\rho$ its density \[kg/m³\], $c_p$ its heat capacity \[J/kg/K\] and $\Delta r$ its width \[m\]. Let the flux of the atmosphere rise by $\lambda$ \[W/m²/K\] for each kelvin of surface warming. A top cell with no heat supply then approaches its balance temperature with the response time

$$\tau = \frac{C}{\lambda}.$$

For $\Delta r$ = 40 km, $\rho c_p$ = 4 × 10⁶ J/m³/K and $\lambda$ = 100 W/m²/K this is 1.6 × 10⁹ s, about 50 years.

A held flux takes away the same heat in each second of the call. A call of length $\Delta t$ therefore multiplies the distance to balance by $1 - \Delta t / \tau$. After more than 1 response time the surface is on the other side of its balance. After more than 2 the distance grows from call to call, and the surface swings between too hot and too cold.

### The line

Aragog sets the flux through the surface to

$$F_s(t) = F + s\,\bigl(T_s(t) - T_\mathrm{ref}\bigr).$$

Here $F$ is `outer_boundary_value` \[W/m²\], the flux that the atmosphere gave at the surface temperature $T_\mathrm{ref}$ (`surface_flux_reference_temperature`, \[K\]). The slope $s$ is `surface_flux_slope` \[W/m²/K\]. $T_s(t)$ is the temperature of the [surface node](#the-surface-node-in-modes-1-and-4), read again at each evaluation of the right-hand side. The surface loses less heat as it cools, so the call ends by itself near the balance.

The heat integral of the call follows the same flux. The output field `step_dE_F_int_J` holds this heat as $E_\mathrm{int}$ \[J\], negative when the mantle loses heat ([energy diagnostics](energy_diagnostics.md)). The mean flux of the call is therefore

$$\bar F_s = -\frac{E_\mathrm{int}}{4\pi R^2\,\Delta t},$$

with $R$ the outer radius \[m\] and $\Delta t$ the achieved time, `dt_actual` converted from years to seconds. The mean flux is not the flux value $F$.

### Which slope

The slope is the change of the atmosphere flux when only the surface temperature changes, with everything fixed that the atmosphere module holds fixed. The caller must give it, because Aragog does not know the atmosphere. For a call of length $\Delta t$ with the slope $s = r\lambda$ the distance to balance changes by the factor

$$g = 1 - \frac{1 - e^{-r \Delta t / \tau}}{r}.$$

- With the true slope ($r = 1$) the factor is $e^{-\Delta t / \tau}$, the exact cooling law, for each length of the call.
- With less than half of the true slope the factor can fall below -1 in a long call. The surface then swings, as with a held flux.
- With more than the true slope there is no swing, but the mantle loses too little heat: in a long call only $1/r$ of the right amount.

The slope of a black body, $4F/T_s$, is right only where the flux through the surface is the radiation of a black body. A steam atmosphere at its radiation limit has a slope near 0. There the black body slope would hold back a quarter of the heat in a call of 4000 years ([check](../Validation/surface.md#the-heat-of-a-long-call)).

### The limit on the change of the surface temperature

The flux of a real atmosphere is a curve and not a line. For a black body the line gives too little heat: 0.5 % too little when the surface falls from 2000 K by 100 K in 1 call, 5 % for 300 K and 10 % for 400 K. After a fall by a quarter of $T_\mathrm{ref}$ the line crosses 0. With `surface_temperature_step_cap` \[K\] Aragog ends the call at the time where the surface has cooled or warmed by this number, and returns the time that it reached. The caller then asks the atmosphere for a new flux and calls again. With a cap of 100 K the error of the heat of a black body that falls from 2800 K to 1700 K is 0.2 %.

The cap acts in each phase state. The other caps of a call (`phi_step_cap`, `temperature_step_cap` and `entropy_step_cap`) act only when a cell starts the call near the melting interval, inside it or below it. Where several caps are set, the nearest ends the call.

### Limits

- `surface_flux_slope` must be a finite number of 0 or above, and `surface_flux_reference_temperature` a finite number above 0. The 2 are set together. Anything else stops with a `ValueError`. A slope of 0 gives the results of a held flux.
- The line needs mode 4. It is refused with `subgrid_lid`, which has [its own surface flux](surface_lid.md).
- `surface_temperature_step_cap` must be a finite number above 0. It is refused on `core_bc = 'gradient'`, whose state holds entropy gradients.
- The solver compares the surface with the cap at the end of each of its internal steps. A call whose end state passes the cap stops with a `RuntimeError`.
- The heat integral has the accuracy of the solver steps. At `rtol` = 10⁻⁸ and calls of 0.5 to 200 response times its error reaches 0.02 % when the surface falls by 10 K, and 0.6 % for a fall of 0.1 K.
- Each `solve` checks the 3 settings again, because a coupled run changes them between calls.
- On the JAX path the 2 fields of the line go into `BoundaryParams` under the same names. The solver refuses a right-hand side that was built with another flux value, slope or reference temperature than its settings.

**Where this is checked.** [Surface boundary](../Validation/surface.md#a-layer-that-goes-to-balance) compares the line with exact cooling laws for 1 layer and for a column, for the heat of long calls and for a fall of 1100 K. The [tutorial](../Tutorials/surface_temperature.md#6-a-flux-that-follows-the-surface) shows a held flux and the line side by side.

## Prescribed surface temperature (mode 5)

The solver works with the specific entropy $S$ \[J/kg/K\], not with the temperature $T$ \[K\]. Mode 5 must therefore turn a prescribed temperature into an entropy and an entropy gradient at the surface node.

**Short answer.** At setup the solver finds the entropy $S_s$ at which the equation of state (EOS) gives the prescribed temperature $T_s$ at the surface pressure. At every call it gives the surface node this entropy, and it sets the entropy gradient at the node so that the temperature gradient is the difference between $T_s$ and the top cell temperature over half a cell. The conductive flux through the surface is then exactly the half-cell conduction, and the convective flux uses the same gradient. Gravitational separation and chemical mixing carry no flux through the surface.

### The surface entropy

The mantle grid has cell centres (the staggered nodes, where the solver keeps $S$) and cell faces (the basic nodes, where the fluxes are). The surface is the last basic node. Its pressure is $P_s$ \[Pa\]. The solver solves $T(P_s, S_s) = T_s$ for $S_s$:

- with EOS tables, by a root search over the entropy range of the tables on the phase evaluator of the surface node, so that the value includes the property smoothing near the solidus and liquidus (`matprop_smooth_width`). On the test tables a smoothing width of 0.2 moves the root by up to 72 J/kg/K from the unsmoothed table value (at 1130 K, scanned from 330 to 2999 K);
- in the constant-properties mode, from the closed form $S_s = S_\mathrm{ref} + c_p \ln(T_s / T_\mathrm{ref})$, with $T_\mathrm{ref}$ \[K\] and $S_\mathrm{ref}$ \[J/kg/K\] the reference temperature and entropy of that mode (`const_T_ref`, `const_S_ref`).

### The surface gradient

The mantle has $N$ cells, numbered from 0 at the bottom. The centre of the top cell, number $N-1$, has the temperature $T_{N-1}$ \[K\]. It lies half a cell below the surface, at the distance $\Delta r / 2$, with $\Delta r$ \[m\] the width of the top cell. The temperature gradient across this half cell is

$$\left.\frac{\partial T}{\partial r}\right|_s = \frac{T_s - T_{N-1}}{\Delta r / 2}.$$

The solver needs an entropy gradient, not a temperature gradient. The two are related by the thermodynamic identity $(\partial T / \partial S)_P = T / c_p$, where $c_p$ is the heat capacity \[J/kg/K\]:

$$\frac{\partial T}{\partial r} = \frac{T}{c_p}\frac{\partial S}{\partial r} + \left(\frac{\partial T}{\partial P}\right)_S \frac{\partial P}{\partial r}.$$

So the solver sets the entropy gradient at the surface node to

$$\left.\frac{\partial S}{\partial r}\right|_s = \frac{c_p}{T_s}\left\lbrack\left.\frac{\partial T}{\partial r}\right|_s - \left(\frac{\partial T}{\partial P}\right)_S \frac{\partial P}{\partial r}\right\rbrack.$$

The second term is the adiabatic gradient. $T$ and $c_p$ are taken at the surface node, whose temperature is $T_s$. The heat capacity here has the same floor of 100 J/kg/K as the conductive flux, so the identity holds term by term.

### The surface flux

The conductive flux is $F_\mathrm{cond} = -k\,\partial T/\partial r$, with $k$ the thermal conductivity \[W/m/K\]. With the gradient above it becomes

$$F_\mathrm{cond} = k\,\frac{T_{N-1} - T_s}{\Delta r / 2},$$

positive outward when the mantle is warmer than the surface. The convective flux of the mixing-length theory, $\rho T \kappa_h (-\partial S / \partial r)$ with $\rho$ the density \[kg/m³\] and $\kappa_h$ the eddy diffusivity \[m²/s\], uses the same entropy gradient. Mode 5 needs a mixing length of 0 at the surface node, as `mixing_length_profile = 'nearest_boundary'` gives: the convective flux there is then 0, as at a wall where the eddy velocity vanishes. With `'constant'` the mixing length is a fixed share of the mantle depth everywhere (`mixing_length_constant_fraction`, 0.25 by default), and the surface face would carry an eddy flux, driven by the steep half-cell gradient, at a wall where none can pass; a negative `eddy_diffusivity_thermal` does the same, because it sets $\kappa_h$ at every node, the surface node too. Mode 5 refuses both, and an `eddy_diffusivity_thermal` that is NaN or infinite. It accepts `'constant'` with `mixing_length_constant_fraction = 0`, which gives a mixing length of 0 at every node. The floor of the eddy diffusivity (`kappah_floor`) lets molten cells mix below the convective threshold; it does not act at a surface held at its temperature.

### Why the solver does not use an entropy difference

A simpler rule would take the entropy gradient as $(S_s - S_{N-1}) / (\Delta r / 2)$. Entropy is not linear in temperature, so this rule gives the wrong flux. With constant $c_p$ it replaces $T_{N-1} - T_s$ by $T_s \ln(T_{N-1}/T_s)$. For a top cell at 380 K below a surface at 273 K, that is 90.3 K instead of 107 K, a flux 16 % too low.

### The half-cell distance

The solver takes $\Delta r / 2 = \Delta\xi / (2\, \mathrm{d}\xi/\mathrm{d}r)$, where $\Delta\xi$ is the spacing of the top cell in the mesh coordinate $\xi$ and $\mathrm{d}\xi/\mathrm{d}r$ its derivative at the surface. On a mesh that is uniform in radius (`mass_coordinates = false`) this equals the distance from the top cell centre to the surface. On a mass-coordinate mesh the two differ: on a 19-cell Earth mantle the half cell is 91,797 m and the geometric distance 91,376 m, 0.46 % apart. The solver uses the first value on both meshes.

### Limits

- `outer_boundary_value` must be a positive finite number in kelvin. A string, a TOML `true`, NaN, an infinity, zero or a negative value stops the setup with a `ValueError`.
- A temperature outside the range the phase evaluator reaches at the surface pressure stops the setup with a `ValueError` that gives the range and the smoothing width; the solver does not clamp it to the table edge. With smoothing this range can be narrower than the tables: at a width of 0.5 the test tables start at 363 K instead of 320 K.
- With a smoothing width above 0, the smoothed temperature jumps where the melt fraction is 0.5. On the test tables, at the surface pressure of the test mesh (0 Pa), the jump is about 391 K × exp(−1/width): 2.6 K at a width of 0.2 (from 1633.8 to 1636.4 K), 0.5 K at 0.15, 0.02 K at 0.1, 0.006 K at 0.09, 2.4 × 10⁻⁴ K at 0.07, 8 × 10⁻⁷ K at 0.05, and about 2 × 10⁻¹² K, the rounding level, at 0.03. No entropy gives a temperature inside the jump. For such a temperature the setup finds the entropy at the jump and accepts it when the nearer end of the jump lies within 10⁻⁹ of the prescribed temperature: a temperature in the middle of the jump is accepted up to a width of about 0.054, one a quarter of the way in up to about 0.056. Above that width the setup stops with a `ValueError`. A temperature at either end of the jump is accepted at every width.
- These settings stop the setup with a `ValueError`:
    - `param_utbl = true`: the UTBL correction belongs to the grey-body flux.
    - `core_bc = 'gradient'`: the gradient core keeps its own surface gradient.
    - `inner_boundary_condition = 1` with `core_bc = 'energy_balance'` or `'gradient'`: BC 5 excludes this combination even for a constant profile with a zero fraction. BC 5 needs zero mixing length at the surface. The core closure needs mixing at the CMB.
    - `energy.conduction = false`: without conduction the prescribed temperature sets no flux.
    - a mixing length that is not 0 at the surface node, as with `mixing_length_profile = 'constant'` and a fraction other than 0, and an `eddy_diffusivity_thermal` that is negative, NaN or infinite: each puts an eddy flux on the surface face.
- On the JAX path, `BoundaryParams` refuses `param_utbl = true` with type 5. `solve_entropy` and the JAX CVODE factory refuse conduction off, a mixing length that is not 0 at the surface node, an `eddy_diffusivity_thermal` that is negative, NaN or infinite, and an `S_surf` whose temperature at the surface pressure is more than 10⁻⁶ (relative) off `outer_bc_value`. The JAX right-hand sides (`dSdt`, `dSdt_energy_balance`, `dSdt_core_module`) and `step_powers` do not check these. The setup of `EntropySolver` refuses the conduction, mixing-length and eddy settings first. A factory that builds a stale pair of `S_surf` and `outer_bc_value` raises an error, which stops `EntropySolver.solve`.
- A caller can change `outer_boundary_value` between calls; the next call of the NumPy right-hand side, and the next `solve`, invert the surface entropy again.
- The EOS floor (`eos_floor_margin` above 0, see [Solver method tuning](../How-to/solver-method-tuning.md)) watches the top cell in place of the surface node, which mode 5 holds at $S_s$.
- Every call of the NumPy right-hand side checks that the surface node is at $T_s$ to a relative 10⁻⁶ and raises a `RuntimeError` if it is not.
- The JAX right-hand side takes the surface entropy and the half cell as `S_surf` and `surf_dr_half` of `BoundaryParams` with `outer_bc_type = 5`, and applies the same gradient, with the temperature of the surface node at `S_surf` in place of $T_s$. `S_surf` alone sets the surface temperature: the right-hand side does not read `outer_bc_value`, so a new temperature needs a new `S_surf`. `solve_entropy` and the factory refuse a stale `outer_bc_value`; a direct call of the right-hand side does not. `EntropySolver.surface_temperature_bc` gives the surface entropy, the surface temperature (`outer_bc_value`) and the half cell; build `BoundaryParams` again after a change of `outer_boundary_value`. `BoundaryParams` refuses type 5 without a finite `S_surf` and a positive finite `outer_bc_value` and `surf_dr_half`.

**Where this is checked.** [Surface boundary](../Validation/surface.md) compares mode 5 with a steady heated shell, a cooling half space, and a grid-convergence study with convection, notes the comparison on the stored states of the stagnant-lid benchmarks, and the [tutorial](../Tutorials/surface_temperature.md) repeats the half-space case step by step.

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
