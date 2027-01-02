# Surface lid

How does Aragog follow a crust that starts much thinner than the top cell of the mesh, its outermost layer, and later grows through several cells? This crust sets how much heat the planet loses, and a coarse mesh alone gets that heat wrong.

**Short answer.** With `subgrid_lid = true`, Aragog carries the crust as a *lid* with 2 extra states: its thickness $\delta$ \[m\] and its energy per area $E_\mathrm{lid}$ \[J/m²\]. The lid follows the textbook solution for a freezing lava layer, so it conducts the right heat from its first metres on. New crust forms at its base from the balance of the heat conducted up and the heat the melt delivers.

**A crust past the top cell.** With `lid_mush_base` the lid stays in the top cell, and the crust can grow past it. The whole crust is then the lid and the solid rock below it, and $\delta$ is the thickness of the lid alone.

## Why the mesh alone cannot do it

A magma ocean need not freeze from its surface. Where the solidus rises faster with pressure than the adiabat, the two meet first at depth as the mantle cools. An insulating atmosphere can keep the surface above its solidus for much of the solidification, and a quench crust on a planet-sized body is then unlikely (Elkins-Tanton (2012)[^cite-elkinstanton2012] section 4.1).

A crust can still form at the surface when the surface loses heat faster than the melt below delivers it, for example under a thin atmosphere. The lid treats that crust; it does not decide where in the mantle freezing starts.

That crust starts metres thick, while the top cell of a 100-node mantle is 29 to 35 km thick. A cell that thick has one temperature: it is either all melt or all solid. While the crust is thin, neither choice is right. As melt, the cell radiates from a hot surface; as solid, it blocks the heat of the whole cell. The heat the planet loses then jumps between two wrong values as the top cell freezes and thaws. A mesh fine enough to resolve a metre-thick crust needs metre-thick cells, which makes the solver steps tiny.

## The two states and the profile

The crust runs from the surface, at temperature $T_s$, down to its base at depth $\delta$, at temperature $T_b$. With EOS tables, $T_b$ follows the solidus above the rheological transition and the rheological lid-base temperature below it, with [a smooth change](#the-base-at-the-melt-temperature) in entropy. With EOS tables and the solid rheology off, $T_b$ stays at the solidus throughout. With `lid_mush_base`, which requires the solid rheology, $T_b$ is the lower of the solidus and the top-cell temperature $T_f$.

Between the surface and the base, the temperature follows one member of a family of profiles. With $z$ the depth below the surface,

$$T(z) = T_s + (T_b - T_s)\, f_s(z / \delta), \qquad f_s(x) = \frac{\operatorname{erf}(\sqrt{s}\, x)}{\operatorname{erf}\sqrt{s}},$$

and $f_s(x) = x$ for $s = 0$ (with the imaginary error function for $s < 0$). The energy $E_\mathrm{lid}$ is the heat content of the crust: the heat content per volume $H(T)$ of the solid, taken from the equation of state at the pressure of the top cell, integrated over the profile. On the grey-body surface the balance below fixes $T_s$ for each shape, and under [a fixed surface temperature](#under-a-fixed-surface-temperature) $T_s$ is the boundary value, so one shape $s$ gives the stored energy.

When $T_b > T_s$, $s > 0$ means that the crust loses more heat at its surface than it conducts in at its base. For this temperature drop and full lid weight, a steady crust has $s = 0$ without internal heating and $s > 0$ with it. The solution for steady growth into a melt that gives no heat has $s > 0$. While the profile still adjusts, a crust can grow or thin with either sign of $s$.

The family contains the exact solution for a crust that freezes over melt, $\delta = 2\lambda\sqrt{\kappa t}$ with $s = \lambda^2$ (Turcotte and Schubert (2014)[^cite-turcotte2014] section 4.18, Eqs. 4.136 and 4.141, pp. 197-198), so a lid that starts on that solution follows it exactly under its conditions. These are constant properties, constant temperatures at the surface and the base, no internal heating and no heat from the melt below. A lid that starts from a straight profile approaches the solution.

## The surface and the base

The solver stores $\delta$ and $E_\mathrm{lid}$. Unless the lid and the open melt [share a surface temperature](#the-surface-balance), the surface and basal conductive fluxes use $\delta_\mathrm{smooth}=\sqrt{\delta^2+(10^{-5}\,\mathrm{m})^2}$. For a grey body, conduction balances radiation at the surface,

$$\varepsilon \sigma \left(T_s^4 - T_\mathrm{eq}^4\right) = k\, (T_b - T_s)\, \frac{f_s'(0)}{\delta_\mathrm{smooth}},$$

with $\varepsilon$ the emissivity, $\sigma$ the Stefan-Boltzmann constant, $T_\mathrm{eq}$ the equilibrium temperature and $k$ the conductivity of the crust. The left side is $F_s$, the heat the planet loses \[W/m²\].

For a lid with its own surface temperature the base conducts $q_b = k (T_b - T_s) f_s'(1) / \delta_\mathrm{smooth}$ upward, and the melt delivers $F_b$. The difference freezes new crust:

$$\left(W(S_f) - W(S_b)\right) \frac{d\delta}{dt} = q_b - F_b, \qquad W(S) = \rho \int_{S_\mathrm{sol}}^{S} T\, dS'.$$

Here $W$ \[J/m³\] is the heat content per volume at the top-cell pressure, counted from the solidus entropy $S_\mathrm{sol}$, and $\rho$ is the density of the top cell: its [mass](energy_equation.md#the-mass-of-a-cell) over its volume. The crust and the melt below it share that mass. It is the measure of the heat content the solver reports.

The entropy equation of the mesh has the capacitance $\rho T$ with the two phases blended near the solidus and the liquidus; there its temperature differs from the table temperature in $W$ by less than 0.1 %. The crust holds heat in the same measure, as a function of its temperature, wherever the temperature rises with entropy. Some tables keep the temperature at the solidus over a band of entropy below $S_\mathrm{sol}$; a crust profile at the solidus temperature then holds the heat of the lower end of that band, not $W(S_\mathrm{sol}) = 0$.

$S_f$ is the entropy of the melt and $S_b$ that of the crust at its base. The left side is the heat released when melt joins the crust, latent heat of the melt fraction included; a melt at the base entropy releases none. The melt delivers $F_b$, the larger of the heat flux into the top cell from below and the flux of a boundary layer at the critical Rayleigh number `lid_ra_crit`, and at least 0. With `energy.convection` off the melt does not convect, so $F_b$ is the flux into the top cell from below, or 0.

### The base at the melt temperature

**Why.** The lid-base temperature of the solid rheology can lie above the temperature of the melt below the crust, for example a fixed `lid_base_temperature` of 1300 K over a top cell at 1200 K. The heat jump $W(S_f)-W(S_b)$ would be negative. The crust would then thin when conduction draws more heat from the base than the melt supplies ($q_b>F_b$) and grow when the melt supplies more ($q_b<F_b$).

**What.** With the tables of the EOS, the solid rheology on and `lid_mush_base` off, the base entropy lies between the solidus and the rheological base, which is capped at the solidus and at the entropy of the top cell. The melt fraction of the top cell sets the weights:

$$S_b = w_\phi\, S_\mathrm{sol} + (1 - w_\phi)\, \min(S_\mathrm{rh}, S_\mathrm{sol}, S_f).$$

$S_\mathrm{rh}$ is the entropy of the rheological lid-base temperature. The melt ramp $w_\phi$ is 0 in a top cell without melt, about 0.5 at `rheological_transition_melt_fraction` when `rheological_transition_width` is small against it (0.498 for 0.4 and 0.15), and close to 1 several widths above it. Without melt, $S_b$ is the minimum alone, and only there can the cap $S_f$ act, because a cell with melt has $S_f > S_\mathrm{sol}$. At the cap the jump is 0, and the balance above has no finite growth rate. The heat jump per mass, $(W(S_f) - W(S_b)) / \rho_b$ with $\rho_b = \rho$ the density at the base, therefore has a floor `LID_DH_MIN` of 10³ J/kg, a numerical help of the solver. At the cap the crust grows at $d\delta/dt = (q_b - F_b) / (\rho_b \times 10^3\ \mathrm{J/kg})$.

**Why it matters.** At the cap the growth rate depends on the floor and not on a latent heat, so the crust thickness and the surface flux there depend on the floor and on the mesh. The [Validation page](../Validation/surface_lid.md) gives the size of that dependence.

### The base at the solidus

**Why.** A top cell on a coarse mesh can freeze whole while the mush below it still moves, and it then blocks the heat of the column: the surface flux falls far below that of a fine mesh. On a fine mesh the eddy-diffusivity floor of the solver carries the heat through the mush to the crust base, while the boundary-layer law for $F_b$ gives a flux many orders of magnitude smaller, because the mush near the solidus is about 10²² Pa s.

**What.** With `lid_mush_base = true` the crust base lies at the solidus, $S_b = S_\mathrm{sol}$, as long as the top cell holds melt. With `lid_base_supply = true` the [supply law](#heat-and-melt-supplied-to-the-crust) gives the heat at this base from conduction, convection and rising melt. With the default `false`, the melt delivers the steady flux of the floor through the fluid part of the top cell,

$$F_K = \frac{\Phi(S_f)}{(h - \delta)/2}, \qquad \Phi(S) = \int_{S_\mathrm{sol}}^{S} \rho\, T\, \kappa_\mathrm{floor}\, f(\phi)\, dS',$$

with $h$ the top-cell width, $\kappa_\mathrm{floor}$ the setting `kappah_floor`, and $f(\phi)$ its weight in the melt fraction, 0 at the solidus. $\Phi$ is the Kirchhoff integral, the exact steady flux times distance for a point value of $S$. The solver holds a cell mean: for $\Phi \propto (S - S_\mathrm{sol})^n$ this gives $F_K$ low by the factor $2 (n/(n+1))^n$, 0.89 at $n = 2$ and at least $2/e = 0.74$. The base takes $F_K$ plus the boundary-layer flux $q_\mathrm{conv}$.

**Why it matters.** $F_K$ scales with $\kappa_\mathrm{floor}$, and the fine mesh it reproduces scales with it too. The lid therefore follows a mesh solution that depends on the floor. This does not test the floor as physics: the floor is a numerical setting in the mush, not a measured transport law. A run with a molten start and the solid rheology without this setting keeps the base of the previous section, so set it for such a run.

#### The last melt of the top cell

How does the default mush base keep the last melt from freezing and melting again from step to step?

This weight applies only when `lid_base_supply = false`.

Near the solidus the jump $W(S_f) - W(S_b)$ vanishes, so a small error in the heat at the base would freeze or melt much rock. A weight $g$ prevents this: it changes which heat reaches the base. It rises smoothly from 0 at $S_\mathrm{sol} + 1$ J/kg/K to 1 at $S_\mathrm{sol} + 6$ J/kg/K. The base flux is

$$F_b = F_\mathrm{in}\frac{A_\mathrm{in}}{A} + g \left(F_K + q_\mathrm{conv} - F_\mathrm{in}\frac{A_\mathrm{in}}{A}\right),$$

with $F_\mathrm{in}$ \[W/m²\] the flux into the top cell from below, and $A_\mathrm{in}$ and $A$ \[m²\] the areas of the lower and upper faces of the cell. At $g = 0$ the base takes exactly the heat that enters the top cell from below and the lid acts with weight 1. The entropy of the cell then holds while the lid grows at its full rate. The cell cools when the growth slows down near the stop or near the solidus, and warms when the lid melts back.

The lid stops growing at 0.8 of the top-cell width, and the rest of the cell then freezes; the [next section](#a-crust-thicker-than-the-top-cell) follows the crust from there.

### Heat and melt supplied to the crust

How fast can the crust grow if hot melt rises to its base?
The crust conducts heat upwards. Part of that heat comes from below and the rest comes from rock that freezes.
With `lid_base_supply = true`, the solver uses the heat and melt available at the base to find the speed of the front.
This law needs `lid_mush_base = true`, `energy.gravitational_separation = true` and `separation_viscosity = "melt"`. The `"mixture"` law needs the solid viscosity after yielding at the interface, which the lid model does not define.

The base stays at the lower of the solidus and the temperature of the top cell.
All fluxes below are positive upwards, in W/m².
The heat flux $F_c$ from conduction and convection sets the weight of the lid.
It replaces the flux based on the diffusivity floor, including the weight in [the last melt of the top cell](#the-last-melt-of-the-top-cell). The floor still mixes unstable, melt-rich rock below the lid. Use `kappah_floor = 1e-6` m²/s with the supply law.
For depth $z$ in m, conductivity $k$ in W/m/K and solidus temperature $T_{\rm sol}$ in K,

$$F_c = k\,dT_{\rm sol}/dz + \min(q_{\rm full}, q_v).$$

The critical Rayleigh number `lid_ra_crit` sets the boundary layer flux $q_{\rm full}$ for the whole temperature drop from the cell to the base.
This flux vanishes at and below the solidus.
With `energy.convection = false`, the convective term in $F_c$ is zero.
With `energy.conduction = false`, the term along the solidus is zero.
Only part of this drop can drive flow when viscosity rises steeply as the rock cools.
The limit $q_v$ uses the viscous temperature scale $T_v$ in K of Davaille & Jaupart (1993)[^cite-davaille1993], equations 19 and 21b.

$$T_v = \frac{1}{\max(-d\ln\eta/dT,10^{-12}\ {\rm K}^{-1})},\qquad
q_v = 0.47 k T_v^{4/3}\left(\frac{\alpha\rho g}{\kappa\eta}\right)^{1/3}.$$

At fixed pressure the derivative of viscosity $\eta$ (Pa s) includes the change in melt fraction with temperature $T$ (K).
Here $\alpha$ is thermal expansivity (1/K), $\rho$ density (kg/m³), $g$ gravity (m/s²) and $\kappa$ thermal diffusivity (m²/s).
The smaller flux applies across the liquidus too.

#### Heat released as the front moves

How much of the melt can freeze onto the crust?
The separation law gives the mass flux $j$ (kg/m²/s) from the cell to solid rock.
The heat available from this melt is $Hj$, where $H$ is here the specific enthalpy difference from solidus to liquidus (J/kg), not the heat content $H(T)$ of the profile.
A fraction $s$ of the crystals (`lid_crystal_retention`, default 1) stays on the crust. This $s$ is not the shape of the profile.

Let $q_b$ be conduction into the crust at its base and $D=q_b-F_c$.
Let $\Delta h$ be the excess enthalpy of the cell above the solidus (J/kg), zero for solid rock.
For $D>0$ the front advances at speed $V$ (m/s). The first term allows all available melt to freeze.
The second gives the minimum speed needed to retain the crystals.

$$V=\max\left(\frac{D-Hj}{\rho\sqrt{\Delta h^2+(0.002 H)^2}},\frac{sD}{\rho\max(H,\Delta h)}\right).$$

For $D\leq 0$, $V=D/(\rho\Delta h_m)$.
The jump $\Delta h_m$ is the larger of $\Delta h$ and the heat from the solidus to 30% melt.
The weight of the remaining melt and the weight of the thickness limit each multiply $V$ once. Over solid rock the first weight is 0 and the front stops.
For either direction, the cell loses $F_{\rm base}=q_b-\rho V\Delta h$.

For example, take $q_b=4$ and $F_c=7$ W/m², with $\Delta h=100$ and $\Delta h_m=300$ kJ/kg.
The retreating front returns rock to the cell. The cell loses $4+3(100/300)=5$ W/m².
At a complete stop it loses 4 W/m².

#### Limits of a supply estimate

How much can the mesh change the result?
The top cell stores melt. Its thickness affects how soon the lid grows and whether the front reaches the thickness limit.

- In a column with a thermal contact limit on melt transfer, top cells of 2000, 1000, 500, 250 and 125 m gave lids of 70.9, 64.2, 78.8, 90.0 and 88.0 m at 100 yr. The 1000 m cell gave a lid 27% thinner than the 125 m cell. Even the finest pair differed by 2.3%. The thermal contact limit requires code outside Aragog. The data file of the [column test](../Validation/surface_lid.md#growth-after-the-lid-closes) stores the fluxes for the 1000 m cell through 100 yr. The other mesh runs and the later states are not stored in the repository.

- At 80% of the cell width, the growth limit can hold the crust too thin. The solver warns once. It sets `lid_stop_with_melt` for each call in which the limit slows growth over melt, even if the cell freezes before the end of the call.
- Accumulated melt heats the cell along the melting curve. The model omits changes of composition, melt that penetrates the crust and extra heat transport by solid convection.
- The laboratory experiments behind $q_v$ used syrup. They do not establish the flux in rock with 30 to 40% melt. In one column $\min(q_{\rm full},q_v)$ fell from 0.076 to 0.010 W/m² between 22 and 30% melt, while $q_b$ exceeded 3 W/m².
- In three calculations for one column the heat from below appeared to set the late thickness of about 50 m. The [column comparison](../Validation/surface_lid.md#growth-after-the-lid-closes) limits melt transfer by thermal contact. Without that limit the lid began to thin after about 600 yr. The repository stores neither the viscous flux series above nor the 3 separate calculations.

**Heat per kilogram of melt.** The supply law uses the full solidus to liquidus interval. This can overestimate the heat released per kilogram and slow the front. In one state 999 yr after closure all new crystals stay on the lid, and the retention term sets the speed $D/(\rho H)$. Using the heat released when 1 kg of melt at the cell temperature freezes and cools to the solidus in the retention term gives 1.8 times that speed at this state. The repository does not store the state.

**Where this is checked.** See [freezing without rising melt](../Validation/surface_lid.md#freezing-without-rising-melt) and [growth after closure](../Validation/surface_lid.md#growth-after-the-lid-closes).

### A crust thicker than the top cell

Where does the freezing front go once the crust has filled the top cell?

With `lid_mush_base` the lid stays at the top of the top cell for the whole run. The crust then keeps growing in the cells below, and its thickness is the depth of the **front**, where the mush freezes. Three rules carry this crust: where the lid stops, where the solid cells take their heat from, and how the crust melts again.

#### Where the lid stops

How much of the top cell can the lid fill?

The lid stops growing at 0.8 of the top-cell width. The rest of the cell then freezes and cools as rock below the lid. The entropy at the base of the lid is $S_b = \min(S_\mathrm{sol}, S_f)$, so over rock the base has the temperature of that rock. The lid keeps its thickness there, because there is no melt at its base. Between $S_\mathrm{sol}$ and $S_\mathrm{sol} + 0.5$ J/kg/K the speed of the base rises linearly from 0 to its full value.

**Where this is checked.** [Growth, hold and melt-back of the lid](../Validation/surface_lid.md#growth-hold-and-melt-back-of-the-lid).

#### Where the crust takes its heat from

How far must the heat travel through a crust that ends inside a cell?

The cell with the front is part solid and part mush, with one entropy for both. If the crust took its heat from the centre of that cell, it would be too thick at one time and too thin at another, and the surface flux would be wrong by tens of percent each time a new cell freezes. The crust therefore conducts to the front.

A cell is solid at or below its solidus. The front lies in the first cell below the crust that still holds melt. With $X = S - S_\mathrm{sol}(P)$ \[J/kg/K\] the entropy of a cell above its solidus, the frozen fraction of that cell is

$$x = 1 - \frac{X_\mathrm{front}}{X_\mathrm{below}},$$

held between 0 and 1. The cell below stands for the mush before it froze. The flux from the front into the crust \[W/m²\] is then

$$F = \frac{k\,(T_\mathrm{front} - T_\mathrm{up})}{L_\mathrm{up} + x\, h_\mathrm{front}},$$

with $T_\mathrm{front}$ and $T_\mathrm{up}$ \[K\] the temperatures of the cell with the front and of the solid cell above it, $h_\mathrm{front}$ \[m\] the width of the cell with the front and $L_\mathrm{up}$ \[m\] the distance from the top of that cell to the centre of the solid cell above it. In the top cell $L_\mathrm{up}$ ends at the base of the lid. Between 2 solid cells the length runs from centre to centre, again with the base of the lid in the top cell. The 2 deepest cells of the mesh keep the conduction of the mesh.

A cell becomes solid over its last 0.5 J/kg/K, and in that interval the length changes over from the front to the centre of the cell. The flux through the upper face of the cell then rises to 1.5 times the flux to the front, or 1.7 times below the lid. The new solid cell cools by this difference until its temperature fits the crust. The comparison with a resolved mesh below includes this step.

**Where this is checked.** [The front inside a cell](../Validation/surface_lid.md#the-front-inside-a-cell).

#### What the front position changes

How large is the error of a crust that conducts to the centre of the cell?

Take cells of 1300 m, $k$ = 4 W/m/K, a surface at 400 K and a front at 1800 K. The lid stops at 1040 m. Later the second cell is solid too, and the third is frozen to $x$ = 0.2, so the front lies at 2.2 cells, 2860 m, and a steady crust conducts 4 × 1400 / 2860 = 1.96 W/m². Conduction to the centre of the third cell, 3250 m deep, gives 1.72 W/m², 12 % too little.

The front is one depth per column. In a cell far thicker than the crust the lid grows for a long time inside that one cell, and its profile family sets the error there: it takes the heat of the mush over half of that cell, where a resolved mesh has a thin layer. The planet then loses too little heat in that time.

**Where this is checked.** [A crust that grows past the top cell](../Validation/surface_lid.md#a-crust-that-grows-past-the-top-cell) and [a crust in cells far thicker than it](../Validation/surface_lid.md#a-crust-in-cells-far-thicker-than-it), which give the measured errors.

#### How the crust melts from below

What happens when more heat reaches the lid than it conducts?

Where $F_b > q_b$ the base of the lid recedes. Rock at the solidus is still rigid. It joins the mush when it has lost its strength, which the lid sets at a melt fraction of 30 %. Each kilogram takes the heat from the solidus to that state, or to the state of the rest of the cell where that is hotter:

$$\Delta h_\mathrm{m} = \frac{\max\left(W(S_{30}),\, W(S_f)\right)}{\rho}, \qquad S_{30} = S_\mathrm{sol} + 0.3\,(S_\mathrm{liq} - S_\mathrm{sol}),$$

with $S_\mathrm{liq}$ the liquidus entropy \[J/kg/K\], $S_f$ the entropy of the rest of the cell and $\rho$ the density of the top cell \[kg/m³\]. The part of $F_b - q_b$ that the melting does not take warms the rest of the top cell, so no energy is lost.

**The 30 % is a choice, not a measured value.** Partly molten rock loses its strength over a range of melt fractions: the experiments reviewed by Costa et al. (2009)[^cite-costa2009] (p. 3) put the change at 25 to 30 % in the older work and near 50 % in later work, and magma-ocean models take about 40 % (Salvador et al. (2023)[^cite-salvador2023], p. 26). The lid needs one number. The choice changes how fast the crust melts. The table shows a crust of 1054 m on cells of 1.3 km with 1 % melt set below it. In each run the crust is thinnest at 488 to 489 m. After 2000 years the cumulative heat losses differed from the 30 % case by at most 1.1 %. The runs in this table are not stored in the repository.

| Melt fraction in the rule | Time at which the crust has thinned to 600 m |
|---|---: |
| 10 % | between 10 and 20 years |
| 30 % | between 20 and 30 years |
| 60 % | between 30 and 50 years |

**Where this is checked.** [A crust melted from below](../Validation/surface_lid.md#a-crust-melted-from-below).

### The lid under an atmosphere

**Why.** A coupled run gives the interior a flux that holds for a whole coupling step. A crust at the solidus takes up a flux difference with a small heat jump, so under a held flux a thin crust grows far past its steady thickness in one step. The atmosphere then returns a much smaller flux, the crust melts back, and the flux jumps from step to step.

**What.** The held surface and its flux cap apply only when the 4 open-part settings are absent.
With all 4 set, the solver uses [the surface balance](#the-surface-balance) and ignores `lid_surface_flux_cap` and `lid_surface_flux_slope`.

With `outer_boundary_condition = 4` and `lid_mush_base`, the caller sets `surface_temperature` to the surface temperature of the atmosphere before each call. Without a flux cap, the lid surface stays at $T_\mathrm{surf} = \min(T_\mathrm{held}, T_b - 1\,\mathrm{K})$, where $T_\mathrm{held}$ is the value of `surface_temperature`. The lid loses

$$F_s = k\, (T_b - T_\mathrm{surf})\, \frac{f_s'(0)}{\sqrt{\delta^2 + (10^{-5}\,\mathrm{m})^2}}.$$

At a fixed temperature drop and profile shape the flux falls as the lid thickens. The lid covers a fraction $w$ of the surface. The rest carries the fraction $1 - w$ of the prescribed flux, unless the caller sets all [4 options for the open part](#the-open-part-within-a-call).

With `lid_base_supply = false` the weight is $w = 1 - g\,(1 - w_\mathrm{s})$, with $g$ the floor weight of [the base at the solidus](#the-base-at-the-solidus) and $w_\mathrm{s}$ the existence weight of [the crust section](#when-the-crust-exists-and-when-it-goes) for the steady crust under the atmosphere surface $T_\mathrm{s}$ (the held surface, or without one the surface of the lid), $\delta_\mathrm{eq} = k (T_b - T_\mathrm{s}) / F_b$. $w_\mathrm{s}$ is 0 when $T_\mathrm{s}$ lies at or above $T_b$, or, without a held surface, when the prescribed flux is 0 or below; otherwise it is 1 when $F_b \le 0$. For $F_b > 0$ it falls to 0 as $T_\mathrm{s}$ rises to $T_b$, so the weight has no step at the onset: $w_\mathrm{s} = 0.5$ where $T_b - T_\mathrm{s} = F_b\,\delta_\mathrm{on} / k$. With `lid_base_supply = true`, $g=1$ and $w=w_\mathrm{s}$. The conductive and convective flux $F_c$ then replaces $F_b$ in $w_\mathrm{s}$.

Without the supply law, at $g = 0$ the lid acts with weight 1 under any atmosphere, and its base takes the flux from below. Under a held surface the top cell then holds its entropy while the lid grows at its full rate; a lid that thins to its melt-back stop, under a held surface or under a prescribed flux below the flux from below, stays there and the top cell warms by the difference. The surface of the lid stays at least 1 K below $T_b$, because a profile without a temperature drop has no shape.

Without `surface_temperature`, the solver finds the surface temperature that gives the prescribed flux by conduction. If that temperature falls below 1 K, the solver sets it to 1 K and the crust carries less heat than prescribed. If it exceeds the upper limit of 1 K below the base temperature, the profile keeps the drop of 1 K, and the surface flux stays the prescribed one.

The caller can also set `lid_surface_flux_cap`, the flux that the last atmosphere solve gave the lid.
With a prescribed atmospheric temperature and no shared surface, the solver first calculates conduction at the lower of the prescribed temperature and the base temperature minus 1 K. If this flux is at most the cap $C$, the lid keeps this temperature and flux. The slope has no effect.

If conduction exceeds $C$, the solver calculates a new surface temperature $T_s$. The upper limit on the flux is then $C + F' (T_s - T_\mathrm{held})$, where $F'$ is the slope `lid_surface_flux_slope` in W/m²/K. Without a slope, the limit is $C$. Under a hot atmosphere, a positive slope can make the limit negative. The flux can change sign when the cap takes effect.

Even as the lid grows, the cap can take effect if the temperature gradient at the surface increases. The basal flux can lag behind the surface flux. The heat balance at the base sets the rate of growth or retreat.

For its next solve the atmosphere needs the conductance from the melt to its surface. Where the lid has its own surface temperature, the conductive fluxes use the [smoothed thickness](#the-surface-and-the-base) $\delta_\mathrm{smooth}$. The [shared surface](#the-surface-balance) uses $d=\max(\delta,10^{-5}\,\mathrm{m})$. The output `lid_conductance` uses the stored thickness $\delta$ and gives $k\max(f_s'(0),0.1)/\delta$. PROTEUS caps this value at the skin conductance and combines the lid and the skin over open melt in parallel.

With the mush base, on every outer boundary, the output `T_magma` is the melt temperature at the crust base where the lid acts: $w T_b + (1 - w) T_m$, with $T_m = \max(T_\mathrm{node}, T_b)$ and $T_\mathrm{node}$ the top basic node ([the open part within a call](#the-open-part-within-a-call), below). Outgassing reads this value. The crust can hold gas in the melt only if PROTEUS uses `outgas.lid_seal.enabled = true`. The atmosphere module of PROTEUS takes another melt temperature while a lid is live. It is the mean of $T_b$ and $T_m$ with the weights $w$ times the lid conductance (after the cap) and $1 - w$ times the skin conductance. This mean gives the heat flow of both paths together.

**Why it matters.** The surface flux of a call is not the flux of the atmosphere: it starts from it and follows the crust. The planet loses the integrated flux of the call, and PROTEUS books that as `F_int`, with the difference from `F_atm` in `lid_F_diff`.

**Where this is checked.** [The lid surface under an atmosphere](../Validation/surface_lid.md#the-lid-surface-under-an-atmosphere) checks the Robin surface, and [the weight of the lid at its onset](../Validation/surface_lid.md#the-weight-of-the-lid-at-its-onset) checks the onset weight, both against closed forms on NumPy and JAX.

## The open part within a call

How much heat does the surface lose while the melt under it cools and the lid closes over it?

**Short answer.** The lid and the open melt share one surface temperature $T_s$. The solver takes the $T_s$ at which the heat that reaches the surface equals the heat that the atmosphere takes.

The *open part* is the fraction of the surface without a lid. A *call* is one `solve()` of the interior. The atmosphere is not solved again within a call. Its flux follows a straight line in $T_s$ through the last atmosphere solve.

### The surface balance

**What the atmosphere takes.** That solve gives the flux $F_\mathrm{atm}$ (W/m², per total area), the setting `outer_boundary_value`, at the surface temperature $T_\mathrm{ref}$ (K), the setting `surface_temperature`. The slope $F'$ (W/m²/K), the setting `open_surface_slope`, is the extra flux per K of a warmer surface. At $T_s$ the planet loses

$$F_\mathrm{net} = F_\mathrm{atm} + F' (T_s - T_\mathrm{ref}).$$

**What reaches the surface.** The lid covers the fraction $w$ of the surface. This *cover* is the weight of the lid. The lid conducts $G_l (T_b - T_s)$ per lid area, where $T_b$ is the temperature of the lid base. The open melt conducts $G (T_m - T_s)$ per open area through a thin surface layer, the *skin*, of conductance $G$. The lid conductance $G_l$ cannot exceed that of the skin. In W/m²/K it is

$$G_l = \min\left(G, \frac{k \max(f_s'(0), 0.1)}{d}\right), \qquad d = \max(\delta, 10^{-5}\,\mathrm{m}).$$

The melt temperature is $T_m = \max(T_\mathrm{node}, T_b)$, with $T_\mathrm{node}$ the top basic node. The surface stores no heat, so

$$F_\mathrm{atm} + F' (T_s - T_\mathrm{ref}) = w\, G_l (T_b - T_s) + (1 - w)\, G\, (T_m - T_s).$$

The solver finds $T_s$ from this balance at every evaluation. The same balance holds before the first lid, at $w = 0$, and under a closed lid, at $w = 1$.

**The response to the melt.** At a fixed cover, a melt that is 1 K warmer adds $(1 - w)\, G_\mathrm{eff}$ to the loss, with

$$G_\mathrm{eff}(w) = \frac{G F'}{F' + w G_l + (1 - w) G}.$$

**Worked example.** Take $F' = 30$, $G = 200$ and $G_l = 2$ W/m²/K, $w = 0.7$, a lid base 75 K above $T_\mathrm{ref}$ and a melt 7.5 K above the lid base. The surface is in balance at $T_\mathrm{ref}$ for $F_\mathrm{atm}$ = 5055 W/m²: 105 W/m² through the lid and 4950 W/m² through the open melt. A melt 10 K warmer then adds 197 W/m², and the surface warms by 6.6 K.

### Two stable covers for one melt

The cover depends on $T_s$, because a colder surface allows a thicker steady lid. More cover lets less heat through, which cools the surface further. The same melt can therefore have 2 stable covers, one nearly open and one nearly closed. Within a call the solver follows one of the 2 as the melt changes. When the solver detects the end of that cover, a *fold*, it changes to the other cover. The thickness and the heat of the lid stay the same at this change. The log gives the time (yr), the cover before and the cover after. A long step can [miss a fold](#limits-of-the-open-part).

At the start of a call each possible cover has its own surface temperature and lid profile. The solver compares them by these tests, in this order:

1. A surface temperature above 0 K comes first.
2. A stable cover comes before an unstable one.
3. A lid that the solver accepts comes before one that it refuses.
4. A profile that holds the stored heat comes before a new [cold remnant](#a-cold-remnant). A remnant of the call before is not new, so its cover does not end at the call start.
5. The cover nearest to the saved cover comes first.

It writes both the new and the saved cover to the log.

### A cold remnant

When a closed surface opens, a cold lid can remain below open melt. The surface is then warm, and no profile of the lid family holds so little heat below it. The cover is small, and the remnant relaxes towards the thickness `lid_delta_lo` with a numerical time constant of 317 years (`LID_TAU_HIDDEN`, 10¹⁰ s). Its heat stays in the energy of the lid.

The solver accepts such a remnant up to a cover of 0.001. There it has about 6 × 10⁻⁷ of the conductance of the surface, for a skin of 200 W/m²/K and a remnant of 0.113 W/m²/K.

### A thick crust that is lost

At every accepted state the solver compares $q$ \[J/m²\], the heat of the remnant that lies outside every profile, with the heat capacity of the top cell:

$$\Delta T = \frac{q\,A}{m_\mathrm{top}\,c_P},$$

with $A$ \[m²\] the surface area, $m_\mathrm{top}$ \[kg\] the mass of the top cell and $c_P$ \[J/kg/K\] its heat capacity without the heat of melting. This heat capacity falls as the cell freezes, so $\Delta T$ can rise while $q$ falls.

- If the missing heat would change the top-cell temperature by more than 5 K, the call stops with a `LostLidError`, and the solver keeps the state from before the call, with its lid.
- Up to 5 K the call goes on. The solver counts the lost lid in `lid_lost` and writes its age and the cover before it to the log. `lid_lost_heat` adds what each remnant gains above its largest $q$ so far.

A remnant can live longer than a call. `lid_remnant_heat` gives its largest $q$ so far, and the next call goes on from this value: the remnant is not counted again and adds only what it gains. The sums over a run are then the same for any number of calls. A restart passes the value with `set_initial_lid(..., remnant=...)`. Without it the remnant counts as a new one. A closed lid that holds the same heat then replaces it at the call start, and where this lid opens again its heat is counted twice.

In a top cell of 89 km, a lid of 4 m whose surface is 200 K colder than its base gives 0.004 K. A lid of 10 km that is 300 K colder gives 17 K. A thinner cell gives a larger change in proportion.

### Limits of the open part

**Missed folds.** The solver detects a fold from a change of sign in the stability margin.
If one step spans the whole interval of negative margin, the solver can miss the fold.
When only one stable cover remains at the end of the step, the solver finds that cover but records no event.
If 2 stable covers appear again, the solver can follow the old branch.

**Inward heat at the base.** For a positive temperature drop $\Delta T = T_b - T_s$, the surface loses $G_l \Delta T$ per unit lid area.
The [surface balance](#the-surface-balance) gives the conductance $G_l$ and the thickness $d$.
The profile uses a drop of at least 1 K.
The upward flux at the base in W/m² is

$$q_b = G_l \Delta T - \frac{k}{d}\max(\Delta T, 1\,\mathrm{K})\,\bigl(f_s'(0)-f_s'(1)\bigr).$$

For $\Delta T \geq 1\,\mathrm{K}$, heat flows inwards if $k \bigl(f_s'(0)-f_s'(1)\bigr)/d > G_l$.
Below 1 K, the inward flux is at most $k\,(1\,\mathrm{K})\max(f_s'(0)-f_s'(1),0)/d$.

**Atmosphere settings.**

- The 4 open-part settings are set together or not at all. [Configuration](../How-to/configuration.md#boundary_conditions) gives their names, their ranges, what is refused and which of them the solver does not use.
- With none set, the open part carries $1 - w$ times the flux value. With $F' = 0$ the planet loses $F_\mathrm{atm}$ through the whole call.
- The line is exact at $T_\mathrm{ref}$ only. Where the lid closes within a call, the surface can cool by hundreds of K, and the line then gives too small a loss. The setting `open_surface_range` limits this error. It takes the largest cooling and the largest warming of the surface, relative to $T_\mathrm{ref}$. With `[0.0125, 0.006]` the call ends early where the surface is 1.25 % colder or 0.6 % warmer than $T_\mathrm{ref}$, also at a fold. At a fold the surface can jump past the limit. The solver looks for the limit at the end of each of its steps, so a surface that passes the limit and returns within 1 step does not end the call. The solution then has the end time in `t[-1]`, and `lid_surface_stop` is true. The next call needs a new atmosphere solve at the new surface. At a large age such a call can be so short that the rounding of the age counts: at 10⁹ yr the computer keeps the age in steps of 1.2 × 10⁻⁷ yr. The heat loss of the call then differs from the change of the state by the loss of up to about 40 of these steps, as scans of lids of 0.5 to 6.5 m at ages from 10⁸ to 4.5 × 10⁹ yr show. This is up to about 15 % for a call of 8 × 10⁻⁵ yr and 2.5 % from 1,000 steps on, and never more than about 1.4 × 10²⁰ J. A TOML file gives the setting as an array, a `.cfg` file as a pair in parentheses. A call whose surface starts at or beyond a limit, or reaches it without a step in time, stops with `LidRangeError`. The solver then holds the state from before the call, which can run without the setting; its heat loss is that of the line outside the range.
- A call stops with an error where no profile holds the stored heat, except for a cold remnant at a cover up to 0.001. A lid warmer than every profile is refused at any cover.
- The heat of the profile limits the loss under which a new lid can form for both values of `lid_base_supply`. In runs with `lid_base_supply = true`, little heat reached the base and the cover jumped from open to closed. Whether it jumps depends on the basal flux and the surface heat balance. Below an open surface that is warmer than the base, the lid relaxes to a drop of 1 K with a time constant of about 300 years, and the warmest profile is colder than the base by 1 % of its drop on average. After the jump of such a lid the surface can therefore be at most 50 K colder than the lid base, so the loss at the base temperature must be below $50\,\mathrm{K}\,(G_l + F')$. For the warmest profile $f_s'(0) = 63.7$, so $G_l = \min(G, 63.7\,k/d)$. With $G$ = 200 W/m²/K, $k$ = 4 W/m/K and a held flux ($F' = 0$), the limit is 10⁴ W/m² for lids up to 1.27 m thick, about 6,400 W/m² at 2 m and 2,500 W/m² at 5 m.
- The 50 K belong to a constant heat capacity below the solidus. A PALEOS-2phase table of MgSiO₃ gives 50 K from 11 MPa to 7.8 GPa. A table whose heat capacity rises within the last kelvin allows more, 94 to 165 K in one case.
- Under a thick atmosphere the loss at the solidus is far below this. Bare rock at 1,472 K radiates 2.7 × 10⁵ W/m², so a planet with almost no gas stops at each such jump. The error names the loss only where it is above $50\,\mathrm{K}\,(G + F')$, and it then gives this value as the limit. The limit of a lid thicker than $63.7\,k/G$ is lower. For a loss between the two, the error gives the missing heat, but neither the loss nor a limit.
- With the open part set, the surface temperature has no floor of 1 K: where the [surface balance](#the-surface-balance) needs a surface at or below 0 K, the call stops with a `RuntimeError` (`No physical equilibrium of the lid surface`).
- In runs without the supply law the cover grew slowly enough for the lid to cool. However, the open surface can be colder than the lid base before the cover grows, and the same 50 K hold for it.
- For an open surface the skin conducts from the melt at the top basic node. The loss includes $G$ times the excess of the node temperature above the solidus. In coupled runs with $G$ = 200 W/m²/K and a top basic node 14.5 K above the solidus, a surface 49.0 K below the base passes (12,700 W/m²) and one 51.5 K below it stops the call (13,200 W/m²). The repository does not store these runs. A lid that starts with a larger drop than 1 K allows a surface colder by 50 times that drop: 125 K for 2.5 K.
- A cold lid can open only in part. The top cell then lies less than 6 J/kg/K above its solidus, and the floor weight $g$ leaves a cover of $1 - g$ below the open melt. Above a cover of 0.001 the call stops with a `PartialLidError`, and the solver keeps the state from before the call.
- No profile describes a lid that is heated from above and much colder inside than at its surface. A closed lid therefore stops the call when the atmosphere warms its surface strongly between 2 calls. Lids of 10 and 100 m with a straight profile pass from a surface of 500 K to 700 K. They stop from 500 K to 1100 K or from 1200 K to 1380 K.
- The cover is chosen again at each call start, where the line of the atmosphere changes. If the open surface can no longer hold the heat of the lid, a stable closed lid that holds it replaces the open one. A run with other call lengths can then take the other cover.

The [solver reference](../Reference/api/aragog.solver.md#outputs-of-the-open-part) lists the outputs of the open part.

**Where this is checked.** [The open part of the surface within a call](../Validation/surface_lid.md#the-open-part-of-the-surface-within-a-call).

## Energy

The heat content of the crust follows the equation of state across the crust, so its heat capacity changes from the base to the surface as it does in the mesh. A crust that took them at its base would hold too much heat under a cold surface: on the PALEOS table at 10 MPa the heat capacity of the solid at 255 K is 55 % of its value at 1300 K.

The top cell keeps its melt part: its volume shrinks by the crust volume, area times $\delta$, and the heat $W(S_f)$ of each unit of that volume passes to the crust. The flux out of the melt follows from the energy of the melt and the crust together, so the energy of the mantle changes only by the heat that crosses the surface and the core boundary. The energy diagnostics count the crust, and their solver residual reports this balance for every call. Radiogenic and tidal heat act on the melt part of the top cell and on the crust mass, and the reported source powers state that heating.

## When the crust exists, and when it goes

A hot, fast-convecting melt carries more heat than a crust at $T_b$ can radiate. No crust can then form. The lid weight $w$ \[0 to 1\] compares the thickness of a steady crust without internal heating, $\delta_\mathrm{eq} = k (T_b - T_s) / F_b$, with `lid_delta_on`: well below it the lid is hidden ($w = 0$) and the surface is the mesh surface, at it $w = 0.5$, and well above it the lid acts ($w = 1$). With `lid_mush_base` this weight is changed near the solidus ([the base at the solidus](#the-base-at-the-solidus)). A hidden lid relaxes to a thin phantom lid of thickness `lid_delta_lo`.

Without `lid_mush_base`, a crust that the mesh resolves is handed over to it: the solver merges the crust into the top cell with its energy, sets both lid states to zero and continues. A zero lid stays zero. A lid that meets the condition at the start of a `solve()` call hands over first, so the step caps and the tolerance of that call start from the merged state. Which condition starts the hand-over depends on the solid rheology.

**With the solid rheology and `stress_closure_mode = 'lid'`, without the mush base.** When the mantle near the surface is solid, a crust that has grown thicker than a few top cells is resolved by the mesh. The lid hands over when three conditions hold together: the base of the cold region (the deepest point where the column rises through the lid-base isotherm of the solid rheology) lies below the face of `lid_handover_cells` top cells, the stagnant-lid state of the solid rheology is active (its weight `w_active` above 0.5), and the top cell is below the rheological transition (the melt ramp $w_\phi$ of the lid base below 0.5).

Why all three: in a molten or mushy mantle the solid rheology has no stagnant lid, so its isotherm marks no crust and can lie hundreds of kilometres deep.

**Without the solid rheology.** The lid base is the solidus. When the top cell cools to its solidus, $S_f \le S_\mathrm{sol}$, the jump $W(S_f) - W(S_b)$ is 0: no melt is left below the crust to freeze, and the freezing front has passed through the top cell. From there the mesh carries the cold top cell, and the lid hands over. A top cell at or below the solidus at the start of a call hands over before the call runs; a top cell that cools through the solidus during a call hands over at that time.

**With the base at the solidus.** With `lid_mush_base` the lid does not hand over, with any closure of the solid rheology: it stays in the top cell and the solid cells below it carry the rest of the crust ([a crust thicker than the top cell](#a-crust-thicker-than-the-top-cell)). `lid_handover_cells` is then not used, although the mesh check of that field still applies.

**With the solid rheology and another closure, without the mush base.** The lid does not hand over. The base then lies at the rheological temperature, at or below the solidus, and a top cell can freeze through while melt stays under a thin resolved crust.

## Where the lid is valid

**Why.** The lid replaces a crust the mesh cannot resolve, so it is right only where its answer has been compared with a mesh that does resolve that crust.

**What.** The [Validation page](../Validation/surface_lid.md) compares the lid with fine meshes for two starts: a solid shell below the solidus and a shell in the mush that freezes from its surface. For a molten start with the solid rheology and `lid_mush_base` it compares the crust before and after it fills the top cell. For a molten shell without the solid rheology it compares only the hand-over at the solidus and the coarse mesh after it; the lid itself has no measured error before the hand-over. A molten start with the solid rheology on and without `lid_mush_base` is not validated: no run resolves its crust yet, so no converged reference exists.

Where the lid base sits at the melt temperature, a hot shell with the solid rheology and the `'lid'` closure gives a crust that changes by up to 13 % from 200 to 400 nodes from 3 × 10³ to 3 × 10⁵ years; later its thickness depends on the mesh and on the floor (see [mesh and floor](../Validation/surface_lid.md#the-lid-base-at-the-melt-temperature-mesh-and-floor)).

**Why it matters.** For a molten start with the solid rheology use `lid_mush_base`; without it the heat loss has no measured error.

## A worked example

A melt layer at $T_b$ = 1400 K freezes under a surface held at 300 K, with $c_p$ = 1200 J/kg/K and a latent heat of 3.9 × 10⁵ J/kg, so the Stefan number $c_p (T_b - T_s) / L$ is 3.385 and $\lambda$ = 0.948. With $\kappa$ = 1.1 × 10⁻⁶ m²/s, the crust is $2 \lambda \sqrt{\kappa t}$ = 11 m thick after one year and 353 m after a thousand years. Both are far below a 30 km top cell.

## On a constant-property column

The stagnant-lid benchmark rows of Korenaga (2009)[^cite-korenaga2009] Table 1 and Deschamps and Vilella (2021)[^cite-deschamps2021] Table 1 use constant material properties (`phase_mixed.const_properties = true`): $T(S) = T_\mathrm{ref} \exp((S - S_\mathrm{ref}) / c_p)$ with constant density, heat capacity and conductivity, no melt and no solidus. The lid runs there in one mode only: no entropy EOS attached (`entropy_eos=None`), the solid rheology on, `stress_closure_mode = 'lid'`, whose stagnant-lid state gives the lid base, and `core_bc = 'quasi_steady'`.

Every other combination with constant properties is refused at setup by name, also a run that attaches an EOS, because the lid would then take other physics than the column.

In this mode the lid uses closed forms instead of the tables. The heat content per volume is $W(S) = \rho c_p T(S)$, zero at 0 K; the Stefan jump $W(S_f) - W(S_b) = \rho c_p (T_f - T_b)$ does not depend on that zero. With no solidus the lid base is $T_b = \min(T_\mathrm{rh}, T_f)$, the stagnant-lid isotherm capped at the fluid, for any width of the rheological transition. The hand-over merge solves $T' = (V_N W(S_f) + A (E - W(S_f)\, \delta)) / (V_N \rho c_p)$ in one step, and the lid conducts with the conductivity of the column. The step ledger and the lid step checks run as with the tables; the cell heat content is $\rho c_p (T(S_1) - T(S_0))$ per volume.

## Under a fixed surface temperature

With a fixed surface temperature (`outer_boundary_condition = 5`), the lid surface stays at that temperature $T_\mathrm{surf}$. When the surface is colder than the base, the solver uses the heat content of the lid to find the shape of the temperature profile within its bounds.
For $F_b > 0$ the steady thickness is $\delta_\mathrm{eq} = k (T_b - T_\mathrm{surf}) / F_b$ where $T_b > T_\mathrm{surf}$.

When the surface is at least as hot as the base, the cover falls to zero without `lid_mush_base` or with `lid_base_supply`. With `lid_mush_base = true` and `lid_base_supply = false`, a lid over solid rock keeps full cover.

When the fixed surface is hotter than the base, the heat content of the profile decreases as its shape parameter increases. The solver assumes the opposite order and selects a shape bound. The profile can then contain a different amount of heat from the lid.

The surface flux is $F_\mathrm{top} = w F_s + (1 - w) F_\mathrm{grid}$, with $w$ the cover, $F_s$ the conduction through the lid and $F_\mathrm{grid}$ the conduction of the top cell to the fixed surface over the half cell.

## Settings and limits

The settings of the lid, with their defaults and the values the solver refuses, are in the [configuration table](../How-to/configuration.md). The following limits apply to the lid.

- The lid carries no stress. Melt does not erupt through it.
- With the [supply law](#heat-released-as-the-front-moves), too much heat per kilogram of rising melt can slow growth.
- With the supply law, use `kappah_floor = 1e-6` m²/s to limit mixing below the lid.
- Where convection already carries latent heat, the [chemical mixing flux](mush_heat_flux.md) counts it again. Set `energy.mixing = false` in Aragog or `interior_energetics.trans_mixing = false` in PROTEUS to omit it.
- With `lid_mush_base`: a new solver starts its phantom lid only over a top cell at or above $S_\mathrm{sol} + 1$ J/kg/K, because a new lid does not grow over a solid cell. A run that starts solid needs its crust from `set_initial_lid`, or must run without `lid_mush_base`. A set or carried lid starts over any top cell.
- With `lid_mush_base` each accepted state must close its energy: the heat that the cells and the lid gain equals the boundary and source powers within 10⁻⁶ of the largest of them (at least 1 W), or within the round-off of the heat flows inside the column, 16 machine epsilons times their sum. Otherwise the call raises an error.
- The top cell must keep a volume below the lid at its growth stop. On a sphere with cells of a thousand kilometres 0.8 of the width can hold the whole volume of the top cell, and the setup then refuses the lid.
- The default mush base gives a lid over solid rock a weight of 1. The supply law uses $F_c$ to set the weight even over solid rock.
- With [a prescribed atmospheric temperature](#the-lid-under-an-atmosphere) without the open part, the lid surface stays at least 1 K below the base. An active flux cap with a positive slope can still give an inward surface flux. A [fixed surface temperature](#under-a-fixed-surface-temperature) has no such temperature limit.
- Heat can enter the mantle below a lid that loses heat at its surface. With [a shared surface](#limits-of-the-open-part), this can happen if the skin limits conduction through a thin lid or the temperature drop falls below 1 K. Without a shared surface, it can happen if a prescribed flux or an active flux cap needs a drop below 1 K. The solver then keeps the drop at 1 K and subtracts the excess surface flux at both faces. If the lid holds more heat than a linear profile, conduction at the surface exceeds conduction at the base. The flux at the base points inwards when this difference is larger than the surface flux of the lid.
- In a constructed case with `lid_mush_base = true` and `lid_base_supply = false`, a 10 m lid with conductivity 4 W/m/K covers a top cell at the solidus entropy. It starts with the heat content of rock 100 K below the solidus. The base is at the solidus and the [fixed surface](#under-a-fixed-surface-temperature) (`outer_boundary_condition = 5`) stays 100 K above it. The solver selects the lower shape bound, where the profile mean lies 0.0001 of the way from the surface temperature to the base temperature. After 0.000001 yr, the lid loses 400,040 W/m² through its base and nothing through its surface. The shape bound sets this flux, not the heat in the lid: a linear profile would conduct 40 W/m² into the mantle. The state is not stored in the repository. This example does not show how often a coupled run reaches such a state.
- In each of 4 column calculations, heat flowed inwards for about 17 s after closure. The largest inward heat per unit surface area was 233 J/m². In each of these calls, the inward heat was less than $5\times10^{-9}$ of the heat lost through the lid. A coupled calculation saved only the endpoints of a call with 1,223 steps. The sign between them is unknown. The rows of these calculations are not stored in the repository.
- The lid counts as solid rock in `Phi_global`, `Phi_global_vol` and the melt-step limit of a call. The rest of the top cell counts with its own melt fraction.
- The lid stops growing at 0.8 of the top-cell width (one log line per run). The integrator can leave a crust slightly above this stop; the step check accepts up to 10⁻³ above it and records the largest excess of each call as `lid_cap_excess` on the solution.
- The crust stops thinning at `lid_delta_lo`: the melt-back rate falls linearly from its full value at 2 `lid_delta_lo` to 0 at `lid_delta_lo`. Below the stop the same line turns the rate of a melting lid back towards `lid_delta_lo`, to the opposite of the full rate at zero thickness. This branch is numerical: the exact solution never passes the stop. It only pulls back a state that the integrator left below the stop, so a series of solver steps cannot carry the lid further down. Below the stop the step check accepts the solver precision, $\sqrt{N}\,(\mathrm{atol} + \mathrm{rtol}\,\delta_\mathrm{lo})$ with $N$ the number of solver states and the tolerances of the call: the weighted error test of a step lets one state carry that local error.
- The heat jump per mass, $(W(S_f) - W(S_b)) / \rho$, has a floor of 10³ J/kg unless the [supply law](#heat-released-as-the-front-moves) sets the speed. Without `lid_mush_base` the solver warns once when the floor acts.
- The floors cost solver steps. While the top cell freezes and thaws, the lid forms and vanishes at its phantom thickness and passes the weight floor and the lower stop many times.
- Without the mush base, the lid hands over with the solid rheology and `stress_closure_mode = 'lid'` and without the solid rheology. With `lid_mush_base`, or with the solid rheology and another closure, it never hands over. A molten start with the solid rheology and without the mush base is not validated (see [Where the lid is valid](#where-the-lid-is-valid)).
- The lid takes its base temperature and its heat content at the pressure of the top-cell centre, not at the pressure of its base. On a coarse mesh the two differ: on the 10-node mantle of the [tutorial](../Tutorials/surface_lid.md) the top-cell centre lies at 7.8 GPa, where the solidus is 2149 K, against 1439 K at the surface in the SPIDER-format test tables. Use a mesh whose top cell is thin enough that the solidus changes little across it.
- A coupled run with a prescribed surface flux (`outer_boundary_condition = 4`) can use the lid only with `lid_mush_base`; see [The lid under an atmosphere](#the-lid-under-an-atmosphere). Without it the lid sets the surface flux itself, through the grey-body balance (mode 1) or the fixed surface temperature (mode 5), and mode 4 is refused.
- The lid has no buoyancy test: it stays at the surface (without `lid_mush_base` until the hand-over), whatever the density contrast with the fluid below. A crust denser than the melt below it is gravitationally unstable if the two have a similar composition (Miyazaki and Stevenson (2024)[^cite-miyazaki2024] p. 1). That study finds that on small bodies the foundering of the whole crust is often improbable, but this is not modelled here, and a crust that founders in a run is not followed.

    On the tables of the [Validation page](../Validation/surface_lid.md), at its top-cell pressure of 55.7 MPa, the sign is the opposite: the melt at the liquidus is denser than the solid at the solidus (3603 against 3041 kg/m³ on the extended PALEOS table, a ratio of 1.185). This sign is a property of those tables and the opposite of what that study takes for silicates of one composition, so do not read it as a measured result. Where melt is denser than the crystals, the melt sinks. The solid lid contains no melt to supply from above. In the supply law the mass flux $j$ and the heat supply $Hj$ are then zero. Conduction and convection can still supply heat.

- Without `lid_mush_base`: at the growth stop the lid base lies deeper than the node of the top cell, by $\delta - h/2$ with $h$ the top-cell width. The base has the temperature of that node, so the column below is warmer than on a mesh that resolves the crust, by about $(\delta - h/2)(T_b - T_s)/\delta$, with the mean temperature gradient of the lid. After a hand-over the surface flux lies above a run without the lid and falls back over millions of years, which fits this excess leaving through the surface. This size is an estimate from the geometry: it matches the runs of the [Validation page](../Validation/surface_lid.md#a-case-where-the-lid-hands-over), but no run exists with the lid base moved, so the cause is not shown.
- Without `lid_mush_base`, the melt flux $F_b$ at the lid base is the larger of the convective flux and the flux from below, taken per area at the lower face of the top cell, not at the lid base. The bias that this area gives in the growth rate and the weight is about $2h/R$, with $h$ the top-cell width and $R$ the planet radius: 1.1 % for a 35 km top cell of the Earth, 0.09 % on the shell of the Validation page. The energy budget is not affected, because the flux out of the melt follows from conservation. With `lid_mush_base`, the flux from below is scaled to the area of the upper face and blended with the flux of the mush.
- With the solid rheology off, the lid checks and the EOS table guard accept an entropy up to 10⁻³ J/kg/K past a table end; in that band the heat content continues linearly. With the solid rheology on, its own check refuses a state outside the table at the first step.
- Below the first knot of the heat table the lid continues the heat content with the slope at that knot; one logged warning says so. On the JAX path the check reads only the last state of a call, as the growth-stop warning does. The SPIDER test tables start near 320 K, so a lid surface can lie below them under a 255 K sky.
- The solver integrates the heat of the lid as its change since the start of the call. The absolute tolerance of this change is at least 2.2 × 10⁻⁹ of the heat at the start, because a smaller one lies below the round-off that the Newton iteration can resolve. A smaller `rtol` does not reduce the error of the lid heat below this.
- The lid runs on the NumPy and on the JAX right-hand side. A JAX factory for a run with the lid must be built with `lid_params=solver.jax_lid_params()`, called again at each build, because the held surface temperature, the cap and the slope of the call enter those parameters; a factory built with the lid on for a run with it off, or the reverse, is refused before the solve, but a factory with stale values of the held surface, the cap or the slope is not detected. The constant-property mode and the fixed surface temperature run on the NumPy right-hand side only: `jax_lid_params()` refuses both by name.
- Inside the lid, the depth of the lid-base isotherm that the hand-over root reads interpolates linearly between the surface and the lid base, not along the profile of the lid. For a curved profile this changes the depth value only: the lid is at most 0.8 of the top cell thick and the hand-over face lies at least one cell deep, so a crossing inside the lid gives the root the same sign either way.

**Where this is checked.** [Surface lid](../Validation/surface_lid.md) compares the lid with the freezing lava layer, a cooling half-space and a steady crust, and with a fine mesh for a solid shell and for a [shell that freezes from the mush](../Validation/surface_lid.md#a-shell-freezing-from-the-mush-on-a-fine-mesh), which tests the Stefan jump. It also lists the solver tests of the energy budget, the Stefan jump and the hand-over.

## Restarting a run

A run resumes by passing its lid to the new solver. For a live lid, call `set_initial_lid(out.lid_delta, out.lid_E, cover=out.lid_weight, remnant=out.lid_remnant_heat)`, with `out` the output of the run before. Call it before `set_initial_entropy`. Without this call a new solver starts the phantom lid, so a run that resumes must pass its lid on. The thickness and the energy are the last 2 entries of the solver state.

With `lid_mush_base` this order matters. A new lid does not grow over a solid cell, so a new solver refuses a top cell below $S_\mathrm{sol} + 1$ J/kg/K with a `ValueError` when no lid is set yet. This is the usual state of the top cell below a thick lid. Without `lid_mush_base` the order does not matter.

The cover and the remnant heat matter with the [open part of the surface](#the-open-part-within-a-call). Where 2 stable covers hold the heat of the lid, the solver takes the one nearest to the cover that you pass. A live lid passed without a cover counts as closed. With a remnant heat above 0, a [cold remnant](#a-cold-remnant) at the start goes on from the run before. Without it, the remnant counts as [a lost lid](#a-thick-crust-that-is-lost).

A lid thinner than 5 × 10⁻⁶ m is refused, except the pair `(0.0, 0.0)` of a lid that has handed over (below). If the new top cell has another density or surface area than the cell that the lid was stored for, pass the old values as `cell=(density, area)`, in kg/m³ and m². In the output of the stored run these are `rho_stag[-1]` and `4 * pi * r_basic[-1]**2`. The lid then keeps its mass and its heat, as at [a structure update](#a-structure-update).

For a lid that has handed over, call `set_initial_lid(0.0, 0.0, handover_time=t)` instead, without `cover`. Here `t` is the hand-over time in years. Without the time, `lid_handover_time` in the output is NaN. With `lid_mush_base` such a state goes on without a lid, and one warning says so. Its surface flux can be several times too low until the crust is thicker than the top cell. Start such a run again from the beginning if the flux of that time matters.

With `lid_mush_base`, a run that resumes without a stored lid can check the new one before the first call. Restore the mesh and the entropy, then call `check_new_lid_heat()`. It raises a `ValueError` for a lid without a stable cover, for a lid whose profile does not hold its heat, and for a lid surface that is not above 0 K. The message gives the temperatures of the top cell, the solidus and the lid surface in K. The check does not read `open_surface_range`: a lid that starts outside this range still ends the call with a `LidRangeError`.

A lid set after `set_initial_entropy` is written into that start and checked when the solve starts, with the solver left as it was if the lid is refused.

A solver that is used again continues from its previous solution, unless `reset` has changed the number of nodes: the phantom lid then starts, and a logged warning says so. A start with a live lid clears the hand-over time.

### A structure update

What happens to the lid when the structure of the planet changes between two calls?

A new structure gives the top cell a new density $\rho'$ \[kg/m³\] and a new surface area $A'$ \[m²\]. The rock of the lid is the same as before, so the lid keeps its mass and its heat:

$$\delta' = \delta\,\frac{\rho A}{\rho' A'}, \qquad E_\mathrm{lid}' = E_\mathrm{lid}\,\frac{A}{A'}.$$

Its heat per kilogram, and so its mean temperature, stays the same. A lid that kept its thickness would not do this: the heat $E_\mathrm{lid}$ counts from the solidus and is negative in a cold crust, so the same heat in more rock means a warmer crust.

The lid gets thinner in a denser cell, so it conducts more. In a coupled run of a planet of 0.7 Earth masses, the top cell became 4.7 % denser at one update, and the surface was then 13.5 K warmer at the same surface flux. [Where the lid is not validated](../Validation/surface_lid.md#where-the-lid-is-not-validated) gives the measured sizes.

A denser cell does not make a lid thinner than the melt-back stop `lid_delta_lo`, so the phantom lid stays there. A lid from `set_initial_lid` moves in the same way at the next `reset`, so its values must belong to the structure in use when it is set.

**Known limit.** The solidus at the crust base follows the pressure of the top cell. A change of the pressure therefore moves the surface temperature and the surface flux, although no heat is lost. At each update the solver writes the changes of the pressure, the surface temperature and the surface flux to the log, as a warning above 1 % or 1 K. It keeps the relative changes of the pressure and the flux in `EntropySolver.lid_structure_change`. Where the old or the new structure has no surface for the lid, both are NaN with a warning. A call that starts from such a lid stops.

### A lid too thick for its new cell

What happens when the new top cell is still too thin for the lid that it carries?

A cell that only gets denser narrows by nearly the same factor as its lid. The lid can then lie a little above, and in a cell that loses mass far above, the growth stop $\delta_\mathrm{c} = 0.8\,h$, with $h$ \[m\] the new width. With `lid_mush_base` such a lid is fitted to the cell when the solve starts: it keeps the heat of its profile down to the growth stop, and the layer below that depth joins the rest of the cell.

With $V$ \[m³\] the volume and $A$ \[m²\] the surface area of the cell and $E_\mathrm{c}$ \[J/m²\] the heat of the part that stays, the rest gets the entropy $S'$ from

$$(V - A \delta_\mathrm{c})\, W(S') = (V - A \delta)\, W(S_f) + A\,(E_\mathrm{lid} - E_\mathrm{c}),$$

so the heat of the cell does not change. Even if $V-A\delta<0$, the solver cuts the lid at the growth stop and keeps the signed term $(V-A\delta) W(S_f)$ in this heat balance. It does not add the excess mass to the cell or use the rates of the oversized lid. The rest is colder than before, and the base of the lid takes its temperature, so the surface flux changes at the fit: on a steady crust it falls by 2, 8 and 11 % for a cell that is narrower by 2, 10 and 20 %.

- A lid up to 10⁻³ above the growth stop is not changed, because the integrator can leave it there.
- The step limits of the call start from the fitted state.
- A lid is refused where the rest of the cell or the surface node leaves the EOS table.
- Without the mush base a set or carried lid above 0.8 of the width is refused at the start with both thicknesses named.

**Where this is checked.** [Checks of the lid inside the solver](../Validation/surface_lid.md#checks-of-the-lid-inside-the-solver).

[^cite-costa2009]: A. Costa, L. Caricchi, N. Bagdassarov, *[A model for the rheology of particle-bearing suspensions and partially molten rocks](https://doi.org/10.1029/2008GC002138)*, Geochemistry, Geophysics, Geosystems, 10, Q03010, 2009. [SciX](https://scixplorer.org/abs/2009GGG....10.3010C/abstract).
[^cite-davaille1993]: A. Davaille, C. Jaupart, *[Transient high-Rayleigh-number thermal convection with large viscosity variations](https://doi.org/10.1017/S0022112093001740)*, Journal of Fluid Mechanics, 253, 141-166, 1993.
[^cite-deschamps2021]: F. Deschamps, K. Vilella, *[Scaling laws for mixed-heated stagnant-lid convection and application to Europa](https://doi.org/10.1029/2021JE006963)*, Journal of Geophysical Research: Planets, 126, e2021JE006963, 2021. [SciX](https://scixplorer.org/abs/2021JGRE..12606963D/abstract).
[^cite-elkinstanton2012]: L. T. Elkins-Tanton, *[Magma oceans in the inner solar system](https://doi.org/10.1146/annurev-earth-042711-105503)*, Annual Review of Earth and Planetary Sciences, 40, 113-139, 2012. [SciX](https://scixplorer.org/abs/2012AREPS..40..113E/abstract).
[^cite-korenaga2009]: J. Korenaga, *[Scaling of stagnant-lid convection with Arrhenius rheology and the effects of mantle melting](https://doi.org/10.1111/j.1365-246X.2009.04272.x)*, Geophysical Journal International, 179, 154-170, 2009. [SciX](https://scixplorer.org/abs/2009GeoJI.179..154K/abstract).
[^cite-miyazaki2024]: Y. Miyazaki, D. J. Stevenson, *[The stability of a dense crust situated on small bodies](https://doi.org/10.3847/PSJ/ad65d2)*, The Planetary Science Journal, 5, 192, 2024. [SciX](https://scixplorer.org/abs/2024PSJ.....5..192M/abstract).
[^cite-salvador2023]: A. Salvador, G. Avice, D. Breuer, C. Gillmann, H. Lammer, E. Marcq, S. N. Raymond, H. Sakuraba, M. Scherf, M. J. Way, *[Magma ocean, water, and the early atmosphere of Venus](https://doi.org/10.1007/s11214-023-00995-7)*, Space Science Reviews, 219, 51, 2023. [SciX](https://scixplorer.org/abs/2023SSRv..219...51S/abstract).
[^cite-turcotte2014]: D. L. Turcotte, G. Schubert, *[Geodynamics](https://doi.org/10.1017/CBO9780511843877)*, 3rd edition, Cambridge University Press, 2014. [SciX](https://scixplorer.org/abs/2014geod.book.....T/abstract).
