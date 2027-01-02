# Settling of crystals and rise of melt

Crystals that sink and melt that rises carry latent heat between cells of a magma ocean. The direction of that heat transfer affects the rate at which the mantle cools. An optional [temperature limit](#direction-of-the-heat-flux) stops the transfer where it would heat the warmer cell.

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

## Melt fractions at a face

By default $a$ and $b$ are the means of the 2 cells. Their error at the face is proportional to the cell size. It matters most above a freezing front: the clear melt then stops losing crystals at the liquidus of its own cell and not at that of the front below it. While the front crosses the cells, the melt is too cold by almost half of the change of the liquidus over 1 cell in the mean.

With `separation_subcell = true` in `[energy]` the 2 values come from the profile inside the cells:

- **Slope.** A cell gives the face its mean entropy plus the slope of van Leer (1974)[^cite-vanleer1974] times the distance to the face. The slope is 0 in a mixed layer, in the lowest and the highest cell, and in a cell with the largest or smallest entropy of its neighbourhood. The entropy at a face never passes the mean of the next cell, also where the cells have different sizes. The melt fraction follows from this entropy with the solidus and the liquidus of the tables at the face. It lies between the means of the 2 cells for $a$. For $b$ it is at most the larger mean, and it can be smaller than both, because a mixed layer holds most of its crystals at its bottom. A solid cell gives no melt.
- **Front.** The front cell is the cell that holds the top of the bed. It has the crystal fraction $c$, between a cell with $c_b$ below and one with $c_m$ above. It holds a settled bed up to the share $\theta$ of its height, and melt above it. Mass gives $\theta = (r - q) / (1 - q)$ with $r = c / c_b$ and $q = c_m / c_b$. Both the melt and the bed end at this front. So the value on each side takes the solidus and the liquidus at the height of the front and not at the face: $b$ at the face above the front with the height $r - q (1 - r)$, and $a$ at the face below it with the height $(r - q)(1 + q)$ above this face. For small $q$ both are $\theta$ up to $q^2$, and in a smooth mush they are the height of the face up to a term of first order in the cell size. The entropy of the bed is uniform up to the front, or goes on falling where it falls upward. The flux law takes its pressure at the same heights, so the flux makes no step when the front enters the next cell.

A cell whose mean lies above its liquidus can then give crystals away. They form at the front, where the liquidus is higher, and carry the heat of the melt into the bed. A melt whose entropy is above the liquidus at every height gives none. Where the melt becomes denser than the crystals between the face and the front, no mass moves.

With clear melt over the front, and in a smooth mush, both values have an error of second order in the cell size. There is 1 exception: $a$ is at most the larger cell mean, which leaves an error of first order while the front is in the highest part of its cell. This part shrinks with the cell size, so the mean over a cell stays of second order. The flux law itself stays the same, and each face still gives 1 flux to both cells, so mass and heat are conserved. The rate of a cell then depends on 2 cells on each side.

### When does the solver use the front?

The solver uses the front in full where the cell below the front cell holds at least 2 % crystals. Up to 1 % it does not use the front. A few crystals can fall through the melt without forming a bed. If the crystal fraction $c_b$ of the cell below is small, a small difference between cells can move the front across much of a cell. Where the liquidus changes with height, this movement can amplify a pattern of high and low crystal fractions. The solver then takes short time steps.

The front rule moves the 2 heights at which the solver takes the solidus and the liquidus: that of $b$ at the face above the front cell, and that of $a$ at the face below it. The crystal fraction $c_b$ sets how far they move:

- Up to 1 %, both heights stay at the faces. The entropy slope still applies.
- Between 1 % and 2 %, each height moves the share $u^2(3-2u)$ of the way to the front, with $u = (c_b - 0.01)/0.01$. The slope of this share is 0 at both ends.
- From 2 %, both heights move the full way.

The limits of 1 % and 2 % are numerical choices. A thin bed on top of settled cells keeps the full front, because the cell below the front cell belongs to the bed and holds about 50 % crystals. A bed that fills only 1 % of its cell still sets the front: in a test with 160 cells, the melt at this front holds 0.1 % crystals, and the error in melt fraction is 0.000026 with the profile and 0.001 with the cell mean. A layer with the same crystal fraction in every cell has no front, so both heights stay at the faces for any $c_b$.

### Can a pattern of crystals still grow?

Yes, where the melt is lighter than the crystals. It grows if the liquidus falls outwards steeply enough and the layer holds more than 1 % crystals, but fewer than at the peak of the flux law. A very steep rise of 7 % per cell can also make noise grow. The upper limit comes from a scan of the test below with the 4 laws $x^n(1-x)$ that peak at melt fractions of 0.5, 0.67, 0.75 and 0.82; the scan is not part of the test files. With more crystals than at the peak every pattern fades, with fewer it grows where the fall is steep enough. So the limit is 50 % for the quadratic law of the test. For the law of Aragog with a constant viscosity, which peaks at a melt fraction of 0.66 to 0.82, the same rule gives 18 % to 34 %. Above 2 % crystals, more crystals need a steeper fall. Between 1 % and 2 %, fewer crystals need a steeper fall, because the front is used only in part.

Take a layer without a bed. Where the crystal fraction drops by a small amount from one cell to the cell above, the front moves down by about 2 times this drop divided by $c_b$, as a share of the cell height. Between 1 % and 2 % crystals this move is multiplied by the share $u^2(3-2u)$. The moved front takes another liquidus, which changes the flux. The test below shows that this feeds a pattern on a falling liquidus and damps it on a gentle rise. The change of the liquidus per cell is given here in units of the melting interval (the liquidus entropy minus the solidus entropy).

A test puts a small pattern, noise or a wave of 3 to 24 cells, on a layer without a bed and without walls. It runs for the time in which a crystal in clear melt sinks through 60 cells. The flux law is quadratic in the melt fraction. The range is the difference between the largest and the smallest crystal fraction:

| Crystal fraction of the layer | Change of the liquidus per cell, outwards | Range at the end divided by the range at the start |
|---|---|---|
| 0.2 % | Any: the front is not used | Below 1 for noise and waves of 3 to 24 cells |
| 1.25 % to 10 % | A rise of 0.7 % or 2 % | Below 0.8 for noise and waves of 3 to 24 cells |
| 1.9 % | A fall of 0.3 % | About 3 for a wave of 12 cells |
| 1.9 % | A fall of 0.75 % | About 10 for a wave of 12 cells |
| 10 % | A fall of 3 % | About 5 for a wave of 12 cells |
| 1.9 % | A rise of 7 % | About 3 for noise |

At the start of PROTEUS runs of 7 planets, with 160 levels and 715 to 1,427 GPa at the core-mantle boundary, the liquidus rises by at most 0.7 % per cell. It falls outwards in the upper part of the mantle, at pressures under about 150 GPa, by at most about 7 % per cell. A pattern could grow there if a layer of several cells held more than 1 % crystals, but fewer than at the peak of the flux law. The stored profiles of these runs show no such layer: at these pressures, no 2 cells in a row hold between 1 % and 50 % crystals. This is evidence for 6 of the 7 planets. The seventh gives none, because it was still molten at these pressures in its last stored profile. Fewer levels give a larger change per cell.

**Where this is checked.** The [freezing column](../Validation/separation_flux.md#a-freezing-column-converges-to-its-exact-solution) tests the moving front against the heat balance. Its mean entropy error falls at order 1 with the cell means and at order 2 with the profile. The limits at 1 % and 2 % and the growth of a pattern are checked in `tests/test_separation_subcell.py`.

### Limits of the front position

The rule for the front assumes 1 mixed bed below 1 layer of melt. Where the mush looks different, an error of first order stays:

| Case | What the code does | Size of the error |
|---|---|---|
| Front in the lowest or the highest cell | No cell below shows the melt fraction of the bed, so the front counts as the top of the lowest cell. Without a cell above, the bed under the highest cell keeps its value at the face. | Up to the height of 1 cell |
| Clear melt below a bed | The rule needs a bed below the front, so it does not act at the lower edge of a bed. | As with the cell means |
| A bed that melts again | The front cell then also holds melt from the bed, or the cell below it no longer shows the melt fraction of the bed. | The front is up to 1 cell too low or too high. |
| Denser melt that sinks | The flux changes its sign, but the rule still looks for a bed below the front. | As with the cell means for a bed that floats |
| Fewer than 2 % crystals in the cell below the front cell | The 2 heights stay at the faces or move a part of the way to the front. | In melt fraction, at most the change of the liquidus over 1 cell divided by the melting interval |
| A cell that melts | Its front moves, and with 1 % to 2 % crystals also the share $u^2(3-2u)$ for the front above it. So its melt fraction at one of its faces can fall a little. | In melt fraction, less than the change of the liquidus over an adjacent cell divided by the melting interval |
| Crystals in the melt | The melt above the front holds the crystal fraction $c_m$, which the rule takes from the cell above. | The front is misplaced by about $q^2$ of a cell: 1 % for $q = 0.1$. |
| A bed with entropy that rises upward | Such a bed has no convection. Its side of the face takes the flux at the front and not at the face, and its entropy counts as constant above the face. | About the change of the melt fraction of the bed between the face and the front |
| Heat per kg of melt, gravity, viscosity of the solid | The flux takes them at the face and not at the front. | Their change over at most 1 cell |
| Peak of the flux law at the front | It is linear between the peaks at the 2 faces, so the flux can be too small. | The error depends on the heat law and on the pressure range of the cell. Relative errors can be large where the flux changes sign. |

## The heat that moves with the melt

The default `separation_heat = "phase"` counts the heat that turns crystals into melt. Part of the heat supplied to a mush warms both phases. Aragog subtracts that part.

At the face pressure $P$ (Pa), the temperature $T$ (K) and specific entropy $S$ (J kg$^{-1}$ K$^{-1}$) rise linearly with melt fraction $x$. Write $T = T_\mathrm{s} + xD$ and $S = S_\mathrm{s} + xA$. The subscript $\mathrm{s}$ denotes the solidus. The increases from solidus to liquidus are $D$ (K) and $A$ (J kg$^{-1}$ K$^{-1}$).

A change $\mathrm{d}x$ takes $TA\,\mathrm{d}x$ per kilogram and raises the temperature by $D\,\mathrm{d}x$. With heat capacities $c_\mathrm{s}$ for crystals at the solidus and $c_\mathrm{l}$ for melt at the liquidus (J kg$^{-1}$ K$^{-1}$), the phase change takes (J kg$^{-1}$)

$$
L_\mathrm{m}(x) = T(x)\,A - D\,\left[x\,c_\mathrm{l} + (1-x)\,c_\mathrm{s}\right].
$$

Separation changes entropy through the heat flux $q(x)=j(x)L_\mathrm{m}(x)$ (W m$^{-2}$). $L_\mathrm{m}$ uses the face pressure. With cell means, $j$ uses that pressure too. With a reconstructed front, $j$ takes the pressure at the front for the value from that side. Aragog applies the [minimum or maximum rule](#the-flux-between-2-cells) directly to $q$. Its peak can differ from that of $j$. For equal cell means without reconstruction the flux is $q(x)$. With cell means and nonzero mass flux, the ratio of heat to mass flux lies between the two cell values of $L_\mathrm{m}$.

For comparison with SPIDER, `"interval"` uses $L(P)=(T_\mathrm{s}+D/2)A$, including the heat to warm both phases, with $A$ of at least 1 J kg$^{-1}$ K$^{-1}$. The [mixing flux](two_phase_flow.md#chemical-mixing-of-melt-fraction) always uses $L(P)$. Aragog evaluates Eq. 9 of Bower et al. (2018)[^cite-bower2018] at the midpoint temperature.

**Where this is checked.** [Moving melt carries the heat of the phase change](../Validation/separation_flux.md#moving-melt-carries-the-heat-of-the-phase-change).

## What a mush of 1 composition leaves out

The model assigns one temperature and one composition to both phases in a cell. These assumptions affect the boundary between a mush and clear melt.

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

With the solid rheology the viscosity of the solid changes in each step, so the law changes too. The setup then allows only transitions that give 1 peak for every solid that is not softer than the melt, with the tables of the scan below. Other tables can differ, so `get_state` checks the law again at the viscosities of the output state and stops with a `ValueError` if it has a second peak:

| Setting | Allowed with the solid rheology |
|---|---|
| `rheological_transition_melt_fraction` | at most 0.7 |
| `rheological_transition_width` | 0.05 to 0.2 |
| viscosity of the solid | at least that of the melt; checked at setup and in `get_state` |

The limits come from a scan of the law of the heat flux with 4 sets of equation-of-state tables, in which the heat $L_\mathrm{m}$ at the liquidus is 0.11 to 1.23 times that at the solidus, both forms of `phase_smoothing` and of `separation_buoyancy`, `matprop_smooth_width = 0.01`, and solids up to $10^{40}$ times as viscous as the melt. The next table gives the smallest and the largest ratio of the viscosities of solid and melt at which at least 1 of these laws has a second peak. A dash means that no law has one. The scan takes 5 to 9 pressures per set of tables and the ratio in steps of 12 % up to $10^4$ and of a factor of 3 to 10 above, so a limit in the table is good to about 1 step.

| Centre | width 0.01 | width 0.02 | width 0.05 to 0.2 | width 0.25 | width 0.3 |
|---|---|---|---|---|---|
| 0.2 to 0.5 | - | - | - | - | - |
| 0.6 | - | - | - | - | $10^{30}$ to $10^{33}$ |
| 0.65 | - | - | - | $10^{31}$ to $10^{32}$ | $10^{22}$ to $10^{25}$ |
| 0.7 | 1.1 to $10^{10}$ | 1.3 to 1.6 | - | $10^{22}$ | $10^{17}$ to $10^{40}$ |
| 0.8 | 1.1 to $10^{40}$ | 1.3 to $10^{40}$ | 1.6 to $10^{38}$ | $3 \times 10^{11}$ to $10^{34}$ | $3 \times 10^{9}$ to $10^{33}$ |
| 0.9 | 1.3 to $10^{40}$ | 1.4 to $10^{40}$ | 2.2 to $10^{40}$ | $3 \times 10^{6}$ to $10^{22}$ | $3 \times 10^{6}$ to $10^{25}$ |

- **On the left** the transition is narrow and its centre lies near or above the peak of the law, which is at a melt fraction of 0.66 to 0.82 for a constant viscosity. The viscosity then falls where the flux already decreases.
- **On the right** the transition is wide or high, so the viscosity has not reached that of the melt at the liquidus. The [smoothing of the properties](phase_transitions.md) next to the liquidus then closes the gap within a melt fraction of about 0.01, and the flux rises again there.

2 cases lie outside these limits. With the solid rheology the setup sees them only at the configured viscosity of the solid, and `get_state` at those of the output state:

- **Equal densities.** The porosity takes a density contrast below about 1 kg m$^{-3}$ as 1 kg m$^{-3}$; the velocity keeps the true contrast. With `phase_smoothing = "cubic_hermite"` and `separation_buoyancy = "mixture"` the law then has a second peak at a contrast of 0.88 to 0.95 kg m$^{-3}$. 2 of the 4 sets of tables have such a layer, at 5.4 GPa and 0.6 to 1.6 MPa thick. The error is at most 1.3 W m$^{-2}$ for a melt of 100 Pa s and crystals of 1 mm, and it grows as the melt viscosity falls.
- **`phi_visc_single` above 0.5.** The single-phase viscosity switches from solid to melt at this melt fraction, 0.5 by default. Close to 1 the switch lies within the smoothing next to the liquidus, and the flux can then be wrong by more than $10^4$ W m$^{-2}$. Keep it at 0.5 or below with the solid rheology and `separation_viscosity = "mixture"`.

## Direction of the heat flux

Melt can rise into a warmer cell. In that case the latent heat of separation heats the warmer rock and cools the colder rock. At fixed pressure the two cells lose entropy even though they conserve heat.

Set `separation_follows_temperature = true` in `[energy]` to limit this transfer. The default is `false`. Take a lower cell and the cell above it. Let $q_0$ be the heat flux of separation from the [minimum or maximum rule](#the-flux-between-2-cells), in W m$^{-2}$ and positive outwards. The drop in temperature along the flow, in K, is

$$
u = \operatorname{sign}(q_0)(T_{\rm lower}-T_{\rm upper}).
$$

If $u\leq 0$, the flux stops. Otherwise, compare $u$ with the temperature difference that the two cells would have at the same melt mass fraction. Use the mean $m$ of their two melt mass fractions. At the two cell pressures, subtract the upper solidus temperature from the lower one to obtain $\Delta T_{\rm sol}$, and do the same for the liquidus. Linear interpolation gives a reference difference $\Delta T_{\rm ref}$ in K,

$$
\Delta T_{\rm ref} = (1-m)\Delta T_{\rm sol} + m\Delta T_{\rm liq}.
$$

For $0<u<|\Delta T_{\rm ref}|$, only the fraction $u/|\Delta T_{\rm ref}|$ of $q_0$ passes. For example, a drop of 1 K against a reference of 4 K permits a quarter of the flux. For $u>0$ and $u\geq|\Delta T_{\rm ref}|$, the full flux passes, including when $\Delta T_{\rm ref}=0$. When dense melt sinks along a rising melting curve, the rule still reduces the flux for $0<u<|\Delta T_{\rm ref}|$, although the full flux would also increase entropy.

With `separation_heat = "interval"` the solver takes the same fraction of the mass flux and then multiplies it by $L(P)$, which gives the same heat flux.

Both cells use the same permitted heat flux $q$. The entropy change due to this heat flux alone, per area and time, is $q(1/T_{\rm upper}-1/T_{\rm lower})\geq 0$. This prescription omits the dissipation of buoyancy work. See the [closed column](../Validation/separation_flux.md#thermal-equilibrium-in-a-closed-column).

## Limits

- **Accuracy.** With the cell means the flux is first order in the cell size where the melt fraction is smooth ([Melt fractions at a face](#melt-fractions-at-a-face)). The mean error of a settling column falls at an order of 0.6 to 0.75, because the exact solution has jumps ([Validation](../Validation/separation_flux.md#a-settling-column-converges-to-its-exact-solution)).
- **1 peak.** At setup the solver takes the law of the heat flux of each face at about 1,000 melt fractions. It stops with a `ValueError` that names the pressure if a value is not finite or if one of 2 errors is too large. A dip between 2 peaks can be at most $10^{-3}$ W m$^{-2}$. The search can miss the height of the peak by at most $10^{-6}$ of it plus $10^{-3}$ W m$^{-2}$. Both limits hold at the sampled melt fractions, so the check does not see a dip that lies between 2 of them. 2 such dips are known on the test tables, for a transition of the smallest width and for a solid $10^{37}$ times as viscous as the melt. They change the flux by at most 2 parts in 100,000.
- **Tables without heat for the phase change.** $L_\mathrm{m}$ is linear in $x$, so it is positive in the whole mush if it is positive at both ends. The setup stops with a `ValueError` that names the pressure if an end is 0, negative or not finite. The JAX path checks its own tables in the same way.
- **Rheological transition.** With `separation_viscosity = "mixture"` the drag changes with the melt fraction at the rheological transition, which can give the law a second peak ([Which transitions give 1 peak](#which-transitions-give-1-peak)). The setup refuses a transition that it cannot check.
- **Large crystals.** With crystals of 0.1 m a cell can lose its last melt within 1 step of the time integration, and a loose tolerance then accepts a step below the solidus. A test column of 15 cells that cools from the liquidus for 500 yr reached a melt position of $g = -0.57$ (0 at the solidus, 1 at the liquidus) with CVODE at `rtol` $10^{-4}$ and `atol` 0.1 J kg$^{-1}$ K$^{-1}$, and stayed at $g \ge 0$ with $10^{-6}$ and 0.001. For crystals of centimetres or more keep `rtol` at $10^{-6}$ or below and `atol` at 0.01 J kg$^{-1}$ K$^{-1}$ or below.
- **Missing phase.** `get_state` raises a `RuntimeError` if a face takes away a phase that its melt fractions do not hold, or if mass crosses a wall.
- **Entropy.** Without the [temperature limit](#direction-of-the-heat-flux), rising melt can transfer heat from cold to warm rock in a mush or at a front below clear melt. With `separation_subcell`, the face values can permit separation at a freezing front while the mean temperatures of the two cells stop it. The limit applies only to separation and assumes fixed composition.
- **Continued runs.** A run that continues from a snapshot with another separation flux takes this flux from its first step, so the flux from the mush can change there.
- **SPIDER.** The 2 codes differ at the top of a mush and in the heat of the melt ([Aragog vs SPIDER](spider_comparison.md#separation-flux)).

**Where this is checked.** [Separation flux](../Validation/separation_flux.md).

[^cite-abe1995]: Y. Abe, *Basic equations for evolution of partially molten mantle and core*, in T. Yukutake (ed.), The Earth's Central Part: Its Structure and Dynamics, Terra Sci. Pub. Com., Tokyo, 215-230, 1995.
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-bower2022]: D. J. Bower, K. Hakim, P. A. Sossi, P. Sanan, *[Retention of water in terrestrial magma oceans and carbon-rich early atmospheres](https://doi.org/10.3847/PSJ/ac5fb1)*, The Planetary Science Journal, 3, 93, 2022. [SciX](https://scixplorer.org/abs/2022PSJ.....3...93B/abstract).
[^cite-burger2012]: R. Bürger, S. Diehl, S. Farås, I. Nopens, *[On reliable and unreliable numerical methods for the simulation of secondary settling tanks in wastewater treatment](https://doi.org/10.1016/j.compchemeng.2012.02.016)*, Computers & Chemical Engineering, 41, 93-105, 2012.
[^cite-kynch1952]: G. J. Kynch, *[A theory of sedimentation](https://doi.org/10.1039/TF9524800166)*, Transactions of the Faraday Society, 48, 166-176, 1952.
[^cite-patocka2020]: V. Patočka, E. Calzavarini, N. Tosi, *[Settling of inertial particles in turbulent Rayleigh-Bénard convection](https://doi.org/10.1103/PhysRevFluids.5.114304)*, Physical Review Fluids, 5, 114304, 2020.
[^cite-vanleer1974]: B. van Leer, *[Towards the ultimate conservative difference scheme. II. Monotonicity and conservation combined in a second-order scheme](https://doi.org/10.1016/0021-9991(74)90019-9)*, Journal of Computational Physics, 14, 361-370, 1974.
[^cite-solomatov1993]: V. S. Solomatov, D. J. Stevenson, *[Suspension in convective layers and style of differentiation of a terrestrial magma ocean](https://doi.org/10.1029/92JE02948)*, Journal of Geophysical Research: Planets, 98, 5375-5390, 1993. [SciX](https://scixplorer.org/abs/1993JGR....98.5375S/abstract).
