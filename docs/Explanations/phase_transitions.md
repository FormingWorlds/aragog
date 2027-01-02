# Phase transitions

At each pressure, the solidus and liquidus entropies tell us whether the rock is solid, partially molten or liquid. The `EntropyPhaseEvaluator` reads these values from the equation of state and blends the material properties across each phase boundary.

## Melt fraction

The melt coordinate $g$ is the position of a cell in the melting interval at its pressure $P$. The melt mass fraction $\phi$ is this coordinate, clipped to $[0, 1]$:

$$
g = \frac{S - S_\mathrm{sol}(P)}{S_\mathrm{liq}(P) - S_\mathrm{sol}(P)}, \qquad \phi(P, S) = \mathrm{clip}(g,\ 0,\ 1),
$$

with $S$ the entropy of the cell, and $S_\mathrm{sol}$ and $S_\mathrm{liq}$ the solidus and liquidus entropies (all in J kg$^{-1}$ K$^{-1}$). The clip is a hard clip, in the NumPy and in the JAX code. So $\phi$ is continuous in $S$, but its slope jumps at both boundaries: it is $1/(S_\mathrm{liq} - S_\mathrm{sol})$ in the mushy (partly molten) zone and 0 outside it. The smooth step of the properties across a boundary comes from the weight $\mathrm{smth}$ of the [two-stage blend](#two-stage-spider-parity-blend), not from $\phi$. The [chemical-mixing flux](two_phase_flow.md#chemical-mixing-of-melt-fraction) uses its own smooth clip of $g$.

## Slopes in entropy on the solidus and the liquidus

Which slope does a property have in a cell that sits exactly on the solidus or the liquidus? The slopes on the mushy side and on the pure side differ. Two parts of the solver need one value, and both take the pure side.

**The JAX derivative of the lookups.** With the JAX Jacobian in use, these derivatives enter the implicit time steps of CVODE. On a boundary the derivative of $\phi$ in $S$ is 0, so the temperature, the density, the heat capacity and $(\partial T/\partial P)_S$ have the slope of their pure-phase table.

**The slope that links the core to the mantle.** The node at the core-mantle boundary (CMB) cools at the rate of the core. The boundary condition divides that rate by [`temperature_slope`](core_bc.md#the-entropy-slope-at-the-cmb-node) to get the entropy rate of the node. For the pure phase it uses the thermodynamic $T/c_p$, which can [differ from the slope of the table](core_bc.md#limits-of-the-slope-closure). On a boundary the pure phase has the weight $\tfrac{1}{2}$, and the two-phase temperature does not change on the pure side, so

$$
\left(\frac{\partial T}{\partial S}\right)_P = \frac{T}{2\,c_p},
$$

with $T$ in K and $c_p$ in J kg$^{-1}$ K$^{-1}$ from the pure-phase table. A few blend widths into the pure phase the slope is $T/c_p$. From the mushy side the limit is $\tfrac{1}{2}(T_\mathrm{liq} - T_\mathrm{sol})/(S_\mathrm{liq} - S_\mathrm{sol})$.

**Limits.**

- The rule holds where the computed $g$ is exactly 0 or 1. Rounding can give $g = 1$ also next to the liquidus, and at a few pressures the boundary entropies of the 2 codes differ in the last digit.
- The slope on a boundary is the same for cooling and for heating. A node that cools through the liquidus has the slope of the mushy side while the computed $g$ lies between 0 and 1.
- With a blend width of 0, which only a direct call can set, the blended properties and `temperature_slope` on a boundary are those of the mixture; the lookups keep the pure side. At table nodes and edges JAX has [its own rule](../Reference/api/aragog.jax.md#aragogjaxeos).

**Where this is checked.** [Validation](../Validation/numerics.md#slopes-in-entropy-on-the-solidus-and-the-liquidus); try it in the [CMB tutorial](../Tutorials/cmb_closure.md).

## Phase evaluator

The production EOS path uses a single evaluator class:

- `EntropyEOS` loads the SPIDER-format pressure-entropy tables (`temperature_solid.dat`, `temperature_melt.dat`, `density_*`, `heat_capacity_*`, `adiabat_temp_grad_*`, `solidus_P-S.dat`, `liquidus_P-S.dat`, and `thermal_exp_*` when present, see [thermal expansivity of a single phase](#thermal-expansivity-of-a-single-phase)) and exposes property lookups: `temperature(P, S)`, `density(P, S)`, `melt_fraction(P, S)`, `solidus_entropy(P)`, `liquidus_entropy(P)`, `latent_heat(P)`, `solidus_entropy_dP(P)`, `liquidus_entropy_dP(P)`.
- `EntropyPhaseEvaluator` wraps `EntropyEOS` with phase-mixing logic, viscosity blending, and the cached per-cell properties used by the solver.

There is no separate `SinglePhaseEvaluator` / `MixedPhaseEvaluator` / `CompositePhaseEvaluator` hierarchy in the production path: the EOS table itself spans all three regimes, and the per-cell evaluator selects between solid, mixed, and liquid branches via a smooth two-stage blend (described next).

## Two-stage SPIDER-parity blend

For each cell at $(P, S)$, the phase evaluator computes two values of each property and blends them:

1. **Two values.** The two-phase (lever-rule) value comes from the solidus and liquidus values at that pressure. The single-phase value depends on the melt coordinate $g = (S - S_\mathrm{sol}) / (S_\mathrm{liq} - S_\mathrm{sol})$, which is not clipped:
    - Tabulated properties: the solid table in the lower half of the melting interval and below it ($g \le 0.5$), the melt table in the upper half and above it ($g > 0.5$). The table is read at the cell entropy outside the melting interval and at the solidus or liquidus entropy inside it.
    - Thermal conductivity: no table. The single-phase value is the solid or the melt conductivity, with the same switch at $g = 0.5$.
    - Viscosity: no table. The two-phase value is the $\tanh$ form of the [rheological transition](#rheological-transition) between the solid-branch and the melt viscosity. The single-phase value is the solid-branch viscosity at or below a melt fraction of `phi_visc_single` with `enabled = true` in [`phase_solid.rheology`](../How-to/configuration.md#phase_solidrheology), or of 0.5 with `enabled = false`, and the melt viscosity (`viscosity` in [`phase_liquid`](../How-to/configuration.md#phase_liquid-and-phase_solid), the evaluator argument `viscosity_liquid`, or the [law of the melt viscosity](melt_viscosity.md)) above it. The solid-branch viscosity is the Arrhenius viscosity of the solid rheology with `enabled = true` and the `viscosity` field of [`phase_solid`](../How-to/configuration.md#phase_liquid-and-phase_solid) with `enabled = false`; in the mixing-length convection at the basic nodes, the solver blends the effective viscosity of the stress closure (`stress_closure_mode`) in place of the Arrhenius viscosity. The blend below acts on $\log_{10}$ of the viscosity.
2. **Blend (SPIDER `combine_matprop`).** The property is `smth*mixed + (1-smth)*single`. The weight $\mathrm{smth}$ is close to 1 inside the mushy band and close to 0 outside it, and it changes over the width `matprop_smooth_width` at the solidus and the liquidus ([width of the blend](#width-of-the-blend-at-the-solidus-and-the-liquidus)).

The phase-boundary smoothing function of [Heat transport](heat_transport.md) (`phase_smoothing`, tanh or cubic Hermite) is a different weight: it acts on the gravitational-separation flux, not on the properties or the chemical-mixing flux. Its tanh form takes its width from the same `matprop_smooth_width` (0.01 when that width is 0).

The same blend is applied to temperature, density, heat capacity, thermal expansivity, isentropic temperature gradient, and thermal conductivity. The resulting per-cell properties are used by the conduction, convection, gravitational-separation, and mixing fluxes on the same RHS evaluation.

## Width of the blend at the solidus and the liquidus

How does a property change when the entropy of a node crosses the solidus or the liquidus?

On each side of a phase boundary the evaluator has two values of every property: the two-phase value of the mushy zone and the single-phase value from the solid or the melt table. The weight $\mathrm{smth}$ moves from one value to the other over a width $w$, the setting `matprop_smooth_width` in `[phase_mixed]`. The default is $w = 0.01$, the value PROTEUS uses, so the properties change smoothly at both boundaries.

The weight uses the melt coordinate $g = (S - S_\mathrm{sol}) / (S_\mathrm{liq} - S_\mathrm{sol})$, which is not clipped: $g < 0$ below the solidus and $g > 1$ above the liquidus. SPIDER's `get_smoothing` (`util.c`) gives

$$
\mathrm{smth}(g) =
\begin{cases}
\tfrac{1}{2}\left[1 + \tanh(g / w)\right], & g \le 0.5,\\
\tfrac{1}{2}\left[1 - \tanh((g - 1) / w)\right], & g > 0.5,
\end{cases}
\qquad
X = \mathrm{smth}\,X_\mathrm{two\text{-}phase} + (1 - \mathrm{smth})\,X_\mathrm{single},
$$

for each property $X$. On a boundary ($g = 0$ or $g = 1$) the weight is exactly $\tfrac{1}{2}$, so the property is the mean of the two values.

With $w = 0$ the weight is 1 inside the mushy zone and 0 outside it, so the properties jump at the boundary. Example from the SPIDER test tables at 65.7 GPa: the melting interval is $S_\mathrm{liq} - S_\mathrm{sol}$ = 8148 J/kg/K, so $w = 0.01$ spreads the change over about 81 J/kg/K. At $w = 0$ the heat capacity jumps by a factor of 7.9 to 23 at the solidus, at the 12 pressures from 0 to 146 GPa of the validation mesh. The convective heat flux through a cell face depends on the heat capacity, the expansivity and the viscosity, so the flux jumps when one node crosses the boundary, and the time stepper must take very small steps there.

Limits:

- `matprop_smooth_width` must lie strictly between 0 and 1. When the configuration is built, a value at or below 0, at or above 1, NaN, an infinity, a bool or a string stops it with a `ValueError` that names the setting. A width below $10^{-300}$ stops it too. On the solidus and the liquidus the JAX gradient of the heat capacity in $S$ is $0.5\,\Delta c_p / (w\,\Delta S)$, with $\Delta c_p$ the jump of $c_p$ across the boundary and $\Delta S$ the width of the melting interval in entropy. Its intermediate $0.5\,\Delta c_p / w$ overflows to infinity below about $8 \times 10^{-305}$ on the test tables, where $\Delta c_p$ is up to $3.0 \times 10^{4}$ J kg$^{-1}$ K$^{-1}$; at $10^{-300}$ it stays finite for a jump up to $3.6 \times 10^{8}$ J kg$^{-1}$ K$^{-1}$. Below the smallest normal float, $2.2 \times 10^{-308}$, the JAX blend weight itself is NaN.
- A positive width far below 0.01 brings the jump back: on the test tables the heat capacity changes between $10^{-3}$ J/kg/K below and above the solidus by the same factor (7.9 to 23) at $w = 10^{-12}$ as at $w = 0$, and by up to a factor of 1.8 at $w = 10^{-6}$.
- From a width of about 0.03 the weight is no longer exactly 1 in the middle of the melting interval ($g = 0.5$), where the single-phase value switches from the solid to the melt table (the viscosity switches at `phi_visc_single` with `enabled = true`), so the properties start to jump there.
- A width that is kept but lies outside \[$10^{-3}$, 0.05\] logs the warning "matprop_smooth_width = <value> lies outside \[0.001, 0.05\]: below it the blend at the solidus and the liquidus is narrow and approaches the switch at 0, above it the properties start to jump in the middle of the melting interval". At $10^{-3}$ the heat capacity changes by $6 \times 10^{-4}$ between $10^{-3}$ J/kg/K below and above the solidus, and at 0.05 its jump in the middle of the interval is $2 \times 10^{-9}$.
- More than 0.2 in $g$ from both boundaries, $\tanh$ rounds to 1 in double precision at $w = 0.01$: the weight is exactly 0 or 1, and the properties are the same as at $w = 0$.
- `EntropyPhaseEvaluator` and the JAX `PhaseParams` keep a default of 0 when a test or script calls them directly; a run built from a configuration passes the width of the configuration.
- PROTEUS passes its own setting `interior_energetics.spider.matprop_smooth_width` (default 0.01, also strictly between 0 and 1).

**Where this is checked.** [Validation: Phase transitions](../Validation/phase_transitions.md). The tutorial [Properties at the solidus](../Tutorials/phase_blend.md) evaluates the blend step by step.

## Density and heat capacity in the mushy zone

In the mushy zone the lever-rule density is

$$
\frac{1}{\rho_\mathrm{mix}} = \frac{\phi}{\rho_m} + \frac{1-\phi}{\rho_s},
$$

and the heat capacity follows from $T\,dS = c_p\,dT - (\alpha T/\rho)\,dP$ along the isobaric mushy path. Two `cp_blend` modes are supported:

| `cp_blend` | Formula |
|------------|---------|
| `"latent"` (default; SPIDER parity) | $c_p^\mathrm{mix}(P, S) = (S_\mathrm{liq}(P) - S_\mathrm{sol}(P)) / (T_\mathrm{liq}(P) - T_\mathrm{sol}(P)) \cdot T_\mathrm{fus}$ |
| `"linear"` | Linear interpolation of $c_p^\mathrm{sol}$ and $c_p^\mathrm{liq}$ in $\phi$ |

The latent-blend mode tracks SPIDER's internal `cp_s` to within a few percent along the mushy trajectory, while the linear blend can underestimate by up to a factor of six in the deep mushy zone.

The latent heat model uses $T_\mathrm{fus}$, the mean of the solidus and liquidus temperatures.
The [local buoyancy law](mush_buoyancy.md) uses the cell temperature instead for convection and the adiabat.
Before the phase blend, it multiplies the expansivity of the `"mean"` law by $\rho_\mathrm{mix}^2/(\rho_\mathrm{s}\rho_\mathrm{m})$, where the subscripts denote mixture, solid and melt.

## Thermal expansivity of a single phase

The thermal expansivity $\alpha$ is the relative change of volume per kelvin at fixed pressure. It sets the buoyancy in the convective heat flux and the adiabatic temperature gradient, so every heat flux of the mantle depends on it.

**How Aragog computes it.** Outside the mushy zone the phase evaluator derives $\alpha$ from the other table properties of the same phase:

$$
\alpha = \frac{\rho\, c_p}{T} \left(\frac{\partial T}{\partial P}\right)_S ,
$$

with $\rho$ in kg m$^{-3}$, $c_p$ in J kg$^{-1}$ K$^{-1}$, $(\partial T/\partial P)_S$ in K Pa$^{-1}$ and $T$ in K, so $\alpha$ is in K$^{-1}$. This is a thermodynamic identity. The Maxwell relation $(\partial T/\partial P)_S = (\partial V/\partial S)_P$ with $dS = (c_p/T)\,dT - (\alpha/\rho)\,dP$ and $V = 1/\rho$ gives $(\partial T/\partial P)_S = \alpha T / (\rho\, c_p)$. In the mushy zone the two-phase value of the blend above takes over; under `cp_blend = "linear"` its values at the solidus and the liquidus come from the same identity.

**Why one source.** The NumPy evaluator and the JAX right-hand side both use this identity. When a JAX factory is set, CVODE integrates the JAX right-hand side with its Jacobian, while the output flux comes from the NumPy one; with one source of $\alpha$ the reported flux is that of the integrated equations, and a NumPy run and a JAX run of the same case integrate the same expansivity. This holds under the default `cp_blend = "latent"`; the JAX path has no `linear` branch. The `EntropyEOS` methods `thermal_expansivity`, `material_expansivity` and `thermal_expansivity_composite_blend` use it too; they take $|(\partial T/\partial P)_S|$, as the JAX EOS does. In the mushy zone `thermal_expansivity` applies the identity to the phase-weighted temperature, density, heat capacity and gradient, as the JAX EOS does, while `material_expansivity` takes the identity of each phase and weights it by volume.

**The `thermal_exp` files.** A table directory can also carry `thermal_exp_solid.dat` and `thermal_exp_melt.dat`. `EntropyEOS` loads them when they are present and keeps them with the other tables, but no part of the solver reads them. The consistency check of the tables (`aragog.eos.consistency`) compares them with the identity of the other tables, on tables that its caller loads. On the SPIDER test tables, at the solid and melt states of the validation case, the table values differ from the identity by up to $7.9 \times 10^{-4}$ relative.

**Why it matters for a comparison with SPIDER.** SPIDER reads the `thermal_exp` tables for its single-phase expansivity. A run of Aragog and a run of SPIDER on the same tables therefore differ in $\alpha$ outside the mushy zone, and inside it within about one blend width of the solidus and the liquidus, where the single-phase value enters the blend with a weight up to $\tfrac{1}{2}$. Over the table nodes of the SPIDER test tables, relative to the identity value, the gap is up to $1.3 \times 10^{-3}$ in the solid and $7.2 \times 10^{-4}$ in the melt below 5000 K; over the melt nodes above the liquidus at higher temperatures it reaches $6.3 \times 10^{-2}$. The two-phase expansivity matches the SPIDER formula for `cp_blend = "latent"` with `mush_buoyancy = "mean"`.

Limits:

- The evaluator keeps the sign of $(\partial T/\partial P)_S$ and lifts a negative blended $\alpha$ to about zero with the clamp $\tfrac{1}{2}(\alpha + \sqrt{\alpha^2 + \epsilon^2})$, $\epsilon = 10^{-8}$ K$^{-1}$; the `EntropyEOS` methods take $|(\partial T/\partial P)_S|$. On the SPIDER test tables $(\partial T/\partial P)_S$ is positive at every node, and the clamp acts in the mushy zone at low pressure, where the melt is denser than the solid (3616 against 3035 kg m$^{-3}$ on the boundaries at 0 GPa) and the two-phase expansivity is negative.
- The temperature in the denominator has a floor of 1 K; the lowest temperature of the SPIDER test tables is 300 K.

**Where this is checked.** [Validation: Phase transitions](../Validation/phase_transitions.md#numpy-and-jax-take-the-same-single-phase-expansivity).

## Latent heat

The latent heat of fusion enters the entropy equation in three places:

- The term $\rho T\,\partial S/\partial t$ includes the energy that melting absorbs and crystallisation releases. The entropy equation needs no effective heat capacity at a phase boundary.
- The heat of the phase change multiplies the gravitational-separation mass flux. By default it follows from the temperatures, heat capacities and entropies at the solidus and the liquidus ([The heat that moves with the melt](separation_flux.md#the-heat-that-moves-with-the-melt)).
- The mixing flux contains the heat of the whole melting interval, $L(P) = \tfrac{1}{2}(T_\mathrm{sol} + T_\mathrm{liq})(S_\mathrm{liq} - S_\mathrm{sol})$, with an entropy difference of at least 1 J kg$^{-1}$ K$^{-1}$ ([Two-phase flow](two_phase_flow.md#chemical-mixing-of-melt-fraction)). The separation flux takes it with `separation_heat = "interval"`.

Both heats come from the EOS tables at each pressure. No mode uses the key `latent_heat_of_fusion`; the constant-properties mode has no phase change and no latent heat.

## Solidus and liquidus curves

The solidus and liquidus are loaded from two-column $(P, S)$ files named `solidus_P-S.dat` and `liquidus_P-S.dat` in the EOS-table directory. These are not P-T tables: in PROTEUS coupled runs the wrapper derives them from the configured solid-melt P-T file via the EOS, ensuring the P-S curves used by the solver are exactly consistent with the tabulated $T(P, S)$.

The pressure dependence of the curves determines where the mushy zone sits at each depth and, indirectly, the cooling timescale of the mantle: a shallow solidus produces a thin mushy band at high pressure; a steep solidus broadens the band and prolongs cooling.

## Rheological transition

The mantle viscosity changes dramatically (many orders of magnitude) across the rheological transition at the critical melt fraction $\phi_\mathrm{rheo}$. The transition is parameterised as a smooth $\tanh$ in log-viscosity space:

$$
\log_{10}\eta(\phi) = \log_{10}\eta_s + (\log_{10}\eta_m - \log_{10}\eta_s)\,w(\phi),\qquad
w(\phi) = \tfrac{1}{2}\Big[1 + \tanh\!\big((\phi - \phi_\mathrm{rheo})/\Delta_\mathrm{rheo}\big)\Big].
$$

Here $\eta_s$ is the viscosity of the solid and $\eta_m$ that of the melt, a constant or [a law in temperature and pressure](melt_viscosity.md). `rheological_transition_melt_fraction` sets $\phi_\mathrm{rheo}$ and `rheological_transition_width` the blend width $\Delta_\mathrm{rheo}$. Below the transition the solid viscosity dominates and convection is sluggish; above it the melt viscosity takes over and convection becomes vigorous, which is what triggers magma-ocean convective overturn.

## Constant-properties analytical mode

Setting `const_properties = true` in `[phase_mixed]` activates an analytical mode in which the phase evaluator takes no property from the EOS tables. For a run without tables, build the solver in Python with `EntropySolver(parameters, None)`: `EntropySolver.from_file()` and `aragog run` load the tables and still use them for the temperature and melt fraction of the output and for the step control. Properties become constants set by `const_rho`, `const_Cp`, `const_alpha`, `const_cond`, `const_log10visc` (not used with `[phase_solid.rheology]` enabled), and the entropy-temperature relation reduces to

$$
T(S) = T_\mathrm{ref}\,\exp\!\left(\frac{S - S_\mathrm{ref}}{C_p}\right),
$$

with `const_T_ref` and `const_S_ref` setting the reference state. This mode is useful for analytic cooling tests and for unit tests where a tabulated EOS is not available; it is not used in production PROTEUS runs.
