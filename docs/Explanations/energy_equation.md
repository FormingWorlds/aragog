# Energy equation

This page presents the governing equation, its semi-discrete finite-volume form, and the time-integration controls.

## Entropy balance in integral form

Aragog evolves the specific entropy $S(r,t)$ in a spherical mantle shell between the core-mantle boundary at $r = r_\mathrm{cmb}$ and the surface at $r = r_\mathrm{top}$. For a control volume $V$ with boundary $\partial V$,

$$
\int_V \rho T \left.\frac{\partial S}{\partial t}\right|_{\xi}\, dV
= -\int_{\partial V} \mathbf{F}\cdot\mathbf{n}\, dS
+ \int_V \rho H\, dV,
$$

with $\mathbf{F}$ the radial heat flux $[\mathrm{W\,m^{-2}}]$, $H$ the internal heating rate per kilogram of the cell $[\mathrm{W\,kg^{-1}}]$ and $\rho$ the density of the planet structure. The capacitance multiplying $\partial S/\partial t$ is $\rho T$ (not $\rho c_p$): the thermodynamic identity $T\,dS = c_p\,dT - (\alpha T/\rho)\,dP$ is enforced by the EOS lookups rather than by an explicit $c_p$ on the time derivative. The time derivative is taken at constant mass coordinate $\xi$.

Each finite-volume cell coincides with a material volume of constant mass; species fluxes (melt vs solid) may exist internally but their net mass flux through cell faces is zero.

## Semi-discrete finite-volume form

Discretising the mantle into $N$ shells gives, for each staggered node $i$,

$$
m_i T_i \left.\frac{\partial S}{\partial t}\right|_i
= -F_{i+1/2}\,A_{i+1/2} + F_{i-1/2}\,A_{i-1/2} + m_i H_i,
$$

with $A_{i\pm 1/2} = 4\pi r_{i\pm 1/2}^2$ and $m_i$ the [mass of the cell](#the-mass-of-a-cell). Entropy lives at the $N$ staggered nodes and fluxes at the $N+1$ basic nodes. $T$ comes from the EOS at the staggered pressures.

## The mass of a cell

How much mass must a heat flow cool? The answer is the mass that the planet structure puts into the cell. It is one number per cell, and it stays the same until PROTEUS updates the structure.

The structure gives a density profile $\rho_\mathrm{s}(r)$ \[kg/m³\]. The mass $m_i$ \[kg\] of cell $i$ is its integral between the faces of the cell:

$$
m_i = \int_{r_{i-1/2}}^{r_{i+1/2}} 4\pi r^2 \rho_\mathrm{s}(r)\,dr.
$$

The entropy tables give a second density, that of dry silicate at the pressure and entropy of the cell. In a wet mantle the structure density is lower, because dissolved water makes the melt lighter. Aragog uses each density for one purpose:

- **Structure density**: the heat that a change of the entropy needs, the heating, the heat content and the mean melt fraction, which count mass.
- **Table density**: convection, phase separation and the lid closures, which need the local density of the material.

Example: the melt of GJ 9827 d at the start holds 4.2 % of water by mass. The table density would give its mantle 4.7 % too much mass, and the mantle would then cool 4.5 % more slowly.

### Rules and limits of the cell mass

- The cell masses must sum to the mantle mass of the structure to 0.1 %. Otherwise the solver stops with an error.
- Aragog places the nodes with a mass from the trapezoidal rule over the rows of the structure file, while the cell masses are exact integrals. In 61 structure files with 76 to 200 rows the 2 differ by at most $10^{-4}$ of the mantle mass; with only a few rows the difference is larger.
- Water can leave the mantle between 2 structure updates. The cells keep their mass until the next update. In a run of GJ 9827 d this error is at most 0.18 % of the mantle mass.
- The analytic structure (`eos_method = 1`) follows the same rule. Its density comes from `surface_density`, 4079 kg/m³ by default, which comes from a fit to the lower mantle of the Earth, solid rock. The tables are lighter: solid rock at 1300 K near the surface has 3062 kg/m³, and with `abe_solid.toml` started at 2900 J/kg/K, partly molten, the mass of the whole mantle in the tables is 16 % below that of the structure. Set `surface_density` to a value that fits the melt state you start from. PROTEUS runs read a structure file (`eos_method = 2`) instead.
- The constant-property mode has one density, `const_rho`, for both purposes.

### The mass that the heat sources use

Radiogenic heat follows the silicate, because the isotopes do not leave with the water. The [structure file](pressure_eos.md#the-silicate-column) can give the silicate mass fraction $f_i$ of each cell. In $H_i$ the radiogenic heating per kilogram of silicate is then multiplied by $f_i$. Tidal heat uses the total cell mass: a tide model computes a power per volume and divides it by the density of the cell.

**Where this is checked.** [The mass of a mantle cell](../Validation/cell_mass.md). The tutorial [The mass of a wet mantle](../Tutorials/cell_mass.md) works through the numbers.

## Staggered mesh

- **Basic nodes** ($N+1$ radial positions, cell faces): hold radial fluxes, pressure, and the entropy gradient $\partial S/\partial r$.
- **Staggered nodes** ($N$ radial positions, cell centres): hold the prognostic entropy $S$ as well as the diagnostic temperature, density, melt fraction, viscosity, and capacitance.

The entropy gradient at basic nodes is the SPIDER-parity centred difference of the staggered $S$ values in $\xi$-space, then chain-ruled through $d\xi/dr$. Boundary values copy from the nearest interior node; in the `energy_balance` and `core_module` modes the CMB boundary value is overridden by the entropy-gradient state-vector entry on every RHS evaluation.

## Mass coordinate transform

The mesh divides the radius (`mass_coordinates = false`) or the mass coordinate (`mass_coordinates = true`), evenly except where a refined end cell stretches it. The mass coordinate is

$$
\xi(r) = \left( 3\int_{r_\mathrm{cmb}}^{r} \frac{\rho^*(r')}{\rho^*_\mathrm{mantle}}\,r'^2\,dr' + \xi_\mathrm{cmb}^3 \right)^{1/3},
$$

with $\rho^*(r)$ the configured pressure-density relation and $\rho^*_\mathrm{mantle}$ its mean over the mantle. In mass-coordinate mode the basic-node spatial radii are recovered by a bracketed root search (Brent) at construction. $\xi$ is uniformly spaced when neither end of the mesh is refined; the default CMB cell of 3 km stretches it near the CMB. Gradients convert via

$$
\frac{\partial \psi}{\partial r}
= \frac{\rho^*(r)}{\rho^*_\mathrm{mantle}}\left(\frac{r}{\xi}\right)^2 \frac{\partial \psi}{\partial \xi}.
$$

When `mass_coordinates = false`, $\xi \equiv r$ and the chain rule reduces to the identity.

## Time integration

The semi-discrete ODE system $\mathbf{y}'(t) = \mathbf{f}(t, \mathbf{y})$ is advanced using an implicit stiff integrator. The selector is `solver_method`:

| Value | Integrator | When to use |
|-------|------------|-------------|
| `"cvode"` (default) | SUNDIALS CVODE via `sundials4py` | Stiff mantle evolution |
| `"radau"` | scipy `Radau` | Standalone tests without a stratified core |
| `"bdf"` | scipy `BDF` | Alternative scipy path |

CVODE adapts the step size and solves the implicit equations by Newton iteration. The [Newton settings](cvode_jax.md#newton-settings) depend on the Jacobian and on whether the core is stratified.

The default `use_jax_jacobian = true` selects automatic differentiation when a JAX factory is registered. Otherwise CVODE uses finite differences. If Aragog cannot import `sundials4py`, the entropy solver uses SciPy `BDF` for a stratified core and `Radau` otherwise.

### Right-hand side

The right-hand side function `EntropySolver.dSdt(time, state_vec)` computes:

1. Phase, density, $T$, $c_p$, $\alpha$, $k$, $\partial T/\partial P|_S$, and the smoothing weight $\mathrm{smth}(\phi)$ at every node from the EOS lookup at $(P, S)$.
2. The entropy gradient $\partial S/\partial r$ at basic nodes (centred difference in $\xi$, plus the override at the CMB in the `energy_balance` and `core_module` modes).
3. The four flux contributions $F_\mathrm{cond}$, $F_\mathrm{conv}$, $F_\mathrm{grav}$, $F_\mathrm{mix}$ (see [Heat transport](heat_transport.md)). When solid mantle rheology is enabled (`[phase_solid.rheology]`), $F_\mathrm{conv}$ accounts for variable viscosity and stagnant-lid suppression (see [Solid-state convection](solid_state_convection.md)).
4. The internal heating $H = H_\mathrm{radio} + H_\mathrm{tidal}$ at staggered nodes.
5. The flux divergence $\partial S/\partial t = (\rho T V)^{-1}[-(F\,A)_{i+1/2} + (F\,A)_{i-1/2}] + H/T$, returned in $\mathrm{J\,kg^{-1}\,K^{-1}\,yr^{-1}}$.
6. For extended-state modes, the additional ODE for the boundary state (the SPIDER `bc.c:76-131` formula in `energy_balance`, the surface-entropy ODE in `gradient`, the core temperature in `bower2018`, or the boundary gradient, the core temperature and the shell temperatures of a stratified core in `core_module`).

### Nondimensionalisation layer

Inside the solver, the state vector and time are nondimensionalised before being passed to the integrator:

$$
\hat{S} = S / S_\mathrm{ref}, \qquad \hat{t} = t / t_\mathrm{ref},
$$

with $S_\mathrm{ref} = 2993.025\ \mathrm{J\,kg^{-1}\,K^{-1}}$ and $t_\mathrm{ref} = 10^5/(3.15576\times 10^7)\ \mathrm{yr}$. This keeps the BDF tolerance control numerically well-behaved across the wide entropy and time scales encountered during interior cooling. Physical units are restored when the solution is written back to `SolverOutput`.

### Phase-aware step-size control

Whenever any cell sits within `phase_boundary_entropy_margin` (default $200\ \mathrm{J\,kg^{-1}\,K^{-1}}$) of a phase boundary, or inside the mushy band, step-size tightening activates; a `rate` call on CVODE also activates it within the stiff-zone half-width $\delta$ defined below. The step cap is configured via `phase_boundary_cap`:

- `fixed`: `max_step` is reduced to one year.
- `rate` (default, also when the key is unset): the call is integrated as event-driven CVODE segments.
    - Step cap of a segment. At the start of each segment, `max_step` is set to $0.1 \min_i t_{c,i}$, clipped to $[1, t_{\max}]\ \mathrm{yr}$, where $t_{c,i} = d_i / r_{\mathrm{used},i}$ with rate $r_{\mathrm{used},i} = \max(|\dot{S}_i|, r_{\mathrm{floor}})$ and mass-weighted rate floor $r_{\mathrm{floor}}$. If any cell is above its solidus, $t_{\max}$ equals `energy.phase_boundary_max_step_yr` (default 100 yr, allowed range 100 to 10000 yr). A segment that starts with all cells at or below the solidus ($\max_i(S_i - S_{\mathrm{sol},i}) \le 0$) has $t_{\max} = \infty$. When a cell passes its solidus, the segment ends and the selected upper bound applies again.
    - Tolerance below the solidus. Every segment that starts with all cells at or below the solidus integrates with $\mathtt{rtol} \le 10^{-9}$ and a physical $\mathtt{atol} \le 10^{-8}$ in the unit of each state entry (see [Why `phi_step_cap` is a SUNDIALS root function](phi_step_cap_rationale.md#how-phase_boundary_cap-rate-segments-steps-through-the-solidus)).
    - The distance $d_i$. For cells outside the stiff zone, $d_i$ is the distance to the boundary ahead; for cells inside the stiff zone ($\delta = \max(3w \max_j(S_{\mathrm{liq},j}-S_{\mathrm{sol},j}), 10\ \mathrm{J\,kg^{-1}\,K^{-1}})$, with $w = \mathtt{matprop\_smooth\_width}$) and for cells above the solidus that move slower than the rate floor, $d_i = \max(d_{\mathrm{near},i}, 0.5\,\delta)$ is the distance to the nearer boundary on either side floored at the minimum progress-root stride $0.5\,\delta$.
    - End of a segment. A root function ends a segment when an entry that started the segment outside the stiff zone enters it, when all entries have left it (hysteresis $2\delta$), when an entry has moved half its start distance to the nearer boundary, and at least $\delta/2$, or, in a segment that starts with every cell at or below the solidus, when a cell passes its solidus; the per-call step caps end the call.
    - Step cap inside a segment. In a call whose first `max_step` is below 90 yr, a segment also ends where the present rates and the time since the last event permit twice the present limit or 99% of the selected upper bound, whichever is less, or where the rates permit only half of a raised limit (see [How the limit follows the state inside a segment](phi_step_cap_rationale.md#how-the-limit-follows-the-state-inside-a-segment)).
    - When the segments arm. The segments of a `rate` call on CVODE arm when a cell is within the larger of `phase_boundary_entropy_margin` and $\delta$; the per-call step caps, `fixed`, the gradient core and the scipy integrators use `phase_boundary_entropy_margin` only.
    - Accuracy against the reference. The table below compares `rate` at the default upper bound and `fixed` against `fixed` at $10^{-10}$ with every CVODE solve at `max_step` 1 yr; `tools/verification/run_phase_boundary_cap_accuracy.py` defines the cases in full and computes the numbers in the table. At `rtol` $= 10^{-8}$, the default, `rate` is within $2 \times 10^{-4}$ K of that reference in every case of the table below; above $10^{-7}$ the rate cap logs one warning.
    - The rtol warning at the convective switch. A CVODE run logs one warning above `rtol` `1e-8`, because a loose `rtol` can lock CVODE at the convective switch (the convective mask and the $\kappa_h$ floor); at `mlt_switch_width` above 0 the warning says that no lock rate is measured for that width. The lock counts were measured with the hard switch (`mlt_switch_width = 0`) on a 24-node standalone case; they are in [Lock measurements](../How-to/solver-method-tuning.md#lock-measurements). Those runs did not cover a positive `convective_threshold` $D$, where CVODE also stalled at `1e-8` ([Heat transport](heat_transport.md#the-hard-switch-and-the-convective-threshold)). `rate` needs CVODE; the scipy integrators use 1 yr.

| Case (test EOS, 24 nodes unless noted) | Call | CVODE steps, `fixed` / `rate` at $10^{-8}$ | max $\lvert\Delta T\rvert$, `fixed` $10^{-8}$ | `rate` $10^{-8}$ | `rate` $10^{-10}$ |
|---|---|---|---|---|---|
| `quasi_steady`, mushy start, $F = 10^4$ W m$^{-2}$, $w = 0.01$ | 1000 yr | 1033 / 47 | $3.5 \times 10^{-8}$ K | $1.0 \times 10^{-5}$ K | $6.6 \times 10^{-8}$ K |
| `quasi_steady`, 230 J kg$^{-1}$ K$^{-1}$ above the liquidus, $F = 10^5$ W m$^{-2}$, $w = 0.01$ | $10^4$ yr | 2033 / 2443 | $2.9 \times 10^{-4}$ K | $1.6 \times 10^{-4}$ K | $2.5 \times 10^{-6}$ K |
| `quasi_steady`, mushy start, $F = 10^4$ W m$^{-2}$, $w = 0$ | 2000 yr | 2033 / 58 | $6.9 \times 10^{-8}$ K | $2.5 \times 10^{-6}$ K | $9.5 \times 10^{-8}$ K |
| `energy_balance`, mushy start, $F = 10^4$ W m$^{-2}$, $w = 0.01$, 16 nodes | 3000 yr | 3032 / 67 | $2.3 \times 10^{-7}$ K | $2.8 \times 10^{-5}$ K | $1.4 \times 10^{-7}$ K |

$\Delta T$ is the largest cell difference at the call end against that reference; $F$ is the prescribed surface flux. The errors of `rate` depend on small changes of the start entropy, so its two columns give the largest error over 6 starts that differ by a relative $10^{-10}$ (option `--starts=6`). At $10^{-8}$ the smallest error of these starts is 4, 2 and 12 times lower in the first, third and fourth case. More starts can give a larger value: another set of 6 starts, with changes of up to $3 \times 10^{-10}$, reached $2.1 \times 10^{-5}$ K in the third case. The table was computed with `convective_threshold = 0`. In the second case `fixed` does not arm (the cells start beyond the 200 J kg$^{-1}$ K$^{-1}$ margin) and takes fewer steps.

At the default `matprop_smooth_width` $w = 0.01$ the stiff zone is $\delta = 3w\max_j(S_{\mathrm{liq},j}-S_{\mathrm{sol},j})$ = 252 J kg$^{-1}$ K$^{-1}$ on the test tables, 25 times the floor of 10 J kg$^{-1}$ K$^{-1}$ that sets $\delta$ at $w = 0$. The rows at $w = 0.01$ use this zone. In the second case, 14 shifted starts all gave an error of $1.61 \times 10^{-4}$ K for `rate` at $10^{-8}$. With the CVODE defaults for the Newton iteration they gave 0.28 to $3.3 \times 10^{-4}$ K ([Newton settings](cvode_jax.md#newton-settings)). The $2.9 \times 10^{-4}$ K of `fixed` in this case is the error of the time steps at `rtol` $= 10^{-8}$: a convergence coefficient of $10^{-6}$ in place of $10^{-4}$, with a new Jacobian on every step, changes it by at most 4 %, and at `rtol` $= 10^{-9}$ it is $7.9 \times 10^{-5}$ K. With the CVODE defaults, `fixed` gave 0.1 to $4.0 \times 10^{-4}$ K over 6 starts.

The first case takes the same number of steps at $w = 0$ as at $w = 0.01$. The second case takes 2836 steps and 7606 RHS evaluations at $w = 0$, and 2443 steps (14 % fewer) and 5899 evaluations (22 % fewer) at $w = 0.01$: at $w = 0$ its cells, 230 J kg$^{-1}$ K$^{-1}$ above the liquidus, lie outside both the zone and the 200 J kg$^{-1}$ K$^{-1}$ margin, so `rate` does not arm. `python tools/verification/run_phase_boundary_cap_accuracy.py --width=0 A B` prints the numbers at $w = 0$.

The gradient core and the scipy integrators use 1 yr in both modes; `rate` then logs one line per solver, at INFO when it is the default and at WARNING when it is set. When the mean melt fraction at the start of a call is at most 0.01, the absolute tolerance is relaxed by a factor of ten so the integrator does not stall on a stiff residual. In `rate` segments that start with every cell at or below the solidus, the segment limits above apply instead.

### Retry ladder hooks

`EntropySolver.set_initial_dSdr_cmb()` and `EntropySolver.get_current_dSdr_cmb()` give the PROTEUS wrapper a way to checkpoint and restore the CMB boundary state across retry attempts when the integrator returns `status = -1`. The `_atol_sf` attribute carries a per-attempt tolerance scaling that the wrapper increments on retry.

## Boundary conditions

The three outer BC modes and three inner BC modes are summarised in [Model overview](model.md#boundary-conditions); [Surface boundary conditions](surface_bc.md) explains the outer modes, including how the prescribed surface temperature sets the surface entropy gradient. At the surface, the grey-body mode ($q_\mathrm{top} = \varepsilon\sigma(T_\mathrm{top}^4 - T_\mathrm{eqm}^4)$) optionally adds an upper-thermal-boundary-layer correction via Cardano's formula when `param_utbl = true`. At the CMB, the five `core_bc` formulations differ in whether the bottom-cell heat flux is partitioned by heat capacity (`quasi_steady`), driven by an evolved boundary-gradient state (`energy_balance`), reconstructed from a gradient state field (`gradient`), set by one-sided Fourier conduction across the bottom half-cell (`bower2018`), or set by a boundary-layer law in the core-mantle temperature contrast (`core_module`).

## Termination

The solver returns when the integrator reaches `end_time` from the configuration, when a step cap or an event ends the call early, or when the integration fails. Status `-1` stands for every CVODE error and for a state outside the EOS tables; `cvode_flag` holds the flag of CVODE itself, where `-1` means that `max_steps` was reached. In coupled PROTEUS runs, the wrapper's outer loop also terminates when the global melt fraction drops below $\Phi_\mathrm{g} < 0.05$ or when the system reaches a radiative quasi-steady state.
