# Surface boundary

## What this page checks

This page checks how Aragog treats the surface of the mantle, with a fixed temperature (`outer_boundary_condition = 5`) or a set heat flux (modes 1 and 4, [Surface boundary conditions](../Explanations/surface_bc.md)). We run Aragog on cases whose right answer we know from a textbook solution, a convergence law or a closed formula. A fault in mode 5 gives the wrong cooling rate, interior temperature and lid thickness. A fault in modes 1 and 4 gives the wrong `T_magma`, so the atmosphere warms or cools although the mantle does not change. With a flux that follows the surface, a fault makes a coupled run swing or gives it the wrong heat loss. The first 3 cases check mode 5, the next 3 the surface node of modes 1 and 4, and the last 4 the flux that follows the surface.

The cases with a prescribed surface temperature use the constant-properties mode: thermal conductivity $k$ = 4 W/m/K, density $\rho$ = 4000 kg/m³ times heat capacity $c_p$ = 1000 J/kg/K, $\rho c_p$ = 4 × 10⁶ J/m³/K, so the thermal diffusivity is $\kappa = k / (\rho c_p)$ = 10⁻⁶ m²/s. The outer radius is 6371 km, the mesh is uniform in radius, no heat crosses the bottom of the shell, and the floor of the eddy diffusivity (`kappah_floor`) is 0. The tests drive the solver's own right-hand side with SciPy, so they test the same code a run uses.

## A heated shell in steady state

**Why this check exists.** The surface face could use a wrong rule: conduction over a full cell in place of a half cell, an entropy difference over the half cell in place of the temperature difference, or $c_p/T$ of the top cell in place of the surface node. A heated shell then settles at the wrong temperatures. With a full-cell face the temperature error falls only as $N^{-1}$; the other two keep the $N^{-2}$ decrease but give a top-cell error 3.4 and 5.9 times larger, and the test sees all three.

**What it tests.** A mantle shell from 3480 km to 6371 km radius is heated uniformly, $H$ = 3.4 × 10⁻¹³ W/kg, with the surface held at $T_s$ = 1000 K and convection off. The test finds the steady state, where heating and heat loss balance, on 50, 100 and 200 cells. It checks the surface heat flux and the temperature in every cell.

**How we know the right answer.** Conduction with uniform heating $H$ \[W/kg\] in a sphere or spherical shell has the general steady solution $T = -\rho H r^2 / (6k) + c_1 / r + c_2$ (Turcotte & Schubert (2014)[^cite-turcotte2014], section 4.9, eq. 4.40, p. 177). Choosing the constants for no flux at the inner radius $r_\mathrm{in}$ and $T_s$ at the outer radius $r_\mathrm{out}$ gives the shell form

$$T(r) = T_s + \frac{\rho H}{6k}\left(r_\mathrm{out}^2 - r^2\right) + \frac{\rho H r_\mathrm{in}^3}{3k}\left(\frac{1}{r_\mathrm{out}} - \frac{1}{r}\right),$$

and all heat made in the shell leaves through the surface: the surface heat flux is $F_\mathrm{top} = \rho H (r_\mathrm{out}^3 - r_\mathrm{in}^3) / (3 r_\mathrm{out}^2)$ \[W/m²\]. The solver uses exact shell volumes, so this flux holds on every grid. The temperature error of a second-order scheme falls as $N^{-2}$, with $N$ the number of cells.

**Why it matters.** The interior temperature of a run with a fixed surface temperature depends on how the surface face converts the temperature difference into a flux.

![Steady temperature of the heated shell against the closed form, and N squared times the temperature error against N](../assets/validation/bc5_steady_heated_shell.svg#only-light){ width="80%" }
![Steady temperature of the heated shell against the closed form, and N squared times the temperature error against N](../assets/validation/bc5_steady_heated_shell_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Top: the temperature against radius from the closed form (line) and from Aragog on 50 cells (dots); the dots lie on the line. Bottom: $N^2$ times the largest temperature error, divided by the temperature rise at the inner radius; a horizontal line means the error falls as $N^{-2}$.

??? info "Test details"
    - Reference: Turcotte & Schubert (2014), section 4.9, eq. 4.40 (p. 177), with the constants for zero flux at the inner radius.
    - Tolerance: surface flux to a relative 10⁻⁸ on each grid; temperature error with order 2.0 ± 0.2 between 50, 100 and 200 cells; $N^2$ times the top-cell error at 0.159 of the temperature rise at the inner radius to 10 % on each grid (a pin of this scheme, measured at 0.1586, 0.1585 and 0.1585).
    - Discrimination: the surface flux checks the energy balance and holds for any face rule. A full-cell face drops the order to 1.00 (largest error on 50 cells 1.8 % of the rise, against 0.01 % with the half cell). An entropy difference over the half cell and $c_p/T$ of the top cell keep order 2 but give $N^2$ times the top-cell error 0.55 and 0.94, outside the pin.
    - Test id: `tests/test_entropy_bc5_validation.py::test_the_steady_heated_shell_matches_the_closed_form`
    - Command: `pytest tests/test_entropy_bc5_validation.py -k steady_heated` (add `--validation-plots` to write the plot pair)

## Cooling below a fixed surface temperature

**Why this check exists.** A wrong surface face also gives a wrong heat flux while the mantle cools, not only in steady state. This case follows the flux through time; a full-cell face turns the early flux error from +4.6 × 10⁻³ to −4.7 × 10⁻³, and the test sees it.

**What it tests.** A shell 25 km thick, divided into 400 cells (62.5 m each), starts at $T_i$ = 1100 K everywhere. Its surface is held at $T_s$ = 1000 K, and convection is off. The test records the surface flux at 16 times $t$ from 5.3 × 10¹⁰ s to 7.5 × 10¹² s (about 1700 to 240,000 years).

**How we know the right answer.** A half space that starts at $T_i$, with its surface held at $T_s$, loses heat at the rate $F(t) = k (T_i - T_s) / \sqrt{\pi \kappa t}$ (Turcotte & Schubert (2014)[^cite-turcotte2014], section 4.15, eq. 4.116, p. 189). The shell differs from a half space in 3 small ways:

- The grid error of the flux is about $0.063\,(h/\delta)^2$, with $h$ the cell size and $\delta = \sqrt{\kappa t}$ the depth of the cooled layer: 4.64 × 10⁻³ at the first time and 3.3 × 10⁻⁵ at the last. The coefficient 0.063 comes from a finite-volume solution with the same half-cell face and a temperature-based scheme, outside this repository, so the check of the signed error below is a pin of this scheme at $h$ = 62.5 m, not an independent reference.
- The curvature of the shell lowers the flux by $\sqrt{\pi \kappa t} / r_\mathrm{out}$, at most 7.6 × 10⁻⁴.
- The bottom of the shell lies more than 9 cooled-layer depths down, so the shell never feels it.

**Why it matters.** The cooling of the lid below a fixed surface temperature sets how fast a stagnant-lid planet loses heat.

![Surface heat flux against time compared with the half-space solution, and the relative difference](../assets/validation/bc5_half_space_cooling.svg#only-light){ width="80%" }
![Surface heat flux against time compared with the half-space solution, and the relative difference](../assets/validation/bc5_half_space_cooling_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Top: the surface flux against time on log axes, from the half-space solution (line) and from Aragog (dots). Bottom: the relative difference, with the tolerance as dashed lines; the points stay between them.

??? info "Test details"
    - Reference: Turcotte & Schubert (2014), section 4.15, eq. 4.116 (p. 189).
    - Tolerance: relative 10⁻² at every output time (sum of the estimates above: below 5.5 × 10⁻³); the signed error within 5 × 10⁻⁴ of the sum of the grid and curvature estimates.
    - Discrimination: the signed error follows the sum of the grid and curvature estimates to 5 × 10⁻⁴ (6.7 × 10⁻⁵ in the run); a full-cell face misses it by 9.3 × 10⁻³.
    - Test id: `tests/test_entropy_bc5_validation.py::test_cooling_below_a_fixed_surface_temperature_follows_the_half_space_flux`
    - Command: `pytest tests/test_entropy_bc5_validation.py -k half_space` (add `--validation-plots` to write the plot pair)

## Grid convergence with convection

**Why this check exists.** With convection on, the entropy gradient at the surface node also enters the mixing-length flux. This check shows that the steady solution with convection converges at the rate of the scheme and keeps the energy balance. It does not separate the wrong surface rules of the first case, which keep order 2 here too; the first case catches them.

**What it tests.** The heated shell of the first case, with mixing-length convection at a viscosity of 10²¹ Pa s and the mixing length 0 at both boundaries (`nearest_boundary`, the profile mode 5 accepts). The test runs it to steady state on 100, 200 and 400 cells. It compares the mean temperature and the temperature at 5 fixed radii between the grids.

**How we know the right answer.** For a second-order scheme the difference between two grids falls by a factor of 4 each time the cells are halved. From 3 grids, Richardson extrapolation estimates the value on an infinitely fine grid. The surface flux needs no extrapolation: in steady state it equals the total heating divided by the surface area on every grid. Before the check the test asserts that the surface boundary layer (the depth where the temperature reaches 90 % of its rise at mid-mantle) spans at least 8 cells, so that the finest grid resolves it.

**Why it matters.** Most runs use convection; this check covers the part of the surface flux that conduction alone does not test.

![Steady temperature of the convecting shell, and N squared times the error of the mean temperature](../assets/validation/bc5_convecting_shell_convergence.svg#only-light){ width="80%" }
![Steady temperature of the convecting shell, and N squared times the error of the mean temperature](../assets/validation/bc5_convecting_shell_convergence_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Top: the steady temperature against radius on 400 cells. Bottom: $N^2$ times the error of the mean temperature against its Richardson value, divided by the temperature rise; a horizontal line means second-order convergence. The Richardson value comes from the 200- and 400-cell grids, so those 2 points lie at the same height by construction; the 100-cell point tests the order.

??? info "Test details"
    - Reference: the convergence order of the scheme and Richardson extrapolation; the steady surface flux from the energy balance.
    - Tolerance: order 2.0 ± 0.4 for the mean temperature and the 5 fixed-radius temperatures; the 400-cell values within 10⁻³ of the temperature rise from their extrapolation; surface flux to a relative 10⁻⁸; boundary layer at least 8 cells wide on 400 cells.
    - Discrimination: none for the face rule. The entropy difference over the half cell and $c_p/T$ of the top cell pass this case (measured); the first case catches them.
    - Test id: `tests/test_entropy_bc5_validation.py::test_the_convecting_shell_converges_with_second_order`
    - Command: `pytest tests/test_entropy_bc5_validation.py -k convecting` (add `--validation-plots` to write the plot pair)

## A top cell of constant entropy over cooling cells

**Why this check exists.** The surface temperature could follow the cell below the top one. This happens if the line through the entropies of the top 2 cells is extended to the surface while only the lower cell cools. The atmosphere would then read a rising `T_magma` above a cooling mantle.

**What it tests.** A mantle column of 23 cells starts at the entropy $S$ = 3300 J/kg/K everywhere, which is partly molten at the top cell centre (3.0 GPa, melt fraction 0.62) and liquid at the surface. Every cell below the top one then loses heat, so that its entropy falls by 5 × 10⁻³ J/kg/K per year. The top cell exchanges no heat: there is no surface flux and no conduction, and convection stops because the layer below is stable. The test runs the solver for 8 durations up to 2000 years on the SPIDER P-S test tables and reads `T_magma`.

**How we know the right answer.** At fixed pressure the temperature changes only with the entropy, $dT = (T/c_p)\,dS$, with $c_p$ the heat capacity. The top cell keeps its entropy, so its surface keeps its temperature.

**Why it matters.** Such a stable layer forms in coupled runs when melt and crystals separate below the top cell. The surface temperature then sets the heat loss of the planet.

![Entropy change of the top 2 cells, and warming of the surface in Aragog and with an extended line, against time](../assets/validation/surface_node_stable_layer.svg#only-light){ width="80%" }
![Entropy change of the top 2 cells, and warming of the surface in Aragog and with an extended line, against time](../assets/validation/surface_node_stable_layer_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the time in years. Top: the entropy change $\Delta S$ since the start. The top cell stays at 0 and the cell below falls. Bottom: the change $\Delta T$ of the surface temperature. The Aragog points must stay at 0; their tolerance of 10⁻³ K is too small to see. The dashed curve ("extrapolated") is the surface temperature from the extended line. It is 0.85 K too warm after 2000 years.

??? info "Test details"
    - Reference: closed form, $dT = (T/c_p)\,dS$ at fixed pressure with $dS = 0$.
    - Tolerance: 10⁻³ K at each of the 8 durations; entropy of the top cell constant to 10⁻⁶ J/kg/K.
    - Discrimination: the extended line misses the target by $D\,T/c_p$ (checked to 1 %), with $D$ the entropy change of that line from the top cell centre to the surface. The miss is at least 0.1 K, 100 times the tolerance.
    - Test id: `tests/test_top_node_validation.py::test_the_surface_keeps_its_temperature_while_the_cell_below_cools`
    - Command: `pytest tests/test_top_node_validation.py -k cell_below_cools` (add `--validation-plots` to write the plot pair)

## A coupled run with a stable layer

**Why this check exists.** The case above uses a made-up cooling rate. In a coupled run the melt and the crystals separate, the atmosphere changes the flux, and the mesh follows the mass. This case shows that the rule also holds there.

**What it tests.** A PROTEUS run of an Earth-mass planet at 1 au from its star develops a stable layer below its top cell between 565,594 and 569,594 years. The run was repeated from the first of these times for 34,400 years with 2 builds of Aragog. Both builds take the cell masses from the planet structure, and in both a cell gives away only a phase that it holds when melt and crystals separate. The builds differ only in the surface node: one follows the rule, the other extends the line through the top 2 cells. The test reads the stored entropy of all 79 cells of both runs. It builds the mesh of the run and the part of its entropy tables near the surface, and computes the surface temperature with the Aragog functions.

**How we know the right answer.** The surface must change its temperature as the top cell does at the surface pressure, $T(P_s, S)$ with $S$ the entropy of the top cell.

**Why it matters.** The atmosphere module reads this temperature in each step, so an error here changes the heat loss of the planet.

**What this check does not show.** The test takes the stored entropy and checks the surface temperature that follows from it. It does not check the solver that made the entropy.

![Change of the surface temperature in 2 coupled runs from the same start, and of the temperature of the top cell, against time](../assets/validation/surface_node_coupled_run.svg#only-light){ width="80%" }
![Change of the surface temperature in 2 coupled runs from the same start, and of the temperature of the top cell, against time](../assets/validation/surface_node_coupled_run_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The change of the surface temperature since the start. The Aragog points must lie on the crosses, which show the top cell. The dashed curve ("extrapolated") is the run with the extended line. Its surface is 2.8 K warmer at the end, although its top cell is 0.01 K colder than at the start.

The energy balance of the solver closed to rounding in both runs. Its stored residual, summed over the 9 rows after the start, is 1.1 × 10¹³ J with the rule and 1.2 × 10¹³ J with the extended line, for a heat loss of 1.1 × 10²⁹ J. The PROTEUS column `E_residual_cons_J` compares the heat content at the start and the end of each call with the integrated powers, so it also holds the errors of the time integration ([Energy diagnostics](../Explanations/energy_diagnostics.md#why-two-diagnostics)). Over the same span it changes by -4.9 × 10²¹ J with the rule and by -0.8 × 10²¹ J with the line, 4 × 10⁻⁸ and 8 × 10⁻⁹ of the heat loss.

??? info "Test details"
    - Reference: $T(P_s, S)$ of the top cell from the entropy tables of the run (PALEOS MgSiO₃).
    - Tolerance: 0.1 K for the change of the surface temperature; 10⁻³ K between the computed surface temperature and the `T_magma` of each run.
    - Energy (stored values, not a new solve): the summed solver residual with the rule is not larger than with the line, and that is below 10⁻¹⁵ of the heat loss.
    - Discrimination: the run with the extended line leaves the top cell by more than 0.1 K in every row after the start.
    - Builds: the line is commit [51f62b37](https://github.com/FormingWorlds/aragog/commit/51f62b37a2a65e3af4fcf518ac56cc2e552b9c0d); the rule is the same commit merged with the rule for the surface node, [5c03d511](https://github.com/FormingWorlds/aragog/commit/5c03d5110164d2846979c6b67b85a82311697498).
    - Data: `tests/validation/data/surface_node_stable_layer_run.npz`, with its provenance beside it.
    - Test id: `tests/test_top_node_validation.py::test_the_surface_of_a_coupled_run_follows_its_top_cell`
    - Command: `pytest tests/test_top_node_validation.py -k coupled_run` (add `--validation-plots` to write the plot pair)

## A conductive shell in radiative balance

**Why this check exists.** The rule for the surface node assumes that the top cell mixes. This case measures the error where the cell only conducts, so that a user knows its size. An error that does not shrink with the cell would show a fault in the rule.

**What it tests.** A solid shell 250 km thick has the same temperature everywhere, 1600 K, and radiates as a grey body (mode 1) to surroundings of 1600 K. The exact surface temperature is 1600 K and no heat flows. The test puts this state on 4, 8, 16 and 32 cells and reads the temperature of the surface node.

**How we know the right answer.** Along an isotherm the entropy rises upwards by $dS/dr = \alpha g$, with $\alpha$ = 4 × 10⁻⁵ 1/K the thermal expansivity and $g$ = 9.81 m/s² the gravity. A surface at the entropy of the top cell, whose centre lies at the depth $L$, is therefore at $T \exp(-\alpha g L / c_p)$, with $c_p$ = 1000 J/kg/K. The tables of this case have constant $\alpha$, $c_p$ and density, so this law is exact.

**Why it matters.** It gives the size of the error in an old, solid planet close to radiative balance.

![Error of the surface temperature against the depth of the top cell centre, with the exact law](../assets/validation/surface_node_conductive_shell.svg#only-light){ width="80%" }
![Error of the surface temperature against the depth of the top cell centre, with the exact law](../assets/validation/surface_node_conductive_shell_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The vertical axis is the surface temperature minus 1600 K, whose true value is 0; the horizontal axis is the depth $L$ of the top cell centre. The line ("exact law") is the error that the rule must give, and the Aragog points must lie on it. They approach 0 as the cells get smaller. The open squares are the surface from a line through the top 2 cells, which is exact in this state.

**Known limit.** The surface is 19.5 K too cold for $L$ = 31.25 km. The error halves with the cell. It needs a surface flux below about 0.003 W/m²; at larger fluxes the entropy falls towards the surface. A cold surface in mode 1 also takes up heat: 17.8 kW/m² at the start on 4 cells. After 100 yr the surface is back at 1600 K to 10⁻³ K, 0.15 W/m² still flows in, and the top cell stays 19.7 K too warm.

The error is larger when heat flows into the shell. A second test puts 0.1 W/m² into the outer 100 km of the same shell for 10⁵ yr. Heat conducted into a half space raises its surface by $2 F \sqrt{\kappa t / \pi} / k$, 50.1 K here, with $k$ = 4 W/m/K the conductivity and $\kappa = k / (\rho c_p)$ the diffusivity. This follows from the half-space flux above by superposition. The surface node is 11.8, 6.1 and 3.1 K too cold on cells of 1000, 500 and 250 m. This error halves with the cell and stays below $F \Delta r / (2 k)$, with $\Delta r$ the cell width, plus the error of the isothermal shell.

??? info "Test details"
    - Reference: closed form $T \exp(-\alpha g L / c_p)$ for an isothermal hydrostatic shell with constant properties.
    - Tolerance: 1 % of the error on each grid; ratio of the errors 2.00 ± 2 % for each halving of the cell.
    - Discrimination: a line through the top 2 cells gives the shell temperature to 0.01 K, outside the tolerance of the law by a factor of at least 90.
    - Test id: `tests/test_top_node_validation.py::test_a_conductive_shell_in_radiative_balance_has_a_cold_surface_of_first_order`
    - Heat into the shell: `tests/test_top_node_validation.py::test_heat_into_a_conductive_shell_leaves_a_cold_surface_of_first_order`; half space with a constant flux, by superposition from Turcotte & Schubert (2014), eq. 4.116 (p. 189); ratio of the errors between 1.8 and 2.1 for each halving of the cell
    - Command: `pytest tests/test_top_node_validation.py -k conductive_shell` (add `--validation-plots` to write the plot pair)

## Note: the melt of the next 4 cases

The next 4 cases use entropy tables of a melt with a heat capacity $c_p$ = 1000 J/kg/K, a density of 4000 kg/m³ and no thermal expansion, so that $T$ = 2000 K $\exp[(S - 2000\ \mathrm{J/kg/K}) / c_p]$ with $S$ the specific entropy. Unless a case says otherwise, the layer is a top cell 40 km thick below a radius of 6371 km, with convection and conduction off. Its heat capacity per surface area is $C$ = 1.59 × 10¹¹ J/m²/K. The calls run through the `solve()` of the solver with CVODE.

## A layer that goes to balance

**Why this check exists.** In mode 4 the flux can [follow the surface within a call](../Explanations/surface_flux_slope.md). A slope with the wrong sign, or a law that acts only while the surface cools, would drive the surface away from its balance. A slope that is lost on the way to the solver gives the held flux, which passes the balance in a long call.

**What it tests.** The top cell of a mantle column loses heat to an atmosphere with the flux $F = \lambda (T - T_b)$. Here $T$ is the surface temperature \[K\], $T_b$ = 2000 K the temperature of balance and $\lambda$ = 100 W/m²/K the slope of the atmosphere. Conduction and convection are off, so the top cell is 1 mixed layer. It starts 10 K above and 10 K below balance. Each call gets the slope $s = r\lambda$ with $r$ = 0.35, 0.6, 1 and 2.25, and lasts $x$ = 0.5, 2, 5 or 20 response times. The response time is $\tau = C/\lambda$, with $C$ the heat capacity of the layer per surface area \[J/m²/K\]. The test reads the distance to balance after the call.

**How we know the right answer.** The layer obeys $C\,dT/dt = -F_\mathrm{top}$, with the flux $F_\mathrm{top}$ on the line that the solver gets. The solution is a closed formula: the distance to balance changes by the factor $1 - (1 - e^{-r x}) / r$.

**Why it matters.** This factor decides if a coupled run comes to rest near balance or swings.

![Distance to balance after a call over the distance before it, against the length of the call in response times, for 4 slopes and for a held flux](../assets/validation/surface_flux_slope_layer.svg#only-light){ width="80%" }
![Distance to balance after a call over the distance before it, against the length of the call in response times, for 4 slopes and for a held flux](../assets/validation/surface_flux_slope_layer_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the length of the call in response times. The vertical axis is the distance to balance after the call, divided by the distance before it. The lines are the formula, and the points are Aragog; the test asserts that they agree. A value of 0 is balance. Below 0 the surface has passed its balance, and below -1 it is further away than before, so the surface swings. The dashed line is a held flux.

??? info "Test details"
    - Reference: closed form $1 - (1 - e^{-r x}) / r$.
    - Tolerance: 10⁻³ in the factor (largest error 3 × 10⁻⁵).
    - Also checked: the same line given at a reference temperature 5 K above the start gives the same end; the NumPy and the JAX right-hand sides.
    - Discrimination: a held flux and a slope of the other sign miss each factor by more than 0.04, 40 times the tolerance.
    - Test id: `tests/test_surface_flux_slope_validation.py::test_a_mixed_layer_goes_to_balance_by_the_exact_factor`
    - Command: `pytest tests/test_surface_flux_slope_validation.py -k mixed_layer` (add `--validation-plots` to write the plot pair)

## A conducting column at its longest stable step

**Why this check exists.** In a real mantle the top cell gets heat from below, and the surface node is not the top cell. Where the entropy falls towards the surface, the node is on the line through the top 2 cells. A law that reads another temperature than the atmosphere passes the case of 1 layer, but in a column it can swing.

**What it tests.** A column of 40 cells of 100 m conducts heat ($k$ = 4 W/m/K), and its surface loses heat to a linear atmosphere with the slope $\lambda$. Each call lasts a fixed time of 1 or 10 diffusion times of a cell ($\Delta z^2/\kappa$, with $\Delta z$ the cell width and $\kappa$ the thermal diffusivity). A third set has conduction switched off and calls of 1 diffusion time; the table below lists it as 0. The test varies $\lambda$, so that a call spans a chosen number of response times $C/\lambda$ of the top cell.

The column runs with a warmer top cell, where the surface node is the top cell. It also runs with a colder top cell, where the node is $1.5\,T_1 - 0.5\,T_2$, with $T_1$ the temperature of the top cell and $T_2$ that of the cell below. The test starts Aragog with the temperature pattern that has the lowest factor and reads this pattern after the call.

**How we know the right answer.** For small changes the column is a linear system. The matrix exponential of 40 cells with equal heat capacity gives its state after each call. The test runs Aragog with and without the pattern and compares the difference of the 2 runs with the matrix. This matrix differs from Aragog in 2 points. Aragog draws the line through the entropies and not the temperatures; the cells differ by 1 K, so this moves the surface node by less than 0.001 K. The cells of Aragog lie on a sphere, so their heat capacities differ by 0.12 % over the column. The lowest eigenvalue of this matrix is the factor of the pattern that swings most. Where it is -1, the call has its longest stable length.

**Why it matters.** With the true slope each call length is stable. The case shows how much smaller the slope can be: with half of the true slope the column is stable for calls of 20 response times, and with 0.4 it is not.

![Lowest factor of a call against its length in response times of the top cell, for a held flux and 3 slopes](../assets/validation/surface_flux_slope_column.svg#only-light){ width="80%" }
![Lowest factor of a call against its length in response times of the top cell, for a held flux and 3 slopes](../assets/validation/surface_flux_slope_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the length of a call divided by the response time of the top cell. The call lasts 1 diffusion time, and the slope of the atmosphere changes along the axis. The vertical axis is the lowest factor of the exact matrix, for the node on the line. Below the dotted line at -1 the surface swings and the swing grows. The 2 points mark where a held flux and 0.4 times the true slope reach -1. There the test asserts that the pattern in Aragog changes by the factor -1.

| Longest stable call in response times | 0 | 1 | 10 diffusion times |
|---|---|---|---|
| Held flux, node is the top cell | 2.000 | 2.233 | 4.465 |
| Held flux, node on the line | 1.333 | 1.567 | 3.798 |
| 0.4 times the true slope, node is the top cell | 4.024 | 5.798 | 15.13 |
| 0.4 times the true slope, node on the line | 2.682 | 4.433 | 13.84 |

??? info "Test details"
    - Reference: matrix exponential of the 40 cells with the same surface node.
    - Tolerance: 10⁻³ of the pattern in each cell, Aragog against the matrix; the longest stable calls of the matrix are pinned to 0.2 %.
    - Right-hand sides: JAX for all cases. The calls of 1 diffusion time and 20 response times with half of the true slope also run on NumPy.
    - Discrimination: a law that reads the top cell under an atmosphere that reads the line gives a factor of size 1.53 with half of the true slope and calls of 20 response times, so it grows.
    - Test id: `tests/test_surface_flux_slope_validation.py::test_a_conducting_column_is_stable_up_to_the_exact_step`
    - Command: `pytest tests/test_surface_flux_slope_validation.py -k conducting_column` (add `--validation-plots` to write the plot pair)

## The heat of a long call

**Why this check exists.** A slope that is too large keeps the surface calm, so no swing shows the fault. The mantle then loses too little heat, and the planet cools too slowly. A heat integral that books the flux value of the call in place of the flux that the solver used would also be wrong.

**What it tests.** The layer of [the case above](#a-layer-that-goes-to-balance) starts at 2200 K under the atmosphere $F = F_0 + \lambda (T - 2200\ \mathrm{K})$, with $F_0$ = 2 × 10⁴ W/m² and $\lambda$ = 100 W/m²/K. Calls of 0.5, 2, 5 and 20 response times get 0.5, 1, 2 and 8 times the true slope. The test compares the heat integral of each call with the exact heat. 4 more tests vary this setup:

- **Curved atmosphere.** $F = a T^7 - F_\mathrm{in}$ with $a$ = 10⁻¹⁹ W/m²/K⁷ and the absorbed flux $F_\mathrm{in}$ = 3000 W/m², in 1 call from 2100 K. The line misses 2.2, 16.6, 35.0 and 46.9 % of the heat for calls of 0.5, 2, 5 and 20 response times. In these calls the exact surface falls by 101, 259, 382 and 471 K. This is the error of a straight line, and Aragog must give it.
- **Shorter calls.** The same atmosphere over 8 response times in 16, 32 and 64 calls. With the true slope the error of the heat falls with the square of the call length. With the slope $4\,(a T^7) / T$ of a black body with the same emission it falls only in proportion.
- **Near balance.** A layer of 5 × 10¹¹ J/m²/K starts at 2000 K under $F = \lambda\,(T - 1990\ \mathrm{K})$ with $\lambda$ = 8 W/m²/K. In 10 calls of 1000 years its mean heat loss is 15.742 W/m².
- **Constant loss.** The first layer loses 280 W/m² from 1490 K over 4000 years, with the slope 0, as at the radiation limit of a steam atmosphere. With the black body slope it loses 24.7 % less.

**How we know the right answer.** The linear atmosphere gives the mean flux $F_0 (1 - e^{-x}) / x$ in closed form, with $x$ the call length in response times. With $r$ times the true slope Aragog must give the same formula at $r x$. The curved atmosphere is integrated by SciPy with a relative tolerance of 10⁻¹².

**Why it matters.** The heat loss sets the time to each melt fraction of a magma ocean.

![Error of the heat lost in a call against its length in response times, for 4 slopes and for a held flux](../assets/validation/surface_flux_slope_heat.svg#only-light){ width="80%" }
![Error of the heat lost in a call against its length in response times, for 4 slopes and for a held flux](../assets/validation/surface_flux_slope_heat_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the length of the call in response times. The vertical axis is the error of the heat that the layer loses in the call, in percent. The lines are the closed formula, and the points are Aragog; the test asserts that they agree. Only the true slope has no error at each length. Half of the slope loses up to twice the heat, and 8 times the slope only an eighth. The dashed line is a held flux. The plot shows the linear atmosphere; the 4 other tests are not in it.

??? info "Test details"
    - Reference: closed forms, and a tight SciPy integration for the curved atmosphere.
    - Tolerance: 0.1 % of the heat of each call; 0.15 percentage points on the errors of the curved atmosphere; order 1.8 to 2.2 with the true slope and 0.8 to 1.2 with the black body slope; 0.01 W/m² for the 10 calls near balance; 0.1 % for the constant heat loss.
    - Discrimination: from 2 response times on, 0.5, 2 and 8 times the slope miss the exact heat by more than 40 %. Near balance the mean of the flux values at the call starts is off by 4.3 W/m², a held flux by 0.088, half of the slope by 0.059 and 2 times the slope by -0.244.
    - Test ids: `tests/test_surface_flux_slope_validation.py::test_the_heat_of_a_long_step_is_exact_with_the_true_slope`, `::test_1_long_step_under_a_steep_atmosphere_loses_the_heat_of_the_straight_line`, `::test_the_error_of_the_heat_falls_with_the_square_of_the_step`, `::test_10_steps_lose_the_heat_of_the_closed_case`, `::test_a_slope_of_0_keeps_a_constant_heat_loss`
    - Command: `pytest tests/test_surface_flux_slope_validation.py -k heat` (add `--validation-plots` to write the plot pair)

## A fall of 1100 K in 1 request

**Why this check exists.** A hot magma ocean loses heat fast, and a caller can ask for a call in which its surface falls by many hundred kelvins. The straight line then ends far from the flux of the atmosphere. The cap on the change of the surface temperature must end the call before this happens.

**What it tests.** The layer radiates as a black body, $F = \sigma T^4$ with $\sigma$ the Stefan-Boltzmann constant, from 2800 K. Each call gets this flux and the slope $4\sigma T^3$, both at its start temperature $T$. The caller asks for the time in which it cools to 1700 K, 4.7 years. With `surface_temperature_step_cap` = 100 K each call but the last ends early, and the caller asks again for the rest of the time. The test follows the temperature, the heat and the lowest flux of each call.

**How we know the right answer.** The cooling law is a closed formula, $t = C\,(T^{-3} - T_0^{-3}) / (3\sigma)$, with $T_0$ the start temperature.

**Why it matters.** The first years of a magma ocean have the largest heat loss. An error there moves each later time.

![Surface temperature against time for a black body: exact law, calls with a cap of 100 K, and 1 call without a cap](../assets/validation/surface_flux_slope_limit.svg#only-light){ width="80%" }
![Surface temperature against time for a black body: exact law, calls with a cap of 100 K, and 1 call without a cap](../assets/validation/surface_flux_slope_limit_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the time in years and the vertical axis the surface temperature. The line is the exact law. The points are the ends of the calls with the cap of 100 K. The test asserts that the last point lies within 5 K of the line. The dashed line joins the start and the end of 1 call without a cap, which ends 407 K too warm.

??? info "Test details"
    - Reference: closed form of the cooling of a black body.
    - Tolerance: 5 K at the end and 0.5 % of the heat (2.4 K and 0.22 % in the run, with 11 calls); the lowest flux of each call is above 0; the heat integral equals the heat that the layer lost to 10⁻⁵; no call changes the surface by more than the cap plus 10⁻³ K.
    - Discrimination: without a cap the end is 407 K too warm and 37 % of the heat is missing. A cap of 200 K misses 8.9 K and 0.81 %. A held flux with the cap of 100 K ends 41 K too cold.
    - Test id: `tests/test_surface_flux_slope_validation.py::test_a_black_body_cools_by_1100_k_in_1_requested_step`
    - Command: `pytest tests/test_surface_flux_slope_validation.py -k black_body_cools` (add `--validation-plots` to write the plot pair)

## Note: stagnant-lid benchmark states

This comparison is not a test of this repository, so it is not one of the numbered cases above. Stagnant-lid scaling benchmarks hold the surface at 273 K, and the tools that make them set the half-cell conduction $k (T_{N-1} - T_s) / (\Delta r / 2)$ through the surface outside the solver. A run outside this repository on 8 stored benchmark states (5 of an internal-heating benchmark, 3 of a yield-stress benchmark), with `outer_boundary_condition = 5` and the eddy-diffusivity floor off as in the benchmarks, gives the numbers below:

- the same surface flux on all 8 states, to a relative $1.3 \times 10^{-16}$;
- states that are not exactly steady with the surface node at 273 K: largest rate $3.4 \times 10^{-5}$ J/kg/K/yr, against at most $3.4 \times 10^{-11}$ with the flux of the tools;
- steady runs of the internal-heating benchmark whose interior temperature moves by up to $2.5 \times 10^{-4}$ (relative).

No test in this repository asserts these numbers yet.

[^cite-turcotte2014]: D. L. Turcotte, G. Schubert, *[Geodynamics](https://doi.org/10.1017/CBO9780511843877)*, 3rd edition, Cambridge University Press, 2014. [SciX](https://scixplorer.org/abs/2014geod.book.....T/abstract).
