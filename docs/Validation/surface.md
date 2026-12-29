# Surface boundary

## What this page checks

This page checks how Aragog treats the surface of the mantle. With `outer_boundary_condition = 5` the surface is held at a fixed temperature, and the solver works out how much heat leaves through it. With modes 1 and 4 the solver sets the heat flux, and the surface temperature follows from the top 2 cells ([Surface boundary conditions](../Explanations/surface_bc.md)). Validation here means that we run Aragog on a case where the right answer is known, from a textbook solution, a convergence law or a closed formula. A fault in mode 5 would give the wrong cooling rate, interior temperature and lid thickness. A fault in modes 1 and 4 would give the wrong `T_magma`, which the atmosphere module reads, and so warm or cool the atmosphere although the mantle does not change. The first 3 cases check mode 5 and the last 3 check modes 1 and 4. Each says why the check exists, what it tests, how we know the right answer and why it matters, then shows a plot and the test details.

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

**Why this check exists.** With convection on, the mixing-length flux acts inside the mantle; at the surface node it is 0, because mode 5 needs a surface mixing length of 0. This check shows that the steady solution with convection converges at the rate of the scheme and keeps the energy balance. It does not separate the wrong surface rules of the first case, which keep order 2 here too; the first case catches them.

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

## Note: stagnant-lid benchmark states

This comparison is not a test of this repository, so it is not one of the numbered cases above. Stagnant-lid scaling benchmarks hold the surface at 273 K, and the tools that make them set the half-cell conduction $k (T_{N-1} - T_s) / (\Delta r / 2)$ through the surface outside the solver. A run outside this repository on 8 stored benchmark states (5 of an internal-heating benchmark, 3 of a yield-stress benchmark), with `outer_boundary_condition = 5` and the eddy-diffusivity floor off as in the benchmarks, gives the numbers below:

- the same surface flux on all 8 states, to a relative $1.3 \times 10^{-16}$;
- states that are not exactly steady with the surface node at 273 K: largest rate $3.4 \times 10^{-5}$ J/kg/K/yr, against at most $3.4 \times 10^{-11}$ with the flux of the tools;
- steady runs of the internal-heating benchmark whose interior temperature moves by up to $2.5 \times 10^{-4}$ (relative).

No test in this repository asserts these numbers yet.

[^cite-turcotte2014]: D. L. Turcotte, G. Schubert, *[Geodynamics](https://doi.org/10.1017/CBO9780511843877)*, 3rd edition, Cambridge University Press, 2014. [SciX](https://scixplorer.org/abs/2014geod.book.....T/abstract).
