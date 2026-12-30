# Separation flux

## What this page checks

This page checks the separation flux: the melt and the crystals that move past each other between 2 cells of a mush, and the latent heat that moves with them ([Settling of crystals](../Explanations/separation_flux.md)). Where the melt is lighter than the crystals, as in all plots of this page, the melt rises and the crystals sink.
The closed column tests whether the temperature limit prevents separation from heating the warmer cell.
If this part were wrong, a mush could take crystals out of a melt that has none, and the latent heat would warm the clear melt from below.
The surface of a magma ocean in a PROTEUS run could then heat up while the planet loses heat, and the magma ocean would freeze at the wrong rate.
Each case below says why the check exists, what it tests, how we know the right answer and why it matters; then it shows a plot and the test details.

## Symbols and terms

- $x$ is the melt fraction of a cell, from 0 (solid) to 1 (clear melt). It is $g = (S - S_\mathrm{sol})/(S_\mathrm{liq} - S_\mathrm{sol})$ limited to $[0, 1]$, with $S$ the entropy of the cell and $S_\mathrm{sol}$ and $S_\mathrm{liq}$ the solidus and liquidus entropies at its pressure.
- $j(x)$ is the flux law at the pressure of a face: the mass flux of rising melt against sinking crystals, in kg m$^{-2}$ s$^{-1}$.
- The flux at the face state takes $j$ at 1 melt fraction per face, that of the entropy between the 2 cells (for 2 mush cells at equal pressure the mean of their melt fractions), and weights it with the cell below, as SPIDER does ([Aragog vs SPIDER](../Explanations/spider_comparison.md#separation-flux)). Some cases compute it on the same state as the case to compare with; SPIDER itself does not run.
- The [freezing column](#a-freezing-column-converges-to-its-exact-solution) and the [thermal equilibrium test](#thermal-equilibrium-in-a-closed-column) prescribe their own flux laws. All other cases use the drag viscosity of the mixture and crystals of 1 mm radius.

## Thermal equilibrium in a closed column

**Why this check exists.** Equal heat lost and gained by two cells can hide heat transfer from cold to hot rock.

**What it tests.** A column 51.2 km high starts at a uniform melt mass fraction of 0.47. The only heat transfer is by separation. Neither end lets mass or heat through. We compare the [temperature limit](../Explanations/separation_flux.md#direction-of-the-heat-flux) with unrestricted transfer. We also reverse the column and the prescribed flow together.

**How we know the right answer.** Let $x$ be melt mass fraction and $T_{\rm sol}$ the temperature at which melting starts. In each cell at fixed pressure let $T=T_{\rm sol}+Wx$, with $W=667$ K. Let $h$ denote specific enthalpy in J/kg. For a constant entropy of fusion $\Delta s$ in J kg$^{-1}$ K$^{-1}$, integration of $dh=T\,ds$ gives $h=\Delta s (T^2-T_{\rm sol}^2)/(2W)$ relative to the solidus. The cells have equal mass, so conservation of heat gives a common final temperature $T_0=\sqrt{\langle T_{\rm initial}^2\rangle}$. The predicted melt fraction $(T_0-T_{\rm sol})/W$ lies between 0 and 1 throughout this column.

**Why it matters.** Unrestricted transfer separates the column into a bed and a layer of clear melt. With the limit the column approaches a uniform temperature. This calculation uses the Aragog face law in a plane column at fixed composition. A cell can melt or freeze as its enthalpy changes, so the total mass of melt can change.

In a separate spherical test, the entropy solver computes the heat lost by each cell. The test compares this with the net power through its faces. At a freezing front the limit can stop a flux that the melt fractions at the face would permit. The temperature jump across a front can persist as the cells shrink, even when the reference drop becomes small.

![Melt fraction at equilibrium and after 10000 years with and without the limit](../assets/validation/separation_temperature.svg#only-light)
![Melt fraction at equilibrium and after 10000 years with and without the limit](../assets/validation/separation_temperature_dark.svg#only-dark)

**How to read the plot.** Height increases to the right. The circles give the melt mass fraction in 16 cells after 10,000 years with the limit. They follow the equilibrium line. The dashed curve shows the same column without the limit.

??? info "Test details"
    - Reference: the fixed-pressure heat integral above. The test prescribes a flux proportional to $x^3(1-x)$.
    - Tolerances on 16, 32 and 64 cells: 1 K in temperature and 0.01 in melt fraction. Reversal must preserve the fractions to $10^{-10}$. The relative change of the total heat must stay below $10^{-10}$. No face can decrease entropy, and the relative decrease per step for the column must stay below $10^{-12}$.
    - Test id: `tests/test_separation_temperature_column.py::test_closed_column`
    - `test_energy_rate` in `tests/test_separation_temperature_smoke.py` compares the power in each cell and the residual for the whole mantle to $10^{-10}$ of the largest separation power. Run `pytest tests/test_separation_temperature_smoke.py` with the test tables installed.
    - For a reference drop of 4 K, the slope of the multiplier is 0.25 per K inside the interval and zero outside. The centred derivative at either corner is half the interior slope.
    - The face tests `test_factor` and `test_kink` in `tests/test_separation_temperature.py` check the fraction of the allowed flux and its derivative at both ends of the linear interval. Run `pytest tests/test_separation_temperature.py -m reference_pinned`.
    - Command: `pytest tests/test_separation_temperature_column.py -m reference_pinned --validation-plots`

## A cell gives away only a phase that it holds

**Why this check exists.** A flux that looks at 1 melt fraction per face can take crystals out of clear melt, or melt out of a solid. The heat of this flux goes into a cell that should only cool.

**What it tests.** The test sets the cells of an Earth-size column to every pair of 13 values of $g$ from $-1$ (solid) to 2 (melt), in both orders, and takes the flux at every face. Where the phase that would leave a cell is missing, the flux must be exactly 0. The NumPy and the JAX path must give the same flux. This test runs with a fixed viscosity of the solid and with the solid rheology. A second test, with the fixed viscosity, holds the cell below a face at a melt fraction of 0.8 and clears the cell above it.

**How we know the right answer.** A solid has no melt that can rise, and clear melt has no crystals that can sink. So the flux out of such a cell is 0, whatever the flux law is.

**Why it matters.** The top of a mush lies below clear melt for most of the life of a magma ocean. This face decides how much heat the mush gives to the melt above it.

![Separation mass flux at a face above a cell with a melt fraction of 0.8, against the melt fraction of the cell above, for the code and for the flux at the face state](../assets/validation/separation_face_flux.svg#only-light){ width="80%" }
![Separation mass flux at a face above a cell with a melt fraction of 0.8, against the melt fraction of the cell above, for the code and for the flux at the face state](../assets/validation/separation_face_flux_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is $g$ of the cell above the face; the vertical line marks its liquidus. The y axis is the mass flux of melt. The solid line is the code; the dotted line is the flux at the face state. To the left of $g = 0.8$ the upper cell holds more crystals than the lower one, and the flux stays at the value of the lower cell. A pass is a solid line that never rises and is exactly 0 from $g = 1$ on. The dotted line keeps more than a third of its height there.

??? info "Test details"
    - Reference: $j = 0$ at $x = 0$ and at $x = 1$ (exact identity).
    - Tolerance: exactly 0 on all faces where a phase is missing; NumPy against JAX to 10⁻¹² of the largest flux; for the second test, no rise between 2 neighbouring points above 10⁻⁸ of the first flux.
    - Discrimination: the flux at the face state fails the first test; in the second test it keeps more than a third of its size at a clear upper cell, which the test asserts.
    - Test id: `tests/test_separation_flux_validation.py::test_no_cell_exports_a_phase_that_it_does_not_hold` and `::test_the_flux_out_of_a_mush_stops_as_the_cell_above_clears`
    - Command: `pytest tests/test_separation_flux_validation.py` (add `--validation-plots` to write the plot pair)
    - Related tests (no plot, they compare the code with itself): `::test_both_paths_take_the_extremum_of_the_law_between_the_cells` compares the flux of both paths with the lowest or highest value of the law between the 2 cells, from 4,001 melt fractions between 0 and 1, to a relative 10⁻⁴ plus 10⁻⁹ of the largest flux; `::test_the_heat_of_the_column_changes_only_through_its_walls` checks that the separation flux moves heat between cells and makes none, to 10⁻¹² of the heat that it moves.

## A settling column converges to its exact solution

**Why this check exists.** A flux rule can conserve mass and still settle to a wrong answer. More cells then do not help: the error stays, or the melt fraction leaves the range from 0 to 1.

**What it tests.** Crystals settle in a closed column of 100 km at a pressure of 5 GPa, with the flux law of the PALEOS tables. The column starts with the same melt fraction everywhere: 0.7, 0.9 or 0.97. After 0.3 of the time that the fastest wave needs to cross the column, the test compares the melt fraction with the exact solution on 80, 160, 320 and 640 cells.

**How we know the right answer.** Kynch (1952)[^cite-kynch1952] solved this problem for a flux that depends on the concentration alone. A clear layer grows from the top and a bed grows from the base. Both edges move at speeds that follow from the slope of $j(x)$. The test builds this solution from $j(x)$ on 20,001 melt fractions, without the flux rule of the code.

**Why it matters.** The speed of the 2 edges sets how fast a magma ocean clears and how fast crystals collect at its base.

![Melt fraction against height in the settling column for the exact solution, the code on 80 and 640 cells and the flux at the face state](../assets/validation/separation_settling_column.svg#only-light){ width="80%" }
![Melt fraction against height in the settling column for the exact solution, the code on 80 and 640 cells and the flux at the face state](../assets/validation/separation_settling_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The start is a melt fraction of 0.9. The x axis is the melt fraction and the y axis the height in the column. The thick line is the exact solution, the dashed line the code on 640 cells and the dots the code on 80 cells. The dotted line is the flux at the face state on 640 cells. A pass is a dashed line on the thick line. The dotted line has its edges at the wrong heights, and its melt fraction rises above 1.

![Mean error of the melt fraction against the number of cells for 3 starts, with the error of the flux at the face state on 640 cells](../assets/validation/separation_settling_order.svg#only-light){ width="80%" }
![Mean error of the melt fraction against the number of cells for 3 starts, with the error of the flux at the face state on 640 cells](../assets/validation/separation_settling_order_dark.svg#only-dark){ width="80%" }

**How to read the plot.** Both axes are logarithmic. The filled marks are the mean error of the code for the 3 starts. The open marks are the mean error of the flux at the face state on 640 cells. The horizontal line is the limit of the test for 640 cells. A pass is a set of 3 lines that end below the horizontal line and fall by a factor of at least $\sqrt{8}$, about 2.83, from 80 to 640 cells (order 0.5).

??? info "Test details"
    - Reference: exact solution of Kynch (1952) for the flux law of the code at 5 GPa and 10 m s⁻².
    - Tolerance: mean error below 10⁻³ on 640 cells (measured 2.1 × 10⁻⁴, 7.8 × 10⁻⁴ and 6.5 × 10⁻⁴ for the starts 0.7, 0.9 and 0.97); order from 80 to 640 cells at least 0.5 (measured 0.61, 0.75 and 0.61); melt mass to a relative 10⁻¹²; melt fraction inside $[0, 1]$.
    - Discrimination: the flux at the face state keeps an error of 7.2 × 10⁻², 2.0 × 10⁻² and 0.53 on 640 cells; the test asserts more than 10⁻².
    - Test id: `tests/test_separation_columns.py::test_a_settling_column_converges_to_its_exact_solution`
    - Command: `pytest tests/test_separation_columns.py -k settling_column` (add `--validation-plots` to write the 2 plot pairs)

## A freezing column converges to its exact solution

**Why this check exists.** A magma ocean that freezes from its base has a front with a bed of crystals below it and clear melt above it. The melt is as warm as the liquidus at the height of this front. A flux that knows only the mean of each cell does not know where in a cell the front is, so the temperature of the melt goes up and down each time the front crosses a cell.

**What it tests.** A closed column of height 1 loses heat at its top at a constant rate. It starts with a bed up to the height 0.3 and clear melt above. Crystals form in the melt and settle, so the bed grows and the front rises to the height 0.5. The test compares the entropy of the melt with the exact value at 160 heights of the front on 10, 20, 40 and 80 cells. It does this with the cell means and with the [profile inside the cells](../Explanations/separation_flux.md#melt-fractions-at-a-face) (`separation_subcell`).

**How we know the right answer.** The heat balance gives it. The test uses the face values and the flux rule of the code with a simple flux law that is the same at every pressure, $j(x) = 100\,(1 - x)\,(x - 0.5)$ and 0 below $x = 0.5$. Strong mixing keeps the clear melt at 1 entropy, and the test takes that of the highest cell. A bed with a melt fraction of 0.5 is then locked and keeps its melt. The liquidus entropy is a given function of the height, and the entropy of melting is 400 J kg$^{-1}$ K$^{-1}$ everywhere. So the entropy that has left the column fixes how high the bed is. The melt lies on the liquidus at this height, less 0.01 J kg$^{-1}$ K$^{-1}$ for the few crystals that are still sinking.

**Why it matters.** The temperature of the melt sets the heat loss of a planet, its outgassing and the time at which it freezes. An error that depends on the place of the front in its cell also makes these values jump with the grid.

![Entropy error of the clear melt against the height of the front on 20 cells, and mean error against the number of cells, for the cell means and for the profile inside the cells](../assets/validation/separation_freezing_column.svg#only-light){ width="80%" }
![Entropy error of the clear melt against the height of the front on 20 cells, and mean error against the number of cells, for the cell means and for the profile inside the cells](../assets/validation/separation_freezing_column_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The left panel shows the entropy of the melt minus its exact value while the front rises through 4 of 20 cells. A pass is a line at 0. With the cell means the melt is too cold by up to 15 J kg$^{-1}$ K$^{-1}$, with 1 minimum per cell. With the profile the error stays below 0.6 and is largest when the front has just entered a cell. The right panel shows the mean size of this error against the number of cells on logarithmic axes. The thin lines are the slopes of order 1 and order 2. The cell means follow order 1 and the profile follows order 2.

??? info "Test details"
    - Reference: heat balance of a closed column (analytical law, for melt that mixes fast). It leaves out how the share of the sinking crystals changes with time, which is below 10⁻⁵ J kg⁻¹ K⁻¹.
    - Tolerance: order from 20 to 80 cells of 1 ± 0.05 with the cell means (measured 0.97) and 2 ± 0.25 with the profile (measured 2.18); entropy budget of the column to 10⁻⁷ J kg⁻¹ K⁻¹; melt fraction of the bed at the end within 0.04 divided by the number of cells.
    - Mean error on 10, 20, 40 and 80 cells: 16.5, 8.48, 4.33 and 2.21 J kg⁻¹ K⁻¹ with the cell means; 0.807, 0.206, 0.050 and 0.010 J kg⁻¹ K⁻¹ with the profile.
    - Discrimination: the cell means leave a mean error of 0.45 of the liquidus change over 1 cell; the test asserts that the error with the profile is more than 30 times smaller from 20 cells on.
    - Test id: `tests/test_separation_subcell.py::test_a_freezing_column_converges_to_its_exact_solution`
    - Command: `pytest tests/test_separation_subcell.py -k freezing_column` (add `--validation-plots` to write the plot pair)

## A nearly clear cell over a mush loses only the surface flux

**Why this check exists.** A small flux of heat into a nearly clear cell makes more melt at the face below it, and more melt gives more flux. In a coupled run such a flux can grow into a pulse that heats the surface by hundreds of kelvin.

**What it tests.** The start is a stored interior of a coupled run of an Earth-mass planet, on 79 cells: a top cell with a melt fraction of 0.987 over a mush. The solver runs it for 3,200 yr with a constant surface heat loss of 220 W m$^{-2}$ and the solid rheology. The entropy of the top cell must fall by what the surface takes.

**How we know the right answer.** The cell below the top cell holds a melt fraction of 0.47. This mush is almost locked and can supply almost no melt. So separation brings almost no heat into the top cell from below: 1.6 × 10⁻⁴ W m$^{-2}$ at the start and 1.4 × 10⁻³ W m$^{-2}$ at the end, against 220 W m$^{-2}$ at the surface. The total heat flux at this face, with conduction, has a size of at most 3.2 × 10⁻³ W m$^{-2}$. So the entropy of the top cell changes at the rate $-F A/(m T)$, with $F$ the surface heat loss, $A$ the surface area, $m$ the [mass of the cell](../Explanations/energy_equation.md#the-mass-of-a-cell) and $T$ its temperature. The test integrates this rate over the run.

**Why it matters.** The top cell sets the surface temperature, and through it the outgassing and the climate of the planet.

![Entropy change of the top cell against time for the code, for the surface loss alone and for the flux at the face state](../assets/validation/separation_heat_pulse.svg#only-light){ width="80%" }
![Entropy change of the top cell against time for the code, for the surface loss alone and for the flux at the face state](../assets/validation/separation_heat_pulse_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time; the y axis is the entropy of the top cell minus its start value. The line is the surface loss alone and the dots are the code. The dotted line is the same step with the flux at the face state, from the stored run: the cell gains entropy while the planet loses heat. A pass is dots on the line.

??? info "Test details"
    - Reference: integral of $-F A/(m T)$ over the run, with the cell mass from the structure and the temperature of the EOS tables.
    - Tolerance: size of the separation and of the total heat flux at the lower face of the top cell under 10⁻⁴ of the surface loss at every output time; entropy to 10⁻³ of the final change at every output time (measured −71.808 J kg⁻¹ K⁻¹ for the code and for the surface loss alone).
    - Discrimination: with the flux at the face state the entropy of the cell rises by 309 J kg⁻¹ K⁻¹ (test: more than 300).
    - Test id: `tests/test_separation_columns.py::test_a_clear_cell_over_a_mush_loses_only_the_surface_flux`
    - Command: `pytest tests/test_separation_columns.py -k clear_cell` (add `--validation-plots` to write the plot pair)

## One answer for the grid and the start

**Why this check exists.** A flux that jumps when a cell crosses a phase boundary can give a different answer for each grid, or for 2 starts that are almost the same. A result then depends on the number of cells.

**What it tests.** The start is a stored interior with clear magma over a mush. The solver runs it for 4,000 yr on 113 cells, on 182 cells, and on 113 cells from a moved start: 4 entropies of the stored profile near the top of the mush, which 8 of the 113 cells take, move by up to 2.15 J kg$^{-1}$ K$^{-1}$. The 3 magma temperatures must agree to 1 K. The heat content of the column must change by the heat through its 2 walls.

**How we know the right answer.** The 3 runs describe the same planet, so they must give the same temperature apart from the error of the grid. The heat budget follows from the conservation of energy. The flux at the face state passes this case too, so it checks the solution and not the choice of the flux.

**Why it matters.** The magma temperature of a PROTEUS run must not depend on the number of cells or on small changes of its start.

![Entropy change of the magma against time for 113 cells, for 113 cells from a moved start and for 182 cells](../assets/validation/separation_grid_and_start.svg#only-light){ width="80%" }
![Entropy change of the magma against time for 113 cells, for 113 cells from a moved start and for 182 cells](../assets/validation/separation_grid_and_start_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time; the y axis is the entropy of the top cell minus its start value. The 3 curves are the 3 runs, and they almost lie on one line. The test compares the magma temperatures at the end and the heat budgets, not these curves. The jump at the start is the adjustment of the stored state, which comes from a run with other settings. After it the entropy rises although the planet loses heat, and this is right: crystals sink out of the top of the mush, so the clear layer grows down to a depth where the liquidus entropy is higher.

??? info "Test details"
    - Reference: the code itself on the other grid and from the other start.
    - Tolerance: 1 K between the 3 magma temperatures (measured 0.0004 K between the starts and 0.22 K between the grids); heat budget to 10⁻⁴ of the surface loss (measured at most 1.2 × 10⁻⁵, at a relative solver tolerance of 10⁻⁸).
    - Discrimination: a solution at a relative tolerance of 10⁻⁶ misses the heat budget by 1.6 × 10⁻⁴ and fails.
    - Test id: `tests/test_separation_columns.py::test_a_settling_interior_has_one_answer_for_its_grid_and_its_start`
    - Command: `pytest tests/test_separation_columns.py -k settling_interior` (add `--validation-plots` to write the plot pair)

[^cite-kynch1952]: G. J. Kynch, *[A theory of sedimentation](https://doi.org/10.1039/TF9524800166)*, Transactions of the Faraday Society, 48, 166-176, 1952.
