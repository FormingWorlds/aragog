# Separation flux

## What this page checks

This page checks the separation flux: the melt and the crystals that move past each other between 2 cells of a mush, and the heat that moves with them ([Settling of crystals](../Explanations/separation_flux.md)). Where the melt is lighter than the crystals, as in all plots of this page, the melt rises and the crystals sink. If each kilogram carries too much heat, the clear layer can grow too fast even at the correct mass flux.
The closed column tests whether the temperature limit prevents separation from heating the warmer cell.
Validation here means that we run the code on a state where we know the right answer and check that the code gives that answer.
If this part were wrong, a mush could take crystals out of a melt that has none, and the heat of the melt would warm the clear melt from below.
The surface of a magma ocean in a PROTEUS run could then heat up while the planet loses heat, and the magma ocean would freeze at the wrong rate.
Each case below says why the check exists, what it tests, how we know the right answer and why it matters; then it shows a plot and the test details.

## Symbols and terms

- $x$ is the melt fraction of a cell, from 0 (solid) to 1 (clear melt). It is $g = (S - S_\mathrm{sol})/(S_\mathrm{liq} - S_\mathrm{sol})$ limited to $[0, 1]$, with $S$ the entropy of the cell and $S_\mathrm{sol}$ and $S_\mathrm{liq}$ the solidus and liquidus entropies at its pressure.
- $j(x)$ is the flux law at the pressure of a face: the mass flux of rising melt against sinking crystals, in kg m$^{-2}$ s$^{-1}$. $q(x)$ is the law of the heat flux in W m$^{-2}$, $j(x)$ times the heat of the moving melt. The solver takes the flux between 2 cells from $q$, because only the heat flux changes the entropy of a cell.
- The flux at the face state takes $j$ at 1 melt fraction per face, that of the entropy between the 2 cells (for 2 mush cells at equal pressure the mean of their melt fractions), and weights it with the cell below, as SPIDER does ([Aragog vs SPIDER](../Explanations/spider_comparison.md#separation-flux)). Some cases compute it on the same state as the case to compare with; SPIDER itself does not run.
- The [freezing column](#a-freezing-column-converges-to-its-exact-solution) and the [thermal equilibrium test](#thermal-equilibrium-in-a-closed-column) prescribe their own flux laws.
- The heat of the moving melt is the heat that turns crystals into melt, $L_\mathrm{m}(x)$ in J kg$^{-1}$ ([The heat that moves with the melt](../Explanations/separation_flux.md#the-heat-that-moves-with-the-melt)). The heat of the whole interval, $L(P)$, also warms the rock from the solidus to the liquidus. The setting `separation_heat = "interval"` selects it.
- $T_\mathrm{s}$ is the solidus temperature and $D$ the difference between the liquidus and the solidus temperature (K). $A = S_\mathrm{liq} - S_\mathrm{sol}$ is the entropy of the melting interval, and $c_\mathrm{s}$ and $c_\mathrm{l}$ are the heat capacities of crystals at the solidus and of melt at the liquidus (J kg$^{-1}$ K$^{-1}$). The temperature of a mush is $T(x) = T_\mathrm{s} + x\,D$.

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

![Separation heat flux at a face above a cell with a melt fraction of 0.8, against the melt fraction of the cell above, for the code and for the flux at the face state](../assets/validation/separation_face_flux.svg#only-light){ width="80%" }
![Separation heat flux at a face above a cell with a melt fraction of 0.8, against the melt fraction of the cell above, for the code and for the flux at the face state](../assets/validation/separation_face_flux_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is $g$ of the cell above the face; the vertical line marks its liquidus. The y axis is the heat flux of the rising melt (W m$^{-2}$). The solid line is the code; the dotted line is the flux at the face state. To the left of $g = 0.8$ the upper cell holds more crystals than the lower one, and the flux stays at the value of the lower cell. A pass is a solid line that never rises and is exactly 0 from $g = 1$ on. The dotted line keeps more than a third of its height there.

??? info "Test details"
    - Reference: $j = 0$ at $x = 0$ and at $x = 1$ (exact identity).
    - Tolerance: exactly 0 on all faces where a phase is missing; NumPy against JAX to 10⁻¹² of the largest flux; for the second test, no rise between 2 neighbouring points above 10⁻⁸ of the first flux.
    - Discrimination: the flux at the face state fails the first test; in the second test it keeps more than a third of its size at a clear upper cell, which the test asserts.
    - Test id: `tests/test_separation_flux_validation.py::test_no_cell_exports_a_phase_that_it_does_not_hold` and `::test_the_flux_out_of_a_mush_stops_as_the_cell_above_clears`
    - With fixed solid viscosity the first test also checks that the upward heat flux never falls as the lower cell gains melt and never rises as the upper cell gains melt.
    - Command: `pytest tests/test_separation_flux_validation.py` (add `--validation-plots` to write the plot pair)
    - Related tests (no plot, they compare the code with itself): `::test_both_paths_take_the_extremum_of_the_law_between_the_cells` compares the flux of both paths with the lowest or highest value of $q$ between the 2 cells, from 4,001 melt fractions between 0 and 1, to a relative 10⁻⁴ plus 10⁻⁹ of the largest flux; `::test_the_heat_of_the_column_changes_only_through_its_walls` checks that the separation flux moves heat between cells and makes none, to 10⁻¹² of the heat that it moves.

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

## Moving melt carries the heat of the phase change

**Why this check exists.** The heat that melts a rock from the solidus to the liquidus contains 2 parts: one turns crystals into melt, the other only warms the rock. A code that gives the moving melt both parts moves too much heat up through a mush.

**What it tests.** 2 cells with the same melt fraction, from 0.05 to 0.95, exchange melt and crystals at 5, 60 and 130 GPa. The test divides the heat flux of the code by $j$ at the same melt fraction. This is the heat of 1 kg of moving melt.

**How we know the right answer.** For a mush whose temperature and entropy rise linearly with the melt fraction, this heat follows from 5 table values per pressure: 2 temperatures, 2 heat capacities and the entropy between solidus and liquidus. The test takes them from the table arrays with its own interpolation and evaluates the formula.

**Why it matters.** Rising melt and sinking crystals move heat up through a mush. The heat of each kilogram sets how fast the mush freezes.

![Heat of 1 kg of moving melt against the melt fraction at 5, 60 and 130 GPa, for the formula, the code and the whole interval](../assets/validation/separation_heat_per_kg.svg#only-light){ width="80%" }
![Heat of 1 kg of moving melt against the melt fraction at 5, 60 and 130 GPa, for the formula, the code and the whole interval](../assets/validation/separation_heat_per_kg_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the melt fraction and the y axis the heat of 1 kg of moving melt (MJ kg$^{-1}$). Each colour is 1 pressure. The thick lines are the formula, the dots are the code, and a pass is dots on the lines. The dotted lines are the heat of the whole interval, 1.3 to 1.7 times as large.

For the PALEOS tables at 60 GPa, $T_\mathrm{s} = 3862$ K, $D = 957$ K, $A = 1569$, $c_\mathrm{s} = 1391$ and $c_\mathrm{l} = 2328$ J kg$^{-1}$ K$^{-1}$. So $L_\mathrm{m}$ rises from 4.7 MJ kg$^{-1}$ at the solidus to 5.3 MJ kg$^{-1}$ at the liquidus. To melt 1 kg from the solidus to the liquidus takes $L(P) = (T_\mathrm{s} + D/2)\,A = 6.8$ MJ kg$^{-1}$, because this also warms the rock by 957 K.

??? info "Test details"
    - Reference: $T(x)\,A - D\,[x\,c_\mathrm{l} + (1-x)\,c_\mathrm{s}]$ from the stored PALEOS tables.
    - Tolerance: relative 10⁻¹⁰, for both settings of `separation_heat`.
    - Discrimination: the heat of the whole interval is off by 28 % to 70 %.
    - Test id: `tests/test_separation_heat_columns.py::test_1_kg_of_melt_carries_the_heat_of_the_phase_change`
    - Command: `pytest tests/test_separation_heat_columns.py -k 1_kg` (add `--validation-plots` to write the plot pair)
    - Related tests in `tests/test_separation_heat.py` (no plot), on the SPIDER test tables:
        - `::test_the_heat_follows_from_the_tables_at_the_solidus_and_the_liquidus`: the heat from the table files, read apart from the solver, at 5 melt fractions on the NumPy and the JAX path, to a relative 10⁻¹⁰.
        - `::test_equal_cells_carry_the_mass_flux_times_the_heat`: 41 columns with 1 melt fraction from 0.75 to 0.95, on both sides of the peaks of $j$ and of $q$. The heat flux of both paths is $j$ times the heat from the table files, to a relative 10⁻⁸.
        - `::test_equal_cells_on_both_sides_of_the_heat_peak` checks 3 equal-cell states, including one between the peaks of $j$ and $q$. Both solvers must give $j(x)L_\mathrm{m}(x)$ at the face pressure to a relative 10⁻¹².
        - `::test_both_paths_agree_where_heat_supply_equals_intake` checks two distinct melt fractions with the same $q$. Both solvers must agree with this value and with each other to a relative 10⁻¹².
        - `::test_separation_leaves_a_settled_column_at_rest` checks zero flux at every face of a solid column with one mush cell and clear melt above it. The pressure falls towards the surface.
        - `::test_each_face_carries_the_extremum_of_the_heat_law`: cells with different melt fractions, with a fixed viscosity of the solid and with the solid rheology. The heat flux is the smallest or the largest $q$ between the 2 cells, to a relative 10⁻¹⁰ where it lies at a cell and to 10⁻⁴ at the peak. A face where a phase is missing carries no heat.
        - `::test_a_narrow_melting_interval_gives_the_heat_of_the_whole_interval`: the 2 heats agree to 10⁻³ when the interval is 0.1 K wide, and their difference grows linearly with the width.
        - `::test_separation_only_moves_the_heat_of_a_closed_column`: the heat rate of each cell is the heat that crosses its 2 faces, and the rates of all cells add up to 0, both to 10⁻¹² of the heat that moves.
        - `::test_both_paths_give_the_same_heat_flux`: the NumPy and the JAX path agree at every face to a relative 10⁻¹⁰.
        - Command: `pytest tests/test_separation_heat.py`

## A clear layer grows at the speed of its heat balance

**Why this check exists.** The heat of the moving melt decides how fast a clear layer grows on a mush. With too much heat per kg the layer grows too fast, also when the mass flux is right.

**What it tests.** Crystals sink out of the top of a deep mush at 60 GPa. The mush has a melt fraction of 0.3, 0.7 or 0.9. The heat fluxes come from the code, and each cell gains what comes in through one face and loses what leaves through the other. The run ends when the exact edge of the clear layer has crossed 0.6 of a column of 100 km. The test compares the depth of the edge on 40, 80 and 160 cells with the heat of the phase change, and on 80 cells with the heat of the whole interval. The crystals are as weak as the melt here, so that a mush with a melt fraction of 0.3 moves too.

**How we know the right answer.** The heat that melts 1 kg from the solidus to the melt fraction $x$ is $H(x) = A\,(T_\mathrm{s}\,x + D\,x^2/2)$ (J kg$^{-1}$). The heat flux $q$ and $H$ both depend on $x$ alone. So the edge moves as in the theory of Kynch (1952)[^cite-kynch1952], with heat in place of mass: at the largest value of $[q(x_0) - q(x)]/[\rho\,(H(x) - H(x_0))]$ over $x > x_0$. Here $q$ is the heat flux at 1 melt fraction, $\rho$ the density and $x_0$ the melt fraction of the mush. Most of the jump goes to clear melt.

**Why it matters.** The depth of the clear layer sets the size of the magma ocean that exchanges heat and gases with the atmosphere.

![Melt fraction against depth after a clear layer has crossed 0.6 of the column, for the code and the exact solution with the heat of the phase change and of the whole interval](../assets/validation/separation_clear_layer.svg#only-light){ width="80%" }
![Melt fraction against depth after a clear layer has crossed 0.6 of the column, for the code and the exact solution with the heat of the phase change and of the whole interval](../assets/validation/separation_clear_layer_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The mush has a melt fraction of 0.7. The x axis is the melt fraction and the y axis the depth (km). The thick lines are the exact solutions and the dots are the code on 80 cells. A pass is an edge of the dots at the edge of the line. With the heat of the whole interval the edge is at 79 km and not at 60 km.

![Speed of the clear layer against the melt fraction of the mush, over the speed that it has if all arriving melt stays liquid](../assets/validation/separation_clear_layer_speed.svg#only-light){ width="80%" }
![Speed of the clear layer against the melt fraction of the mush, over the speed that it has if all arriving melt stays liquid](../assets/validation/separation_clear_layer_speed_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the melt fraction of the mush. The y axis is the speed of the clear layer over the speed that it has if all the melt that arrives stays liquid. The lines are the exact speeds and the dots are the code. A pass is dots on the lines. The value of 0.70 for the heat of the phase change means that 30 % of the arriving melt freezes.

**Known limit.** The mush has 1 composition, so its melt is too cold for the clear layer and a part of it freezes. For a mush that ends directly at the clear layer the estimate is 29 % to 48 %, for melt fractions of 0.3 to 0.9 between 5 and 130 GPa ([What a mush of 1 composition leaves out](../Explanations/separation_flux.md#what-a-mush-of-1-composition-leaves-out)). No measurement tests this part.

??? info "Test details"
    - Reference: largest chord slope of the heat flux against the heat content, from 20,001 melt fractions, with the heat from the table arrays and the mass flux law of the code.
    - Tolerance: relative 2 × 10⁻³ in the depth of the edge on each grid (measured at most 1.3 × 10⁻³; with the heat of the phase change at most 5.6 × 10⁻⁴). Estimate of the part that freezes, at 626 pressures from 5 to 130 GPa: at least 0.29 to 0.30 (measured 0.295 at 69.6 GPa) and at most 0.47 to 0.48 (measured 0.478 at 8.8 GPa); the 2 pressures to 2 % and 4 %.
    - Discrimination: the heat of the whole interval moves the edge 29 % to 39 % deeper.
    - Test id: `tests/test_separation_heat_columns.py::test_a_clear_layer_grows_at_the_speed_of_its_heat_balance` and `::test_a_part_of_the_melt_freezes_as_it_enters_a_clear_layer`
    - Command: `pytest tests/test_separation_heat_columns.py -k clear_layer` (add `--validation-plots` to write the 2 plot pairs)

## Melt in a rock of 2 components carries the same heat

**Why this check exists.** Aragog has 1 composition, but a mantle has many components. We must know if the heat of the moving melt is right for a rock in which melt and crystals differ in composition.

**What it tests.** Melt rises through a closed column with a melt fraction of 0.3, 0.5 or 0.7, on 100 and 200 cells. The test divides the heat that the upper half gains by the mass that crosses the middle times the heat of the phase change. It does this for a second model with 2 components and for the law of Aragog. The 2 models give the same heat at a melt fraction of 0.5. At 0.3 and 0.7 the test measures how much they differ.

**How we know the right answer.** The second model follows Katz (2008)[^cite-katz2008], Eqs. 8 to 16: each cell has an enthalpy and a composition, and each phase carries its own enthalpy and its own composition. Solidus and liquidus are straight lines, both phases have a heat capacity of 1700 J kg$^{-1}$ K$^{-1}$, and the phase change takes 2.64 MJ kg$^{-1}$. Until a front arrives at the middle, the gain follows by hand: mass flux times heat times time. In the second model the composition that crosses the middle gives the same mass a second time.

**Why it matters.** The heat of the whole interval would give 62 % too much heat for this rock.

![Heat that the upper half of a column gains against time, for a rock of 2 components, the heat of the phase change and the heat of the whole interval](../assets/validation/separation_two_components.svg#only-light){ width="80%" }
![Heat that the upper half of a column gains against time, for a rock of 2 components, the heat of the phase change and the heat of the whole interval](../assets/validation/separation_two_components_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The start is a melt fraction of 0.5. The x axis is the time over the time in which a single crystal crosses the column. The y axis is the heat gained by the upper half, over the heat that melts all crystals of a solid column at constant temperature. The thick line is the rock of 2 components, the dashed line the law of Aragog and the dotted line the heat of the whole interval. The test compares the lines at the vertical line, before a front arrives. A pass is a dashed line on the thick line there.

**Known limit.** The agreement holds at a melt fraction of 0.5. At 0.3 the heat of Aragog is 7.2 % too small and at 0.7 it is 7.2 % too large, because the entropy of its mush is linear in the melt fraction and not the enthalpy. After a front has crossed the middle the 2 models differ more: the mean melt fraction stays at 0.5 in the rock of 2 components and falls to 0.477 in that of 1 composition, because arriving melt freezes.

??? info "Test details"
    - Reference: column of 2 components after Katz (2008), Eqs. 8 to 16, and the product of mass flux, heat and time.
    - Tolerance: relative 10⁻³ in the gain of each model, for the 3 starts and both grids. The expected gain is 1 for the rock of 2 components, 0.928, 1 and 1.072 for the law of Aragog at 0.3, 0.5 and 0.7, and 1.620 for the heat of the whole interval. In the rock of 2 components the composition that crosses the middle to a relative 10⁻³ and the mean melt fraction to 10⁻¹².
    - Discrimination: the heat of the whole interval gives 1.620 times the gain.
    - Test id: `tests/test_separation_heat_columns.py::test_the_heat_of_moving_melt_is_that_of_a_rock_of_2_components` and `::test_the_exchange_of_2_components_carries_heat_and_composition`, which checks the 2 fluxes of the second model between 2 cells of different temperature
    - Command: `pytest tests/test_separation_heat_columns.py -k components` (add `--validation-plots` to write the plot pair)

## A nearly clear cell over a mush loses only the surface flux

**Why this check exists.** A small flux of heat into a nearly clear cell makes more melt at the face below it, and more melt gives more flux. In a coupled run such a flux can grow into a pulse that heats the surface by hundreds of kelvin.

**What it tests.** The start is a stored interior of a coupled run of an Earth-mass planet, on 79 cells: a top cell with a melt fraction of 0.987 over a mush. The solver runs it for 3,200 yr with a constant surface heat loss of 220 W m$^{-2}$ and the solid rheology. The entropy of the top cell must fall by what the surface takes.

**How we know the right answer.** The cell below the top cell holds a melt fraction of 0.47. This mush is almost locked and can supply almost no melt. So separation brings almost no heat into the top cell from below: 7.4 × 10⁻⁵ W m$^{-2}$ at the start and 6.3 × 10⁻⁴ W m$^{-2}$ at the end, against 220 W m$^{-2}$ at the surface. The total heat flux at this face, with conduction, has a size of at most 3.2 × 10⁻³ W m$^{-2}$. So the entropy of the top cell changes at the rate $-F A_\mathrm{surf}/(m T)$, with $F$ the surface heat loss, $A_\mathrm{surf}$ the surface area, $m$ the [mass of the cell](../Explanations/energy_equation.md#the-mass-of-a-cell) and $T$ its temperature. The test integrates this rate over the run.

**Why it matters.** The top cell sets the surface temperature, and through it the outgassing and the climate of the planet.

![Entropy change of the top cell against time for the code, for the surface loss alone and for the flux at the face state](../assets/validation/separation_heat_pulse.svg#only-light){ width="80%" }
![Entropy change of the top cell against time for the code, for the surface loss alone and for the flux at the face state](../assets/validation/separation_heat_pulse_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time (yr); the y axis is the entropy of the top cell minus its start value (J kg$^{-1}$ K$^{-1}$). The line is the surface loss alone and the dots are the code. The dotted line is the same step with the flux at the face state and the heat of the whole interval, from the stored run: the cell gains entropy while the planet loses heat. A pass is dots on the line.

??? info "Test details"
    - Reference: integral of $-F A_\mathrm{surf}/(m T)$ over the run, with the cell mass from the structure and the temperature of the EOS tables.
    - Tolerance: size of the separation and of the total heat flux at the lower face of the top cell under 10⁻⁴ of the surface loss at every output time; entropy to 10⁻³ of the final change at every output time (measured −71.808 J kg⁻¹ K⁻¹ for the code and for the surface loss alone).
    - Discrimination: with the flux at the face state the entropy of the cell rises by 309 J kg⁻¹ K⁻¹ (test: more than 300).
    - Test id: `tests/test_separation_columns.py::test_a_clear_cell_over_a_mush_loses_only_the_surface_flux`
    - Command: `pytest tests/test_separation_columns.py -k clear_cell` (needs the test tables in `ARAGOG_TEST_EOS_DIR`; add `--validation-plots` to write the plot pair)

## One answer for the grid and the start

**Why this check exists.** A flux that jumps when a cell crosses a phase boundary can give a different answer for each grid, or for 2 starts that are almost the same. A result then depends on the number of cells.

**What it tests.** The start is a stored interior with clear magma over a mush. The solver runs it for 4,000 yr on 113 cells, on 182 cells, and on 113 cells from a moved start: 4 entropies of the stored profile near the top of the mush, which 8 of the 113 cells take, move by up to 2.15 J kg$^{-1}$ K$^{-1}$. The 3 magma temperatures must agree to 1 K. The heat content of the column must change by the heat through its 2 walls.

**How we know the right answer.** The 3 runs describe the same planet, so they must give the same temperature apart from the error of the grid. The heat budget follows from the conservation of energy. The flux at the face state passes this case too, so it checks the solution and not the choice of the flux.

**Why it matters.** The magma temperature of a PROTEUS run must not depend on the number of cells or on small changes of its start.

![Entropy change of the magma against time for 113 cells, for 113 cells from a moved start and for 182 cells](../assets/validation/separation_grid_and_start.svg#only-light){ width="80%" }
![Entropy change of the magma against time for 113 cells, for 113 cells from a moved start and for 182 cells](../assets/validation/separation_grid_and_start_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time (yr); the y axis is the entropy of the top cell minus its start value (J kg$^{-1}$ K$^{-1}$). The 3 curves are the 3 runs, and they almost lie on one line. The test compares the magma temperatures at the end and the heat budgets, not these curves. The jump at the start is the adjustment of the stored state, which comes from a run with other settings. After it the entropy rises although the planet loses heat, and this is right: crystals sink out of the top of the mush, so the clear layer grows down to a depth where the liquidus entropy is higher.

??? info "Test details"
    - Reference: the code itself on the other grid and from the other start.
    - Tolerance: 1 K between the 3 magma temperatures (measured 0.0004 K between the starts and 0.15 K between the grids); heat budget to 10⁻⁴ of the surface loss (measured at most 1.1 × 10⁻⁵, at a relative solver tolerance of 10⁻⁸).
    - Discrimination: a solution at a relative tolerance of 10⁻⁶ misses the heat budget by 1.3 × 10⁻⁴ and fails.
    - Test id: `tests/test_separation_columns.py::test_a_settling_interior_has_one_answer_for_its_grid_and_its_start`
    - Command: `pytest tests/test_separation_columns.py -k settling_interior` (needs the test tables in `ARAGOG_TEST_EOS_DIR`; add `--validation-plots` to write the plot pair)

[^cite-katz2008]: R. F. Katz, *[Magma dynamics with the enthalpy method: benchmark solutions and magmatic focusing at mid-ocean ridges](https://doi.org/10.1093/petrology/egn058)*, Journal of Petrology, 49, 2099-2121, 2008. [SciX](https://scixplorer.org/abs/2008JPet...49.2099K/abstract).
[^cite-kynch1952]: G. J. Kynch, *[A theory of sedimentation](https://doi.org/10.1039/TF9524800166)*, Transactions of the Faraday Society, 48, 166-176, 1952.
