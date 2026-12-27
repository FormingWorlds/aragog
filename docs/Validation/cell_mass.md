# The mass of a mantle cell

## What this page checks

This page checks the mass that Aragog gives to each cell of the mantle, and the heat that this mass stores and makes. The mass comes from the planet structure. The solver multiplies it with the temperature to get the heat that a change of the entropy needs ([The mass of a cell](../Explanations/energy_equation.md#the-mass-of-a-cell)). If the mass were wrong by 4 %, the magma ocean would take 4 % longer to cool, and a PROTEUS run would give a wrong time for the end of the magma ocean.

Validation here means that we run the code on a case where we know the right answer from another source, and check that the code gives that answer. The source is an integral of the structure profile, a law that can be solved by hand, or a heat balance that we sum up outside the solver.

Each case says why the check exists, what it tests, how we know the right answer and why it matters. Then it shows a plot and the test details.

## Symbols and terms

- $m_i$ \[kg\] is the mass of cell $i$, $T_i$ \[K\] its temperature and $S_i$ \[J/(kg K)\] its specific entropy.
- The **structure density** is the density in the structure file that PROTEUS writes with Zalmoxis. It includes the water that is dissolved in the melt.
- The **table density** is the density of dry silicate in the entropy tables, at the pressure and entropy of the cell.
- The **wet** structures come from a PROTEUS run of the planet GJ 9827 d, with 4.2 % of water by mass in its molten mantle. The **dry** structure comes from a run of a planet of 1 Earth mass without water in the mantle.
- CMB is the core-mantle boundary.

## The cells hold the mass of the structure

**Why this check exists.** The entropy tables know the pressure and the entropy of a cell, but not its water. If the solver took the density of the tables, the cells of a wet mantle would hold more mass than the planet has.

**What it tests.** The solver cools a mantle for 300 to 500 years on 3 stored structures: wet and molten, wet with 80 % melt, dry and molten. The entropy of at least 1 cell changes by more than 5 J/(kg K) in the call. After the call, the mass of each cell must equal the integral of the structure density over the cell.

**How we know the right answer.** The test integrates $4\pi r^2 \rho$ over each cell itself, with its own quadrature of the stored profile. This follows from the definition of a mass.

**Why it matters.** The heat that a mantle must lose to cool is proportional to its mass. The table density makes the wet mantle 4.1 to 4.8 % too heavy, so the same heat flow needs a longer time by the same amount.

![Cell mass over structure mass against pressure, 3 structures](../assets/validation/cell_mass_closure.svg#only-light)
![Cell mass over structure mass against pressure, 3 structures](../assets/validation/cell_mass_closure_dark.svg#only-dark)

**How to read the plot.** Each panel shows 1 structure, with the pressure in the mantle from the surface (left) to the CMB (right). The vertical axis is the mass of a cell divided by the mass that the structure gives it. The points are every 4th cell of the solver after the call, and they must lie on 1; the test checks every cell. The red lines show the mass that the table density would give at the start and at the end of the call. They are context: they show the error that this check excludes.

??? info "Test details"
    - Reference: the integral of the stored structure profiles (`tests/validation/data/mantle_structures.npz`, with the source files in `mantle_structures_provenance.json`).
    - Tolerance: 0.2 % for each cell and 0.1 % for the mantle. The measured difference is at most 0.14 % for a cell and 0.009 % for the mantle.
    - Test id: `tests/test_cell_mass_validation.py::test_the_cell_masses_close_on_the_mantle_mass_of_the_structure`.
    - Command: `pytest tests/test_cell_mass_validation.py -k cell_masses_close`. It needs no downloaded tables.

## A column of one temperature cools at the rate of the radiation law

**Why this check exists.** The mass can be right in the output and still be missing in the equation that the solver integrates. This case measures the mass from the outside, by the time that the mantle needs to cool.

**What it tests.** A mantle of the size of the Earth's starts at 3000 K. A very large conductivity keeps its temperature the same at every depth, to 0.15 K. Its surface radiates as a black body into a black sky. The structure density is 4320 kg/m³, and the density in the entropy tables is 4500 kg/m³, 4.2 % higher. The time to reach each temperature down to 1495 K must follow the law of the structure mass.

**How we know the right answer.** The energy balance $M c\,dT/dt = -4\pi R^2\sigma T^4$ has the exact solution

$$
t = \frac{M c}{12 \pi R^2 \sigma}\left(T^{-3} - T_0^{-3}\right).
$$

Here $M$ is the mantle mass, $c = 1200$ J/(kg K) the specific heat, $R$ the planet radius, $\sigma$ the Stefan-Boltzmann constant and $T_0$ the starting temperature.

**Why it matters.** The time for a magma ocean to freeze is a main result of a PROTEUS run, and it is compared with the ages of planets.

![Temperature against time for a cooling column, with the radiation law](../assets/validation/cell_mass_cooling_law.svg#only-light)
![Temperature against time for a cooling column, with the radiation law](../assets/validation/cell_mass_cooling_law_dark.svg#only-dark)

**How to read the plot.** The upper panel shows the temperature of the mantle against time. The solid line is the law with the mass of the structure, the red dashed line is the law with the mass of the table density, and the circles are the solver. The lower panel shows the time at which the solver reaches a temperature, divided by the time of the law. The circles must lie on 1. A solver with the table density would lie on the red dashed line, at 1.042.

??? info "Test details"
    - Reference: the solution of the radiation law above.
    - Tolerance: 0.5 % of the time, from 5 % of the call onwards. The measured difference is at most 0.011 %.
    - Test id: `tests/test_cell_mass_validation.py::test_a_column_of_one_temperature_cools_at_the_analytic_rate`.
    - Command: `pytest tests/test_cell_mass_validation.py -k one_temperature`. It needs no downloaded tables.

## The heat of the cells is the heat through the surface

**Why this check exists.** The first case checks the mass that the output reports. The solver could still use another mass when it changes the entropy. The mantle would then cool too fast or too slowly for the heat that leaves its surface.

**What it tests.** In the 3 calls of the first case no heat enters from the core and nothing heats the mantle. The heat that the cells lose must equal the heat that the surface radiates.

**How we know the right answer.** Both sides come from the snapshots of the call, outside the solver. The loss of the cells is minus the sum of $m_i T_i\,\Delta S_i$ over the cells and snapshots, with the masses of the structure profile and the mean of $T_i$ between 2 snapshots. The radiated heat is the integral of the surface flux times the surface area over time. The conservation of energy makes both equal. The test repeats the sum with fewer snapshots to show that the sum converges.

**Why it matters.** The mass in the entropy equation sets how fast the magma ocean cools. The same sum over the stored output of a PROTEUS run checks the energy budget of a planet.

![Error of the heat balance against the number of snapshots](../assets/validation/cell_mass_heat_balance.svg#only-light)
![Error of the heat balance against the number of snapshots](../assets/validation/cell_mass_heat_balance_dark.svg#only-dark)

**How to read the plot.** The horizontal axis is the number of snapshots in the sum. The vertical axis is the heat of the cells divided by the heat through the surface. Each marker shape is 1 structure. The black lines (white on a dark page) use the masses of the structure and must lie between the 2 dotted lines, 0.5 % from 1. With every snapshot the test asks for 0.05 %. The red lines use the table density: they stay 1.1 to 4.5 % above 1 for any number of snapshots, so more snapshots cannot repair a wrong mass.

??? info "Test details"
    - Reference: conservation of energy, summed from the snapshots.
    - Tolerance: 0.5 % with every snapshot, every 4th and every 16th, and 0.05 % with every one. The difference must not grow with more snapshots. The measured difference with every snapshot is 0.005 %, 0.031 % and 0.001 % for the wet molten, wet 80 % and dry structure.
    - Test id: `tests/test_cell_mass_validation.py::test_the_heat_of_the_cells_is_the_heat_through_the_surface`; the plot comes from `tests/test_cell_mass_validation.py::test_the_plot_of_the_heat_balance`.
    - Command: `pytest tests/test_cell_mass_validation.py -k heat`. It needs no downloaded tables.

## The radiogenic power stays when water leaves

**Why this check exists.** Radioactive isotopes are part of the silicate. When water leaves the melt, the mantle gets lighter, but it keeps its isotopes. A heating per kilogram of total mass would then lose power without a reason.

**What it tests.** The wet structure keeps its silicate and loses its water in 5 steps, from 4.21 % to 0. The radiogenic power of the solver must stay the same when the structure file has the column with the silicate mass fraction.

**How we know the right answer.** The power is the silicate mass times the heating per kilogram of silicate. The test takes the silicate mass from its own integral of the profile.

**Why it matters.** Radiogenic heat keeps a rocky planet warm after its magma ocean freezes. In the wet molten mantle of GJ 9827 d, heating of the total mass gives 4.4 % too much power.

![Radiogenic power against the water content of the mantle](../assets/validation/cell_mass_radiogenic_power.svg#only-light)
![Radiogenic power against the water content of the mantle](../assets/validation/cell_mass_radiogenic_power_dark.svg#only-dark)

**How to read the plot.** The horizontal axis is the water content of the mantle, so the water leaves from right to left. The vertical axis is the radiogenic power in TW. The line is the silicate mass times the heating. The circles are the solver with the silicate column, and they must lie on the line. The squares are the solver without the column: the power falls with the water.

??? info "Test details"
    - Reference: the silicate mass of the profile times the heating of the isotopes in `abe_solid.toml`.
    - Tolerance: relative $10^{-10}$ between the water contents, and 0.1 % against the profile integral. The measured differences are 0 and 0.009 %.
    - Test id: `tests/test_cell_mass_validation.py::test_the_radiogenic_power_stays_when_water_leaves`.
    - Command: `pytest tests/test_cell_mass_validation.py -k radiogenic`. It needs no downloaded tables.

## How to make the plots again

Run `pytest tests/test_cell_mass_validation.py --validation-plots`. It writes the plots of this page to `docs/assets/validation/`.
