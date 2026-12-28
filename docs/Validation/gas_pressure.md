# Mantle pressure under a changing atmosphere

## What this page checks

A magma ocean releases gas while it freezes. The gas lies on the mantle, so its weight raises the pressure at every depth, and rock that is pressed gets hotter. This page checks that Aragog gives the rock the right temperature when the pressure of the gas changes ([Pressures that follow the atmosphere](../Explanations/pressure_eos.md#pressures-that-follow-the-atmosphere)). The right answer is a formula that can be solved by hand. A wrong temperature at the surface changes the heat that the planet radiates, and so the time at which the magma ocean ends.

PROTEUS checks the same rule with a planet structure and with coupled runs, in the Validation tab of its documentation.

## The rock warms along its adiabat

**Why this check exists.** Three faults would give a wrong temperature here:

- The code adds the pressure and keeps the old temperature.
- It adds the change of the pressure 2 times.
- It counts the enthalpy that the pressure adds as heat, and warms the rock too much.

**What it tests.** A mantle at $T_0 = 3000$ K lies under a gas of about 12.8 kbar. The entropy tables of the test hold one material with the thermal expansivity $\alpha = 3\times10^{-5}$ K$^{-1}$, the density $\rho = 4000$ kg/m³ and the heat capacity $c_p = 1500$ J/(kg K). The masses of the cells come from the denser rock of the structure file, and they have no effect on the temperature.

The surface pressure then takes 4 values. They differ from the start by $\Delta P$ = +1, +10, -10 and 0 kbar. After each step Aragog solves 100 years in which no heat enters or leaves, so 3 things must hold:

- The entropy of each cell stays the same.
- Each heat of the budget stays at 0: the flux through both ends, the 2 heat sources inside, and the heat of the mantle.
- The pressure adds the enthalpy $\delta P/\rho$ per kg. Here $\delta P$ is the step from the value before: +1, +9, -20 and +10 kbar.

**How we know the right answer.** Solomatov (2015)[^cite-solomatov2015] gives in Eq. 1 the temperature change of rock at constant entropy, $dT/dP = \alpha T/(\rho c_p)$. With constant properties the solution is

$$
T = T_0 \exp\!\left(\frac{\alpha\,\Delta P}{\rho\,c_p}\right).
$$

Here $\Delta P$ counts from the start, where the rock has $T_0$. The rock is warmer by 1.5004 K at +1 kbar and by 15.038 K at +10 kbar, and cooler by 14.963 K at -10 kbar.

**Why it matters.** The gas of a planet with much water can grow by 10 kbar and more while the mantle freezes. The ground is then hotter by tens of kelvin at the same entropy.

![Temperature change of the rock against the change of the surface pressure](../assets/validation/gas_pressure_adiabat.svg#only-light)
![Temperature change of the rock against the change of the surface pressure](../assets/validation/gas_pressure_adiabat_dark.svg#only-dark)

**How to read the plot.** The horizontal axis is the change $\Delta P$ of the surface pressure from the start in kbar. The upper panel shows the change of the temperature in K. The circles, each the mean of all cells of the solver, must lie on the solid line, which is the formula above. The dashed line is straight, with the slope at 3000 K. In the upper panel the 2 lines are too close to see a difference, so the lower panel shows the difference from the straight line, where the circles follow the curve and not the dashed line at 0. The test compares every cell with the solid line, within 0.1 % of the change.

**What this check cannot show.** The tables of the test are built from the same law, so the case checks the pressures, the lookup and the budget, but not whether real rock follows the law.

??? info "Test details"
    - Reference: Solomatov (2015), Eq. 1, solved for constant properties.
    - Tolerance: 0.1 % of the temperature change plus 10⁻⁶ K in each cell, so 10⁻⁶ K after the pressure is back at its start. The enthalpy agrees to 10⁻⁶, and each heat stays below 10⁻⁹ of it.
    - Test id: `tests/test_gas_pressure_validation.py::test_the_gas_warms_and_cools_the_rock_along_its_adiabat`.
    - Command: `pytest tests/test_gas_pressure_validation.py`. It needs no downloaded tables.

[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
