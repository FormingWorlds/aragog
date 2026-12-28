# Mantle pressure under a changing atmosphere

## What this page checks

A magma ocean releases gas while it freezes. The gas lies on the mantle, so its weight raises the pressure at every depth, and rock that is pressed gets hotter. This page checks that Aragog gives the rock the right temperature when the pressure of the gas changes ([Pressures that follow the atmosphere](../Explanations/pressure_eos.md#pressures-that-follow-the-atmosphere)). The right answer is a formula that can be solved by hand. A wrong temperature at the surface changes the heat that the planet radiates, and so the time at which the magma ocean ends.

PROTEUS checks the same rule with a planet structure and with coupled runs, in the Validation tab of its documentation.

## The rock warms along its adiabat

**Why this check exists.** Three faults would give a wrong temperature here. The code could add the pressure and keep the old temperature. It could add the change of the pressure 2 times. It could also count the enthalpy that the pressure adds as heat, and warm the rock too much.

**What it tests.** A mantle at $T_0 = 3000$ K lies under a gas of about 12.8 kbar. Its thermal expansivity $\alpha = 3\times10^{-5}$ K$^{-1}$, its density $\rho = 4000$ kg/m³ and its heat capacity $c_p = 1500$ J/(kg K) are the same everywhere. The surface pressure then changes by $\Delta P$ = +1, +10 and -10 kbar and goes back to its start. After each change Aragog solves 100 years in which no heat enters or leaves, so the entropy of each cell must stay the same. The test also checks that the heat budget stays at 0 while the pressure adds the enthalpy $\Delta P/\rho$.

**How we know the right answer.** Solomatov (2015)[^cite-solomatov2015] gives in Eq. 1 the temperature change of rock at constant entropy, $dT/dP = \alpha T/(\rho c_p)$. With constant properties the solution is

$$
T = T_0 \exp\!\left(\frac{\alpha\,\Delta P}{\rho\,c_p}\right).
$$

The rock warms by 1.5004 K for 1 kbar and by 15.038 K for 10 kbar, and it cools by 14.963 K for 10 kbar less.

**Why it matters.** The gas of a planet with much water can grow by 10 kbar and more while the mantle freezes. The ground is then hotter by tens of kelvin at the same entropy.

![Temperature change of the rock against the change of the surface pressure](../assets/validation/gas_pressure_adiabat.svg#only-light)
![Temperature change of the rock against the change of the surface pressure](../assets/validation/gas_pressure_adiabat_dark.svg#only-dark)

**How to read the plot.** The horizontal axis is the change of the surface pressure. The upper panel shows the change of the temperature. The circles are the solver, and they must lie on the solid line, which is the formula above. The dashed line is the straight line with the slope at 3000 K. In the upper panel the 2 lines are too close to see a difference. The lower panel therefore shows the difference from the straight line. There the circles follow the curve and not the dashed line at 0. Each circle is the mean of all cells; the test compares every cell.

??? info "Test details"
    - Reference: Solomatov (2015), Eq. 1, solved for constant properties.
    - Tolerance: 0.1 % of the temperature change plus 10⁻⁶ K in each cell, so 10⁻⁶ K after the pressure is back at its start. The enthalpy agrees to 10⁻⁶, and the heat stays below 10⁻⁹ of it.
    - Limit of this case: the tables of the test are built from the same law, so it checks the pressures, the lookup and the budget, not the law.
    - Test id: `tests/test_gas_pressure_validation.py::test_the_gas_warms_and_cools_the_rock_along_its_adiabat`.
    - Command: `pytest tests/test_gas_pressure_validation.py`. It needs no downloaded tables.

[^cite-solomatov2015]: V. Solomatov, *[Magma Oceans and Primordial Mantle Differentiation](https://doi.org/10.1016/B978-0-444-53802-4.00155-X)*, Treatise on Geophysics (Second Edition), 9, 81-104, 2015.
