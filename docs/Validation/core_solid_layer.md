# Heat flow through a frozen core

## What this page checks

This page checks how much heat a frozen iron core loses ([explanation](../Explanations/core_solid_layer.md)). The code puts a cold layer of solid iron between the core and the mantle, and this layer limits the heat flux at the core-mantle boundary (CMB).

Validation here means that we run the code on a case where we know the right answer from another source, and check that the code gives that answer. The sources are laboratory measurements, 2 published sets of convection runs, an exact solution, a second way to solve the equations, and the conservation of energy.

If this part were wrong, a frozen core would cool at the wrong rate. The mantle above it would then freeze too early or too late.

Each case gives its reference and its tolerance. The last section checks the solver with the layer in it.

**Known limit.** No case tests the creep law at the pressure of a large core, near 1000 GPa: we know no measurement there. No case tests convection with the stress exponent 4 of the creep law, because we know no such run; the runs below have the exponents 1 and 3.

## The creep law against the measured steps

**Why this check exists.** A wrong constant or a wrong unit in the creep law would change the viscosity of the iron by orders of magnitude, and no conservation check would see it.

**What it tests.** The creep law gives the rate at which solid iron deforms under a stress. Nishihara et al. (2023)[^cite-nishihara2023] squeezed iron at a set rate and measured the stress, in 23 steps between 823 and 873 K and at 16.5 to 22.6 GPa. The test asks the code for the stress at each of these rates and temperatures, and compares it with the stress of the paper. For this it converts each rate to 17 GPa with the pressure term of the paper. A second plot shows how far the iron of a planet is from the measurements.

**How we know the right answer.** The paper gives the steps 2 times. Fig. 7a shows 22 of them at 17 GPa, after 1 correction of the stress for each laboratory run. We read these markers from the figure. They carry the corrections of the authors, so they test the code against numbers that we did not fit. The authors fitted their law to the same steps, so the figure tests that the code has the law of the paper, not that the law is right for iron. Table 1 lists the 23 steps as measured, without corrections, and the paper prints only the range of the corrections. For the table we fitted 1 factor for each run, and the test reads these factors from a file. The fit uses the law, so the table shows only the scatter inside each run.

**Why it matters.** The viscosity of the iron sets the thickness of the cold layer, and with it the heat flux of a frozen core.

![Strain rate against stress at 3 temperatures: the creep law of the code, the measured steps and the markers of the published figure](../assets/validation/core_solid_creep_law.svg#only-light){ width="70%" }
![Strain rate against stress at 3 temperatures: the creep law of the code, the measured steps and the markers of the published figure](../assets/validation/core_solid_creep_law_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the stress in GPa, the vertical axis the strain rate in 1/s. Each line is the law of the code at 1 temperature. The open circles are the markers of the published figure at 823 and 873 K. The filled marks are the steps of Table 1 with the fitted factors, in the colour of their temperature, and each open circle lies on 1 of them. The circles and the marks must lie close to the line of their colour: at the same rate, no stress may differ by more than 25 %, and the median by no more than 5 %.

![Strain rate at 1 GPa against melting point over temperature: the creep law, the measured steps and the range of a planet](../assets/validation/core_solid_creep_distance.svg#only-light){ width="70%" }
![Strain rate at 1 GPa against melting point over temperature: the creep law, the measured steps and the range of a planet](../assets/validation/core_solid_creep_distance_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the melting point divided by the temperature: 1 is iron at its melting point, larger values are colder iron. The vertical axis is the strain rate divided by the fourth power of the stress. The line is the law, the dots are the measurements. The shaded band is the solid iron layer of a planet of 8 Earth masses. The law bridges the gap between them; no measurement lies in the band.

??? info "Test details"
    - Reference: Nishihara et al. (2023), Table 1 above 800 K (23 steps) and Fig. 7a (22 markers).
    - Tolerance: median of the published over the computed stress within 5 %, each point within 25 %. The markers of Fig. 7a give 1.03 and 0.82 to 1.19, the steps with fitted factors 1.02 and 0.82 to 1.19. The stresses as measured, with the rates at 17 GPa, give a median of 0.96 (5 %) and a range of 0.74 to 1.75 (no limit). Each marker meets its step within 0.02 in the natural logarithm of the stress and 0.10 in that of the rate (at most 1.1 % and 8.6 % of the marker). With the stress exponent 3 the median is 1.27, with an activation enthalpy 20 kJ/mol too low 2.07; both fail.
    - Test id: `tests/test_solid_layer_validation.py::test_the_creep_law_meets_the_measured_steps_of_iron`
    - Command: `pytest tests/test_solid_layer_validation.py -k measured_steps` (add `--validation-plots` to write the plot pairs)

## A sphere heated from within

**Why this check exists.** The code does not compute the convection of the iron. It takes the cold layer at the limit where convection starts, a Rayleigh number of 20. A wrong number, or a wrong power of the Rayleigh number, would change the flux for every law.

**What it tests.** A solid sphere of constant viscosity makes heat inside and loses it at its surface. The code gives the contrast at which its layer carries this heat, for Rayleigh numbers from $10^5$ to $3 \times 10^8$. The result is compared with the mean temperature of the sphere.

**How we know the right answer.** Deguen et al. (2013)[^cite-deguen2013] computed the convection of such a sphere in 3 dimensions. The 8 points come from the vector data of their Fig. 11a, and a separate read of the same 8 points from the page image agrees with them to 0.2 %.

**Why it matters.** The number 20 was chosen with this figure, so the height of the line is a calibration. The slope of the code over 3.5 powers of 10 is the test.

![Mean excess temperature of a heated sphere against the Rayleigh number: the layer of the code and the published convection runs](../assets/validation/core_solid_sphere.svg#only-light){ width="70%" }
![Mean excess temperature of a heated sphere against the Rayleigh number: the layer of the code and the published convection runs](../assets/validation/core_solid_sphere_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the Rayleigh number of the sphere. The vertical axis is its mean temperature above the surface, in units of $S r^2 / (6 \kappa)$, with the heating rate $S$, the radius $r$ and the diffusivity $\kappa$. The diamonds are the published runs, the line is the code, and the dashed lines are the limits of the test. All diamonds must lie between the dashed lines.

??? info "Test details"
    - Reference: Deguen et al. (2013), Fig. 11a, 8 points.
    - Tolerance: 10 % at each point (the largest miss is 6.5 %); slope of the code within 0.02 of that of the runs (-0.250 and -0.238). The critical number 1708 of a layer between rigid plates misses each point by more than a factor 2.5.
    - Test id: `tests/test_solid_layer_validation.py::test_the_critical_number_gives_the_temperature_of_a_heated_sphere`
    - Command: `pytest tests/test_solid_layer_validation.py -k heated_sphere` (add `--validation-plots` to write the plot pair)

## Runs with creep that depends on the stress

**Why this check exists.** The iron of the creep law flows more easily under a larger stress. The code takes the stress from the weight of the cold layer. If this estimate were wrong, the flux would be right for a constant viscosity and wrong for real iron.

**What it tests.** The heat flow through a box that is heated from below, with the stress exponent 3 in place of 1. The critical Rayleigh number comes from the runs with the exponent 1 at the same heat flow. So the test sees only the step from 1 to 3.

**How we know the right answer.** Christensen (1985)[^cite-christensen1985] computed the convection in such boxes and lists the heat flow of 11 runs with the exponent 3 in which cold and hot material follow the same creep law. His 5 runs with the exponent 1 reach from 4.8 to 21.6 times the heat flow of conduction, and 5 of the 11 runs lie in this range. For the other 6, at 4.4 and at 23 to 93 times, the critical Rayleigh number is extended along the slope of the nearest 2 runs. They test this extension too, not only the exponent.

**Why it matters.** The creep law of iron has the exponent 4, and we know no convection runs for it. The step from 1 to 3 is the closest test.

![Heat flow of the layer over that of the convection runs against the Rayleigh number](../assets/validation/core_solid_boxes.svg#only-light){ width="70%" }
![Heat flow of the layer over that of the convection runs against the Rayleigh number](../assets/validation/core_solid_boxes_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the Rayleigh number of the run, the vertical axis the heat flow of the code divided by that of the run. The value 1 is perfect. The filled dots are the 11 runs of the test and must lie in the shaded band. The open marks are context and not tested: 19 runs in which cold material is also stiffer. The layer gives 0.72 to 0.88 of their heat flow.

??? info "Test details"
    - Reference: Christensen (1985), Tables I and IV, Rayleigh numbers 200 to 50,000.
    - Tolerance: 25 % at each run (the ratios are 0.82 to 0.88 for the 5 runs inside the range of the exponent 1 and 0.84 to 1.01 for the 6 runs outside). Without the conversion between a stress in shear and in compression the ratios are 1.27 to 1.57, and each run fails.
    - Test id: `tests/test_solid_layer_validation.py::test_the_layer_meets_box_runs_with_the_stress_exponent_three`
    - Command: `pytest tests/test_solid_layer_validation.py -k box_runs` (add `--validation-plots` to write the plot pair)

## Two layers in series

**Why this check exists.** The iron and the mantle must carry the same heat. A root search that stops too early, or finds the wrong side, gives a temperature of the iron surface at which heat appears or vanishes.

**What it tests.** The temperature of the iron surface for iron viscosities from 1 to $10^{30}$ Pa s, under a mantle flux that grows with the contrast to the power 4/3.

**How we know the right answer.** With a constant viscosity the iron flux grows with the same power, and the balance has an exact solution: the iron takes the part $1 / (1 + (c/a)^{3/4})$ of the contrast, with $c$ and $a$ the coefficients of the 2 fluxes.

**Why it matters.** The 2 ends must be right too. Very soft iron must give the flux without a layer, and very stiff iron must stop the heat.

![Heat flux over the flux without a layer against the viscosity of the solid iron: code and exact solution](../assets/validation/core_solid_limits.svg#only-light){ width="70%" }
![Heat flux over the flux without a layer against the viscosity of the solid iron: code and exact solution](../assets/validation/core_solid_limits_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the viscosity of the iron in Pa s, the vertical axis the heat flux divided by the flux without a layer. The line is the exact solution, the circles are the code. The circles must lie on the line; the tolerance is too small to see.

??? info "Test details"
    - Reference: exact solution of 2 layers in series.
    - Tolerance: 1e-8 of the contrast at 16 viscosities, for the NumPy and the JAX version; above 95 % of the flux without a layer at 1 Pa s and below 1e-7 of it at $10^{30}$ Pa s.
    - Test id: `tests/test_solid_layer_validation.py::test_the_iron_surface_meets_the_exact_solution_of_two_layers`
    - Command: `pytest tests/test_solid_layer_validation.py -k two_layers` (add `--validation-plots` to write the plot pair)

## The flux of the creep law

**Why this check exists.** The code uses a closed formula for the flux of the layer. An error in its exponents or in a unit would change the flux for the creep law only, where no exact solution of the balance exists.

**What it tests.** The flux of the creep law for contrasts in the iron from 0.001 to 9000 K, at 2 core temperatures and 2 conductivities.

**How we know the right answer.** The test goes back to the equations behind the formula. It searches for the thickness at which the Rayleigh number is 20, with the stress in GPa as in the paper, and takes the largest flux of all layers up to the given contrast. It shares no formula with the code.

**Why it matters.** At a large contrast the cold part of the layer is too stiff to move, and the flux stops to grow. A code that misses this would let the flux fall again, and the balance with the mantle would have more than 1 solution.

![Heat flux against the temperature contrast in the iron for 2 conductivities: code and root search](../assets/validation/core_solid_flux.svg#only-light){ width="70%" }
![Heat flux against the temperature contrast in the iron for 2 conductivities: code and root search](../assets/validation/core_solid_flux_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the temperature contrast in the iron in K, the vertical axis the heat flux in W m$^{-2}$. The lines are the code, the circles are the root search. The lines rise and then stay flat at the largest flux. The circles must lie on the lines; the tolerance is too small to see.

??? info "Test details"
    - Reference: Nishihara et al. (2023), Eq. 5, solved with a root search over the thickness of the layer.
    - Tolerance: 1e-9 relative at 32 states; the flux never falls when the contrast grows.
    - Test id: `tests/test_solid_layer_validation.py::test_the_flux_solves_the_layer_equations`
    - Command: `pytest tests/test_solid_layer_validation.py -k layer_equations` (add `--validation-plots` to write the plot pair)

## The solver with the layer

The cases above check the layer alone. The tests of this section run the whole solver, with a mantle of 0.75 Earth masses over a pure iron core. They compare numbers with numbers, so they have no plot.

**Energy.** The flux falls by a large factor over 0.01 K when the core freezes. A solver that steps over this change, or that holds the core temperature too loosely, loses heat: the heat that leaves the core is then not the heat that enters the mantle. A coupled run makes hundreds of calls, and errors of the same sign add up. In 2 cases the core starts 0.5 K above its melting point and cools, for 15 and for 60 years. With a law, the 15 years end inside the 0.01 K and the 60 years below the melting point. In a third case the iron starts frozen, 0.05 K below its melting point, and a heat source in the core melts it. The table gives the heat that the core loses, with the heat of the source, over the heat that passes the CMB, less 1. The limit for the size of this number is $10^{-6}$ for each of these calls.

| `solid_creep` | Freezes, 15 years | Freezes, 60 years | Melts, 15 years |
|---|---|---|---|
| `"none"` | $-7 \times 10^{-7}$ | $-6 \times 10^{-7}$ | $-4 \times 10^{-7}$ |
| `"constant"`, $10^{14}$ Pa s | $5 \times 10^{-8}$ | $1 \times 10^{-7}$ | $-2 \times 10^{-7}$ |
| `"nishihara2023"` | $7 \times 10^{-8}$ | $1 \times 10^{-7}$ | $-2 \times 10^{-7}$ |

The relative limit does not hold for a call that moves almost no heat. A core that starts at the temperature of the mantle loses 160 times less heat in 15 years than a core that starts 300 K above its melting point. The error is $9 \times 10^{-6}$ of this small heat. In joules it is 6 times smaller than the error of the hot core.

The tests do not cover the long calls of a coupled run. In a PROTEUS run of a planet of 10 Earth masses, the core freezes in a call of 3,300 years. This call misses $6 \times 10^{-6}$ with `"nishihara2023"`. The same call with `"none"` misses $5 \times 10^{-6}$, so the layer is not the main cause. Errors of both signs occur, and the sum over the run down to 2 % melt misses $2 \times 10^{-7}$ with the law.

**Restart.** PROTEUS builds a new solver at each resume. A call ends inside the 0.01 K in which the layer builds up. Then the same solver goes on, and a new solver starts from the saved state. Both solve the same equations from the same state, so they must be equal in every digit, and they are.

**Two versions of the rates.** The solver can take its rates from JAX or from NumPy. The same freezing with both must give the same core temperature to $10^{-6}$ K and the same iron surface to 0.01 K.

??? info "Test details"
    - Reference: conservation of energy; the continuation without a restart; the NumPy version of the rates.
    - Tolerance: 1e-6 relative for the energy of each call, 2e-5 for the core that starts at the temperature of the mantle; bit equality for the restart; 1e-6 K in the core temperature and 0.01 K in the iron surface between NumPy and JAX.
    - Test ids: in `tests/test_solid_layer_solver.py`, `test_a_short_call_over_the_melting_point_keeps_the_energy`, `test_a_core_that_starts_in_balance_with_the_mantle_keeps_the_energy`, `test_a_core_that_starts_far_above_its_melting_point_keeps_the_energy`, `test_a_restart_inside_the_ramp_repeats_the_rows` and `test_the_solver_without_jax_freezes_the_core_in_the_same_way`
    - Command: `pytest tests/test_solid_layer_solver.py -o "addopts="` (needs the test tables in `ARAGOG_TEST_EOS_DIR`)

[^cite-christensen1985]: U. R. Christensen, *[Heat transport by variable viscosity convection II: pressure influence, non-Newtonian rheology and decaying heat sources](https://doi.org/10.1016/0031-9201(85)90051-2)*, Physics of the Earth and Planetary Interiors, 37, 183-205, 1985.
[^cite-deguen2013]: R. Deguen, T. Alboussière, P. Cardin, *[Thermal convection in Earth's inner core with phase change at its boundary](https://doi.org/10.1093/gji/ggt202)*, Geophysical Journal International, 194, 1310-1334, 2013.
[^cite-nishihara2023]: Y. Nishihara, S. Doi, N. Tsujino, D. Yamazaki, K. N. Matsukage, Y. Tsubokawa, T. Yoshino, A. R. Thomson, Y. Higo, Y. Tange, *[Rheology of Hexagonal Close-Packed (hcp) Iron](https://doi.org/10.1029/2022JB026165)*, Journal of Geophysical Research: Solid Earth, 128, e2022JB026165, 2023.
