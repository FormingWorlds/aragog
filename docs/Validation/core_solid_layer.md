# Heat flow through a frozen core

## What this page checks

This page checks how much heat a frozen iron core loses ([explanation](../Explanations/core_solid_layer.md)). The code puts a cold layer of solid iron between the core and the mantle, and this layer limits the heat flux at the core-mantle boundary (CMB).

Validation here means that we run the code on a case where we know the right answer from another source, and check that the code gives that answer. The sources are laboratory measurements, 2 published sets of convection runs, an exact solution, a second way to solve the equations, and the conservation of energy.

If this part were wrong, a frozen core would cool at the wrong rate. The mantle above it would then freeze too early or too late.

Each case says why the check exists, what it tests, how we know the right answer and why it matters. Then it shows a plot or a table, and the test details.

**Known limit.** No case tests the creep law at the pressure of a large core, near 1000 GPa: we know no measurement there. No case tests convection with the stress exponent 4 of the creep law; the runs below have the exponents 1 and 3.

## The creep law against the measured steps

**Why this check exists.** A wrong constant or a wrong unit in the creep law would change the viscosity of the iron by orders of magnitude, and no conservation check would see it.

**What it tests.** The creep law gives the rate at which solid iron deforms under a stress. Nishihara et al. (2023)[^cite-nishihara2023] squeezed iron at a set rate and measured the stress, in 23 steps between 823 and 873 K. The test asks the code for the stress at each of these rates and temperatures, and compares it with the measured stress. A second plot shows how far the iron of a planet is from the measurements.

**How we know the right answer.** The measured values are in Table 1 of the paper. As in the paper, all steps are brought to a pressure of 17 GPa, and the stresses of each laboratory run carry 1 correction factor. The paper prints only the range of these factors, so the test takes its own fit. The markers of Fig. 7a of the paper, read from the figure, check the result: they carry the factors of the authors.

**Why it matters.** The viscosity of the iron sets the thickness of the cold layer, and with it the heat flux of a frozen core.

![Strain rate against stress at 3 temperatures: the creep law of the code, the measured steps and the markers of the published figure](../assets/validation/core_solid_creep_law.svg#only-light){ width="70%" }
![Strain rate against stress at 3 temperatures: the creep law of the code, the measured steps and the markers of the published figure](../assets/validation/core_solid_creep_law_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the stress in GPa, the vertical axis the strain rate in 1/s. Each line is the law of the code at 1 temperature. The filled marks are the measured steps, in the colour of their temperature. The open circles are the markers of the published figure at 823 and 873 K, and each lies on a filled mark. The law passes when the marks scatter evenly around the line of their colour.

![Strain rate at 1 GPa against melting point over temperature: the creep law, the measured steps and the range of a planet](../assets/validation/core_solid_creep_distance.svg#only-light){ width="70%" }
![Strain rate at 1 GPa against melting point over temperature: the creep law, the measured steps and the range of a planet](../assets/validation/core_solid_creep_distance_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the melting point divided by the temperature: 1 is iron at its melting point, larger values are colder iron. The vertical axis is the strain rate divided by the fourth power of the stress. The line is the law, the dots are the measurements. The shaded band is the solid iron layer of a planet of 8 Earth masses. The law bridges the gap between them; no measurement lies in the band.

??? info "Test details"
    - Reference: Nishihara et al. (2023), Table 1 above 800 K (23 steps) and Fig. 7a (22 markers).
    - Tolerance: median of measured over computed stress within 5 % (it is 2.0 %), each step within 25 % (0.82 to 1.19); markers of the figure within 2 % in stress and 10 % in rate (they are 1.1 % and 8.3 % at most). With the stress exponent 3 the median is 1.27, with an activation enthalpy 20 kJ/mol too low 2.07; both fail.
    - Test id: `tests/test_solid_layer_validation.py::test_the_creep_law_meets_the_measured_steps_of_iron`
    - Command: `pytest tests/test_solid_layer_validation.py -k measured_steps` (add `--validation-plots` to write the plot pairs)

## A sphere heated from within

**Why this check exists.** The code does not compute the convection of the iron. It takes the cold layer at the limit where convection starts, a Rayleigh number of 20. A wrong number, or a wrong power of the Rayleigh number, would change the flux for every law.

**What it tests.** A solid sphere of constant viscosity makes heat inside and loses it at its surface. The code gives the contrast at which its layer carries this heat, for Rayleigh numbers from $10^5$ to $3 \times 10^8$. The result is compared with the mean temperature of the sphere.

**How we know the right answer.** Deguen et al. (2013)[^cite-deguen2013] computed the convection of such a sphere in 3 dimensions. The 8 points come from the vector data of their Fig. 11a, and a separate read of the same 8 points from the page image agrees with them to 0.1 %.

**Why it matters.** The number 20 was chosen with this figure, so the height of the line is a calibration. Its slope over 3.5 powers of 10 is the test.

![Mean excess temperature of a heated sphere against the Rayleigh number: the layer of the code and the published convection runs](../assets/validation/core_solid_sphere.svg#only-light){ width="70%" }
![Mean excess temperature of a heated sphere against the Rayleigh number: the layer of the code and the published convection runs](../assets/validation/core_solid_sphere_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the Rayleigh number of the sphere. The vertical axis is its mean temperature above the surface, in units of $S r^2 / (6 \kappa)$, with the heating rate $S$, the radius $r$ and the diffusivity $\kappa$. The diamonds are the published runs, the line is the code, and the dashed lines are the limits of the test. All diamonds must lie between the dashed lines.

??? info "Test details"
    - Reference: Deguen et al. (2013), Fig. 11a, 8 points.
    - Tolerance: 10 % at each point (the largest miss is 6.5 %); slope -0.25 within 0.02 (the runs give -0.238). The critical number 1708 of a layer between rigid plates misses each point by more than a factor 2.5.
    - Test id: `tests/test_solid_layer_validation.py::test_the_critical_number_gives_the_temperature_of_a_heated_sphere`
    - Command: `pytest tests/test_solid_layer_validation.py -k heated_sphere` (add `--validation-plots` to write the plot pair)

## Runs with creep that depends on the stress

**Why this check exists.** The iron of the creep law flows more easily under a larger stress. The code takes the stress from the weight of the cold layer. If this estimate were wrong, the flux would be right for a constant viscosity and wrong for real iron.

**What it tests.** The heat flow through a box that is heated from below, with the stress exponent 3 in place of 1. The critical Rayleigh number comes from the runs with the exponent 1 at the same heat flow. So the test sees only the step from 1 to 3.

**How we know the right answer.** Christensen (1985)[^cite-christensen1985] computed the convection in such boxes and lists the heat flow of 11 runs with the exponent 3 and 1 viscosity law at each temperature.

**Why it matters.** The creep law of iron has the exponent 4, and we know no convection runs for it. The step from 1 to 3 is the closest test.

![Heat flow of the layer over that of the convection runs against the Rayleigh number](../assets/validation/core_solid_boxes.svg#only-light){ width="70%" }
![Heat flow of the layer over that of the convection runs against the Rayleigh number](../assets/validation/core_solid_boxes_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the Rayleigh number of the run, the vertical axis the heat flow of the code divided by that of the run. The value 1 is perfect. The filled dots are the 11 runs of the test and must lie in the shaded band. The open marks are context and not tested: 19 runs in which cold material is also stiffer. The layer gives 0.72 to 0.88 of their heat flow.

??? info "Test details"
    - Reference: Christensen (1985), Tables I and IV, Rayleigh numbers 200 to 50,000.
    - Tolerance: 25 % at each run (the ratios are 0.82 to 1.01). Without the conversion between a stress in shear and in compression the ratios are 1.27 to 1.57, and each run fails.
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

## The energy of a core that freezes or melts

**Why this check exists.** The flux falls within 0.01 K when the core freezes. A solver that steps over this change, or that holds the core temperature too loosely, loses heat: the heat that leaves the core is then not the heat that enters the mantle.

**What it tests.** Short calls of the solver with a mantle of 1 Earth mass over a pure iron core. In 2 cases the core cools through its melting point, in calls of 15 and 60 years. In a third case a heat source in the core melts the frozen iron again.

**How we know the right answer.** Energy is conserved. The change of the heat content of the core, less the heat of the source, equals the heat through the CMB.

**Why it matters.** A coupled run makes hundreds of such calls. An error of 1 sign adds up and shifts the time at which the mantle freezes.

This case has no plot: each call gives 1 comparison of 2 numbers.

??? info "Test details"
    - Reference: conservation of energy.
    - Tolerance: 1e-6 relative for each call.
    - Test id: `tests/test_solid_layer_solver.py::test_a_short_call_over_the_melting_point_keeps_the_energy`
    - Command: `pytest tests/test_solid_layer_solver.py -k keeps_the_energy -o "addopts="` (needs the test tables in `ARAGOG_TEST_EOS_DIR`)

## A restart while the core freezes

**Why this check exists.** A long run stops and resumes many times. A layer that remembers something outside the saved state would give other rows after a restart.

**What it tests.** A call ends inside the 0.01 K in which the layer builds up. Then the same solver goes on, and a new solver starts from the saved temperatures. A further test runs the same freezing with the NumPy version of the rates in place of the JAX version.

**How we know the right answer.** The 2 continuations solve the same equations from the same state, so they must be equal in every digit. The NumPy version is a second implementation.

**Why it matters.** PROTEUS builds a new solver at each resume.

This case has no plot: the 2 continuations are equal bit for bit.

??? info "Test details"
    - Reference: the continuation without a restart; the NumPy version of the rates.
    - Tolerance: bit equality for the restart; 1e-6 K in the core temperature and 0.01 K in the iron surface between NumPy and JAX.
    - Test id: `tests/test_solid_layer_solver.py::test_a_restart_inside_the_ramp_repeats_the_rows`, `tests/test_solid_layer_solver.py::test_the_solver_without_jax_freezes_the_core_in_the_same_way`
    - Command: `pytest tests/test_solid_layer_solver.py -k "restart or without_jax" -o "addopts="` (needs the test tables in `ARAGOG_TEST_EOS_DIR`)

[^cite-christensen1985]: U. R. Christensen, *[Heat transport by variable viscosity convection II: pressure influence, non-Newtonian rheology and decaying heat sources](https://doi.org/10.1016/0031-9201(85)90051-2)*, Physics of the Earth and Planetary Interiors, 37, 183-205, 1985.
[^cite-deguen2013]: R. Deguen, T. Alboussière, P. Cardin, *[Thermal convection in Earth's inner core with phase change at its boundary](https://doi.org/10.1093/gji/ggt202)*, Geophysical Journal International, 194, 1310-1334, 2013.
[^cite-nishihara2023]: Y. Nishihara, S. Doi, N. Tsujino, D. Yamazaki, K. N. Matsukage, Y. Tsubokawa, T. Yoshino, A. R. Thomson, Y. Higo, Y. Tange, *[Rheology of Hexagonal Close-Packed (hcp) Iron](https://doi.org/10.1029/2022JB026165)*, Journal of Geophysical Research: Solid Earth, 128, e2022JB026165, 2023.
