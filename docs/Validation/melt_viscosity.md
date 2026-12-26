# Viscosity of the melt

## What this page checks

With `melt_viscosity = "mgsio3"`, Aragog takes the viscosity of the melt from a law in temperature and pressure ([how it works](../Explanations/melt_viscosity.md)). Validation means here that we compare this law with values that other people measured in the laboratory or simulated atom by atom, and that we check the places in Aragog that use it. If the law were wrong, crystals would sink at the wrong speed, and a magma ocean would freeze too early or too late. Each case below says why the check exists, what it tests, how we know the right answer and why it matters, and then shows the plot.

The law is a formula with 7 fitted numbers. The first 3 cases compare it with data: measurements at the surface, the simulations of the fit, and data outside the fit. The last 3 cases check its slope, the partly molten mantle, and the 2 codes that hold it.

## The law against measurements at the surface

**Why this check exists.** A formula that is fitted to very hot melt can fail near the melting point, where a magma ocean ends its life.

**What it tests.** The law is evaluated at 1 bar and at the 4 temperatures of the laboratory data, 1987, 2135, 2157 and 2268 K. Each value must be within a factor of 1.5 of the measured one.

**How we know the right answer.** Urbain et al. (1982)[^cite-urbain1982] measured the viscosity of liquid MgSiO$_3$. We read 3 of their values from a figure of Cochain et al. (2017)[^cite-cochain2017] and 1 from a figure of Karki and Stixrude (2010)[^cite-karki2010]. Two independent readings of each point agree within 2 %.

**Why it matters.** The surface of a magma ocean is the place where the melt meets the atmosphere, and its viscosity sets how fast heat gets there.

![Viscosity of liquid MgSiO3 at 1 bar against temperature, law and measurements](../assets/validation/melt_viscosity_1bar.svg#only-light){ width="80%" }
![Viscosity of liquid MgSiO3 at 1 bar against temperature, law and measurements](../assets/validation/melt_viscosity_1bar_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature in K and the y-axis the viscosity in Pa s on a log scale. The solid line is the law. The points are the measurements, and their bars show the allowed factor of 1.5. The dashed line is a published formula for melt from 3500 to 5000 K. A pass means that the solid line crosses every bar. The dashed line runs below them: at 1987 K it gives 0.41 of the measured viscosity, and the test asserts this failure.

**Known limit.** The law lies below all 4 points, by 7 to 27 %. We knew these points when we chose the temperature $T_0$ = 1000 K of the formula, although the fit does not use them. So this case is not a blind test.

??? info "Test details"
    - Reference: Urbain et al. (1982), read from Cochain et al. (2017), Fig. 3, and Karki and Stixrude (2010), Fig. 2A; the dashed line is from Luo et al. (2021), caption of Fig. 1.
    - Tolerance: a factor of 1.5 at each point; 2 % between the 2 readings.
    - Test id: `tests/test_melt_viscosity_validation.py::test_the_law_meets_the_measured_viscosity_at_1_bar`
    - Command: `pytest -m reference_pinned tests/test_melt_viscosity_validation.py --validation-plots`

## The law against the simulations of its fit

**Why this check exists.** A wrong digit in one of the 7 coefficients, or a pressure in Pa in place of GPa, gives a smooth curve that looks plausible.

**What it tests.** The law is evaluated at 91 states from 0 to 1160 GPa and 2200 to 14,000 K. The typical distance from the simulated values must be at most a factor of 1.20, and no state may be off by more than a factor of 2.

**How we know the right answer.** Luo et al. (2021)[^cite-luo2021] and Luo and Deng (2025)[^cite-luodeng2025] calculated these viscosities from the motion of the atoms in simulated melt. We take the numbers from their published data table. The "typical distance" is the root mean square of the logarithm of the ratio, written as a factor.

**Why it matters.** These states reach 9 times the pressure at the base of the mantle of the Earth, so they cover rocky planets much larger than the Earth.

![Viscosity against pressure at 4 temperatures, and the ratio of the law to all 91 simulated states](../assets/validation/melt_viscosity_fit.svg#only-light){ width="85%" }
![Viscosity against pressure at 4 temperatures, and the ratio of the law to all 91 simulated states](../assets/validation/melt_viscosity_fit_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The x-axis is the pressure in GPa; it is linear up to 10 GPa and logarithmic above. The upper panel shows the viscosity in Pa s: lines are the law, marks the simulations, at 4 of the temperatures. The lower panel shows the law divided by the simulated value for all 91 states. The dotted lines are at 1 and at the allowed limits of 0.5 and 2. A pass means that every circle lies between the outer lines. The typical distance is a factor of 1.19.

**Known limit.** The fit uses these states, so the case checks the formula and its numbers, not its power to predict. One state is off by a factor of 1.99, just inside the limit: 8000 K at 4.3 GPa.

??? info "Test details"
    - Reference: Luo and Deng (2025), data of Fig. 7, which holds the values of Luo et al. (2021) too.
    - Tolerance: rms factor at most 1.20; each state within a factor of 2.0.
    - Test id: `tests/test_melt_viscosity_validation.py::test_the_law_matches_the_91_simulated_states_of_its_fit`
    - Command: `pytest -m reference_pinned tests/test_melt_viscosity_validation.py --validation-plots`

## The law against data outside the fit

**Why this check exists.** A fit with 7 numbers can follow its own data and still be wrong elsewhere.

**What it tests.** The law is compared with 40 values from 4 sets that the fit did not use: 2 samples measured at 1 to 8 GPa and 2 sets of simulations up to 155 GPa. The mean ratio of the law to the data must lie within a factor of 1.4 for each set.

**How we know the right answer.** Cochain et al. (2017)[^cite-cochain2017] filmed small spheres that fall through the melt in a press. Wan et al. (2007)[^cite-wan2007] and Karki and Stixrude (2010)[^cite-karki2010] simulated the melt with quantum mechanical forces, independently of the simulations of the fit.

**Why it matters.** This is the best estimate of the error of the law: a factor of about 1.4 for a set, and up to 3.4 for a single state.

![Ratio of the law to 4 published data sets against pressure](../assets/validation/melt_viscosity_blind.svg#only-light){ width="85%" }
![Ratio of the law to 4 published data sets against pressure](../assets/validation/melt_viscosity_blind_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The x-axis is the pressure in GPa and the y-axis the law divided by the published value, both on log scales. Each kind of mark is one set, and the legend gives its mean ratio. The solid line is perfect agreement; the dotted lines are the limits for the mean of a set. A pass means that each mean in the legend is between 0.71 and 1.4. Single marks may lie outside.

**Known limit.** The scatter is large. Below 1950 K the law is 1.4 to 3.4 times above the measurements, so it is too stiff in the coldest melt. The simulations of Karki and Stixrude at 4000 K are on average 1.6 times stiffer than the law.

??? info "Test details"
    - Reference: Cochain et al. (2017), Table 2; Wan et al. (2007), Table II; Karki and Stixrude (2010), Fig. 2A, states without water.
    - Tolerance: geometric mean of each set within a factor of 1.4; the formula of Luo et al. (2021) for hot melt misses this for sample 1 and for Wan et al.
    - Test id: `tests/test_melt_viscosity_validation.py::test_the_law_meets_data_that_it_was_not_fitted_to`
    - Command: `pytest -m reference_pinned tests/test_melt_viscosity_validation.py --validation-plots`

## The slope of the law in temperature

**Why this check exists.** The solver needs to know how the viscosity changes when a cell warms up by a little. A wrong sign or a slope of 0 does not stop a run; it makes the solver slow or lets it fail.

**What it tests.** At the 91 states the slope that JAX derives from the code must equal 2 other values: the closed form $-1000\,B/(T - 1000)^2$, and the change of the NumPy law between 2 nearby temperatures. It must be negative at each state, because hot melt is thinner.

**How we know the right answer.** The closed form is the derivative of the formula on paper. The test takes $B$ from 2 values of the law, not from the coefficients in the code.

**Why it matters.** CVODE, the time integrator, uses this slope in its Jacobian.

![Size of the slope of the logarithm of the viscosity against temperature at 4 pressures](../assets/validation/melt_viscosity_slope.svg#only-light){ width="80%" }
![Size of the slope of the logarithm of the viscosity against temperature at 4 pressures](../assets/validation/melt_viscosity_slope_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature in K. The y-axis is the drop of $\ln \eta$ per 1000 K on a log scale. Lines are the closed form at 4 pressures and marks the slope that JAX derives. A pass means that the marks lie on the lines. All values are positive, so the viscosity falls with temperature everywhere.

??? info "Test details"
    - Reference: derivative of the law, $\partial \ln \eta/\partial T = -1000\,B(P)/(T - 1000)^2$.
    - Tolerance: relative 1e-10 against the closed form, 1e-5 against the difference of 2 values; negative at each state.
    - Test id: `tests/test_melt_viscosity_validation.py::test_the_slope_in_temperature_is_that_of_the_law`
    - Command: `pytest -m reference_pinned tests/test_melt_viscosity_validation.py --validation-plots`

## The mix of melt and crystals

**Why this check exists.** In a partly molten cell the law gives only the melt side of the viscosity. A code that reads it at the temperature of the liquidus, or that mixes the viscosities and not their logarithms, gives a mush that locks at the wrong melt fraction.

**What it tests.** A column of entropy runs from solid to melt at 10, 50 and 130 GPa, with a solid of 10$^{21}$ Pa s. In clear melt the viscosity of the node must be that of the law. At the transition, at a melt fraction of 0.4, it must be the geometric mean of the solid and the melt: the square root of their product.

**How we know the right answer.** Both follow from the definition of the [rheological transition](../Explanations/phase_transitions.md#rheological-transition): at its centre the weight of each side is 1/2 in the logarithm. The test calculates the melt side from the temperature that the evaluator gives for the node.

**Why it matters.** The viscosity of the mush sets the speed at which crystals and melt separate, and so the time that a mantle needs to freeze.

![Viscosity against melt fraction, for the law and for a constant of 100 Pa s](../assets/validation/melt_viscosity_mush.svg#only-light){ width="100%" }
![Viscosity against melt fraction, for the law and for a constant of 100 Pa s](../assets/validation/melt_viscosity_mush_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The x-axis of both panels is the melt fraction and the y-axis the viscosity in Pa s on a log scale. The left panel shows the full range at 50 GPa: the solid line uses the law, the dotted line a constant of 100 Pa s. Both have the same solid side. The right panel shows the melt side at the 3 pressures. A pass means that the curves meet the 2 calculated values, at a melt fraction of 0.4 and in clear melt; the tolerance is too small to see.

??? info "Test details"
    - Reference: definition of the blend, $\eta = \sqrt{\eta_\mathrm{solid}\,\eta_\mathrm{melt}}$ at the transition; law at the state of the node in clear melt.
    - Tolerance: relative 1e-10, in both codes; the melt at the temperature of the liquidus misses by more than 10 %.
    - Test id: `tests/test_melt_viscosity_validation.py::test_the_mush_blends_the_solid_with_the_melt_at_the_node`
    - Command: `pytest -m reference_pinned tests/test_melt_viscosity_validation.py --validation-plots`

## The law in both codes

**Why this check exists.** Aragog evaluates its equations in 2 ways: with NumPy for its output and its step control, and with JAX inside the solver. If the 2 differed, the output would not describe the state that the solver reached.

**What it tests.** Both versions are evaluated at 1000 states: 40 temperatures from 1000 to 14,000 K and 25 pressures from 0 to 1500 GPa. The logarithms of the viscosity must agree to 1e-12.

**How we know the right answer.** The formula is the same, so the results may differ only by the rounding of the last digits.

**Why it matters.** The law exists only once in the source code, and this case keeps it so in effect: a second copy with other numbers would fail.

![Largest difference between the JAX and the NumPy law at each temperature](../assets/validation/melt_viscosity_two_codes.svg#only-light){ width="80%" }
![Largest difference between the JAX and the NumPy law at each temperature](../assets/validation/melt_viscosity_two_codes_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x-axis is the temperature in K and the y-axis the largest difference of log$_{10}\,\eta$ over the 25 pressures. The dotted line is the tolerance. A pass means that all circles lie below it. A difference of 0 is drawn below the lower edge.

??? info "Test details"
    - Reference: the NumPy version of the law.
    - Tolerance: absolute 1e-12 in log$_{10}\,\eta$.
    - Test id: `tests/test_melt_viscosity_validation.py::test_both_codes_hold_the_same_law`
    - Command: `pytest -m reference_pinned tests/test_melt_viscosity_validation.py --validation-plots`

The [PROTEUS validation](https://proteus-framework.org/PROTEUS/Validation/interior_energetics/melt_viscosity.html) checks the law in a coupled run and in the thin layer at the surface of a magma ocean.

Last verified: 2026-12-26

[^cite-cochain2017]: B. Cochain, C. Sanloup, C. Leroy, Y. Kono, *[Viscosity of mafic magmas at high pressures](https://doi.org/10.1002/2016GL071600)*, Geophysical Research Letters, 44, 818-826, 2017. [SciX](https://scixplorer.org/abs/2017GeoRL..44..818C/abstract).
[^cite-karki2010]: B. B. Karki, L. P. Stixrude, *[Viscosity of MgSiO$_3$ liquid at Earth's mantle conditions: implications for an early magma ocean](https://doi.org/10.1126/science.1188327)*, Science, 328, 740-742, 2010. [SciX](https://scixplorer.org/abs/2010Sci...328..740K/abstract).
[^cite-luo2021]: H. Luo, B. B. Karki, D. B. Ghosh, H. Bao, *[Anomalous behavior of viscosity and electrical conductivity of MgSiO$_3$ melt at mantle conditions](https://doi.org/10.1029/2021GL093573)*, Geophysical Research Letters, 48, e2021GL093573, 2021. [SciX](https://scixplorer.org/abs/2021GeoRL..4893573L/abstract).
[^cite-luodeng2025]: H. Luo, J. Deng, *[Thermophysical states of MgSiO$_3$ liquid up to terapascal pressures: implications for magma oceans in super-Earths and sub-Neptunes](https://doi.org/10.1029/2024JE008678)*, Journal of Geophysical Research: Planets, 130, e2024JE008678, 2025. [SciX](https://scixplorer.org/abs/2025JGRE..13008678L/abstract).
[^cite-urbain1982]: G. Urbain, Y. Bottinga, P. Richet, *[Viscosity of liquid silica, silicates and alumino-silicates](https://doi.org/10.1016/0016-7037(82)90059-X)*, Geochimica et Cosmochimica Acta, 46, 1061-1072, 1982. [SciX](https://scixplorer.org/abs/1982GeCoA..46.1061U/abstract).
[^cite-wan2007]: J. T. K. Wan, T. S. Duffy, S. Scandolo, R. Car, *[First-principles study of density, viscosity, and diffusion coefficients of liquid MgSiO$_3$ at conditions of the Earth's deep mantle](https://doi.org/10.1029/2005JB004135)*, Journal of Geophysical Research: Solid Earth, 112, B03208, 2007. [SciX](https://scixplorer.org/abs/2007JGRB..112.3208W/abstract).
