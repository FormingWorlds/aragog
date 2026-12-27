# Core temperature law

## What this page checks

This page checks the [shifted pressure law](../Explanations/core_bc.md#the-temperature-profile-of-the-core) for a pure liquid iron core. We compare temperatures and gradients with analytical results, published calculations and a shock measurement. The slope controls where the core first freezes and how much heat conduction carries at the core-mantle boundary (CMB). Each case explains the comparison and gives the test and tolerance.

The Li et al. (2022) values come from `tools/verification/li2022_liquid_iron.py`, which evaluates the free energy of their Eqs. 1-4 with the coefficients of their Table 1 and integrates isentropes in volume. Its output is `tests/validation/data/li2022_liquid_iron.csv`, with a provenance file. A test checks the tool against the values that Li et al. (2022) print at the ambient melting point, 7.02 g/cm$^3$ and 1811 K: the entropy of 100.9 J/mol/K (p. 8) to 0.05 J/mol/K and the heat capacity of 837.3 J/kg/K (p. 9) to 1 % (`tests/test_li2022_liquid_iron_tool.py::test_the_model_meets_the_printed_entropy_and_heat_capacity`). The Earth-size core of the cases has a mass of $1.941 \times 10^{24}$ kg, a CMB radius of 3438.7 km and pressures of 133.3 GPa at the CMB and 367.6 GPa at the centre.

## The law, its gradient and the heat flow use one exponent

**Why this check exists.** A missing shift in the gradient changes heat flow even if the temperature is right.

**What it tests.** At each radius the test compares temperature with $T_\mathrm{cmb}[(P+P_h)/(P_\mathrm{cmb}+P_h)]^{n_\infty}$. It compares the gradient with a centred difference. Independent calculations check the conduction sink, heat flow and dynamo efficiency of Christensen et al. (2009)[^cite-christensen2009]. The property test varies the exponent from 0.05 to 1, the shift from 0 to 2500 GPa and the anchor from 500 to 30,000 K.

**How we know the right answer.** Hydrostatic balance gives $dP/dr=-\rho g$ with density $\rho$ and gravity $g$. The logarithmic slope is $n(P)=n_\infty P/(P+P_h)$.

**Why it matters.** The entropy and heat budgets must use the same gradient. The next plot compares temperatures from this law with independent calculations.

??? info "Test details"
    - Reference: the closed form of the law and of $d\ln T/dr = -n_\infty\rho g/(P+P_h)$.
    - Tolerance: relative $10^{-12}$ (law, gradient, heat flow, efficiency factor); $10^{-6}$ against the centred difference; $10^{-13}$ for the stored values of `"exact"` and `"small_radius"`.
    - Test id: `tests/test_core_profiles_power_law.py` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_profiles_power_law.py`

## Temperatures along liquid iron adiabats

**Why this check exists.** A small error in the slope can accumulate across a large pressure interval.

**What it tests.** The code starts at each CMB temperature and predicts the temperature at the inner end of the pressure interval. The test compares 3 temperature ratios and 2 centre temperatures.

**How we know the right answer.** Li et al. (2022)[^cite-li2022] give the liquid iron free energy. González-Cataldo & Militzer (2023)[^cite-gonzalezcataldo2023] give the temperatures of liquid cores in planets of 2 and 5 Earth masses.

**Why it matters.** The temperature relative to the melting curve determines which part of the core is solid.

![Temperature in K against pressure in GPa for 3 liquid iron adiabats](../assets/validation/core_power_law_temperature.svg#only-light){ width="70%" }
![Temperature in K against pressure in GPa for 3 liquid iron adiabats](../assets/validation/core_power_law_temperature_dark.svg#only-dark){ width="70%" }

**How to read the plot.** Lines give the shifted law, circles give the Li isentropes and crosses mark the 2 published centre temperatures. From lower to higher pressure the groups represent Earth, 2 and 5 Earth masses.

??? info "Test details"
    - Reference: González-Cataldo & Militzer (2023), Table I, and Li et al. (2022), Eqs. 1 to 4 and Table 1.
    - The fit uses $n=\gamma P/K_S$ at the 36 isentrope points and on the iron melting curve at 15, 20, 30, 40, 50, 70 and 100 GPa. The test takes a one-sided difference of the temperature and pressure profiles at the CMB to check the local slope.
    - The maximum absolute slope errors must match 0.00882 for the fit and 0.00928 for the defaults within 0.000005. A constant exponent of 0.35 misses the low-pressure slope by more than 0.1. The temperature tolerances alone allow this constant exponent. A separate check compares each centre to the analytic law to a relative $10^{-12}$.
    - Tolerance: 5 % for the centres (+2.37 %, -1.17 %) and 3 % for the ratios (-0.31 %, +0.04 %, +0.10 %).
    - Test id: `tests/test_core_power_law_validation.py::test_liquid_iron_centre_temperatures`, `::test_liquid_iron_isentropes` and `::test_local_exponent_fit_to_liquid_iron`.
    - Command: `pytest tests/test_core_power_law_validation.py -k liquid_iron`

## Where pure iron first freezes

**Why this check exists.** A constant exponent can give a second freezing front near the CMB.

**What it tests.** Compare logarithmic slopes from 5 to 2500 GPa. On 9 Gaussian fits to Zalmoxis structures from 0.5 to 10 Earth masses, the freezing threshold decreases outwards.

**How we know the right answer.** Divide the local melting temperature by $T/T_\mathrm{cmb}$. The result is the CMB temperature at which that point freezes. Its maximum must lie at the centre if the melting slope exceeds the adiabatic slope throughout the core.

**Why it matters.** A second front changes the location of latent heat release. At 0.5 Earth masses a constant exponent of 0.35 gives a second local maximum at the CMB.

![Logarithmic slopes of melting temperature and core temperature against pressure](../assets/validation/core_power_law_slope.svg#only-light){ width="70%" }
![Logarithmic slopes of melting temperature and core temperature against pressure](../assets/validation/core_power_law_slope_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The melting slope lies above the adiabatic slope at all sampled pressures. The dotted line at 0.35 crosses the melting slope.

**Known limit.** This compares the model curves for pure iron. The structures supply mass and pressure constraints only. All 9 records carry the convergence flag. The 2, 3, 5, 6 and 8 Earth-mass records also carry the wall time stop flag. The test checks the order of freezing on the stored intervals. It does not test the accuracy of the structure solver.

??? info "Test details"
    - Reference: hydrostatic pressure, the Aragog iron melting curve and `tests/validation/data/zalmoxis_iron_core_pressure.csv`.
    - Tolerance: strict slope order over 16,384 intervals and strict outward decrease over 2048 intervals per structure.
    - Test id: `tests/test_core_power_law_validation.py::test_pure_iron_melting_slope_exceeds_the_local_adiabat` and `::test_pure_iron_freezes_from_the_centre_on_zalmoxis_structures`.
    - Command: `pytest tests/test_core_power_law_validation.py -k pure_iron`

## The Grüneisen parameter of the law

**Why this check exists.** On an isentrope $d\ln T/d\ln P = \gamma P/K_S$, with $\gamma$ the Grüneisen parameter and $K_S$ the adiabatic bulk modulus. A law with the wrong exponent implies a wrong $\gamma$ of liquid iron.

**What it tests.** At 9 states from 280 to 320 GPa and 6000 to 8000 K, where Kraus et al. (2022)[^cite-kraus2022] give a measured $\gamma$, the test computes $\gamma = nK_S/P$ from the exponent of the code and the $K_S$ of Li et al. (2022)[^cite-li2022]. It compares this with the $\gamma$ of Li et al. (2022) at the same state.

**How we know the right answer.** Li et al. (2022) fit a free energy of liquid iron to ab initio molecular dynamics; $\gamma$ and $K_S$ follow from it by differentiation.

**Why it matters.** The same local slope determines the temperature gradient and the inferred $\gamma$.

![Grüneisen parameter against density: Li et al. (2022), the shifted law, and the band of Kraus et al. (2022)](../assets/validation/core_power_law_gamma.svg#only-light){ width="70%" }
![Grüneisen parameter against density: Li et al. (2022), the shifted law, and the band of Kraus et al. (2022)](../assets/validation/core_power_law_gamma_dark.svg#only-dark){ width="70%" }

**How to read the plot.** Each circle gives the Li value at one density, each cross the value from the law. The band shows the shock measurement.

**Known limit.** The model and the law both lie about 0.1 to 0.17 below the measured 1.51(5). The test checks agreement with Li et al. (2022).

??? info "Test details"
    - Reference: Li et al. (2022)[^cite-li2022], Eqs. 1-4 and Table 1; Kraus et al. (2022)[^cite-kraus2022], p. 3: $\gamma$ = 1.51(5) along the Hugoniot from 6000 to 8000 K and 280 to 320 GPa.
    - Tolerance: $|nK_S/P - \gamma_\text{Li}| \le 0.05$ at each state (measured $-0.0115$ to $+0.0046$). The exponent of the constant-$\alpha$ mode at an Earth CMB, 0.205, gives a $\gamma$ more than 0.5 below Li and fails.
    - Test id: `tests/test_core_power_law_validation.py::test_the_implied_gamma_is_within_005_of_li_at_the_kraus_states` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_power_law_validation.py -k gamma`

## The expansion coefficient and the heat flow at the CMB

**Why this check exists.** The law implies a thermal expansion coefficient $\alpha = n\rho c_p/P$. The constant $\alpha$ of the default mode is too large at the centre of a large core and too small at the CMB of a small one.

**What it tests.** With $c_p$ = 840 J kg$^{-1}$ K$^{-1}$ and the Li density, the test compares $\alpha$ of the law with the Li $\alpha$ at 100 GPa (4000 and 5000 K) and at 1 TPa (11,000 K). A second test computes the adiabatic heat flow $Q_k$ at the CMB of the Earth-size core (4000 K, $k$ = 130 W m$^{-1}$ K$^{-1}$) with the law, with constant $\alpha$ and with the local Li exponent, 0.322 at 136 GPa and 4000 K.

**How we know the right answer.** The Li model gives $\alpha$ and the local exponent $\gamma P/K_S$ directly.

**Why it matters.** $Q_k$ is the heat that the core loses by conduction alone. A larger $Q_k$ leaves less heat for convection and the dynamo.

![Thermal expansion coefficient against pressure on 3 Li isentropes and at 3 states, with the law and the constant value](../assets/validation/core_power_law_alpha.svg#only-light){ width="70%" }
![Thermal expansion coefficient against pressure on 3 Li isentropes and at 3 states, with the law and the constant value](../assets/validation/core_power_law_alpha_dark.svg#only-dark){ width="70%" }

**How to read the plot.** Solid lines are the Li $\alpha$ on 3 isentropes (Earth, 2 and 5 $M_E$), dashed lines the law on the same isentropes, circles the 3 test states. The dotted line is the constant $1.35 \times 10^{-5}$ K$^{-1}$. The circles at 100 GPa almost coincide.

At 133.3 GPa the law gives 21.21 TW against 13.61 TW with constant $\alpha$, a rise of 55.9 %. Substitution of the Li exponent at 136 GPa gives about 21.4 TW for comparison.

??? info "Test details"
    - Reference: Li et al. (2022)[^cite-li2022], Eqs. 1 to 4 and Table 1.
    - Tolerance: 25 % at 100 GPa (+7.74 % and +4.94 %) and 10 % at 1 TPa (+4.65 %). The heat flow ratio must match the slope ratio to a relative $10^{-9}$. The Li estimate must exceed constant expansivity by $57\pm1$ %, and the shifted law must agree with that estimate within 3 %.
    - Test id: `tests/test_core_power_law_validation.py::test_the_implied_alpha_meets_li_at_100_gpa_and_1_tpa`, `::test_the_cmb_heat_flow_of_the_law_against_li_and_constant_alpha` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_power_law_validation.py -k "alpha or heat_flow"`

## The freezing time against planet mass

**Why this check exists.** The temperature law sets how much heat a liquid core must lose before it is solid. Kraus et al. (2022)[^cite-kraus2022] give this time against planet mass from their measured melting curve of iron.

**What it tests.** For the Zalmoxis cores of 1, 2, 3, 4, 5, 6 and 8 Earth masses, the freezing time is the drop in heat content from the CMB temperature at which the centre reaches the melting curve to the one at which the whole core is below it, divided by the CMB heat flow of Kraus et al. (2022), 80 $(M/M_E)$ mW m$^{-2}$ times the CMB area. A run of the core module at this heat flow freezes the Earth-mass core in the same time to $10^{-4}$, which shows that the time run and the heat content agree.

**How we know the right answer.** Kraus et al. (2022) give the ratio to the Earth value with its 1$\sigma$ band in their Fig. 3. We read the curve and the band twice from the figure; the reads agree to 0.0046, and to 0.0011 from 2 to 8 Earth masses. The stated reading error is 0.005. At 4 and 5 Earth masses our ratio must lie inside the band, widened by this reading error. At 2, 3, 6 and 8 Earth masses it lies outside, and the test has no reference check there.

**Why it matters.** The freezing time limits how long a core keeps a liquid part that can drive a dynamo.

![Freezing time of the core relative to the Earth value against planet mass, with Fig. 3 of Kraus et al. (2022)](../assets/validation/core_freezing_time.svg#only-light){ width="70%" }
![Freezing time of the core relative to the Earth value against planet mass, with Fig. 3 of Kraus et al. (2022)](../assets/validation/core_freezing_time_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The line and the band are the Kraus et al. (2022) curve and its 1$\sigma$ range; the circles are the shifted law. Our values follow a different shape and cross the curve between 4 and 5 Earth masses. Our ratio lies below the band at 2 and 3 Earth masses (1.09 and 1.20), inside it at 4 and 5 (1.28 and 1.35) and above it at 6 and 8 (1.42 and 1.55). The curve of Kraus et al. (2022) peaks near 1.31 at 5 Earth masses and then falls, while our values keep rising up to 8 Earth masses.

**Known limit.** This figure does not decide between the shifted law and a constant exponent. With the same exponent of 0.37 and no shift ($P_h=0$) the ratio lies inside the band at 2 and 3 Earth masses (1.149, only 0.002 above the lower edge, and 1.290) and above it from 4 Earth masses up (1.39 at 4, 1.71 at 8).

The cause of the different shape is not known. The inputs differ: Kraus et al. (2022) use their measured melting curve and structures with the core mass fraction and compressibility of the Earth; here the melting curve is the fit of Anzellini et al. (2013)[^cite-anzellini2013], the structures come from Zalmoxis (their flags are given [above](#where-pure-iron-first-freezes)), the core is pure iron and $c_p$ is constant. The centre pressures of the 5, 6 and 8 Earth-mass cores, 2.06, 2.54 and 3.55 TPa, lie above the 2 TPa range of the fit; the 8 Earth-mass centre also lies above the 3 TPa range of the model of Li et al. (2022)[^cite-li2022]. With `adiabat_mode = "exact"` the CMB reaches the melting curve before the centre from 2 Earth masses up, so that mode gives no freezing time there; at 1 Earth mass it gives 8.2 Gyr.

??? info "Test details"
    - Reference: Kraus et al. (2022), Fig. 3 and p. 3; `tests/validation/data/kraus2022_fig3.csv` with its provenance.
    - Tolerance: time run against heat content within $10^{-4}$. The ratio must lie in the 1$\sigma$ band widened by 0.005: 1.225 to 1.379 at 4 Earth masses (1.279) and 1.231 to 1.388 at 5 Earth masses (1.350).
    - Regression values of this model, not a reference: Earth-mass time 7.705 Gyr within 0.005 Gyr; ratios 1.08505, 1.19556, 1.41695 and 1.54747 at 2, 3, 6 and 8 Earth masses, relative $10^{-3}$. A pass shows that the model has not changed, not that these values are right. Kraus et al. (2022) give 6.2(3.4) Gyr for the Earth; the test does not check our time against it.
    - Test id: `tests/test_core_freezing_time.py::test_freezing_time_of_pure_iron_cores_against_kraus_fig3`; regression values in `::test_regression_of_freezing_time_ratios_without_a_reference` (slow tier).
    - Command: `pytest tests/test_core_freezing_time.py`

## Known limits

- The fit covers pure liquid iron from 15 to 2000 GPa. A least-squares fit to the local exponent at 36 isentrope points and 7 melting states gives $n_\infty=0.370403$ and $P_h=20.6615$ GPa. The largest absolute error is 0.00882. With the defaults 0.37 and 21 GPa it is 0.00928 at about 1997 GPa. The Li isentropes also enter the fit, so that comparison checks integration on the fit data.
- The slope comparison extends beyond the fit. It does not establish accuracy outside the fit range or for alloys.
- The heat capacity of the core stays 840 J kg$^{-1}$ K$^{-1}$; on the core isentropes the Li value is 774 to 814 J kg$^{-1}$ K$^{-1}$.

[^cite-anzellini2013]: Anzellini, S., Dewaele, A., Mezouar, M. et al., *[Melting of Iron at Earth's Inner Core Boundary Based on Fast X-ray Diffraction](https://doi.org/10.1126/science.1233514)*, Science, 340, 464-466, 2013. [SciX](https://scixplorer.org/abs/2013Sci...340..464A/abstract).
[^cite-christensen2009]: Christensen, U.R., Holzwarth, V. & Reiners, A., *[Energy flux determines magnetic field strength of planets and stars](https://doi.org/10.1038/nature07626)*, Nature, 457, 167-169, 2009. [SciX](https://scixplorer.org/abs/2009Natur.457..167C/abstract).
[^cite-gonzalezcataldo2023]: F. González-Cataldo, B. Militzer, *[Ab initio determination of iron melting at terapascal pressures and Super-Earths core crystallization](https://doi.org/10.1103/PhysRevResearch.5.033194)*, Physical Review Research, 5, 033194, 2023. [SciX](https://scixplorer.org/abs/2023PhRvR...5c3194G/abstract).
[^cite-kraus2022]: R. G. Kraus, R. J. Hemley, S. J. Ali, J. L. Belof, L. X. Benedict, J. Bernier, D. Braun, R. E. Cohen, G. W. Collins, F. Coppari, M. P. Desjarlais, D. Fratanduono, S. Hamel, A. Krygier, A. Lazicki, J. Mcnaney, M. Millot, P. C. Myint, M. G. Newman, J. R. Rygg, D. M. Sterbentz, S. T. Stewart, L. Stixrude, D. C. Swift, C. Wehrenberg, J. H. Eggert, *[Measuring the melting curve of iron at super-Earth core conditions](https://doi.org/10.1126/science.abm1472)*, Science, 375, 202-205, 2022.
[^cite-li2022]: Q. Li, J.-W. Xian, Y. Zhang, T. Sun, L. Vočadlo, *[Thermal properties of liquid iron at conditions of planetary cores](https://doi.org/10.1029/2021JE007015)*, Journal of Geophysical Research: Planets, 127, e2021JE007015, 2022.
