# Core temperature law

## What this page checks

This page checks the power-law temperature profile of the core, `adiabat_mode = "power_law"`, in which $T = T_\text{cmb}(P/P_\text{cmb})^n$ with $n = 0.35$ by default ([explanation](../Explanations/core_bc.md#the-temperature-profile-of-the-core)). Validation here means that a test runs the code on a case with a known right answer and checks that the code gives it, within a stated tolerance. The answers are the closed form of the law, the super-Earth cores of González-Cataldo & Militzer (2023)[^cite-gonzalezcataldo2023], the liquid iron model of Li et al. (2022)[^cite-li2022] and the Grüneisen parameter measured by Kraus et al. (2022)[^cite-kraus2022]. A wrong exponent changes the centre temperature of the core, the heat that conduction carries down the adiabat at the core-mantle boundary (CMB) and so the heat left to drive a dynamo. Each case says why the check exists, what it tests, how we know the right answer and why it matters, then shows its plot where it has one and ends with a box "Test details".

The Li et al. (2022) values come from `tools/verification/li2022_liquid_iron.py`, which evaluates the free energy of their Eqs. 1-4 with the coefficients of their Table 1 and integrates isentropes in volume. Its output is `tests/validation/data/li2022_liquid_iron.csv`, with a provenance file. The Earth-size core of the cases has a mass of $1.941 \times 10^{24}$ kg, a CMB radius of 3438.7 km and pressures of 133.3 GPa at the CMB and 367.6 GPa at the centre.

## The law, its gradient and the heat flow use one exponent

**Why this check exists.** The temperature, its radial gradient, the conduction sink and the efficiency factor of the dynamo each take the law separately. One of them on the old constant-$\alpha$ form would break the energy and entropy budgets of the core.

**What it tests.** On the Earth-size core the test compares the temperature at every node with $T_\text{cmb}(P/P_\text{cmb})^n$, and the gradient with $-n\rho g T/P$ and with a centred difference. It compares the conduction sink, the adiabatic heat flow at the CMB and the efficiency factor of Christensen et al. (2009)[^cite-christensen2009] with an independent integral of the same law. A property test repeats the law for any exponent from 0.05 to 1, any CMB temperature and any radius. The constant-$\alpha$ modes keep their values on fixed inputs.

**How we know the right answer.** The law and its gradient have a closed form.

**Why it matters.** The conduction sink and the CMB gradient then use the same law, so the budget closes in the new mode as in the old one.

??? info "Test details"
    - Reference: the closed form of the law and of $d\ln T/dr = -n\rho g/P$.
    - Tolerance: relative $10^{-12}$ (law, gradient, heat flow, efficiency factor); $10^{-6}$ against the centred difference; $10^{-13}$ for the stored values of `"exact"` and `"small_radius"`.
    - Test id: `tests/test_core_profiles_power_law.py` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_profiles_power_law.py`

## The Grüneisen parameter of the law

**Why this check exists.** On an isentrope $d\ln T/d\ln P = \gamma P/K_S$, with $\gamma$ the Grüneisen parameter and $K_S$ the adiabatic bulk modulus. A law with the wrong exponent implies a wrong $\gamma$ of liquid iron.

**What it tests.** At 9 states from 280 to 320 GPa and 6000 to 8000 K, where Kraus et al. (2022)[^cite-kraus2022] give a measured $\gamma$, the test computes $\gamma = nK_S/P$ from the exponent of the code and the $K_S$ of Li et al. (2022)[^cite-li2022]. It compares this with the $\gamma$ of Li et al. (2022) at the same state.

**How we know the right answer.** Li et al. (2022) fit a free energy of liquid iron to ab initio molecular dynamics; $\gamma$ and $K_S$ follow from it by differentiation.

**Why it matters.** The exponent is a single number for all depths; this case shows that it gives the $\gamma$ of liquid iron at the pressures of a super-Earth core.

![Grüneisen parameter against density: Li et al. (2022), the law with n = 0.35, and the band of Kraus et al. (2022)](../assets/validation/core_power_law_gamma.svg#only-light){ width="70%" }
![Grüneisen parameter against density: Li et al. (2022), the law with n = 0.35, and the band of Kraus et al. (2022)](../assets/validation/core_power_law_gamma_dark.svg#only-dark){ width="70%" }

**How to read the plot.** Each circle is the Li $\gamma$ at one of the 9 states, each cross the $\gamma$ of the law at the same state. The grey band is the measured value 1.51(5). The crosses lie on or above the circles, by at most 0.027. Both lie 0.11 to 0.17 below the measured value: the law follows the ab initio model, not the shock data. The test states this gap and does not hold the law to it.

??? info "Test details"
    - Reference: Li et al. (2022)[^cite-li2022], Eqs. 1-4 and Table 1; Kraus et al. (2022)[^cite-kraus2022], p. 3: $\gamma$ = 1.51(5) along the Hugoniot from 6000 to 8000 K and 280 to 320 GPa.
    - Tolerance: $|nK_S/P - \gamma_\text{Li}| \le 0.05$ at each state (measured $-0.0004$ to $+0.027$). The exponent of the constant-$\alpha$ mode at an Earth CMB, 0.205, gives a $\gamma$ more than 0.54 below Li and fails.
    - Test id: `tests/test_core_power_law_validation.py::test_the_implied_gamma_is_within_005_of_li_at_the_kraus_states` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_power_law_validation.py -k gamma`

## The expansion coefficient and the heat flow at the CMB

**Why this check exists.** The law implies a thermal expansion coefficient $\alpha = n\rho c_p/P$. The constant $\alpha$ of the default mode is too large at the centre of a large core and too small at the CMB of a small one.

**What it tests.** With $c_p$ = 840 J kg$^{-1}$ K$^{-1}$ and the Li density, the test compares $\alpha$ of the law with the Li $\alpha$ at 100 GPa (4000 and 5000 K) and at 1 TPa (11,000 K). A second test computes the adiabatic heat flow $Q_k$ at the CMB of the Earth-size core (4000 K, $k$ = 130 W m$^{-1}$ K$^{-1}$) with the law, with constant $\alpha$ and with the local Li exponent, 0.322 at 136 GPa and 4000 K.

**How we know the right answer.** The Li model gives $\alpha$ and the local exponent $\gamma P/K_S$ directly.

**Why it matters.** $Q_k$ is the heat that the core loses by conduction alone. A larger $Q_k$ leaves less heat for convection and the dynamo.

![Thermal expansion coefficient against pressure on 3 Li isentropes and at 3 states, with the law and the constant value](../assets/validation/core_power_law_alpha.svg#only-light){ width="70%" }
![Thermal expansion coefficient against pressure on 3 Li isentropes and at 3 states, with the law and the constant value](../assets/validation/core_power_law_alpha_dark.svg#only-dark){ width="70%" }

**How to read the plot.** Solid lines are the Li $\alpha$ on 3 isentropes (Earth, 2 and 5 $M_E$), dashed lines the law on the same isentropes, circles the 3 test states. The dotted line is the constant $1.35 \times 10^{-5}$ K$^{-1}$. The law lies 18 % above Li at 136 GPa; the excess falls with pressure, to 0 near 1.3 TPa and to $-3$ % at 2 TPa.

At the Earth CMB the law gives $Q_k$ = 23.2 TW, against 13.6 TW with constant $\alpha$ (+71 %) and 21.4 TW with the Li exponent (+57 %). So the law overstates $Q_k$ by 8.7 % there.

??? info "Test details"
    - Reference: Li et al. (2022)[^cite-li2022], Eqs. 1-4 and Table 1.
    - Tolerance: 25 % at 100 GPa (measured +23.3 % at 4000 K, +20.1 % at 5000 K), 10 % at 1 TPa (measured +1.1 %). The constant $\alpha$ is 0.56 times the Li value at 100 GPa and 2.63 times at 1 TPa and fails both. $Q_k$: +71 %, +57 % and +8.7 % to 0.01, 0.01 and 0.002; constant $\alpha$ is 36 % below the Li value.
    - Test id: `tests/test_core_power_law_validation.py::test_the_implied_alpha_meets_li_at_100_gpa_and_1_tpa`, `::test_the_cmb_heat_flow_of_the_law_against_li_and_constant_alpha` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_power_law_validation.py -k "alpha or heat_flow"`

## Known limits

- One exponent holds for all masses and depths. The local exponent of the Li model rises from 0.32 at an Earth CMB to 0.375 at the centre of a 5 $M_E$ core.
- Below about 150 GPa the law is too steep: the local Li exponent is 0.31 at 100 GPa and 4000 K, and 0.28 at 70 GPa.
- The heat capacity of the core stays 840 J kg$^{-1}$ K$^{-1}$; on the core isentropes the Li value is 774 to 814 J kg$^{-1}$ K$^{-1}$.

[^cite-christensen2009]: Christensen, U.R., Holzwarth, V. & Reiners, A., *[Energy flux determines magnetic field strength of planets and stars](https://doi.org/10.1038/nature07626)*, Nature, 457, 167-169, 2009. [SciX](https://scixplorer.org/abs/2009Natur.457..167C/abstract).
[^cite-gonzalezcataldo2023]: F. González-Cataldo, B. Militzer, *[Ab initio determination of iron melting at terapascal pressures and Super-Earths core crystallization](https://doi.org/10.1103/PhysRevResearch.5.033194)*, Physical Review Research, 5, 033194, 2023. [SciX](https://scixplorer.org/abs/2023PhRvR...5c3194G/abstract).
[^cite-kraus2022]: R. G. Kraus, R. J. Hemley, S. J. Ali, J. L. Belof, L. X. Benedict, J. Bernier, D. Braun, R. E. Cohen, G. W. Collins, F. Coppari, M. P. Desjarlais, D. Fratanduono, S. Hamel, A. Krygier, A. Lazicki, J. Mcnaney, M. Millot, P. C. Myint, M. G. Newman, J. R. Rygg, D. M. Sterbentz, S. T. Stewart, L. Stixrude, D. C. Swift, C. Wehrenberg, J. H. Eggert, *[Measuring the melting curve of iron at super-Earth core conditions](https://doi.org/10.1126/science.abm1472)*, Science, 375, 202-205, 2022.
[^cite-li2022]: Q. Li, J.-W. Xian, Y. Zhang, T. Sun, L. Vočadlo, *[Thermal properties of liquid iron at conditions of planetary cores](https://doi.org/10.1029/2021JE007015)*, Journal of Geophysical Research: Planets, 127, e2021JE007015, 2022.
