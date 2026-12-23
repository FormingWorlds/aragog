# Core module verification

## What this page checks

This page checks how Aragog models the core and the heat that crosses the core-mantle boundary (CMB). The sections form 5 groups:

- Sections 1 to 15 cover the `core_module` boundary condition ([core_bc.md](../Explanations/core_bc.md)) and the `aragog.core` model behind it: the core structure, its energy budget, the CMB heat flux, inner-core growth, the dynamo and a stable layer.
- Sections 16 to 18 check that the `energy_balance`, `gradient` and `core_module` closures make the CMB node follow the core.
- Section 19 checks the repeat of a call that the ledger check refuses.
- Section 20 checks that the core budget uses the liquidus of an iron alloy with light elements.
- Section 21 checks the outer core that gets richer in light elements as the inner core grows.

Validation here means that we run the code on a case where another source gives the answer (an analytic result, a published table, a second code or a stored coupled run) and compare. If these parts were wrong, the core temperature, the CMB heat flow and the start of core freezing of a PROTEUS run would be wrong. Section 9, sections 15 to 21 and the core ledger closure of section 11 use the fixed lead-ins of each case and a collapsed box with the reference, the tolerance, the test id and the command. Section 14 gives its reference, tolerance, discrimination, test id and command in a list under its plot. The other sections state the physics a check tests, the reference and where it comes from, the value aragog gives, a figure and what it shows, the limits of the check where it has any, and the tests that pin it.

A check shows that the code solves the stated equations to the stated accuracy; whether the equations describe a real core is a separate question, which the literature comparisons in sections 5 to 8 and the limits stated with each check address.

Every number in sections 1 to 13 and every figure there is produced by `tools/verification/run_core_verification.py`, which writes the figures to `docs/figures/vv/` and the numbers to `docs/figures/vv/core_verification_values.json`; `tests/test_core_verification_page.py` checks each number on the page against that file. The script needs the SPIDER-format EOS tables (`ARAGOG_TEST_EOS_DIR`) for sections 9 and 12 and the optional `verification` dependencies for the figure style, and runs in about eight minutes on one core. Sections 9, 12, 16 and 18 and the solver tests use the aragog test tables that CI uses, `spider_eos_test_data.tar.gz` of release `test-data-v1` (sha256 `e3842bc494969571428d7f978d8f70972d40a3bc5d6ac2c09f6a96808f4079fb`), 500 pressures from 0 to 150 GPa by 200 entropies; their numbers hold for these tables. Other tables give other values. One kind of number comes from a separate measurement and says so where it appears: the closures of the stratified call heated from above (section 13), held by its smoke test. Nimmo (2015a)[^cite-nimmo2015a] is chapter 8.02 of the *Treatise on Geophysics*, and Nimmo (2015b)[^cite-nimmo2015b] is chapter 9.08.

## 1. Gaussian core structure

**What is tested.** The core density is a Gaussian in radius,

$$
\rho(r) = \rho_\mathrm{cen} \exp\left(-\frac{r^2}{L^2}\right),
$$

with $\rho_\mathrm{cen}$ the central density and $L$ the length scale, and the adiabat solves

$$
\frac{d \ln T}{dr} = -\frac{\alpha g}{c_p},
$$

with $\alpha$ the thermal expansivity, $g$ the gravity and $c_p$ the heat capacity. By default it uses the exact gravity (`adiabat_mode = "exact"`),

$$
T_a(r) = T_\mathrm{cmb} \exp\left(-\frac{\alpha\, \psi(r)}{c_p}\right),
$$

with $\psi$ the gravitational potential, zero at the CMB, on the Gauss-Legendre panel of the pressure. The closed form (`adiabat_mode = "small_radius"`)

$$
T_a(r) = T_\mathrm{cmb} \exp\left(\frac{r_\mathrm{cmb}^2 - r^2}{D^2}\right), \qquad D^2 = \frac{3 c_p}{2\pi \alpha \rho_\mathrm{cen} G},
$$

(Labrosse et al. (2001)[^cite-labrosse2001], eqs. 7 and 11, the adiabat to the same order in radius as their density and gravity, eq. 8) holds for gravity linear in $r$; Nimmo (2015a)[^cite-nimmo2015a] and thermal_history use it, so sections 5, 6, 7, 10 and 13 do too. Mass and gravity are closed-form integrals of the density; the pressure is the hydrostatic integral of $\rho g$ from the CMB inward, by 32-point Gauss-Legendre quadrature (`pressure_mode = "quadrature"`), or the third-order expansion in $r/L$ that Labrosse et al. (2001)[^cite-labrosse2001], eq. 8, use for gravity (`pressure_mode = "labrosse"`).

**Reference.** The checks run on the Earth-like test core ($\rho_\mathrm{cen} = 12500$ kg m$^{-3}$, $L = 7200$ km, $r_\mathrm{cmb} = 3480$ km). The references are an independent adaptive quadrature of the density, the linear limit of gravity near the centre, $4\pi G \rho_\mathrm{cen} r/3$, and hydrostatic balance, $dP/dr = -\rho g$.

**Result.** The core has a mass of 1.92e+24<!--k:1.m_core--> kg, a CMB density of 9896<!--k:1.rho_cmb--> kg m$^{-3}$ and a central pressure of 356.8<!--k:1.p_cen_GPa--> GPa. On this test core, $T_\mathrm{cen}/T_\mathrm{cmb}$ is 1.374<!--k:1.tcen_ratio_exact--> with the exact gravity and 1.405<!--k:1.tcen_ratio_small_radius--> in the closed form.

| Check | Relative difference |
|---|---|
| Closed-form enclosed mass and gravity against the adaptive quadrature | 3.6e-13<!--k:1.mass_rel_err--> |
| Gravity near the centre against the linear limit | 2.2e-16<!--k:1.gravity_centre_slope_rel_err--> |
| Hydrostatic balance of the pressure | 2.5e-08<!--k:1.hydrostatic_max_rel_err-->, the error of the 50 m central difference used to test it |
| Third-order pressure against the quadrature | up to 3.0e-03<!--k:1.pressure_lab_vs_quad_max_rel-->, the truncation of the expansion |

Both pressures meet the CMB anchor exactly.

![Gaussian core structure](../figures/vv/fig_08_core_structure.png)

**Figure 1.** Gaussian core structure of the Earth-like test core. (a) Density, gravity and pressure against radius. (b) Relative residual of hydrostatic balance $|dP/dr + \rho g|/\rho g$ for the quadrature pressure, and the relative difference between the third-order and the quadrature pressure; both panels share the radius axis.

**What the figure shows.** In (b) the residual of hydrostatic balance stays at or below the value of the result at every radius, and the difference of the third-order pressure is flat at its truncation level and falls to zero at the CMB, where both pressures are anchored. A pressure with a wrong slope would lift the residual by orders of magnitude. The pressure sets where the melting curve is evaluated, so the inner-core radius of a `core_module` run depends on it.

**Pinned by** `tests/test_core_profiles.py::test_density_positive_monotone_and_mass_matches_quadrature`, `::test_gravity_centre_limit_and_shell_integral` and `::test_pressure_hydrostatic_balance_and_anchor`.

## 2. Energy identities of the core budget

**What is tested.** The core cools at

$$
\frac{dT_\mathrm{cmb}}{dt} = -\frac{Q_\mathrm{cmb} - Q_\mathrm{radio}}{\tilde C(T_\mathrm{cmb})}, \qquad \tilde C = C_s + C_L + C_g,
$$

where the effective capacity $\tilde C$ adds the secular term, the latent heat of inner-core growth and the gravitational energy of the light elements it rejects, $Q_\mathrm{cmb}$ is the CMB heat flow and $Q_\mathrm{radio}$ the radiogenic power. The heat content $H(T)$ is defined so that

$$
H(T_2) - H(T_1) = \int_{T_1}^{T_2} \tilde C\, dT;
$$

the solver books the core heat change from it, so this identity is what ties the core ledger to the CMB heat. Inner-core growth starts at the onset temperature $T_\mathrm{on}$, where the adiabat first touches the melting curve at the centre, and ends at freeze-out $T_\mathrm{fr}$, where the whole core has crystallised and the latent and gravitational terms vanish.

**Reference.** The reference is the integral of $\tilde C$ by a trapezoid rule on 40001 points, on the test core of section 1 and the iron curve (`melting_curve = "iron"`) with a light-element depression. The comparison covers 150 K on either side of the growth band, the CMB temperatures from the onset to the freeze-out, where the inner core grows.

**Result.** For the iron curve with a light-element depression on the test core, onset is at 4146.7<!--k:2.t_onset--> K and freeze-out at 3688.9<!--k:2.t_freeze--> K. The heat-content difference matches the integral of $\tilde C$ to 6.6e-07<!--k:2.content_vs_integral_max_rel--> of the total; the residual above the onset is the trapezoid error of that reference at the square-root cusp of the latent term, not an error of $H$. At freeze-out the capacity drops by a factor of 3.143<!--k:2.quadratic_freeze_out_ratio--> for the Nimmo (2015b)[^cite-nimmo2015b] quadratic curve and by 50.5 %<!--k:2.iron_freeze_out_drop:-100--> for the iron curve with a light-element depression, without the gravitational term.

![Energy identities](../figures/vv/fig_09_core_energy_identities.png)

**Figure 2.** Effective heat capacity of the core across inner-core growth. (a) Secular, latent and gravitational capacities and their sum against CMB temperature, with the onset and freeze-out marked. (b) Relative difference between the heat-content difference and the integral of the total capacity at 120 temperatures, normalised by the total.

**What the figure shows.** In (a) the latent and gravitational capacities are zero outside the growth band, rise steeply below the onset, and the latent one ends in a step at the freeze-out, where the total falls back to the secular capacity. In (b) the difference stays within the value of the result at every temperature. A heat content without the latent term would differ inside the band by a share of order one. The core ledger of a `core_module` run closes only if this identity holds.

**Pinned by** `tests/test_core_budget.py::test_heat_content_difference_is_the_capacity_integral`, `::test_latent_and_gravitational_energy_conservation` (latent and gravitational capacities integrate to the geometric latent heat and gravitational energy to below 1e-6) and `::test_freeze_out_capacity_jump`.

## 3. CMB boundary-layer flux

**What is tested.** For a core hotter than the mantle side of the CMB, the CMB heat flux is

$$
q = \frac{k\, \Delta T}{\delta}, \qquad \delta = \left(\frac{\kappa\, \eta\, Ra_\mathrm{crit}}{\rho\, g\, \alpha\, \Delta T}\right)^{1/3},
$$

where $\Delta T = T_\mathrm{core} - T_m$ and $\delta$ is the boundary-layer thickness at the critical Rayleigh number (Foley & Driscoll (2016)[^cite-foley2016], eq. 20 and the text below it; Thiriet et al. (2019)[^cite-thiriet2019], eqs. 13 and 14). So $q \propto \Delta T^{4/3}$ at any $\delta$. A core colder than the mantle gains heat by conduction across the half cell only, $k\,\Delta T/\Delta r_{1/2}$, with $\Delta r_{1/2}$ the distance to the bottom mantle cell, so the flux always has the sign of $\Delta T$.

**Reference.** The law is evaluated for a bottom cell with constant properties, over a liquid and a solid base:

| Property | Value |
|---|---|
| Conductivity $k$ | 4 W m$^{-1}$ K$^{-1}$ |
| Density $\rho$ | 4000 kg m$^{-3}$ |
| Heat capacity $c_p$ | 1000 J kg$^{-1}$ K$^{-1}$ |
| Expansivity $\alpha$ | $3\times10^{-5}$ K$^{-1}$ |
| Gravity $g$ | 10 m s$^{-2}$ |
| Half cell $\Delta r_{1/2}$ | 10 km |
| Viscosity $\eta$ of the liquid base | 0.1 Pa s |
| Viscosity $\eta$ of the solid base | $10^{21}$ Pa s |

This check fixes $Ra_\mathrm{crit}$ at 450, the value Thiriet et al. (2019)[^cite-thiriet2019], Table 2, use for the upper boundary layer of their mantle, and at 1800. By default the solver takes their lower-layer law instead, eq. 16, which sets $Ra_\mathrm{crit}$ from the internal Rayleigh number of the mantle ([core_bc.md](../Explanations/core_bc.md#critical-rayleigh-number-of-the-layer)); `test_eq16_critical_rayleigh_number_by_hand` checks that law against a hand calculation.

**Result.** The convective branch has the slope 1.333<!--k:3.convective_slope--> in log-log and $Ra_\mathrm{crit} = 1800$ lowers the flux by the factor 0.630<!--k:3.ra_crit_ratio_1800_450--> $= (450/1800)^{1/3}$. At a 100 K contrast the flux is 5.55e+04<!--k:3.q_liquid_100K--> W m$^{-2}$ over the liquid base and 2.6e-03<!--k:3.q_solid_100K--> W m$^{-2}$ over a solid base, below the conduction across the half cell (0.04 W m$^{-2}$); a colder core conducts across the half cell over either base, to 2.0e-10<!--k:3.cold_core_flux_equals_conduction-->, the round-off of a contrast of $10^{-3}$ K at 4000 K.

![CMB boundary-layer flux](../figures/vv/fig_10_cmb_boundary_layer_flux.png)

**Figure 3.** Magnitude of the CMB heat flux against the core-mantle temperature contrast, for a liquid and a solid bottom cell with the properties of section 3, at $Ra_\mathrm{crit} = 450$ (solid lines) and 1800 (dashed lines); the dotted line is a core colder than the mantle, which conducts across the half cell over either base.

**What the figure shows.** The two lines of the liquid base are straight and parallel on the logarithmic axes, with the slope of the convective branch, and the dashed line lies below the solid one by the factor of the result above. The lines of the solid base have the same slope and lie below the dotted line of the colder core, which has the slope 1 of conduction: a hot core under a viscous layer loses less heat than conduction across the bottom cell would carry, and the flux does not depend on that cell. A wrong exponent in $\delta$ would change the slope of the convective lines, and a conduction floor would put the solid-base line on the dotted one. This flux sets the cooling rate of the core in a `core_module` run.

**Limits.** The properties of this check are constants; in the solver they come from the mantle phase model at the layer's mean temperature ([core_bc.md](../Explanations/core_bc.md)), and sections 9, 11 and 12 test the flux in the solver. The figure plots magnitudes, so it does not show the sign of the flux; the tests below hold the sign.

**Pinned by** `tests/test_core_boundary_layer.py` (sign, hand-computed convective value, conduction of a colder core, the boundary-layer flux under a solid base and its independence of the cell, eq. 16 by hand, $Ra_\mathrm{crit}$ scaling, continuity and slopes through zero contrast).

## 4. Inner-core nucleation

**What is tested.** The inner-core radius $r_\mathrm{icb}(T_\mathrm{cmb})$ is the radius where the adiabat crosses the melting curve. The adiabat and the melting curve both have zero radial slope at the centre, so just below the onset their difference is quadratic in $r$ and

$$
r_\mathrm{icb} \propto (T_\mathrm{on} - T_\mathrm{cmb})^{1/2}:
$$

$r_\mathrm{icb}^2$ grows at a finite rate per kelvin, and $dr_\mathrm{icb}/dT_\mathrm{cmb}$ diverges at the onset. The budget's latent and gravitational capacities need $dr_\mathrm{icb}/dT_\mathrm{cmb}$, which the code supplies by the implicit-function theorem as a custom derivative rule.

**Reference.** The references are the square-root law, which is the limit at the onset, and a central difference of the radius with a step of $10^{-3}$ of the undercooling.

**Result.** Fitted over the first 0.1 K of undercooling, the log-log slope is 0.4998<!--k:4.sqrt_slope-->; over the first kelvin the next order of the expansion lowers the slope to 0.4989<!--k:4.sqrt_slope_1K-->. The implicit-function derivative agrees with the central difference to 1.3e-06<!--k:4.jvp_vs_fd_max_rel--> from $10^{-3}$ to 30 K below the onset.

![Inner-core nucleation](../figures/vv/fig_11_inner_core_nucleation.png)

**Figure 4.** Inner-core growth below the onset. (a) Inner-core radius against undercooling, with the square-root law through the first point. (b) Relative difference between the implicit-function derivative and a central difference.

**What the figure shows.** In (a) the radius lies on the dashed square-root law at small undercooling and falls below it at the largest undercooling shown, the next order of the expansion. In (b) the difference between the two derivatives is largest at the smallest undercooling, next to the onset where the derivative diverges. A wrong derivative rule would show in (b) as a difference of order one. The latent and gravitational capacities use this derivative, so the cooling rate of a core with an inner core depends on it.

**Pinned by** `tests/test_core_verification_page.py::test_inner_core_radius_grows_as_the_square_root_of_undercooling` and `tests/test_jax_dsdt_core_module.py::test_jacobian_core_column_matches_central_differences`.

## 5. Nimmo (2015) Earth core budget

**What is tested.** The energy and entropy terms of the budget, the cooling rate and the inner-core growth rate, on a published parameter set for Earth's core.

**Reference.** Nimmo (2015a)[^cite-nimmo2015a], Table 2, p. 42, gives one parameter set for Earth's core:

| Input | Value |
|---|---|
| Central density | 12500 kg m$^{-3}$ |
| Length scale $L$ | 7272 km |
| CMB pressure | 139 GPa |
| Expansivity $\alpha$ | $1.25\times10^{-5}$ K$^{-1}$ |
| Conductivity $k$ | 130 W m$^{-1}$ K$^{-1}$ |
| Quadratic melting curve | $T_{m0} = 2677$ K, $T_{m1} = 2.95\times10^{-12}$ Pa$^{-1}$, $T_{m2} = 8.37\times10^{-25}$ Pa$^{-2}$ |
| Latent heat | 750 kJ kg$^{-1}$ |
| Light-element density jump | 560 kg m$^{-3}$ |

Table 4 (p. 46) gives the present-day energy and entropy budget at $T_c = 4180$ K for CMB heat flows of 15.2 and 12 TW without radiogenic heat. Table 5 (p. 46) gives the energy released since the onset, $23\times10^{28}$ J (secular 11.6, latent 6.9, gravitational 4.4), and from it an inner-core age of 0.73 Gyr under a constant 10 TW.

**Result.** On aragog's Gaussian core with the third-order pressure, these inputs put the inner-core boundary at 1209<!--k:5.r_icb_km--> km and 328.5<!--k:5.p_icb_GPa--> GPa at 4180 K, against the 1220 km and 328 GPa of Table 2.

At 15.2 TW and 4180 K:

| quantity | Nimmo (2015a)[^cite-nimmo2015a] | aragog |
|---|---|---|
| $Q_s$, $Q_L$, $Q_g$ (TW) | 6.1, 5.7, 3.4 | 6.06<!--k:5.Qs_15.2TW-->, 5.71<!--k:5.QL_15.2TW-->, 3.43<!--k:5.Qg_15.2TW--> |
| $Q_k$ (TW) | 15.0 | 14.97<!--k:5.Qk_15.2TW--> |
| $E_s$, $E_L$, $E_g$, $-E_k$ (MW K$^{-1}$) | 183, 327, 809, 450 | 182<!--k:5.Es_15.2TW-->, 330<!--k:5.EL_15.2TW-->, 820<!--k:5.Eg_15.2TW-->, 451<!--k:5.Ek_15.2TW--> |
| $-dT_c/dt$ (K Gyr$^{-1}$) | 104 | 103.3<!--k:5.cooling_15.2TW--> |
| $dr_\mathrm{icb}/dt$ (km Gyr$^{-1}$) | 1050 | 1075<!--k:5.growth_15.2TW--> |

Every energy and entropy term and the cooling rate agree to 1.3 percent at both heat flows (at 12 TW the cooling rate is 81.6<!--k:5.cooling_12TW--> against 82 K Gyr$^{-1}$). The inner core grows 2.4 percent faster. The growth rate is $|dr_\mathrm{icb}/dT_c|$ times the cooling rate: aragog's $|dr_\mathrm{icb}/dT_c|$ is 10406<!--k:5.Cr_m_per_K--> m K$^{-1}$ against $C_r = 10100$ m K$^{-1}$ (Table 2), a factor of 1.030, and its cooling rate is 0.994<!--k:5.cooling_ratio_15.2TW--> of Table 4. The CMB temperature has dropped by 59.3<!--k:5.delta_t_onset_K--> K since the onset, against about 60 K (p. 43), and the melting temperature at the centre is 5808<!--k:5.tm_centre_K--> K against 5800 K (Table 5).

Integrating aragog's capacities from 4180 K to the onset gives 22.2<!--k:5.Wtot_1e28J--> (10.98<!--k:5.Ws_1e28J-->, 6.83<!--k:5.WL_1e28J--> and 4.42<!--k:5.Wg_1e28J-->) $\times10^{28}$ J and 0.70<!--k:5.age_10TW_Gyr--> Gyr. The secular term, the secular capacity times the drop, is 5 percent lower, and the chapter's own numbers account for most of the gap: its Table 4 secular capacity, $Q_s$ over the cooling rate, times its 60 K drop gives 11.1<!--k:5.Ws_from_table4_1e28J--> $\times10^{28}$ J, 4 percent below its Table 5 value, while aragog's capacity is 1.0003<!--k:5.secular_capacity_vs_table4--> times that of Table 4 and its drop is 59.3 K.

The ages of Table 4, 0.59 and 0.75 Gyr, are not this integral: in our reading they are the drop since the onset times the present

$$
\tilde Q_T = \frac{Q_\mathrm{cmb}}{-dT_c/dt},
$$

over the heat flow, which on the numbers of Table 4 ($4.6\times10^{27}$ J K$^{-1}$) and a 60 K drop gives 0.58 and 0.73 Gyr, within 3 percent of the table. The same quotient on aragog's state gives 0.574<!--k:5.age_linear_15.2TW--> and 0.727<!--k:5.age_linear_12TW--> Gyr, and the integral 0.464<!--k:5.age_15.2TW--> and 0.587<!--k:5.age_12TW--> Gyr, shorter because the latent and gravitational capacities rise from zero at the onset.

The bound is 2 percent on every energy and entropy term of Table 4 and on the cooling rate, at both heat flows.

![Nimmo (2015) budget](../figures/vv/fig_12_nimmo_budget.png)

**Figure 5.** Ratio of aragog to Nimmo (2015a)[^cite-nimmo2015a], Table 4, at $T_c = 4180$ K for 15.2 and 12 TW: the energy and entropy terms, the cooling and inner-core growth rates and the inner-core age. Filled circles give aragog's age as the integral of its capacity to the onset, open circles as the drop since the onset over the present cooling rate.

**What the figure shows.** The points of the eight energy and entropy terms and of the cooling rate lie close to the line at 1, at both heat flows; the growth rate lies above it. The filled circles of the age lie far below 1 and the open circles close to it: in our reading of the chapter, the gap comes from the definition of the age, not from the budget terms. A wrong term of the budget would move its point away from 1. These terms are computed from the capacities of the `core_module` budget, which set the core cooling and the inner-core growth of a run.

**Limits.** Four quantities are documented exceptions to the bound, each held at its measured value: the inner-core growth rate (1.024<!--k:5.growth_ratio_15.2TW--> of Table 4, from $C_r$ and the cooling rate above), the inner-core age (0.786<!--k:5.age_ratio_15.2TW--> and 0.783<!--k:5.age_ratio_12TW--> of Table 4, which divides the drop by the present cooling rate), and $W_s$ and $W_\mathrm{tot}$ (0.947<!--k:5.Ws_ratio--> and 0.967<!--k:5.Wtot_ratio--> of Table 5, from the chapter's own secular capacity above). Like the chapter, these numbers use the small-radius adiabat of section 1 (`adiabat_mode = "small_radius"`); the solver default integrates the exact gravity.

**Pinned by** `tests/test_core_nimmo_benchmarks.py` (the adiabat length scale, ICB state and adiabatic heat flow of the two models in Nimmo (2015b)[^cite-nimmo2015b], ch. 9.08, Table 2, their $C_r$ from the caption of Figure 3, p. 211 (the value of model 2 is that of Nimmo (2015a), Table 2), and the ICB pressure and $\tilde Q_T$ of Nimmo (2015a)), `tests/test_core_verification_page.py::test_the_earth_budget_meets_nimmo_tables_4_and_5` and `::test_page_numbers_match_the_values`.

## 6. Budget terms against thermal_history

**What is tested.** The secular, latent and gravitational capacities and the conduction entropy sink, each against an independent core evolution code along one thermal history.

**Reference.** The `leeds` core model of thermal_history (Greenwood et al. (2021)[^cite-greenwood2021]) computes the same budget with polynomial profiles, a trapezoid quadrature on a radial grid and its own inner-core growth. The comparison runs it on the core of Nimmo (2015a)[^cite-nimmo2015a], Table 2, with:

- the Gaussian density and adiabat given to it as the first 8 terms of their Taylor series in $r^2$ (degree 14);
- the same quadratic melting curve without a light-element depression;
- a fixed latent heat of 750 kJ kg$^{-1}$;
- complete rejection of the light element at the inner-core boundary;
- the CODATA gravitational constant aragog uses.

A core-only history starts at a CMB temperature of 4400 K under a fixed CMB heat flow of 10 TW; aragog's capacities are evaluated on each thermal_history state. Inputs, versions and licence are in `tools/verification/data/`.

**Result.** The secular term agrees to 1.4e-08<!--k:6.secular_max_rel--> and the conduction entropy sink to 1.5e-07<!--k:6.conduction_sink_rel-->; the latent term agrees to 6.1e-04<!--k:6.latent_max_rel-->. The gravitational term differs by up to 3.8 %<!--k:6.gravitational_max_rel:100-->, because thermal_history enriches the outer core in the light element as the inner core grows (by the factor 1.039<!--k:6.enrichment_end--> at the end), while aragog holds the composition fixed; with that factor applied the two agree to 6.1e-04<!--k:6.gravitational_enrichment_corrected_max_rel-->.

![Budget terms against thermal_history](../figures/vv/fig_13_leeds_budget_terms.png)

**Figure 6.** Relative difference of aragog's secular, latent and gravitational capacities from those of the `leeds` model of thermal_history along its 10 TW history on the same inputs; the dotted line applies thermal_history's outer-core enrichment to aragog's gravitational term.

**What the figure shows.** The secular difference is flat over the whole history, and the latent and gravitational differences start at the inner-core onset. The gravitational difference grows as the inner core grows, and the dotted line, with the enrichment applied, falls to the level of the latent line: the enrichment explains the gap. A wrong profile integral would put a term far above these levels from its first point. The cooling rate of a `core_module` core follows from the sum of these capacities.

**Limits.** With the quadratic curve of this comparison, aragog holds the composition of the outer core fixed, so its gravitational term differs from that of a model with enrichment by the amount above. With the alloy curve and a partition coefficient $D_i$ below 1, the outer core gets richer in light elements as the inner core grows ([section 21](#21-light-elements-of-a-growing-inner-core)). The stratified layer is compared with thermal_history in [section 13](#13-stable-layer-against-thermal_history).

**Pinned by** `tests/test_core_verification_page.py::test_budget_terms_match_the_thermal_history_table`, and on the Nimmo (2015a)[^cite-nimmo2015a] state by `tests/test_core_nimmo_benchmarks.py::test_budget_terms_match_thermal_history_cross_check` and `tests/test_core_entropy.py::test_entropy_capacities_match_thermal_history`.

## 7. Dynamo criterion and field strength

**What is tested.** The entropy budget gives the entropy production available to the dynamo,

$$
\Delta E = E_s + E_L + E_g + E_R - E_k,
$$

positive when the core can sustain a dynamo. The field strength follows the energy-flux scaling of Christensen et al. (2009)[^cite-christensen2009], eq. 2,

$$
\frac{\langle B \rangle^2}{2\mu_0} = c\, f_\mathrm{ohm}\, \langle \rho \rangle^{1/3} (F q_o)^{2/3},
$$

with $c = 0.63$ and the efficiency factor

$$
F = 0.88\, \frac{\alpha\, g_\mathrm{cmb}\, r_\mathrm{cmb}}{c_p} \quad \text{or} \quad F = 0.45\, \frac{\alpha\, g_\mathrm{cmb}\, r_\mathrm{cmb}}{c_p},
$$

the first for a constant total heat flow $4\pi r^2 q_c$, the second for a convected flux that vanishes at the outer boundary (p. 168). With $f_\mathrm{ohm} = 1$, the upper end of $f_\mathrm{ohm} \le 1$ (p. 167), the field is the largest the scaling allows for that flux.

**Reference.** The references are the two efficiency factors that Christensen et al. print for their Earth inputs ($\alpha = 1.35\times10^{-5}$ K$^{-1}$, $g = 10.7$ m s$^{-2}$, $R = 3480$ km, $c_p = 840$ J kg$^{-1}$ K$^{-1}$), the minimum heat flow of Nimmo (2015a)[^cite-nimmo2015a], p. 46, for a present-day dynamo without radiogenic heat, and the internal field of Earth from Christensen et al.'s dipole field of 0.26 mT at the dynamo surface and their ratio of about 7 between the total and the dipole field (p. 168).

**Result.** With Christensen et al.'s Earth inputs the two factors are 0.527<!--k:7.F_const_flux_printed_inputs--> and 0.269<!--k:7.F_zero_outer_printed_inputs-->, against the printed 0.52 and 0.27; on the Nimmo (2015a)[^cite-nimmo2015a] core the constant-flux factor is 0.484<!--k:7.F_const_flux_profile-->, lower mainly through the lower expansivity ($1.25\times10^{-5}$ K$^{-1}$; the CMB gravity, 10.6 m s$^{-2}$, accounts for under 1 percent). On that core at $T_\mathrm{cmb} = 4180$ K the adiabatic heat flow is 14.97<!--k:7.Q_k_TW--> TW and the entropy margin vanishes at 5.14<!--k:7.dynamo_threshold_TW--> TW, against the minimum of Nimmo (2015a) of about 5 TW. Between these two heat flows the margin is positive but no flux is superadiabatic, so the field estimate is zero although the entropy budget allows a dynamo. At 17 TW the core field is 1.10<!--k:7.b_rms_17TW_mT--> mT, the order of magnitude of the 1.82<!--k:7.earth_internal_field_mT--> mT for Earth.

![Dynamo scaling](../figures/vv/fig_14_dynamo_scaling.png)

**Figure 7.** Dynamo criterion and field strength on the Nimmo (2015a)[^cite-nimmo2015a] core at $T_\mathrm{cmb} = 4180$ K. (a) Entropy margin against CMB heat flow, with the threshold where it vanishes. (b) Volume-averaged core field from Christensen et al. (2009)[^cite-christensen2009], eq. 2, with Earth's estimated internal field. The field is zero up to the adiabatic heat flow $Q_k$, 15.0<!--k:7.Q_k_TW--> TW, so also from 5.1<!--k:7.dynamo_threshold_TW--> TW, where the margin turns positive, to $Q_k$.

**What the figure shows.** In (a) the margin rises with the CMB heat flow and crosses zero at the threshold. In (b) the field is zero up to $Q_k$ and rises steeply above it, and crosses the dashed line of Earth's estimate inside the plotted range. A wrong sign of the conduction sink $E_k$ would move the zero crossing in (a), and a field computed from the total heat flow would be nonzero below $Q_k$ in (b). The entropy margin and the field strength that PROTEUS writes for a `core_module` run come from the two relations of this section.

**Limits.** Christensen et al. derive the efficiency factors for Earth's core with an inner core of 0.35 of the core radius, $L = D$, constant density and thermodynamic properties and gravity linear in radius (pp. 167 and 168); aragog applies them at every inner-core size. Their $q_o$ is the effective convected flux at the inner boundary, compositional driving included, scaled to the outer radius (p. 167); aragog takes the superadiabatic part of the CMB heat flow over the CMB area, a thermal flux only, so here $q_o$ departs from their definition. With $q_o$ defined differently, the field comparison is an order-of-magnitude check only.

Without the resolved shell (`stratification = false`) the efficiency factors of $\Delta E$ use $T_\mathrm{cmb}$, the convecting adiabat extended to the CMB. Under a stratified layer the reference of the whole-core entropy balance is the actual CMB temperature (Greenwood et al. (2021)[^cite-greenwood2021], eq. 4 and p. 9), which aragog does not resolve without the shell and which lies between $T_\mathrm{cmb}$ and $T_a(r_s)$ at the base of the layer; $\Delta E$ is then the upper end of that bracket. With the resolved shell the reference is the temperature of the top shell cell ([core_bc.md](../Explanations/core_bc.md#resolved-stable-layer-experimental)).

**Pinned by** `tests/test_core_entropy.py::test_chr09_efficiency_factors_reproduce_printed_values`, `::test_field_scaling_bounds_and_earth_magnitude` and `::test_dynamo_threshold_and_margin`.

## 8. Iron melting curve

**What is tested.** The pure-iron melting curve is the two-branch Simon-Glatzel fit of Anzellini et al. (2013)[^cite-anzellini2013], eqs. 2 and 3, p. 466; this is the PALEOS prescription. On the $\gamma$-Fe branch, with $T_0 = 1991$ K and $P_0 = 5.2$ GPa,

$$
\frac{P - P_0}{27.39} = \left(\frac{T_m}{T_0}\right)^{2.38} - 1,
$$

and on the $\epsilon$-Fe branch, from the $\gamma$-$\epsilon$-liquid triple point at 98.5 GPa and 3712 K,

$$
\frac{P - P_\mathrm{TP}}{161.2} = \left(\frac{T_m}{T_\mathrm{TP}}\right)^{1.72} - 1,
$$

with $P$ in GPa, $T_m$ the melting temperature and $P_\mathrm{TP}$ and $T_\mathrm{TP}$ the pressure and temperature of the triple point. The two branches meet with a jump at the triple point, which a $C^2$ smootherstep over a 3 GPa half-width removes. Light elements depress the curve by the factor $1 - \mathrm{depression} \times x$.

**Reference.** The reference is the unblended fit: the two branches as printed, and the PALEOS source for the pure-iron values.

**Result.** The jump of the two branches at the triple point is 0.725<!--k:8.branch_jump_K--> K; the blended curve departs from the branches by at most 0.361<!--k:8.blend_max_dev_K--> K and equals them exactly outside the blend. The depression factor is 0.88<!--k:8.depression_factor--> for $x = 0.1$ and a depression of 1.2. The pure-iron curve gives 4192.0<!--k:8.t_melt_136GPa--> K at 136 GPa and 6229.2<!--k:8.t_melt_330GPa--> K at 330 GPa.

![Iron melting curve](../figures/vv/fig_15_iron_melting_curve.png)

**Figure 8.** Iron melting curve. (a) Melting temperature against pressure of pure iron and of the iron curve with a light-element depression (legend "alloy"), with the triple point marked. (b) Blended curve minus the unblended Anzellini et al. (2013)[^cite-anzellini2013] branches around the triple point; the jump is that of the unblended fit.

**What the figure shows.** In (a) both curves rise smoothly through the triple point, and the iron curve with a light-element depression lies below the pure-iron curve at every pressure. In (b) the difference from the unblended branches is zero outside the blend and largest on both sides of the triple point; its jump there is the jump of the unblended fit, so the blended curve is continuous. Without the blend, the melting temperature would jump at the triple point, and so would the inner-core radius of a core whose inner-core boundary passes that pressure. The onset temperature and the inner-core radius of a `core_module` run with the iron curve follow from it.

**Limits.** The depression is a model choice, not part of the Anzellini fit.

**Pinned by** `tests/test_core_melting.py::test_pure_iron_pins_against_the_paleos_source`, `::test_branch_switch_matches_unblended_outside_transition` and `::test_branch_switch_deviation_and_c1_continuity`.

## 9. A CVODE solve across the inner-core onset

**Why this check exists.** Where the inner core starts to grow, the latent heat capacity of the core rises as a square root of the undercooling. A solver that steps badly over this onset books a core heat change that does not match the heat through the core-mantle boundary (CMB).

**What it tests.** The coupled right-hand side carries the core temperature as a state, so CVODE integrates the core through the onset. The quadratic melting curve of section 5 at 1.5 times its $T_{m0}$ (4015.5 K) puts the onset above the mantle base. The call starts with a core 2 K above the onset over a partly molten mantle base and lasts 16 yr. The check compares the core heat change that the solver books with the CMB heat that it books.

**How we know the right answer.** Energy conservation: the core heat change of the call must equal its CMB heat ([core closure](../Explanations/core_bc.md#energy-conservation-and-core-closure)). The bound is $10^{-6}$ for a core without a layer solved alone.

The core cools from 6414.4<!--k:9.t_core_start--> K to 6411.9<!--k:9.t_core_end--> K, through the onset at 6412.4<!--k:9.t_onset--> K. It grows an inner core of 105<!--k:9.r_icb_end_km--> km. The solver runs at an rtol of $10^{-10}$, with atol at its floor of $10^{-8}$. It books the core heat change as the integral of the effective capacity over the integrated change of the core temperature (`CoreEnergyBudget.heat_change`). That change matches the CMB heat that the solver books to 4.53e-07<!--k:9.core_vs_cmb_rel-->, within the bound.

The CMB heat reconstructed from the 131<!--k:9.n_outputs--> output times by the trapezoid rule matches to 3.5e-03<!--k:9.reconstructed_cmb_max_rel-->. This is the error of that sampling. It falls with order 1.9, 1.6 and 2.0, close to the order 2 of the trapezoid rule (`item9_cvode_onset(output_points=...)`):

| Output intervals | 65 | 130 | 260 | 520 |
|---|---|---|---|---|
| Error of the reconstructed CMB heat | 1.3e-2 | 3.5e-3 | 1.2e-3 | 2.9e-4 |

**Why it matters.** The core energy ledger of a `core_module` run rests on this closure.

![CVODE solve across the onset](../figures/vv/fig_16_cvode_onset_ledger.png)

**How to read the plot.** Figure 9 shows the solve at rtol $10^{-10}$. The top panel shows core temperature (K) against time (yr). The core cools through the onset temperature. The middle panel shows the core heat lost ($10^{27}$ J), from the heat-content difference and from the time integral of the CMB heat flow. The 2 curves lie on each other. The bottom panel shows their relative difference, the sampling error of the trapezoid rule over the output times, largest at the first outputs. A core temperature that did not follow the CMB heat flow through the onset would separate the curves in the middle panel.

**Known limit.** With finite differences, the CVODE default convergence coefficient and a [fresh Jacobian every step](../Explanations/cvode_jax.md#newton-settings), the residual is larger at rtol $10^{-8}$ than at $10^{-10}$ in these two solves. At the default rtol of $10^{-8}$, the relative difference between the core heat loss and the CMB heat is 9.77e-07<!--k:9.core_vs_cmb_rel_rtol1e-8-->, close to the bound of $10^{-6}$. This residual compares the two heat integrals that the solver records. The bottom panel shows the separate error of the sampled reconstruction.

??? info "Test details"
    - Reference: energy conservation of the core ledger with the quadratic melting curve of section 5 at 1.5 times its $T_{m0}$.
    - Setup: `python tools/verification/run_core_verification.py --only 9` sets `nonlin_conv_coef=0.1`, `lsetup_frequency=1` and `jac_eval_frequency=1` at both relative tolerances. The separate smoke test uses the default settings at rtol $10^{-10}$.
    - Tolerance: the heat residual must be below $10^{-6}$ of the CMB heat at both $10^{-8}$ and $10^{-10}$ rtol. At the default rtol, it must also agree with the recorded value to within 0.05%.
    - Test id: `tests/test_entropy_solver_core_module_smoke.py::test_core_module_cvode_solve_crosses_the_inner_core_onset`, `tests/test_core_verification_page.py::test_a_cvode_solve_across_the_onset_closes_its_heat`
    - Command: `pytest -o "addopts=" tests/test_entropy_solver_core_module_smoke.py tests/test_core_verification_page.py -k "crosses_the_inner_core_onset or onset_closes_its_heat"`

## 10. A core thermal history against thermal_history

**What is tested.** The core-only history of section 6 tests the integrated evolution rather than the terms.

**Reference.** aragog integrates its cooling rate under the same fixed 10 TW CMB heat flow with LSODA (SciPy `solve_ivp`) at a relative tolerance of $10^{-10}$ and an absolute tolerance of $10^{-8}$ K, and thermal_history steps it with its own fixed 1 Myr steps.

**Result.** Over 1499<!--k:10.t_end_myr--> Myr the CMB temperatures differ by at most 0.119<!--k:10.t_cmb_max_abs_diff--> K. The centre temperatures, on the same adiabat, differ by at most 0.163<!--k:10.t_cen_max_abs_diff--> K, the CMB difference times the adiabat ratio, and the final inner-core radii by 0.13 %<!--k:10.r_icb_end_rel_diff:100-->, within the bounds of 0.2 K for the CMB temperature, 1 K for the centre temperature and 1 % for the radius.

| Quantity | aragog | thermal_history |
|---|---|---|
| Inner-core nucleation (Myr) | 911<!--k:10.onset_myr_aragog--> | 911<!--k:10.onset_myr_leeds-->, on its 1 Myr grid |
| Final inner-core radius (km) | 1122.8<!--k:10.r_icb_end_km_aragog--> | 1121.4<!--k:10.r_icb_end_km_leeds--> |

The inner-core age is 588<!--k:10.inner_core_age_myr--> Myr in both.

Before the onset the CMB temperatures agree to 2.2e-06<!--k:10.t_cmb_max_abs_diff_before_onset--> K. The difference appears at the onset, 6.5e-04<!--k:10.t_cmb_abs_diff_at_onset--> K at the first step, rises to 0.024<!--k:10.t_cmb_diff_max_after_onset_K--> K, changes sign at 1196<!--k:10.sign_change_myr--> Myr and reaches its largest magnitude at the end, at 1499<!--k:10.t_cmb_max_abs_diff_myr--> Myr (aragog minus thermal_history throughout).

![Core thermal history against thermal_history](../figures/vv/fig_17_leeds_thermal_history.png)

**Figure 10.** Core-only thermal history under a fixed 10 TW CMB heat flow. (a) CMB temperature from aragog and thermal_history. (b) Inner-core radius. (c) Absolute difference of the CMB temperatures.

**What the figure shows.** In (a) and (b) the two models lie on each other; the cooling slows where the inner core starts to grow. In (c) the difference is small before the onset, jumps at the onset, passes through zero at the sign change and is largest at the end. A wrong secular capacity would give a difference that grows from the start of the history, not from the onset. The CMB temperature and the inner-core radius are the outputs of the core model that a `core_module` run reports.

**Limits.** We attribute the jump at the onset to thermal_history's explicit step, which crosses the start of the latent release in one step, and the later drift to the outer-core enrichment of section 6, which shifts the gravitational term; neither cause is tested separately.

**Pinned by** `tests/test_core_verification_page.py::test_core_history_matches_the_thermal_history_table`.

## 11. Coupled PROTEUS case

**What is tested.** Coupled PROTEUS runs test the sign of the CMB flux against the core-mantle temperature contrast, the closure of the core ledger against the CMB heat, and the dependence of the CMB flux on the mantle mesh.

**Reference.** A coupled PROTEUS run of a 1 Earth-mass planet that starts fully molten runs to mantle solidification twice, once with `core_bc = "core_module"` and once with `energy_balance`, whose CMB flux follows the mantle-side entropy gradient. The configuration is `tools/verification/data/coupled_config.toml`:

- Zalmoxis structure;
- the CVODE solver;
- the PALEOS iron curve with a light-element depression;
- no stratification;
- the PALEOS-2phase MgSiO$_3$ mantle tables.

The same configuration at 3 and 5 Earth masses (`planet.mass_tot`) and at 1 Earth mass with `interior_energetics.rtol = 1e-10` gives the core ledgers in `tools/verification/data/coupled_ledger_*.csv`.

The coupled tables of the plotted columns are in `tools/verification/data/`, each with the PROTEUS and aragog commits of its run in its header. The `core_module` tables come from an inversion of the layer's temperature that agrees with the one described in [the core boundary condition](../Explanations/core_bc.md) to rounding, except for a layer mean temperature within about $3 \times 10^{-11}$ K of a phase-boundary temperature, where the EOS tables hold the temperature flat.

### Flux sign

With `core_module` no row of the 1 Earth-mass run has a CMB flux against the core-mantle temperature contrast. The same holds for the 3 and 5 Earth-mass runs and for a 1 Earth-mass run with the Wolf and Bower (2018)[^cite-wolf2018] mantle. The table gives the rows of each run, the rows with a flux against the contrast (wrong sign), the largest contrast, the rows with zero flux and the contrast of those rows:

| Run | Rows | Wrong sign | Largest contrast (K) | Zero flux | Contrast at zero flux (K) |
|---|---|---|---|---|---|
| 1 $M_\oplus$ | 661<!--k:11.rows_core_module--> | 0<!--k:11.wrong_sign_rows_core_module--> | 823<!--k:11.contrast_max_K_core_module--> | 1<!--k:11.zero_flux_rows_core_module--> | 4.8e-08<!--k:11.zero_flux_contrast_max_K_core_module--> |
| 3 $M_\oplus$ | 795<!--k:11.rows_3me--> | 0<!--k:11.wrong_sign_rows_3me--> | 1928<!--k:11.contrast_max_K_3me--> | 1<!--k:11.zero_flux_rows_3me--> | 0<!--k:11.zero_flux_contrast_max_K_3me--> |
| 5 $M_\oplus$ | 695<!--k:11.rows_5me--> | 0<!--k:11.wrong_sign_rows_5me--> | 2428<!--k:11.contrast_max_K_5me--> | 1<!--k:11.zero_flux_rows_5me--> | 1.0e-06<!--k:11.zero_flux_contrast_max_K_5me--> |
| 1 $M_\oplus$, Wolf and Bower (2018)[^cite-wolf2018] mantle | 217<!--k:11.rows_wb_1me--> | 0<!--k:11.wrong_sign_rows_wb_1me--> | 712<!--k:11.contrast_max_K_wb_1me--> | 1<!--k:11.zero_flux_rows_wb_1me--> | 0<!--k:11.zero_flux_contrast_max_K_wb_1me--> |

`coupled_flux_<case>.csv` holds the rows of the last three runs.

With `energy_balance` the core runs 7.7<!--k:11.contrast_max_K_energy_balance:-1--> to 10.0<!--k:11.contrast_min_K_energy_balance:-1--> K colder than the mantle side of the CMB, and the flux carries heat out of it on all 681<!--k:11.wrong_sign_rows_energy_balance--> rows.

With the boundary layer's properties at its mean temperature, the `core_module` core follows the mantle: it cools to 5251<!--k:11.t_core_end_K_core_module--> K while the mantle side of the CMB cools to 4428<!--k:11.t_node_end_K_core_module--> K, which gives the largest contrast of its row in the table, and the CMB flux is still 8.0<!--k:11.e1_F_500kyr_80--> W m$^{-2}$ at 500 kyr. The mantle reaches a melt fraction of 0.05 at 661<!--k:11.solidified_kyr_core_module--> kyr with `core_module` and at 665<!--k:11.solidified_kyr_energy_balance--> kyr with `energy_balance`, which feeds core heat into the mantle throughout.

![Coupled PROTEUS case](../figures/vv/fig_18_coupled_proteus.png)

**Figure 11.** A coupled PROTEUS run to mantle solidification with the `core_module` and the `energy_balance` core boundary conditions. (a) Core temperature in both runs and the mantle side of the CMB, which cools alike in both. (b) CMB heat flux; crosses mark rows where the flux carries heat against the core-mantle temperature contrast.

**What the figure shows.** In (a) the `energy_balance` core lies on the mantle side of the CMB, while the `core_module` core stays hotter and cools more slowly. In (b) every row of the `energy_balance` line has a cross and no row of the `core_module` line has one; the `core_module` flux starts at zero, where the core starts at the mantle temperature. A flux law with a wrong sign would put crosses on the `core_module` line. The sign of the CMB flux decides whether the core heats or cools the mantle base of a run.

### Core ledger closure

**Why this check exists.** A leak in the core ledger, or an error that does not fall with the solver tolerance, would let the core gain or lose heat that no flux carries.

**What it tests.** `tests/test_entropy_solver_core_module_smoke.py::test_the_core_ledger_residual_converges_with_the_tolerance` starts a core at the temperature of a molten mantle base, as in a coupled run. It makes 5 calls: from 0 to 1, 1 to 2, 2 to 12, 12 to 22 and 22 to 122 yr (calls 1 to 5). It runs them once at the default tolerances and once at the tolerance scale factor $10^{-3}$. The scale factor makes `rtol` and the absolute tolerance, after its floor of $10^{-8}$, 1000 times smaller. The test holds this rule:

1. Call 1 closes to $3 \times 10^{-4}$ of its CMB heat at the default tolerances.
2. The residual of each of calls 1 to 3 falls at least 20 times at the scale factor $10^{-3}$. It is then below $10^{-5}$, and call 1 is below $3 \times 10^{-6}$.
3. Calls 4 and 5 close to $2 \times 10^{-6}$ at the default tolerances, and their residuals fall at least 20 times.
4. A call that crosses the inner-core onset follows the rule of calls 1 to 3.
5. Every other call after call 3 follows the rule of calls 4 and 5.
6. Each of calls 1 to 3 and the onset call stays below twice its `step_core_tol_J` at both tolerances.

| Call | Rule tested | Measured residuals |
|---|---|---|
| 1 (0 to 1 yr) | below $3 \times 10^{-4}$ at the default tolerances; falls at least 20 times to below $3 \times 10^{-6}$ | not stated |
| 2 (1 to 2 yr) | falls at least 20 times to below $10^{-5}$ | not stated |
| 3 (2 to 12 yr) | falls at least 20 times to below $10^{-5}$ | not stated |
| 4 (12 to 22 yr) | below $2 \times 10^{-6}$ at the default tolerances; falls at least 20 times | $1.3 \times 10^{-7}$; falls 62 times |
| 5 (22 to 122 yr) | below $2 \times 10^{-6}$ at the default tolerances; falls at least 20 times | $1.6 \times 10^{-6}$; falls 154 times |
| Across the onset, no layer | falls at least 20 times to below $10^{-5}$ | $-1.32 \times 10^{-5}$ and $-1.36 \times 10^{-7}$ |
| Across the onset, with a layer | falls at least 20 times to below $10^{-5}$ | $-4.84 \times 10^{-6}$ and $-4.81 \times 10^{-8}$ |

`::test_a_call_across_the_onset_converges_with_the_tolerance` starts the core 0.05 K above the temperature at which the inner core first forms. The mantle entropy is uniform, 300 J kg$^{-1}$ K$^{-1}$ above the liquidus entropy at the core-mantle boundary. The onset temperature is 300 K above the initial temperature at the base of the mantle. The entropy of fusion is 170 J kg$^{-1}$ K$^{-1}$. After 3 yr, both cores are about 0.039 K below onset.

The onset rows give the signed residual at the default tolerances and then at the smaller tolerances. Both runs use NumPy and the CVODE finite-difference Jacobian. The measurements without a layer are from macOS and those with a layer are from Linux.

Other tests check the booking itself. `step_core_tol_J` gives the error scale of each call as a diagnostic. These tests check the booking at tolerances 1000 times smaller:

- `::test_a_stratified_call_books_the_core_heat_from_the_temperature_changes` closes a 5 yr call of a stratified core to $10^{-8}$ of its CMB heat.
- `::test_a_low_flux_call_books_the_core_heat_below_its_float_spacing` closes a 5 yr call of an unstratified core to $10^{-6}$. The CMB heat of that call is 3.5 float spacings of the absolute core heat.

Both tests book the core heat from the integrated temperature changes. Both also assert that the booking from the stored states misses their bounds. `::test_chained_cvode_calls_close_the_core_ledger` makes calls that end at the same times on a core 300 K above its mantle base, a hot start. It closes each call to $10^{-6}$.

**How we know the right answer.** Energy conservation: the heat the core loses, plus its radiogenic heat, equals the heat that crosses the CMB. The residual of a call is the signed difference $(\Delta E_\text{core} + \Delta E_\text{cmb}) / \Delta E_\text{cmb}$, relative to the CMB heat of the call. The [core closure](../Explanations/core_bc.md#energy-conservation-and-core-closure) form divides the absolute value by the larger of the 2 heats; for a residual $r$ the 2 sizes agree to a relative $r$. The tests run without radiogenic heat (`q_radio = 0`). A residual that comes from the solver tolerance falls when the tolerance falls; a leak does not.

A leak independent of the tolerance adds a share $L$ of the CMB heat to the residual of every call. It acts as a factor $1 - L$ on the rate of the core temperature. The convergence test fails from these shares on, measured on the residuals and tolerance scales of the 5 calls:

| Call | 1 (0 to 1 yr) | 2 (1 to 2 yr) | 3 (2 to 12 yr) | 4 (12 to 22 yr) | 5 (22 to 122 yr) |
|---|---|---|---|---|---|
| $L > 0$ | $4.1 \times 10^{-6}$ | $1.5 \times 10^{-6}$ | $1.3 \times 10^{-7}$ | $8.0 \times 10^{-9}$ | $7.3 \times 10^{-8}$ |
| $L < 0$ | $-1.9 \times 10^{-6}$ | $-1.0 \times 10^{-6}$ | $-6.8 \times 10^{-8}$ | $-4.5 \times 10^{-9}$ | $-8.6 \times 10^{-8}$ |

Calls 1 to 3 catch a leak through 3 bounds: the fall of their residual, its bound at the tight tolerances, and twice `step_core_tol_J` at both tolerances. A leak of $10^{-6}$ therefore passes calls 1 and 2 alone, and from call 3 on it fails. A narrow band of smaller positive leaks also fails calls 1 to 3. The band lies near $1.1 \times 10^{-6}$, $2.4 \times 10^{-7}$ and $3.0 \times 10^{-8}$, where the residual of the call passes through zero and falls below 1/1000 of its scale.

The next table gives, for each stored coupled PROTEUS run of this section, the cumulative residual of the core ledger relative to the cumulative CMB heat. It also gives the share of the summed absolute call residuals that comes from the call from 22 to 122 yr, and the bound. The bound applies to the cumulative residual after the first kyr and at the end.

| Run | residual at the end | largest after 1 kyr | share of the call from 22 to 122 yr | bound |
|---|---|---|---|---|
| 1 $M_\oplus$, rtol $10^{-8}$ | 1.5e-07<!--k:11.closure_end_1me--> | 1.9e-07<!--k:11.closure_max_after_1kyr_1me--> | 0.04<!--k:11.share_22_122yr_1me--> | $10^{-6}$ |
| 1 $M_\oplus$, rtol $10^{-10}$ | 4.7e-08<!--k:11.closure_end_1me_rtol1e-10--> | 6.1e-08<!--k:11.closure_max_after_1kyr_1me_rtol1e-10--> | 0.08<!--k:11.share_22_122yr_1me_rtol1e-10--> | $10^{-6}$ |
| 3 $M_\oplus$, rtol $10^{-8}$ | 1.8e-07<!--k:11.closure_end_3me--> | 2.4e-07<!--k:11.closure_max_after_1kyr_3me--> | 0.06<!--k:11.share_22_122yr_3me--> | $5 \times 10^{-6}$ |
| 5 $M_\oplus$, rtol $10^{-8}$ | 1.5e-07<!--k:11.closure_end_5me--> | 2.0e-07<!--k:11.closure_max_after_1kyr_5me--> | 0.09<!--k:11.share_22_122yr_5me--> | $5 \times 10^{-6}$ |

The call from 22 to 122 yr gives 4 to 9 percent of the summed call residuals. The bound is $5 \times 10^{-6}$ for the last two runs of the table. It is $10^{-6}$ for the 1 Earth-mass runs and for a core without a layer solved alone (section 9).

**Why it matters.** The core temperature of a coupled run follows from these booked heat changes over many calls, so an error in each call adds up over the run.

This case has no plot of its own: its results are the residual tables above, and Figure 9 shows the closure of one call.

**Known limit.** The stored coupled runs book the core heat of a call as the difference of the heat contents at its start and end. They use the solver `rtol` of the table and `atol` at its floor. Their first call of nonzero length, from 1 to 2 yr, closes to 1.5e-04<!--k:11.closure_first_call_1me--> of its own CMB heat at 1 Earth mass and to 1.0e-04<!--k:11.closure_first_call_1me_rtol1e-10--> to 1.1e-04<!--k:11.closure_first_call_5me--> in the other runs. The bounds of the table are checked on these stored runs, not on the current solver. The convergence test above checks the ledger of the current solver, which books the integrated change of the core temperature.

??? info "Test details"
    - Reference: energy conservation of the core ledger ([core closure](../Explanations/core_bc.md#energy-conservation-and-core-closure)).
    - Tolerance: call 1 below $3 \times 10^{-4}$ at the default tolerances and $3 \times 10^{-6}$ at the scale factor $10^{-3}$; calls 1 to 3 and the onset calls fall at least 20 times to below $10^{-5}$ and stay below twice `step_core_tol_J`; calls 4 and 5 below $2 \times 10^{-6}$, falling at least 20 times; the stratified booking to $10^{-8}$, the low-flux booking and the chained calls to $10^{-6}$; the cumulative residuals of the coupled runs below $10^{-6}$ (1 $M_\oplus$) and $5 \times 10^{-6}$ (3 and 5 $M_\oplus$), their first call below $3 \times 10^{-4}$.
    - Test id: `tests/test_entropy_solver_core_module_smoke.py::test_the_core_ledger_residual_converges_with_the_tolerance`, `::test_a_call_across_the_onset_converges_with_the_tolerance`, `::test_chained_cvode_calls_close_the_core_ledger`, `::test_a_stratified_call_books_the_core_heat_from_the_temperature_changes`, `::test_a_low_flux_call_books_the_core_heat_below_its_float_spacing`, `tests/test_core_verification_page.py::test_coupled_tables_reproduce_the_page`
    - Command: `pytest -o "addopts=" tests/test_entropy_solver_core_module_smoke.py -k "ledger or converges or books_the_core_heat"`; the coupled runs: `pytest -o "addopts=" tests/test_core_verification_page.py -k coupled_tables`

### Cores without an inner core and the top-down case

None of the 1, 3 and 5 Earth-mass runs grows an inner core. The cores are coldest at the end of each run, above their inner-core onsets (the budget rebuilt from the core profile of each run in `coupled_core_structure.csv`), so these runs test the secular capacity only:

| Run | Core temperature at the end (K) | Inner-core onset (K) |
|---|---|---|
| 1 $M_\oplus$ | 5251<!--k:11.t_cmb_end_K_1me--> | 4028<!--k:11.t_onset_K_1me--> |
| 3 $M_\oplus$ | 6902<!--k:11.t_cmb_end_K_3me--> | 4598<!--k:11.t_onset_K_3me--> |
| 5 $M_\oplus$ | 8187<!--k:11.t_cmb_end_K_5me--> | 4266<!--k:11.t_onset_K_5me--> |

Section 9 takes a CVODE solve through the onset, and `tests/test_entropy_solver_core_module_smoke.py::test_a_cvode_call_through_onset_and_freeze_out_closes_its_heat` takes one through the onset and freeze-out, with an entropy of fusion of 0.17 J kg$^{-1}$ K$^{-1}$ and no gravitational term, so that one call crosses the whole band.

With the Earth values of the thermal expansivity and the heat capacity in the core adiabat (below), at 3 and 5 Earth masses the melting curve reaches the adiabat at the CMB, at 5217<!--k:11.t_freeze_K_3me--> K and 6865<!--k:11.t_freeze_K_5me--> K, before it reaches it at the centre, so these cores would freeze from the top down; the order of the two temperatures depends on that adiabat. The budget books latent and gravitational heat only for an inner core that grows from the centre, so a call that enters a top-down or snow regime raises an error; the energetics of those regimes are not modelled. `::test_a_core_that_freezes_from_the_top_is_refused` takes a solver call into the top-down regime, and `tests/test_core_nimmo_benchmarks.py::test_model1_printed_parameters_break_bottom_up_topology` gives a snow state to the guard that the solver calls. The runs end above these temperatures.

### Pressures and extrapolation

| Run | CMB pressure (GPa) | Centre pressure (GPa) |
|---|---|---|
| 1 $M_\oplus$ | 103<!--k:11.p_cmb_GPa_1me--> | 341<!--k:11.p_cen_GPa_1me--> |
| 3 $M_\oplus$ | 298<!--k:11.p_cmb_GPa_3me--> | 1045<!--k:11.p_cen_GPa_3me--> |
| 5 $M_\oplus$ | 516<!--k:11.p_cmb_GPa_5me--> | 1837<!--k:11.p_cen_GPa_5me--> |

The structure EOS of the core is the PALEOS iron table, which spans pressures up to 100 TPa and so covers these. The melting curve is the fit of section 8, to melting points that Anzellini et al. (2013)[^cite-anzellini2013] measured from 50 to 200 GPa: it is an extrapolation at the centre of every run and at the CMB of the 3 and 5 Earth-mass runs, and so are the onset and freeze-out temperatures that follow from it there. The budget uses the Earth values of the thermal expansivity, $1.35 \times 10^{-5}$ K$^{-1}$, and the heat capacity, 840 J kg$^{-1}$ K$^{-1}$, at every mass.

### Mesh dependence of the CMB flux

The 1 Earth-mass `core_module` run at 40, 80, 160 and 320 mantle levels (`interior_energetics.num_levels`), and at 80 levels with `interior_energetics.rtol = 1e-10`, tests how the CMB flux depends on the mantle mesh through basal freezing, the time $t_\mathrm{bf}$ at which the melt fraction of the lowest mantle node falls through 0.5 (`coupled_mesh_convergence.csv`). At 320 levels basal freezing comes at 1327<!--k:11.e1_t_bf_320--> yr, with a CMB flux of 7.48e+04<!--k:11.e1_F_bf_320--> W m$^{-2}$.

From 160 to 320 levels the changes are within the bounds of 5 % for the times and fluxes and 10 K for the temperatures:

| Quantity | Change from 160 to 320 levels |
|---|---|
| $t_\mathrm{bf}$ | 0.62 %<!--k:11.e1_t_bf_d_160_320:100--> |
| Core temperature at $t_\mathrm{bf}$ | 1.34<!--k:11.e1_T_core_bf_d_160_320--> K |
| Core temperature at the end | 0.11<!--k:11.e1_T_core_end_d_160_320--> K |
| CMB flux at 10 yr | 0.029 %<!--k:11.e1_F10_d_160_320:100--> |
| CMB flux at 100 yr | 0.0044 %<!--k:11.e1_F100_d_160_320:100--> |
| CMB flux at 1000 yr | 0.041 %<!--k:11.e1_F1000_d_160_320:100--> |
| CMB flux at $t_\mathrm{bf}$ | 0.80 %<!--k:11.e1_F_bf_d_160_320:100--> |

After basal freezing the flux converges too: at twice and four times $t_\mathrm{bf}$ and at 10, 100 and 500 kyr it changes by at most 1.1 %<!--k:11.e1_late_max_d_160_320:100--> from 160 to 320 levels, by at most 4.0 %<!--k:11.e1_late_max_d_80_160:100--> from 80 to 160 and by at most 7.8 %<!--k:11.e1_late_max_d_40_80:100--> from 40 to 80; a flux set by conduction across the half cell would double with each doubling. At 500 kyr it is 8.27<!--k:11.e1_F_500kyr_40-->, 7.99<!--k:11.e1_F_500kyr_80-->, 8.16<!--k:11.e1_F_500kyr_160--> and 8.12<!--k:11.e1_F_500kyr_320--> W m$^{-2}$ at 40, 80, 160 and 320 levels, and the core cools by 370<!--k:11.e1_cooling_after_bf_K_40--> to 376<!--k:11.e1_cooling_after_bf_K_80--> K from $t_\mathrm{bf}$ to the end.

The tighter tolerance at 80 levels changes the bounded fluxes and times by at most 3.1e-05<!--k:11.e1_bounded_max_d_80_rtol--> and the temperature at $t_\mathrm{bf}$ by 0.0054<!--k:11.e1_T_core_bf_d_80_rtol--> K. The flux of a row is the mean over the call that ends at it, and the fluxes at a given time are linear between the row times; at 100 kyr the calls of the two runs last 1.1<!--k:11.e1_call_kyr_100kyr_1me--> and 0.16<!--k:11.e1_call_kyr_100kyr_1me_rtol1e-10--> kyr, so their fluxes there differ by 0.4 %<!--k:11.e1_F_100kyr_d_80_rtol:100-->, against 5.0e-05<!--k:11.e1_F_100kyr_d_80_rtol_midcall--> with each call mean placed at the middle of its call (from the CMB heat of each call in `coupled_ledger_1me*.csv`).

### Limits and tests of the coupled case

**Limits.** The liquid heat capacity of the PALEOS-2phase mantle tables is too large ([PALEOS issue 6](https://github.com/maraattia/PALEOS/issues/6)), so these runs test the core ledger and the flux sign, not the mantle's cooling history. The limits of each part are stated with it: the first-call error of the ledger, the secular capacity as the only capacity tested, the top-down case, and the extrapolation of the melting curve.

**Pinned by** `tests/test_core_verification_page.py::test_coupled_tables_reproduce_the_page`, which recomputes these numbers from the tables and holds them to the bounds above; the runs themselves need PROTEUS and are not repeated by the test suite. The tables record these runs, which use the hard mixing-length switch (`mlt_switch_width = 0`); the aragog commit of each run is in the table header.

## 12. NumPy and JAX right-hand sides and the analytic Jacobian

**What is tested.** The solver evaluates the coupled right-hand side in NumPy and, for CVODE's analytic Jacobian, in JAX; the two must agree, and the JAX Jacobian must equal the derivative of that right-hand side. The two evaluate the same equations. Both take the single-phase thermal expansivity from the identity

$$
\alpha = \frac{\rho c_p}{T} \left|\frac{\partial T}{\partial P}\right|_S,
$$

also when the table directory carries `thermal_exp` files ([thermal expansivity of a single phase](../Explanations/phase_transitions.md#thermal-expansivity-of-a-single-phase)).

**Reference.** Each right-hand side is the reference of the other, and a central difference of $\dot T_\mathrm{core}$ is the reference of the analytic Jacobian entry $\partial \dot T_\mathrm{core}/\partial T_\mathrm{core}$. The comparison runs on a 10-node mesh with the core in three states (inside the growth band, 100 K above the onset, and stratified with the core 50 K above the mantle), with the `thermal_exp` tables not loaded. These states put the mantle cells in the mush, where the composite expansivity applies; a fourth comparison puts the mantle above its liquidus at every node, where the single-phase expansivity enters, once with the `thermal_exp` tables loaded and once without.

**Result.**

| Comparison | Relative difference |
|---|---|
| Right-hand sides, largest over the components, first two states | 1.4e-12<!--k:12.rhs_max_rel_nucleating--> |
| Right-hand sides, largest over the components, with the layer, whose core rate is ill-conditioned (section 13) | 2.0e-10<!--k:12.rhs_max_rel_stratified--> |
| Right-hand sides over a liquid mantle, largest over the components, without the `thermal_exp` tables | 2.7e-14<!--k:12.rhs_liquid_max_rel_identity--> |
| Right-hand sides over a liquid mantle, largest over the components, with the `thermal_exp` tables | 2.7e-14<!--k:12.rhs_liquid_max_rel_tables--> |
| Jacobian entry against a central difference at the best step, in the growth band | 1.6e-11<!--k:12.jac_tcore_min_rel_nucleating--> |
| Jacobian entry against a central difference at the best step, with the layer | 1.5e-11<!--k:12.jac_tcore_min_rel_stratified--> |

Both liquid-mantle comparisons stay at rounding, because neither path reads the `thermal_exp` tables. The best step is the one that balances truncation and rounding; above the onset the core is colder than the mantle base, the flux is on its linear conduction branch, and the difference stays at rounding for every step.

![NumPy and JAX parity](../figures/vv/fig_19_numpy_jax_parity.png)

**Figure 12.** Agreement of the NumPy and JAX core right-hand sides. (a) Relative difference per state component, the entropy cells first and the CMB entropy gradient and core temperature last, in three core states. (b) Relative error of a central difference of $\dot T_\mathrm{core}$ against the analytic Jacobian entry, against the difference step.

**What the figure shows.** In (a) the stratified state has the most components, its shell cells, and the largest differences, at the level of the table above; the lines of the two other states end after the entropy cells and the two boundary slots. In (b) the error of the central difference falls with the step to a minimum and rises again at small steps, where rounding takes over; above the onset it stays at rounding. A wrong Jacobian entry would give an error that does not fall with the step. With `use_jax_jacobian` set, as in PROTEUS, CVODE builds the implicit steps of a `core_module` run on this Jacobian.

**Limits.** In the three core states the CMB flux is the conduction across the half cell, and in runs separate from the script the numbers of this section do not change when the expansivity of the boundary layer is multiplied by 1.5 in both NumPy and JAX; `tests/test_jax_dsdt_core_module.py::test_jacobian_core_column_matches_central_differences` checks the boundary-layer flux instead, with the Jacobian columns of the core temperature and the bottom cell against central differences for a core 300 K above a base at melt fraction 0.66, where the test asserts a flux above $10^4$ W m$^{-2}$.

**Pinned by** `tests/test_jax_dsdt_core_module.py::test_boundary_slots_match_numpy_on_a_five_node_mesh`, `::test_jacobian_core_column_matches_central_differences`, `::test_jacobian_carries_boundary_couplings` and `::test_rhs_parity_with_numpy_on_driven_state`.

## 13. Stable layer against thermal_history

**What is tested.** The resolved layer of `stratification = true` is compared with the `leeds_thermal` model of thermal_history (Greenwood et al. (2021)[^cite-greenwood2021]) on the core of section 6, which starts on the adiabat at a CMB temperature of 4400<!--k:13.t_cmb_start_K--> K. The conducted adiabatic flow at the CMB is 15.8<!--k:13.q_k_TW--> TW. Under a CMB flow below it, the top of the core takes up more heat by conduction along the adiabat than the CMB removes, and a warm stable layer forms; the CMB removes 8 or 12 TW, adds 2 TW, or removes nothing. Under a flow above it, an existing layer erodes.

**Reference.** aragog resolves the outer core above 0.4<!--k:13.shell_base_fraction--> $r_\text{cmb}$ in 64<!--k:13.shell_cells--> cells with the default mixing constants; mixing acts only where the temperature falls outward faster than the adiabat, so a subadiabatic region conducts only. `leeds_thermal` instead moves the base of its layer by a stability check after each step. The layer depth is defined the same way on both sides: the depth below the CMB where the excess over the convecting adiabat falls to 0.1 of its value at the top, which for aragog is the centre of its top cell. The CMB temperature of aragog that is compared with `leeds_thermal` is the temperature of that cell (`core_T_top`), not the state $T_\text{cmb}$ of the convecting adiabat. aragog integrates the convecting core and the shell alone with SciPy BDF at a relative tolerance of 1e-11<!--k:13.rtol-->.

In the four cases with a fixed flow, until the inner core of `leeds_thermal` forms at 588<!--k:13.leeds_onset_first_myr--> Myr, its centre temperature differs by at most 0.33<!--k:13.leeds_tcen_flow_spread_K--> K between the flows and its layer depth from 200<!--k:13.leeds_depth_settled_from_myr--> Myr on by at most 1.4<!--k:13.leeds_depth_flow_spread_rel:100--> %; the CMB temperature depends on the flow throughout.

![Stable layer against thermal_history](../figures/vv/fig_20_leeds_stable_layer.png)

**Figure 13.** The resolved stable layer of aragog (solid) against the `leeds_thermal` model of thermal_history (dashed). (a) Layer depth at 0.1 of the top excess over the adiabat, (b) centre temperature and (c) inner-core radius under a CMB flow of 8 and 12 TW to 999<!--k:13.fixed_end_myr--> Myr; (d) CMB temperature under -2 and 0 TW. (e) CMB temperature and (f) layer depth in the erosion case to 399<!--k:13.erosion_end_myr--> Myr; the shaded window runs from the rise of the flow at 50<!--k:13.erosion_start_myr--> Myr to the time aragog's shell mixes completely, and aragog's depth is not drawn while the mixing acts below its top cell, where the depth at 0.1 of the top excess has no meaning.

**What the figure shows.** In (a) to (d) the solid and dashed lines lie close to each other: the layer grows until the inner core forms and thins after it, and the CMB warms under the two flows of (d). In (e) and (f) the models differ inside the shaded window, where each removes the layer in its own way, and form a new layer of similar depth after the flow falls back. A shell that lost or gained heat would separate the centre temperatures in (b). The layer base (`core_layer_base`) and the top temperature (`core_T_top`) that a stratified `core_module` run reports come from this shell.

### Fixed flows

| CMB flow | max $\lvert\Delta T_\text{cmb}\rvert$ (K) | max $\lvert\Delta T_\text{cen}\rvert$ (K) | depth ratio | onset aragog (thermal_history) (Myr) | $r_\text{icb}$ at 999 Myr |
|---|---|---|---|---|---|
| 8 TW | 2.88<!--k:13.tcmb_max_abs_diff_K_8TW--> | 0.62<!--k:13.tcen_max_abs_diff_K_8TW--> | 0.79<!--k:13.layer_ratio_min_8TW--> to 1.13<!--k:13.layer_ratio_max_8TW--> | 590<!--k:13.onset_myr_aragog_8TW--> (588<!--k:13.onset_myr_leeds_8TW-->) | 0.20<!--k:13.ricb_end_rel_diff_8TW:100--> % |
| 12 TW | 2.23<!--k:13.tcmb_max_abs_diff_K_12TW--> | 0.62<!--k:13.tcen_max_abs_diff_K_12TW--> | 0.82<!--k:13.layer_ratio_min_12TW--> to 1.39<!--k:13.layer_ratio_max_12TW--> | 589<!--k:13.onset_myr_aragog_12TW--> (588<!--k:13.onset_myr_leeds_12TW-->) | 0.05<!--k:13.ricb_end_rel_diff_12TW:100--> % |
| -2 TW | 4.11<!--k:13.tcmb_max_abs_diff_K_-2TW--> | 1.24<!--k:13.tcen_max_abs_diff_K_-2TW--> | 0.79<!--k:13.layer_ratio_min_-2TW--> to 1.01<!--k:13.layer_ratio_max_-2TW--> | 592<!--k:13.onset_myr_aragog_-2TW--> (589<!--k:13.onset_myr_leeds_-2TW-->) | 0.24<!--k:13.ricb_end_rel_diff_-2TW:100--> % |
| 0 TW | 3.88<!--k:13.tcmb_max_abs_diff_K_0TW--> | 0.93<!--k:13.tcen_max_abs_diff_K_0TW--> | 0.79<!--k:13.layer_ratio_min_0TW--> to 1.01<!--k:13.layer_ratio_max_0TW--> | 591<!--k:13.onset_myr_aragog_0TW--> (589<!--k:13.onset_myr_leeds_0TW-->) | 0.15<!--k:13.ricb_end_rel_diff_0TW:100--> % |

For the four fixed flows the bounds are:

- 5 K on the CMB temperature;
- 10 K on the centre temperature;
- a factor of 1.5 on the layer depth where both layers are thicker than 10 km after the first Myr;
- 2 % on the inner-core radius at the last sample (999<!--k:13.fixed_end_myr--> Myr);
- 5 % on its onset time.

The extremes of the depth ratio fall in the first 51<!--k:13.depth_ratio_extremes_last_myr--> Myr, while the layer is thin; from 300<!--k:13.depth_late_from_myr--> Myr on the two depths differ by at most 1.55<!--k:13.depth_late_max_rel:100--> % in the run of the values file, the largest late depth difference; other library builds give slightly more (Figure 13a; see [Tolerance and reproducibility](#tolerance-and-reproducibility)). The CMB temperature difference reaches its largest value between 36<!--k:13.tcmb_max_diff_myr_first--> and 69<!--k:13.tcmb_max_diff_myr_last--> Myr, with aragog colder. aragog reports its top cell as the CMB temperature; the centre of that cell lies 1000<!--k:13.top_cell_depth_m--> m below the CMB, where the adiabat of the starting core is 0.80<!--k:13.top_cell_offset_K--> K above the CMB temperature, so aragog starts that much warmer.

### Tolerance and reproducibility

Where BDF stalls, the integration restarts from its last accepted state; the shell runs of this section, at every tolerance and mixing constant, restart 1<!--k:13.bdf_restarts--> time in all, a count that can differ between platforms. Between runs at 1e-11<!--k:13.rtol--> and 1e-12<!--k:13.rtol_tight--> the centre temperature differs by at most 0.27<!--k:13.tcen_max_rtol_noise_K--> K.

In runs separate from the script, whose values, commits and platforms are in `tools/verification/data/stable_layer_spread.json`, that difference comes from the -2 TW case: a start temperature changed in its last bit lowers its largest centre-temperature difference from thermal_history from 1.24<!--k:13.tcen_max_abs_diff_K_-2TW--> K to 0.99<!--k:13.spread_tcen_-2TW_last_bit_K--> K, the tolerance of 1e-12 to 0.99<!--k:13.spread_tcen_-2TW_rtol1e-12_K--> K, and the two changed runs agree to 0.008<!--k:13.spread_tcen_-2TW_changed_runs_K--> K. In the other cases the last-bit change moves that difference by 0.024<!--k:13.spread_tcen_others_max_K--> K or less, the inner-core radii by 2.8e-05<!--k:13.spread_ricb_others_max--> of themselves or less (8.3e-05<!--k:13.spread_ricb_-2TW--> at -2 TW) and the largest late depth difference by 0.075<!--k:13.spread_depth_late:100--> percentage points. On Linux the 8 TW difference of the table above is 0.69<!--k:13.linux_tcen_8TW_K--> K, 0.07<!--k:13.linux_tcen_8TW_shift_K--> K above the value here. The centre-temperature differences therefore reproduce only to within changes of up to 0.25<!--k:13.spread_tcen_-2TW_last_bit_shift_K--> K, and the page test holds them to 0.6 K at -2 TW and to 0.2 K in the other cases. The largest late depth difference also depends on the build environment of the run: 4 runs of one aragog version with different libraries (the numpy, scipy and jax packages and the linear algebra library they use), in `tools/verification/data/stable_layer_spread.json`, give 1.58 % to 1.76 %, against 1.55 % for the values file `docs/figures/vv/core_verification_values.json`, a macOS arm64 run of the aragog commit recorded in the `builds` block of `stable_layer_spread.json`. This spread therefore holds library and code effects together. The 2 macOS runs with the same numpy, scipy and jax versions, one on conda-forge with OpenBLAS and one on PyPI wheels with Apple Accelerate, which give 1.59 % and 1.76 %, show a build effect alone. No Linux x86_64 value is recorded; the CI test on that platform passes the band. The page test holds the value within 0.44 percentage points of the values file.

At a relative tolerance of 1e-8<!--k:13.rtol_loose--> the comparison has not converged: in the run of the values file the centre temperature then differs from thermal_history by up to 8.7<!--k:13.tcen_max_abs_diff_K_rtol1e-8--> K and the inner-core onset by up to 26<!--k:13.onset_max_abs_diff_myr_rtol1e-8--> Myr. These two differences depend on the platform and on the tests run before in the same process: the process runs in `tools/verification/data/stable_layer_spread.json` reach 20 K and 61 Myr.

The heat rates of the core and the shell sum to the CMB flow at every sample to 5.0e-16<!--k:13.erosion_identity--> of the conducted adiabatic flow or better, in every case; this is a property of the discretisation (the shell fluxes telescope and the core uses one effective capacity), not of the integration.

Coupled to the mantle solver, a 5 yr CVODE call that heats a stratified core from above closes its heat against the CMB heat, in runs separate from the script, to $2 \times 10^{-8}$, also under a relative change of $10^{-15}$ in the core conductivity; `tests/test_entropy_solver_core_module_smoke.py::test_a_core_heated_from_above_warms_its_top_and_closes_its_heat` holds that call to $10^{-7}$.

### Erosion case

In the erosion case the CMB flow is 8<!--k:13.erosion_base_flow_TW--> TW to 50<!--k:13.erosion_start_myr--> Myr, 25<!--k:13.erosion_flow_TW--> TW to 150<!--k:13.erosion_fall_myr--> Myr and 8 TW again to 400<!--k:13.erosion_last_segment_end_myr--> Myr. The two models remove the layer in different ways.

In aragog the face below the top cell mixes within the first Myr of the higher flow (at 51<!--k:13.erosion_cmb_mixed_myr_aragog--> Myr), and a mixed region then grows down from the CMB over the remaining stable part until the whole shell mixes at 92<!--k:13.erosion_removed_myr_aragog--> Myr; the heat stored in the shell at 50<!--k:13.erosion_start_myr--> Myr, 1.22e+28<!--k:13.erosion_stored_J--> J, drains through the excess of the CMB flow over the conducted adiabatic flow, 9.31<!--k:13.erosion_drain_TW--> TW on average, in 41.7<!--k:13.erosion_drain_myr--> Myr against the 42<!--k:13.erosion_mixing_myr--> Myr from 50<!--k:13.erosion_start_myr--> to 92<!--k:13.erosion_removed_myr_aragog--> Myr.

In `leeds_thermal` the layer at the CMB conducts until its excess over the adiabat at the top reaches zero at 65<!--k:13.erosion_removed_myr_leeds--> Myr, where its depth at 0.1 of that excess vanishes; its stability check removes the layer base at 66<!--k:13.erosion_rs_removed_myr_leeds--> Myr.

The CMB temperature during erosion is a model difference, without a bound: from the rise of the flow aragog's mixed top stays warmer than the conducting top of `leeds_thermal`, by up to 19.6<!--k:13.erosion_tcmb_max_diff_K_both_layers--> K at 65<!--k:13.erosion_tcmb_max_diff_myr--> Myr, when the top excess of `leeds_thermal` reaches zero, and from 92<!--k:13.erosion_removed_myr_aragog--> Myr until the flow falls at 150<!--k:13.erosion_fall_myr--> Myr the two CMB temperatures stay 4.75<!--k:13.erosion_tcmb_offset_K_after--> K apart (varying by 0.003<!--k:13.erosion_tcmb_offset_spread_K_after--> K), an offset that forms during erosion.

Once its shell has mixed completely, aragog's centre temperature stays within 0.003<!--k:13.erosion_tcen_self_max_K--> K of that of aragog without a layer under the same flows until the flow falls, against 9.06<!--k:13.erosion_tcen_self_at_start_K:-1--> K below it at the rise of the flow, so the heat stored in the shell returns to the convecting core. The centre temperatures of aragog and `leeds_thermal` differ by up to 5.43<!--k:13.erosion_tcen_max_abs_diff_K--> K. After the flow falls back to 8 TW a new layer forms in both models, 702<!--k:13.erosion_depth_km_end_aragog--> km deep in aragog and 710<!--k:13.erosion_depth_km_end_leeds--> km in `leeds_thermal` at 399<!--k:13.erosion_end_myr--> Myr (Figure 13e, f).

### Mixing constants

The two mixing constants are a model uncertainty, not a fitted quantity. Changing `layer_k_mix` or `layer_g_mix` by a factor of 10 either way changes the centre temperature of the 8 and 12 TW cases by at most 0.17<!--k:13.mixing_tcen_max_K--> K, which the last-bit change of the start temperature moves by 0.13<!--k:13.spread_mixing_tcen_K--> K, so the comparison does not resolve this sensitivity and these changes are not reproduced (the page test checks only that each setting changes the centre temperature, by less than 1 K), and their layer depth by at most 0.3<!--k:13.mixing_depth_max_rel:100--> % in the run of the values file, which the tolerance of 1e-12 lowers to 0.12<!--k:13.spread_mixing_depth_rtol1e-12:100--> % and which in the process runs of `tools/verification/data/stable_layer_spread.json` reaches 1.0 %, so this sensitivity is not resolved either; the time at which the eroding shell mixes completely moves by 0<!--k:13.mixing_removal_max_myr--> Myr at the sampling of the reference table.

### Limits and tests of the stable layer

**Limits.** This comparison runs on SciPy BDF; in the solver, an eroding layer needs the analytic Jacobian (see [the core boundary condition](../Explanations/core_bc.md#limits-and-energy-closure-with-a-layer)). The limits of each part are stated with it: the reproducibility of the centre temperatures, the unconverged comparison at the looser tolerance, the CMB temperature during erosion, and the unresolved sensitivity to the mixing constants.

**Pinned by** `tests/test_core_verification_page.py::test_the_stable_layer_meets_the_thermal_history_bounds`; the analytic limits of the shell by `tests/test_core_layer.py::test_a_young_layer_follows_the_erfc_solution_of_a_half_space`, `::test_a_steady_layer_reaches_the_quasi_static_depth` and `::test_mixing_keeps_a_superadiabatic_shell_on_the_adiabat`; a resumed solve by `tests/test_entropy_solver_core_module_smoke.py::test_a_resume_restarts_the_shell_where_the_previous_solve_ended`.

## 14. Young layer against the ierfc solution

This section states the setup and the tolerances its test asserts; it quotes no run result, so the page test has no number of it to check.

A fixed deficit $\Delta F$ of the CMB flow below the conducted adiabatic flow, per unit area of the CMB, heats a conducting half space as $\Delta T(z, t) = (2 \Delta F / k) \sqrt{\kappa t}\, \mathrm{ierfc}(z / 2\sqrt{\kappa t})$, with $z$ the depth below the CMB and $\mathrm{ierfc}(x) = e^{-x^2}/\sqrt{\pi} - x\,\mathrm{erfc}(x)$. This is the constant-flux solution of a planar half space, the short-time counterpart of the fixed-gradient sphere of Greenwood et al. (2021)[^cite-greenwood2021], eq. 27. The test runs the shell with weak mixing (`k_mix = 1e-3`) under a CMB flow of 8 TW, adds to the solution the cooling that the divergence of the adiabatic conduction sets, and compares the temperature rise of the cells within $z < 6\sqrt{\kappa t}$ after 0.03 and 0.1 Myr.

![Temperature rise below the CMB after 0.1 Myr and its difference from the ierfc solution](../assets/validation/core_layer_erfc_half_space_0p1myr.svg#only-light){ width="80%" }
![Temperature rise below the CMB after 0.1 Myr and its difference from the ierfc solution](../assets/validation/core_layer_erfc_half_space_0p1myr_dark.svg#only-dark){ width="80%" }

Top: the expected temperature rise (line) and the rise of the cells (dots) against depth below the CMB after 0.1 Myr. Bottom: their absolute difference and the tolerance (dashed). The 0.03 Myr case writes a second pair, `core_layer_erfc_half_space_0p03myr`.

- Reference: the constant-flux half-space solution above (analytical).
- Tolerance: 1 % of the expected rise of the top cell, at both times.
- Discrimination: the test asserts that $\mathrm{erfc}$ in place of $\mathrm{ierfc}$, and a halved amplitude, miss by more than 10 times the tolerance at both times. The cooling term comes from the shell's own rates (`CoreShell.rates`), not from an independent formula; the test asserts that the profile without it misses the tolerance after 0.1 Myr.
- Test id: `tests/test_core_layer.py::test_a_young_layer_follows_the_erfc_solution_of_a_half_space`
- Command: `pytest tests/test_core_layer.py -k erfc` (add `--validation-plots` to write the plot pairs)

## 15. Critical Rayleigh number by phase

<!-- The numbers of this section come from its test and from the weight formula, so the page test has no number of it to check. -->

**Why this check exists.** With `ra_crit_cmb = "phase"` the CMB flux blends the 2 laws of the boundary layer by the melt weight $s$ of the viscosity blend of the bottom mantle cell ([explanation](../Explanations/core_bc.md#critical-rayleigh-number-by-phase)). A wrong weight (a wrong sign, a tanh of another width, or a weight without the smoothing step at the solidus and the liquidus) would move the core cooling while the mantle freezes, and the law would not follow the same rheological transition as the viscosity; this test fails on each of them.

**What it tests.** The solver evaluates the CMB flux of a bottom cell at 25 melt coordinates $g$ from $-0.1$ to $1.1$, that is 0.1 beyond the solidus ($g = 0$) and the liquidus ($g = 1$; the melt coordinate is the melt fraction inside the mush), on the EOS tables of the tests, with a core 600 K hotter than that cell. At each point it computes the flux under `"phase"`, under 450 and under eq. 16. The weight that the code applies is then $\ln(q/q_{16}) / \ln(q_{450}/q_{16})$. It must equal the melt weight $s$ of the two-stage viscosity blend within $10^{-9}$, be below $10^{-6}$ at the first point and above $1 - 10^{-6}$ at the last.

**How we know the right answer.** The flux goes as $\mathrm{Ra}_\text{crit}^{-1/3}$, so a blend of $\ln \mathrm{Ra}_\text{crit}$ with weight $s$ gives $q = q_{450}^{\,s}\, q_{16}^{\,1-s}$, and the weight follows from the 3 fluxes. The test computes the expected weight from the closed form of the blend with NumPy, independent of the solver code: the tanh of the rheological transition, the smoothing weight of width `matprop_smooth_width` and the single-phase step at the viscosity switch.

**Why it matters.** This flux sets how fast the core cools while the mantle above it freezes. With one weight for the law and the viscosity, the CMB law changes only where the viscosity of the bottom cell changes.

![Weight of the liquid law in the CMB flux and melt weight of the viscosity blend against the melt coordinate of the bottom cell](../assets/validation/core_cmb_law_by_phase.svg#only-light){ width="80%" }
![Weight of the liquid law in the CMB flux and melt weight of the viscosity blend against the melt coordinate of the bottom cell](../assets/validation/core_cmb_law_by_phase_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the melt coordinate of the bottom cell, 0 at the solidus and 1 at the liquidus. The vertical axis, "Melt weight", is the weight of the liquid law, from 0 to 1. The thick line, "viscosity", is the melt weight $s$ from the closed form; the dots, "CMB law", are the weight that the solver's CMB flux implies. The dotted vertical lines mark the solidus and the liquidus. A pass puts every dot on the thick line; the tolerance of $10^{-9}$ is too small to see.

**Known limit.** The test checks the NumPy path of the solver at the transition of the test configuration; the related tests below check the JAX path and other widths and thresholds. At the solidus and the liquidus themselves the weight is 0.0024 and 0.9998 in the plotted configuration (width 0.15), and 0.009 and 0.999 at the PROTEUS width 0.2, so each law keeps a small share there. The test does not run a coupled evolution.

The weight has the step $1 - m(\phi_v)$ of the viscosity blend at the single-phase threshold $\phi_v$. At the default `matprop_smooth_width` of 0.01 the step is 0 in double precision at $\phi_v = 0.5$, $2 \times 10^{-9}$ at $\phi_v = 0.1$ and 0.018 at $\phi_v = 0.02$. With $\phi_v$ close to the solidus, $s$ rises at $\phi_v$ and falls back to the tanh term above it: with $\phi_v = 0.01$ it is 0.017 at $\phi_0 = 0.0099$, 0.135 at 0.0101 and 0.039 at 0.02. With $\phi_v$ close to the liquidus, $s$ falls below the tanh term just under $\phi_v$ and jumps back at $\phi_v$: with $\phi_v = 0.99$ it is 0.88 at $\phi_0 = 0.9899$ and 0.998 at 0.9901. The viscosity has the same steps. `tests/test_cmb_law_by_phase.py::test_the_quoted_weights_of_the_defaults` pins these values.

??? info "Test details"
    - Reference: the melt weight of the two-stage viscosity blend, from its closed form (exact identity of the law); `test_the_cmb_weight_is_the_weight_the_bottom_cell_viscosity_takes` also compares the weight with the one that the viscosity of the same cell implies between its solid and liquid values, within $10^{-9}$, at the transitions (0.4, 0.15) and (0.5, 0.1).
    - Tolerance: $10^{-9}$ absolute in the weight; below $10^{-6}$ at $g = -0.1$ and above $1 - 10^{-6}$ at $g = 1.1$.
    - Discrimination: at the solver's numpy call site, the opposite weight ($1 - s$), the tanh stage alone without the smoothing step, and the tanh of width $(w/2)/\operatorname{artanh} 0.9$ alone each fail this test.
    - Test id: `tests/test_cmb_weight_viscosity_blend.py::test_the_cmb_law_follows_the_viscosity_melt_weight_across_the_mush`
    - Command: `pytest tests/test_cmb_weight_viscosity_blend.py -k across_the_mush` (add `--validation-plots` to write the plot pair)
    - Related tests in `tests/test_cmb_weight_viscosity_blend.py`: `test_the_jax_rhs_takes_the_same_weight` (the JAX path against the same closed form at 10 points), `test_both_paths_follow_the_smoothing_width_and_the_single_phase_threshold` (both paths at a smoothing width of 0.3 and a single-phase threshold of 0.3), `test_both_paths_take_the_threshold_of_an_enabled_solid_rheology` (`phi_visc_single = 0.3` with the solid rheology on, at a smoothing width of 0.3) and `test_a_centre_outside_zero_to_one_is_taken_without_and_refused_with_the_solid_rheology` (centres $-0.3$ and 1.3).

### The law on the states of a coupled run

**Why this check exists.** A change of the weight changes the CMB heat flux of a coupled run in 2 ways: at the same state through the law, and later because the run reaches other states. A comparison of 2 coupled runs mixes both. This check takes the first alone: it fails if the inputs do not give the flux the run stored, if the melt weight $s$ of the phase evaluator differs from its closed form, or if the 2 fluxes differ by more than the law alone gives. The first test of this section checks that the solver passes $s$ to its flux.

**What it tests.** The test reads 239 states of a coupled PROTEUS run of 1 Earth mass (PALEOS MgSiO3 mantle, transition centre $\phi_\text{rheo} = 0.4$ and width $w = 0.2$), from the first step to the end of the run at 221 kyr. At each state it takes the inputs of the CMB flux of the bottom cell that the solver used: the core and cell temperatures, the properties of the layer, the gravity, the distances and the shell contrast (core temperature minus surface temperature). It also takes the melt fraction $\phi_0$ of the bottom cell at the CMB pressure and its melt coordinate $g$ (0 at the solidus, 1 at the liquidus). The run used the band weight $s_b = \tfrac{1}{2}[1 + \tanh((\phi_0 - \phi_\text{rheo})/w_b)]$, with $w_b = (w/2)/\operatorname{artanh} 0.9$, which is 0.05 and 0.95 at $\phi_\text{rheo} \mp w/2$. The solver uses the melt weight $s$ of section 15. It requires:

- the band weight $s_b$ with these inputs to give the CMB flux that the run stored, to $10^{-12}$;
- the melt weight $s$ of the phase evaluator at the stored melt coordinate to equal its closed form to $10^{-12}$, and the weight and the flux that the tool recorded from the solver to $10^{-12}$;
- the ratio of the 2 fluxes to equal $(q_{450}/q_{16})^{s - s_b}$ to $10^{-12}$, and 1 to $10^{-6}$ where the cell is liquid ($g \ge 1.05$);
- the smallest and the largest ratio to be 0.776 and 1.020, to $5 \times 10^{-4}$.

**How we know the right answer.** The first condition ties the inputs to the run, which computed its stored flux from the same inputs with the band weight. The tool recorded the weight and the flux of the solver with the same functions, so the 2 checks of these columns are regression pins; the closed form of $s$, the formula of this section written out in the test, and the identity below tell a wrong weight apart. The flux goes as $\mathrm{Ra}_\text{crit}^{-1/3}$. The law blends $\ln \mathrm{Ra}_\text{crit}$, so at one state, with the same inputs, the fluxes of 2 weights differ by the factor $(q_{450}/q_{16})^{\Delta s}$ and by nothing else; the third condition checks this identity in the code.

**Why it matters.** The ratio is the change of the CMB heat flux that the melt weight alone makes, at the states that a mantle goes through as it freezes. Where the cell is not liquid ($g < 1.05$), the ratio is below 1 except at 3 states with $\phi_0$ between 0.36 and 0.40, where it reaches 1.020; it falls to 0.776 at $\phi_0 = 0.52$. The melt weight $s$ is wider than the band weight $s_b$. Below the centre it gives the liquid law more weight, and along this run $q_{450} < q_{16}$ there at most states, so the flux falls. Above the centre it gives the liquid law less weight, and $q_{450} > q_{16}$ there, so the flux falls too.

![CMB heat flux with the melt weight over the flux with the band weight, at the stored states of a coupled run, against the melt fraction of the bottom cell](../assets/validation/core_cmb_law_stored_states.svg#only-light){ width="80%" }
![CMB heat flux with the melt weight over the flux with the band weight, at the stored states of a coupled run, against the melt fraction of the bottom cell](../assets/validation/core_cmb_law_stored_states_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the melt fraction $\phi_0$ of the bottom cell at the CMB pressure. The vertical axis is the CMB heat flux with the melt weight over the flux with the band weight, at the same state; 1 is no change. The shaded band is $\phi_\text{rheo} \pm w$. The line joins the 239 states in the order of their melt coordinate $g$. 11 states lie at $\phi_0 = 1$: the 6 liquid states ($g \ge 1.05$) and 5 states just above the liquidus, with ratios from 0.998 to 1. The checks to $10^{-12}$ and $10^{-6}$ are not on the plot.

**Known limit.** The test takes one run, with one transition. The bottom cell does not reach the solidus in this run: its melt fraction is 0.03 at the last state, so only the closed-form tests of this section check the solid side of the weight. The ratio depends on the state through $q_{450}/q_{16}$, which goes from 0.30 to 7.6 along this run, so a run with another mantle, core or transition has other values. The test does not run a coupled evolution.

??? info "Test details"
    - Reference: the CMB flux stored in the run (band weight $s_b$), the closed form of $s$, and the solver's flux and weight at each state (melt weight $s$), written by `tools/verification/make_cmb_law_stored_states.py`. It builds the solver of each state through PROTEUS, on the structure that the state ran on.
    - Data: `tests/validation/data/cmb_law_stored_states.csv` (the column `phi_b` is $\phi_0$); the PROTEUS commit and Aragog version of the run, the commits that rebuilt the states, and the hashes of the configuration and the helpfile of the run are in `cmb_law_stored_states_provenance.json`.
    - Tolerance: $10^{-12}$ absolute between $s$ and its closed form and in the recorded weight, relative in the stored and the recorded flux and in the identity of the ratio; $10^{-6}$ in the ratio of a liquid cell; $5 \times 10^{-4}$ in the smallest and the largest ratio.
    - Test id: `tests/test_cmb_weight_viscosity_blend.py::test_the_weight_of_the_viscosity_changes_the_cmb_flux_of_stored_states_by_the_law_alone`
    - Command: `pytest tests/test_cmb_weight_viscosity_blend.py -k stored_states` (add `--validation-plots` to write the plot pair)

## 16. The CMB closure ledger across the melt band

<!-- The numbers of this section come from its test, from the round-off probe of its stored rows and from a separate measurement of the same calls (Simpson split, node counts, tolerance and step-cap runs), so the page test has no number of it to check. -->

**Why this check exists.** The `energy_balance` closure turns the core cooling rate into the entropy rate of the CMB node ([explanation](../Explanations/core_bc.md#the-entropy-slope-at-the-cmb-node)). With the wrong conversion factor the core loses more or less heat than crosses the core-mantle boundary (CMB). The factor $c_p/T$, made from the heat capacity of the blend, is such a wrong factor in the melting band: along the same trajectories it would miss by up to 20 % of the CMB heat at the starts in the mush and by 41 % at the start in the smoothing band below the solidus ($g = -0.02$). The test fails if the slope closure misses by more than $10^{-3}$ of the CMB heat in the mush.

**What it tests.** The solver runs one call of 2 yr with the slope closure from 16 melt coordinates $g$ (0 at the solidus, 1 at the liquidus) between $-0.04$ and $1.15$. For each call the ledger miss is $r = C\, \Delta T_\text{cmb} + q$, with $C$ the heat capacity of the core, $\Delta T_\text{cmb}$ the change of the node temperature and $q$ the CMB heat of the call in J ($\Delta E_\text{cmb}$ of the [ledger check](../Explanations/core_bc.md#ledger-check-of-the-cmb-closure); not the flux $q$ of section 3). The test requires the miss to equal the closed form below within $10^{-3}$ of $q$, and in the mush to stay within $10^{-3}$ of $q$ and within the [solver bound](../Explanations/core_bc.md#ledger-check-of-the-cmb-closure). It also evaluates the closed form of $c_p/T$ along the same trajectories; its size must exceed 5 % at one start or more in the mush. The call from $g = 1.1$ crosses the smoothing tail of the blend above the liquidus, where $c_p/T$ also differs from the slope; there the miss must stay below $10^{-3}$ of $q$ and the closed form of $c_p/T$ must exceed $5 \times 10^{-3}$. Each row must also equal its stored row to $2 \times 10^{-5}$ in the mush (Test details).

**How we know the right answer.** The core balance of Bower et al. (2018)[^cite-bower2018] Eqs. 19-21 gives $C\, dT_\text{cmb}/dt = -E$, with $E$ the CMB heat flow. A closure with the factor $k = c_{p,\text{used}} (\partial T/\partial S)_\text{tab}/T$ moves the node at $k$ times that rate. Here $(\partial T/\partial S)_\text{tab}$ is the slope of the tabulated temperature that the node follows. The miss of a call is therefore $\int (1 - k)\, E\, dt$, summed over the accepted steps. For the slope closure $k = 1$ in the mush. A second test runs the $c_p/T$ closure itself at 4 states and finds its miss equal to its own closed form within $10^{-3}$.

**Why it matters.** The core temperature sets the CMB heat flow and the start of core freezing in every PROTEUS run with the default `core_bc`.

![Ledger miss of one call against the melt coordinate of the CMB node](../assets/validation/core_cmb_closure_ledger.svg#only-light){ width="80%" }
![Ledger miss of one call against the melt coordinate of the CMB node](../assets/validation/core_cmb_closure_ledger_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the melt coordinate $g$ of the CMB node at the call start; the shaded band is the mush. The y axis is the miss $r/|q|$ on a symmetric log scale, linear between $-10^{-4}$ and $10^{-4}$. Points in the text colour are the solver with the slope closure, named $(dS/dT)_P = 1/(\partial T/\partial S)_P$ in the legend after its factor; the line in the same colour is the closed form of the slope closure. The red line is the closed form of $c_p/T$ along the same trajectories. A pass puts every point within $10^{-3}$ of its line; on this axis the points in the mush lie visibly off the line of the slope closure (see the limit below). The plot shows the stored rows of one macOS run (`tests/validation/data/cmb_closure_ledger_rows.json`); each test run compares its own rows with them.

**Known limit.** In the mush the line of the slope closure is near 0 (below $2 \times 10^{-9}$). The points lie $3.6 \times 10^{-5}$ to $5.2 \times 10^{-5}$ from it at $g = 0.4$ to $0.99$, and up to $4.5 \times 10^{-4}$ at $g = 0.02$ to $0.3$. This gap is the quadrature error of the check, the trapezoid sum of the CMB heat $q$ over the trace nodes, not an error of the closure; $q$ is the solver output `step_dE_F_cmb_J`, so the booked CMB heat carries the same error. A separate measurement on the same calls, not part of the test, shows this. The calls at $g = 0.4$ to $0.99$ have 625 or more trace nodes, and with Simpson's rule on the same nodes the miss of the closure falls below $9 \times 10^{-8}$. The calls at $g = 0.02$ to $0.3$ have 8 to 16 nodes, too few for Simpson's rule to separate the 2 errors (it leaves up to $6.2 \times 10^{-5}$). With the step of the 2-yr call at $g = 0.1$ capped at 0.1 yr to 2/258 yr, at the same tolerance, the gap falls with the square of the node count, from $1.2 \times 10^{-5}$ at 25 nodes to $8.1 \times 10^{-8}$ at 261; Simpson's rule on those nodes leaves at most $1.5 \times 10^{-8}$ at these 5 caps, and a closure scaled by 1.001 shows there as $10^{-3}$. The calls use Radau at `rtol = atol = 1e-10`; atol is raised to its floor of 1e-8, and to 1e-7 at the 2 starts below the solidus, as the stored rows hold.

**Known limit.** Below the solidus the slope closure misses by the table consistency of the test tables: $6.2 \times 10^{-3}$ at $g = -0.04$, as the closed form predicts. Just above the liquidus, from $g = 1$ to $1.0075$, the test tables hold a flat (padded) cell near the CMB pressure, where the path of a call depends on round-off; the melt-side calls start at $g = 1.1$ and $1.15$ and stay above it (lowest $g$ 1.014 and 1.061), and the cell has a test of its own (`tests/test_cmb_closure_ledger.py::test_a_call_through_a_padded_cell_is_left_out_of_the_check`). From the uniform start the node falls by about 0.08 in $g$ within the first 0.2 yr, so a call that starts between $g = 1$ and about $1.09$ reaches the cell. A call that crosses it (starts from $g = 1.005$ to $1.08$, 2 yr and 0.2 yr calls at 145.7 GPa) misses 3 % to 24 % of its CMB heat with either closure, and the ledger check leaves it out.

Every row also moves with round-off. A start changed by $\pm 10^{-14}$ to $\pm 10^{-11}$ of its value moves a row by up to $7.5 \times 10^{-7}$ in the mush and up to $1.6 \times 10^{-4}$ outside it. The plot check compares statistics of each plotted line with a tolerance of $10^{-6}$ of the range of that line, $6 \times 10^{-9}$ for the solver points, so these shifts are 120 to $2.5 \times 10^4$ times that tolerance. A plot drawn from fresh rows failed this check in one Linux nightly (the $c_p/T$ line moved by 4.3 times its tolerance), so the plot is drawn from the stored rows.

??? info "Test details"
    - Reference: the closed form $\int (1 - k)\, E\, dt$ along each trajectory, from Bower et al. (2018)[^cite-bower2018] Eqs. 19-21.
    - Tolerance: $10^{-3}$ of $q$ between the solver and the closed form, and $10^{-3}$ of $q$ in the mush (largest found $4.5 \times 10^{-4}$ for both), and the solver bound; the largest magnitude of the $c_p/T$ closed form in the mush must exceed $0.05$ (it reaches $0.20$, with a negative sign). At $g = 1.1$ the miss must stay below $10^{-3}$ (found $8.0 \times 10^{-5}$) and the magnitude of the $c_p/T$ closed form must exceed $5 \times 10^{-3}$ (found $1.2 \times 10^{-2}$, with a negative sign).
    - Stored rows: each fresh row is compared with its stored row in `tests/validation/data/cmb_closure_ledger_rows.json`.
        - Rule: every plotted value must agree with its stored value to the tolerance below, which is 6.5 times the largest shift measured on macOS at $g = 1.15$ and 10 to 113 times at the other starts, over 10 calls per start with 1 change each, not combined: the start times $1 \pm 10^{-14}$, $10^{-13}$, $10^{-12}$ or $10^{-11}$, or the solver tolerances times 0.99 or 1.01 (these calls are not stored); the solver tolerances of each call must be equal. No row shift on Linux was measured.
        - Values: $2 \times 10^{-5}$ in the mush; $3 \times 10^{-3}$, $3 \times 10^{-5}$, $2 \times 10^{-3}$ and $10^{-3}$ at $g = -0.04$, $-0.02$, $1.1$ and $1.15$.
        - Detection: a closure scaled by $1 + \epsilon$ moves the miss of each start in the mush by $\epsilon$, so the stored rows detect $\epsilon$ above $2 \times 10^{-5}$.
        - Weak or absent where the tolerance is at least 0.48 of the stored value: the miss at $g = 0.5$ to $0.99$ (52 % to 55 %); the miss and the closed form of the slope closure at $-0.04$ (48 % and 49 %) and $c_p/T$ there (1.1 times); the closed form of the slope closure in the mush (near 0 by construction); the miss and the closed form of the slope closure at $1.1$ (25 and 28 times), and the miss and both closed forms at $1.15$ (22 to 28 times).
    - Test id: `tests/test_cmb_closure_validation.py::test_the_cmb_ledger_across_the_melt_band`, and `::test_the_cp_over_t_closure_misses_by_its_closed_form` for the run of the $c_p/T$ closure; `tests/test_cmb_closure_ledger_rows.py::test_the_stored_rows_match_the_case` for the stored file.
    - Command: `pytest tests/test_cmb_closure_validation.py` (add `--validation-plots` to write the plot pair from the stored rows). `ARAGOG_WRITE_LEDGER_ROWS=1` writes the stored rows from the run; it refuses while `src`, `tests`, `tools` or `pyproject.toml` has uncommitted changes and warns with each shift above its tolerance.

## 17. The CMB closure on the states of 2 coupled runs

<!-- The numbers of this section come from its test, so the page test has no number of it to check. -->

**Why this check exists.** Section 16 uses the test tables. This case uses the PALEOS:MgSiO3 tables and the CMB-node states of 2 coupled PROTEUS runs (1 Earth mass, `input/all_options.toml`). It fails if the closed form, evaluated with the code's blend on those tables, does not give the miss that the runs measured.

**What it tests.** The 2 runs share the configuration and the tables. One uses $c_p/T$ and has neither the lid melt nor the CMB law by phase of [#121](https://github.com/FormingWorlds/aragog/pull/121); the other uses the slope closure. The test checks these stored runs and compares each run with the closed form of its own closure, not the 2 runs with each other. For each output row the test takes the node entropy at the row start and end, the CMB pressure, the CMB heat $q$ of the row (J) and the core heat change $\Delta E$. It evaluates the closure factor $k$ at both ends and predicts the miss $r/|\Delta E| = \text{sign}(q)\, (1/\bar{k} - 1)$, with $\bar{k}$ the mean of the 2 ends. It uses the rows in the mush with a CMB power above $10^{16}$ W and with $k$ that changes by less than 0.02 in the row: 17 rows of the $c_p/T$ run and 13 of the slope run.

**How we know the right answer.** The same balance as in section 16, Bower et al. (2018)[^cite-bower2018] Eqs. 19-21. The test first checks that the blend gives the stored node temperature of every row within $10^{-6}$ K.

**Why it matters.** It shows the size of the closure error in a real run: 1.9 % to 10.5 % of the core heat change in the $c_p/T$ run between 4.2 and 42.3 kyr, and at most $8.0 \times 10^{-4}$ in the slope run between 1.8 and 14.1 kyr.

![Ledger miss per output row of the 2 coupled runs against time](../assets/validation/core_cmb_closure_paleos.svg#only-light){ width="80%" }
![Ledger miss per output row of the 2 coupled runs against time](../assets/validation/core_cmb_closure_paleos_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time of the row in years, on a log scale. The y axis is the miss $r/|\Delta E|$ of the row on a symmetric log scale, linear between $-10^{-4}$ and $10^{-4}$. Red is the $c_p/T$ run; the slope run is in the text colour, named $(dS/dT)_P$ in the legend after its factor. Points are the runs, lines the closed form; hollow points are rows the test does not compare (outside the mush, a padded cell, or a fast change of $k$). A pass puts the filled points on their lines.

**Known limit.** Rows with a CMB power below $10^{16}$ W are left out: there the solver tolerance dominates the row ([ledger check](../Explanations/core_bc.md#ledger-check-of-the-cmb-closure)). The stored tables cover 104 to 131 GPa and the melt band with 500 J/kg/K on each side.

??? info "Test details"
    - Reference: the closed form $\text{sign}(q)\,(1/\bar{k} - 1)$, Bower et al. (2018)[^cite-bower2018] Eqs. 19-21, on the run tables.
    - Data: `tests/validation/data/cmb_closure_paleos_runs.npz`, provenance in `cmb_closure_paleos_runs_provenance.json`, built by `tests/reference/build_cmb_closure_paleos_runs.py`.
    - Tolerance: $2 \times 10^{-3}$ (largest found $1.4 \times 10^{-3}$ for $c_p/T$, $8.0 \times 10^{-4}$ for the slope closure); the $c_p/T$ run must miss by more than 0.05 in some row.
    - Test id: `tests/test_cmb_closure_validation_paleos.py::test_the_closed_form_gives_the_ledger_miss_of_both_runs`
    - Command: `pytest tests/test_cmb_closure_validation_paleos.py` (add `--validation-plots` to write the plot pair)

## 18. The CMB node rate of each closure

<!-- The numbers of this section come from its test, so the page test has no number of it to check. -->

**Why this check exists.** Sections 16 and 17 check a whole call. This case checks the closure at one state, where the solver tolerance plays no part. It fails if a closure moves the node at another rate than the core, as $c_p/T$ does in the mush. It also fails if the closure and the reconstruction of the node entropy use different node positions: a `gradient` closure with $\Delta r/2$ in place of $r_0 - r_\text{cmb}$ misses by up to $3.3 \times 10^{-4}$.

**What it tests.** At one state with the CMB node in the solid ($g = -0.03$), the mush ($g = 0.3$ and $0.9$) or just above the liquidus ($g = 1.004$), it evaluates the right-hand side; the JAX check leaves out $g = 0.3$. In `energy_balance` (NumPy and JAX) and `gradient` it requires $C\, (\partial T/\partial S)_P\, dS_\text{node}/dt = -E$. In `core_module` it requires $(\partial T/\partial S)_P\, dS_\text{node}/dt = dT_\text{top}/dt$, the rate of the core top. In the mush it also requires the closure slope to equal the central difference of the evaluated node temperature within $10^{-6}$, so there the node moves at the core rate. In the solid and just above the liquidus the test checks the identity with the closure slope only: there the tabulated slope differs (by 1 % at $g = -0.03$, and it is 0 in the padded cell at $g = 1.004$).

**How we know the right answer.** It is the chain rule at fixed pressure, $dT = (\partial T/\partial S)_P\, dS$, with the core balance of Bower et al. (2018)[^cite-bower2018] Eqs. 19-21.

**Why it matters.** The same factor sets the node rate in every step of every run with these closures.

This case has no plot: it checks single states, with an identity of the code and, in the mush, the slope of the evaluated temperature.

??? info "Test details"
    - Reference: the chain rule at fixed pressure and the core balance.
    - Tolerance: relative $10^{-10}$; in `gradient` also 50 times the double-precision round-off of the summed rates that make up the node rate; relative $10^{-6}$ between the closure slope and the central difference in the mush.
    - Test id: `tests/test_cmb_closure_ledger.py::test_the_rhs_moves_the_node_temperature_at_the_core_rate` (the mush), `::test_the_rhs_divides_by_the_closure_slope_outside_the_mush` (the solid and above the liquidus), `::test_the_jax_rhs_moves_the_node_temperature_at_the_core_rate`
    - Command: `pytest tests/test_cmb_closure_ledger.py -k "rhs_moves or rhs_divides"`

## 19. The repeat of a call that the ledger refuses

<!-- The numbers of the stored runs in this section (runs, start, calls, misses, steps, times) come from the stored file; tests/test_cmb_ledger_repeat_runs.py::test_the_numbers_on_the_page_match_the_stored_runs builds each of them from that file and finds it in this section. The planet mass comes from the tutorial config. -->

**Why this check exists.** At `rtol = 1e-8`, a call with the CMB node in the mush can miss the [ledger check](../Explanations/core_bc.md#ledger-check-of-the-cmb-closure) by more than 10 times its bound $B$ with the closure right. The solver then solves the call once more at `rtol = 1e-10`. It keeps that solve only when the new miss is at most 10 times the bound of each attempt ([what happens after a miss](../Explanations/core_bc.md#what-happens-after-a-miss)). This case reads stored coupled runs and does not run Aragog itself. It fails if a stored repeat misses by more than $B$ or fails the keep rule of the solver, if a stored run stops, or if a stored run keeps a call above $10\,B$. The tests in `tests/test_cmb_ledger_repeat.py` check the repeat in the solver, also that a closure 3 % off is not kept.

**What it tests.** It reads 4 stored coupled PROTEUS runs of the layer-trapping tutorial, `input/tutorials/tutorial_layer_trapping.toml` of [PROTEUS #1090](https://github.com/FormingWorlds/PROTEUS/pull/1090) (1 Earth mass, `energy_balance` core, CVODE, `trap_mode = "none"`), at `rtol = 1e-8`. The 4 runs use one Aragog commit, named in the stored file. Their starts differ only in the PROTEUS start parameter `delta_T_super` (500 K), by about $5 \times 10^{-7}$ K. A fifth run, the base run, has the first start on the Aragog code without the repeat. The keep rule of the commit of the 4 runs also asks the repeat to miss by at most $(10^{-10}/10^{-8})^{1/4} \approx 0.32$ of the refused miss, so it keeps no call that the current rule refuses. Every stored repeat passes both rules: its miss is at most 0.022 of the refused miss. For every call that the check refused, the test takes the miss $r$ and the bound $B$ of the refused attempt and of its repeat. It requires every repeat to miss by at most $B$; each stored repeat also passes the keep rule of the solver. Every run must end with the mantle solid, near 3.33 Myr, with no failed repeat and no kept call above $10\,B$; the base run must stop. The file names the commits and the start of each run.

**How we know the right answer.** This case has no outside reference. The bound $B$ of each call comes from the ledger check itself, which ties the CMB closure to the core heat balance of Bower et al. (2018)[^cite-bower2018] Eqs. 19-21: a call within its bound keeps that balance to the accuracy of the solver. The 4 runs hold 13 refused calls, 2 to 4 per run. At `rtol = 1e-8` they miss by 10.5 to 15.5 $B$, and their repeats at `rtol = 1e-10` by 0.0087 to 0.56 $B$.

**Why it matters.** Without the repeat, 3 refused calls in a row stop a coupled run: the base run stops at 0.51 Myr after 3 refused calls. With the repeat every run reaches its end. The repeats take 0.15 % to 0.45 % of the solver steps of a run, and the refused attempts 0.13 % to 0.18 %.

![Miss over bound of each refused call and of its repeat against the time of the call](../assets/validation/core_cmb_ledger_repeat.svg#only-light){ width="80%" }
![Miss over bound of each refused call and of its repeat against the time of the call](../assets/validation/core_cmb_ledger_repeat_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the time of the refused call in Myr. The y axis is the miss over its bound, $|r|/B$, on a log scale. Red circles are the refused attempts at `rtol = 1e-8`, squares in the text colour their repeats at `rtol = 1e-10`. The dashed line at $10\,B$ is where the check refuses a call; the dotted line at $B$ is where it warns. A pass puts every square below the dotted line.

**Known limit.** The repeat removes the stops, not the smaller misses. In each run 69 to 101 of the 847 or 848 calls (8.1 % to 11.9 %) stay between $B$ and $10\,B$, which the check only logs. A call still raises when its repeat misses by more than 10 times either bound, stops early, or has no checked miss. A closure error below $10\,B$ under a larger solver error is kept with a warning, as on a call that is not repeated. A call at an `rtol` below $10^{-9}$, such as $5 \times 10^{-10}$, gets no repeat. The stored runs use the hard mixing-length switch (`mlt_switch_width = 0`); the aragog commit of each run is in the provenance of `tests/validation/data/cmb_ledger_repeat_runs.json`. The stored runs are a record: the test does not run them again.

??? info "Test details"
    - Reference: the ledger check of each call, with its bound $B$ ([ledger check](../Explanations/core_bc.md#ledger-check-of-the-cmb-closure)); no outside reference.
    - Data: `tests/validation/data/cmb_ledger_repeat_runs.json`, built by `tests/reference/build_cmb_ledger_repeat_runs.py` from the run logs; its provenance names the Aragog, PROTEUS and Zalmoxis commits, the start and the log hash of each run.
    - Tolerance: every repeat at most $B$ (largest found 0.56 $B$) and within the keep rule; 0 stopped runs, 0 failed repeats and 0 kept calls above $10\,B$; the base run stops; each number on this section equals the stored file.
    - Test id: `tests/test_cmb_ledger_repeat_runs.py::test_every_refused_call_passes_on_its_repeat_and_no_run_stops`, `::test_the_numbers_on_the_page_match_the_stored_runs`, `::test_the_stored_runs_name_their_commits_and_starts`; the repeat in the solver: `tests/test_cmb_ledger_repeat.py`.
    - Command: `pytest tests/test_cmb_ledger_repeat_runs.py` (add `--validation-plots` to write the plot pair)

## 20. The alloy melting curve in the core budget

The 2 cases below check that the budget reads the alloy liquidus, and how far a core of fixed composition can grow.

### The budget reads the alloy liquidus at the bulk composition

**Why this check exists.** With `melting_curve = "alloy"` the core budget takes its melting curve from `AlloyLiquidus`, the liquidus of iron with light elements ([core alloy liquidus](../Explanations/core_alloy_liquidus.md)). If the builder passed a wrong composition, for example a dropped key or a mass fraction given to the wrong element, the onset of inner-core growth and the freeze-out temperature would be wrong. The test fails then, and also when the budget reads another curve than the alloy liquidus. An error inside `AlloyLiquidus` itself moves both sides of the comparison and is not caught here; [its own validation](core_alloy_liquidus.md) checks it against the source papers.

**What it tests.** The test builds the budget of a Gaussian Earth core: central density 12500 kg m$^{-3}$, length scale 7200 km, CMB radius 3480 km and CMB pressure 136 GPa, so the centre is at 356.8 GPa. The core holds 2 wt% S, 4 wt% Si, 1 wt% O, 0.5 wt% C, 0.2 wt% H and 0.1 wt% N, given as `w_S` to `w_N`. Three values of the budget are compared with the same values computed from `AlloyLiquidus` at that composition:

- the onset temperature $T_\text{onset}$, the CMB temperature at which the adiabat meets the liquidus at the centre;
- the freeze-out temperature $T_\text{freeze}$, the liquidus at the CMB pressure;
- the superheat, the adiabat minus the liquidus, at 33 radii for CMB temperatures of 3600 K and 4200 K.

Other tests of the same file check that a negative, non-finite, boolean or quoted mass fraction is refused, that fractions summing to 1 are refused, and that a nonzero `alpha_c` or `c_light` is refused with `"alloy"`, since the alloy keys already carry the light elements.

**How we know the right answer.** The budget defines the 3 values from the melting curve alone: $T_\text{onset} = T_m(P_\text{cen}) / (T_\text{cen}/T_\text{cmb})$ along the adiabat, $T_\text{freeze} = T_m(P_\text{cmb})$, and the superheat $T_a(r) - T_m(P(r))$. The right answer is the same formula with `AlloyLiquidus` called directly, so the 2 sides must agree to round-off.

**Why it matters.** The onset and freeze-out temperatures decide when the inner core starts to grow and when the core is solid. Between them the budget books the latent heat of the inner core, which changes how fast the core cools.

![Melting temperature against pressure for pure iron and the alloy, the values the budget reads, and the adiabat at the onset](../assets/validation/core_alloy_selector_liquidus.svg#only-light){ width="80%" }
![Melting temperature against pressure for pure iron and the alloy, the values the budget reads, and the adiabat at the onset](../assets/validation/core_alloy_selector_liquidus_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the pressure in the core in GPa, from the CMB on the left to the centre on the right. The y axis is the temperature in K. The upper line is pure iron, the lower solid line is `AlloyLiquidus`, and the points are the melting temperature that the budget reads. The dashed line is the adiabat at the onset temperature. A pass puts every point on the alloy line.

**Known limit.** For the composition above, $T_\text{onset}$ is 3592 K and $T_\text{freeze}$ is 3732 K. The CMB then freezes before the centre, and the guard refuses every state with solid. The next case shows the window of growth of simpler alloys.

??? info "Test details"
    - Reference: the budget's definitions of $T_\text{onset}$, $T_\text{freeze}$ and the superheat, evaluated with `AlloyLiquidus` directly; no outside reference.
    - Tolerance: $10^{-12}$ relative on $T_\text{onset}$ and $T_\text{freeze}$; $10^{-12}$ relative plus $10^{-8}$ K on the superheat.
    - Test id: `tests/test_core_alloy_selector.py::test_the_alloy_budget_reads_the_liquidus_of_the_bulk_composition`; the refusals: `tests/test_core_alloy_selector.py`.
    - Command: `pytest tests/test_core_alloy_selector.py` (add `--validation-plots` to write the plot pair)

### An alloy core has no bound on the outer-core mass

**Why this check exists.** The iron curve refuses a state whose outer core holds less than 0.9 of the core mass when it has a gravitational term (`alpha_c`, `c_light`) or a light-element depression, and the quadratic curve when it has a gravitational term. If this bound applied to an alloy core, a half-frozen alloy core would be refused, and the test fails.

**What it tests.** On the Gaussian core of the case above, cores with 1 wt% S alone, and with 5 wt% Si, 1 wt% H and 1 wt% N, frozen to half their mass, are accepted by the regime guard. The plot shows how far cores of 1 and 2 wt% S grow.

**How we know the right answer.** The bound exists because a fixed light-element fraction becomes wrong as the inner core grows ([core boundary conditions](../Explanations/core_bc.md#light-elements-in-the-outer-core)). The outer core of an alloy follows the enrichment law instead, so no such bound applies.

**Why it matters.** Without partition keys (`D_<el>` is 1) the outer core keeps the bulk composition as the inner core grows, so the liquidus at the inner-core boundary does not fall, and such a core grows from the centre over a limited range of temperature. A bound of 0.9 would refuse every state of that range on the 2 S cores below. On this profile:

- With 2 wt% S alone, the onset is 19.0 K above the freeze-out, but the outer core holds at most 0.044 of the core mass in any state of bottom-up growth. The core is almost solid within 0.5 K of the onset.
- With 1 wt% S alone, the window is 254 K, and the outer core holds at most 0.89 of the core mass in bottom-up growth. These states are accepted, a core half frozen included.

The alloy curve with no light elements, pure iron, grows from the centre on the same profile, between a CMB temperature of 4712 K and 4192 K. An outer core that gets richer in light elements as the inner core grows lowers the liquidus at the inner-core boundary and slows the growth; [section 21](#21-light-elements-of-a-growing-inner-core) checks this enrichment.

![Outer-core mass fraction against the temperature below the onset for 1 and 2 wt% S at fixed composition](../assets/validation/core_alloy_selector_growth.svg#only-light){ width="80%" }
![Outer-core mass fraction against the temperature below the onset for 1 and 2 wt% S at fixed composition](../assets/validation/core_alloy_selector_growth_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the onset temperature minus the CMB temperature in K, on a log scale. The y axis is the outer-core mass fraction. Solid lines are states of bottom-up growth; crosses are states that the guard refuses as another regime. The dotted line marks a core half frozen, a state that the test accepts.

??? note "Why the 1 wt% S line steps"
    For 1 wt% S the states within 0.7 K of the onset and those between 4.6 and 5.8 K below it are not bottom-up growth. The step of the line comes from the second interval. There the adiabat crosses the liquidus 3 times. At 4.8 and 5.0 K below the onset the crossings lie between 262 and 290 GPa, where the slope of the liquidus, 7.19 to 7.69 K/GPa, is close to that of the adiabat, 7.34 to 7.41 K/GPa. Between 262 and 274 GPa the 2 curves stay within 0.5 K of each other.

??? info "Test details"
    - Reference: the enrichment law, under which no outer-core mass bound applies; no outside reference.
    - Tolerance: none; the test checks that the states are accepted.
    - Test id: `tests/test_core_alloy_selector.py::test_an_alloy_core_keeps_no_outer_core_bound`
    - Command: `pytest tests/test_core_alloy_selector.py` (add `--validation-plots` to write the plot pair)

## 21. Light elements of a growing inner core

**Why this check exists.** With partition coefficients `D_<el>` below 1, the outer core gets richer in light elements as the inner core grows ([light elements in the outer core](../Explanations/core_bc.md#light-elements-in-the-outer-core)). The 5 cases below compare the parts of this model with results that the code does not compute itself, and check that the core heat still closes call by call. Each case names the fault that makes it fail; a table of other checks ends the section.

The cases use 3 core structures:

- the Gaussian core of section 20 (CMB radius 3480 km, CMB pressure 136 GPa), for the composition, boundary-sensitivity and heat-change cases;
- a uniform core of density 11000 kg m$^{-3}$, for the gravitational-energy case;
- the core of the solver tests of the [core ledger closure](#core-ledger-closure) and the tabulated core of the [core ledger of each solver call](core_tabulated.md#the-core-ledger-of-each-solver-call), for the ledger case.

Several cases use the effective heat capacity $\tilde C$ of the core (section 2), the sum of its secular, latent and gravitational parts. The latent and gravitational parts scale with the rate of inner-core growth, so $\tilde C$ steps where the slope of the liquidus steps.

### The outer-core composition follows the mass balance

**Why this check exists.** A wrong exponent in the enrichment law gives a wrong outer-core composition, and the closed form below then differs from the code. A law that does not keep the element mass also fails the second check, which does not use the closed form.

**What it tests.** The Gaussian core of section 20 holds 2 wt% S, 4 wt% Si, 1 wt% O, 0.5 wt% C, 0.2 wt% H and 0.1 wt% N. All 6 partition coefficients $D$ take one value from 0, 0.33, 0.7, 0.8 and 1. At inner-core mass fractions of 0, 0.05, 0.2, 0.5 and 0.8 the test compares the outer-core mass fraction $c_i$ of each element with the closed form $c_i = c_{i,0} (M_\text{c}/M_\text{oc})^{1-D}$. It also checks the element mass. The outer core holds $c_i M_\text{oc}$, and the inner core the integral of $D\,c_i\,dM$ over the frozen mass, which the test takes from the code's composition with adaptive quadrature (`scipy.integrate.quad`, relative accuracy $10^{-13}$). Their sum must be the bulk mass $c_{i,0} M_\text{c}$.

**How we know the right answer.** It follows from mass balance alone: the outer core loses $D\,c_i\,dM_\text{ic}$ of element $i$ to a layer of solid of mass $dM_\text{ic}$, so $M_\text{oc}\,dc_i = (1 - D)\,c_i\,dM_\text{ic}$. For $D = 0$ this is Nimmo (2015a)[^cite-nimmo2015a] Eq. 50, p. 39.

**Why it matters.** The outer-core composition sets the melting point at the inner-core boundary and the gravitational energy of the light material.

![Outer-core S over bulk S against the inner-core mass fraction for 5 partition coefficients, and the largest miss of the S mass](../assets/validation/core_alloy_enrichment_composition.svg#only-light){ width="80%" }
![Outer-core S over bulk S against the inner-core mass fraction for 5 partition coefficients, and the largest miss of the S mass](../assets/validation/core_alloy_enrichment_composition_dark.svg#only-dark){ width="80%" }

**How to read the plot.** In the upper panel the x axis is the inner-core mass over the core mass. The y axis is the S fraction of the outer core over the bulk S fraction. Lines are the code, points the closed form, one colour per $D$. The dotted line is the Fe-S eutectic composition at the CMB pressure over the bulk S; above it the liquidus holds at its eutectic value. The lower panel shows, for each $D$, the largest relative miss of the S mass over the 19 points of the upper panel, against the tolerance. Misses below $10^{-14}$ are drawn at that floor; the largest is $5.2 \times 10^{-16}$, and with $D = 1$ the miss is $1.7 \times 10^{-16}$.

??? info "Test details"
    - Reference: the closed form of the element mass balance, Nimmo (2015a) Eq. 50, p. 39; the bulk element mass, against the outer core plus an adaptive integral (`scipy.integrate.quad`) of $D\,c_i\,dM$ over the inner core.
    - Tolerance: $10^{-12}$ relative on $c_i$ and on the element mass.
    - Test id: `tests/test_core_alloy_enrichment.py::test_the_outer_core_follows_the_closed_form_and_keeps_each_element_mass`
    - Command: `pytest tests/test_core_alloy_enrichment.py` (add `--validation-plots` to write the plot pairs)

### The released gravitational energy matches an independent integral

**Why this check exists.** A gravitational capacity that uses the bulk composition, or a wrong boundary radius for a given temperature, changes the released energy, and the 2 integrals below then differ.

**What it tests.** A uniform core of density 11000 kg m$^{-3}$ and expansivity $5 \times 10^{-6}$ K$^{-1}$ has gravity, pressure and adiabat in closed form. It holds 1 wt% H ($D = 0.7$, $\beta = 1$) and 1 wt% N ($D = 0$, $\beta = 0.5$). The test integrates the code's gravitational capacity $C_g$ over the CMB temperature from the onset, with 96 Gauss-Legendre nodes in $u = \sqrt{T_\text{onset} - T}$. The reference integrates the same law over the inner-core radius with adaptive QUADPACK quadrature (`scipy.integrate.quad`, relative accuracy $10^{-13}$), without the code's quadrature or its boundary sensitivity. The test compares the 2 energies at outer-core mass fractions of 0.99, 0.9, 0.7 and 0.5.

**How we know the right answer.** The law is that of Nimmo (2015a) Eq. 63, p. 40, with $\alpha_c c$ replaced by $\sum_i \beta_i (1 - D_i)\, c_i$. Integrated over the radius it needs no temperature at all, so a fault in the code's boundary radius as a function of temperature, or in the composition it uses, changes only one side. The reference codes the law separately. The check therefore covers the code's form of the law, its mapping from temperature to radius and its boundary sensitivity; it does not test the law against another source.

**Why it matters.** The gravitational energy is part of the heat that the core gives to the mantle while the inner core grows, and it powers the dynamo.

H and N do not change the melting point, so the liquidus of this core is that of pure iron and has a smooth slope. With O, the Fe-O tables put steps into the slope of the liquidus at their nodes (see the [case on cuts at table nodes](#the-heat-change-is-cut-at-table-nodes-and-at-the-eutectic)), and the comparison would measure the integration rule across those steps, not the law.

![Gravitational capacity against the CMB temperature with the enriched and the bulk outer core, and the relative difference of the code and reference energies](../assets/validation/core_alloy_enrichment_qg.svg#only-light){ width="80%" }
![Gravitational capacity against the CMB temperature with the enriched and the bulk outer core, and the relative difference of the code and reference energies](../assets/validation/core_alloy_enrichment_qg_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the CMB temperature in K; the onset is at the right end. The upper panel shows $C_g$ in J/K for the enriched outer core (solid) and, for context, for the bulk composition (dashed). The lower panel shows the relative difference of the code and the reference energy at the 4 tested rows, against the tolerance. Differences below $10^{-12}$ are drawn at that floor; the largest is $1.3 \times 10^{-14}$.

??? info "Test details"
    - Reference: adaptive integral (`scipy.integrate.quad`) of Nimmo (2015a) Eq. 63, p. 40, over the inner-core radius, relative accuracy $10^{-13}$.
    - Tolerance: $10^{-8}$ relative.
    - Test id: `tests/test_core_alloy_enrichment.py::test_the_released_gravitational_energy_matches_an_independent_quadrature`
    - Command: `pytest tests/test_core_alloy_enrichment.py` (add `--validation-plots` to write the plot pairs)

### The boundary sensitivity includes the composition term

**Why this check exists.** A rate of inner-core growth without the composition term changes how fast the inner core grows, and the rule below then differs from the centred difference. With the composition held fixed in the slope of the liquidus, the rule differs from the difference by 8.9 % at 0.5 K and 29 % at 10 K below the onset.

**What it tests.** The Gaussian core holds the alloy of the [ledger case](#the-core-heat-closes-call-by-call): 1 wt% O ($D = 0$), 4 wt% Si ($D = 1$) and 0.2 wt% H ($D = 0.7$). The inner-core radius $r_\text{icb}$ comes from a root search, and its derivative $dr_\text{icb}/dT$ from the implicit-function rule applied to the superheat, which includes the composition. At 0.5, 3 and 10 K below the onset, in states that grow from the centre and that the guard accepts, the test compares that derivative with a centred difference of the root, with a step of $10^{-4}$ K. The budget with the bulk composition puts the boundary at another radius at these temperatures.

**How we know the right answer.** The centred difference uses only the root itself, not the rule. Its own error is of second order in its step: at 0.5 K below the onset, where the curvature of the root is largest, it is $5 \times 10^{-9}$ with the step of $10^{-4}$ K and $5.4 \times 10^{-7}$ with $10^{-3}$ K. The root itself has a round-off noise of about $10^{-7}$ m, which moves the difference by about $4 \times 10^{-9}$ to $9 \times 10^{-9}$ at the step of $10^{-4}$ K; at 3 K below the onset the rule and the difference differ by $7 \times 10^{-9}$ for this reason.

**Why it matters.** $dr_\text{icb}/dT$ scales the latent and gravitational heat of every step of the core.

![Rate of inner-core growth against the temperature below the onset, and the relative difference of the implicit-function rule and the centred difference](../assets/validation/core_alloy_enrichment_jvp.svg#only-light){ width="80%" }
![Rate of inner-core growth against the temperature below the onset, and the relative difference of the implicit-function rule and the centred difference](../assets/validation/core_alloy_enrichment_jvp_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The x axis is the onset minus the CMB temperature in K, on a log scale. The upper panel shows $-dr_\text{icb}/dT$ in km/K from the rule (line) and the centred difference (points). Its small slope breaks are the table nodes of the liquidus. The lower panel shows the relative difference at the 3 tested points against the tolerance; differences below $10^{-7}$ are drawn at that floor. The 3 differences, $2 \times 10^{-10}$ to $7 \times 10^{-9}$, lie below it, and the test holds them there.

??? info "Test details"
    - Reference: centred difference of the boundary root, step $10^{-4}$ K.
    - Tolerance: $10^{-6}$ relative.
    - Test id: `tests/test_core_alloy_enrichment.py::test_the_boundary_sensitivity_carries_the_composition_term`
    - Command: `pytest tests/test_core_alloy_enrichment.py` (add `--validation-plots` to write the plot pairs)

### The heat change is cut at table nodes and at the eutectic

**Why this check exists.** The core heat integral is cut at each temperature where $\tilde C$ steps. If a cut were missing, the heat booked across the step would be wrong. With the cuts removed, the miss is $7.0 \times 10^{-7}$ to $4.2 \times 10^{-6}$ at the table nodes below, against a tolerance of $10^{-12}$. Without the cut at the eutectic, it is $1.1 \times 10^{17}$ to $2.7 \times 10^{22}$ J for the enriched S alloy below, against bounds of $2.9 \times 10^{16}$ to $2.6 \times 10^{17}$ J, and $2.8 \times 10^{17}$ to $6.9 \times 10^{22}$ J for the O alloy of fixed composition, against bounds of $2.7 \times 10^{16}$ to $3.3 \times 10^{17}$ J.

**What it tests.** The Gaussian core has these steps:

- A table node. The Fe-O tables are linear between nodes 5 GPa apart, so the slope of the liquidus steps at each node, and with it $\tilde C$. The test uses the alloy of the [ledger case below](#the-core-heat-closes-call-by-call) (1 wt% O, 4 wt% Si, 0.2 wt% H), enriched and with all $D = 1$. For each it takes the first node that the boundary pressure reaches more than 55 K below the onset: 295 GPa enriched and 285 GPa with all $D = 1$. Over spans of 0.2 and 1 K centred on the node, the heat change must equal the sum of its 2 sides, cut at the node. The S and C composition tables are also linear between nodes, below their end join. A second test crosses 185 GPa with 2 wt% S ($D = 0.8$) and 205 GPa with 1 wt% C ($D = 0.8$), where $\tilde C$ changes by 2.2 % and 5.7 %; each span must hold 1 cut.
- The eutectic. An alloy of 3 wt% S with $D = 0$ enriches its outer core until the liquid reaches the Fe-S eutectic. On the same core with a thermal expansivity $\alpha = 10^{-7}$ K$^{-1}$ it does so 1778.6 K below the onset at 196.7 GPa, while the core grows from the centre. This $\alpha$ is a test value, 135 times below the default of $1.35 \times 10^{-5}$ K$^{-1}$, chosen so that the core grows from the centre. At the default this alloy crystallizes as snow where its outer core reaches the eutectic, a state the code refuses. Past the crossing the liquidus holds at its eutectic value, and $\tilde C$ is 41 % larger below the crossing than above it. The code must put a cut within $10^{-9}$ K of the crossing. Over spans of 0.002, 0.2 and 1 K centred on the crossing, the heat change must equal the sum of its 2 sides. The miss is $6.8 \times 10^{15}$ J at each span, against bounds of $2.9 \times 10^{16}$ to $2.6 \times 10^{17}$ J, and the cut lies $9.1 \times 10^{-12}$ K from the crossing.
- The eutectic without enrichment. An alloy of 14 wt% O with all $D = 1$ keeps its bulk composition, but the eutectic fraction of O rises with pressure. On the same core with $\alpha = 10^{-7}$ the liquid at the boundary reaches the Fe-O eutectic 618.6 K below the onset at 237.9 GPa, while the core grows from the centre, and $\tilde C$ is 25 % larger below the crossing than above it. The same checks apply: the miss is $1.3 \times 10^{14}$ J at each span, and the cut lies $4.5 \times 10^{-13}$ K from the crossing. With the default $\alpha = 1.35 \times 10^{-5}$ this alloy does not grow from the centre: at 199 of 200 temperatures between its onset and its freeze-out it crystallizes from the top down or as snow and is refused. A scan of 15 alloys of fixed composition at the default $\alpha$ found no crossing that the inner-core boundary reaches between the onset and the freeze-out temperature: 2, 4, 6, 8, 10 and 12 wt% O; 4, 8, 12 and 16 wt% S; 1, 2 and 4 wt% C; 5 wt% S with 5 wt% O; and 2 wt% S with 8 wt% O. 2 of them, 8 wt% S and 5 wt% S with 5 wt% O, reach the eutectic at radii of 3098 and 3131 km, which the boundary does not reach in that range.

**How we know the right answer.** The heat change is an integral of the capacity, so it is the sum of its parts on each side of any point. The test finds the node and the eutectic crossing with its own root searches, on the boundary pressure and on the eutectic status of the outer core, without the code's list of cuts.

**Why it matters.** The quadrature of the heat change assumes a smooth capacity between 2 cuts. Every call that crosses a node or the eutectic books its heat with this rule.

![Boundary capacity across a liquidus table node for the enriched alloy and the alloy with all D = 1, and the miss of the whole heat change against the sum of its 2 sides](../assets/validation/core_alloy_node_step.svg#only-light){ width="80%" }
![Boundary capacity across a liquidus table node for the enriched alloy and the alloy with all D = 1, and the miss of the whole heat change against the sum of its 2 sides](../assets/validation/core_alloy_node_step_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The plot shows the 2 table nodes. In the upper panel the x axis is the CMB temperature minus the temperature where the boundary pressure equals the node, over 0.2 K. The y axis is the change of $\tilde C$ from its value just above the node: it falls by 0.345 % at 295 GPa and by 0.393 % at 285 GPa. The lower panel shows, for the 2 spans, the relative miss of the whole heat change against the sum of its 2 sides. Misses below $3 \times 10^{-13}$ are drawn at that floor; the largest is $1.5 \times 10^{-16}$. The eutectic case has no plot: its result is the miss at 3 spans, given above.

**Known limit.** Past the eutectic the code does not model eutectic crystallization. The outer-core composition and the gravitational energy keep the enrichment law, and the liquidus holds at its eutectic value ([eutectic limit](../Explanations/core_bc.md#partition-coefficients-and-limits-of-the-enrichment)). On the cores of these cases this has 2 consequences, and the snow regime adds a third limit:

- *An S crossing at the inner-core boundary stops a call that cools from above.* For S alone (0.5 to 2 wt% with $D$ from 0 to 0.9, and 3 wt% with $D = 0$), on the 2 cores of the ledger case, every state 0.5 K above the crossing is snow or fully frozen and refused. A call that starts past the crossing is accepted and runs with the eutectic hold. A test checks the refusal for 1 wt% S with $D = 0.3$: 0.5 K above its crossing, 1612.7 K below the onset, the state is snow and refused; 0.5 K below it, the core grows from the centre and the state is accepted. Alloys with 2 or more of S, C and O were not probed for this crossing.
- *An O-enriched outer core passes its eutectic first at the CMB.* The eutectic fraction of O rises with pressure. On the Gaussian core, with 1, 2, 3 and 5 wt% O ($D = 0$), 0.5 wt% O ($D = 0.5$) and the O-Si-H alloy, the liquid at the inner-core boundary does not reach the eutectic above the freeze-out temperature, but the liquid near the CMB does: for the last 58.1 K above the freeze-out temperature with 5 wt% O ($D = 0$), and for the last 16.2 K with the O-Si-H alloy. $\tilde C$ has no step there: with 5 wt% O it changes by $5.5 \times 10^{-10}$ over $10^{-6}$ K on each side, as it does 3 K higher, and the heat change needs no cut. These states are accepted with the eutectic hold; the code does not model the crystallization of the O-rich liquid near the CMB. `core_past_eutectic` reads the largest excess over the eutectic between the boundary and the CMB, so it marks them.
- *Snow bands inside the range of growth.* On the Gaussian core, 0.5 wt% C with $D = 0.33$ is snow from the onset to 14.0 K below it, from 58.1 to 61.7 K below it, where the boundary pressure falls from 259.7 to 256.4 GPa between 2 table nodes, from 63.1 to 63.7 K below it, around the 255 GPa node, and from 1362.1 to 1391.0 K below it, which is 30.8 to 1.8 K above its freeze-out at 1392.8 K below the onset. 2 wt% S ($D = 0.8$) with 1 wt% O ($D = 0$) is snow down to 222 K below the onset and has 4 more bands of about 1 to 8 K between 227 and 349 K below it; from 350 K below the onset to its freeze-out, 689 K below it, it is snow again. The edges come from scans from the onset to the freeze-out, in steps of 0.01 K for the C alloy; no test holds them. A run that cools into a band is refused there. The cause of the band between the nodes is not known, and other alloys were not mapped.

??? info "Test details"
    - Reference: the sum of the 2 sides of the heat change, cut at the node or the eutectic crossing found by an independent root search.
    - Tolerance: $10^{-12}$ relative at the nodes. At the eutectic, $10^{-10}$ relative, plus the heat of 4 float spacings of the crossing temperature, by which the 2 parts round, and of the capacity step over $3 \times 10^{-11}$ K; the cut must lie within $10^{-9}$ K of the crossing.
    - Test id: `tests/test_core_alloy_enrichment.py::test_the_heat_change_across_a_table_node_equals_the_sum_of_its_two_sides`, `::test_a_heat_change_across_an_s_or_c_table_node_is_split_there`, `::test_the_eutectic_crossing_at_the_boundary_is_a_kink`, `::test_the_alloy_grows_from_the_centre_at_its_eutectic_crossing`, `::test_a_heat_change_across_the_eutectic_crossing_is_split_there`; the refusal: `::test_the_state_before_an_eutectic_crossing_is_refused_as_snow`; the crossing at the CMB: `::test_an_outer_core_past_its_eutectic_at_the_cmb_is_flagged`, `::test_the_cmb_eutectic_crossing_leaves_the_effective_capacity_smooth`
    - Command: `pytest tests/test_core_alloy_enrichment.py` (add `--validation-plots` to write the plot pair)

### The core heat closes call by call

**Why this check exists.** A leak in the ledger, heat that the core loses without a flux to carry it, makes the residual of a call larger than its bound.

**What it tests.** The core of the solver tests of the [core ledger closure](#core-ledger-closure) holds 1 wt% O, 4 wt% Si and 0.2 wt% H, with $D$ of 0 for O, 0.7 for H and 1 for Si. The expansivities $\beta$ are test values, the entries of the linear density law of Zalmoxis (`LINEAR_BETA` in `zalmoxis/eos/core_alloy.py`): 0.809 for O, 0.733 for Si and 7.18 for H. The inner core starts at 4671.9 K. The mantle starts 300 K below the onset, below the temperature of the test mantle at its solidus at the CMB, 4571.4 K. Each call lasts $10^5$ years and cools the core by 0.0016 to 0.008 K. Each call runs at the default tolerances and at tolerances 1000 times smaller, and the test compares the core heat change with the heat through the CMB. The same enriched alloy also runs on the tabulated core of the [core ledger of each solver call](core_tabulated.md#the-core-ledger-of-each-solver-call): the Gaussian Earth structure on 201 nodes read as a core table, with the PALEOS liquid isentrope (onset 4197.9 K), where a call cools the core by 0.0004 to 0.003 K.

??? note "Why the test alloy has no S and no C"
    On the core of the solver tests, 2 wt% S at $D = 1$ is snow from 0.01 to 1 K below the onset and fully frozen 2 K below it. With $D_S = 0.8$ it is snow from 0.01 to 2 K below the onset and grows from the centre 5 K below it. The guard refuses snow, so neither alloy can make a call across the onset. 0.5 wt% C with $D_C = 0.33$ is snow from 0.01 to 20 K below the onset on this core and from 0.01 to 50 K on the tabulated core.

| Call | Rule tested | Residual over the CMB heat |
|---|---|---|
| Crosses the onset, enriched | below $10^{-5}$; falls at least 5 times | $-6.7 \times 10^{-8}$, then $-3.2 \times 10^{-9}$ |
| Crosses the 300 GPa node, enriched | below $10^{-5}$; falls at least 2 times | $5.3 \times 10^{-7}$, then $1.6 \times 10^{-7}$ |
| Crosses the 285 GPa node, all $D = 1$ | below $10^{-5}$; falls at least 2 times | $1.2 \times 10^{-6}$, then $-4.7 \times 10^{-7}$ |
| No node crossed, enriched | below $2 \times 10^{-6}$; falls at least 20 times or to below the round-off floor | $-4.9 \times 10^{-9}$, then $-2.2 \times 10^{-10}$ |
| No node crossed, all $D = 1$ | below $2 \times 10^{-6}$; falls at least 20 times or to below the round-off floor | $-4.8 \times 10^{-9}$, then $-1.9 \times 10^{-10}$ |
| Tabulated core: crosses the onset | below $10^{-6}$ at both tolerances | $2.3 \times 10^{-8}$, then $1.2 \times 10^{-8}$ |
| Tabulated core: crosses the 270 GPa node | below $10^{-5}$; falls at least 5 times | $-1.9 \times 10^{-6}$, then $1.8 \times 10^{-7}$ |
| Tabulated core: no node crossed | below $2 \times 10^{-6}$; falls at least 20 times or to below the round-off floor | $-3.8 \times 10^{-9}$, then $-1.2 \times 10^{-10}$ |

A slow test runs the 2 node calls of the solver core also at tolerances $10^4$ times smaller. There the residual must fall at least 20 times from its value at the default tolerances: it falls 120 times enriched (to $4.5 \times 10^{-9}$) and 1150 times with all $D = 1$ (to $-1.0 \times 10^{-9}$) from the start without a perturbation; the box below gives the range over 5 starts. The residuals depend on the CPU and the SUNDIALS build; the values above come from an Apple M1 Ultra with SUNDIALS 7.7.0.

**How we know the right answer.** Energy conservation: over a call, the heat the core loses equals the heat that crosses the CMB. The calls without a node follow the size rule of the [core ledger closure](#core-ledger-closure). The calls across the onset or a table node have their own rows in the table, set from measured runs (box below), because $\tilde C$ steps there.

**Why it matters.** A leak in the ledger would let the core gain or lose heat that no flux carries.

**Known limit.** $\tilde C$ steps where the boundary pressure crosses a table node: on the core of the solver tests by 0.16 % for the enriched alloy at 300 GPa and by 0.42 % with all $D = 1$ at 285 GPa, and on the tabulated core by 0.44 % at 270 GPa. The core heat integral is cut at these steps ([previous case](#the-heat-change-is-cut-at-table-nodes-and-at-the-eutectic)), so the booked heat is exact. CVODE, however, integrates the core temperature over the step without a stop there. A call that crosses a node keeps a residual near $10^{-6}$ of its CMB heat that falls less with the tolerance than in other calls. On the core of the solver tests the boundary of the enriched core crosses 34 nodes, from 325 to 160 GPa. The 3 node calls of the table stay below $10^{-5}$ of their CMB heat; the other node crossings were not run. If every node call stays below this, the cumulative residual of a cooling core stays below $10^{-5}$, inside the bound of $10^{-4}$ over a run.

In the calls without a node, the residual at the smaller tolerances, $1.2 \times 10^{-10}$ to $2.2 \times 10^{-10}$, is below the round-off floor: 1 float spacing of the core temperature over the change of the call, about $4.9 \times 10^{-10}$ enriched, $5.6 \times 10^{-10}$ with all $D = 1$ and $2.6 \times 10^{-9}$ on the tabulated core. The test computes this floor for each call. The fall of these calls is limited by round-off: 22.5 to 32.5 times. A canary checks that a residual 10 times the floor does not pass on the floor alone.

??? note "How the rows of the table were set"
    Each call was run from 5 starts, 0 to 4 float spacings apart, at the tolerance scales 1 and $10^{-3}$, and each node call also at $10^{-4}$.

    - Onset, solver core: the residual falls 9.7 to 89 times, so the row asks for 5 times.
    - Onset, tabulated core: the residual is $2.32 \times 10^{-8}$ to $2.35 \times 10^{-8}$ at the default tolerances, and $1.2 \times 10^{-9}$ to $3.9 \times 10^{-8}$ at $10^{-3}$, with both signs. It falls 0.61 to 18.7 times, so the fall is not measurable, and the row asks that the residual stays below $10^{-6}$ at both tolerances.
    - Nodes, solver core: the residual at the default tolerances moves by less than 0.01 % between the starts. It falls 3.36 to 3.37 times at $10^{-3}$ for the enriched alloy and 2.49 times with all $D = 1$, so these rows ask for 2 times. At $10^{-4}$ it falls 91 to 156 times and 48 to 1150 times from the default, so the slow test asks for 20 times. The cause of the small fall at $10^{-3}$ was not tested.
    - Node, tabulated core: the residual falls 10.3 to 10.8 times at $10^{-3}$, so the row asks for 5 times. At $10^{-4}$ it stops: $-1.8 \times 10^{-7}$ to $1.3 \times 10^{-7}$, with both signs.

??? info "Test details"
    - Reference: energy conservation of the core over each call; the rule of the [core ledger closure](#core-ledger-closure), with the rows above for the alloy.
    - Tolerance: the rows of the table; the slow test, a fall of 20 times at tolerances $10^4$ times smaller.
    - Test id: `tests/test_core_alloy_ledger.py`; the slow test: `tests/test_core_alloy_ledger_slow.py::test_a_call_across_a_node_converges_at_tighter_tolerances`
    - Command: `pytest tests/test_core_alloy_ledger.py tests/test_core_alloy_ledger_slow.py` (8 tests of `tests/test_core_alloy_ledger.py` and the 2 tests of the slow file run 2 solver calls each, and 2 more tests of the first file run no solve; times per test are in [testing](../Explanations/testing.md#parallelization); add `-n 3` to run them in parallel)

### Other checks

These checks are refusals and exact identities of the code, so they have no plot.

| Check | Result | Test id |
|---|---|---|
| An enriched core at or below its freeze-out temperature still holds liquid, whose latent heat the budget does not book. | Refused at the freeze-out temperature and 0.001 K below it, accepted 0.001 K above it; the same alloy without enrichment is accepted at its freeze-out. On the Gaussian core the O-Si-H alloy holds 0.0795 of the core mass liquid there; on the core of the solver tests, 0.079, 1389.6 K below the onset. | `tests/test_core_alloy_enrichment.py::test_an_enriched_core_at_its_freeze_out_is_refused_with_liquid_left`, `tests/test_core_alloy_ledger.py::test_an_enriched_core_at_its_freeze_out_with_liquid_left_is_refused` |
| The density factor $1 - \sum_i \beta_i c_i$ stays above 0.8, also for an alloy without enrichment. | 5 wt% H with $\beta_H = 7.18$ is refused above the onset, and the message names the H term, 0.359; 1 wt% H is accepted. | `tests/test_core_alloy_enrichment.py::test_the_density_bound_of_an_unenriched_alloy_names_its_terms` |
| The depression keys of the iron curve do not act with an alloy. | `light_element_fraction` or `depression` off 0 with `"alloy"` is refused; `t_m0` to `t_m2`, which a config surface always carries, are accepted and not used. | `tests/test_core_alloy_enrichment.py::test_the_iron_depression_keys_are_refused_with_an_alloy` |
| $D$ and $\beta$ act through the mass fraction of their element. | With `w_S` unset, `D_S` and `beta_S` leave the onset and $\tilde C$ unchanged. | `tests/test_core_alloy_enrichment.py::test_a_coefficient_of_an_element_the_alloy_lacks_changes_nothing` |
| The budget cuts the heat change at every node of the linear tables. | The node list holds the Fe-O nodes, the S and C nodes up to their end join, and the ends of each data range. | `tests/test_core_alloy_enrichment.py::test_the_node_pressures_hold_the_table_nodes_and_range_ends_of_each_element` |

[^cite-anzellini2013]: Anzellini, S., Dewaele, A., Mezouar, M. et al., *[Melting of Iron at Earth's Inner Core Boundary Based on Fast X-ray Diffraction](https://doi.org/10.1126/science.1233514)*, Science, 340, 464-466, 2013. [SciX](https://scixplorer.org/abs/2013Sci...340..464A/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-christensen2009]: Christensen, U.R., Holzwarth, V. & Reiners, A., *[Energy flux determines magnetic field strength of planets and stars](https://doi.org/10.1038/nature07626)*, Nature, 457, 167-169, 2009. [SciX](https://scixplorer.org/abs/2009Natur.457..167C/abstract).
[^cite-foley2016]: Foley, B.J. & Driscoll, P.E., *[Whole planet coupling between climate, mantle, and core: Implications for rocky planet evolution](https://doi.org/10.1002/2015gc006210)*, Geochemistry, Geophysics, Geosystems, 17, 1885-1914, 2016. [SciX](https://scixplorer.org/abs/2016GGG....17.1885F/abstract).
[^cite-greenwood2021]: Greenwood, S., Davies, C.J. & Mound, J.E., *[On the evolution of thermally stratified layers at the top of Earth's core](https://doi.org/10.1016/j.pepi.2021.106763)*, Physics of the Earth and Planetary Interiors, 318, 106763, 2021. [SciX](https://scixplorer.org/abs/2021PEPI..31806763G/abstract).
[^cite-labrosse2001]: Labrosse, S., Poirier, J.-P. & Le Mouël, J.-L., *[The age of the inner core](https://doi.org/10.1016/s0012-821x(01)00387-9)*, Earth and Planetary Science Letters, 190, 111-123, 2001. [SciX](https://scixplorer.org/abs/2001E%26PSL.190..111L/abstract).
[^cite-nimmo2015a]: Nimmo, F., *[Energetics of the Core](https://doi.org/10.1016/b978-0-444-53802-4.00139-1)*, in Schubert, G. (ed.), Treatise on Geophysics, 2nd edition, Elsevier, 8, ch. 8.02, 27-55, 2015.
[^cite-nimmo2015b]: Nimmo, F., *[Thermal and Compositional Evolution of the Core](https://doi.org/10.1016/b978-0-444-53802-4.00160-3)*, in Schubert, G. (ed.), Treatise on Geophysics, 2nd edition, Elsevier, 9, ch. 9.08, 201-219, 2015.
[^cite-thiriet2019]: M. Thiriet, D. Breuer, C. Michaut, A.-C. Plesa, *[Scaling laws of convection for cooling planets in a stagnant lid regime](https://doi.org/10.1016/j.pepi.2018.11.003)*, Physics of the Earth and Planetary Interiors, 286, 138-153, 2019. [SciX](https://scixplorer.org/abs/2019PEPI..286..138T/abstract).
[^cite-wolf2018]: Wolf, A.S. & Bower, D.J., *[An equation of state for high pressure-temperature liquids (RTpress) with application to MgSiO$_3$ melt](https://doi.org/10.1016/j.pepi.2018.02.004)*, Physics of the Earth and Planetary Interiors, 278, 59-74, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..278...59W/abstract).
