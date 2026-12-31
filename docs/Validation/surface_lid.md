# Surface lid

## What this page checks

This page checks the sub-grid surface lid, `subgrid_lid = true`. The lid is a conductive crust that starts thinner than the top cell of the mesh. Aragog carries it as 2 extra states, its thickness and its energy per area. We run it where the right answer is known from a textbook solution, a much finer mesh or a separate model of the crust, and check that the lid gives that answer. If the lid were wrong, the crust would grow at the wrong rate and the planet would lose the wrong amount of heat. Each case below says why the check exists, what it tests, how we know the right answer and why it matters, then shows a plot and the test details.

??? info "Which functions and material properties the cases use"
    - The first three cases drive the lid functions of `aragog.surface_lid` through time, outside the solver. The growth law, the profile family and the rates are the ones the solver calls. Their material properties are constant: thermal conductivity $k$ = 4 W/m/K, density $\rho$ = 3000 kg/m³ and heat capacity $c_p$ = 1200 J/kg/K, so the thermal diffusivity is $\kappa = k / (\rho c_p)$ = 1.11 × 10⁻⁶ m²/s. The base of the lid is at $T_b$ = 1400 K.
    - The two cases that hold the surface at a fixed temperature use `fixed_surface_state`, which the solver calls under outer boundary 5, and the constant heat capacity of `LidEnthalpy.linear`, which it calls on a constant-property column.
    - On the grey-body surface with the tables the solver uses `surface_state` and `LidEnthalpy.table`; the steady-crust case exercises the first, and the fine-mesh cases exercise both in the solver.
    - The coupling of the lid to the mesh is checked by the fine-mesh cases, by the cases with `lid_mush_base` from [a crust that grows past the top cell](#a-crust-that-grows-past-the-top-cell) on, and by the solver tests listed at the end. They use the entropy tables.
    - Two cases check the surface of the lid under an atmosphere, the Robin surface and the onset weight, on the NumPy and JAX functions, each with its own properties.
    - The case on the [heat of the rising melt](#the-heat-of-the-melt-that-rises-to-the-lid) evaluates the rates of the solver once for each melt fraction, without a step in time. Its column is 25 km thick and uses entropy tables of MgSiO3.

## A crust growing over melt

**Why this check exists.** The temperature profile across the lid sets how much heat the lid conducts away from its base, and so how fast new crust forms. The simplest choice, a straight-line profile, grows the crust 1.6, 14 and 37 % too fast at the three Stefan numbers below, and the test sees it.

**What it tests.** A lid lies over melt at its melting temperature $T_b$. The melt delivers no heat to the base of the lid, and the surface is held at $T_s$ = 300 K. The Stefan number $\mathrm{St} = c_p (T_b - T_s) / L$ compares the heat to cool the crust with $L$, the latent heat released when 1 kg of melt freezes; the test uses St = 0.1, 1 and 3.381. The lid starts at 10⁶ s on the textbook profile, and the test checks its thickness $\delta$ at 10⁸, 10¹⁰ and 10¹² s. A second lid starts at 1 m with a straight-line profile and must approach the same law.

**How we know the right answer.** This is the Stefan problem of a solidifying lava layer: the crust thickness is $\delta = 2 \lambda \sqrt{\kappa t}$, with $\lambda$ the root of $\lambda\, e^{\lambda^2} \operatorname{erf}\lambda = \mathrm{St} / \sqrt{\pi}$ (Turcotte and Schubert (2014)[^cite-turcotte2014] section 4.18, Eqs. 4.136 and 4.141, pp. 197-198). The roots are $\lambda$ = 0.220, 0.620 and 0.948. The lid uses the same family of profiles as this solution. It should hold the growth law to round-off.

**Why it matters.** When the surface of a magma ocean starts to freeze, the crust thickness sets how much heat the planet loses, and so how fast the interior cools.

![Crust thickness divided by the square root of kappa t against time for three Stefan numbers, with the Neumann values as horizontal lines](../assets/validation/surface_lid_v1_neumann_growth.svg#only-light){ width="70%" }
![Crust thickness divided by the square root of kappa t against time for three Stefan numbers, with the Neumann values as horizontal lines](../assets/validation/surface_lid_v1_neumann_growth_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The vertical axis is the crust thickness divided by $\sqrt{\kappa t}$, which is constant, $2\lambda$, on the textbook solution. The horizontal lines are $2\lambda$ for each Stefan number, and the dots are the lid at the three test times. The dots lie on the lines. The dashed curves are the lids that start at 1 m: they start too thick for their age and reach the lines within a few years.

??? info "Test details"
    - Reference: Turcotte and Schubert (2014)[^cite-turcotte2014] section 4.18, Eqs. 4.136 and 4.141 (pp. 197-198).
    - Tolerance: relative 10⁻² at each test time (measured: 2.5 × 10⁻¹²); the test also checks 10⁻⁸. The lid that starts at 1 m is within 10⁻² after 7.6, 1.4 and 0.47 years at St = 0.1, 1 and 3.381.
    - Discrimination: the straight-line growth law $\delta = \sqrt{2\, \mathrm{St}\, \kappa t}$ misses the reference by 1.6, 14 and 37 %.
    - Test id: `tests/test_surface_lid_neumann.py::test_v1_crust_growth_follows_neumann`
    - Command: `pytest tests/test_surface_lid_neumann.py` (add `--validation-plots` to write the plot pair)

## A cooling solid without latent heat

**Why this check exists.** Without latent heat, the lid must behave as a solid that cools from its surface. A wrong surface slope of the profile gives the wrong heat flux. A flux twice the right one lies far outside the tolerance.

**What it tests.** The same lid, with the latent heat at the small floor the solver keeps (10³ J/kg), so the Stefan number is 1320. The surface is held at 300 K, the base at 1400 K. The test compares the heat flux through the surface with the textbook flux from 0.095 to 31,700 years.

**How we know the right answer.** A half-space that starts at $T_b$, with its surface held at $T_s$, loses heat at the rate $F = k (T_b - T_s) / \sqrt{\pi \kappa t}$ (Turcotte and Schubert (2014)[^cite-turcotte2014] section 4.15, Eq. 4.116, p. 189). At this Stefan number the lid profile is the half-space profile cut at the depth $2 \lambda \sqrt{\kappa t}$ with $\lambda$ = 2.40, so the lid flux is higher by the factor $1 / \operatorname{erf}\lambda$, a relative 7.0 × 10⁻⁴.

**Why it matters.** Once a crust has frozen through, it cools as a solid; this sets the late heat loss of a planet with a stagnant lid.

![Surface heat flux of the lid divided by the half-space flux against time, inside a band of plus or minus 1 percent](../assets/validation/surface_lid_v2_half_space.svg#only-light){ width="70%" }
![Surface heat flux of the lid divided by the half-space flux against time, inside a band of plus or minus 1 percent](../assets/validation/surface_lid_v2_half_space_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The vertical axis is the surface flux of the lid divided by the half-space flux; the shaded band is the tolerance of ±1 %. The dots stay at 1.0007, the small offset that the depth of the lid explains, inside the band at all times.

??? info "Test details"
    - Reference: Turcotte and Schubert (2014)[^cite-turcotte2014] section 4.15, Eq. 4.116 (p. 189).
    - Tolerance: relative 10⁻² at 25 times from three lid-diffusion times after the start (measured: 7.0 × 10⁻⁴).
    - Discrimination: the lid flux misses twice the half-space flux by more than 40 % at every time.
    - Test id: `tests/test_surface_lid_validation.py::test_v2_half_space_cooling`
    - Command: `pytest tests/test_surface_lid_validation.py -k v2` (add `--validation-plots` to write the plot pair)

## A crust in steady state

**Why this check exists.** Under a constant heat flux from below, a crust must settle at the thickness where it conducts exactly that flux. A lid whose growth law or surface balance is wrong settles at the wrong thickness, or its profile stays curved; the test sees both.

**What it tests.** The melt below delivers a constant flux $F_b$ = 100 W/m² to the base of the lid. The surface radiates as a black body to an equilibrium temperature of 255 K, and the latent heat is 4 × 10⁵ J/kg. The lid starts 10 m thick, and the test checks it after ten relaxation times $\tau = \max(\rho L \delta_\mathrm{eq}^2 / (k \Delta T),\ \delta_\mathrm{eq}^2 / \kappa)$. Here the diffusion time $\delta_\mathrm{eq}^2 / \kappa$ sets $\tau$ = 57 years; the latent-heat time is 17 years.

**How we know the right answer.** In steady state the crust conducts the base flux with a straight-line profile, so its thickness is $\delta_\mathrm{eq} = k (T_b - T_s) / F_b$, with the surface temperature $T_s$ set by the radiation balance $\sigma (T_s^4 - T_\mathrm{eq}^4) = F_b$: $T_s$ = 278.2 K and $\delta_\mathrm{eq}$ = 44.87 m. This follows from the conservation of energy alone.

**Why it matters.** A lid on a convecting magma ocean sits close to this balance while it stays at the surface, so the crust thickness and the surface temperature of a run with the lid depend on it.

![Lid thickness and base heat flux divided by their steady values against time in units of the relaxation time](../assets/validation/surface_lid_v3_steady_crust.svg#only-light){ width="70%" }
![Lid thickness and base heat flux divided by their steady values against time in units of the relaxation time](../assets/validation/surface_lid_v3_steady_crust_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is time divided by the relaxation time. The solid line is the lid thickness and the dashed line the heat conducted into the base of the lid, both divided by their steady values. The thin lid first conducts too much heat and grows; both lines stay inside 1 % of 1 from 2.5 relaxation times on.

??? info "Test details"
    - Reference: energy balance of a steady conductive crust under a grey-body surface.
    - Tolerance: thickness and base flux to a relative 10⁻⁴ after ten relaxation times, shape parameter $|s| < 10^{-3}$ (measured: 2.1 × 10⁻⁷, 8.8 × 10⁻⁸ and 1.7 × 10⁻⁷).
    - Test id: `tests/test_surface_lid_validation.py::test_v3_quasi_steady_crust`
    - Command: `pytest tests/test_surface_lid_validation.py -k v3` (add `--validation-plots` to write the plot pair)

## A cooling solid shell on a fine mesh

**Why this check exists.** The three cases above drive the lid functions alone, outside the solver. This case runs the lid inside the solver, where the heat content of the crust comes from the equation of state, and compares it with the solver's own conduction on a mesh fine enough to resolve the crust. The test runs the lid again only when `ARAGOG_LOWT_EOS_DIR` names the extended table; without it, as on CI, it compares the stored runs, and `test_v2_lid_run_on_the_test_tables` pins the lid run on the test tables to its stored values at a relative 10⁻⁶.

**What it tests.** A solid shell 25 km thick starts at 1300 K, below the solidus (1421 K at the surface), and cools by conduction only through a black-body surface that radiates to 255 K. The solid rheology is on with the `'local'` closure and a fixed `lid_base_temperature` of 1300 K, so the lid base sits at the temperature of the top cell from the first step: the heat jump is 0 and the lid grows at the floor of 10³ J/kg (see [the Explanation](../Explanations/surface_lid.md#the-base-at-the-melt-temperature)). Without the solid rheology a start below the solidus hands over before the first step, and the lid does nothing.

One run uses 10 nodes (cells of 2.8 km) with the lid; the other uses 4000 nodes (cells of 6.25 m) without the lid. The test compares their surface fluxes at 8 times from 300 to 5000 years. The surface of the fine mesh cools below 300 K, below the floor of the SPIDER test tables (about 320 K), so both runs use the PALEOS table extended to 67 K (md5 of `temperature_solid.dat`: `18d6f9eb5ba654d58fe3fad30ce118f0`).

**How we know the right answer.** At 300 years the cooled layer is about 84 m thick, 13 cells of the fine mesh, so the fine mesh resolves the crust that the lid replaces. Runs on 500, 1000 and 4000 nodes estimate the error of the fine mesh itself: the change from 1000 to 4000 nodes is 2.09 % at 300 years and falls to 0.21 % at 5000 years.

| time (yr) | lid / 4000 nodes | estimated error of the 4000-node mesh |
|---|---|---|
| 300 | 1.0071 | 2.09 % |
| 448 | 1.0061 | 1.56 % |
| 670 | 1.0053 | 1.17 % |
| 1002 | 1.0051 | 0.82 % |
| 1497 | 1.0051 | 0.60 % |
| 2238 | 1.0051 | 0.41 % |
| 3345 | 1.0051 | 0.31 % |
| 5000 | 1.0052 | 0.21 % |

**Why it matters.** The lid exists so that a coarse mesh loses heat as a fine one would. Without the lid, the surface flux of the 10-node shell is only 8 to 62 % of that of the fine mesh at these times.

![Surface flux of the 10-node shell with the lid divided by that of the 4000-node shell, against time, with the estimated error of the fine mesh](../assets/validation/surface_lid_v2_resolved_mesh.svg#only-light){ width="70%" }
![Surface flux of the 10-node shell with the lid divided by that of the 4000-node shell, against time, with the estimated error of the fine mesh](../assets/validation/surface_lid_v2_resolved_mesh_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The dots are the surface flux of the shell with the lid divided by that of the fine mesh; the shaded band is the tolerance of ±1 %. The bars show the estimated error of the fine mesh itself: long at early times, when the cooled layer is thin, and short later. The dots sit 0.5 to 0.7 % above 1, inside the band. Until about 1500 years they also lie inside the bars; later the bars are shorter than the offset of 0.5 %, which is then the difference of the lid itself.

??? info "Test details"
    - Reference: the 4000-node solver run without the lid, stored in `tests/reference/surface_lid_v2_grid.npz` by `tests/reference/build_surface_lid_v2_grid.py`.
    - Tolerance: relative 10⁻² at each time (measured: 5.1 × 10⁻³ to 7.1 × 10⁻³).
    - Discrimination: the 10-node shell without the lid misses by more than 10 %.
    - Test id: `tests/test_surface_lid_v2_grid.py::test_v2_lid_matches_the_resolved_mesh`; on the SPIDER test tables `::test_v2_lid_run_on_the_test_tables` reruns the lid shell against a stored pin.
    - Command: `pytest tests/test_surface_lid_v2_grid.py` (set `ARAGOG_LOWT_EOS_DIR` to the extended table to repeat the lid run on it; add `--validation-plots` to write the plot pair)

## A shell freezing from the mush on a fine mesh

**Why this check exists.** Here the crust grows by freezing melt, so the lid takes up the heat the melt releases as it joins the crust, latent heat included: the Stefan jump. A wrong jump grows the crust at the wrong rate. As above, the test runs the lid again only with the extended table; on CI `test_v2_melt_lid_run_on_the_test_tables` pins the lid run on the test tables to its stored values at a relative 10⁻⁶.

**What it tests.** The shell of the case above, 25 km thick, starts in the mush: at every node the entropy lies a fifth of the way from the solidus to the liquidus. The solid rheology is off, so the base of the crust is the solidus. The shell cools by conduction only through a black-body surface that radiates to 255 K, on the same extended PALEOS table. One run uses 10 nodes with the lid; the other uses 4000 nodes (cells of 6.25 m) without the lid. The test compares the surface flux and the crust thickness at 8 times from 100 to 5000 years. For the lid the crust thickness is the thickness of the lid; for the fine mesh it is the depth where the entropy first reaches the solidus.

**How we know the right answer.** At 100 years the crust of the fine mesh is 110 m thick, 18 of its cells, and at 5000 years 774 m. A run on 1000 nodes estimates the error of the fine mesh: the change from 1000 to 4000 nodes is 4.8 % in the flux and 6.4 % in the crust at 100 years, and falls to 0.3 % at 5000 years. Two 1000-node runs whose start entropies differ by one part in 10¹² agree to 1.4 × 10⁻¹¹, so round-off does not limit the comparison.

| time (yr) | crust of the fine mesh (m) | flux, lid / 4000 nodes | crust, lid / 4000 nodes | estimated error of the fine mesh, flux | estimated error of the fine mesh, crust |
|---|---|---|---|---|---|
| 100 | 110 | 1.0100 | 0.9853 | 4.77 % | 6.43 % |
| 175 | 144 | 1.0068 | 0.9955 | 3.51 % | 3.68 % |
| 306 | 192 | 1.0041 | 0.9925 | 2.29 % | 2.17 % |
| 535 | 254 | 1.0023 | 0.9935 | 1.62 % | 0.61 % |
| 935 | 335 | 1.0009 | 0.9950 | 1.15 % | 0.99 % |
| 1635 | 443 | 1.0005 | 0.9968 | 0.71 % | 0.42 % |
| 2859 | 586 | 0.9998 | 0.9975 | 0.47 % | 0.28 % |
| 5000 | 774 | 0.9990 | 0.9989 | 0.29 % | 0.02 % |

**Why it matters.** Where a crust forms at the surface of a magma ocean, it grows this way. In a run on a coarse mesh, the crust thickness and the heat the planet loses through it depend on the Stefan jump of the lid. Without the lid, the 10-node shell misses the flux of the fine mesh by 36 % or more and makes its crust 5 to 35 times too thick.

![Surface flux and crust thickness of the 10-node shell with the lid divided by those of the 4000-node shell, against time, inside a band of plus or minus 2 percent](../assets/validation/surface_lid_v2_melt_resolved_mesh.svg#only-light){ width="70%" }
![Surface flux and crust thickness of the 10-node shell with the lid divided by those of the 4000-node shell, against time, inside a band of plus or minus 2 percent](../assets/validation/surface_lid_v2_melt_resolved_mesh_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is time in years. The circles are the surface flux and the squares the crust thickness of the 10-node shell with the lid, each divided by the value of the 4000-node shell. The shaded band is the tolerance of ±2 %. Early on the lid loses up to 1.0 % more heat and its crust is up to 1.5 % thinner; both ratios approach 1 as the crust grows. All points lie inside the band; the error of the fine mesh itself is in the table above.

??? info "Test details"
    - Reference: the 4000-node solver run without the lid, stored with a 1000-node run and its round-off member in `tests/reference/surface_lid_v2_melt.npz` by `tests/reference/build_surface_lid_v2_melt.py`.
    - Tolerance: relative 2 × 10⁻² at each time for the flux and the crust (measured: 1.0 × 10⁻² and 1.5 × 10⁻²); the round-off member within 10⁻⁵ (measured 1.4 × 10⁻¹¹).
    - Discrimination: the 10-node shell without the lid misses both quantities by more than 25 %.
    - Test id: `tests/test_surface_lid_v2_grid.py::test_v2_melt_lid_matches_the_resolved_mesh`; on the SPIDER test tables `::test_v2_melt_lid_run_on_the_test_tables` reruns the lid shell against a stored pin.
    - Command: `pytest tests/test_surface_lid_v2_grid.py -k melt` (set `ARAGOG_LOWT_EOS_DIR` to the extended table to repeat the lid run on it; add `--validation-plots` to write the plot pair)

## A molten shell freezing through on a fine mesh

**Why this check exists.** A shell that starts fully molten cools fast at its surface. On a coarse mesh the top cell freezes through within a few years, long before a resolved crust would be thick. Without the solid rheology the lid base is the solidus, so once the top cell is at the solidus no melt is left below the lid to freeze. A lid kept past that point keeps a crust the mesh no longer has: with the hand-over held off, the lid gives between 0.27 and 11 times the surface flux of the fine mesh. The test runs the 10-node shell again, with and without the lid, only with the extended table.

**What it tests.** The shell of the cases above, 25 km thick, starts molten: at every node the entropy lies 1.1 times the way from the solidus to the liquidus. It convects, the solid rheology is off, and it cools through a black-body surface that radiates to 255 K, on the extended PALEOS table. One run uses 10 nodes (top cell 2.8 km) with the lid; the reference uses 800 nodes without the lid, with a top cell of 0.125 m. The test compares their surface fluxes at 29 times from 100 to 5000 years.

The 10-node lid hands over to the mesh at 9.7 years, when its top cell cools through the solidus; from then on it equals the 10-node shell without the lid to 3.9 × 10⁻⁶. So this case checks the hand-over and the coarse mesh after it, not a lid that lives long: the first comparison comes after the hand-over, so the lid itself has no measured error before 9.7 years.

The criterion of the hand-over is tested in `tests/test_subgrid_lid_solver.py::test_lid_hands_over_where_the_top_cell_freezes`. The hand-over time also has its own check: the top cell of the stored 10-node run without the lid, which does not use the lid code, cools through the solidus 1.1 × 10⁻⁴ later on the extended table (1.2 × 10⁻⁴ on the test tables), well inside the tolerance of 5 × 10⁻⁴. The flux of this case does not see the heat content of the merge; `tests/test_subgrid_lid_solver.py::test_merge_is_energy_exact` checks that.

**How we know the right answer.** The reference mesh is refined towards the surface in radius coordinates. A run on 400 nodes with a top cell of 0.25 m agrees with it to 5.1 × 10⁻⁵ at all 29 times, which estimates the error of the reference. A run on 1000 nodes with uniform cells of 25 m is not the reference, because its value at 5000 years changes when its start entropy changes by one part in 10¹². Runs on 2000 and 4000 nodes with uniform cells did not reach their first output at 100 years.

The 10-node lid lies within 3 % of the reference at every time: 1.3 % above it at 100 years, and 1.8 % below it at 5000 years. With the solid rheology off, the floor of the eddy diffusivity sets $\kappa_h$ = 0.048 m²/s at every node of the 10-node shell at 5000 years, so the floor carries its heat flux.

**Why it matters.** A run from a molten start whose surface freezes on a coarse mesh passes through this stage. The lid must step aside once the coarse mesh can carry the cold top cell; otherwise it keeps a crust that is no longer there, and in this case the surface flux at 5000 years is 11 times that of the fine mesh.

![Surface flux of the 10-node shell with the lid divided by that of the 800-node reference against time from 100 to 5000 years, on a log time axis, with a band of 3 %](../assets/validation/surface_lid_c3_molten_resolved_mesh.svg#only-light){ width="70%" }
![Surface flux of the 10-node shell with the lid divided by that of the 800-node reference against time from 100 to 5000 years, on a log time axis, with a band of 3 %](../assets/validation/surface_lid_c3_molten_resolved_mesh_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is time in years. The dots are the surface flux of the 10-node shell with the lid divided by that of the 800-node reference. The shaded band is the tolerance of ±3 %. The dots start 1 % above the reference and fall slowly to 2 % below it; all lie inside the band. The estimated error of the reference, 5.1 × 10⁻⁵, is too small to show.

??? info "Test details"
    - Reference: the 800-node run without the lid (top cell 0.125 m) and the 400-node run (top cell 0.25 m), stored from their row files with md5 and code commit, with the 10-node runs with and without the lid and the 10-node lid with its hand-over held off, in `tests/reference/surface_lid_c3_molten.npz` by `tests/reference/build_surface_lid_c3_molten.py`.
    - Tolerance: relative 3 × 10⁻² at each time against the 800-node run (measured 1.8 × 10⁻²); the 400-node run against it within 10⁻⁴ (measured 5.1 × 10⁻⁵); the lid against the 10-node run without the lid within 10⁻⁵ (measured 3.9 × 10⁻⁶); the hand-over time within 5 × 10⁻⁴ of the crossing of the solidus without the lid (measured 1.2 × 10⁻⁴).
    - Reruns: on the test tables the flux pin holds to 3 × 10⁻⁵ and the hand-over time to 10⁻⁵. Seven starts spread that flux by 2.3 × 10⁻⁶ on Apple M1 Ultra and 2.1 × 10⁻⁶ on AMD EPYC 7763; the rest of its tolerance is room for a CPU not measured; on the extended table the rerun holds the flux to 10⁻⁵ and the hand-over time to 3 × 10⁻⁴.
    - Solver tolerance: three starts that differ by a relative 10⁻¹³ spread the hand-over time by the values below, at the default tolerance of the pins and at `rtol` = `atol` = 10⁻⁸.

        | Tables | CPU | Default | 10⁻⁸ |
        |---|---|---|---|
        | test | Apple M1 Ultra | 4.2 × 10⁻⁷ | 1.3 × 10⁻⁹ |
        | test | AMD EPYC 7763 | 2.6 × 10⁻⁷ | 7.9 × 10⁻⁹ |
        | extended | Apple M1 Ultra | 7.9 × 10⁻⁵ | 4.8 × 10⁻⁹ |
        | extended | AMD EPYC 7763 | 2.4 × 10⁻⁶ | 1.9 × 10⁻⁸ |

    - Sample: the values depend on the machine and on the size of the sample. The first two of these starts alone give 1.3 × 10⁻⁷ and 1.1 × 10⁻⁸ on the test tables at the default tolerance, on the same two machines. `tests/reference/surface_lid_c3_handover_spread.json` stores these runs, with eight starts each. They used the table mass of the cells, with which the lid hands over at 7.9 and 25.7 years, and so did the seven starts of the flux above.
    - Spread test: `::test_c3_handover_spread_at_two_solver_tolerances` prints these values. It holds bounds: 10⁻⁵ and 10⁻⁷ on the test tables, 3 × 10⁻⁴ and 10⁻⁶ on the extended table. It also holds that the default spread is above 0 and that the two tolerances differ by more than 10⁻¹⁰ in at least one of the three times; it does not hold the order of the two spreads.
    - Cause: we infer that the start shift changes the step sequence of the solver; no run shows this.
    - Discrimination: with the hand-over held off, the lid misses the reference flux by more than 50 % at some time.
    - Test id: `tests/test_surface_lid_v2_grid.py::test_c3_molten_lid_matches_the_resolved_mesh`; on the SPIDER test tables `::test_c3_molten_lid_run_on_the_test_tables` reruns the lid shell against a stored pin and checks its hand-over.
    - Command: `pytest tests/test_surface_lid_v2_grid.py -k c3` (set `ARAGOG_LOWT_EOS_DIR` to the extended table to repeat the 10-node runs with and without the lid on it; add `--validation-plots` to write the plot pair)

## A crust that grows past the top cell

**Why this check exists.** On a coarse mesh the crust of a magma ocean fills the top cell early and then grows for most of the run in the cells below. The lid must then share the crust with the mesh. A law that takes the heat of the crust from the centre of the freezing cell loses tens of percent of the surface flux each time a new cell freezes.

**What it tests.** The shell of the cases above, 25 km thick, starts molten, 1.1 times the way from the solidus to the liquidus, and convects. The solid rheology is on, with `lid_mush_base`, and the surface radiates to 255 K. The runs have 20 and 10 nodes, with cells of 1.3 and 2.8 km. The runs give 41 times from 100 to 24,000 years. The test compares the surface flux from 100 years on for 20 nodes and from 125 years on for 10 nodes. It compares the heat lost since 100 years from 500 and 625 years on.

**How we know the right answer.** Up to 5000 years the reference is an Aragog run without the lid on 400 nodes, with a top cell of 0.031 m. Later it is a separate column of mush and rock with its own time integration and its own formula for the floor weight. It carries no lid. It shares the entropy tables, the pressure and the density of the cells, `kappah_floor` and the 2 numbers of the rheological transition with Aragog, so an error in one of these would not show here. The test also holds the 2 references together: from 2500 to 5000 years they agree within 1 %. Before that the column loses more heat than Aragog, because it takes the convection from the floor alone, so the test does not use it there.

In these times the surface flux stays within 7.6 % of the reference on 20 nodes, largest at 100 years, and within 9.7 % on 10 nodes, largest near 1600 years, while the lid still grows inside the top cell. The summed heat stays within 2.7 % and 2.9 %. At 24,000 years it is 1.0 % low on 20 nodes and 0.3 % high on 10 nodes. The lid reaches its growth stop of 1055 m between 3780 and 4350 years on 20 nodes, and that of 2226 m between 12,100 and 13,900 years on 10 nodes. After that the crust is in the cells below, and the flux stays within 3.1 % and 6.7 %.

**The same step in a live run.** The runs above are stored, because they take hours. A second test runs the solver itself on 20 nodes with the test tables, from a shell with 2 % melt, without convection and under a sky of 500 K, to 20,000 years. The lid reaches its growth stop near 5900 years. The flux follows the column within 6.7 % and the summed heat within 1.6 % at 25 times from 300 years on.

**Known limits.** The first times on 10 nodes are outside the comparison, because such thick cells cool too slowly there. At 100 years the crust is 2 m thick, and the flux is 7.6 % low on 20 nodes and 10.5 % low on 10 nodes, past the limit of 10 %. The summed heat keeps this start: on 10 nodes it is 8.4 % low at 115 years, 3.3 % low at 535 years and 3.1 % low at 615 years, and inside 3 % after that. The time to reach a given crust grows with the mass of the cells, so the start times hold for the cells of this shell, 4079 kg/m³.

The stop of the growth belongs to a cell and not to the crust. On 10 nodes the lid gets thinner once before it grows on to its stop: from 1372 to 1099 m near 7000 years in the stored run, the dip of panel (a), and from 1825 to 1655 m near 14,000 years in the live run. In that time the rest of the thick top cell takes up a little heat from the cell below it. In the live run on 10 nodes, which no test holds, the surface flux stays within 9.2 % of the column, and the summed heat is 4.4 % low at 300 years and within 1 % after 3500 years.

**Why it matters.** The crust sets the heat loss of a planet from the time its surface freezes. A flux that depends on where the front lies in a cell gives a cooling history that depends on the mesh.

![Surface flux and summed heat of the shell on 20 and 10 nodes divided by the resolved values, against time from 100 to 24,000 years, with bands of 10 % and 3 %](../assets/validation/surface_lid_crust_past_the_top_cell.svg#only-light){ width="100%" }
![Surface flux and summed heat of the shell on 20 and 10 nodes divided by the resolved values, against time from 100 to 24,000 years, with bands of 10 % and 3 %](../assets/validation/surface_lid_crust_past_the_top_cell_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axis is time on a log scale. Panel (a) shows the surface flux of each run divided by the reference, panel (b) the heat lost since 100 years divided by the reference. The shaded bands are the tolerances, 10 % for the flux and 3 % for the heat, and start with the comparison on 20 nodes, at 100 and 500 years. The dotted line marks the start on 10 nodes, at 125 and 625 years. From its start on, each curve must stay inside the bands. The largest errors lie at early times, when the crust is thin against its cell. The steps after 4000 years on 20 nodes come from the front, which freezes one cell after the other.

??? info "Test details"
    - Reference: `tests/reference/surface_lid_molten_crust.npz`, written by `tests/reference/build_surface_lid_molten_crust.py`. The lid runs are stored in `tests/reference/surface_lid_permanent.npz` by `tests/reference/build_surface_lid_permanent.py`.
    - Tolerance: 10 % in the flux at each time from 100 years on for 20 nodes and from 125 years on for 10 nodes (measured at most 7.6 % and 9.7 %); 3 % in the summed heat from 500 and 625 years on (measured at most 2.7 % and 2.9 %).
    - Discrimination: a law that merges the lid into the mesh at 0.7 of the top cell gives 17.6 times the reference flux at the first output after the merge and then 71 % less than the reference.
    - Tolerance of the live run: 10 % in the flux and 2 % in the summed heat at each time.
    - Test id: `tests/test_surface_lid_permanent.py::test_the_crust_past_the_top_cell_matches_the_resolved_mesh`; the live run `::test_a_live_crust_grows_into_the_cells_below_as_the_resolved_column`
    - Command: `pytest tests/test_surface_lid_permanent.py -k past_the_top_cell` (set `ARAGOG_LOWT_EOS_DIR` to the extended table to repeat the 10-node run at the times below 1000 years; add `--validation-plots` to write the plot pair)

## The front inside a cell

**Why this check exists.** The front, where the mush freezes, moves through a cell while the cell keeps 1 entropy. The crust must conduct to the front and not to the centre of that cell.

**What it tests.** On the 20-node shell the test builds a crust in steady state by hand: the lid, $n$ = 1, 2 or 5 solid cells, and a cell that is frozen to the fraction $x$ = 0.05, 0.3, 0.5, 0.8 or 0.95. The solver then gives the heat flux through the surface and through each face of the crust.

**How we know the right answer.** In steady state each face of a flat crust carries the same flux, $k (T_\mathrm{front} - T_\mathrm{s}) / z_\mathrm{front}$, with the front $n + x$ cells deep. The surface temperature $T_\mathrm{s}$ is the one at which this flux equals the grey-body radiation.

**Why it matters.** With 1 solid cell, conduction to the centre of the next cell gives a flux a third too low when the front enters that cell and a third too high when it leaves it.

![Flux of the solver through the crust divided by steady conduction to the front, against the frozen fraction of the cell with the front, for 1, 2 and 5 solid cells, with the same ratio for conduction to the cell centre](../assets/validation/surface_lid_front_in_a_cell.svg#only-light){ width="70%" }
![Flux of the solver through the crust divided by steady conduction to the front, against the frozen fraction of the cell with the front, for 1, 2 and 5 solid cells, with the same ratio for conduction to the cell centre](../assets/validation/surface_lid_front_in_a_cell_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the frozen fraction $x$ of the cell with the front. The markers are the flux of the solver through the face above the front, divided by the exact flux. The markers of the 3 crusts lie on top of each other at 1. The test holds every face of the crust and the surface to 10⁻³, less than the size of a marker. The dashed lines show conduction to the centre of the cell, in the colour of each crust. They cross 1 only where the front passes the centre.

??? info "Test details"
    - Reference: steady conduction through a flat crust under a grey surface with an equilibrium temperature of 500 K.
    - Tolerance: relative 10⁻³ on the surface and on each face of the crust (measured at most 3.6 × 10⁻⁵).
    - Discrimination: conduction to the cell centre misses by a factor $(n + x)/(n + 0.5)$, 8 to 30 % at $x$ = 0.05 and 0.95.
    - Test id: `tests/test_surface_lid_permanent.py::test_steady_crust_conducts_to_the_front_inside_a_cell`
    - Command: `pytest tests/test_surface_lid_permanent.py -k front_inside` (add `--validation-plots` to write the plot pair)

## Growth, hold and melt-back of the lid

**Why this check exists.** The lid has 3 modes under one law: it grows over mush, holds over rock and melts back over hot mush. An error in the heat of one mode creates or removes energy, and the JAX and NumPy versions of the law can drift apart.

**What it tests.** The test takes 12 crust states: 1, 2 and 5 solid cells, each with a lid at its growth stop, a lid that grows at half its rate, a lid that melts back and a thin lid over rock. On each state it compares the heat that the cells and the lid gain with the powers at the boundaries, and the JAX right-hand side with NumPy. It then moves the entropy of the rest of the top cell from 1 J/kg/K below the solidus to 300 J/kg/K above it, under a lid of 800 m.

**How we know the right answer.** Energy conservation is exact: the gain equals the sum of the boundary powers at every state. The direction of the lid follows from its state. For the lid that melts back the test also takes the speed: the surplus heat at the base divided by the heat from the solidus to 30 % melt, which it integrates from the tables.

**Why it matters.** A law that loses heat changes how fast the planet cools, also where NumPy and JAX agree. The solver checks this energy sum at each accepted state of a run with `lid_mush_base`. It stops where the residual is above 10⁻⁶ of the largest boundary or source power (at least 1 W) and also above the round-off of the heat flows inside the column. This case shows that the law itself closes to round-off.

![Growth rate of an 800 m lid against the entropy of the rest of the top cell above the solidus, NumPy as a line and JAX as circles, near the solidus and up to 300 J/kg/K](../assets/validation/surface_lid_growth_and_melt_back.svg#only-light){ width="100%" }
![Growth rate of an 800 m lid against the entropy of the rest of the top cell above the solidus, NumPy as a line and JAX as circles, near the solidus and up to 300 J/kg/K](../assets/validation/surface_lid_growth_and_melt_back_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axis is the entropy of the rest of the top cell above its solidus, the vertical axis the growth rate of the lid. The circles must lie on the line. Panel (a) shows the solidus: the rate is 0 over rock, which the test asserts, rises over 0.5 J/kg/K, and falls again as there is more melt to freeze per metre. Panel (b) goes on to hot mush on a log scale: the rate changes sign near 3.5 J/kg/K, where the base gets more heat than the lid conducts. Above 32 J/kg/K the lid loses its weight, and it then falls back to its start thickness at a slow, constant rate.

??? info "Test details"
    - Reference: the sum of the boundary powers (exact); NumPy for JAX; central differences for the JAX Jacobian.
    - Tolerance: energy 10⁻¹⁰ of the largest boundary power (measured at most 1.3 × 10⁻¹²); the speed of the melt-back 10⁻³; JAX against NumPy 10⁻¹⁰; the Jacobian 10⁻⁶ of the largest entry of its row.
    - Discrimination: `::test_the_solve_refuses_a_lid_that_loses_energy` adds 10⁻⁵ of the surface flux to the lid from nowhere, and the solve raises.
    - Test id: `tests/test_surface_lid_permanent.py::test_the_crust_law_closes_energy_and_matches_jax`
    - Command: `pytest tests/test_surface_lid_permanent.py -k closes_energy` (add `--validation-plots` to write the plot pair)

## A crust melted from below

**Why this check exists.** Heat from below can melt a crust again, for example after a giant impact or when a hot layer rises. Rock at the solidus is still rigid, so the lid takes heat to 30 % melt before the rock leaves it. This case checks that a crust that fills its top cell goes away and comes back with no loss of energy.

**What it tests.** The 20-node shell of the first case grows its crust for 6000 years, until the lid is at its growth stop of 1055 m. The run then sets every cell below the lid to 30 % melt and follows the shell for 12,000 years.

**How we know the right answer.** The heat that leaves through the surface equals the fall of the heat content of the shell. As a guide the plot shows the resolved column of the first case, with the same reheat below a crust of 1053 m. The test does not hold the run to it.

The lid thins to 1.7 m in 56 years and is back at its growth stop after 4600 years. The shell loses 4.75 × 10¹³ J/m², and its heat balance closes to 7.2 × 10⁻⁵ of the heat lost at each output. The summed heat stays within 1 % of the column from 560 years on and ends 0.4 % from it.

The first century differs. The column gives its crust only the heat of conduction and of the diffusivity floor, so the crust holds for 82 years. The solver also gives it the boundary-layer flux of the mush, 4.3 × 10⁶ W/m² at 30 % melt, enough to melt this crust in 4 days. The weight of the lid follows that flux and not the thickness, so the surface radiates as open melt from the start, while the lid still thins.

**Known limit.** Two properties of the lid law show here, and both also hold without `lid_mush_base`:

- The weight of the lid follows the heat flux from below. Above about 4 kW/m² from below the surface radiates as open melt while the lid is still 1 km thick: at 2 % melt below a lid of 1054 m the weight is 0.63 and the surface flux 8.8 × 10⁴ W/m², where conduction gives 4.4 W/m². The same flux from below melts this lid in 13 years at 2 % melt and in 4 days at 30 %, so the summed heat agrees again after some hundred years.
- The profile has 1 shape parameter. While a thick lid melts back over years, the loss of its warm base lowers the flux at the surface almost to 0 for about 300 years, where conduction keeps 4.6 W/m².

**Why it matters.** A lid that cannot melt back insulates a magma ocean that has no crust. A lid that melts back without its heat cools the planet for free.

![Lid thickness and surface flux against time after the reheat on log scales, the flux with that of the resolved column](../assets/validation/surface_lid_melt_back.svg#only-light){ width="100%" }
![Lid thickness and surface flux against time after the reheat on log scales, the flux with that of the resolved column](../assets/validation/surface_lid_melt_back_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axes are the time after the reheat on a log scale. Panel (a) shows the thickness of the lid: it falls to less than 2 m, then grows back to the flat line of the growth stop. Panel (b) shows the surface flux of the run as points and that of the column as a line. The line lies flat until the crust of the column breaks, then jumps up. From 1500 years on the 2 agree within 4.1 %.

??? info "Test details"
    - Reference: the heat balance of the run; the resolved column in `tests/reference/surface_lid_molten_crust.npz` is drawn and not asserted.
    - Tolerance: the heat balance closes to 10⁻⁴ at each output (measured 7.2 × 10⁻⁵); the lid thins below 0.1 of its cell of 1318 m and ends within 10⁻³ of its growth stop.
    - Solver tolerance: 10⁻⁸. The residual of the heat balance comes from the time steps and falls with this tolerance.
    - Test id: `tests/test_surface_lid_permanent.py::test_a_crust_over_new_melt_thins_and_grows_back`; the test `::test_a_live_crust_over_new_melt_melts_back_and_grows_again` runs the solver on the test tables over 420 years: the lid falls from 1055 m to 1.7 m and grows again, with the same limit on the heat balance
    - Command: `pytest tests/test_surface_lid_permanent.py -k thins_and_grows_back` (set `ARAGOG_LOWT_EOS_DIR` to the extended table to repeat the run from the reheat until the lid is thinnest; add `--validation-plots` to write the plot pair)

## A crust in cells far thicker than it

**Why this check exists.** The top cell of a planet mesh can be tens of kilometres thick. The crust then grows inside 1 cell for most of the run. This case measures the error of the lid there, before and after it fills the cell.

**What it tests.** A column of 406 km starts with 2 % melt at every depth, with its surface radiating to 255 K. One run has cells of 10 km, the other cells of 58 km. The test compares the surface flux with the reference at the times from which the lid fills 0.7 of its top cell, up to 5 × 10⁷ years.

**How we know the right answer.** The reference is the resolved column of the first case, with a top cell of 4 m. Its heat content changes by the heat it loses to 7 × 10⁻⁶.

On 10 km cells the lid fills 0.7 of its cell and reaches its growth stop after 1.6 Myr. From then on the flux is 2 to 7 % below the reference, at most 7.3 % at 3.7 Myr. Before that it is 2 to 10 % below it. On 58 km cells the lid fills 0.7 of its cell after 6.6 Myr. From then on the flux is 5 to 10 % below the reference up to 12 Myr, 3 Myr after the lid has reached its growth stop, and between 4 % above and 7 % below it later.

**Known limit.** Before the lid fills its 58 km cell the run is far off. The flux swings between 0.2 and 1 times the reference while the lid thins and grows several times. The column has lost 39 % less heat than the reference after 1 Myr and 24 % less after 50 Myr. On 10 km cells it has lost 7 % less after 1 Myr and 6 % less after 50 Myr.

The flux can also rise for a short time after the lid has reached its growth stop: by 7 % in the 58 km run, from 12 to 14 Myr. A run of the 25 km shell with 100 m cells, which is not stored, shows when this happens. Once the last melt of the top cell is frozen, the rock between the lid and the front cools by 91 K in 16 years, 1 % of the time, and the lid base with it. The surface flux rises by 3.6 % in these years and falls after that. We infer that the heat of the lid lags behind its base, so the profile with 1 shape parameter puts more of it near the surface.

We infer the cause from the law. In the resolved column a layer that is thin against a 58 km cell brings the heat of the mush to the crust. The lid takes that heat over half the free width of its cell, so it gets too little, grows too fast and insulates too early. This error belongs to the growth inside 1 cell. The rule for the crust past the top cell does not change it.

**Why it matters.** A planet with 58 km cells freezes its surface inside 1 cell. Its flux comes within the band once the crust fills that cell, but the heat that it has lost by then is too small. Use a top cell of a few kilometres where the heat of that time matters.

![Surface flux and summed heat of the 406 km column with cells of 10 and 58 km divided by the resolved column, against time, with a band of 15 % in the flux panel](../assets/validation/surface_lid_crust_in_thick_cells.svg#only-light){ width="100%" }
![Surface flux and summed heat of the 406 km column with cells of 10 and 58 km divided by the resolved column, against time, with a band of 15 % in the flux panel](../assets/validation/surface_lid_crust_in_thick_cells_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axis is time in millions of years on a log scale. Panel (a) shows the surface flux of each run divided by the reference. The solid part of a curve, from the time the lid fills 0.7 of its cell, must lie inside the band. The dotted part before that has no limit. Panel (b) shows the heat lost since the start divided by the reference, as context.

??? info "Test details"
    - Reference: `deep_flux` and `deep_lost` in `tests/reference/surface_lid_molten_crust.npz`; the lid runs in `tests/reference/surface_lid_permanent.npz`.
    - Tolerance: 15 % in the flux from the time the lid fills 0.7 of the top cell on (measured at most 7.3 % on 10 km cells and 9.7 % on 58 km cells). The flux before that time and the summed heat have no tolerance.
    - Test id: `tests/test_surface_lid_permanent.py::test_a_crust_in_thick_cells_follows_the_resolved_column`
    - Command: `pytest tests/test_surface_lid_permanent.py -k in_thick_cells` (add `--validation-plots` to write the plot pair)

## The lid base at the melt temperature: mesh and floor

This section is a sensitivity study with no reference, not a validation case.

**Why this check exists.** In a top cell without melt, the lid base is capped at the temperature of that cell. At the cap the Stefan jump is 0 and the lid grows at the floor of 10³ J/kg (see [the Explanation](../Explanations/surface_lid.md#the-base-at-the-melt-temperature)), so the late crust depends on the floor and on the mesh. This check measures by how much.

**What it tests.** A mantle shell 1000 km thick (radius 5371 to 6371 km) starts hot, at a uniform entropy of 9466 J/kg/K, on the extended PALEOS table. The solid rheology is on with the `'lid'` closure, and the surface radiates as a black body to 273 K. The lid starts 0.5 m thick. The run goes to 4 × 10⁵ years on 100, 200 and 400 nodes with the floor at 10³ J/kg, and on 100 nodes with the floor at 10² and 10⁴ J/kg. A second 100-node run starts from an entropy changed by one part in 10¹²; it sets the round-off scale of the comparison.

**What we know.** At 3 × 10⁵ years going from 200 to 400 nodes changes the lid thickness by a factor of 1.024, against 1.341 from 100 to 200 nodes. Earlier the step from 200 to 400 nodes is at most 1.13 from 3 × 10³ to 2 × 10⁵ years, and 2.27 at 10³ years, where the lid on 200 nodes is still at its phantom thickness of 0.5 m. At 4 × 10⁵ years it depends on the mesh. Going from 200 to 400 nodes changes it by a factor of 1.448, and the order is not monotone: the lid is 366.6 m thick on 100 nodes, 244.0 m on 200 nodes and 353.4 m on 400 nodes. The interior temperature of the `'lid'` closure at that time is 1587.2 K on 100 nodes, 1864.9 K on 200 nodes and 1879.3 K on 400 nodes.

The floor changes the lid most at late times. Up to 3 × 10⁵ years the runs with the floor at 10² and 10⁴ J/kg agree with the run at 10³ J/kg to 3.2 × 10⁻² (the largest difference, at 10⁴ years). At 4 × 10⁵ years the floor of 10⁴ J/kg gives a lid of 1779.8 m, 4.854 times the lid at 10³ J/kg; the floor of 10² J/kg gives 361.8 m, a factor of 0.987. The two runs from starts one part in 10¹² apart agree to 3.1 × 10⁻⁴.

| step | 3 × 10⁵ years | 4 × 10⁵ years |
|---|---|---|
| 100 to 200 nodes | 1.341 | 1.502 |
| 200 to 400 nodes | 1.024 | 1.448 |

The step factor is the larger of the two lid thicknesses divided by the smaller one.

**Why it matters.** From 3 × 10³ to 3 × 10⁵ years a run of this kind gives a crust thickness that changes by up to 13 % from 200 to 400 nodes (2.4 % at 3 × 10⁵ years); up to 3 × 10⁵ years it changes by up to 3.2 % with the floor. Later the crust thickness is a result of the floor and the mesh, not of a latent heat. Read it as an estimate with the spread given here.

![Lid thickness against time on a log scale: panel (a) for 100, 200 and 400 nodes, panel (b) for floors of 100, 1000 and 10000 J/kg on 100 nodes, with dotted lines at 300 and 400 thousand years](../assets/validation/surface_lid_base_cap_mesh_floor.svg#only-light){ width="100%" }
![Lid thickness against time on a log scale: panel (a) for 100, 200 and 400 nodes, panel (b) for floors of 100, 1000 and 10000 J/kg on 100 nodes, with dotted lines at 300 and 400 thousand years](../assets/validation/surface_lid_base_cap_mesh_floor_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axis is time in thousands of years, the vertical axis the lid thickness on a log scale. The runs were sampled at 0.1, 1, 3, 10, 30, 100, 200, 300 and 400 thousand years; the lines join the samples. The dotted lines mark 300 and 400 thousand years. Panel (a) shows the three meshes with the floor at 10³ J/kg, panel (b) the three floors on 100 nodes. In panel (b) the lines of 10² and 10³ J/kg lie on top of each other at all times.

??? info "Test details"
    - Reference: the lid thickness of the six runs at the nine sample times in `tests/reference/surface_lid_base_cap.npz`, collected by `tools/verification/run_surface_lid_case.py --collect` from one run per case of the same script.
    - Tolerance: the round-off pair within 10⁻³ (measured 3.1 × 10⁻⁴); at 3 × 10⁵ years the step from 200 to 400 nodes below 1.2 and the step from 100 to 200 nodes above it; at 4 × 10⁵ years both steps above 1.4 and the 200-node lid the thinnest; the floor runs within 4 × 10⁻² of the 10³ J/kg run up to 3 × 10⁵ years (measured 3.2 × 10⁻²); at 4 × 10⁵ years the lid with the floor of 10⁴ J/kg more than 2 times thicker (measured 4.854).
    - Test id: `tests/test_surface_lid_base_cap.py::test_lid_base_cap_on_the_mesh_and_the_floor`
    - Command: `pytest tests/test_surface_lid_base_cap.py` (add `--validation-plots` to write the plot pair)

## The lid on the stagnant-lid benchmarks

**Why this check exists.** Once the lid has handed its crust to the mesh, a run with the lid must reach the steady state of the same run without it. The stagnant-lid benchmark rows run a convecting mantle under a fixed surface temperature for a long time until it is steady, and the first compared output comes at least 200 times later than the hand-over. So these rows show that the lid hands over and that the steady state stays; the steady state alone does not show that the heat of the lid was right (see the wrong-lid runs below).

**What it tests.** The 12 rows with $n = 1$ of Korenaga (2009)[^cite-korenaga2009] Table 1 and 24 of the 25 spherical rows of Deschamps and Vilella (2021)[^cite-deschamps2021] Table 1 ([which row is left out](solid_state_convection.md#the-top-slope-against-published-convection-grids)) run in the steady-state runner of [Solid-state convection](solid_state_convection.md#the-top-slope-against-published-convection-grids) at the calibration point (0.25, 0.25) on 100 nodes, with [constant properties](../Explanations/surface_lid.md#on-a-constant-property-column) and a fixed surface temperature.

Each row runs 3 ways: without the lid with the `'local'` closure (the calibrated runs), without the lid with the `'lid'` closure, and with the lid with the `'lid'` closure. The lid on a constant-property column needs the `'lid'` closure; with `'local'` it is refused.

In these rows the yield stress is 10³⁰ Pa and the column takes the top slope of each row from that point and sets `c_theta = 0` in its rheology, so both closures give the diffusion-creep viscosity: the `'lid'` closure only supplies the isotherm at the base of the lid. The test compares each row with and without the lid under the `'lid'` closure: the Nusselt number and the interior temperature for Korenaga (2009), and $T_m$, $\Phi_\mathrm{top}$, $\Phi_\mathrm{bot}$ and the lid thickness $d_\mathrm{lid}$ for Deschamps and Vilella (2021).

**How we know the right answer.** The lid models a crust thinner than the top cell. Once the crust is thicker, the mesh carries it and the lid hands over, so the right answer is the same row without the lid. The lid hands over between 8.5 × 10⁶ and 2.4 × 10⁷ years in the Korenaga (2009) rows and between 7.0 × 10⁶ and 1.0 × 10⁷ years in the Deschamps and Vilella (2021) rows, before the first output at 5 × 10⁹ years.

The largest relative change of an observable is 1.2 × 10⁻⁸ (row E300) and 8.2 × 10⁻¹³, inside the tolerance of 10⁻⁷. The counts of the benchmark comparison do not change: 0 of the 12 Korenaga (2009) Nusselt numbers lie outside 10 %, and 34 of the 72 Deschamps and Vilella (2021) values lie outside their published tolerances (0.03 in $T_m$, 15 % in $\Phi_\mathrm{top}$, 20 % in $d_\mathrm{lid}$), the same in all 3 ways.

Two energy checks run on every solver call of the runs with the lid; both runners use rtol = atol = 10⁻⁶. The gross ledger compares the change of the heat content with the time integral of the surface, core and heating powers, over the sum of their absolute values; it closes to 10⁻⁴ (largest 1.9 × 10⁻⁵, in the first call of a Deschamps and Vilella row, from the time integration of the start transient: 9.0 × 10⁻⁷ at 100 times tighter tolerances, round-off from the 14th call on). The heat change of the lid is a small part of that sum, 2.6 × 10⁻⁷ in a call of row E230a, so the gross ledger cannot see a fault of the lid.

The lid sub-ledger can: in each call that starts with the lid, the change of the heat of the lid over the melt it replaces, $X = A (E - W(S_f)\, \delta)$, must equal the time integral of its rate to 10⁻². The largest miss is 1.2 × 10⁻³; the trapezoid rule in time sets this value, which falls with the tolerance. A lid heat change 10 % too large gives 9.0 × 10⁻² in the same row.

Before the hand-over the Stefan jump of the lid lies below its floor of 10³ J/kg in 24 to 31 % of the checked steps of a Korenaga (2009) row (432 to 1256 of 1814 to 4012 steps) and in 12 to 13 % of a Deschamps and Vilella (2021) row (169 to 192 of 1437 to 1466 steps); the lid then grows at the rate of the floor. All these steps lie before the hand-over, so the floor does not reach the steady states that the rows compare. In row f70_15p8_1e7_H3 the growth stop at 0.8 of the top cell starts to slow the lid after 4.0 × 10⁵ years, with the lid at 0.975 of the stop, and the solver warns at that time. The lid reaches the stop after 5.5 × 10⁵ years and stays there until it hands over at 7.8 × 10⁶ years.

**What a wrong lid does here.** Three runs of row E280b, the Korenaga (2009) row that hands over first, use a wrong lid, and a fourth uses the correct lid. The faults are the lid conductivity 1.1 times too large, or heat added to the top cell at the merge, 10 % or 100 % of the lid energy (38 K or 376 K in the top cell). The Nusselt number and the interior temperature then differ from the run without the lid by at most 3.7 × 10⁻¹¹, against 3.5 × 10⁻¹¹ with the correct lid, so the compared values do not see these faults.

The checks on the way there do: with 10 % and 100 % the gross ledger reaches 1.9 × 10⁻⁴ and 1.9 × 10⁻³ (6.8 × 10⁻⁷ with the correct lid, limit 10⁻⁴), and with the wrong conductivity the hand-over comes 2.2 % earlier and the lid sub-ledger rises from 1.6 × 10⁻⁴ to 2.8 × 10⁻⁴, inside its limit. So the rows that run again also pin the hand-over time to 10⁻⁴.

**Why it matters.** The rows are steady stagnant-lid convection, the regime the lid closure is made for. They show that the lid can be on in such a run and leave its steady state unchanged. They do not test the lid against a published value: the published comparison is that of the column itself, the counts above, on [Solid-state convection](solid_state_convection.md#the-top-slope-against-published-convection-grids).

![Largest relative change of an observable with and without the lid for each of the 12 Korenaga (2009) rows and 24 Deschamps and Vilella (2021) rows, on a log scale, with the tolerance of 1e-7 as a dashed line](../assets/validation/surface_lid_v5_rows.svg#only-light){ width="80%" }
![Largest relative change of an observable with and without the lid for each of the 12 Korenaga (2009) rows and 24 Deschamps and Vilella (2021) rows, on a log scale, with the tolerance of 1e-7 as a dashed line](../assets/validation/surface_lid_v5_rows_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the row in the order of its table, Korenaga (2009) on the left and Deschamps and Vilella (2021) on the right of the dotted line. Each dot is the largest relative change of an observable of the row from the run without the lid to the run with it, both with the `'lid'` closure. The dashed line is the tolerance. All dots lie at least 8 times below the tolerance.

??? info "Test details"
    - Reference: the 36 rows, each run 3 ways, in `tests/reference/surface_lid_v5_rows.json` (field `meta.commit` names the code), written by `tools/verification/run_surface_lid_v5_rows.py collect` from runs of one clean commit; the runs without the lid and with the `'local'` closure must equal `tests/reference/ssc_mlt_top_slope_calibration.json`.
    - Tolerance: each observable with the lid within 10⁻⁷ of the run without it; the 2 runs without the lid equal the calibration; the hand-over before 5 × 10⁹ years; the counts outside the published tolerances 0 and 34 in the 3 ways; the gross ledger within 10⁻⁴ per call; the lid sub-ledger within 10⁻² per call that starts with the lid. The rows that run again also keep the hand-over time within 10⁻⁴ of the stored run.
    - Test id: `tests/test_surface_lid_v5_rows.py::test_row_keeps_its_values_with_the_lid` runs E230a and f60_H4 again with and without the lid, and `::test_deschamps_vilella_row_with_the_lid_at_the_growth_stop_completes` runs f70_15p8_1e7_H3 (nightly). `::test_stored_rows_keep_their_values_with_the_lid` reads the stored runs and does not run the code, so a change of the code does not fail it.
    - Command: `pytest tests/test_surface_lid_v5_rows.py -m unit` (add `--validation-plots` to write the plot pair; `-m slow` runs the rows again)

## A case where the lid hands over

**Why this check exists.** The lid must hand over to the mesh when the crust is thick enough, and the mesh must then carry the crust. The benchmark rows above also hand over, but they compare only a steady state long after it. This case compares the time after the hand-over, while the flux still changes, with a run that needs no lid.

**What it tests.** A mantle shell 1000 km thick (radius 5371 to 6371 km) starts at an entropy of 2437.5 J/kg/K, 50 J/kg/K below the lowest solidus entropy on 100 nodes, with a viscosity of the solid of 10¹⁸ Pa s and internal heating of 10⁻¹⁰ W/kg, on the extended PALEOS table, up to 10⁹ years. The solid rheology is on with the `'lid'` closure, and the surface radiates as a black body. Three runs use the lid, on 100, 200 and 400 nodes.

They hand over at 1.12, 1.10 and 1.10 × 10⁸ years, with the lid at its growth stop of 8693, 4326 and 2158 m. Between 4 × 10⁸ and 5 × 10⁸ years the surface flux of the 2 reference runs below rises by a factor of 3.7 and 3.6. After that the flux swings about its mean over 2 × 10⁷ years, by up to 8 % on 400 nodes and 3 and 5 % in the 2 references, so the comparison uses those means.

**How we know the right answer.** Two runs without the lid on 400 nodes, with top cells of 500 and 1000 m, are the reference. They resolve the crust at the hand-over depths of 8 to 33 km. Their surface fluxes differ by 3.8 % at 10⁵ years, 0.75 % at 10⁶ years, 0.12 % at 10⁷ years and less than 10⁻⁴ from 10⁸ to 4 × 10⁸ years, so this page uses them only from 10⁶ years on. Between 4 × 10⁸ and 5 × 10⁸ years the 1000 m run uses 4 shorter parts; their solver restarts differ from the 500 m run. In the mean after 5 × 10⁸ years the 2 runs agree to 2 × 10⁻⁴ in the flux and 1.1 % in the depth of the lid-base isotherm.

The measure of convergence for this case takes the step between meshes, $s_c = |X_{100}/X_{200} - 1|$ and $s_f = |X_{200}/X_{400} - 1|$, for $X$ the surface flux and the depth of the lid-base isotherm, and asks $r = \max s_f / \max s_c \le 0.75$ after the last hand-over. At the part ends $r$ is 0.41 for the flux and 0.11 for the depth, so the case passes that measure. The measure uses 100 nodes only as its coarse level. Against the reference the case passes on 200 and 400 nodes only:

| run | flux / reference, mean after 5 × 10⁸ yr | depth / reference, mean after 5 × 10⁸ yr |
|---|---|---|
| 100 nodes with the lid | 0.777 | 1.55 |
| 200 nodes with the lid | 1.008 | 1.09 |
| 400 nodes with the lid | 0.999 | 1.05 |
| reference, 1000 m cell | 1.000 | 1.01 |

**The step at the hand-over is a limit of the lid.** Between the stored state at the hand-over and the next stored state, 7.8 × 10⁵, 9.7 × 10⁵ and 7.4 × 10⁴ years later, the surface flux rises by 27, 15 and 20 % on 100, 200 and 400 nodes; the states between are not stored, and the windows differ, so the 3 values are not a mesh sequence. Right after the merge the surface node is colder than the equilibrium temperature, and the flux is negative, down to -25 to -39 W/m², for up to about 900 years on 100 nodes and about 200 years on 400 nodes.

The lasting excess fits the lid at its growth stop: there the lid base lies deeper than the node of the top cell, so the column below is warmer than the run without the lid (see [Settings and limits](../Explanations/surface_lid.md#settings-and-limits)), and that heat then leaves through the surface. Before the merge the top node is warmer than that run by 51, 26 and 13 K on 100, 200 and 400 nodes, within 5 % of the length $\delta - h/2$ times the gradient of the lid. This is a strong match and not a shown cause: no run exists with the lid base moved. The reference has no such step: its largest change over the same time is about 100 times smaller.

The limit set for this case was 5 %, and the lid misses it. The excess falls below 5 % after 29, 8 and 2 million years on 100, 200 and 400 nodes. The energy is kept at the merge (see the checks below); the flux is not continuous. Read the surface flux in the first 10⁷ years after a hand-over with this in mind.

From 10⁶ years, the first stored state, to the last stored state with the lid the flux lies below the 500 m reference, by up to 13 % on 100 and 200 nodes and 4.8 % on 400 nodes; against the 1000 m reference by up to 13, 12 and 4.1 %. On 200 and 400 nodes the largest value is at 10⁶ years. At the last state with the lid the flux lies below by 2, 0.9 and 0.4 %.

**Why it matters.** A coupled run reads the surface flux at every step. In this case the long-term heat loss of a run with the lid is right on 200 and 400 nodes, and the flux is wrong for a while after the hand-over.

![Surface flux and depth of the lid-base isotherm of the runs with the lid divided by the 500 m reference, against time after the last hand-over, in means over 20 million years](../assets/validation/surface_lid_v8_after_the_hand_over.svg#only-light){ width="70%" }
![Surface flux and depth of the lid-base isotherm of the runs with the lid divided by the 500 m reference, against time after the last hand-over, in means over 20 million years](../assets/validation/surface_lid_v8_after_the_hand_over_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is time in units of 100 million years, from just after the last hand-over. Each line is a mean over 2 × 10⁷ years divided by the mean of the 500 m reference, at 18 times. The top panel is the surface flux, the bottom panel the depth of the lid-base isotherm. The lines named by their nodes are the runs with the lid. The dotted line is the 1000 m reference, so its distance from 1 shows how far the reference itself moves. The run on 100 nodes stays low in the flux and deep in the isotherm after that transition; the runs on 200 and 400 nodes swing around 1.

??? info "Test details"
    - Reference: 2 runs without the lid, stored from their series with the runs with the lid in `tests/reference/surface_lid_v8.npz` by `tests/reference/build_surface_lid_v8.py`; each series comes from `tools/verification/run_surface_lid_series.py` on the part files of `tools/verification/run_surface_lid_case.py`.
    - Code of the stored runs: the `n100_sha`, `n200_sha`, `n400_sha`, `s500_sha` and `s1000_sha` fields of the file name the commit of each run. The 3 runs with the lid are repeated with the code of this page only as far as the next 2 bullets say; the 2 runs without the lid are not repeated.
    - Difference to the code of this page, up to 10⁶ years, on 1 machine: against a commit that gives the stored runs bit for bit on the cluster, the largest relative difference of the state at 10⁶ years is 5.6 × 10⁻¹¹, 1.2 × 10⁻¹² and 4.1 × 10⁻¹¹ on 100, 200 and 400 nodes, and up to 1.6 × 10⁻⁹ at earlier times. On 100 nodes, 5 starts with the start entropy shifted by a relative 1 to 3 × 10⁻¹³ give 4.1 × 10⁻¹² to 5.6 × 10⁻¹¹ at 10⁶ years and up to 9.2 × 10⁻¹⁰ at earlier times. No such set exists on 200 and 400 nodes.
    - Difference past 10⁶ years: the run on 100 nodes with the code of this page, from the start to 6 × 10⁸ years through the 2 flux swings after 4 × 10⁸ years, against the stored run on another machine. Up to 5 × 10⁸ years the means over 2 × 10⁷ years differ by at most 2.0 × 10⁻⁷ in the flux and 2.3 × 10⁻⁵ in the depth, and the spread inside those windows by at most 1.1 × 10⁻⁴ and 2.5 × 10⁻⁴.
    - Difference in the second swing: the first flux step above 0.01 W/m² starts about 2 × 10⁵ years earlier between the stored states, and the window that holds it differs by 2.8 × 10⁻³ in both means, at most 0.03 of the spread inside the window. After it the means stay 8.9 × 10⁻⁵ and 1.8 × 10⁻⁵ apart, at most 0.07 of that spread. No shifted start exists past 10⁶ years to size this against. The late means run to 10⁹ years, so this covers their first 10⁸ years only. The test does not repeat these runs.
    - Tolerance: $r \le 0.75$ for the flux and the depth (measured 0.41 and 0.11); late mean of the flux within 10⁻² of the reference on 200 and 400 nodes (measured 7.7 × 10⁻³ and 1.3 × 10⁻³), and more than 20 % below it on 100 nodes (measured 22 %); the depth within 10 and 5 % (measured 8.6 and 4.8 %); the 2 references within 10⁻³ in the flux.
    - Limit that is missed: flux step at the hand-over 5 % (measured 27, 15 and 20 % over the stored windows above). The test asserts the measured range of the stored runs.
    - Merge states: `tests/reference/surface_lid_v8_merge.json`, from `tools/verification/run_surface_lid_merge_state.py`, asserted in `::test_v8_the_merge_states_and_the_offset_of_the_growth_stop`.
    - Run of the code: `tests/test_surface_lid_v8_merge_run.py::test_v8_restart_over_the_merge_gives_the_stored_merge_state` restarts the run on 100 nodes from a stored state 3 × 10⁵ years before the hand-over and passes it, in about 40 s. It asserts the merge time, the lid thickness, the state on both sides of the merge and the time with a negative flux within 10⁻⁶ of the stored run (measured at most 2.6 × 10⁻⁸). This is the test that a change of the merge fails. It needs the extended table (`ARAGOG_LOWT_EOS_DIR`), which CI does not hold, so it skips there and runs on a machine that has the table. The run from the start to the hand-over and the long time after it are not run again.
    - Test id: `tests/test_surface_lid_v8.py::test_v8_the_mesh_converges_after_the_hand_over`, `::test_v8_the_lid_hands_over_at_the_growth_stop_on_all_meshes`, `::test_v8_the_flux_step_at_the_hand_over_misses_its_limit`, `::test_v8_the_flux_before_the_hand_over_lies_below_the_reference`. These read stored runs and do not run the code again, so a change of the code does not fail them.
    - Command: `pytest tests/test_surface_lid_v8.py` (add `--validation-plots` to write the plot pair)

## The lid surface under an atmosphere

**Why this check exists.** In a coupled step with an atmosphere the lid surface loses the heat of a Robin balance, so a balance solved wrongly gives the wrong heat loss of the planet. A lid that drops the slope $F'$ of the atmosphere flux ends 218.6 K too warm at $F'$ = 1000 W m$^{-2}$ K$^{-1}$, and the test sees it.

**What it tests.** In a coupled run the atmosphere holds the lid surface at $T_\mathrm{held}$ and gives the lid a flux cap $C$. Where the held lid would conduct more than $C$, the surface warms to $T_s$ and loses $C + F' (T_s - T_\mathrm{held})$, with $F'$ the slope of the atmosphere flux with the surface temperature. Here a lid of $\delta$ = 100 m with $k$ = 3 W m$^{-1}$ K$^{-1}$, $T_b$ = 1400 K, and constant $\rho$ = 3000 kg/m³ and $c_p$ = 1200 J/kg/K holds the energy of a straight profile at a 600 K surface. The held surface is 500 K and the cap 14 W m$^{-2}$. The test solves for the surface temperature $T_s$ and the shape $s$ of the profile at 10 slopes $F'$ from 0 to 1000 W m$^{-2}$ K$^{-1}$, with `robin_surface_state` (NumPy) and the capped surface state of the JAX right-hand side.

**How we know the right answer.** The surface of the lid holds no heat, so the heat conducted to it equals the heat the atmosphere takes: $k (T_b - T_s) f_s'(0) / \delta = C + F' (T_s - T_\mathrm{held})$. The profile must also hold the lid energy: for constant $c_p$, $E_\mathrm{lid} / \delta = -\rho c_p (T_b - T_s)(1 - m(s))$, with $m(s)$ the mean of the profile $f_s$. Both $f_s'(0)$ and $m(s)$ have closed forms from the error function for $s > 0$ and the imaginary error function for $s < 0$. The test solves the two equations for $s$ and $T_s$ with a root finder of its own, without the lid functions. At $F'$ = 0.1 the root is the straight profile at 600 K, since 3 × 800 / 100 = 14 + 0.1 × 100 W m$^{-2}$.

**Why it matters.** This balance sets the heat the planet loses through a lid in a coupled step with an atmosphere, and so the cooling of the magma ocean once a crust forms.

![Surface temperature of the lid against the slope of the atmosphere flux, NumPy and JAX on the closed form, between the cap alone and the held surface](../assets/validation/surface_lid_robin_surface.svg#only-light){ width="70%" }
![Surface temperature of the lid against the slope of the atmosphere flux, NumPy and JAX on the closed form, between the cap alone and the held surface](../assets/validation/surface_lid_robin_surface_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is the slope $F'$ on a log scale, the vertical axis the surface temperature $T_s$ in K. The line joins the closed-form roots at the 9 slopes, the dots are NumPy and the crosses JAX; they lie on the roots. The dashed line is the cap alone ($F'$ = 0, 718.6 K), and the dotted line the held surface (500 K). A larger slope pulls the surface toward the held one.

??? info "Test details"
    - Reference: analytical limit, the surface balance and the energy of the similarity profile (Turcotte and Schubert (2014)[^cite-turcotte2014] section 4.18 for the profile family).
    - Tolerance: relative 10⁻⁹ on $T_s$ and on the surface flux; relative 10⁻⁷ and absolute 10⁻⁹ on $s$ (near 0 at $F'$ = 0.1); NumPy and JAX.
    - Discrimination: the cap alone is 218.6 K warmer than the root at $F'$ = 1000 W m$^{-2}$ K$^{-1}$, which lies 0.02 K above the held surface.
    - Test id: `tests/test_surface_lid_atmosphere.py::test_the_robin_surface_solves_the_energy_and_the_surface_balance`
    - Command: `pytest tests/test_surface_lid_atmosphere.py` (add `--validation-plots` to write the plot pair)

## The weight of the lid at its onset

**Why this check exists.** Under a held surface the lid switches on through its weight $w$, from 0 (no lid) to 1 (a full lid). A weight with a step, 1 wherever a steady crust would be thicker than the onset thickness, jumps from 0 to 1 at one surface temperature: the heat loss of the planet then jumps too, and the coupled steps can flip between the two states. The test checks that the weight rises without a step.

**What it tests.** For a held surface $T_s$ the steady crust that carries the base flux $F_b$ has the thickness $\delta_\mathrm{eq} = k (T_b - T_s) / F_b$. The weight is $w = \frac{1}{2}\left(1 + \tanh\left(\log_{10}(\delta_\mathrm{eq} / \delta_\mathrm{on}) / W\right)\right)$, with $\delta_\mathrm{on}$ the onset thickness and $W$ = `LID_EXIST_WIDTH` = 0.1, set to 0 below 10⁻¹⁰. The test compares `flux_weight` of NumPy and JAX with this form for $\delta_\mathrm{eq} / \delta_\mathrm{on}$ from 10⁻³ to 10², at $F_b$ = 10, 100 and 1000 W m$^{-2}$, with $T_b$ = 1400 K, $k$ = 4 W m$^{-1}$ K$^{-1}$ and $\delta_\mathrm{on}$ = 0.02 m, so that the surface stays at or above 900 K. On both it also checks $w$ = 0.5 where $T_b - T_s = F_b \delta_\mathrm{on} / k$, $w$ = 0 for a surface at or above $T_b$ (also for $F_b \le 0$), and $w$ = 1 for $F_b \le 0$ below $T_b$; on NumPy, $w$ = 0 in the last 0.06 $F_b \delta_\mathrm{on} / k$ below $T_b$.

**How we know the right answer.** A steady crust conducts the base flux, which gives $\delta_\mathrm{eq}$; the weight form is a smooth step in $\log_{10} \delta_\mathrm{eq}$, centred at $\delta_\mathrm{on}$. The NumPy and JAX functions are two implementations of it, and the test checks both against the formula.

**Why it matters.** The onset weight decides when the crust starts to insulate the magma ocean in a coupled run. A smooth weight lets the heat loss change over several coupled steps instead of in one.

![Lid weight against the steady crust thickness over the onset thickness, NumPy and JAX at 3 base fluxes on one closed-form curve](../assets/validation/surface_lid_onset_weight.svg#only-light){ width="70%" }
![Lid weight against the steady crust thickness over the onset thickness, NumPy and JAX at 3 base fluxes on one closed-form curve](../assets/validation/surface_lid_onset_weight_dark.svg#only-dark){ width="70%" }

**How to read the plot.** The horizontal axis is $\delta_\mathrm{eq} / \delta_\mathrm{on}$ on a log scale, the vertical axis the weight $w$. The plot shows the window from 0.2 to 5, where the weight rises; the test asserts the full range. The line is the closed form; the dots are NumPy and the crosses JAX, one colour for each base flux. All three fluxes fall on one curve, which passes 0.5 at 1. In kelvin the half weight lies 0.05, 0.5 and 5 K below $T_b$ for the three fluxes.

**Known limit.** The test takes the width $W$ from the code, so a change of `LID_EXIST_WIDTH` moves both sides of the comparison and is not caught; the floor 10⁻¹⁰ is typed in the test, so a change of it is caught. The form of the weight is a modelling choice; this case checks that the code computes it, not that it is the right physics.

??? info "Test details"
    - Reference: analytical form of the weight from the steady crust thickness.
    - Tolerance: relative 10⁻¹² and absolute 10⁻¹⁵ at each point, NumPy and JAX, against the closed form at the surface temperature the code receives; the half weight to absolute 10⁻¹⁰, the rounding of $T_b - T_s$ at 1400 K.
    - Discrimination: a step weight jumps from 0 to 1 at $\delta_\mathrm{eq} = \delta_\mathrm{on}$; the code gives 0.5 there.
    - Test id: `tests/test_surface_lid_atmosphere.py::test_the_onset_weight_rises_without_a_step_below_the_base`
    - Command: `pytest tests/test_surface_lid_atmosphere.py` (add `--validation-plots` to write the plot pair)

## The open part of the surface within a call

**Why this check exists.** The crust and the open melt beside it share one surface temperature, and the atmosphere is not solved again within a call. If the code formed the loss of this surface wrongly, the planet would lose a different energy than the atmosphere took.

**What it tests.** The *open part* is the fraction $1 - w$ of the surface without a crust, with $w$ the cover of the crust. The loss per total area is $F_\mathrm{net} = F_\mathrm{atm} + F' (T_s - T_\mathrm{ref})$ ([explanation](../Explanations/surface_lid.md#the-open-part-within-a-call)). $F_\mathrm{atm}$ is the flux of the last atmosphere solve at the surface temperature $T_\mathrm{ref}$, and $F'$ its slope. $T_s$ is the surface temperature at which the crust and the open melt deliver this loss. The crust has the conductance $G_l$, the open skin the conductance $G$. The test calls the surface law of the solver with these inputs:

- $F_\mathrm{atm} = -200$ W/m² (heat flowing in);
- $F'$ = 30, $G$ = 200 and $G_l$ = 2 W/m²/K;
- a crust base 75 K above $T_\mathrm{ref}$ and a melt $\Delta T_m$ = 7.5 K above the crust base.

At 11 covers from 0 to 1 it checks 2 things:

- the loss equals the loss of the call balance;
- the slope of the loss with $\Delta T_m$, from a central difference with a step of 0.001 K, equals the slope of the call balance.

A second test runs the full solver on the test tables. It moves the top node from below the crust base to above it, and checks that the response then uses $T_m = \max(T_\mathrm{node}, T_b)$. It also compares the JAX right-hand side of the top cell with NumPy.

**How we know the right answer.** The call balance is the heat balance of the shared surface. It has 2 unknowns, the rise of the surface temperature above $T_\mathrm{ref}$ and the loss, and 2 linear equations: what the atmosphere takes, and what the crust and the skin deliver. The test writes them out apart from the code and solves the 2 by 2 system with NumPy.

**Why it matters.** The loss sets the heat that leaves the planet through its surface in a call. The program that calls `solve()` uses this heat in the energy budget of the run. It also sets $F_\mathrm{atm}$, $T_\mathrm{ref}$, $F'$ and $G$ from its own atmosphere solve.

![Surface loss and its slope with the melt temperature against the lid weight: the code on the call balance, with 2 wrong forms dashed](../assets/validation/surface_lid_open_part_in_step.svg#only-light){ width="90%" }
![Surface loss and its slope with the melt temperature against the lid weight: the code on the call balance, with 2 wrong forms dashed](../assets/validation/surface_lid_open_part_in_step_dark.svg#only-dark){ width="90%" }

**How to read the plot.** Both panels have the cover $w$ of the crust on the horizontal axis. The left panel is the loss (W/m²), the right panel its slope with the melt temperature (W/m²/K). The lines are the call balance and the circles the code; a pass puts every circle on its line. The dashed lines are 2 wrong forms: the crust flux plus $(1 - w) F_\mathrm{atm}$ (left), and the response at a fixed cover of 0.7 (right). The left one misses by 904 to 2178 W/m² below $w = 1$.

**Known limit.** The reference is the linear balance. It checks the code to first order in the surface warming, not against a full atmosphere solve.

**The coupled part.** The test above prescribes the slope $F'$. In a coupled run it comes from the program that calls `solve()`. PROTEUS takes it from a converged atmosphere column of its radiative-convective model AGNI. Two tests in PROTEUS cover this part:

- [`test_lid_derivative_at_fixed_composition_and_starlight`](https://github.com/FormingWorlds/PROTEUS/blob/main/tests/atmos_clim/test_slow_lid_column.py) uses an atmosphere of 100 bar nitrogen. The slope must agree within 5 % with the difference of 2 full atmosphere solves, 10 K below and above the surface temperature, and again for 20 K.
- [`test_coupled_budget_of_a_step_closes_at_every_weight`](https://github.com/FormingWorlds/PROTEUS/blob/main/tests/interior_energetics/test_aragog_lid_surface.py) checks that the interior loses the flux of the atmosphere in a step where nothing changes, at 5 covers from 0.01 to 1.

??? info "Test details"
    - Reference: the linear call balance of the shared surface (2 by 2 solve), for the loss and for its slope. Second test: the same balance, solved in the test for each state of the solver.
    - Tolerance: loss absolute $10^{-12}\,|F_\mathrm{atm}|$ ($2 \times 10^{-10}$ W/m²); slope relative $10^{-6}$ (absolute $10^{-9}$ W/m²/K at $w = 1$). Second test: surface temperature absolute $10^{-10}$ K, loss relative $10^{-12}$, fluxes of the crust and of the open part relative $10^{-9}$; JAX top-cell rate against NumPy to relative $10^{-9}$.
    - Discrimination: the test fails if the open part carries $1 - w$ times the start flux, if its response is taken at a fixed cover of 0.7, if $w G_l$ is missing from the balance, or if the factor $1 - w$ is missing. At each cover in (0, 1) other than 0.7, a response at the fixed cover 0.7 misses the loss by 27 to 250 W/m² and the slope by 22 to 130 %. Without $w G_l$ in the balance the loss misses by 0.10 to 40 W/m² (covers in (0, 1)); without the factor $1 - w$, by 21 to 1406 W/m² (covers above 0). The second test fails if the response uses the top node where it lies below the crust base.
    - Test id: `tests/test_lid_open_total.py::test_the_open_part_follows_the_call_balance`; second test `tests/test_lid_open_flux_instep.py::test_the_open_part_follows_the_open_node_across_the_lid_base`
    - Command: `pytest tests/test_lid_open_total.py -k follows_the_call_balance` (add `--validation-plots` to write the plot pair); `pytest tests/test_lid_open_flux_instep.py -k across_the_lid_base` (needs the test tables)

## Where the lid is not validated

**Why this section exists.** The cases above compare the lid with a fine mesh for a solid shell with a fixed lid base, for a shell freezing from the mush without the solid rheology, and for a molten shell with the solid rheology and `lid_mush_base`. For a molten shell without the solid rheology they compare only the hand-over and the coarse mesh after it. These configurations have no comparison with a fine mesh:

- a molten shell with the solid rheology on and without `lid_mush_base`, described below;
- the `'lid'` closure in any start: [the mesh and floor study](#the-lid-base-at-the-melt-temperature-mesh-and-floor) measures only its sensitivity;
- a mush start with the solid rheology on and without `lid_mush_base`;
- a solid shell whose lid base is not a fixed temperature at the start temperature;
- the lid on the tables under a fixed surface temperature: a test shows only that it runs, keeps its surface at the boundary temperature and closes its energy ledger;
- the surface flux while a thick crust melts back from below: a resolved column is drawn next to the run, but the test sets no limit on this flux. The profile has 1 shape parameter, so the loss of warm rock at the base lowers the flux at the surface at once, where conduction takes thousands of years to carry it there. The heat balance still closes;
- a lid under a held surface that is hotter than its base: the lid conducts only outwards.

**What we know about the molten shell with the solid rheology and without `lid_mush_base`.** The lid base lies at the rheological temperature, at or below the solidus. The lid never hands over with the `'local'` closure, and with the `'lid'` closure it does not hand over in this case either. A run of the same shell on 4000 nodes (cells of 6.25 m) without the lid used all of its 8 GB of memory before its first output at 100 years. The run on 4000 nodes without the solid rheology stopped the same way. So this page makes no claim on the error of the lid in it.

**Why it matters.** For a molten start with the solid rheology use `lid_mush_base`. [A crust that grows past the top cell](#a-crust-that-grows-past-the-top-cell) compares that setting with a resolved crust.

**The pressure of the lid base.** The lid takes its base temperature, heat content and density at the pressure of the top-cell centre. On a coarse mesh the solidus at the top-cell centre lies above the solidus at the lid base. The runs with cells of 10 and 58 km include this error, but do not separate it from the others, so its size is not known (see [Settings and limits](../Explanations/surface_lid.md#settings-and-limits)).

**No buoyancy.** The lid has no buoyancy test: it stays at the surface until the hand-over, whatever the density contrast with the fluid below (see [Settings and limits](../Explanations/surface_lid.md#settings-and-limits)).

**The surface flux at a structure update.** A new structure moves the solidus at the crust base with the pressure of the top cell. The heat of the crust is kept, but its surface flux is not. No test limits this change. The log and `EntropySolver.lid_structure_change` give it at each update (see [A structure update](../Explanations/surface_lid.md#a-structure-update)). The sizes below come from coupled runs that are not stored in the repository, so no test repeats them.

What a change of pressure does:

- Planet of 1 Earth mass, 7 updates of 2 coupled runs: the pressure changed by at most 0.13 %. At an equal atmosphere the surface temperature moved by at most 0.11 K and the surface flux by at most 0.08 %.
- A pressure change of 1 %, set by hand on 2 crusts that cover the whole surface, moves the surface temperature by 0.8 K and the flux by 1.2 to 1.3 %.

What the rule for the mass and the heat of the lid does at larger density changes:

- Planet of 0.7 Earth masses: the top cell became denser by 4.7, 0.9 and 0.6 % at 3 updates with a live lid. With the rule the mean lid temperature changes by at most 0.2 K per update, because the pressure of the cell, and with it the solidus, also changes a little; with a fixed thickness it would rise by 25, 5 and 4 K. At the same surface flux the surface is 13.5 K warmer after the first update and at most 1.3 K warmer after the other two.
- Planet of 0.1 Earth masses, first update after the start: the top cell becomes 38 % denser while the lid is 9 cm thick. The mean lid temperature changes by 0.03 K with the rule; with a fixed thickness it rises by 51 K.

**Two more limits.**

- Outer boundary: the lid runs with the grey-body surface (`outer_boundary_condition = 1`), a fixed surface temperature (`5`), or with `lid_mush_base` a prescribed flux (`4`). Another outer boundary stops at setup with an error.
- Material: the lid needs one of 2 setups, the entropy EOS tables, or constant properties with `entropy_eos=None`, the solid rheology, the `'lid'` closure and `core_bc = 'quasi_steady'`. Any other setup stops with an error, and so do `core_bc = 'gradient'` and `'bower2018'` with either setup.

[The lid on the stagnant-lid benchmarks](#the-lid-on-the-stagnant-lid-benchmarks) runs the constant-property mode under a fixed surface temperature and compares only the states after the hand-over, so the crust before it has no comparison with a fine mesh there. The hand-over of the lid to the mesh is checked inside the solver (energy-exact merge, a run after the hand-over equals the run without the lid). [A case where the lid hands over](#a-case-where-the-lid-hands-over) measures its convergence after the hand-over in one case.

## Checks of the lid inside the solver

These tests run the lid inside the full solver; they check exact properties of the code and have no plot.

- The energy of the mantle and the lid together changes only by the heat that crosses the surface and the core boundary, on random lid thicknesses up to the growth stop and random entropy profiles: `tests/test_subgrid_lid_solver.py::test_ledger_per_call_closes`.
- Over a solve, the solver residual of the energy budget closes to 10⁻¹⁰ of the surface power, and the heat of the state matches the budget to 10⁻², the accuracy of its quadrature: `tests/test_subgrid_lid_solver.py::test_ledger_over_a_solve`.
- With the lid off, the solver gives the results stored in `tests/reference/subgrid_lid_v0_reference.npz`, a run of the code without the lid; its `base_commit` key names the commit. The mesh and a right-hand side match to 10⁻¹⁰ and a 2-yr solve to 10⁻⁹, with and without the rheology, on the NumPy and JAX paths: `tests/test_subgrid_lid_off_path.py`.
- With the lid off, a 5-yr NumPy solve with tidal and radiogenic heating on each of `quasi_steady` and `core_module` matches its end state and its energy integrals to 10⁻⁸ and the heat of the state to 10⁻⁴; the solver residual and the core energy, differences of large terms, match to 10⁻¹⁵ and 10⁻¹² of the surface energy (measured between macOS and Linux: 8.2 × 10⁻¹⁷ and 2.2 × 10⁻¹⁴): `tests/test_subgrid_lid_off_path.py`.
- The Stefan jump is the integral of $\rho T$ over entropy from the lid base to the melt at the top-cell pressure, on the NumPy and JAX right-hand sides, and zero for a melt at the base entropy: `tests/test_subgrid_lid_jump.py`.
- Sanity check: with no heat from the melt, a lid over a molten column grows as the Stefan law taken step by step along the run, with the Stefan number and diffusivity of each state, to 1 % at 10, 20 and 40 nodes (measured within 0.45 %): `tests/test_subgrid_lid_solver.py::test_lid_growth_sanity_against_quasi_static_neumann`. The grey surface cools during the run, so a law with one surface temperature does not apply. The check takes its heat capacity from the run, so it does not tell one heat content from another; the fine-mesh cases above do.
- The hand-over of the lid to the mesh keeps the energy, and a run resumed after it evolves as a run without the lid: `tests/test_subgrid_lid_solver.py::test_merge_is_energy_exact`, `::test_resume_after_handover_matches_the_lid_off_run`.
- Without the solid rheology the lid hands over where the top cell cools through its solidus, on every integrator path, and before the call when the top cell starts at or below it: `tests/test_subgrid_lid_solver.py::test_lid_hands_over_where_the_top_cell_freezes`, `::test_top_cell_at_or_below_the_solidus_hands_over_at_the_start`.

- With `lid_mush_base` a run that stops and resumes before the growth stop, at it and with a solid rest of the top cell gives the flux and the heat of a run without a stop to 10⁻⁶: `tests/test_surface_lid_permanent.py::test_a_resume_before_at_and_after_the_growth_stop_keeps_the_run`.
- At a structure update that makes the top cell 5 % lighter to 36 % denser, a carried lid keeps its mass, its heat and its temperature profile: `tests/test_lid_mush_base.py::TestLidStart::test_a_carried_lid_keeps_its_mass_and_heat_at_a_structure_update`.
- With `lid_mush_base` a lid that is thicker than the growth stop of a new, thinner top cell is fitted to it with the heat of the cell kept: `tests/test_lid_mush_base.py::TestLidStart`.

**Known limit.** With the solid rheology and without `lid_mush_base`, the lid hands over only with `stress_closure_mode = 'lid'`, whose lid-base isotherm sets the hand-over depth; with another closure the lid never hands over (`tests/test_subgrid_lid_solver.py::test_no_handover_without_the_lid_closure`, `::test_no_solidus_handover_with_the_rheology`). Outside the solid regime (no active stagnant lid, or a top cell past the rheological transition) it does not hand over either (`::test_no_handover_outside_the_solid_regime`), and a hand-over whose isotherm has passed the face fires where the solid regime begins (`::test_handover_fires_where_the_solid_regime_begins`).

## Freezing without rising melt

**Why this check exists.** The heat released per kilogram falls as the melt fraction falls. An incorrect heat jump gives the wrong rate of crust growth.

**What it tests.** A layer freezes under a surface at 300 K. The base stays at 1400 K.
Neither melt nor heat enters from below. In the three calculations, the melt fraction stays at 3%, 10% or 50%.
At melt fraction $x$, the heat released per kilogram is $x$ times 1.22 MJ/kg.
The solver advances the thickness and heat content from the exact profile at the first time.

**How we know the right answer.** The one-phase Neumann solution gives a thickness $2\lambda\sqrt{\kappa t}$ at time $t$ in s.
Here $\kappa$ is the thermal diffusivity in m²/s. The root $\lambda$ follows from the Stefan condition in the [first case](#a-crust-growing-over-melt).

**Why it matters.** Crust thickness sets the temperature gradient that carries heat to the surface.

![Lid thickness in metres versus time in years at three melt fractions](../assets/validation/lid_supply_neumann.svg#only-light)
![Lid thickness in metres versus time in years at three melt fractions](../assets/validation/lid_supply_neumann_dark.svg#only-dark)

**How to read the plot.** Lines give the exact thickness in metres against age in years. Each circle gives a computed thickness at a test time. Circles of each colour must follow the line of that colour.

**Known limit.** The [width in the heat jump](../Explanations/surface_lid.md#what-else-slows-the-front) affects the speed at low melt fractions. The comparison covers fractions of 3% or more.

??? info "Test details"
    - Reference: Turcotte & Schubert (2014)[^cite-turcotte2014], section 4.18, equations 4.136 and 4.141.
    - Tolerance: 2% in thickness at each time.
    - Test id: `tests/test_lid_supply.py::test_freezing_without_melt_supply`
    - Command: `pytest tests/test_lid_supply.py::test_freezing_without_melt_supply --validation-plots`

## The heat of the melt that rises to the lid

**Why this check exists.** Melt that rises to the lid is as cold as the cell below it. A law that gives this melt the heat of the whole melting interval lets the lid grow too slowly. At 5% to 20% melt the lid then grows with about half the right speed.

**What it tests.** With `lid_base_supply = true` the solver gives the speed of the *front*, the base of the lid. The lid is 300 m thick, its surface is at 500 K, and it takes 13 W/m² from its base. The cell below holds 2% to 35% melt of MgSiO3 with grains of 1 cm, at 55.7 MPa.
All crystals stay on the lid, or a quarter of them do.
The solver must give the same speed as a count of melt and crystals.

**How we know the right answer.** The right answer follows from the balance of heat and mass.
Melt and crystals reach the base at the temperature of the cell and end as rock at the solidus. The right speed is the slowest one that

- balances the heat,
- takes no more melt than can rise,
- keeps the given fraction of the crystals.

The heat of the melt is counted down from the liquidus with its heat capacity. The heat of the crystals is counted up from the solidus with theirs.
The count reads temperatures, entropies and heat capacities from the tables by itself. It does not take the [heat of the moving melt](../Explanations/separation_flux.md#the-heat-that-moves-with-the-melt), which the solver uses.
It takes 3 values from the solver, so this comparison does not check them: the largest mass flux of rising melt, the heat that freezing must supply and the density of the cell.

**Why it matters.** The speed sets the thickness of the first crust, and the crust sets how fast the planet loses heat.

![Growth of the lid in mm per year against the melt in the top cell in per cent, for the solver, the count and the heat of the whole interval](../assets/validation/lid_supply_heat.svg#only-light)
![Growth of the lid in mm per year against the melt in the top cell in per cent, for the solver, the count and the heat of the whole interval](../assets/validation/lid_supply_heat_dark.svg#only-dark)

**How to read the plot.** The axes are the melt in the top cell in per cent and the speed of the front in mm/yr, both logarithmic. Solid lines give the solver and circles the count, with one colour for each fraction of crystals that stays. The circles must lie on the lines.
Dashed lines give the solver with `separation_heat = "interval"`, the heat of the whole melting interval. They miss the count.
Below about 4.8% melt too little melt can rise to supply the heat. The cell itself must freeze faster, so the front is fast and slows steeply with more melt. Above it the fraction of crystals that stays sets the speed.

**Known limit.** The count assumes that melt and crystals have the melt fraction and the temperature of the whole top cell. It does not test whether a layer with more melt forms under the lid.
The count is exact only where the heats of melt and crystals add up to the heat of the cell. For this their heat capacities must differ by half of the entropy between solidus and liquidus. The tables of this case meet it within 0.4%. Zalmoxis writes them with the option `melt_heat = "twostate"`. Its default is `"paleos"`.

This misfit counts most where one rule for the speed takes over from the other. There the speed is a small difference of 2 large heats, and it is smaller when fewer crystals stay. In this case the lid grows 0.8% slower than in the count when all crystals stay and 2.8% slower when a quarter stays, in a narrow band around 4.8% melt. A separate test evaluates the formula of the solver for the speed at 40 MPa and 5 W/m². Where the rules switch it is slower than the count by up to

| Melt | All crystals stay | 50% stay | 25% stay | 10% stay |
|---:|---:|---:|---:|---:|
| 2% | 2.0% | 3.3% | 5.9% | 12.8% |
| 5% | 0.6% | 1.1% | 2.2% | 5.1% |
| 14% | 0.2% | 0.3% | 0.6% | 1.5% |

With consistent heat capacities the difference stays below 0.7% from 2% melt on.

**Known limit.** The misfit grows with pressure, so the count is no reference at the base of a thick atmosphere. At 6.6 GPa the heat capacities differ by 23% more than the needed value. A lid that keeps all crystals then grows 2% to 5% slower than in the count over 5% to 20% melt, and 8% to 35% slower where the rules switch. With `melt_heat = "paleos"` the [melt of the PALEOS file](https://proteus-framework.org/Zalmoxis/Explanations/melt_heat.html) has a heat capacity of 2700 J/kg/K, against 1730 J/kg/K here. The difference between melt and crystals is then 3.7 times the needed one. In these cases the solver still conserves the heat of the cell.

??? info "Test details"
    - Reference: heat and mass balance of melt and crystals, solved by bisection, with the tables in `tests/validation/data/lid_supply_heat_tables.npz`.
    - Tolerance: 1% in the speed at 25 melt fractions. In the band from 4.7% to 5% melt, with 121 more fractions, the largest difference is 0.8% when all crystals stay and 2.8% when a quarter stays, each to 0.1 percentage points.
    - Discrimination: the solver with the heat of the whole interval misses the count by 9% to 98%, and by 40% or more from 4% to 20% melt.
    - Test id: `tests/test_lid_supply_heat.py::test_the_solver_grows_the_lid_as_the_count`
    - Command: `pytest tests/test_lid_supply_heat.py -k grows_the_lid --validation-plots`
    - Related tests in `tests/test_lid_supply_heat.py` (no plot):
        - `::test_the_growth_follows_the_count_in_any_consistent_mush` repeats the count for random materials, heat fluxes and fractions, to 1%.
        - `::test_the_growth_equals_a_count_of_melt_and_crystals` compares the law with the count in 60 cases from 3% to 90% melt, to 1%.
        - `::test_the_growth_follows_the_count_where_the_other_limit_takes_over` does this for consistent heat capacities where the rules switch, to 0.7%.
        - `::test_the_misfit_of_the_tables_counts_most_where_the_limits_switch` holds the values of the table above.
        - `::test_the_misfit_of_the_tables_is_larger_at_high_pressure` holds the values at 6.6 GPa.
        - `::test_a_wrong_heat_fails_the_count` shows that 6 wrong heats miss the count by more than 10%.
        - `::test_the_check_refuses_the_heat_of_the_whole_interval` shows that the melt check refuses the speeds of a lid that uses the heat of the whole interval.
    - `tests/test_lid_supply_solver.py::test_the_solver_checks_the_melt_that_the_lid_takes` shows the same inside the solver.

## Growth after the lid closes

**Why this check exists.** The melt flux changes as the top cell cools. An error in the fraction of crystals retained by the lid can change its thickness.

**What it tests.** A column with 160 radial levels has a top cell 1000 m thick.
Rising melt transfers heat to colder rock. All crystals stay on the lid.
From the first state with full cover, the test integrates the front speed with the trapezoidal rule.
It reads the recorded fluxes and enthalpies, so it checks the growth law alone.
The column used `separation_heat = "interval"`, the heat of the whole melting interval, and the test uses the same. [The heat of the melt that rises to the lid](#the-heat-of-the-melt-that-rises-to-the-lid) tests the default `"phase"`.

**How we know the right answer.** The reference comes from a separate integration of the column with a convective flux based on the full temperature drop.
The [viscous limit](../Explanations/surface_lid.md#heat-and-melt-supplied-to-the-crust) has little effect in this interval.
This is a numerical comparison. It cannot establish how well the law describes a planet.

**Why it matters.** A change in the early heat supply can shift the time at which the surface cools.

![Lid thickness against time since full cover for the column and the integrated front](../assets/validation/lid_supply_column.svg#only-light)
![Lid thickness against time since full cover for the column and the integrated front](../assets/validation/lid_supply_column_dark.svg#only-dark)

**How to read the plot.** The line gives the thickness of the reference lid, in metres, against time since full cover, in years.
Circles show selected values from the integration. The test compares all stored ages from 1 to 100 yr. For the same heat fluxes, a front that retains no crystals misses the reference at 100 yr.

**Known limit.** The thickness depends on the [top cell width](../Explanations/surface_lid.md#limits-of-a-supply-estimate).
This comparison cannot distinguish the two convection laws. The separate test `test_convective_fluxes` checks each flux.

??? info "Test details"
    - Reference: the stored column in `tests/validation/data/lid_supply_column.npz`.
    - Tolerance: 1% in thickness from 1 to 100 yr.
    - Test id: `tests/test_lid_supply.py::test_growth_after_closure`
    - Command: `pytest tests/test_lid_supply.py::test_growth_after_closure --validation-plots`

[^cite-deschamps2021]: F. Deschamps, K. Vilella, *[Scaling laws for mixed-heated stagnant-lid convection and application to Europa](https://doi.org/10.1029/2021JE006963)*, Journal of Geophysical Research: Planets, 126, e2021JE006963, 2021. [SciX](https://scixplorer.org/abs/2021JGRE..12606963D/abstract).
[^cite-korenaga2009]: J. Korenaga, *[Scaling of stagnant-lid convection with Arrhenius rheology and the effects of mantle melting](https://doi.org/10.1111/j.1365-246X.2009.04272.x)*, Geophysical Journal International, 179, 154-170, 2009. [SciX](https://scixplorer.org/abs/2009GeoJI.179..154K/abstract).
[^cite-turcotte2014]: D. L. Turcotte, G. Schubert, *[Geodynamics](https://doi.org/10.1017/CBO9780511843877)*, 3rd edition, Cambridge University Press, 2014. [SciX](https://scixplorer.org/abs/2014geod.book.....T/abstract).
