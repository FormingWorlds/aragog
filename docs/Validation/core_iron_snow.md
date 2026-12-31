# Falling iron crystals

## What this page checks

This page checks the model of falling iron crystals in a core with sulfur, `freezing = 'fall'` ([explanation](../Explanations/core_iron_snow.md)): where iron freezes in the core, how large the inner core grows, how much heat the crystals release as the core cools, and how the inner core melts when the core warms. Validation here means that a test runs the code on a case where the right answer is known from another source, and checks that the code gives that answer. The sources are a hand calculation from the sulfur balance, a second program that implements the same rules apart from Aragog, the inner-core model that Aragog uses with `freezing = 'centre'`, the melting point of pure iron on the core profile, and a published energy budget of the core of the Earth. A wrong rule gives a wrong inner-core size and a wrong heat release, and both change how fast the core cools and the heat flow into the mantle. Each case says why the check exists, what it tests, how we know the right answer and why it matters, then shows a plot and the test details.

## The core of the tests

The tests on columns of a few shells are in `tests/test_core_iron_snow.py`. The tests on a cooling core are in `tests/test_core_iron_snow_path.py`, and the same core at 800 shells is in `tests/test_core_iron_snow_slow.py` (slow tier). The 2 warming cases at the end of the page use other cores, given in their sections. The cooling core has a Gaussian density profile and a power-law adiabat:

- central density 12,500 kg/m$^3$ and density length scale 7,200 km;
- core-mantle boundary (CMB) at a radius of 3,480 km and a pressure of 136 GPa;
- thermal expansivity $1.35 \times 10^{-5}$ K$^{-1}$ and specific heat capacity $c_p = 840$ J/(kg K);
- latent heat of iron $7 \times 10^5$ J/kg;
- compositional expansivity of sulfur $\beta_S$ 0.5 in the path tests and 7/13.85 in the slow tests.

The [tutorial](../Tutorials/core_iron_snow.md) uses the default profile (length scale 7,272 km, exact adiabat), so its numbers differ from those of this page.

A separate check of the heat balance uses a pure iron core that a hot mantle heats (`freezing = 'centre'`). Over 2,000 yr, the heat that enters the core must match the increase in its heat content. This interval includes the time after the last solid iron melts. At CVODE tolerances of $10^{-6}$ and $10^{-7}$, the solver runs from the initial state. At $10^{-8}$, it starts at 584.885 yr with a solid radius of about 9 km. Only the interval after the restart tests the current solver at this tolerance. The test checks the flux and latent heat over this interval and reconstructs the full heat budget with the stored heat integrals.

Run `pytest -o "addopts=" tests/test_core_warming_solver.py` with the SPIDER test tables. The relative flux limits are $1.4 \times 10^{-3}$, $9.7 \times 10^{-5}$ and $8.8 \times 10^{-5}$, respectively. The relative limits for the heat content change and the latent heat are $10^{-9}$ and $10^{-6}$.

## The rule on a column of 7 shells

**Why this check exists.** A layer of crystallising liquid could reach too far down or not far enough, and the inner core would then take the wrong mass of iron.

**What it tests.** A column of 7 shells with masses 1, 10, 1, 1, 1, 1 and 1. Shell 0 is inner core, shell 1 a zone at its freezing composition $F = 0.031$, and shells 2 to 6 hold liquid with sulfur mass fraction $x = 0.02$. The freezing compositions of shells 1 to 6 fall outward at shells 4 and 6. The code must end with $x = 0.031$ in shells 1 to 4, $x = 0.040$ in shells 5 and 6, and an inner core of $104/31$.

**How we know the right answer.** The sulfur balance, by hand. Shells 5 and 6 end at the $F$ of their peak, 0.040, and the liquid below them at 0.031. The rest of the mass is inner core: $16 - 2 - (0.41 - 0.08)/0.031 = 104/31$ ([worked example](../Explanations/core_iron_snow.md#a-worked-example-on-7-shells)).

**Why it matters.** This column separates the rule from a simpler one, in which the layer reaches through the whole liquid run. That rule gives an inner core of $6 - 0.1/0.031 \approx 2.77$, 0.58 less.

![Sulfur mass fraction of shells 1 to 6: start, freezing composition, end state of Aragog and end state from the sulfur balance.](../assets/validation/core_iron_snow_seven_shells.svg#only-light)
![Sulfur mass fraction of shells 1 to 6: start, freezing composition, end state of Aragog and end state from the sulfur balance.](../assets/validation/core_iron_snow_seven_shells_dark.svg#only-dark)

**How to read the plot.** The x axis is the shell number, and the y axis is the sulfur mass fraction. Each shell has 4 marks: the start (squares; 0.031 in the zone of shell 1, 0.02 above it), its freezing composition $F$ (triangles), and the end state of the code (dots) and of the sulfur balance (bars). The test asserts the dots and the inner core. A pass puts each dot on its bar.

??? info "Test details"
    - Reference: sulfur balance, by hand.
    - Tolerance: $x$ to $1.02 \times 10^{-13}$; the inner core to $6.6 \times 10^{-12}$, the iron that 2 shells move when they end $1.02 \times 10^{-13}$ below $F$.
    - Test id: `tests/test_core_iron_snow.py::test_layer_reaches_down_to_its_peak` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_iron_snow.py -k layer_reaches_down_to_its_peak`

## Columns against a separate implementation

**Why this check exists.** The rules have many branches. A branch can act in the wrong order and end in another state that also has no cold liquid.

**What it tests.** 3 columns of 4 shells of equal mass at $x = 0.02$, picked from 10,000 columns with $F$ drawn at random between 0 and 0.04: column 200 (3 zones over a liquid shell that holds more sulfur than its $F$), column 7540 (a peak that freezes and gives way to the next one) and column 8720 (a column that needs more than 600 passes). The end state of the code must equal that of a separate implementation.

**How we know the right answer.** A separate implementation of the rule text, written apart from Aragog. Its end states of the 3 pinned columns are the reference of the test.

**Why it matters.** The rules can act in many orders, and random patterns of $F$ set up orders that a hand-made column does not.

![End states of 3 random columns of 4 shells: freezing composition, end state of the separate implementation and of Aragog.](../assets/validation/core_iron_snow_random_columns.svg#only-light)
![End states of 3 random columns of 4 shells: freezing composition, end state of the separate implementation and of Aragog.](../assets/validation/core_iron_snow_random_columns_dark.svg#only-dark)

**How to read the plot.** Each panel is one column, with the shell number on the x axis and the sulfur mass fraction on the y axis. Triangles show the freezing composition $F$, dots the end state of Aragog, and bars the end state of the separate implementation. A solid shell has no liquid, so it has no dot. The inner cores are 0, 1 and 1.0042 shell masses. A pass puts each dot on its bar; the largest difference is $4.5 \times 10^{-14}$.

??? info "Test details"
    - Reference: separate implementation of the rule text; end states stored in the test.
    - Tolerance: $10^{-11}$ in the inner core and in $x$; the kinds of shell must be equal.
    - Test id: `tests/test_core_iron_snow.py::test_random_columns_match_a_separate_implementation` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_iron_snow.py -k random_columns`

## The front of a core that freezes from the centre

**Why this check exists.** Where $F$ falls outward through the liquid, iron freezes only at the inner-core boundary. The shell rules must then give the same front as a single freezing front, or the inner core grows at the wrong rate.

**What it tests.** The Gaussian Earth-like core of 160 shells, cooled 100 K from its first crystals, with 0.01, 0.1 and 1 wt% S. At each step where $F$ falls outward, the position of the inner-core boundary, in shells, must match the single front.

**How we know the right answer.** The single front: the inner core takes iron until the liquid above it, with all the sulfur, reaches the $F$ of the boundary shell. The test computes this front on the same shells, with code written apart from the module.

**Why it matters.** A core with little sulfur freezes from the centre. In that case `'fall'` must agree with the bottom-up growth of the standard model.

![Inner-core boundary of the shell rules and of the single front, in shells, against cooling, for 3 sulfur contents.](../assets/validation/core_iron_snow_single_front.svg#only-light)
![Inner-core boundary of the shell rules and of the single front, in shells, against cooling, for 3 sulfur contents.](../assets/validation/core_iron_snow_single_front_dark.svg#only-dark)

**How to read the plot.** The x axis is the cooling of the CMB below the first crystals, and the y axis is the inner-core boundary in shells. Lines show the shell rules. Circles show the single front, every tenth step. All 200 steps of each run are compared. The largest difference is $1.6 \times 10^{-12}$ shells, far below the tolerance of 0.02 shells, so the circles sit on the lines. The 2 smallest sulfur contents give almost the same front.

??? info "Test details"
    - Reference: single freezing front, computed shell by shell in the test.
    - Tolerance: 0.02 shells; a front that freezes whole shells only misses it.
    - Test id: `tests/test_core_iron_snow_path.py::test_single_front_where_the_freezing_composition_falls_outward` (smoke tier)
    - Command: `pytest -o "addopts=" tests/test_core_iron_snow_path.py -k single_front`

## Pure iron against the inner core at the centre

**Why this check exists.** Without sulfur, the shell model must grow the same inner core as the standard model. The rules freeze whole shells, so only the surface between the shell centres can follow the standard model at every step.

**What it tests.** The same core of 160 shells with 0 and $10^{-4}$ wt% S, cooled 100 K. The rules freeze a shell at the $F$ of its centre, so their inner core grows in steps of 1 shell. Aragog puts the surface of the inner core between the shell centres, where the liquid on it is on its liquidus. At each step, this surface must lie within 0.005 shells of the boundary of the `'centre'` model, and the shells of the rules within 1 shell. The test builds the shell model directly: a run configured with pure iron and `freezing = 'fall'` uses the `'centre'` model.

**How we know the right answer.** The `'centre'` model finds the inner-core boundary as the radius where the adiabat crosses the melting curve, on the continuous profile ([core boundary condition modes](../Explanations/core_bc.md#inner-core-growth-and-the-melting-curve)).

**Why it matters.** It ties the new mode to the inner-core model that the other core validation cases check, so that both modes start from the same physics. Both sides use the shell masses and the temperatures of the steps, so this case does not check those inputs.

![Inner-core boundary in shells against cooling for both models with pure iron, and the difference of the surface and of the shells of the rules.](../assets/validation/core_iron_snow_pure_iron_front.svg#only-light)
![Inner-core boundary in shells against cooling for both models with pure iron, and the difference of the surface and of the shells of the rules.](../assets/validation/core_iron_snow_pure_iron_front_dark.svg#only-dark)

**How to read the plot.** The x axis is the cooling below the first crystals in K. The top panel shows the inner-core boundary of both models in shells for pure iron; it passes 71 shells at 100 K. The lower panel shows the difference from the `'centre'` model. The rules hold the boundary at a shell edge until the next shell freezes, so their difference saws between $-0.5$ and $0.5$ shells. The surface follows the `'centre'` model; its largest difference is 0.0011 shells, for both sulfur contents.

??? info "Test details"
    - Reference: inner-core boundary of `freezing = 'centre'` on the continuous profile.
    - Tolerance: 0.005 shells for the surface and 1 shell for the rules, at every step; the front must pass 40 shells.
    - Test id: `tests/test_core_iron_snow_path.py::test_pure_iron_front_against_the_present_model` (smoke tier)
    - Command: `pytest -o "addopts=" tests/test_core_iron_snow_path.py -k pure_iron_front`

## An Earth-like core with 1 wt% S

**Why this check exists.** With sulfur, the composition of the liquid changes while the inner core grows. An error in the sulfur of the liquid, or in the step from one shell to the next, would put the inner-core boundary at the wrong radius.

**What it tests.** The Earth-like core with 1 wt% S and 400 shells, cooled 150 K. On this profile the core freezes from the centre, and the `'centre'` model with all sulfur rejected into the liquid ($D_S = 0$) applies. On the default profile of the tutorial, the first crystals of a core with 1 wt% S form 1,255 km from the centre, 5 K above the onset at the centre, so this comparison needs the profile of this page. Wherever the inner core spans 20 shells or more, the radii of the 2 models must agree to $10^{-5}$.

**How we know the right answer.** The `'centre'` model with $D_S = 0$, the same physics on the continuous profile.

**Why it matters.** The growth of the inner core sets the latent heat that the core gives to the mantle. A boundary that moves in steps of 1 shell gives this heat in pulses, and a solver step can miss a pulse.

![Inner-core radius against cooling for both models, and their relative difference.](../assets/validation/core_iron_snow_earth_inner_core.svg#only-light)
![Inner-core radius against cooling for both models, and their relative difference.](../assets/validation/core_iron_snow_earth_inner_core_dark.svg#only-dark)

**How to read the plot.** The x axis is the cooling below the first crystals in K. The top panel shows the inner-core radius of both models; at 150 K it is 1,895.3 km in both. The lower panel shows the relative difference on a log scale where the inner core spans 20 shells or more, 298 steps, of which every third is drawn; a difference below $10^{-7}$ is drawn at $10^{-7}$. The largest difference of the surface is $2.4 \times 10^{-6}$. The shells of the rules alone are up to 1.28 % off, at the smallest radii.

??? info "Test details"
    - Reference: `freezing = 'centre'` with $D_S = 0$.
    - Tolerance: $10^{-5}$ in radius where the inner core spans 20 shells or more. For contrast, the largest difference of the shells of the rules must lie between 1 % and 1.9 %.
    - Test id: `tests/test_core_iron_snow_path.py::test_earth_inner_core_radius_against_the_present_model` (smoke tier)
    - Command: `pytest -o "addopts=" tests/test_core_iron_snow_path.py -k earth_inner_core_radius`

## The full path against an independent program

**Why this check exists.** Over thousands of steps, a small fault in one rule adds up and moves the inner core and the heat. The short columns above do not show such a drift.

**What it tests.** The Earth-like core with 800 shells and 2 and 3 wt% S, cooled 400 K in steps of 0.125 K. At each kelvin, the inner core and the heat of the shell rules must agree with an independent program, which freezes whole shells too. A run uses the surface between the shell centres instead, which that program does not have. So the test also compares the inner core and the heat of this surface with the program, with a wider tolerance, and its inner core must lie within half the mass of the largest shell of that of the rules. The heat is the heat per kg of core that the core loses from the first crystals on: the secular heat $c_p \sum_i \Delta m_i a_i \, \Delta T_\mathrm{cmb} / M$ plus the latent and gravitational heat of the crystals.

**How we know the right answer.** A second program implements the rule text apart from Aragog. It reads the shell masses, potentials, adiabat ratios and freezing compositions that Aragog exports, and steps the same grid. So this case checks the rules, not these inputs. Its output is stored in `tests/validation/data/core_iron_snow_independent.csv`, with the command and the SHA-256 checksums of the program and its input in the header.

**Why it matters.** The heat that the crystals release changes how fast a core with sulfur cools, and so how much heat the mantle receives from below while the inner core grows.

![Inner core against cooling for 2 wt% S from Aragog and the independent program, and the differences of the shell rules and of the surface of a run.](../assets/validation/core_iron_snow_independent_2wt.svg#only-light)
![Inner core against cooling for 2 wt% S from Aragog and the independent program, and the differences of the shell rules and of the surface of a run.](../assets/validation/core_iron_snow_independent_2wt_dark.svg#only-dark)

![Inner core against cooling for 3 wt% S from Aragog and the independent program, and the differences of the shell rules and of the surface of a run.](../assets/validation/core_iron_snow_independent_3wt.svg#only-light)
![Inner core against cooling for 3 wt% S from Aragog and the independent program, and the differences of the shell rules and of the surface of a run.](../assets/validation/core_iron_snow_independent_3wt_dark.svg#only-dark)

**How to read the plot.** The x axis is the cooling below the first crystals in K. The top panel shows the inner core as a fraction of the core mass $M$. The other panels show the absolute difference from the independent program on a log scale, the largest one in each 10 K: the inner core as a fraction of $M$ in the middle, and the heat as a fraction of the heat at the bottom. Each has 1 curve for the shell rules and 1 for the surface that a run uses, each with its tolerance in the same colour (dashed for the rules, dotted for the surface). A pass keeps each curve below the line of its colour. A difference below $10^{-9}$ is drawn at $10^{-9}$, because the round-off of the 2 programs differs between machines. The curves of the rules lie at this floor. The largest differences are:

| | Shell rules, inner core | Shell rules, heat | Surface of a run, inner core | Surface of a run, heat |
|---|---|---|---|---|
| 2 wt% S | $1.25 \times 10^{-12}$ | $3.2 \times 10^{-11}$ | $1.45 \times 10^{-5}$ | $6.0 \times 10^{-4}$ |
| 3 wt% S | $7.34 \times 10^{-13}$ | $6.9 \times 10^{-12}$ | $2.78 \times 10^{-6}$ | $1.1 \times 10^{-5}$ |

The inner core is given as a fraction of $M$ and the heat as a relative difference. The table gives rounded maxima from one run. For 2 wt% S, both maxima for the shell rules occur at a single temperature, 15 K below the first crystals. The agreement near round-off holds for the rules only. The surface differs because it grows without the steps of whole shells; with 2 wt% S the difference in heat is largest 8 K below the first crystals, where the inner core is a thousandth of $M$. Where zones lie on the inner core, the run uses the inner core of the rules: with 2 wt% S, both curves lie at the floor from about 85 K on. The 2 codes label some shells differently: Aragog keeps a peak at the base of its liquid run liquid where the program holds it as a zone. The test compares the inner core and the heat.

??? info "Test details"
    - Reference: independent program of the rule text, `tests/validation/data/core_iron_snow_independent.csv`.
    - Tolerance, at each of 400 kelvins: $10^{-6}$ of the core mass in inner core and $10^{-5}$ relative in heat for the shell rules; $2 \times 10^{-5}$ and $10^{-3}$ for the surface of a run. At each step, the inner core of the surface lies within half the mass of the largest shell of that of the rules.
    - Test id: `tests/test_core_iron_snow_slow.py::test_path_matches_the_independent_program` (slow tier)
    - Command: `pytest -o "addopts=" -m slow tests/test_core_iron_snow_slow.py -k independent_program`

## A core with sulfur that warms

**Why this check exists.** A core that heats up again must melt its inner core at the right temperature and take back the latent heat. A code that melts the inner core at the temperature where it froze, or that leaves the latent heat out, would warm the core at the wrong rate.

**What it tests.** An Earth-like core with 1 wt% S and 200 shells cools 60 K below its first crystals and then warms until no solid is left. Its central density is 13,000 kg/m$^3$, its density length scale 8,000 km, its thermal expansivity $1.3 \times 10^{-5}$ K$^{-1}$ and its specific heat capacity 850 J/(kg K), with a latent heat of $7.5 \times 10^5$ J/kg and $\beta_S = 0.8$. Its CMB lies at 3,480 km and 136 GPa. The solid must stay unchanged until pure iron melts at the surface of the inner core. Above that temperature, the solid must be the iron that lies inside the radius $r$ where $T_\mathrm{Fe}(P(r)) = a(r) \, T_\mathrm{cmb}$. Here $T_\mathrm{Fe}$ is the melting point of pure iron, and $a(r)$ is the ratio of the adiabatic temperature to the temperature $T_\mathrm{cmb}$ of the core-mantle boundary. The core must take the secular heat plus the latent heat of the melt.

**How we know the right answer.** The test finds the radius from the pressure, the adiabat and the melting curve of the continuous profile, without the shells. The mass inside this radius gives the solid and the latent heat.

**Why it matters.** The heat that the melting inner core takes slows the warming of the core, and so changes the heat flow into the mantle.

![Inner core and heat taken against the core temperature for a core with 1 wt% S that cools and warms again.](../assets/validation/core_melt_sulfur_cycle.svg#only-light)
![Inner core and heat taken against the core temperature for a core with 1 wt% S that cools and warms again.](../assets/validation/core_melt_sulfur_cycle_dark.svg#only-dark)

**How to read the plot.** The x axis is the temperature of the core-mantle boundary in K. The top panel shows the inner core as a fraction of the core mass $M$. Dashed: the inner core that grows while the core cools. Solid: the core that warms; the flat part is the interval in which nothing melts. Circles: the solid from the profile functions, which the test asserts. The lower panel shows the heat that the core takes from its lowest temperature on, in $10^{28}$ J, and the dotted line leaves out the latent heat. A pass puts the circles on the solid lines.

??? info "Test details"
    - Reference: melting point of pure iron on the profile functions, by root finding.
    - Tolerance: the solid to $10^{-3}$ of the largest inner core, and unchanged bit for bit below the melting temperature; the heat to $10^{-3}$.
    - Test id: `tests/test_core_melt_layer.py::test_a_core_with_sulfur_melts_back_on_the_melting_point_of_iron` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_melt_layer.py -k melts_back`

## A published Earth core run backward

**Why this check exists.** The melting of an inner core must take as much heat as its growth released. The growth of the inner core of the Earth is published, so the same core run backward is a published case of melting.

**What it tests.** The Earth core of Nimmo (2015a)[^cite-nimmo2015a] with its present inner core and the default `freezing = 'centre'`. A constant heat flow of 10 TW into the core warms it until the inner core is gone. Then 10 TW out of the core cools it for the same time.

**How we know the right answer.** Table 5 of the chapter gives the heat from the first solid to today, $23 \times 10^{28}$ J, and the time, 0.73 Gyr. It also gives the secular, latent and gravitational parts of the heat.

**Why it matters.** This ties the melting of the inner core to published energies. The melting of a core with sulfur uses the same latent heat term.

![Core temperature and inner-core radius against time for 10 TW into the core and then 10 TW out of it.](../assets/validation/core_melt_earth_backward.svg#only-light)
![Core temperature and inner-core radius against time for 10 TW into the core and then 10 TW out of it.](../assets/validation/core_melt_earth_backward_dark.svg#only-dark)

**How to read the plot.** The x axis is the time from today in Gyr, first with 10 TW into the core (solid) and then with 10 TW out of it (dashed). The top panel shows the temperature of the core-mantle boundary in K, the lower panel the radius of the inner core in km. The square is the published time without an inner core, and the circle is the radius of the inner core today, 1,220 km. A pass puts the end of the solid line within 5 % of the time of the square, and the dashed line ends at the radius where the solid line starts.

??? info "Test details"
    - Reference: Nimmo (2015a), Table 5, p. 46.
    - Tolerance: 5 % in time and total heat; 6 % (secular), 2 % (latent) and 2 % (gravitational) in the parts; the return to $10^{-3}$ K and 10 m.
    - Test id: `tests/test_core_warming.py::test_the_published_earth_core_run_backward` (unit tier)
    - Command: `pytest -o "addopts=" tests/test_core_warming.py -k run_backward`

[^cite-nimmo2015a]: F. Nimmo, *[Energetics of the Core](https://doi.org/10.1016/b978-0-444-53802-4.00139-1)*, in G. Schubert (ed.), Treatise on Geophysics, 2nd edition, Elsevier, 8, ch. 8.02, 27-55, 2015.
