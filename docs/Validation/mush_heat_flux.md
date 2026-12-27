# Heat flux of a mush

## What this page checks

This page checks how much heat eddies carry through a mush, a layer where melt and crystals are in the same place.
Validation here means that we run the code on a column where we know the right answer from thermodynamics or from a published formula, and check that the code gives that answer.
If this part were wrong, a magma ocean would lose its heat at the wrong rate, and it would freeze too early or too late.
4 cases run the column with convection alone and again with the mixing flux of Bower et al. (2018)[^cite-bower2018] Eq. 9 added. That flux counts the latent heat a second time, so the first run must pass and the second one must fail by a wide margin. A fifth case checks columns of melt and of solid away from the phase boundaries, where the mixing flux must change nothing.
Each case below says why the check exists, what it tests, how we know the right answer and why it matters. The first 4 cases also have a plot. The final case uses the equations of the SPIDER notes directly and has its own plot.

## The column of the first 5 cases

- The column is the mantle of an Earth-size planet, from 5 to 142 GPa. Its bottom is the core-mantle boundary.
- The equation of state is a part of the PALEOS tables of MgSiO$_3$ (Attia et al. (2026)[^cite-attia2026]), stored in `tests/validation/data/paleos_mush_cut.npz`.
- The entropy starts at 3500 J kg$^{-1}$ K$^{-1}$. There the column is a mush at each pressure, with a melt fraction $\phi$ from 0.65 at 5 GPa to 0.22 at 142 GPa.
- Conduction, separation of melt and crystals, and the floor of the eddy diffusivity are off. So only eddies move heat.
- The switch from solid-like to liquid-like flow is at a melt fraction of 0.02. So the whole mush flows like a liquid.
- The mesh has 20, 40 or 80 cells. The plots show 40 cells, unless the $x$ axis is the number of cells.

The law of the first 4 cases is $F = -\rho\,T\,\kappa\,\partial S/\partial r$, with $S$ the entropy of melt plus crystals ([The heat flux of a mush](../Explanations/mush_heat_flux.md)). The setting `energy.mixing = false` gives this law, and `true` adds the mixing flux.

- $r$ is the radius (m), $\kappa$ the eddy diffusivity (m$^2$ s$^{-1}$), $\rho$ the density (kg m$^{-3}$) and $T$ the temperature (K).
- $S_\mathrm{sol}$ and $S_\mathrm{liq}$ are the entropies of the solidus and of the liquidus (J kg$^{-1}$ K$^{-1}$).
- $A = \phi\,\mathrm{d}S_\mathrm{liq}/\mathrm{d}r + (1 - \phi)\,\mathrm{d}S_\mathrm{sol}/\mathrm{d}r$ is the change of the entropy along $r$ at a constant melt fraction. $A$ is negative in this column.

## A closed column becomes uniform and never loses entropy

**Why this check exists.** Stirring evens out differences. If the flux law counted a part of the heat 2 times, stirring would build up differences instead, and the column would unmix itself.

**What it tests.** The column is closed: no heat enters or leaves. Eddies stir it for 10 kyr with a fixed $\kappa = 10^6$ m$^2$ s$^{-1}$. At the start the entropy falls upward by 2.6 to 2.7 J kg$^{-1}$ K$^{-1}$ over the column. Aragog gives the heat flux at each face. The test turns it into the change of the entropy of each cell and does the time steps itself, with the mass and the pressure of each cell fixed. It checks 4 things:

1. At the end the entropy of all cells is the same to $10^{-3}$ J kg$^{-1}$ K$^{-1}$.
2. The total entropy never falls by more than $10^{-6}$ J kg$^{-1}$ K$^{-1}$ from one output time to the next, and it ends more than 0.1 J kg$^{-1}$ K$^{-1}$ higher.
3. The enthalpy stays the same to $10^{-2}$ J kg$^{-1}$. The enthalpy change of a cell is the integral of $T\,\mathrm{d}S$ at its pressure.
4. The entropy differences shrink at the rate of the slowest decay mode, to 1 %. The test builds the diffusion equation of the cells from the masses, the densities and the temperatures, and takes this rate from its eigenvalues. It does not use the flux of the code there.

**How we know the right answer.** The second law of thermodynamics: a closed column cannot lose entropy. Stirring with a fixed $\kappa$ is diffusion of the entropy, so the column ends with 1 entropy at all depths. No material property enters these 2 answers. The decay rate does depend on the material.

**Why it matters.** While a magma ocean freezes, a large part of it is mush for a long time. A law that breaks the second law there gives a wrong profile, and so a wrong heat flow at the surface.

![Entropy change of each cell against pressure after 10 kyr, and entropy change of the column against time, for convection alone and with the mixing flux](../assets/validation/mush_closed_column.svg#only-light){ width="100%" }
![Entropy change of each cell against pressure after 10 kyr, and entropy change of the column against time, for convection alone and with the mixing flux](../assets/validation/mush_closed_column_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Left: the change of the entropy $\Delta S$ of each cell after 10 kyr against its pressure in GPa; the surface is at the top. Right: the change of the entropy of the whole column, per kilogram, against time in years. Both changes are in J kg$^{-1}$ K$^{-1}$. Solid lines are convection alone, dashed lines are with the mixing flux. A pass on the right is a solid line that does not fall. The solid line on the left spans only 2.7 J kg$^{-1}$ K$^{-1}$: it is the slope of the start, which stirring removes. The final spread of the entropy is a check of its own and is not in the plot. With the mixing flux the cells end 210 J kg$^{-1}$ K$^{-1}$ apart, and the column loses 9.5 J kg$^{-1}$ K$^{-1}$. No process in the model could pay for that loss.

??? info "Test details"
    - Reference: second law of thermodynamics; uniform entropy as the end state of a stirred closed column; decay rate from the eigenvalues of the diffusion equation of the cells, built in the test.
    - Tolerance: spread below $10^{-3}$ J kg⁻¹ K⁻¹ (measured 0); entropy change per output step above $-10^{-6}$ J kg⁻¹ K⁻¹ (measured $-2.1 \times 10^{-9}$ or higher; rise over the run 0.13); enthalpy to $10^{-2}$ J kg⁻¹ (measured $4 \times 10^{-7}$ or less); decay rate to 1 % (measured 0.051 % or less, at 47 yr⁻¹).
    - The enthalpy is $\int T\,\mathrm{d}S$ from the temperature table, the heat that the energy equation of Aragog moves. It is not the enthalpy table of the EOS.
    - Discrimination: with the mixing flux on, the spread must exceed 100 J kg⁻¹ K⁻¹ (measured 189, 210 and 229 on 20, 40 and 80 cells) and the entropy must fall by more than 1 J kg⁻¹ K⁻¹ (measured 9.4, 9.5 and 9.6).
    - Test id: `tests/test_mush_heat_flux_validation.py::test_a_closed_mush_relaxes_to_uniform_entropy`
    - Command: `pytest tests/test_mush_heat_flux_validation.py -k closed_mush` (add `--validation-plots` to write the plot pair)

## The entropy gradient of a heated column

**Why this check exists.** A mush under a heat flow has 1 entropy gradient that carries this flow. A wrong flux law gives a profile that is too steep or too flat, and the temperature at the base of the mush is then wrong.

**What it tests.** The column carries a fixed heat flow, $10^4$ or $10^6$ W m$^{-2}$ at the top, in a steady state. The eddy diffusivity comes from the mixing-length law of a run. The test compares $\partial S/\partial r$ at each inner face with the convective law, solved for the gradient in 2 forms. Form 1 uses the thermal expansivity and the heat capacity of Aragog. Form 2 uses the densities of melt and solid, as printed by Zhang & Rogers (2022)[^cite-zhangrogers2022] in Eq. B21 and B30 of [their preprint](https://arxiv.org/abs/2208.06523).

**How we know the right answer.** For convection alone and without the onset law, the gradient follows by hand from $F = \rho\,T\,l^2\,(g\,a/16)^{1/2}\,x^{3/2}$, with $x = -\partial S/\partial r$, the mixing length $l$ and the gravity $g$. The factor $a$ says how much lighter a parcel becomes with its entropy:

- **Form 1** takes $a = \alpha\,T/c_p$, with the thermal expansivity $\alpha$ and the heat capacity $c_p$. The test adds the [onset law](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient) of Aragog before it solves for $x$.
- **Form 2** takes $a = \rho\,(1/\rho_\mathrm{liq} - 1/\rho_\mathrm{sol})/(S_\mathrm{liq} - S_\mathrm{sol})$, from the densities $\rho_\mathrm{liq}$ of the melt and $\rho_\mathrm{sol}$ of the solid. It uses the equation as it stands.

**Why it matters.** The gradient sets how much hotter than an adiabat the base of a mush is. This decides when the base freezes.

![Entropy gradient against pressure in a column that carries 1 MW per square metre, for convection alone, with the mixing flux and for the formula of Zhang & Rogers](../assets/validation/mush_imposed_flux.svg#only-light){ width="85%" }
![Entropy gradient against pressure in a column that carries 1 MW per square metre, for convection alone, with the mixing flux and for the formula of Zhang & Rogers](../assets/validation/mush_imposed_flux_dark.svg#only-dark){ width="85%" }

**How to read the plot.** The $x$ axis is $-\partial S/\partial r$ in J kg$^{-1}$ K$^{-1}$ m$^{-1}$ on a logarithmic scale; the $y$ axis is the pressure in GPa, with the surface at the top. The top flux is $10^6$ W m$^{-2}$. The solid line is form 2. Circles are the code with convection alone, squares are the code with the mixing flux. A pass is circles within 15 % of the line. The check of form 1 to $10^{-6}$ is not in the plot. The squares are up to 1800 times too steep. Near the base they come close to the line, because $A$ is almost 0 there and the mixing flux has little effect.

**Known limit.** The check that the run with the mixing flux fails is weak at one depth. The test asks that every face misses form 1 by more than 1 %. The gradient with the mixing flux crosses form 1 near the base, where $A$ is small. On 80 cells the face at 137 GPa misses by only 1.6 %, and the next smallest miss is 19 %. With another starting entropy, a face can lie closer to the crossing and miss by less than 1 %. The second check does not have this weakness: the median gradient is 165 to 191 times form 2, against a limit of 5 times.

??? info "Test details"
    - Reference: the convective law of Aragog solved for the gradient (form 1); Zhang & Rogers (2022) Eq. B21 and B30 (form 2).
    - Tolerance: form 1 to $10^{-6}$ at both heat flows (measured $2 \times 10^{-9}$ or less); form 2 to 15 % at $10^6$ W m⁻² (measured $-0.4$ to $+11.7$ %). At $10^4$ W m⁻² form 2 is not asserted, because the onset law of Aragog acts there and form 2 does not have it (the gradient is 1.01 to 1.70 times form 2).
    - Discrimination: with the mixing flux on, at $10^6$ W m⁻², the median gradient must exceed 5 times form 2 (measured 191, 186 and 165 times on 20, 40 and 80 cells), and every face must miss form 1 by more than 1 % (smallest miss 31 %, 19 % and 1.6 %).
    - The steady state: the test finds the entropy of one cell after the other, so that each face carries its share of the heat flow to $10^{-6}$. The heat flows at the 2 ends are the boundary conditions of the run, so no cell gains or loses heat. The entropy of the middle cell follows from the heat content of the column, which is that of the uniform start. The heat that is left over, divided by the sum of mass times temperature, is below 0.1 J kg⁻¹ K⁻¹.
    - Test id: `tests/test_mush_heat_flux_validation.py::test_the_gradient_of_a_heated_mush_is_that_of_convection_alone`
    - Command: `pytest tests/test_mush_heat_flux_validation.py -k heated_mush` (add `--validation-plots` to write the plot pair)

## The heat that 2 parcels carry

**Why this check exists.** The law stands for parcels that change places. If the code carried more heat than the parcels bring, it would move energy that no parcel has.

**What it tests.** We take 2 parcels, one from below a face and one from above it, and let them change places. Their distance is 200, 100, 50, 25 or 12.5 km, with the face in the middle. A face is left out where a parcel would start outside the column. Each parcel keeps its entropy and takes the pressure of the face. The difference of their enthalpies there, per distance, times $\rho\,\kappa$, is a heat flux. The test compares it with the flux of the code at $\kappa = 10^6$ m$^2$ s$^{-1}$, for a gradient $\partial S/\partial r$ of $-10^{-4}$, $-10^{-5}$ and $+10^{-5}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$, and for a column with 1 entropy (an isentrope).

**How we know the right answer.** At a fixed pressure the enthalpy difference of 2 parcels in equilibrium is the integral of $T\,\mathrm{d}S$. The test takes this integral from the temperature table. It uses no flux law. In these tables $T$ changes linearly with $S$ inside the mush, so the answer does not depend on the distance. On an isentrope both parcels arrive with the enthalpy of their surroundings, so the flux must be 0, although their melt fractions differed at the start.

**Why it matters.** A mush that convects well is almost an isentrope. An error of the flux there acts on nearly the whole mush.

![Flux on an isentrope against pressure, and miss of the flux against the distance between the parcels, for convection alone and with the mixing flux](../assets/validation/mush_two_parcels.svg#only-light){ width="100%" }
![Flux on an isentrope against pressure, and miss of the flux against the distance between the parcels, for convection alone and with the mixing flux](../assets/validation/mush_two_parcels_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Left: the flux on an isentrope, divided by $\rho\,\kappa\,T\,|A|$, against pressure in GPa. This unit is the size of the latent heat terms. Right, on logarithmic axes: the largest relative miss of the flux against the distance between the parcels in km, for a gradient of $-10^{-5}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$. Circles and the solid line are convection alone, squares and dashed lines are with the mixing flux. A pass is a line at 0 on the left, and circles below $10^{-3}$ on the right. With the mixing flux, the flux misses by about 120 times its size at this small gradient. The point at 200 km is lower, because the faces near the ends of the column are left out there. The isentrope then carries heat downward at about 1 unit.

??? info "Test details"
    - Reference: the enthalpy that 2 parcels in melt-solid equilibrium exchange, from $\int T\,\mathrm{d}S$ on the tables.
    - Tolerance: 0.1 % at each distance (measured 0.0065 % or less on 20, 40 and 80 cells); on an isentrope below $10^{-6}$ of $\rho\,\kappa\,T\,|A|$ (measured exactly 0).
    - Discrimination: with the mixing flux on, the largest miss must exceed 10 % (measured 460 % or more), and the isentrope must carry less than $-0.5\,\rho\,\kappa\,T\,|A|$ on each face (measured $-1.15$ to $-0.78$; this is 59 MW m⁻² to 9.5 GW m⁻² downward on 40 cells).
    - Test id: `tests/test_mush_heat_flux_validation.py::test_the_mush_flux_is_the_enthalpy_that_two_parcels_carry`
    - Command: `pytest tests/test_mush_heat_flux_validation.py -k two_parcels` (add `--validation-plots` to write the plot pair)

## A small change does not grow

**Why this check exists.** Heat that flows down a gradient evens it out. If the flux fell while the gradient became steeper, small changes would grow. The answer of a run would then depend on its mesh and on rounding errors.

**What it tests.** The column convects with the mixing-length $\kappa$ at a small gradient, $\partial S/\partial r = -10^{-6}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$. The test changes the entropy of each cell by $10^{-3}$ J kg$^{-1}$ K$^{-1}$ in turn and takes the change of all rates. These changes form a matrix for the column at one instant. Each eigenvector is a pattern of changes, and its eigenvalue is the rate at which the pattern grows (above 0) or decays (below 0). One pattern is nearly the same change of all cells, and it can change slowly. The test checks that every other pattern decays.

**How we know the right answer.** A flux that rises with $-\partial S/\partial r$ is diffusion, and diffusion damps every uneven pattern. The difference of 2 cells can still grow for a short time, while the patterns that make it up decay. Diffusion does not act on a change that is the same in all cells. Such a change grows or decays only slowly, with the material properties. A flux that falls with $-\partial S/\partial r$ is diffusion with a negative sign. Its growth rate is 4 times larger for half the cell size.

**Why it matters.** 2 runs of one planet that differ only in rounding must give the same history. A finer mesh must give a better answer, not a faster growing error.

![Fastest growth rate against the number of cells for convection alone and with the mixing flux, with a line of slope 2](../assets/validation/mush_growth_rate.svg#only-light){ width="80%" }
![Fastest growth rate against the number of cells for convection alone and with the mixing flux, with a line of slope 2](../assets/validation/mush_growth_rate_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The $x$ axis is the number of cells, on a logarithmic scale. The $y$ axis is the growth rate per year; it is linear between $-1$ and 1 and logarithmic above. Circles are convection alone, squares are with the mixing flux. The dotted line shows the slope 2 of a diffusion with a negative sign; only its slope matters, not its height. The plot shows only the fastest pattern. For the circles this is the nearly uniform change, and a pass is circles between $-1$ and 1 per year. The decay of the other patterns is a check of its own. The squares follow the dotted line: a change grows by a factor e in 17 s on 20 cells and in about 1 s on 80 cells.

??? info "Test details"
    - Reference: sign of the diffusion operator; growth proportional to the square of the number of cells for a negative diffusivity.
    - Tolerance: growth or decay below 1 yr⁻¹ on 20, 40 and 80 cells (measured a decay of 0.0004 yr⁻¹ or less), and this pattern is uniform to 1 % (measured 0.007 %). Every other pattern decays faster than 10 yr⁻¹ (measured 110, 94 and 84 yr⁻¹ or faster).
    - Discrimination: with the mixing flux on, growth above $10^5$ yr⁻¹ (measured $1.9 \times 10^6$, $8.0 \times 10^6$ and $3.3 \times 10^7$) and 3 to 5 times faster per halved cell (measured 4.19 and 4.12).
    - Test id: `tests/test_mush_heat_flux_validation.py::test_a_small_change_of_a_convecting_mush_does_not_grow`
    - Command: `pytest tests/test_mush_heat_flux_validation.py -k small_change` (add `--validation-plots` to write the plot pair)

## Columns of 1 phase

**Why this check exists.** The mixing flux moves melt fraction. Clear melt and solid rock have no gradient of the melt fraction, so the setting must not matter there.

**What it tests.** A column of melt and a column of solid, each at least 0.05 of the melting interval $S_\mathrm{liq} - S_\mathrm{sol}$ away from the phase boundary. The test takes the rates of all cells with the mixing flux on and off.

**How we know the right answer.** The melt fraction of the mixing flux is exactly 1 in the melt and exactly 0 in the solid. Its gradient is 0, so the rates must be the same, byte for byte. This is an identity of the code, so the case has no plot.

**Why it matters.** The choice of the setting then acts only on a mush and on the narrow bands next to its 2 boundaries.

**Known limit.** Melt that is only 0.005 to 0.015 of the melting interval above the liquidus does not pass. There the smoothed melt fraction of the mixing flux still changes with the entropy ([The flux at a face](../Explanations/two_phase_flow.md#the-flux-at-a-face)).

??? info "Test details"
    - Reference: the melt fraction of the mixing flux is constant in each column (exact identity of the code).
    - Tolerance: the same rates byte for byte.
    - Discrimination: melt at 0.005 to 0.015 of the melting interval above the liquidus must change its rates by more than 1 % in one cell.
    - Test id: `tests/test_mush_heat_flux_validation.py::test_the_mixing_flux_does_not_reach_a_column_of_one_phase`
    - Command: `pytest tests/test_mush_heat_flux_validation.py -k column_of_one_phase`

## Two parcels in the SPIDER mush

**Why this check exists.** The SPIDER notes call $J_q$ the sensible heat flux. The name suggests that a separate flux must carry the latent heat. We can check this by following the parcels.

**What it tests.** Two parcels start 100 km apart and exchange places without heat exchange. The solidus and liquidus are parallel straight lines in entropy and in temperature. Halfway between the parcels the melt fraction is 0.5. We prescribe the same positive diffusivity for heat and melt and omit conduction.

**How we know the right answer.** Each parcel keeps its entropy. At the pressure where they meet, the integral of $T\,\mathrm{d}S$ gives their enthalpy difference. The mean of their arrival temperatures times their entropy difference gives that integral exactly because $T$ is linear in $S$. We calculate $J_q$ separately from the heat capacity and the difference between the temperature gradient and the adiabat.

**Why it matters.** On an isentrope the parcels arrive at the same temperature. They carry no net heat, even where the melt fraction changes with depth.

![Heat flux from the SPIDER equations and from two parcels against entropy gradient](../assets/validation/mush_spider_parcels.svg#only-light){ width="80%" }
![Heat flux from the SPIDER equations and from two parcels against entropy gradient](../assets/validation/mush_spider_parcels_dark.svg#only-dark){ width="80%" }

**How to read the plot.** The horizontal axis is the entropy gradient in units of $|A|$. The vertical axis is the upward heat flux in units of $\rho\,\kappa\,T\,|A|$. The circles lie on the solid line ($J_q$). At zero gradient both give zero. The dashed line adds the mixing flux $T\,\Delta S\,J_{cm}$ and gives $-1$ there, a downward flux.

**Known limit.** The parcels stay in equilibrium at one bulk composition. This check uses the equations alone. It leaves out the separation flux of melt relative to crystals.

??? info "Test details"
    - Reference: [SPIDER derivation notes](https://github.com/djbower/spider/tree/7324dc2e700f02aa7508a119bf41fdb84eacf29a/notes/input), `material_properties.tex` (`eqn:temperature_agg`, `eqn:heat_capacity_agg`, `eqn:adiabatic_temp_grad`), `parameterised_fluxes.tex` (`eqn:Jq`) and `transport.tex` (Energy transport).
    - Tolerance: $10^{-12}$ in the plotted flux units for the linear profiles, to allow for roundoff. The parcel flux must be exactly zero on the isentrope. With the extra flux the test requires $-2 S'/|A| - 1$ across the full range.
    - Test id: `tests/test_mush_heat_flux_validation.py::test_two_parcels_in_the_spider_mush`
    - Command: `pytest tests/test_mush_heat_flux_validation.py -k spider_mush --validation-plots`

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [arXiv:2605.03741](https://arxiv.org/abs/2605.03741). [SciX](https://scixplorer.org/abs/2026A%26A...713A.225A/abstract).
[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal evolution and magnetic history of rocky planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
