# Buoyancy of partially molten rock

## What this page checks

A mush is a mixture of crystals and melt.
We check how much a parcel expands at fixed pressure and how steep an entropy gradient it needs to carry heat.
We validate each calculation against a reference result.
For the volume change we use a numerical derivative. For the heat flux we use two analytical flow laws.
An error here changes the rate at which a magma ocean cools.
Each case gives the physical reason for the check, the setup, the reference and the test limits.

## How much does a parcel expand?

**Why this check exists.** The density of the mixture need not vary linearly with the melt mass fraction.
A linear density contrast can give the wrong buoyancy even if the mixture density itself is accurate.

**What it tests.** At each of 17 pressures from 4 to 132 GPa we use 17 melt fractions from 0.1 to 99.9 %.
We compare both NumPy and JAX with the same central difference on the SPIDER test tables.
Both calculations assume that specific volumes add. This comparison checks the implementation of that assumption.
We test the coefficient for flow and the coefficient in the adiabatic temperature gradient.

**How we know the right answer.** Specific volume $v$ (m³/kg) is the inverse of density $\rho$ (kg/m³).
At fixed pressure we increase and decrease specific entropy $S$ (J/kg/K) by 0.01 % of the interval between the solidus and liquidus.
The volume difference divided by the entropy difference gives the slope.
Multiplying by the central density gives the [fractional volume derivative](../Explanations/mush_buoyancy.md) in kg K/J.

**Why it matters.** A wrong slope changes both the speed of convection and the adiabatic part of the conductive flux.

![Buoyancy coefficient against melt fraction at four pressures](../assets/validation/mush_volume_derivative.svg#only-light){ width="100%" }
![Buoyancy coefficient against melt fraction at four pressures](../assets/validation/mush_volume_derivative_dark.svg#only-dark){ width="100%" }

**How to read the plot.** The horizontal axis gives melt mass fraction.
The vertical axis gives the buoyancy coefficient $a=\alpha T/c_\mathrm{flow}$ in units of $10^{-6}$ kg K/J.
Here $\alpha$ is the expansivity (1/K), $T$ the temperature (K) and $c_\mathrm{flow}$ the heat capacity for flow (J/kg/K).
Lines show the local law. Circles show the central differences at four pressures.
The circles must lie on the lines. The tolerance is too small to see.

**Known limit.** The test isolates the mixture before the phase blend and removes the positive bound on expansivity.
At 4 GPa these tables give denser melt than solid, so the signed derivative is negative.

??? info "Test details"
    - Reference: Zhang & Rogers (2022)[^cite-zhangrogers2022], [preprint](https://arxiv.org/abs/2208.06523v1) equations B21, B24 and B27, and the [test tables](../Reference/data.md) in `ARAGOG_TEST_EOS_DIR`.
    - Tolerance: relative error at most $10^{-6}$ at each point.
    - Test id: `tests/test_mush_buoyancy_validation.py::test_mush_volume_derivative`.
    - Command: `pytest tests/test_mush_buoyancy_validation.py -m reference_pinned --validation-plots`.

## How steep is the gradient in free fall?

**Why this check exists.** A phase calculation can give the right buoyancy while the speed calculation uses the wrong heat capacity.

**What it tests.** We treat the 19 interior faces of a [20-cell mantle](mush_heat_flux.md) as independent layers in the NumPy solver.
We set the melt fraction to 5, 50 or 90 % in each layer.
The dynamic viscosity is 10 Pa s. Only convection carries heat.
The outward heat flow is the same at each radius and corresponds to a surface flux of $10^6$ W/m².
We vary the radial entropy gradient at each face until the solver carries this flux.

**How we know the right answer.** Write $G=-\partial S/\partial r$ for the positive slope magnitude (J/kg/K/m), with radius $r$ in m.
Let $F$ be the local flux (W/m²), $T$ temperature (K), $g$ gravity (m/s²), $\ell$ the mixing length (m) and $a$ the fractional volume derivative.
In free fall the heat flux grows as $G^{3/2}$.
The free-fall law of Zhang & Rogers (2022), equation B30 in the preprint, gives

$$
G=\left[\frac{16}{g a \ell^4}\left(\frac{F}{\rho T}\right)^2\right]^{1/3}.
$$

We calculate $a$ from the densities and entropies at the two phase boundaries.

**Why it matters.** The gradient sets the temperature contrast that a rapidly convecting mantle needs to lose heat.

![Free fall, entropy gradient and difference of the mean law from theory against pressure](../assets/validation/mush_gradient_free.svg#only-light){ width="100%" }
![Free fall, entropy gradient and difference of the mean law from theory against pressure](../assets/validation/mush_gradient_free_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Both panels use pressure in GPa.
Panel (a) shows slope magnitude in J/kg/K/m on a logarithmic scale.
Each colour denotes a melt fraction. Circles mark alternate faces for the local law. Every face must agree with the analytical line for its melt fraction.
Panel (b) shows the percentage difference of the mean law from the analytical slope.
At least one point away from half melt must miss the 1 % tolerance.

**Known limit.** Each layer has a prescribed melt fraction and an independent gradient.
The layers do not form one steady entropy profile.

??? info "Test details"
    - Tables: the PALEOS subset in `tests/validation/data/paleos_mush_cut.npz`.
    - Reference: Zhang & Rogers (2022), preprint equations B21, B27 and B30.
    - Tolerance: relative slope error at most 1 % at every face. The [Reynolds number](../Explanations/heat_transport.md#eddy-diffusivity) must exceed 10.
    - Test id: `tests/test_mush_gradient_validation.py::test_heated_mush_gradient[free]`.
    - Command: `pytest tests/test_mush_gradient_validation.py -k free -m reference_pinned --validation-plots`.

## How steep is the gradient in viscous flow?

**Why this check exists.** A parcel that meets strong viscous drag responds differently to buoyancy.
A test of free fall alone cannot detect an error in the viscous speed.

**What it tests.** We repeat the independent layers at 5, 50 and 90 % melt with a dynamic viscosity of $10^{15}$ Pa s.
We keep the same heat flow and require viscous flow at every interior face.

**How we know the right answer.** With kinematic viscosity $\nu$ (dynamic viscosity divided by density, in m²/s), the flux grows as $G^2$.
The viscous law of Zhang & Rogers (2022), equation B28 in the preprint, gives

$$
G=\left[\frac{18\nu}{g a \ell^4}\frac{F}{\rho T}\right]^{1/2}.
$$

**Why it matters.** Viscous drag limits how much heat a nearly solid mantle can carry for a given gradient.

![Viscous flow, entropy gradient and difference of the mean law from theory against pressure](../assets/validation/mush_gradient_viscous.svg#only-light){ width="100%" }
![Viscous flow, entropy gradient and difference of the mean law from theory against pressure](../assets/validation/mush_gradient_viscous_dark.svg#only-dark){ width="100%" }

**How to read the plot.** Panel (a) shows slope magnitude in J/kg/K/m against pressure in GPa.
Each colour denotes a melt fraction. Circles mark alternate faces for the local law. Every face must agree with the analytical line on the logarithmic scale.
Panel (b) shows the percentage difference of the mean law from theory at each pressure.
At least one point away from half melt must differ by more than 1 %.

**Known limit.** The prescribed viscosity isolates viscous flow.
This case does not test the transition between the two flow regimes.

??? info "Test details"
    - Tables: the PALEOS subset in `tests/validation/data/paleos_mush_cut.npz`.
    - Reference: Zhang & Rogers (2022), preprint equations B21, B27 and B28.
    - Tolerance: relative slope error at most 1 % at every face. The [Reynolds number](../Explanations/heat_transport.md#eddy-diffusivity) must be below 0.1.
    - Test id: `tests/test_mush_gradient_validation.py::test_heated_mush_gradient[viscous]`.
    - Command: `pytest tests/test_mush_gradient_validation.py -k viscous -m reference_pinned --validation-plots`.

[^cite-zhangrogers2022]: J. Zhang, L. A. Rogers, *[Thermal evolution and magnetic history of rocky planets](https://doi.org/10.3847/1538-4357/ac8e65)*, The Astrophysical Journal, 938, 131, 2022. [SciX](https://scixplorer.org/abs/2022ApJ...938..131Z/abstract).
