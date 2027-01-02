# Compare buoyancy at three melt fractions

Calculate how much a parcel expands when its entropy increases at fixed pressure.
Compare the [buoyancy laws](../Explanations/mush_buoyancy.md) at the same pressure and melt fraction.
For the heat capacity of the flow, `"mean"` uses the mean of the solidus and liquidus temperatures.
The local law uses the parcel temperature, which equals that mean at half melt.
The laws also differ in how they calculate expansivity from the densities of the solid and the melt.
The buoyancy coefficients can therefore differ even at half melt.

Use a clone of Aragog with the [test tables](../Reference/data.md) in `ARAGOG_TEST_EOS_DIR`.
Run the Python blocks in one session from the repository root.

## Set up the parcels

Use a pressure of 20 GPa and melt mass fractions of 5, 50 and 90 %.
The entropy difference between the liquidus and the solidus is the entropy needed to melt the solid at this pressure.

```python
import os

import numpy as np

from aragog.eos.entropy import EntropyEOS
from aragog.eos.entropy_phase import EntropyPhaseEvaluator

eos = EntropyEOS(os.environ['ARAGOG_TEST_EOS_DIR'])
fraction = np.array([0.05, 0.50, 0.90])
pressure = np.full(fraction.shape, 20e9)  # Pa
solid = eos.solidus_entropy(pressure)
span = eos.liquidus_entropy(pressure) - solid
entropy = solid + fraction * span  # J/kg/K
```

## Compare the two laws

Use the phase evaluator directly to study the mixture without any contribution from the pure phases.
The gravitational acceleration is 10 m/s². It does not enter the fractional change of volume.
The buoyancy coefficient $a$ (kg K/J) measures the fractional change of volume per unit increase in specific entropy.
The model uses $a/\rho$ for the adiabatic temperature gradient in pressure.
Multiply `dTdPs()` (K/Pa) by the density $\rho$ (kg/m³) to recover $a$.

```python
products = {}
for law in ('mean', 'local'):
    phase = EntropyPhaseEvaluator(eos, 10.0, mush_buoyancy=law)
    phase.set_pressure(pressure)
    phase.set_entropy(entropy)
    phase.update()
    np.testing.assert_allclose(phase.melt_fraction(), fraction, rtol=1e-10)
    products[law] = phase.density() * phase.dTdPs()  # kg K/J

for x, ratio in zip(fraction, products['local'] / products['mean'], strict=True):
    print(f'{x:.0%} melt, local / mean = {ratio:.4f}')
```

```text
5% melt, local / mean = 1.4079
50% melt, local / mean = 0.9832
90% melt, local / mean = 0.7382
```

At 5 % melt, the local law gives a larger buoyancy coefficient.
At 90 % melt it gives a smaller one.
These ratios apply to this pressure and table set.

## Check the local law from the density

Increase and decrease the entropy by the same small amount.
Convert each density to a specific volume, in m³/kg.
Divide the volume difference by the entropy difference and by the volume at the central state.

```python
step = 1e-4 * span
above = 1 / eos.density(pressure, entropy + step)
below = 1 / eos.density(pressure, entropy - step)
slope = eos.density(pressure, entropy) * (above - below) / (2 * step)
np.testing.assert_allclose(products['local'], slope, rtol=1e-6, atol=0)
assert not np.allclose(products['mean'], slope, rtol=0.01, atol=0)
```

To use the same choice in a mantle run, set `mush_buoyancy = "local"` under `[phase_mixed]` in the [configuration](../How-to/configuration.md#phase_mixed).
Set `cp_blend = "latent"` and `const_properties = false`.
The [derivation](../Explanations/mush_buoyancy.md) explains where the two heat capacities enter the heat flux.
The [validation cases](../Validation/mush_buoyancy.md) extend the comparison to other pressures and to the heat flux.
