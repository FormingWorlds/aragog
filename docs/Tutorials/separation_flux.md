# Crystals that settle in a magma ocean

In this tutorial you let crystals settle in a closed column, and you read the separation flux at the top of a mush from the Aragog solver. You see that a cell gives away only a phase that it holds: melt leaves a cell that has melt, and crystals leave a cell that has crystals. You also see how much heat moves with 1 kg of melt.

## What you will learn

- How the flux between 2 cells follows from a flux law with 1 peak, also for a law of your own.
- How to compare a settling column with its exact answer.
- How to read the separation flux at each face from the solver state.
- How to choose the heat that moves with the melt.
- How to tell whether the temperature difference stops that flux.

## What you need

- Aragog installed (see [Installation](../How-to/installation.md)).
- For steps 3 and 4, the SPIDER P-S test tables, with `ARAGOG_TEST_EOS_DIR` set to their folder (see [Build tests](../How-to/build_tests.md)): the `spider_eos` folder of the release asset [`spider_eos_test_data.tar.gz`](https://github.com/FormingWorlds/aragog/releases/download/test-data-v1/spider_eos_test_data.tar.gz) (release `test-data-v1`), which the CI uses too. The printed numbers of steps 3 and 4 come from these tables. Their heat of melting is several times that of a real mantle.
- The 5 steps in order, in 1 Python session.

## 1. Settle a column with a law of your own

A flux law $j(x)$ gives the mass flux of rising melt against sinking crystals at the melt fraction $x$. It is 0 in a solid ($x = 0$) and in a clear melt ($x = 1$), with 1 peak in between. Here we take $j = x^2 (1 - x)$, without units. `peak_melt_fraction` finds the peak, and `face_flux` gives the flux between the cell below a face and the cell above it.

The column has 200 equal cells and starts at $x = 0.7$ everywhere. The upper cells lose their crystals first, so a clear layer grows from the top. For this law the exact lower edge of the clear layer moves down at the speed $j(0.7)/(1 - 0.7) = 0.49$.

```python
import numpy as np

from aragog.separation import face_flux, peak_melt_fraction


def law(x):
    """Mass flux of rising melt against sinking crystals."""
    return x**2 * (1.0 - x)


cells, steps, end = 200, 400, 0.5
x = np.full(cells, 0.7)  # cell 0 is the base of the column
peak = peak_melt_fraction(law, cells - 1)  # 1 value for each face between 2 cells
for _ in range(steps):
    flux = face_flux(law, x[:-1], x[1:], peak)
    x = x - end / steps * cells * np.diff(flux, prepend=0.0, append=0.0)  # closed walls
edge = np.argmax(x > 0.85) / cells
print(f'peak of the law at x = {peak[0]:.4f}')
print(f'clear layer above {edge:.3f}, exact {1.0 - 0.49 * end:.3f}')
print(f'melt fraction from {x.min():.3f} at the base to {x.max():.3f} at the top')
print(f'mean melt fraction {x.mean():.12f}')
```

The output is

```text
peak of the law at x = 0.6667
clear layer above 0.755, exact 0.755
melt fraction from 0.010 at the base to 1.000 at the top
mean melt fraction 0.700000000000
```

The edge is the first cell with a melt fraction above 0.85. The mean melt fraction does not change, because no mass crosses the walls.

## 2. Write a configuration with separation on

The configuration has 20 nodes, so 19 cells, with separation on and the mixing flux off. `separation_viscosity = "mixture"` lets a mush with little melt lock up, and `grain_size` is the radius of the crystals in metres.

```python
from pathlib import Path

config = """
[solver]
start_time = 0
end_time = 2
atol = 1e-10
rtol = 1e-10

[boundary_conditions]
outer_boundary_condition = 1        # grey-body surface
outer_boundary_value = 1500
inner_boundary_condition = 1        # the core cools through the CMB
inner_boundary_value = 0
emissivity = 1
equilibrium_temperature = 255
core_heat_capacity = 880
core_bc = "quasi_steady"

[mesh]
outer_radius = 6371000
inner_radius = 3480000
number_of_nodes = 20
mixing_length_profile = "nearest_boundary"
core_density = 10500
eos_method = 1

[energy]
conduction = true
convection = true
gravitational_separation = true
mixing = false
radionuclides = false
tidal = false
solver_method = "radau"
use_jax_jacobian = false

[initial_condition]
initial_condition = 1
surface_temperature = 3500
basal_temperature = 3500

[phase_liquid]
density = 4000
viscosity = 100
heat_capacity = 1000
melt_fraction = 1
thermal_conductivity = 4
thermal_expansivity = 3e-5

[phase_solid]
density = 4200
viscosity = 1e21
heat_capacity = 1000
melt_fraction = 0
thermal_conductivity = 4
thermal_expansivity = 3e-5

[phase_mixed]
latent_heat_of_fusion = 4e5
rheological_transition_melt_fraction = 0.4
rheological_transition_width = 0.15
solidus = "solidus.dat"
liquidus = "liquidus.dat"
phase = "mixed"
phase_transition_width = 0.01
grain_size = 1.0e-3                 # crystal radius of 1 mm
separation_viscosity = "mixture"
"""
Path('separation.toml').write_text(config)
```

## 3. Clear the cell above a mush

The cells below the middle hold a melt fraction of 0.8. We set the cell above them to 4 values between 0.6 and 1, and print the heat flux of separation at the face between them, which is the mass flux times the heat of 1 kg of moving melt. `dSdt` evaluates the right-hand side at the given entropies and keeps the fluxes in `solver.state`.

```python
import os

from aragog.solver import EntropySolver

solver = EntropySolver.from_file(
    filename='separation.toml', eos_dir=os.environ['ARAGOG_TEST_EOS_DIR']
)
solver.initialize()
eos = solver.entropy_eos
P = np.ravel(solver.state.phase_staggered.pressure)  # Pa, at the cells
S_sol, S_liq = np.ravel(eos.solidus_entropy(P)), np.ravel(eos.liquidus_entropy(P))
n = P.size
k = n // 2  # the first cell above the mush; face k lies below it
for upper in (0.6, 0.8, 0.95, 1.0):
    melt = np.where(np.arange(n) < k, 0.8, 1.0)
    melt[k] = upper
    solver.dSdt(0.0, S_sol + melt * (S_liq - S_sol))
    heat = np.ravel(solver.state.jgrav_heat)[k]
    print(f'melt fraction {upper:.2f} above the mush: {heat:.3e} W/m^2')
```

The output is

```text
melt fraction 0.60 above the mush: 4.177e+05 W/m^2
melt fraction 0.80 above the mush: 4.177e+05 W/m^2
melt fraction 0.95 above the mush: 1.560e+05 W/m^2
melt fraction 1.00 above the mush: 0.000e+00 W/m^2
```

## 4. Choose the heat of the moving melt

By default the melt carries the heat that turns crystals into melt. `heat_of_moving_melt` gives this heat at the solidus and at the liquidus, and it is linear in the melt fraction between them. We compare it with `latent_heat`, which also counts the heat that warms the rock from the solidus to the liquidus. Then we set `separation_heat = "interval"` and print the flux of a mush with a melt fraction of 0.8 in both cells again.

```python
from aragog.separation import heat_of_moving_melt

P_face = np.ravel(solver.state.phase_basic.pressure)[[k]]  # Pa, at face k
first, last = heat_of_moving_melt(eos, P_face, 'phase')
whole = eos.latent_heat(P_face)
for melt in (0.0, 0.5, 1.0):
    heat = first + melt * (last - first)
    print(f'melt fraction {melt:.1f}: {(heat / whole)[0]:.3f} of the heat of the whole interval')

text = config.replace('mixing = false', 'mixing = false\nseparation_heat = "interval"')
Path('interval.toml').write_text(text)
other = EntropySolver.from_file(
    filename='interval.toml', eos_dir=os.environ['ARAGOG_TEST_EOS_DIR']
)
other.initialize()
S = S_sol + np.where(np.arange(n) <= k, 0.8, 1.0) * (S_liq - S_sol)
for name, s in (('phase', solver), ('interval', other)):
    s.dSdt(0.0, S)
    print(f'{name}: {np.ravel(s.state.jgrav_heat)[k]:.3e} W/m^2')
```

The output is

```text
melt fraction 0.0: 0.808 of the heat of the whole interval
melt fraction 0.5: 0.835 of the heat of the whole interval
melt fraction 1.0: 0.863 of the heat of the whole interval
phase: 4.177e+05 W/m^2
interval: 4.903e+05 W/m^2
```

The mass flux is the same in both cases. Only the heat of each kilogram changes. At a melt fraction of 0.8 it is 0.808 + 0.8 × (0.863 − 0.808) = 0.852 of the heat of the whole interval, and this is also the ratio of the 2 fluxes.


## 5. Limit the heat transfer

Set `separation_follows_temperature = true` under `[energy]` to use the [temperature limit](../Explanations/separation_flux.md#direction-of-the-heat-flux) in a run. You can also try the formula on one face. Here melt rises with a supply of 1 kg per square metre per second. Both phase boundaries drop by 4 K. The actual temperature drops by only 1 K, so one quarter of the supply can cross. In the second pair, the upper cell is warmer. The flux stops. In both pairs the first array entry is the lower cell. The arrays `solid`, `liquid` and `t` give the solidus, liquidus and cell temperatures in K. The fraction `x` measures where the temperature lies between the solidus and liquidus.

```python
from aragog.separation import temperature_limited_flux

solid = np.array([2804., 2800.])
liquid = solid + 400.
for t in (np.array([3001., 3000.]), np.array([3000., 3001.])):
    x = (t - solid) / (liquid - solid)
    j = temperature_limited_flux(np.ones(1), t, x, solid, liquid)
    print(f'{j[0]:.2f} kg/m^2/s')
```

```text
0.25 kg/m^2/s
0.00 kg/m^2/s
```

## Where next

- [Settling of crystals](../Explanations/separation_flux.md) explains the rule and when crystals sink.
- [Separation flux](../Validation/separation_flux.md) shows the checks of the flux against exact answers.
