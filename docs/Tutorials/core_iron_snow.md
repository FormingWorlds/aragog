# Falling iron crystals in a core with sulfur

This tutorial follows a core with 2 wt% S (percent by mass) as it cools below its first crystals, with `freezing = 'fall'`. Steps 1 to 4 need an installed aragog and nothing else; step 5, a run of the mantle with this core, also needs equation-of-state (EOS) tables and sundials4py. Run the Python blocks in order in 1 session. The model is explained in [falling iron crystals](../Explanations/core_iron_snow.md).

The steps find where the first crystals form, step the shells down in temperature, warm the core again, and show the configuration for a run.

## 1. The first crystals

This step builds the core budget of the `core_module` boundary condition twice: once with the inner core at the centre, and once, for comparison, with falling crystals.

```python
import numpy as np
from aragog.core import build_core_module_budget
from aragog.core.iron_snow import SnowPath

params = {'melting_curve': 'alloy', 'w_S': 0.02, 'D_S': 0.0, 'beta_S': 0.5, 'latent_heat': 7e5}
centre = build_core_module_budget(params, r_cmb=3480e3, p_cmb_fallback=136e9)
fall = build_core_module_budget({**params, 'freezing': 'fall'}, r_cmb=3480e3, p_cmb_fallback=136e9)
shells = fall.snow
t_first = shells.first_crystals(0.02)
print(f'{shells.mass.size} shells; first crystals at T_cmb = {t_first:.1f} K')
print(f"'centre' onset at T_cmb = {centre.t_onset:.1f} K")
```

```text
800 shells; first crystals at T_cmb = 4051.1 K
'centre' onset at T_cmb = 3948.8 K
```

`D_S = 0` sets that the iron crystals take no sulfur, which the falling-crystal model needs. `beta_S` is the compositional expansivity of sulfur. It sets the gravitational energy that the core releases when sulfur rises; the default 0 books none, and 0.5 is the value of the tests. `latent_heat` is the latent heat of iron in J/kg.

The core of this budget has 800 shells. Its first crystals form 102 K above the temperature where the `'centre'` model starts its inner core, because they do not form at the centre (step 2).

## 2. Where the crystals form

This step prints the freezing composition $F$ of some shells 5 K below the first crystals. Liquid with less sulfur than $F$ is cold and crystallises.

```python
r = 0.5 * (shells.faces[1:] + shells.faces[:-1]) / 1e3
f = shells.x_freeze(t_first - 5.0)
for i in (0, 200, 400, 600, 799):
    print(f'shell {i:3d}, r {r[i]:6.0f} km: F = {100 * f[i]:.3f} wt% S')
cold = np.flatnonzero(f > 0.02)
print(f'5 K below the first crystals, liquid at 2 wt% S is cold in shells {cold.min()} to {cold.max()}')
```

```text
shell   0, r      2 km: F = 1.732 wt% S
shell 200, r    872 km: F = 1.750 wt% S
shell 400, r   1742 km: F = 1.811 wt% S
shell 600, r   2612 km: F = 2.018 wt% S
shell 799, r   3478 km: F = 1.134 wt% S
5 K below the first crystals, liquid at 2 wt% S is cold in shells 571 to 656
```

5 K below the first crystals, $F$ falls slightly from the centre to shell 67 (294 km), from 1.7316 to 1.7313 wt% S, then rises outward, peaks near 2690 km (shell 617) and falls toward the core-mantle boundary (CMB). At the first crystals the peak lies at shell 615 (2677 km), so the first cold liquid is in the middle of the core, not at the centre. There iron crystallises, falls and melts in the warmer liquid below. The cold shells printed here are those of liquid at the bulk composition; step 3 follows the shells as their liquid changes.

## 3. Cooling through the first 100 K

This step cools the core by 100 K in steps of 0.125 K and prints the inner core and the released heat. Each step applies the rules until no rule acts. This takes a few minutes.

```python
path = SnowPath(shells, 0.02, latent_heat=7e5, beta=fall.expansivity['S'])
path.extend(path.t_first - 100.0 - path.step)  # 1 step past 100 K
M = shells.mass.sum()
for cooled in (10.0, 25.0, 50.0, 100.0):
    t = path.t_first - cooled
    print(f'{cooled:5.0f} K: inner core {path.inner_core_at(t) / M:.4f} M, '
          f'released {path.released_at(t) / M:.4e} J/kg')
```

```text
   10 K: inner core 0.0000 M, released 1.3308e+03 J/kg
   25 K: inner core 0.0216 M, released 1.9591e+04 J/kg
   50 K: inner core 0.0725 M, released 6.0174e+04 J/kg
  100 K: inner core 0.1636 M, released 1.3206e+05 J/kg
```

$M$ is the core mass. In the first 10 K, no iron reaches the centre: the crystals melt below the layer where they form, and the released heat is only the gravitational energy of the sulfur that stays up. The inner core then grows to 16 % of the core mass at 100 K. The released heat adds to the secular heat that the core loses as it cools.

Between the steps, the path reads its values from the stored steps. So `inner_core_at` and `released_at` need a step on each side, and the call goes 1 step past 100 K.

## 4. The same core when it warms

This step takes the core at 100 K below its first crystals and warms it. `held` gives the inner core at the lowest temperature reached and the core temperature at which it starts to melt. `solid` gives the inner core at a higher temperature.

```python
t_min = path.t_first - 100.0
mass, t_melt, _ = path.held(t_min)
print(f'lowest T_cmb {t_min:.1f} K: inner core {mass / M:.4f} M, melts above {t_melt:.1f} K')
for t in (t_melt - 1.0, t_melt + 10.0, t_melt + 25.0, float(path.melt.t[-1])):
    print(f'T_cmb {t:.1f} K: inner core {path.solid(t, t_min) / M:.4f} M')
```

```text
lowest T_cmb 3951.1 K: inner core 0.1636 M, melts above 4653.4 K
T_cmb 4652.4 K: inner core 0.1636 M
T_cmb 4663.4 K: inner core 0.1369 M
T_cmb 4678.4 K: inner core 0.0955 M
T_cmb 4715.1 K: inner core 0.0000 M
```

The inner core stays whole while the core warms by 702 K, because its iron is pure and melts at a higher temperature than the liquid with sulfur freezes. Above that temperature it melts from its surface, and it is gone 62 K higher ([when the core warms](../Explanations/core_iron_snow.md#when-the-core-warms)).

## 5. Falling crystals in a run

A run of the mantle with this core needs a full configuration file, the pressure-entropy tables of the mantle in SPIDER format ([first run](firstrun.md)), and sundials4py for the CVODE solver. Copy a bundled configuration:

```bash
aragog new fall --from abe_solid    # writes ./fall.toml
```

In it, select the core module, add the settings of step 1, and select the CVODE solver with the NumPy right-hand side:

```toml
[boundary_conditions]
inner_boundary_condition = 1
core_bc = "core_module"

[boundary_conditions.core_module_params]
melting_curve = "alloy"
w_S = 0.02
D_S = 0.0
beta_S = 0.5
latent_heat = 7.0e5
freezing = "fall"

[energy]
solver_method = "cvode"
use_jax_jacobian = false
```

These keys replace the values of the same keys in the file; keep the other keys. The mantle of this file reaches from 5,371 km to 6,371 km, so the core of the run is larger than the core of steps 1 to 4 and its mantle is thinner: its CMB pressure is 43.4 GPa and its first crystals form at 3,302 K, not 4,051 K. The model takes only sulfur as light element, and the [limits](../Explanations/core_iron_snow.md#limits) list the other settings that it refuses.

Start with a short run of 100 yr at a loose tolerance, with the folder of your tables:

```bash
aragog run fall.toml --eos-dir $FWL_DATA/spider/lookup-fs \
    --set solver.end_time=100 --set solver.rtol=1e-6 --set solver.atol=1e-6
aragog inspect fall.nc
```

The run takes a few minutes and writes `fall.nc`. The core starts at 4,473 K in this file, and `inspect` gives `T_core` after 100 yr: 4,472.3 K with the tables of the Aragog tests. That is far above the first crystals at 3,302 K, so this run checks the setup and forms no crystals. A run through the first crystals needs a longer `end_time`.
