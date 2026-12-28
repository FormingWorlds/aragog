# A frozen core

How much heat can a frozen core lose? This tutorial computes the heat flux out of a core of solid iron with the 3 settings of `solid_creep`, and then the thickness, stress and viscosity of the cold iron layer behind the numbers.

[Heat flow through a frozen core](../Explanations/core_solid_layer.md) explains the law, and [its validation](../Validation/core_solid_layer.md) shows the checks. The blocks need no tables of the equation of state. Run them in 1 Python session with Aragog installed; they take a few seconds.

## 1. The flux with and without the layer

The core belongs to a planet of 8 Earth masses, with pure iron that melts at 11,500 K at the core-mantle boundary (CMB). `mantle_flux` is an example of the heat flux that the mantle takes from a surface at a given temperature: it grows with the contrast to the power 4/3, like the flux law of the core module. `surface_np` finds the temperature of the iron surface at which the iron and the mantle carry the same flux.

```python
from aragog.core import build_core_module_budget

planet = dict(  # a core of 8 Earth masses with pure iron that melts at 11,500 K at the CMB
    rho_cen=32888.9,  # kg/m^3
    length_scale=8961.8e3,  # m
    c_p=840.0,  # J/kg/K
    adiabat_mode='power_law',
    melting_curve='quadratic',
    t_m0=11500.0,  # K
    t_m1=0.0,  # 1/Pa
    t_m2=0.0,  # 1/Pa^2
    k_core=130.0,  # W/m/K
)


def core(law, viscosity=None):
    keys = dict(planet, solid_creep=law, solid_viscosity=viscosity)
    return build_core_module_budget(keys, r_cmb=6.785e6, p_cmb_fallback=1.075e12)


laws = {
    'creep': core('nishihara2023'),
    '1e14 Pa s': core('constant', 1e14),
    '1e16 Pa s': core('constant', 1e16),
}


def mantle_flux(t_surface, t_mantle):
    """Example law: 33,500 W/m^2 at a contrast of 556 K, growing as contrast^(4/3)."""
    return 33500.0 * (max(t_surface - t_mantle, 0.0) / 556.0) ** (4.0 / 3.0)


print('T_core  T_mantle | no layer | law         surface       flux')
for t_core, t_mantle in ((11600.0, 11044.0), (11490.0, 10934.0), (11000.0, 9000.0)):
    free = mantle_flux(t_core, t_mantle)
    for name, budget in laws.items():
        layer = budget.solid_layer
        t_s, flux = layer.surface_np(
            layer.properties(budget), t_core, t_mantle, lambda t: mantle_flux(t, t_mantle)
        )
        print(f'{t_core:6.0f}  {t_mantle:8.0f} | {free:8.0f} | {name:9s} {t_s:7.0f} K {flux:7.0f} W/m^2')
```

```text
T_core  T_mantle | no layer | law         surface       flux
 11600     11044 |    33500 | creep       11600 K   33500 W/m^2
 11600     11044 |    33500 | 1e14 Pa s   11600 K   33500 W/m^2
 11600     11044 |    33500 | 1e16 Pa s   11600 K   33500 W/m^2
 11490     10934 |    33500 | creep       10955 K     425 W/m^2
 11490     10934 |    33500 | 1e14 Pa s   10953 K     363 W/m^2
 11490     10934 |    33500 | 1e16 Pa s   10940 K      81 W/m^2
 11000      9000 |   184637 | creep        9082 K    2600 W/m^2
 11000      9000 |   184637 | 1e14 Pa s    9067 K    2001 W/m^2
 11000      9000 |   184637 | 1e16 Pa s    9022 K     445 W/m^2
```

- **First 3 rows.** The core is at 11,600 K, above the melting point. The iron is liquid, there is no layer, and each law gives the flux of the mantle law.
- **Middle rows.** The core is 10 K below the melting point. The creep law lets 425 W m$^{-2}$ through, 79 times less than without the layer. The iron surface has cooled by 535 K and is only 21 K hotter than the mantle.
- **Last rows.** The mantle is 2000 K colder than the core. The flux grows, but the iron still sets it.

A constant viscosity of $10^{14}$ Pa s gives nearly the flux of the creep law here. A viscosity 100 times larger gives a flux 4.5 times smaller, close to the cube root of 100.

## 2. Inside the layer

This block goes on from the first one. It takes the middle case with the creep law and computes the layer itself.

```python
from aragog.core.solid_layer import CREEP_EXPONENT, creep_rate

budget = laws['creep']
layer = budget.solid_layer
iron = layer.properties(budget)
t_core, t_mantle = 11490.0, 10934.0
t_s, flux = layer.surface_np(iron, t_core, t_mantle, lambda t: mantle_flux(t, t_mantle))
contrast = t_core - t_s
thickness = layer.conductivity * contrast / flux  # m
stress = iron.buoyancy * contrast * thickness  # Pa
rate = float(creep_rate(stress, t_core - contrast / 2, iron.t_melt))  # 1/s
print(f'contrast {contrast:.0f} K, thickness {thickness:.0f} m, stress {stress / 1e6:.1f} MPa')
print(f'rate {rate:.2e} 1/s, viscosity {stress / rate:.2e} Pa s')
rayleigh = iron.buoyancy * contrast * thickness**3 / (iron.diffusivity * stress / rate)
print(f'Rayleigh number {rayleigh:.4f}, exponent n {CREEP_EXPONENT:.0f}')
```

```text
contrast 535 K, thickness 164 m, stress 0.4 MPa
rate 6.24e-09 1/s, viscosity 6.12e+13 Pa s
Rayleigh number 20.0000, exponent n 4
```

The layer is thin against the 6785 km of the core. Its Rayleigh number is 20, the value at which convection of the cold iron starts. The viscosity comes out of the creep law at this stress and temperature; it is not a setting.

## 3. Select the law in a run

In an Aragog configuration the law is a key of the core module. It needs the conductivity of the iron:

```toml
[boundary_conditions]
    inner_boundary_condition = 1
    core_bc = "core_module"

[boundary_conditions.core_module_params]
    solid_creep = "nishihara2023"
    k_core = 130.0  # W/m/K
```

With `solid_creep = "constant"`, add `solid_viscosity` in Pa s. PROTEUS passes `interior_energetics.aragog.core_module.solid_creep`, `solid_viscosity` and `k_core` to these keys. In the output, `core_T_top` is the temperature of the iron surface while the layer acts.

## 4. Things to try

- Set `k_core=260.0` in `planet`. The flux of the frozen core grows 1.73 times, not 2 times: iron that conducts better also gets a thicker layer.
- Move `t_core` through the melting point in steps of 0.002 K, from 11,500.01 to 11,500 K. The flux falls steeply over this interval, but without a jump.
