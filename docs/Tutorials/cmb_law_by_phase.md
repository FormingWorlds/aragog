# The CMB law by phase

How does the heat flux out of the core change as the mantle above it freezes? This tutorial computes the heat flux across the core-mantle boundary (CMB) of the core module under the 3 settings of `ra_crit_cmb`, the critical Rayleigh number of the boundary layer on the mantle side of the CMB:

- 450, the value of Thiriet et al. (2019)[^cite-thiriet2019] Table 2 for the upper boundary layer;
- none set, eq. 16 of Thiriet et al. (2019), which takes the number from the internal Rayleigh number of the mantle;
- `"phase"`, which blends the two by how molten the bottom mantle cell is: 450 while that cell is liquid, eq. 16 while it is solid. The weight of the blend is the melt weight $s$, the same weight that blends the solid and the liquid viscosity of that cell.

In the example below the 2 laws differ by a factor of about 10 in the flux. The block needs no tables of the equation of state (EOS): the layer properties are given by hand. Run it from the root of the aragog repository.

[Critical Rayleigh number by phase](../Explanations/core_bc.md#critical-rayleigh-number-by-phase) explains the law, and [its validation](../Validation/core.md#15-critical-rayleigh-number-by-phase) shows the checks.

## 1. The flux of the 3 settings

The layer below is an example, chosen for this tutorial and not taken from a run: a core 600 K hotter than the bottom cell, under a layer with a liquid viscosity. The loop moves the melt coordinate $g = (S - S_\text{sol})/(S_\text{liq} - S_\text{sol})$ of the bottom cell from below the solidus ($g < 0$) to above the liquidus ($g > 1$). The melt fraction is $\phi_0$, which is $g$ clipped to \[0, 1\]. The rheological transition is at 0.4 with width 0.2, the smoothing width next to the solidus and the liquidus is 0.01, and the single-phase viscosity switches at a melt fraction of 0.5, the PROTEUS defaults. The solver takes the weight `s` from the viscosity blend of the bottom cell; the loop writes the same formula out.

```python
import jax

jax.config.update('jax_enable_x64', True)

from aragog.core import cmb_boundary_layer_flux
from aragog.utilities import blend_weight, tanh_weight

layer = dict(
    conductivity=4.0,  # W/m/K
    density=5200.0,  # kg/m^3
    heat_capacity=1200.0,  # J/kg/K
    expansivity=1.5e-5,  # 1/K
    viscosity=0.1,  # Pa s, the layer
    gravity=10.5,  # m/s^2
    dr_half=750.0,  # m
    shell_thickness=2.9e6,  # m
    shell_contrast=3500.0,  # K
    interior_viscosity=0.2,  # Pa s, the interior at T_m
)
t_core, t_m = 5400.0, 4800.0  # K
q450 = float(cmb_boundary_layer_flux(t_core, t_m, ra_crit=450.0, **layer))
q16 = float(cmb_boundary_layer_flux(t_core, t_m, ra_crit=None, **layer))
print(f'450: {q450:.4g} W/m^2   eq. 16: {q16:.4g} W/m^2')
for g in (-0.05, 0.0, 0.2, 0.4, 0.6, 1.0, 1.05):
    phi = min(max(g, 0.0), 1.0)
    smth = float(blend_weight(g, 0.01))  # the phase blend next to the solidus and liquidus
    s = smth * float(tanh_weight(phi, 0.4, 0.2)) + (1.0 - smth) * (phi > 0.5)
    q = float(cmb_boundary_layer_flux(t_core, t_m, ra_crit=None, liquid_weight=s, **layer))
    print(f'g {g:5.2f}   s {s:.4f}   q {q:.4g} W/m^2')
```

```text
450: 6.175e+05 W/m^2   eq. 16: 5.995e+04 W/m^2
g -0.05   s 0.0000   q 5.995e+04 W/m^2
g  0.00   s 0.0090   q 6.122e+04 W/m^2
g  0.20   s 0.1192   q 7.916e+04 W/m^2
g  0.40   s 0.5000   q 1.924e+05 W/m^2
g  0.60   s 0.8808   q 4.677e+05 W/m^2
g  1.00   s 0.9988   q 6.158e+05 W/m^2
g  1.05   s 1.0000   q 6.175e+05 W/m^2
```

The weight `s` is 1/2 at the transition, and the flux there is the geometric mean of the two laws: $\sqrt{6.175 \times 10^5 \cdot 5.995 \times 10^4} \approx 1.924 \times 10^5$ W m$^{-2}$. At one width from the transition, $\phi_0 = 0.2$ and 0.6, the weight is 0.12 and 0.88, as in the viscosity blend. At the solidus ($g = 0$) the flux is still 1.021 times that of eq. 16, and at the liquidus ($g = 1$) 0.997 times that of 450. Below the solidus and above the liquidus the smoothing step takes the weight to 0 and 1, and the flux to the law of that side.

A coupled run gives other numbers, quoted here from a 1 Earth-mass run at 5.03 Myr. The layer viscosity $\eta$ (`viscosity` above) is $1.15 \times 10^{19}$ Pa s and the interior viscosity $\eta_i$ (`interior_viscosity`) is $8.5 \times 10^{22}$ Pa s, over a 3670 km mantle. The internal Rayleigh number of the mantle is then $\mathrm{Ra}_i = 1.1 \times 10^{7}$, and eq. 16 gives $\mathrm{Ra}_\text{crit} = 8.5$. The layer is 3.1 km thick and its flux 0.77 W m$^{-2}$, 3.8 times the flux of a fixed 450. There eq. 16 gives the larger flux, because the interior is far more viscous than the layer; in the example above the 450 law does.

## 2. Select the law in a run

In an Aragog configuration the law is a key of the core module:

```toml
[boundary_conditions]
    inner_boundary_condition = 1
    core_bc = "core_module"

[boundary_conditions.core_module_params]
    ra_crit_cmb = "phase"
```

The weight is the melt weight $s$ of the viscosity blend, so it reads `rheological_transition_melt_fraction`, `rheological_transition_width` and `matprop_smooth_width` of the phase settings. PROTEUS passes `interior_energetics.aragog.core_module.ra_crit_cmb` to this setting, and the transition from `interior_energetics.rfront_loc` and `rfront_wid`. Under this law, setup refuses a transition centre that is not finite and a width that is not finite or not above 0.

[^cite-thiriet2019]: M. Thiriet, D. Breuer, C. Michaut, A.-C. Plesa, *[Scaling laws of convection for cooling planets in a stagnant lid regime](https://doi.org/10.1016/j.pepi.2018.11.003)*, Physics of the Earth and Planetary Interiors, 286, 138-153, 2019. [SciX](https://scixplorer.org/abs/2019PEPI..286..138T/abstract).
