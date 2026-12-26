# Fixed surface temperature

This tutorial shows how Aragog treats the surface of the mantle, which sets how fast a planet loses heat. In sections 1 to 4 you hold the surface of a mantle shell at a fixed temperature, let the mantle below it cool, and compare the result with the textbook solution for a cooling half space. In sections 5 and 6 you set the surface heat flux instead. You see which surface temperature Aragog reports, and you let the flux follow it within a call.

## What you will learn

- How to set a prescribed surface temperature with `outer_boundary_condition = 5`.
- How to read the surface heat flux and the temperature profile from the solver output.
- How to check a run against a closed-form solution.
- Which surface temperature Aragog reports when you set the flux instead.
- How to let the flux follow the surface temperature within a call.

## What you need

- Aragog installed (see [Installation](../How-to/installation.md)).
- No equation-of-state (EOS) tables: the tutorial uses the constant-properties mode, where the temperature $T$ \[K\] follows from the specific entropy $S$ \[J/kg/K\] by $T = T_\mathrm{ref} \exp[(S - S_\mathrm{ref}) / c_p]$. Here $T_\mathrm{ref}$ = 3000 K and $S_\mathrm{ref}$ = 3000 J/kg/K are the reference values `const_T_ref` and `const_S_ref`, and $c_p$ = 1000 J/kg/K is the heat capacity `const_Cp` of the configuration below.

## 1. Write the configuration

The shell is 25 km thick, below the surface of an Earth-size planet. All of it starts at $T_i$ = 1100 K. The surface is held at $T_s$ = 1000 K. Convection is off, so heat moves by conduction only. The conductivity is $k$ = 4 W/m/K and $\rho c_p$ = 4 × 10⁶ J/m³/K, so the thermal diffusivity is $\kappa = k / (\rho c_p)$ = 10⁻⁶ m²/s.

```python
from pathlib import Path

config = """
[solver]
start_time = 0
end_time = 1e5
atol = 1e-8
rtol = 1e-8

[boundary_conditions]
outer_boundary_condition = 5        # prescribed surface temperature
outer_boundary_value = 1000.0       # K
inner_boundary_condition = 2        # prescribed flux at the bottom
inner_boundary_value = 0.0          # W/m^2: no heat crosses the bottom
emissivity = 1
equilibrium_temperature = 273
core_heat_capacity = 880
core_bc = "quasi_steady"

[mesh]
outer_radius = 6371000
inner_radius = 6346000
number_of_nodes = 101
mixing_length_profile = "nearest_boundary"
core_density = 10500
eos_method = 1
mass_coordinates = false

[energy]
conduction = true
convection = false
gravitational_separation = false
mixing = false
radionuclides = false
tidal = false
solver_method = "radau"
use_jax_jacobian = false

[initial_condition]
initial_condition = 1
surface_temperature = 1100
basal_temperature = 1100

[phase_liquid]
density = 4000
viscosity = 1e2
heat_capacity = 1000
melt_fraction = 1
thermal_conductivity = 4
thermal_expansivity = 3e-5

[phase_solid]
density = 4000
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
grain_size = 1.0e-3
const_properties = true
const_rho = 4000
const_Cp = 1000
const_alpha = 3e-5
const_cond = 4
const_log10visc = 21
const_T_ref = 3000
const_S_ref = 3000
"""
Path('surface_temperature.toml').write_text(config)
```

The value of `outer_boundary_value` is a temperature in kelvin in this mode. In the prescribed-flux mode (`outer_boundary_condition = 4`) the same key is a flux in W/m².

## 2. Run the solver

The solver evolves the entropy $S$ in each cell. We give it the entropy of 1100 K as the start value in every cell, from the constant-properties values of the configuration. We pass `entropy_eos=None` because the constant-properties mode reads no EOS tables; it does not read the files `solidus.dat` and `liquidus.dat` named in `[phase_mixed]` either.

```python
import numpy as np

from aragog.parser import Parameters
from aragog.solver import EntropySolver

params = Parameters.from_file('surface_temperature.toml')
solver = EntropySolver(params, entropy_eos=None)
solver.initialize()
pm = params.phase_mixed
solver.set_initial_entropy(pm.const_S_ref + pm.const_Cp * np.log(1100.0 / pm.const_T_ref))
solver.solve()
out = solver.get_state()
print(f'surface node temperature: {float(np.ravel(out.T_basic)[-1]):.6f} K')
```

The surface node sits at the prescribed 1000 K. The solver sets the entropy of that node so that its temperature is $T_s$.

## 3. Compare the surface heat flux

For a half space that starts at $T_i$ and has its surface held at $T_s$, the surface heat flux at time $t$ is

$$F(t) = \frac{k\,(T_i - T_s)}{\sqrt{\pi \kappa t}}$$

(Turcotte & Schubert (2014)[^cite-turcotte2014] section 4.15, Eq. 4.116, p. 189). Our shell is thin compared with the planet and deep compared with the cooled layer, so it behaves like a half space.

```python
from scipy.constants import Julian_year

k, kappa, t_i = 4.0, 1.0e-6, 1100.0
t_s = params.boundary_conditions.outer_boundary_value
t = params.solver.end_time * Julian_year  # s
f_exact = k * (t_i - t_s) / np.sqrt(np.pi * kappa * t)
f_top = float(np.ravel(out.heat_flux)[-1])
print(f'Aragog F_top     = {f_top:.6f} W/m^2')
print(f'half-space F(t)  = {f_exact:.6f} W/m^2')
print(f'relative difference = {f_top / f_exact - 1:+.2e}')
```

The two agree to 7.52 × 10⁻⁴. The estimate is the grid error (+1.248 × 10⁻³) minus the curvature effect (4.94 × 10⁻⁴), 7.54 × 10⁻⁴. The top cell is $h$ = 250 m thick, and the grid error of the flux is about 0.063 $(h/\delta)^2$ with $\delta = \sqrt{\kappa t}$; the shell, unlike a half space, is curved, and that lowers the flux by about $\sqrt{\pi \kappa t} / r_\mathrm{out}$, with $r_\mathrm{out}$ = 6371 km the outer radius.

## 4. Compare the temperature profile

The half-space temperature at depth $z$ below the surface is $T = T_s + (T_i - T_s)\,\mathrm{erf}\big(z / (2\sqrt{\kappa t})\big)$ (Turcotte & Schubert (2014) Eq. 4.113, p. 188).

```python
from scipy.special import erf

depth = float(np.ravel(out.r_basic)[-1]) - np.ravel(out.r_stag)
t_exact = t_s + (t_i - t_s) * erf(depth / (2.0 * np.sqrt(kappa * t)))
t_model = np.ravel(out.T_stag)
print(f'largest difference: {np.max(np.abs(t_model - t_exact)):.3f} K')
print(f'cooled layer: T reaches 1090 K at {np.interp(1090.0, t_model[::-1], depth[::-1]) / 1e3:.2f} km depth')
```

The profile agrees with the error-function solution to 0.05 K. After 10⁵ years the temperature reaches 1090 K at about 4.1 km depth, so the cooled layer is thin compared with the 25 km shell.

## 5. The surface temperature in the flux mode

In the flux modes (1 and 4) the surface temperature is a result. Aragog takes it from the top 2 cells and never puts it above the top cell in entropy. In a coupled run the atmosphere module reads this temperature. To see the rule, use the same shell in mode 4 with a surface flux of 0, and make the top cell 5 J/kg/K higher in entropy than the cells below it. The script also prints the temperature on the line through the top 2 cells, which adds half of their difference on this uniform mesh.

```python
params.boundary_conditions.outer_boundary_condition = 4  # prescribed flux
params.boundary_conditions.outer_boundary_value = 0.0  # W/m^2
params.solver.end_time = 1.0  # yr
solver = EntropySolver(params, entropy_eos=None)
solver.initialize()
s_start = np.full(100, pm.const_S_ref + pm.const_Cp * np.log(1100.0 / pm.const_T_ref))
s_start[-1] += 5.0  # J/kg/K
solver.set_initial_entropy(s_start)
solver.solve()
out = solver.get_state()
s_cell, s_below = out.S_final[-1], out.S_final[-2]
s_line = s_cell + 0.5 * (s_cell - s_below)
for name, s in (('top cell', s_cell), ('line to the surface', s_line)):
    print(f'{name}: {pm.const_T_ref * np.exp((s - pm.const_S_ref) / pm.const_Cp):.3f} K')
print(f'Aragog surface: {out.T_magma:.3f} K')
```

The script prints:

```text
top cell: 1105.511 K
line to the surface: 1108.275 K
Aragog surface: 1105.511 K
```

The surface has the temperature of its cell, although the line through the 2 cells is 2.8 K warmer. The reason, and the state in which this makes the surface too cold, are in [The surface node in modes 1 and 4](../Explanations/surface_bc.md#the-surface-node-in-modes-1-and-4).

## 6. A flux that follows the surface

A coupled run calls Aragog again and again. Before each call the atmosphere module gives the heat flux of the present surface temperature. If the call is long, the surface cools a lot, and this flux is then too high for the rest of the call. With `surface_flux_slope` and `surface_flux_reference_temperature` the flux follows the surface.

Here the atmosphere is a simple law, $F = \lambda (T - 1000\ \mathrm{K})$, with $T$ the surface temperature and $\lambda$ = 10 W/m²/K. The top cell of the shell is 250 m thick, so its heat capacity is 10⁹ J/m²/K and it answers to the surface flux within about 3 years. Before each call the script takes the flux from this law at the present surface temperature, and gives that temperature as the reference. It makes 4 calls of 5 years, first with a held flux and then with a flux that follows the surface. The last lines set a cap of 20 K on the change of the surface temperature in 1 call.

```python
slope = 10.0  # W/m^2/K
start = np.full(100, pm.const_S_ref + pm.const_Cp * np.log(1100.0 / pm.const_T_ref))
bc = params.boundary_conditions
params.solver.end_time = 5.0  # yr per call


def surface_temperatures(follow, calls=4):
    """Surface temperature [K] before the first call and after each call."""
    entropy, t_surface, history = start, 1100.0, [1100.0]
    for _ in range(calls):
        bc.outer_boundary_value = slope * (t_surface - 1000.0)  # the atmosphere, W/m^2
        bc.surface_flux_slope = slope if follow else None
        bc.surface_flux_reference_temperature = t_surface if follow else None
        solver.set_initial_entropy(entropy)
        solver.solve()
        state = solver.get_state()
        entropy, t_surface = state.S_final, float(state.T_magma)
        history.append(t_surface)
    return history


for name, follow in (('held flux', False), ('flux that follows', True)):
    history = surface_temperatures(follow)
    print(f'{name}:', ' '.join(f'{t:.0f}' for t in history), 'K')
print(f'end above balance: {history[-1] - 1000.0:.1f} K')

params.energy.surface_temperature_step_cap = 20.0  # K
surface_temperatures(True, calls=1)
print(f'time of the first call with a cap of 20 K: {solver.get_state().dt_actual:.2f} yr')
```

The script prints:

```text
held flux: 1100 872 1144 837 1174 K
flux that follows: 1100 1010 1001 1000 1000 K
end above balance: 0.2 K
time of the first call with a cap of 20 K: 0.47 yr
```

With the held flux the surface passes the balance at 1000 K in each call, and the swing grows. With the flux that follows, the surface goes to the balance and ends 0.2 K above it. With the cap the call ends after 0.47 years, when the surface has cooled by 20 K. In a coupled run the atmosphere module then gives a new flux. The reason for the swing, and which slope to use, are in [A surface flux that follows the surface temperature](../Explanations/surface_flux_slope.md).

## What to try next

- In sections 1 to 3, change `outer_boundary_value` and check that $F$ scales with $T_i - T_s$.
- In sections 1 to 3, use fewer nodes and watch the flux error grow as $(h/\delta)^2$. Set `number_of_nodes = 101` again before sections 5 and 6, which give the solver 100 cells.
- Make the calls of section 6 longer and give the line a wrong slope:
    1. Set `params.energy.surface_temperature_step_cap = None` and `params.solver.end_time = 20.0`.
    2. In `surface_temperatures`, change only the line that sets `bc.surface_flux_slope`, to `0.3 * slope if follow else None`.
    3. Print `surface_temperatures(True)`. The swing comes back: 1100, 792, 1397, 236, 2426 K.
    4. Use `0.6 * slope` in the same line. The swing dies out: 1100, 934, 1043, 972, 1019 K.
- Read how the solver sets the surface node in [Surface boundary conditions](../Explanations/surface_bc.md), and the validation cases in [Surface boundary](../Validation/surface.md).

[^cite-turcotte2014]: D. L. Turcotte, G. Schubert, *[Geodynamics](https://doi.org/10.1017/CBO9780511843877)*, 3rd edition, Cambridge University Press, 2014. [SciX](https://scixplorer.org/abs/2014geod.book.....T/abstract).
