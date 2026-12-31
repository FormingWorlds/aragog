# A crust on the magma ocean

A coarse mesh gets the heat loss of a freezing surface wrong, and the sub-grid surface lid corrects this. In this tutorial you switch on the lid and run a short cooling step of a mantle whose top cell has started to freeze. You read the crust from the solver output and compare the run with one without the lid. You then follow the crust for a few years and see it thicken as the square root of time.

## What you will learn

- How to switch on the lid with `subgrid_lid = true`.
- How the lid changes the heat the planet loses.
- How to read the crust thickness and its temperatures from `SolverOutput`.
- How the lid runs on a constant-property column under a fixed surface temperature, and how to check its energy.
- How the open part of the surface follows the atmosphere in a call.
- How the crust goes on into the mesh once it is thicker than the top cell.
- How the crystals that stay and the heat of the rising melt set the growth of the crust.

## What you need

- Aragog installed (see [Installation](../How-to/installation.md)).
- The SPIDER-format test tables, with `ARAGOG_TEST_EOS_DIR` pointing at them (see [First run](firstrun.md), step 1). This tutorial uses the equation-of-state tables. The lid also runs in one constant-properties mode (see [Surface lid](../Explanations/surface_lid.md#on-a-constant-property-column)).

## 1. Write the configuration

The mantle has 9 cells (10 nodes), from 3480 km to 6371 km radius, with a grey-body surface and no heat flow through the bottom. The lid runs with 3 values of `outer_boundary_condition`: `1`, this grey-body surface; `5`, a fixed surface temperature; and `4`, a prescribed flux, when `lid_mush_base = true` ([section 5](#5-the-open-part-follows-the-atmosphere)). The only new line is `subgrid_lid = true`. Nothing else changes: the other lid settings keep their defaults (see [Surface lid](../Explanations/surface_lid.md#settings-and-limits)).

```python
import os
from pathlib import Path

config = """
[solver]
start_time = 0
end_time = 1
atol = 1e-8
rtol = 1e-8

[boundary_conditions]
outer_boundary_condition = 1        # grey-body surface
outer_boundary_value = 0
inner_boundary_condition = 2        # prescribed flux at the bottom
inner_boundary_value = 0            # W/m^2: no heat crosses the bottom
emissivity = 1
equilibrium_temperature = 255
core_heat_capacity = 880
core_bc = "quasi_steady"
subgrid_lid = true                  # carry a crust thinner than the top cell

[mesh]
outer_radius = 6371000
inner_radius = 3480000
number_of_nodes = 10
mixing_length_profile = "nearest_boundary"
core_density = 10500
eos_method = 1

[energy]
conduction = true
convection = true
gravitational_separation = false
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
viscosity = 10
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
grain_size = 1.0e-3
"""
Path('surface_lid.toml').write_text(config)
```

## 2. Run with and without the lid

Each cell starts at the entropy 3050 J/kg/K. At the pressure of the top cell, 7.8 GPa, this is in the mush, with a melt fraction of 0.36. The top cell of this coarse mesh is 380 km thick, and the lid takes its base temperature at the pressure of the top-cell centre: the solidus there is 2149 K, against 1439 K at the surface. The run shows how the lid works, so its crust thickness and temperatures below are numbers of this coarse mesh, not physical values; for a real planet use a mesh with a thin top cell (see [Settings and limits](../Explanations/surface_lid.md#settings-and-limits)). The function `run` builds a solver from the file, sets the end time and the lid switch, and runs one call.

```python
from aragog.solver import EntropySolver

eos_dir = os.environ['ARAGOG_TEST_EOS_DIR']


def run(end_yr, lid=True):
    solver = EntropySolver.from_file(filename='surface_lid.toml', eos_dir=eos_dir)
    solver.parameters.boundary_conditions.subgrid_lid = lid
    solver.parameters.solver.end_time = end_yr
    solver.initialize()
    solver.set_initial_entropy(3050.0)
    solver.solve()
    return solver.get_state()


on, off = run(1.0), run(1.0, lid=False)
print(f'surface flux with the lid:    {on.heat_flux[-1]:12.1f} W/m^2')
print(f'surface flux without the lid: {off.heat_flux[-1]:12.1f} W/m^2')
print(f'lid thickness {on.lid_delta:.3f} m, weight {on.lid_weight:.3f}')
print(f'temperatures: surface {on.lid_T_surface:.1f} K, mean {on.lid_T_mean:.1f} K, base {on.lid_T_base:.1f} K')
```

The output:

```text
surface flux with the lid:          1745.8 W/m^2
surface flux without the lid:     641938.0 W/m^2
lid thickness 4.245 m, weight 1.000
temperatures: surface 432.6 K, mean 1324.0 K, base 2149.0 K
```

Without the lid, the surface node has the temperature of the hot top cell, and the grey body radiates 6.4 × 10⁵ W/m². With the lid, a crust 4.2 m thick has formed after one year; its surface has cooled to 433 K, and the planet loses 1746 W/m², about 368 times less. The lid base sits at the solidus of the top-cell pressure, 2149 K. The weight 1 says that the lid acts in full.

## 3. Watch the crust grow

A crust that freezes over melt thickens as the square root of time (see [Surface lid](../Validation/surface_lid.md#a-crust-growing-over-melt)). Run to 1, 4 and 16 years:

```python
import numpy as np

for t in (1.0, 4.0, 16.0):
    out = run(t)
    print(f't = {t:4.0f} yr: delta = {out.lid_delta:7.3f} m, delta / sqrt(t) = {out.lid_delta / np.sqrt(t):.3f} m/yr^0.5')
```

```text
t =    1 yr: delta =   4.245 m, delta / sqrt(t) = 4.245 m/yr^0.5
t =    4 yr: delta =   8.580 m, delta / sqrt(t) = 4.290 m/yr^0.5
t =   16 yr: delta =  17.332 m, delta / sqrt(t) = 4.333 m/yr^0.5
```

The thickness grows by a factor 4.08 over a 16-fold time, and $\delta / \sqrt{t}$ changes by 2 %. The lid starts as a thin phantom crust of 0.5 m, not on the textbook profile, and the ratio still rises slowly.

## 4. The lid on a constant-property column

The stagnant-lid benchmarks of [Solid-state convection](../Validation/solid_state_convection.md#the-top-slope-against-published-convection-grids) use constant material properties and a fixed surface temperature. The lid runs there in one mode: no equation-of-state tables, the solid rheology on, and the `'lid'` closure, whose stagnant lid gives the base of the crust (see [On a constant-property column](../Explanations/surface_lid.md#on-a-constant-property-column)).

The function below takes the configuration of step 1 and changes it to a shell 300 km thick on 20 nodes of the uniform mesh (cells of 16 km), with the surface held at 300 K, constant properties and the solid rheology. It passes `entropy_eos=None`, because the lid refuses this mode when tables are attached. The shell starts at 3200 J/kg/K at the bottom and 2800 J/kg/K at the top, 1878 K and 1363 K.

The function sets `cmb_cell_thickness = 0`, because the benchmarks run on the uniform mesh; with the default 3000 m CMB cell the cells of the upper mantle are larger and the start profile differs. `phase_solid.viscosity = 1e16` Pa s is a demonstration value, chosen so that the stagnant lid of the closure starts thin and the sub-grid lid hands over within a short run. With 1e21 Pa s the lid-base isotherm of the closure already lies about 100 km deep at the start, 6 cells of this mesh, so the lid hands over at once.

```python
import numpy as np
from aragog.config import Config
from aragog.parser import SolidRheologyParams


def run_constant(end_yr):
    config = Config.from_file('surface_lid.toml')
    config.solver.end_time = end_yr
    config.mesh.number_of_nodes = 20
    config.mesh.inner_radius = 6071000.0  # a shell 300 km thick
    config.mesh.cmb_cell_thickness = 0.0  # the uniform mesh of the benchmarks
    bc = config.boundary_conditions
    bc.outer_boundary_condition, bc.outer_boundary_value = 5, 300.0  # surface held at 300 K
    bc.subgrid_lid, bc.lid_handover_cells = True, 1
    pm = config.phase_mixed
    pm.const_properties = True
    pm.const_T_ref, pm.const_S_ref = 1600.0, 3000.0  # T = 1600 K at S = 3000 J/kg/K
    pm.const_rho, pm.const_Cp, pm.const_cond = 3300.0, 1250.0, 3.0
    config.phase_solid.viscosity = 1e16  # a demonstration value, see the text
    config.phase_solid.rheology = SolidRheologyParams(enabled=True, stress_closure_mode='lid')
    solver = EntropySolver(config, entropy_eos=None)  # no tables: the constant-property mode
    solver.initialize()
    solver.set_initial_entropy(np.linspace(3200.0, 2800.0, config.mesh.number_of_nodes - 1))
    solver.solve()
    return solver.get_state()


out = run_constant(2.7e5)
powers = out.step_dE_F_int_J + out.step_dE_F_cmb_J + out.step_dE_Q_radio_J + out.step_dE_Q_tidal_J
print(f'hand-over at {out.lid_handover_time:.4g} yr, lid thickness now {out.lid_delta:.1f} m')
print(f'heat content change {out.step_dE_state_heat_J:.4e} J, integrated powers {powers:.4e} J')
print(f'relative miss {out.step_dE_state_heat_J / powers - 1:.1e}, solver residual below 1e-12: {abs(out.step_solver_residual_J / out.step_dE_F_int_J) < 1e-12}')
assert abs(out.lid_handover_time / 2.417e5 - 1.0) < 1e-3
assert abs(out.step_dE_state_heat_J / powers - 1.0) < 1e-4
```

The output (about 50 s):

```text
hand-over at 2.417e+05 yr, lid thickness now 0.0 m
heat content change -6.0877e+27 J, integrated powers -6.0878e+27 J
relative miss -1.3e-05, solver residual below 1e-12: True
```

What to look at. The crust grows under the cold surface until the isotherm of the stagnant lid has moved below the top cell; then, at 2.4 × 10⁵ years, the lid hands its crust to the mesh, and its thickness is 0. The energy of the shell and the lid together changes by the heat that leaves through the surface: the change of the heat content and the time integral of the surface power agree to 1.3 × 10⁻⁵, and the solver residual is at round-off.

The miss falls as the solver tolerance falls, to 5.47 × 10⁻⁶, 2.39 × 10⁻⁶ and 1.08 × 10⁻⁶ at 10⁻⁹, 10⁻¹⁰ and 10⁻¹¹ against 10⁻⁸ here, which fits an error of the time integration over the steps. The check of the heat of the lid alone, its sub-ledger, is part of the [validation of the lid on the stagnant-lid benchmarks](../Validation/surface_lid.md#the-lid-on-the-stagnant-lid-benchmarks).

## 5. The open part follows the atmosphere

With a prescribed flux, `outer_boundary_condition = 4`, the boundary value is the flux $F_\mathrm{atm}$ (W/m²) that the atmosphere takes from the surface. A lid of weight $w$ covers the fraction $w$ of the surface. In the rest, the open part, the melt meets the atmosphere. By default the open part carries $(1 - w) F_\mathrm{atm}$ for the whole call. Four settings let the surface follow the melt and the lid instead (see [The open part within a call](../Explanations/surface_lid.md#the-open-part-within-a-call)). Set all 4 or none; a partial set is refused. The settings are:

- `open_surface_slope`, $F'$ (W/m²/K): the extra atmosphere flux per K of surface warming.
- `open_skin_conductance`, $G$ (W/m²/K): the conductance from the melt to the open surface, through a thin surface layer called the *skin*.
- `open_lid_flux` (W/m²) and `open_lid_conductance` (W/m²/K): the flux and the conductance of the lid in the last atmosphere solve. The solver takes both from the state of the lid and does not use these values, so 0 is a valid choice.

The planet then loses $F_\mathrm{atm} + F' (T_s - T_\mathrm{ref})$. $T_s$ (K) is the surface temperature that the lid and the open melt share, and $T_\mathrm{ref}$ (K) is its value in the last atmosphere solve, the setting `surface_temperature`.

These settings need `lid_mush_base = true`, and with it the solid rheology. `run_open` turns the configuration of step 1 into a shell 25 km thick and starts it just above the solidus, at 559.5 J/kg/K. The atmosphere of this example is empty: the surface radiates as a black body, $\sigma T_s^4$, with $\sigma$ the Stefan-Boltzmann constant. Its slope is $F' = 4 \sigma T_s^3$. The start must be in balance, as after an atmosphere solve:

1. A call of length 0 gives the melt temperature.
2. `brentq` finds the surface temperature at which the skin conducts what the surface radiates.

$G$ = 200 W/m²/K is a skin of conductivity 2 W/m/K and thickness 1 cm.

```python
from scipy.optimize import brentq

SIGMA = 5.670374419e-8  # W/m^2/K^4
S_start = 559.5  # J/kg/K: the whole shell, just above the solidus of the top cell
G = 200.0  # W/m^2/K: a skin of 2 W/m/K over 1 cm


def run_open(end_yr, T_s, fields=None):
    lines = f'lid_mush_base = true\nsurface_temperature = {T_s!r}\n'
    lines += ''.join(f'{name} = {value!r}\n' for name, value in (fields or {}).items())
    text = (
        config.replace('= 1        # grey-body surface', '= 4        # prescribed flux')
        .replace('outer_boundary_value = 0\n', f'outer_boundary_value = {SIGMA * T_s**4!r}\n')
        .replace('inner_radius = 3480000', 'inner_radius = 6346000')  # a shell 25 km thick
        .replace('[boundary_conditions]\n', '[boundary_conditions]\n' + lines)
    )
    Path('open_part.toml').write_text(text + '\n[phase_solid.rheology]\nenabled = true\n')
    solver = EntropySolver.from_file(filename='open_part.toml', eos_dir=eos_dir)
    solver.parameters.solver.end_time = end_yr
    solver.initialize()
    solver.set_initial_entropy(S_start)
    solver.solve()
    return solver.get_state()


T_m = run_open(0.0, 1000.0).T_basic[-1]  # K: a call of length 0 gives the melt temperature
T_s = brentq(lambda T: SIGMA * T**4 - G * (T_m - T), 300.0, T_m)  # K: the surface in balance
F_atm, Fp = SIGMA * T_s**4, 4 * SIGMA * T_s**3
fields = dict(
    open_lid_flux=0.0, open_surface_slope=Fp, open_skin_conductance=G, open_lid_conductance=0.0
)
start = run_open(0.0, T_s, fields)
print(f'start: melt {T_m:.1f} K, surface {T_s:.1f} K, loss {start.heat_flux[-1] / 1e3:.2f} kW/m^2')
for t in (0.1, 0.3):
    on, off = run_open(t, T_s, fields), run_open(t, T_s)
    loss, want = on.heat_flux[-1], F_atm + Fp * (on.lid_T_surface - T_s)
    print(f't = {t} yr: melt {on.T_basic[-1]:.1f} K, surface {on.lid_T_surface:.1f} K, '
          f'lid weight {on.lid_weight:.3f}')
    print(f'  loss {loss / 1e3:.2f}, tangent {want / 1e3:.2f}, '
          f'black surface {SIGMA * on.lid_T_surface**4 / 1e3:.2f} kW/m^2')
    print(f'  without the fields: loss {off.heat_flux[-1] / 1e3:.2f} kW/m^2')
    assert abs(loss - want) < 1e-9 * F_atm
```

The output:

```text
start: melt 1455.2 K, surface 1075.6 K, loss 75.90 kW/m^2
t = 0.1 yr: melt 1451.9 K, surface 1074.1 K, lid weight 0.001
  loss 75.49, tangent 75.49, black surface 75.49 kW/m^2
  without the fields: loss 75.85 kW/m^2
t = 0.3 yr: melt 1446.7 K, surface 843.9 K, lid weight 0.930
  loss 10.49, tangent 10.49, black surface 28.76 kW/m^2
  without the fields: loss 45.56 kW/m^2
```

What to look at. After 0.1 years the melt has cooled by 3.3 K and the surface by 1.5 K, so the planet loses about 0.4 kW/m² less than at the start. The line through the start (`tangent` in the output) and the black surface agree there to 0.01 kW/m². Without the 4 settings the loss does not see the melt and falls by only 0.05 kW/m².

After 0.3 years the lid covers 93 % of the surface, which has cooled to 844 K. The loss still lies on the line, but a black surface at 844 K loses 28.76 kW/m², 2.7 times the 10.49 kW/m² of the line. The line is good near its start only. A run that closes its lid needs shorter calls, with a new atmosphere solve after each one.

## 6. A crust thicker than the top cell

What does `lid_delta` measure once the crust fills the top cell? With `lid_mush_base` the lid stays in the top cell, and the solid cells below it carry the rest of the crust, so `lid_delta` is then a part of the crust and not its depth (see [A crust thicker than the top cell](../Explanations/surface_lid.md#a-crust-thicker-than-the-top-cell)). To see this in a short run, `run_crust` makes the shell 5 km thick, so that a cell is 556 m thick, switches the convection off and starts every cell 2 J/kg/K above its solidus, with almost no melt left to freeze.

The front lies in the first cell from the top that still holds melt. Read its depth from the number $n$ of solid cells above that cell:

- For $n = 0$ the crust is the lid, and the front depth is `lid_delta`.
- For $n$ of 1 or more, part of the next cell is frozen. With $X$ \[J/kg/K\] the entropy of a cell above its solidus, that fraction is $x = 1 - X_\mathrm{front} / X_\mathrm{below}$. This needs melt in the cell below the front, which the example checks.

```python
def run_crust(end_yr):
    text = (
        config.replace('inner_radius = 3480000', 'inner_radius = 6366000')  # a shell 5 km thick
        .replace('equilibrium_temperature = 255', 'equilibrium_temperature = 500')
        .replace('convection = true', 'convection = false')
        .replace('tol = 1e-8', 'tol = 1e-6')
        .replace('subgrid_lid = true ', 'lid_mush_base = true\nsubgrid_lid = true ')
    )
    Path('crust.toml').write_text(text + '\n[phase_solid.rheology]\nenabled = true\n')
    solver = EntropySolver.from_file(filename='crust.toml', eos_dir=eos_dir)
    solver.parameters.solver.end_time = end_yr
    solver.initialize()
    P = np.ravel(solver.evaluator.mesh.staggered_pressure)
    S_sol = solver.entropy_eos.solidus_entropy(P)
    solver.set_initial_entropy(S_sol + 2.0)  # J/kg/K
    solver.solve()
    return solver.get_state(), S_sol


for t in (250.0, 1250.0):
    out, S_sol = run_crust(t)
    X = (out.S_final - S_sol)[::-1]  # J/kg/K above the solidus, top cell first
    depth = out.r_basic[-1] - out.r_basic[::-1]  # m, cell faces from the surface down
    n = int(np.flatnonzero(X > 0.0)[0])  # solid cells above the front
    assert X[n + 1] > 0.0, 'no melt below the front'
    x = np.clip(1 - X[n] / X[n + 1], 0.0, 1.0)
    front = depth[n] + x * (depth[n + 1] - depth[n]) if n else out.lid_delta
    print(f't = {t:.0f} yr: lid {out.lid_delta:.0f} m, solid cells {n}, front {front:.0f} m deep')
    print(f'  surface flux {out.heat_flux[-1]:.2f} W/m^2, rest of the top cell {out.T_stag[-1]:.0f} K')
```

The output (about 65 s):

```text
t = 250 yr: lid 320 m, solid cells 0, front 320 m deep
  surface flux 29.13 W/m^2, rest of the top cell 1440 K
t = 1250 yr: lid 444 m, solid cells 1, front 747 m deep
  surface flux 12.35 W/m^2, rest of the top cell 1411 K
```

What to look at. At 250 years the crust is the lid alone. The rest of the top cell is at its solidus, 1440 K. At 1250 years the lid stands at its stop, 0.8 of the top cell or 444 m. The rest of the top cell is rock and has cooled to 1411 K, and the front lies in the second cell, 747 m deep. The front has moved 2.3 times deeper in 5 times the time, close to the factor $\sqrt{5}$ = 2.24 of a crust that grows with the square root of time, as in step 3, although it has left the top cell. The flux falls by a factor of 2.4.

## 7. Let the melt supply set the growth rate

Use the configuration from step 1 with the solid rheology and gravitational separation.
This example compares the two limits for the fraction of crystals that stay on the lid.
The [heat balance](../Explanations/surface_lid.md#heat-and-melt-supplied-to-the-crust) uses the same mass flux of melt as the column.

```python
def run_supply(share):
    text = (
        config.replace('[boundary_conditions]\n', '[boundary_conditions]\n'
                       'lid_mush_base = true\nlid_base_supply = true\n'
                       f'lid_crystal_retention = {share}\n')
        .replace('[phase_mixed]\n', '[phase_mixed]\nseparation_viscosity = "melt"\n')
        .replace('gravitational_separation = false', 'gravitational_separation = true')
        .replace('inner_radius = 3480000', 'inner_radius = 6366000')
    )
    Path('supply.toml').write_text(text + '\n[phase_solid.rheology]\nenabled = true\n')
    column = EntropySolver.from_file(filename='supply.toml', eos_dir=eos_dir)
    column.parameters.solver.end_time = 0.01
    column.initialize()
    pressure = np.ravel(column.evaluator.mesh.staggered_pressure)
    column.set_initial_entropy(column.entropy_eos.solidus_entropy(pressure) + 20.0)
    column.solve()
    return column.get_state()


for share in (0.0, 1.0):
    state = run_supply(share)
    print(f'retained {share:.1f}: lid {state.lid_delta:.3f} m, limit over melt {state.lid_stop_with_melt}')
```

The output (about 12 s):

```text
retained 0.0: lid 1.647 m, limit over melt False
retained 1.0: lid 1.647 m, limit over melt False
```

The flag is true when the thickness limit stops the growth of a lid over melt.
Both fractions give the same thickness after 0.01 yr: the top cell holds less than 1% melt, and at this fraction no melt rises to the lid.
For an example where retention affects the speed, see [growth after closure](../Validation/surface_lid.md#growth-after-the-lid-closes).
Use this short calculation to check the settings. The early thickness depends on the [top cell width](../Explanations/surface_lid.md#limits-of-a-supply-estimate).

### The heat of the rising melt

How much does `separation_heat` change the speed of the lid? This setting picks the heat that the rising melt brings ([the choice of the melt heat](../Explanations/surface_lid.md#the-choice-of-the-melt-heat)). The run above has too little melt to show a difference. This example calls the growth law without a solver, for the test tables at 5 GPa:

- `heat_of_moving_melt` gives the heat of the rising melt at the solidus and at the liquidus.
- `counterflow_heat` gives the heat that melt carries against the crystals for each kilogram of melt that arrives.
- `lid_growth_rate` gives the speed of the base of the lid. `counterflow=None` gives the freezing melt the heat of the whole interval. For the choice `"interval"` the argument `melt` must hold that heat too. Here `melt` is so large that it does not limit the speed.

The lid takes 5 W/m² more heat than conduction and convection bring, much melt can rise, and all crystals stay:

```python
from aragog.eos.entropy import EntropyEOS
from aragog.lid_supply import counterflow_heat, lid_growth_rate
from aragog.separation import heat_of_moving_melt

eos, pressure = EntropyEOS(Path(eos_dir)), np.array([5.0e9])
# Heat of the moving melt at the solidus and at the liquidus [J/kg]
first, last = (heat.item() for heat in heat_of_moving_melt(eos, pressure, 'phase'))
whole = eos.latent_heat(pressure).item()  # from the solidus to the liquidus [J/kg]
solidus = eos.solidus_entropy(pressure).item()
span = eos.liquidus_entropy(pressure).item() - solidus
for x in (0.1, 0.3, 0.6):
    entropy = np.linspace(solidus, solidus + x * span, 201)
    # Heat of the cell above the solidus [J/kg]
    excess = np.trapezoid(eos.temperature(np.full(201, 5.0e9), entropy), entropy)
    state = dict(
        q_b=5.0,  # conduction into the lid [W/m^2]
        F_c=0.0,  # conduction and convection from below [W/m^2]
        melt=1.0e3,  # heat that rising melt can bring [W/m^2]
        rho=3500.0,  # density of the top cell [kg/m^3]
        dh=excess,  # from the solidus to the cell [J/kg]
        heat=whole,  # from the solidus to the liquidus [J/kg]
        dh_melt=0.3 * whole,  # for a lid that melts from below only [J/kg]
        retention=1.0,  # all crystals stay on the lid
    )
    speeds = [
        lid_growth_rate(**state, counterflow=counterflow)[0]
        for counterflow in (counterflow_heat(x, first, last, retention=1.0), None)
    ]
    phase, interval = (1.0e3 * 365.25 * 86400.0 * speed for speed in speeds)
    print(f'{x:.0%} melt: {phase:.1f} mm/yr with "phase", {interval:.1f} mm/yr with "interval"')
```

The output:

```text
10% melt: 5.0 mm/yr with "phase", 4.0 mm/yr with "interval"
30% melt: 5.0 mm/yr with "phase", 4.0 mm/yr with "interval"
60% melt: 4.7 mm/yr with "phase", 4.0 mm/yr with "interval"
```

With `"interval"` each kilogram of melt counts as melt at the liquidus, whatever the melt fraction. With the default `"phase"` it has the temperature of the cell, brings less heat, and the lid grows faster. The heat of melting of these test tables is about 10 times that of rock. With tables of MgSiO3 at 40 MPa the [difference](../Explanations/surface_lid.md#the-choice-of-the-melt-heat) is a factor of 1.8 at 14% melt.

## What next

- [Surface lid](../Explanations/surface_lid.md) explains the two lid states, the profile, the hand-over to the mesh and the crust that is thicker than the top cell.
- [Surface lid validation](../Validation/surface_lid.md) compares the lid with textbook solutions.
