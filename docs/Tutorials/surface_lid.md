# A crust on the magma ocean

In this tutorial you switch on the sub-grid surface lid, run a short cooling step of a mantle whose top cell has started to freeze, and read the crust from the solver output. You then follow the crust for a few years and see it thicken as the square root of time.

## What you will learn

- How to switch on the lid with `subgrid_lid = true`.
- How the lid changes the heat the planet loses.
- How to read the crust thickness and its temperatures from `SolverOutput`.
- How the lid runs on a constant-property column under a fixed surface temperature, and how to check its energy.
- How the open part of the surface follows the atmosphere in a call.
- How the crust goes on into the mesh once it is thicker than the top cell.

## What you need

- Aragog installed (see [Installation](../How-to/installation.md)).
- The SPIDER-format test tables, with `ARAGOG_TEST_EOS_DIR` pointing at them (see [First run](firstrun.md), step 1). This tutorial uses the equation-of-state tables. The lid also runs in one constant-properties mode (see [Surface lid](../Explanations/surface_lid.md#on-a-constant-property-column)).

## 1. Write the configuration

The mantle has 9 cells (10 nodes), from 3480 km to 6371 km radius, with a grey-body surface and no heat flow through the bottom. The lid runs with this grey-body surface, `outer_boundary_condition = 1`, or with a fixed surface temperature, `5`. The only new line is `subgrid_lid = true`. Nothing else changes: the other lid settings keep their defaults (see [Surface lid](../Explanations/surface_lid.md#settings-and-limits)).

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

With a prescribed flux, `outer_boundary_condition = 4`, the boundary value is the flux $F_\mathrm{atm}$ (W/m²) that the atmosphere takes from the surface in one call. A lid of weight $w$ covers the part $w$ of the surface. In the rest, the open part, the melt meets the atmosphere. By default the open part carries $(1 - w) F_\mathrm{atm}$ for the whole call. Four settings make it follow the melt below it, as the atmosphere would (see [The open part within a call](../Explanations/surface_lid.md#the-open-part-within-a-call)). Set all 4 or none; a partial set is refused. The settings are:

- `open_lid_flux`, $L$ (W/m²): the lid flux of the last atmosphere balance.
- `open_surface_slope`, $F'$ (W/m²/K): the extra atmosphere flux per K of surface warming.
- `open_skin_conductance`, $G$ (W/m²/K): the conduction from the melt to the open surface.
- `open_lid_conductance`, $G_l$ (W/m²/K): the conduction of the lid.

The open part per total area is then $A_\mathrm{open} = F_\mathrm{atm} - w L + (1 - w)\, G_\mathrm{eff}(w)\, \Delta T_m$, with $G_\mathrm{eff}(w) = G F' / (F' + w G_l + (1 - w) G)$. $\Delta T_m$ (K) is the rise since the call start of $T_m$, the top-node temperature but at least the lid base temperature.

These settings need `lid_mush_base = true`, and with it the solid rheology. `surface_temperature` holds the lid surface at 500 K. `run_open` turns the configuration of step 1 into a shell 25 km thick and starts it just above the solidus, at 559.5 J/kg/K. A call of length 0 gives the start state, and from it $G_l$ and $L = F_s$, the heat the lid conducts to its surface. $G$ = 200 W/m²/K is a skin of conductivity 2 W/m/K and thickness 1 cm, and $F' = 4 \sigma T^3$ = 28.4 W/m²/K is the slope of a black surface at the held 500 K, with $\sigma$ the Stefan-Boltzmann constant.

```python
from aragog import surface_lid

F_atm = 5000.0  # W/m^2: the flux the atmosphere takes from the surface in this call
S_start = 559.5  # J/kg/K: the whole shell, just above the solidus of the top cell
G = 200.0  # W/m^2/K: a skin of 2 W/m/K over 1 cm
Fp = 4 * 5.670374419e-8 * 500.0**3  # W/m^2/K: the slope of a black surface at 500 K


def run_open(end_yr, fields=None):
    lines = 'lid_mush_base = true\nsurface_temperature = 500.0\n'
    lines += ''.join(f'{name} = {value!r}\n' for name, value in (fields or {}).items())
    text = (
        config.replace('= 1        # grey-body surface', '= 4        # prescribed flux')
        .replace('outer_boundary_value = 0\n', f'outer_boundary_value = {F_atm}\n')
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


def lid_loss(out):
    """F_s [W/m^2]: the lid conducts from its base to its held surface."""
    return out.lid_conductance * (out.lid_T_base - out.lid_T_surface)


start = run_open(0.0)  # a call of length 0: the start state
L, G_lid = lid_loss(start), start.lid_conductance
T_m0 = max(start.T_basic[-1], start.lid_T_base)
fields = dict(
    open_lid_flux=L, open_surface_slope=Fp, open_skin_conductance=G, open_lid_conductance=G_lid
)
print(f'start: w = {start.lid_weight:.3f}, L = {L:.1f} W/m^2, G_l = {G_lid:.2f} W/m^2/K')
print(f'loss at the start: {run_open(0.0, fields).heat_flux[-1]:.1f} W/m^2 with the fields, '
      f'{start.heat_flux[-1]:.1f} W/m^2 without')
for t in (0.1, 0.3):
    on, off = run_open(t, fields), run_open(t)
    w, dT_m = on.lid_weight, max(on.T_basic[-1], on.lid_T_base) - T_m0
    A_open = on.heat_flux[-1] - w * lid_loss(on)
    want = surface_lid.open_part_total(w, F_atm, L, Fp, G, G_lid, dT_m)
    response = (1 - w) * surface_lid.open_conductance(w, Fp, G, G_lid) * dT_m
    print(f't = {t} yr: w = {w:.3f}, dT_m = {dT_m:.3f} K')
    print(f'  open part {A_open:.1f}, formula {want:.1f}, response {response:.1f} W/m^2')
    A_off = off.heat_flux[-1] - off.lid_weight * lid_loss(off)
    A_row = (1 - off.lid_weight) * F_atm
    print(f'  without the fields: open part {A_off:.1f}, (1 - w) F_atm {A_row:.1f} W/m^2')
    assert abs(A_open - want) < 1e-6 * abs(want)
```

The output:

```text
start: w = 0.129, L = 7522.9 W/m^2, G_l = 8.00 W/m^2/K
loss at the start: 5000.0 W/m^2 with the fields, 5325.7 W/m^2 without
t = 0.1 yr: w = 0.149, dT_m = -0.201 K
  open part 3874.0, formula 3874.0, response -4.8 W/m^2
  without the fields: open part 4246.6, (1 - w) F_atm 4246.6 W/m^2
t = 0.3 yr: w = 0.195, dT_m = -0.584 K
  open part 3518.5, formula 3518.5, response -14.0 W/m^2
  without the fields: open part 3988.6, (1 - w) F_atm 3988.6 W/m^2
```

What to look at. With the fields, the planet starts the call at $F_\mathrm{atm}$, 5000 W/m². Without them it loses more, because the thin lid conducts 7523 W/m² over its part. The melt at the top then cools by 0.20 K and 0.58 K. The open part of the run equals the formula at both states. Its response is negative and small, -4.8 and -14.0 W/m²: a cooler melt warms the surface less, so the atmosphere takes less. Most of the drop of the open part comes from the term $w L$, which grows as $w$ rises. Without the fields the open part stays at $(1 - w) F_\mathrm{atm}$ and does not see the melt; that run reaches other states, so its weights differ.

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


for t in (200.0, 1000.0):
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
t = 200 yr: lid 331 m, solid cells 0, front 331 m deep
  surface flux 28.28 W/m^2, rest of the top cell 1440 K
t = 1000 yr: lid 444 m, solid cells 1, front 831 m deep
  surface flux 12.05 W/m^2, rest of the top cell 1401 K
```

What to look at. At 200 years the crust is the lid alone. The rest of the top cell is at its solidus, 1440 K. At 1000 years the lid stands at its stop, 0.8 of the top cell or 444 m. The rest of the top cell is rock and has cooled to 1401 K, and the front lies in the second cell, 831 m deep. The front has moved 2.5 times deeper in 5 times the time, close to the factor $\sqrt{5}$ = 2.24 of a crust that grows with the square root of time, as in step 3, although it has left the top cell. The flux falls by a factor of 2.3.

## What next

- [Surface lid](../Explanations/surface_lid.md) explains the two lid states, the profile, the hand-over to the mesh and the crust that is thicker than the top cell.
- [Surface lid validation](../Validation/surface_lid.md) compares the lid with textbook solutions.
