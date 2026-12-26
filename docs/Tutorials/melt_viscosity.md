# The viscosity of a magma ocean

Does it matter how easily the melt of a magma ocean flows? In this tutorial you evaluate the viscosity law for liquid MgSiO$_3$, and then cool a molten column 2 times: with a constant viscosity of 100 Pa s and with the law.

## What you will learn

- How to calculate the viscosity of the melt at a temperature and a pressure.
- How to switch the law on (`melt_viscosity = "mgsio3"`).
- How the viscosity of the melt changes the place where the crystals of a cooling column end up.

[The viscosity of the melt](../Explanations/melt_viscosity.md) explains the law and its limits.

## What you need

- Aragog installed (see [Installation](../How-to/installation.md)).
- A clone of the Aragog repository. Run the blocks in one Python session from its root. The tables come from the file `tests/validation/data/paleos_mush_cut.npz`: a part of the PALEOS tables of MgSiO$_3$, from 4.2 to 143 GPa.
- About 1 minute of computing time.

## 1. Evaluate the law

The function takes the temperature in K and the pressure in Pa. It returns the decimal logarithm of the viscosity in Pa s.

```python
import numpy as np

from aragog.rheology_melt import log10_melt_viscosity

pressure = np.array([0.0, 25e9, 135e9])  # Pa
print('   T [K]     0 GPa    25 GPa   135 GPa')
for T in (3000.0, 4000.0, 5000.0, 6000.0):
    viscosity = 10 ** log10_melt_viscosity(T, pressure)  # Pa s
    print(f'{T:8.0f}', *(f'{eta:9.2g}' for eta in viscosity))
```

```text
   T [K]     0 GPa    25 GPa   135 GPa
    3000    0.0073     0.031       3.3
    4000    0.0025    0.0063      0.15
    5000    0.0015    0.0029     0.033
    6000    0.0011    0.0018     0.013
```

The melt gets thinner to the lower left of the table: hotter and at a lower pressure. All values are far below 100 Pa s.

## 2. Write the tables

Aragog reads the properties of rock from text files with 5 header lines. This block writes them to the folder `melt_tables`.

```python
from pathlib import Path

tables = Path('melt_tables')
tables.mkdir(exist_ok=True)
with np.load('tests/validation/data/paleos_mush_cut.npz') as cut:
    for name in cut.files:
        phase = name.rsplit('_', 1)[-1]
        if phase == 'P-S':  # solidus and liquidus: entropy against pressure
            rows = cut[name].T
            header = f'5 {len(rows)}\n\n\n\n1 1'
        elif cut[name].ndim == 2:  # a property of 1 phase on its P-S grid
            P, S = cut[f'P_{phase}'], cut[f'S_{phase}']
            s, p = np.meshgrid(S, P, indexing='ij')
            rows = np.column_stack([p.ravel(), s.ravel(), cut[name].T.ravel()])
            header = f'5 {P.size} {S.size}\n\n\n\n1 1 1'
        else:
            continue
        np.savetxt(tables / f'{name}.dat', rows, header=header)
print(len(list(tables.glob('*.dat'))), 'tables')
```

```text
10 tables
```

## 3. Describe the column

The column has 20 cells between 5 GPa and the core. It loses 10$^6$ W m$^{-2}$ at the top, the heat loss of a black surface at 2050 K. At the start it is molten everywhere.

The only difference between the 2 runs is the last line.

```python
def config(melt_viscosity):
    """Settings of the column with one of the 2 viscosities of the melt."""
    return f"""
[solver]
start_time = 0
end_time = 300                       # yr
atol = 1e-8
rtol = 1e-8

[boundary_conditions]
outer_boundary_condition = 4         # prescribed heat flux
outer_boundary_value = 1.0e6         # W/m^2
inner_boundary_condition = 2         # prescribed heat flux
inner_boundary_value = 0.0
emissivity = 1
equilibrium_temperature = 255
core_heat_capacity = 880
core_bc = "quasi_steady"

[mesh]
outer_radius = 6.233e6               # m
inner_radius = 3.48e6                # m
surface_pressure = 5e9               # Pa, the top of the column
number_of_nodes = 21                 # 20 cells
cmb_cell_thickness = 0
mixing_length_profile = "constant"
core_density = 10500
eos_method = 1

[energy]
conduction = true
convection = true
gravitational_separation = true      # crystals sink, melt rises
mixing = false
radionuclides = false
tidal = false

[initial_condition]
initial_condition = 1
surface_temperature = 3500
basal_temperature = 3500

[phase_liquid]
density = 4000
viscosity = 100                      # Pa s, read with melt_viscosity = "constant"
heat_capacity = 1000
melt_fraction = 1
thermal_conductivity = 4
thermal_expansivity = 3e-5

[phase_solid]
density = 4200
viscosity = 1e21                     # Pa s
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
grain_size = 1.0e-3                  # m
separation_viscosity = "mixture"
melt_viscosity = "{melt_viscosity}"
"""
```

## 4. Cool the column 2 times

An entropy of 4770 J kg$^{-1}$ K$^{-1}$ lies just above the liquidus at the base, so every cell starts as clear melt. We cool the column for 300 yr.

```python
from aragog.solver import EntropySolver


def cooled(melt_viscosity):
    """Cool the molten column for 300 yr and return its last state."""
    Path('melt.toml').write_text(config(melt_viscosity))
    solver = EntropySolver.from_file(filename='melt.toml', eos_dir=tables)
    solver.initialize()
    solver.set_initial_entropy(np.full(20, 4770.0))
    solver.solve()
    return solver.get_state()


runs = {name: cooled(name) for name in ('constant', 'mgsio3')}
for name, out in runs.items():
    print(f'{name:8}  {100 * out.Phi_global:.1f} % melt, {out.T_magma:.0f} K at the top')
```

```text
constant  91.5 % melt, 3290 K at the top
mgsio3    88.5 % melt, 3591 K at the top
```

Both columns have lost the same heat, but the second one is hotter and holds less melt. Its run also takes longer, because the cells freeze one after another ([what it costs](../Explanations/melt_viscosity.md#what-it-costs)).

## 5. Look inside

The 2 columns are not alike. This table shows every 2nd cell, from the base to the top: the melt fraction in % and the viscosity in Pa s.

```python
print('              100 Pa s          law')
print(' P [GPa]   melt   visc.    melt   visc.')
constant, law = runs['constant'], runs['mgsio3']
for i in range(0, 20, 2):
    row = f'{constant.P_stag[i] / 1e9:8.0f}'
    for out in (constant, law):
        row += f'{100 * out.phi_stag[i]:7.0f} {out.visc_stag[i]:7.0e}'
    print(row)
```

```text
              100 Pa s          law
 P [GPa]   melt   visc.    melt   visc.
     139     86   1e+02     53   9e+01
     125     86   1e+02     54   3e+01
     112     86   1e+02     54   2e+01
      98     86   1e+02     55   7e+00
      84     87   1e+02    100   1e-02
      70     87   1e+02    100   1e-02
      56     89   1e+02    100   9e-03
      42     92   1e+02    100   8e-03
      28     97   1e+02    100   6e-03
      15    100   1e+02    100   4e-03
```

![Melt fraction and viscosity against pressure in both columns after 300 yr](../assets/validation/melt_viscosity_column.svg#only-light){ width="100%" }
![Melt fraction and viscosity against pressure in both columns after 300 yr](../assets/validation/melt_viscosity_column_dark.svg#only-dark){ width="100%" }

The plot shows all 20 cells, with the base of the mantle at the bottom.

- **With 100 Pa s** 17 of the 20 cells hold crystals. The crystals sink through the stiff melt so slowly that they stay close to where they form, and most of the column is a mush.
- **With the law** the melt is about 10,000 times thinner. Crystals sink fast and collect at the base. There they form a mush of 8 cells below a magma ocean of clear melt. The lowest 7 cells hold 53 to 55 % melt: with more crystals the mush gets stiffer, and the crystals settle slowly.

The top of the second column is about 300 K hotter. The heat that both columns lost is the same, because the configuration fixes the heat flux at the surface. In the second column more of this heat is the latent heat of the crystals at the base, so the melt above cools less. In a planet the heat flux follows the temperature of the surface, so there the viscosity also changes how fast the mantle loses its heat.

## Where next

- Set `viscosity = 0.02` in `[phase_liquid]` and run `"constant"` again. The top of the column ends within 3 K of the run with the law: once the melt is thin, its exact viscosity matters little there.
- In [PROTEUS](https://proteus-framework.org/PROTEUS/) the law is `interior_energetics.melt_viscosity = "mgsio3"`. There it also sets the thickness of the thin layer at the surface.
- To add a law of your own, write a function `law(temperature, pressure, xp=np)` in `src/aragog/rheology_melt.py` that returns the decimal logarithm of the viscosity, and add it with a name to `MELT_VISCOSITY_LAWS`. The solver calls it with `xp` set to `numpy` and to `jax.numpy`, so use only functions that both have, and keep the result smooth in temperature, because the solver takes its derivative. Then `melt_viscosity` accepts the name, in both codes. The test `test_a_registered_law_acts_in_both_codes` in `tests/test_melt_viscosity.py` does this with a law of 7 Pa s.
