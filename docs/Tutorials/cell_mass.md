# The mass of a wet mantle

In this tutorial we write the structure file of a wet mantle and read the mass that Aragog gives to each cell. We then see how the mass changes the cooling time, why the radiogenic heat needs one more column, and how the pressures follow a growing atmosphere. Sections 1 to 6 need an installed Aragog and nothing else. The run of section 7 also needs the [entropy tables](../Reference/data.md#quick-start-bundled-test-data). [The mass of a cell](../Explanations/energy_equation.md#the-mass-of-a-cell) explains the rule, and [the validation page](../Validation/cell_mass.md) shows the checks.

## 1. Write a structure file

A structure file lists the mantle from the core-mantle boundary (CMB) to the surface. Each row holds the radius \[m\], the pressure \[Pa\], the density \[kg/m³\], the gravity \[m/s²\], the temperature \[K\] and the silicate mass fraction. In a PROTEUS run Zalmoxis writes this file. Here we use simple straight profiles: a dry silicate density, and a wet density that is 4 % lower because the melt holds 4 % of water by mass.

```python
import numpy as np

r = np.linspace(3.48e6, 6.371e6, 200)  # m, CMB to surface
depth = (r[-1] - r) / (r[-1] - r[0])  # 1 at the CMB, 0 at the surface
pressure = 1.0e5 + 135.0e9 * depth  # Pa
dry = 3400.0 + 2000.0 * depth  # kg/m^3, silicate without water
wet = 0.96 * dry  # kg/m^3, silicate with dissolved water
one = np.ones(r.size)


def write(name, density, water):
    columns = [r, pressure, density, 10.0 * one, 3000.0 * one, (1.0 - water) * one]
    np.savetxt(name, np.column_stack(columns))


write('wet.dat', wet, 0.04)
print('rows and columns:', np.loadtxt('wet.dat').shape)
```

```text
rows and columns: (200, 6)
```

## 2. Read the mass of the cells

This step builds the mesh of Aragog on that file. The mass of a cell is the integral of the density of the file between the 2 faces of the cell.

```python
from importlib.resources import files

from aragog.mesh import Mesh
from aragog.parser import Parameters, read_structure_file


def mesh_on(name):
    p = Parameters.from_file(str(files('aragog').joinpath('cfg/abe_solid.toml')))
    p.mesh.inner_radius, p.mesh.outer_radius = r[0], r[-1]
    p.mesh.eos_method, p.mesh.eos_file = 2, name
    read_structure_file(p.mesh)
    return Mesh(p)


mesh = mesh_on('wet.dat')
volume = np.ravel(mesh.basic.volume)
mass = np.ravel(mesh.staggered_effective_density) * volume
dry_mass = np.interp(np.ravel(mesh.staggered.radii), r, dry) * volume
print(f'mantle mass from the cells:       {mass.sum():.4e} kg')
print(f'with the density of dry silicate: {dry_mass.sum():.4e} kg')
print(f'too heavy by {100 * (dry_mass.sum() / mass.sum() - 1):.1f} %')
```

```text
mantle mass from the cells:       3.6642e+24 kg
with the density of dry silicate: 3.8170e+24 kg
too heavy by 4.2 %
```

The cells must hold the mass of the structure and not the mass of dry silicate. The dry density puts more mass into the same volume.

## 3. What the mass does to the cooling time

A mantle of one temperature under a black sky cools as $M c\,dT/dt = -4\pi R^2 \sigma T^4$, with the mass $M$, the specific heat $c$, the radius $R$ and the Stefan-Boltzmann constant $\sigma$. The time to cool from $T_0$ to $T$ is

$$
t = \frac{M c}{12 \pi R^2 \sigma}\left(T^{-3} - T_0^{-3}\right).
$$

```python
from scipy.constants import Julian_year, Stefan_Boltzmann


def cooling_time(mantle_mass, T, T0=3000.0, c=1200.0):
    rate = 12.0 * np.pi * r[-1] ** 2 * Stefan_Boltzmann
    return mantle_mass * c * (T**-3 - T0**-3) / rate / Julian_year


for label, m in (('structure', mass.sum()), ('dry silicate', dry_mass.sum())):
    print(f'{label}: {cooling_time(m, 1500.0):.1f} yr from 3000 K to 1500 K')
```

```text
structure: 416.3 yr from 3000 K to 1500 K
dry silicate: 433.7 yr from 3000 K to 1500 K
```

The time is proportional to the mass, so an error of the mass is the same error of the time.

## 4. Why the radiogenic heat needs the silicate column

The isotopes stay in the silicate when the water leaves. In this step the water leaves and the mantle keeps its silicate in the same volume, so its density falls by 4 %. This is not the dense dry silicate of section 1. The radiogenic power must stay the same.

```python
write('silicate.dat', wet * 0.96, 0.0)  # the silicate alone, in the same volume
heating = 5.0e-11  # W per kg of silicate
for name in ('wet.dat', 'silicate.dat'):
    m = mesh_on(name)
    cells = np.ravel(m.staggered_effective_density) * volume
    silicate = cells * np.ravel(m.silicate_fraction)
    print(f'{name}: {heating * cells.sum() / 1e12:.2f} TW with the total mass, '
          f'{heating * silicate.sum() / 1e12:.2f} TW with the silicate mass')
```

```text
wet.dat: 183.21 TW with the total mass, 175.88 TW with the silicate mass
silicate.dat: 175.88 TW with the total mass, 175.88 TW with the silicate mass
```

The power with the total mass falls by 4 % when the water leaves, although no isotope left. The power with the silicate mass stays. The solver uses the silicate mass when the file has the sixth column. Without the column it uses the total mass.

## 5. A file with a wrong silicate column

The fraction must be above 0 and at most 1.01. Aragog stops on another value, for example when a file gives percent.

```python
np.savetxt('percent.dat', np.column_stack([r, pressure, wet, 10.0 * one, 3000.0 * one, 96.0 * one]))
try:
    mesh_on('percent.dat')
except ValueError as err:
    print('ValueError:', err)
```

```text
ValueError: percent.dat: the silicate mass fraction (column 6) must lie in (0, 1.01], got 96.0 to 96.0
```

## 6. Let the atmosphere grow

The pressures of the file belong to the surface pressure of the structure solve, here 1 bar. When the atmosphere grows, its weight presses the mantle at every depth. The last line of the file gives the surface pressure of the solve, and `gas_pressure_now` gives the surface pressure of now.

```python
with open('wet.dat', 'a') as f:
    f.write('# surface_pressure_Pa = 1.0e5\n')


def pressures(now):
    """Pressure [bar] of the nodes at the surface pressure `now` [bar], CMB first."""
    p = Parameters.from_file(str(files('aragog').joinpath('cfg/abe_solid.toml')))
    p.mesh.inner_radius, p.mesh.outer_radius = r[0], r[-1]
    p.mesh.eos_method, p.mesh.eos_file = 2, 'wet.dat'
    p.mesh.gas_pressure_now = 1.0e5 * now
    read_structure_file(p.mesh)
    return np.ravel(Mesh(p).basic_pressure) / 1.0e5


for now in (1.0, 1001.0):
    P = pressures(now)
    print(f'gas of {now:6.0f} bar: {P[-1]:6.0f} bar at the surface, {P[0]:.0f} bar at the CMB')
```

```text
gas of      1 bar:      1 bar at the surface, 1350001 bar at the CMB
gas of   1001 bar:   1001 bar at the surface, 1351001 bar at the CMB
```

Both pressures rise by the 1000 bar of the new gas. The mass of the cells stays. [Pressures that follow the atmosphere](../Explanations/pressure_eos.md#pressures-that-follow-the-atmosphere) explains the rule.

## 7. Use the file in a run

The [first-run tutorial](firstrun.md) shows where the entropy tables are and how to start a run. Start from a copy of `abe_solid.toml` and put `wet.dat` beside it. Change these keys of the `[mesh]` table, so that the radii are those of the first and the last row of the file:

```toml
[mesh]
inner_radius = 3480000
outer_radius = 6371000
eos_method = 2
eos_file = "wet.dat"
gas_pressure_now = 1.001e8  # Pa, the 1001 bar of section 6
```

Without `gas_pressure_now` the run keeps the pressures of the file, for a gas of 1 bar. The radiogenic heat also needs `radionuclides = true` in the `[energy]` table. [The configuration guide](../How-to/configuration.md) lists the other keys. After a run, `solver.get_state()` holds the mass of each cell in `mass_stag` \[kg\] and its density in `rho_stag` \[kg/m³\].
