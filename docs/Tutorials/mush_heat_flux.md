# The gradient of a heated mush, with and without the mixing flux

How steep must the entropy profile of a mush be to carry a given heat flow? In this tutorial you heat a column of mush from below, cool it from above at the same rate, and wait until it is steady. You do this 2 times: with convection alone, and with the mixing flux of Bower et al. (2018)[^cite-bower2018] added (`energy.mixing = true`).

## What you will learn

- How to build a set of pressure-entropy tables from a file.
- How to set a fixed heat flow at both ends of the mantle.
- Why the mixing flux makes the mush much steeper, although the heat flow is the same.

[The heat flux of a mush](../Explanations/mush_heat_flux.md) explains the 2 laws. In short, the entropy $S$ of melt plus crystals already contains the latent heat, so convection alone carries all the heat. The mixing flux adds the latent heat a second time.

## What you need

- Aragog installed (see [Installation](../How-to/installation.md)) with its JAX extra.
- A clone of the Aragog repository. Run the blocks in one Python session from its root. The tables come from the file `tests/validation/data/paleos_mush_cut.npz`: a part of the PALEOS tables of MgSiO$_3$, from 4.2 to 143 GPa.

## 1. Write the tables

Aragog reads its tables as text files with 5 header lines. This block writes them to the folder `mush_tables`.

```python
from pathlib import Path

import numpy as np

tables = Path('mush_tables')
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

## 2. Describe the column

The column has 20 cells between 5 GPa and the core. The same total heat enters at the base and leaves at the top. The flux at the base is larger per square metre, because the base has a smaller area. The entropy starts at 3500 J kg$^{-1}$ K$^{-1}$ everywhere, which is inside the mush at each pressure of the column.

Conduction, separation and the diffusivity floor are off, so only eddies move heat. Both eddy diffusivities are fixed at $10^6$ m$^2$ s$^{-1}$: a negative setting gives its magnitude to every face. So the 2 runs differ in the flux law alone.

```python
R_TOP, R_CORE = 6.233e6, 3.48e6  # m


def config(mixing, top_flux):
    """Settings with the mixing flux on or off and the top flux in W/m^2."""
    return f"""
[solver]
start_time = 0
end_time = 100                       # yr
atol = 1e-8
rtol = 1e-8

[boundary_conditions]
outer_boundary_condition = 4         # prescribed heat flux
outer_boundary_value = {top_flux}
inner_boundary_condition = 2         # prescribed heat flux
inner_boundary_value = {top_flux * (R_TOP / R_CORE) ** 2}
emissivity = 1
equilibrium_temperature = 255
core_heat_capacity = 880
core_bc = "quasi_steady"

[mesh]
outer_radius = {R_TOP}
inner_radius = {R_CORE}
surface_pressure = 5e9               # Pa, the top of the column
number_of_nodes = 21                 # 20 cells
cmb_cell_thickness = 0
mixing_length_profile = "nearest_boundary"
core_density = 10500
eos_method = 1

[energy]
conduction = false
convection = true
gravitational_separation = false
mixing = {str(mixing).lower()}
eddy_diffusivity_thermal = -1.0e6    # m^2/s, fixed
eddy_diffusivity_chemical = -1.0e6   # m^2/s, fixed
kappah_floor = 0.0
radionuclides = false
tidal = false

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
```

## 3. Run the column 4 times

We run each law with a top flux of $10^6$ W m$^{-2}$ and with no heat flow at all. After 100 yr every column is steady: each face carries the heat that enters below it.

```python
from aragog.solver import EntropySolver


def steady(mixing, top_flux):
    """Run the column for 100 yr; return its solver and its last state."""
    Path('mush.toml').write_text(config(mixing, top_flux))
    solver = EntropySolver.from_file(filename='mush.toml', eos_dir=tables)
    solver.initialize()
    solver.set_initial_entropy(np.full(20, 3500.0))
    solver.solve()
    return solver, solver.get_state()


cases = [(False, 1.0e6), (True, 1.0e6), (False, 0.0), (True, 0.0)]
runs = {case: steady(*case) for case in cases}
for (mixing, flux), (_, out) in runs.items():
    miss = np.abs(out.heat_flux - flux * (R_TOP / out.r_basic) ** 2).max()
    steady_state = 'steady' if miss < 1.0 else 'not steady'  # W/m^2
    print(f'mixing {str(mixing).lower():5}  top flux {flux:7.0e} W/m^2  {steady_state}')
```

```text
mixing false  top flux   1e+06 W/m^2  steady
mixing true   top flux   1e+06 W/m^2  steady
mixing false  top flux   0e+00 W/m^2  steady
mixing true   top flux   0e+00 W/m^2  steady
```

## 4. Compare the 2 laws at the same heat flow

The table shows every 2nd inner face: the entropy gradient of both laws in J kg$^{-1}$ K$^{-1}$ m$^{-1}$, and the 2 fluxes of the second law in W m$^{-2}$.

The last column is $A/2$, in the unit of the gradients. Inside the mush, the 2 fluxes cancel close to this gradient. $A = \phi\,\mathrm{d}S_\mathrm{liq}/\mathrm{d}r + (1 - \phi)\,\mathrm{d}S_\mathrm{sol}/\mathrm{d}r$ is the change of the entropy along $r$ at a constant melt fraction $\phi$. It follows from the solidus entropy $S_\mathrm{sol}$ and the liquidus entropy $S_\mathrm{liq}$ of the 2 cells at the face.

```python
off, (solver, on) = runs[False, 1.0e6][1], runs[True, 1.0e6]
P = np.ravel(solver.state.phase_basic.pressure)
S_sol = solver.entropy_eos.solidus_entropy(on.P_stag)
S_liq = solver.entropy_eos.liquidus_entropy(on.P_stag)
phi = on.phi_basic[1:-1]
A = (phi * np.diff(S_liq) + (1 - phi) * np.diff(S_sol)) / np.diff(on.r_stag)

print('  P [GPa]   dS/dr, off    dS/dr, on   F_conv, on    F_mix, on          A/2')
for i in range(1, 20, 2):
    values = off.dSdr_b[i], on.dSdr_b[i], on.jconv_b[i], on.jmix_b[i], A[i - 1] / 2
    print(f'{P[i] / 1e9:9.1f}', *(f'{v:12.2e}' for v in values))
```

```text
  P [GPa]   dS/dr, off    dS/dr, on   F_conv, on    F_mix, on          A/2
    135.5    -1.17e-07    -1.53e-06     3.95e+07    -3.65e+07    -1.43e-06
    122.0    -1.09e-07    -2.61e-06     6.42e+07    -6.15e+07    -2.48e-06
    108.2    -1.01e-07    -3.76e-06     8.77e+07    -8.53e+07    -3.60e-06
     94.2    -9.56e-08    -5.26e-06     1.15e+08    -1.13e+08    -5.06e-06
     80.2    -9.08e-08    -7.03e-06     1.44e+08    -1.42e+08    -6.78e-06
     66.3    -8.79e-08    -1.92e-05     3.61e+08    -3.59e+08    -1.86e-05
     52.4    -8.60e-08    -5.13e-05     8.78e+08    -8.76e+08    -4.98e-05
     38.6    -8.64e-08    -8.95e-05     1.36e+09    -1.36e+09    -8.70e-05
     25.0    -9.10e-08    -2.26e-04     2.91e+09    -2.91e+09    -2.20e-04
     11.6    -1.16e-07    -2.89e-04     2.58e+09    -2.57e+09    -2.74e-04
```

With convection alone, a gradient near $10^{-7}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ carries all the heat. With the mixing flux on, the gradient at the faces of this table is 13 to 2500 times larger. The 2 fluxes are then up to 2500 times larger than the heat flow, and they almost cancel: the gradient lies within 8 % of $A/2$.

## 5. What it means for the temperature

How much hotter is the base of the mush than an adiabat? Take the entropy of the highest cell down to the pressure of the lowest cell and look up the temperature there, which is the temperature of an adiabat through the highest cell. The block prints how much hotter the lowest cell is than this adiabat. Each run has its own adiabat. So the numbers do not say how much the lowest cells of 2 runs differ.

```python
for (mixing, flux), (solver, out) in runs.items():
    adiabat = solver.entropy_eos.temperature(out.P_stag[:1], out.S_final[-1:])
    extra = (out.T_stag[:1] - adiabat).item()  # K
    label = f'mixing {str(mixing).lower():5}  top flux {flux:7.0e} W/m^2'
    print(f'{label}  {extra:6.2f} K above the adiabat')
```

```text
mixing false  top flux   1e+06 W/m^2    0.20 K above the adiabat
mixing true   top flux   1e+06 W/m^2  146.77 K above the adiabat
mixing false  top flux   0e+00 W/m^2    0.00 K above the adiabat
mixing true   top flux   0e+00 W/m^2  146.68 K above the adiabat
```

With convection alone, the base is 0.20 K hotter than the adiabat at $10^6$ W m$^{-2}$, and equal to it without a heat flow. With the mixing flux it is about 147 K hotter in both runs, also in the one that carries no heat at all, so this excess does not come from the heat that the column must lose. It comes from the second count.

This column has a fixed eddy diffusivity. In a planet the diffusivity follows from the [mixing length](../Explanations/mixing_length.md) and grows with the gradient. The [Validation page](../Validation/mush_heat_flux.md#the-entropy-gradient-of-a-heated-column) shows this column with 2 changes:

- **The eddy diffusivity** follows from the mixing length.
- **The switch from solid-like to liquid-like flow** is at a melt fraction of 0.02 (`rheological_transition_melt_fraction`) with a width of 0.01 (`rheological_transition_width`), in place of 0.4 and 0.15.

To repeat that case, make both changes. With the fixed diffusivity of this tutorial the switch has no effect, but with the mixing length it decides the flux. At 52 GPa, where the melt fraction is 0.24, a gradient of $-10^{-7}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$ gives an eddy diffusivity of $2 \times 10^6$ m$^2$ s$^{-1}$ with the switch at 0.02, and of $0.002$ m$^2$ s$^{-1}$ with the switch at 0.4.

## Where next

- [The heat flux of a mush](../Explanations/mush_heat_flux.md) derives the flux of convection alone and shows where the second count comes from.
- [Heat flux of a mush](../Validation/mush_heat_flux.md) checks it on 20, 40 and 80 cells, also for a closed column, where the mixing flux breaks the second law of thermodynamics.
- [The mixing flux at a melting front](mixing_flux.md) shows the mixing flux itself, cell by cell.

[^cite-bower2018]: D. J. Bower, P. Sanan, A. S. Wolf, *[Numerical solution of a non-linear conservation law applicable to the interior dynamics of partially molten planets](https://doi.org/10.1016/j.pepi.2017.11.004)*, Physics of the Earth and Planetary Interiors, 274, 49-62, 2018. [SciX](https://scixplorer.org/abs/2018PEPI..274...49B/abstract).
