# Refining the mesh at the surface

In this tutorial we run the same short mantle cooling case twice: once on the uniform mesh and once with a 1 km top cell. We then compare the top cell, the surface heat flux and the surface temperature `T_magma`. [Mesh refinement](../Explanations/mesh_refinement.md) explains how the refined mesh is built.

## Assumptions

- Aragog is installed (see [Installation](../How-to/installation.md)).
- `ARAGOG_TEST_EOS_DIR` points at the SPIDER test tables (step 1 of the [First-run tutorial](firstrun.md) shows how to fetch them).

## 1. Run the two meshes

The script loads the bundled `abe_solid.toml` (1000 km mantle, 100 nodes, mass-coordinate mesh), sets the CMB cell to 0 (this leaves that end free, so its cells grow when the top cell is thin; the default is 3000 m) and the top cell, shortens the run to 100 years and starts from a uniform entropy of 2900 J/kg/K. Save it as `refined.py`:

```python
import os
from pathlib import Path

import numpy as np

import aragog
from aragog.solver import EntropySolver

cfg = Path(aragog.__file__).parent / 'cfg' / 'abe_solid.toml'
eos_dir = os.environ['ARAGOG_TEST_EOS_DIR']

for top in (0.0, 1000.0):
    solver = EntropySolver.from_file(filename=str(cfg), eos_dir=eos_dir)
    solver.parameters.mesh.cmb_cell_thickness = 0.0  # m; 0 = free
    solver.parameters.mesh.surface_cell_thickness = top  # m; 0 = free
    solver.parameters.solver.end_time = 100.0  # yr
    solver.initialize()
    solver.set_initial_entropy(2900.0)
    solver.solve()
    out = solver.get_state()
    r = np.ravel(solver.evaluator.mesh.basic.radii)
    print(
        f'top cell {r[-1] - r[-2]:8.1f} m: status {out.status}, '
        f'surface flux {np.ravel(out.heat_flux)[-1]:.4e} W/m^2, T_magma {out.T_magma:.1f} K'
    )
```

Run it:

```sh
python refined.py
```

The two runs take about 100 s together on one core. The script prints

```text
top cell  10866.6 m: status 0, surface flux 2.4298e+05 W/m^2, T_magma 1439.2 K
top cell   1000.0 m: status 0, surface flux 1.9689e+05 W/m^2, T_magma 1365.6 K
```

## 2. Read the result

The first line is the uniform mesh: in mass-coordinate mode its top cell is 10.9 km, thicker than the 10.1 km radial average. The second line has the 1 km top cell that the config sets. Both runs end with status 0.

The surface radiates $F = \sigma\,(T^4 - 273^4)$, so the flux depends strongly on the time at which the surface freezes. On the uniform mesh the surface is at its solidus, 1439 K, after 100 years. The mass of the cells sets this time: the structure gives the mantle 19 % more mass than the density of the entropy tables, and the top cell 16 %. With the table density as the mass of the cells, the surface would pass its solidus between 71 and 82 years and end at 1263 K, with a flux of 1.438e5 W/m².

After 100 years the surface heat flux on the refined mesh is 19 % lower than on the uniform mesh, and the surface temperature `T_magma` is 73.6 K lower. The top cell changes the result, so a run with a thin top cell is not the same model as the uniform run. Which top cell is thin enough is the question of the convergence study on the [Validation page](../Validation/mesh_refinement.md).

## 3. Set the cell in a config file

For a config file, set the field in the `[mesh]` table instead of in Python:

```toml
[mesh]
cmb_cell_thickness = 0.0          # m; without this line the CMB cell is 3000 m
surface_cell_thickness = 1000.0   # m
```

[Refining the mesh towards the surface and the CMB](../How-to/mesh-refinement.md) lists the allowed values and the errors.
