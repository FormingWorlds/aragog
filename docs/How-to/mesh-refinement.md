# Refining the mesh towards the surface and the CMB

This page shows how to set the thickness of the CMB cell and the top cell, and how to get the uniform mesh. [Mesh refinement](../Explanations/mesh_refinement.md) explains the stretched grid and its limits. The tutorial [Refining the mesh at the surface](../Tutorials/mesh_refinement.md) runs a case on both meshes.

## The default mesh

Without these fields the mesh has a 3000 m CMB cell, and its top cell is the top cell of the uniform mesh of the same coordinate mode (`surface_cell_thickness = "uniform"`). The cells between the two ends follow the stretched grid. For the uniform mesh, set both fields:

```toml
[mesh]
cmb_cell_thickness = 0.0
surface_cell_thickness = 0.0   # or "uniform": the same mesh when the CMB cell is 0
```

Where 3000 m is not below the bottom cell of the uniform mesh, for example on a 25 km shell with 40 nodes (uniform cell 641 m), the mesh keeps the uniform bottom cell and logs that at INFO level.

## Set the cell thickness

Add one or both fields to the `[mesh]` table of the config, in metres:

```toml
[mesh]
surface_cell_thickness = 200.0   # outermost cell [m]; 0 = not set
cmb_cell_thickness = 2000.0      # innermost cell [m]; 0 = not set
```

Each value must be 0 or a finite number of at least 2 m, or `"uniform"` for the surface cell. A surface cell must also be below the uniform radial cell, `(outer_radius - inner_radius) / (number_of_nodes - 1)`. A CMB cell at or above the bottom cell of the uniform mesh gives no CMB refinement. A set surface cell, or a CMB cell that refines the mesh, needs at least 4 nodes. A field that is not set keeps its default: the top cell of the uniform mesh, or a CMB cell of 3000 m. A field set to 0 leaves its end free, and the cells there grow when the other end is refined: with `cmb_cell_thickness = 0.0`, a 50 m top cell on `abe_solid.toml` makes the CMB cell 38.5 km instead of 9.33 km. Set both fields to hold both ends. The number of nodes does not change. A value set in Python after the config is read gets the same check when the mesh is built.

The fields act in both mesh modes. With `mass_coordinates = true`, the default, the end cells still have the thickness you set, in radius.

## Check the mesh

Build the mesh from the config and read the cell widths from the node radii:

```python
from pathlib import Path

import numpy as np

import aragog
from aragog.mesh import Mesh
from aragog.parser import Parameters

cfg = Path(aragog.__file__).parent / 'cfg' / 'abe_solid.toml'
params = Parameters.from_file(cfg)
params.mesh.surface_cell_thickness = 200.0  # m
params.mesh.cmb_cell_thickness = 2000.0  # m

cells = np.diff(np.ravel(Mesh(params).basic.radii))
print(f'top cell {cells[-1]:.3f} m, CMB cell {cells[0]:.3f} m, largest cell {cells.max():.0f} m')
```

For `abe_solid.toml` (1000 km mantle, 100 nodes, mass-coordinate mode) this prints

```text
top cell 200.000 m, CMB cell 2000.000 m, largest cell 26584 m
```

## Errors

- `mesh.surface_cell_thickness must be 0 (off) or 'uniform' or in [2, ...) m, the uniform radial cell`: the value is not a number or `"uniform"`, is negative, is below 2 m, or is not below the uniform radial cell. A TOML `true` gives this error too.
- `mesh.cmb_cell_thickness must be 0 (off) or a finite value of at least 2 m`: the CMB value is not a number, is NaN, infinite or negative, or is below 2 m. A TOML `true` gives this error too.
- `mesh.cmb_cell_thickness = ... m refines the mesh, which needs number_of_nodes >= 4`: a CMB cell below the CMB cell of the uniform mesh needs at least 4 nodes.
- `mesh.surface_cell_thickness needs number_of_nodes >= 4`: a numeric surface cell needs at least 4 nodes.
- `mesh.cmb_cell_thickness = ... m and mesh.surface_cell_thickness = ... give no refined grid of ... nodes`: the stretched grid cannot hold the cells (see the limits in [Mesh refinement](../Explanations/mesh_refinement.md#limits)). Use a thinner cell or more nodes.
