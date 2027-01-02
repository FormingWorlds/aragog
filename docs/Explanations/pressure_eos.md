# Pressure EOS

Aragog uses a *static* pressure equation of state to fix the radial pressure, density, and gravity profile of the mantle mesh on which the entropy solve runs.
This pressure EOS is distinct from the *thermodynamic* $(P, S)$ tables that supply $T$, $\rho$, $c_p$, $\alpha$ at each radial node during the entropy evolution; the thermodynamic layer is documented in [Phase transitions](phase_transitions.md).
The pressure layer fixes $P(r)$, $\rho(r)$, $g(r)$ at solver setup and at each structure update, and is not re-evaluated each RHS call.

Two configurations are available, selected by `mesh.eos_method`:

| `mesh.eos_method` | Class | Use case |
|-------------------|-------|----------|
| `1` | `AdamsWilliamsonEOS` | SPIDER-parity exponential profile derived from surface density and bulk modulus. Default for standalone runs and analytical-mode tests. |
| `2` | `UserDefinedEOS` | External file (`r`, `P`, `rho`, `g`, optionally the silicate mass fraction) supplied by Zalmoxis or another structure model. **Default for PROTEUS-coupled runs** (set automatically when the configured structure module is `zalmoxis`, `spider`, or `dummy`). |

Both classes are implemented in [`aragog.mesh.pressure_eos`](../Reference/api/aragog.mesh.md).

## Adams-Williamson EOS (`eos_method = 1`)

The Adams-Williamson EOS assumes hydrostatic balance with a constant adiabatic bulk modulus $K_S$ and gravity $g$.
Combined, these give the closed-form exponential density profile

$$
\rho(z) = \rho_s \exp(\beta z), \qquad \beta = \frac{\rho_s\,g}{K_S},
$$

with $z = R_\mathrm{surf} - r$ the depth and $\rho_s$ the surface density.
The pressure follows by integration of $dP/dr = -g\rho$:

$$
P(r) = \frac{\rho_s\,g}{\beta}\left(e^{\beta z} - 1\right) + P_\mathrm{surf},
$$

which is invertible analytically:

$$
r(P) = R_\mathrm{surf} - \frac{1}{\beta}\,\ln\!\left(1 + \frac{(P - P_\mathrm{surf})\,\beta}{\rho_s\,g}\right).
$$

`AdamsWilliamsonEOS` also gives the analytic inverse $r(P)$; the solver needs only $P(r)$.

This matches SPIDER's [`eos_adamswilliamson.c`](https://github.com/FormingWorlds/SPIDER) line by line.

### Beta override

`mesh.adams_williamson_beta` lets the user pass $\beta$ directly.
When the override is positive, it takes precedence over the $K_S$-derived value; when zero (default), the EOS computes $\beta = \rho_s g / K_S$.
The override is the normal path for SPIDER-parity runs because SPIDER reads $\beta$ from its own input file.

### When the closed form is wrong

The constant-$K_S$ assumption breaks down for super-Earths and sub-Neptunes where the bulk modulus varies by an order of magnitude across the mantle.
For those planets, `eos_method = 2` with a Zalmoxis-exported PALEOS profile is the correct choice and is the production-grade path inside PROTEUS.

## PALEOS via Zalmoxis (`eos_method = 2`)

The user-defined EOS path reads a whitespace-separated file with the columns `radius`, `pressure`, `density` and `gravity`, and interpolates each onto the basic-node radii. [Standalone use](#standalone-use) lists all columns.
The intended source for this file in production runs is [Zalmoxis](https://proteus-framework.org/Zalmoxis/), the PROTEUS structure solver, which couples to the [PALEOS](https://scixplorer.org/abs/2026arXiv260503741A/abstract) multiphase equation of state (Attia et al. (2026)[^cite-attia2026]).

### What PALEOS provides

PALEOS is a multiphase EOS framework for rocky-planet interiors that couples thermal, structural, and phase-state information across the mantle.
For a given bulk composition, target mass, and surface boundary condition, PALEOS solves the hydrostatic-equilibrium structure self-consistently with the chosen EOS family (e.g. RTpress, Birch-Murnaghan, polynomial fits to ab initio data).
The output is a fully consistent ($r$, $P$, $\rho$, $g$, $T$, $\phi$) profile down to the core-mantle boundary, with the bulk modulus, thermal expansivity, and other derived quantities all evaluated from the same EOS family at every radial node.
PALEOS's main feature relative to a one-shot Adams-Williamson profile is that it covers super-Earth and sub-Neptune mass ranges where the bulk modulus varies by more than an order of magnitude across the mantle.

### Standalone use

For standalone runs, the user supplies the file directly:

```toml
[mesh]
eos_method = 2
eos_file = "/path/to/your/profile.dat"  # r [m], P [Pa], rho [kg/m^3], g [m/s^2], ...
```

The columns, from the core-mantle boundary to the surface:

| Column | Quantity | Unit | Use |
|---|---|---|---|
| 1 | radius | m | position |
| 2 | pressure | Pa | pressure of the nodes |
| 3 | density | kg/m³ | [mass of each cell](energy_equation.md#the-mass-of-a-cell), mass coordinate |
| 4 | gravity | m/s² | gravity of the nodes |
| 5 | temperature | K | not read; needed only as a place holder before column 6 |
| 6 | silicate mass fraction | 1 | optional: [radiogenic heat](#the-silicate-column) |

Any provenance for this file is acceptable, as long as the columns are physically consistent.
A PALEOS-derived export is the recommended source in the PROTEUS ecosystem because the same EOS family is then used for the structural solve, the thermodynamic $(P, S)$ tables, and (downstream) the interior energy balance, which keeps the three layers self-consistent.
Aragog is otherwise EOS-agnostic at this layer: any file with monotone radii and physically consistent columns works.

### PROTEUS-coupled use (default production path)

When PROTEUS drives Aragog, the wrapper at `proteus.interior_energetics.aragog` overrides `mesh.eos_method = 2` and points `mesh.eos_file` at the structure-solver export:

| Configured `interior_struct.module` | File written | EOS source |
|-------------------------------------|--------------|------------|
| `zalmoxis` (production default) | `data/zalmoxis_output.dat` | PALEOS, full multiphase EOS |
| `spider` or `dummy` | `data/spider_mesh.dat` | Adams-Williamson at the SPIDER-parity setting (when present) |

For Zalmoxis-coupled runs, this means:

1. Zalmoxis runs first at each coupling step (or at simulation init, depending on how often the structure is refreshed).
2. Zalmoxis solves the planet's hydrostatic-equilibrium structure with PALEOS as the EOS, giving a self-consistent $(r, P, \rho, g)$ profile to the configured target mass and composition.
3. Zalmoxis writes the profile to `data/zalmoxis_output.dat`.
4. The Aragog wrapper sets `mesh.eos_method = 2` and `mesh.eos_file = data/zalmoxis_output.dat`.
5. Aragog interpolates the file onto its basic-node radii and uses the resulting $P(r)$, $\rho(r)$, $g(r)$ profiles for the entropy solve.

The thermodynamic $(P, S)$ tables that Aragog uses for the property lookups during the entropy evolution are also PALEOS-derived in this configuration; see [Phase transitions](phase_transitions.md) for that layer.

### The silicate column

Which part of a wet mantle layer makes radiogenic heat? Only the silicate does: the isotopes stay in it when water dissolves or leaves.

Column 6 gives the silicate mass over the total mass of each layer. Aragog integrates the silicate density, which is the density times this fraction, over each cell and gets the silicate mass of the cell. It multiplies this mass by the radiogenic heating per kg of silicate. The radiogenic power of the mantle is then the silicate mass times the heating, whatever the water content.

- Without column 6 all of the mass is heated. A melt with 4.2 % of water then makes 4.4 % more heat than its silicate when the heating is given per kg of silicate.
- Each value must be above 0 and at most 1.01. Otherwise Aragog stops with an error. The upper bound leaves room for a column that is scaled to a given silicate mass.
- The same range holds for the cells. Where the file stops short of an end of the mantle, a column that changes fast there can continue out of the range; Aragog then stops with an error, because a negative fraction would turn the heating into cooling.

**Where this is checked.** [Radiogenic power when water leaves](../Validation/cell_mass.md#the-radiogenic-power-stays-when-water-leaves).

### Pressures that follow the atmosphere

What happens to the pressure in the mantle when the atmosphere grows or escapes before the next structure solve?

More gas lies on top of the rock and adds its weight at every depth. With `mesh.gas_pressure_now` Aragog changes the pressure of the whole mantle and keeps the structure. Rock that is pressed at constant entropy gets warmer. The rule follows from the hydrostatic balance of Seager et al. (2007)[^cite-seager2007], Eqs. 1 and 2.

Three pressures in Pa give the new pressure at the radius $r$:

- $P_\mathrm{file}(r)$, the pressure in the structure file,
- $P_\mathrm{solve}$, the surface pressure of that structure solve,
- $P_\mathrm{now}$, the current surface pressure (`gas_pressure_now`).

When $P_\mathrm{now}$ differs from $P_\mathrm{solve}$, the mantle has

$$
P(r) = \max\left(P_\mathrm{file}(r) + P_\mathrm{now} - P_\mathrm{solve},\; P_\mathrm{now}\right).
$$

Every node moves by the same amount, unless it would fall below $P_\mathrm{now}$: then it takes $P_\mathrm{now}$. This happens near the surface when the last row of the file has a pressure below $P_\mathrm{solve}$. When the 2 surface pressures are equal, the pressures are those of the file.

For example, gas that grows by 1 kbar (10⁸ Pa) warms molten rock at 3000 K by about 1.5 K. This holds for a thermal expansivity $\alpha = 3\times10^{-5}$ K$^{-1}$, a density $\rho = 4000$ kg/m³ and a heat capacity $c_p = 1500$ J/(kg K).

#### What stays fixed when the pressure changes

- **Structure.** The radii, the densities and the masses of the cells stay those of the file until the next structure solve. A real mantle also shrinks a little. The formula leaves this out, so its error grows with depth.
- **Heat.** The entropy of each cell stays, so the rock warms along its adiabat and receives no heat. The enthalpy that the pressure adds, about $\Delta P/\rho$ per kg, is in the diagnostic [`step_dE_compression_J`](energy_diagnostics.md#state-heat-and-compression-terms), which is not part of the energy budget.
- **Core.** A core with [`core_bc = "core_module"`](core_bc.md) keeps the pressure of the structure solve. With `"energy_balance"` the core has the temperature of the lowest mantle node, so it warms with the rock.

#### Which pressures the tables must reach

With `gas_pressure_now` set, every node must stay at or below the end of each table that the solver reads: temperature, density, heat capacity, adiabatic gradient and both melting curves. Otherwise Aragog stops with a `ValueError` that gives the highest pressure and the part of it that the gas added since the structure solve. A node below the first pressure of a table gets the values at that pressure. In tables from 1 bar, as PROTEUS writes them, this changes the temperature by about 0.01 K at most for rock below 4500 K.

By default `gas_pressure_now` is not set, and the pressures are those of the file. PROTEUS sets it when `interior_struct.zalmoxis.gas_pressure = "follow"`. The [structure file format](../Reference/data.md#external-mesh-file-eos_method-2) shows how the file records $P_\mathrm{solve}$.

**Where this is checked.** [Mantle pressure under a changing atmosphere](../Validation/gas_pressure.md).

### Interpolation and validation

Aragog interpolates pressure, density and gravity onto the basic-node radii using `scipy.interpolate.PchipInterpolator` (shape-preserving cubic).
The mass of a cell is the exact integral of $4\pi r^2 \rho$ with a density that is linear between the rows of the file. The silicate mass is the integral of the silicate density, which is the density times the silicate fraction at each row. The fraction of a cell between the first and the last row then always lies between the smallest and the largest fraction of the file, and the radiogenic power does not change when water leaves at fixed silicate density.

Aragog refuses a structure file with a `ValueError` when

- the radii are not finite or do not rise from row to row,
- a density is not positive and finite,
- the file stops more than one of its row spacings before the core-mantle boundary or before the surface. A file with rows at the cell centres stops a part of one spacing before each end. In such a gap all profiles continue the interval between the last two rows. The pressure does so with the cubic of that interval, so keep the gap small where the density changes fast from row to row: the PROTEUS files leave less than 1 mm,
- the cell masses do not sum to the mantle mass within 0.1 %. The mantle mass of this check is a separate sum over 4000 thin shells.

The first three checks come before the file replaces the last good profile in the settings; `aragog validate` runs them too.

At each structure update, `_validate_eos_radius_range` (in `solver/entropy_solver.py`) also asserts that the file does not go past the ends of the mantle by more than 1 m or $10^{-9}$ of the mantle thickness. This tolerance passes the round-off between a stored mesh and a resumed run.

## Mass coordinates

When `mesh.mass_coordinates = true` the mesh places the basic nodes in mass coordinate $\xi$ rather than radius $r$: with equal $\xi$ spacing where neither end is refined, and with a finer CMB end by default ([mesh refinement](mesh_refinement.md)).
The mass coordinate has units of length and follows SPIDER,

$$
\xi(r)^3 = R_\mathrm{cmb}^3 + \frac{3\,[m(r) - m(R_\mathrm{cmb})]}{4\pi\,\bar{\rho}},
$$

with $m(r)$ the cumulative mass enclosed by radius $r$ and $\bar{\rho}$ the mean mantle density, so $\xi$ runs from $R_\mathrm{cmb}$ to $R_\mathrm{surf}$.
The mass of a shell is linear in $\xi^3$, so cells of equal $\xi$ width are not cells of equal mass.
For the Adams-Williamson EOS Aragog integrates $4\pi r^2 \rho$ from $R_\mathrm{cmb}$ to $r$ with a 16-point Gauss-Legendre rule. SPIDER (`eos_adamswilliamson.c`, line 191) uses the antiderivative

$$
M(r) = 4\pi \rho(r) \left( -\frac{2}{\beta^3} - \frac{r^2}{\beta} - \frac{2r}{\beta^2} \right) + C.
$$

Both agree to $10^{-10}$ at the compression of the Earth. When the density hardly changes with depth, $\beta$ is small and the terms of the antiderivative cancel to round-off; the quadrature keeps its digits. The mass of a cell is the same quadrature over that cell alone.

The $r$ values of the nodes in $\xi$ are found by inverting $m(r)$ via `scipy.optimize.brentq`, bracketed between the surface and CMB.
brentq is preferred over Newton because $m(r)$ is strictly monotonic and the bracketed root is guaranteed.

For the user-defined path (`eos_method = 2`) the cumulative mass is built from the supplied $\rho(r)$ via `cumulative_trapezoid`, then PCHIP-interpolated; the same brentq inversion gives the radii. This mass only places the nodes. The mass of a cell is the exact integral between its faces.

Each staggered node is at the $\xi$ midpoint of its cell, and its radius comes from the same brentq inversion, bracketed by the two basic nodes of that cell.
The effective density of a cell is its mass over its volume between the final basic radii. The cell masses must sum to the mantle mass to 0.1 %, otherwise a `ValueError` is raised.

## Picking a configuration

| Goal | Recommended `eos_method` |
|---|---|
| Earth-mass standalone smoke test | `1` (Adams-Williamson) |
| SPIDER-parity reproduction | `1` with `adams_williamson_beta` set explicitly |
| Super-Earth or sub-Neptune mantle | `2` with a PALEOS-derived file |
| PROTEUS-coupled production run | **`2` (set automatically by the wrapper from the Zalmoxis structure)** |
| Constant-properties analytical mode | `1` (suffices; the analytical path bypasses the table lookups) |

For a fuller treatment of when PALEOS-driven structures matter and how the standalone vs PROTEUS-coupled paths share the same numerical core, see [Standalone usage](../How-to/usage-paths.md) and [Coupling Aragog to PROTEUS](../How-to/proteus_coupling.md).

[^cite-attia2026]: M. Attia, T. Lichtenberg, E. Jungová, M. Sastre, *[PALEOS: Multiphase equations of state and mass-radius relations for exoplanet interiors](https://doi.org/10.1051/0004-6361/202660790)*, Astronomy & Astrophysics, 713, A225, 2026. [arXiv:2605.03741](https://arxiv.org/abs/2605.03741).
[^cite-seager2007]: S. Seager, M. Kuchner, C. A. Hier-Majumder, B. Militzer, *[Mass-radius relationships for solid exoplanets](https://doi.org/10.1086/521346)*, The Astrophysical Journal, 669, 1279-1297, 2007. [SciX](https://scixplorer.org/abs/2007ApJ...669.1279S/abstract).
