# `aragog.separation`

The `aragog.separation` module gives the flux of rising melt and sinking crystals between 2 cells from their melt fractions. The functions are pure; the numpy state (`EntropyState.separation_law`) and the JAX right-hand side (`aragog.jax.phase.separation_law`) call them with the flux law of the EOS tables.

| Name | Role |
|------|------|
| `peak_melt_fraction` | Melt fraction of the largest flux at each face. |
| `face_flux` | Mass flux between the cell below and the cell above each face. |
| `check_single_peak` | Refuses a law with more than 1 peak or a value that is not finite; `EntropySolver.initialize` calls it. |
| `check_no_missing_phase` | Refuses a flux that takes a phase out of a cell that holds none; `EntropySolver.get_state` calls it. |

For the physics, see [Settling of crystals](../../Explanations/separation_flux.md).

::: aragog.separation
