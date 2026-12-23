# `aragog.separation`

The `aragog.separation` module gives the flux of rising melt and sinking crystals between 2 cells from their melt fractions. The functions are pure; the numpy state (`EntropyState.separation_law`) and the JAX right-hand side (`aragog.jax.phase.separation_law`) call them with the flux law of the EOS tables.

| Name | Role |
|------|------|
| `peak_melt_fraction` | Melt fraction at which the size of the flux is largest, at each face. |
| `face_flux` | Signed mass flux between the cell below and the cell above each face, positive for melt that rises. |
| `check_single_peak` | Refuses a law whose second peak, or whose peak that the search misses, changes the heat flux by more than $10^{-3}$ W m$^{-2}$, and a law with a value that is not finite; `EntropySolver.initialize` calls it, and `EntropySolver.get_state` where the law moves with the state. |
| `check_no_missing_phase` | Refuses a flux that takes a phase out of a cell that holds none, or that crosses a wall; `EntropySolver.get_state` calls it. |

For the physics, see [Settling of crystals](../../Explanations/separation_flux.md).

::: aragog.separation
