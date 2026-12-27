# `aragog.separation`

The `aragog.separation` module gives the flux of rising melt and sinking crystals between 2 cells from their melt fractions. The functions are pure; the numpy state (`EntropyState.separation_law`) and the JAX right-hand side (`aragog.jax.phase.separation_law`) call them with the flux law of the EOS tables.

| Name | Role |
|------|------|
| `peak_melt_fraction` | Melt fraction at which the size of the flux is largest, at each face. |
| `heat_of_moving_melt` | Heat that 1 kg of melt carries as it moves against the crystals (J kg$^{-1}$), at the solidus and at the liquidus; it is linear in the melt fraction between them. Refuses a setting that is not `"phase"` or `"interval"`. |
| `check_moving_melt_heat` | Refuses tables that give a heat that is 0, negative or not finite. `EntropySolver.initialize` calls it, and `aragog.jax.phase.check_moving_melt_tables` for the tables of the JAX path. |
| `face_state` | Mass flux of a face and the melt fraction that gives it, at which the heat is taken. |
| `face_flux` | The mass flux of `face_state` alone: signed mass flux between the cell below and the cell above each face, positive for melt that rises. |
| `face_melt_fractions` | Melt fraction below and above each face from the profile inside the cells, and the places where the law takes them (`separation_subcell`). |
| `check_single_peak` | Refuses a law with a dip of more than $10^{-3}$ W m$^{-2}$ between 2 peaks, a law whose peak the search misses by more than $10^{-6}$ of its height plus $10^{-3}$ W m$^{-2}$, and a value that is not finite. Both errors are those of the mass flux at the sampled melt fractions, times the largest heat of 1 kg of moving melt. `EntropySolver.initialize` calls it. |
| `check_no_missing_phase` | Refuses a flux that takes a phase out of a cell that holds none, or that crosses a wall; `EntropySolver.get_state` calls it. |

For the physics, see [Settling of crystals](../../Explanations/separation_flux.md). `EntropySolver` checks that the law of a run has 1 peak ([Which transitions give 1 peak](../../Explanations/separation_flux.md#which-transitions-give-1-peak)). A direct call of the JAX functions does not repeat this check, so it must take the settings that the solver has accepted.

::: aragog.separation
