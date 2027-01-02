# `aragog.separation`

The `aragog.separation` module gives the flux of rising melt and sinking crystals between 2 cells from their melt fractions. The functions are pure; the numpy state (`EntropyState.separation_law`) and the JAX right-hand side (`aragog.jax.phase.separation_law`) call them with the flux laws of the EOS tables.

| Name | Role |
|------|------|
| `peak_melt_fraction` | Melt fraction at which the size of the flux is largest, at each face. |
| `check_separation_heat` | Accept only the heat laws "phase" and "interval". |
| `heat_of_moving_melt` | Heat that 1 kg of melt carries as it moves against the crystals (J kg$^{-1}$), at the solidus and at the liquidus; it is linear in the melt fraction between them. Refuses a setting that is not `"phase"` or `"interval"`. |
| `check_moving_melt_heat` | Refuses tables that give a heat that is 0, negative or not finite. `EntropySolver.initialize` calls it, and `aragog.jax.phase.with_separation_peak` for the tables of the JAX path. |
| `heat_flux_law` | Law of the heat flux (W m$^{-2}$): the law of the mass flux times the heat of `heat_of_moving_melt`. |
| `face_flux` | Signed flux of a law between the cell below and the cell above each face, positive for melt that rises. |
| `temperature_limited_flux` | Limit the flux from supply and intake with the cell temperatures (`energy.separation_follows_temperature`, default false). |
| `warn_temperature_reversal` | Log a warning with the pressure range in GPa where buoyancy opposes the temperature drop at half melt. The solver checks this at setup. |
| `check_separation_heat_direction` | Raise `ValueError` for heat that enters a hotter cell, crosses a wall or is nonfinite, or for nonpositive or nonfinite cell temperatures. |
| `face_melt_fractions` | Melt fraction below and above each face from the profile inside the cells, and the places where the law takes them (`separation_subcell`). |
| `check_single_peak` | Refuses a law of the heat flux with a dip of more than $10^{-3}$ W m$^{-2}$ between 2 peaks, a law whose peak the search misses by more than $10^{-6}$ of its height plus $10^{-3}$ W m$^{-2}$, and a value that is not finite. All hold at the sampled melt fractions. `EntropySolver.initialize` calls it, and with solid rheology and `separation_viscosity = "mixture"` also `EntropySolver.get_state`, for the law of the output state. |
| `check_no_missing_phase` | Refuses a flux that takes a phase out of a cell that holds none, or that crosses a wall; `EntropySolver.get_state` calls it. |

For the physics, see [Settling of crystals](../../Explanations/separation_flux.md). `EntropySolver` checks that the law of a run has 1 peak ([Which transitions give 1 peak](../../Explanations/separation_flux.md#which-transitions-give-1-peak)). A direct call of the JAX functions does not repeat this check, so it must take the settings that the solver has accepted.

::: aragog.separation
