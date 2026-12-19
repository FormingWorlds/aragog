# Retained crystals in the core

With `freezing_mode = "retained"`, each crystal stays where it forms. A core can then contain a central solid, a separate band of crystals or a solid lid. All of these regions release latent heat as they grow. See [core boundary conditions](core_bc.md) for the choice of thermal model.

## Heat at first contact

With retained crystals, the standalone `CoreModule.step` finds the temperature change from the integrated heat balance.
At first contact, a finite heat loss can change the temperature by less than the spacing between two floating-point values.
The module carries the signed difference between the imposed heat and the heat of the represented temperature change into the next step as `unresolved_heat` in joules.

The coupled entropy solver advances the core temperature with the instantaneous effective heat capacity.
It does not call `CoreModule.step` or carry `unresolved_heat`.
Near the first appearance of a solid band, check the change in core heat content against the heat transferred through the core-mantle boundary.

## Limits of retained freezing

A crystal takes a fraction of each light element from the liquid. The partition coefficient sets the ratio of the concentrations in the crystal and the liquid. The other solute mixes through the liquid until the first parcel reaches its composition limit. Each shell then freezes its own liquid. At the eutectic, a parcel can lose heat at constant temperature. The standalone step uses this heat loss to find the mass of liquid that remains. It assumes the same latent heat law for both solids.

The model retains a crystal even if enrichment lowers the melting point below the temperature of the crystal. The mass of solid outside the connected inner core is `M_solid_outside_ic_kg` in kg. When `core_local_freezing` is true, the parcels no longer share one composition. The outer-core mass fractions then read NaN.

The standalone diagnostics identify the assumptions that apply to the complete path.

- `core_mixed_across_band` marks a common liquid composition on both sides of a solid band.
- `core_mixed_under_lid` marks downward mixing of the light liquid below a solid lid, despite stable stratification. This transport of light material to depth costs energy.
- `core_missing_terminal_data` marks an unidentified solute or enrichment in Si, H or N. The model lacks a terminal phase diagram for these solutes.
- `core_density_outside_calibration` marks a density factor below 0.8. The linear density law then lies outside its calibration.
- `core_eutectic_extrapolated` marks pressures outside the binary data.

The flag `core_congruent_solute` marks a change in the partition law. An unidentified solute freezes with the iron at the bulk composition. For an alloy, the flag indicates that a parcel has started to freeze with the composition of its terminal liquid. A configured partition coefficient below 1 then applies only to the primary solid.
