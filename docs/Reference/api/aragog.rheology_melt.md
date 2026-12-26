# `aragog.rheology_melt`

The `aragog.rheology_melt` module holds the viscosity law of the silicate melt and the check of the option `melt_viscosity`. The NumPy and the JAX phase evaluators both call it, and so does PROTEUS for its surface layer, its trapped volatiles and its tides.

The function takes the pressure in Pa and returns a decimal logarithm, while the [formula](../../Explanations/melt_viscosity.md#the-law) is written with GPa and a natural logarithm. This gives the viscosity at the surface and 3000 K, 0.0073 Pa s:

```python
from aragog.rheology_melt import log10_melt_viscosity

viscosity = 10 ** log10_melt_viscosity(3000.0, 0.0)  # Pa s
```

| Name | Role |
|------|------|
| `log10_melt_viscosity` | log$_{10}$ of the viscosity of liquid MgSiO$_3$ \[Pa s\] at a temperature \[K\] and a pressure \[Pa\], in the array namespace `xp` (`numpy` or `jax.numpy`). |
| `check_melt_viscosity` | Refuse an unknown mode, and the law together with constant properties. |
| `MELT_VISCOSITY_LAWS` | The laws by name: `'mgsio3'` is `log10_melt_viscosity`. The option accepts these names and `'constant'`. |
| `MELT_VISCOSITY_DEFAULT` | `'constant'`. |
| `TEMPERATURE_MIN` | 1400 K. Below it the law keeps its value at 1400 K. |
| `DATA_PRESSURE_MAX` | $1.16 \times 10^{12}$ Pa, the highest pressure of the simulated states behind the law, rounded. With the law, the solver logs a warning when its mantle goes deeper. |

For the law, its sources and its limits, see [The viscosity of the melt](../../Explanations/melt_viscosity.md).

::: aragog.rheology_melt
