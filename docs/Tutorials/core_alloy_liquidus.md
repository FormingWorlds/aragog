# The melting point of a core alloy

This tutorial computes the liquidus of an iron alloy with light elements at core pressures, with `aragog.core.AlloyLiquidus`. You need an installed aragog and nothing else: the code needs no EOS tables.

The liquidus is the temperature at which a melt of a given composition starts to freeze. The steps show the eutectic points of the 3 binaries that lower the melting point, the liquidus of a mixed alloy and its slope. They also show the flags that mark extrapolated pressures and compositions past the eutectic. The last steps use the alloy in the core module and list what a new binary needs. [The core alloy liquidus](../Explanations/core_alloy_liquidus.md) explains the model, and [its validation](../Validation/core_alloy_liquidus.md) shows the checks against the source papers.

## 1. The eutectic points

This step prints the eutectic point of each binary at 135 GPa, near the core-mantle boundary of the Earth.

```python
from aragog.core import AlloyLiquidus, IronMeltingCurve, eutectic

for el in ('S', 'C', 'O'):
    t_e, w_e = eutectic(el, 135e9)
    print(f'Fe-{el} eutectic at 135 GPa: {float(t_e):.0f} K, {100 * float(w_e):.2f} wt% {el}')
```

```text
Fe-S eutectic at 135 GPa: 2672 K, 9.35 wt% S
Fe-C eutectic at 135 GPa: 2997 K, 3.77 wt% C
Fe-O eutectic at 135 GPa: 3180 K, 12.45 wt% O
```

A binary is iron with one light element X, written Fe-X. Its eutectic is the composition that melts at the lowest temperature, and it changes with pressure. The unit wt% is percent by mass. At this pressure the Fe-S eutectic is the coldest of the 3 binaries.

## 2. The liquidus of a mixed alloy

This step shows that an alloy with 2 wt% S, 0.5 wt% C, 3 wt% O and 4 wt% Si melts below pure iron. Si lowers no melting point. Its atoms count with the iron.

```python
alloy = AlloyLiquidus({'S': 0.02, 'C': 0.005, 'O': 0.03, 'Si': 0.04})
for p_gpa in (135.0, 330.0):
    t_fe = float(IronMeltingCurve.t_melt_pure(p_gpa * 1e9))
    t_liq = float(alloy.t_melt(p_gpa * 1e9))
    print(f'{p_gpa:.0f} GPa: pure Fe {t_fe:.0f} K, alloy {t_liq:.0f} K, depression {t_fe - t_liq:.0f} K')
```

```text
135 GPa: pure Fe 4180 K, alloy 3567 K, depression 613 K
330 GPa: pure Fe 6229 K, alloy 4544 K, depression 1685 K
```

The depression is how far the liquidus of the alloy lies below the melting point of pure iron. It grows with pressure, from 613 K at 135 GPa to 1685 K at 330 GPa.

## 3. Slope and flags

This step prints the slope of the liquidus and its 2 flags at 3 pressures.

```python
import numpy as np

p = np.array([135e9, 330e9, 500e9])
slope = np.asarray(alloy.gradient(p)) * 1e9
flags = alloy.status(p)
for q, g, past, ext in zip(p / 1e9, slope, flags['past_eutectic'], flags['extrapolated']):
    print(f'{q:.0f} GPa: dT/dP {g:.2f} K/GPa, past eutectic {bool(past)}, extrapolated {bool(ext)}')
rich = AlloyLiquidus({'S': 0.12})
print(f"12 wt% S at 135 GPa: {float(rich.t_melt(135e9)):.0f} K, "
      f"past eutectic {bool(rich.status(np.array([135e9]))['past_eutectic'][0])}")
```

```text
135 GPa: dT/dP 7.69 K/GPa, past eutectic False, extrapolated False
330 GPa: dT/dP 3.60 K/GPa, past eutectic False, extrapolated True
500 GPa: dT/dP 5.71 K/GPa, past eutectic False, extrapolated True
12 wt% S at 135 GPa: 2672 K, past eutectic True
```

The slope dT/dP, compared with the slope of the adiabat, decides whether a core freezes from the centre or from the top. The flag `extrapolated` marks a pressure outside the data of a binary present in the alloy. The flag `past_eutectic` marks a composition past the eutectic: the sum of $w_i / w_{e,i}$ over S, C and O is above 1. For one light element this means richer in it than the eutectic. The code holds the liquidus of such a composition at the eutectic value.

At 330 GPa the alloy is flagged because its O is outside the data: the Fe-O eutectic composition is read up to 325 GPa. The alloy with 12 wt% S is past the eutectic, so its liquidus is the Fe-S eutectic temperature of step 1.

## 4. Below 21 GPa

This step prints the eutectic and the liquidus at low pressure, where measured points take over from the fits.

- Below 21 GPa the Fe-S eutectic comes from measured points at 1 bar, 10 and 14 GPa. These points join the fit over 18 to 21 GPa.
- The liquidus counts the light element in compound units Fe$_k$X$_m$, not as single atoms. For S these units change from FeS to Fe$_3$S over 18 to 26 GPa.
- The Fe-C eutectic runs from its 1 bar value into the fit at 5 GPa.

```python
for el in ('S', 'C'):
    for p_gpa in (0.0, 10.0, 20.0):
        t_e, w_e = eutectic(el, p_gpa * 1e9)
        print(f'Fe-{el} eutectic at {p_gpa:.0f} GPa: {float(t_e):.0f} K, {100 * float(w_e):.2f} wt% {el}')
small = AlloyLiquidus({'S': 0.08})
p = np.array([6e9, 12e9, 22e9, 30e9])
for q, t, g in zip(p / 1e9, np.asarray(small.t_melt(p)), np.asarray(small.gradient(p)) * 1e9):
    print(f'8 wt% S at {q:.0f} GPa: {t:.0f} K, dT/dP {g:.1f} K/GPa')
```

```text
Fe-S eutectic at 0 GPa: 1261 K, 31.18 wt% S
Fe-S eutectic at 10 GPa: 1188 K, 20.57 wt% S
Fe-S eutectic at 20 GPa: 1329 K, 14.79 wt% S
Fe-C eutectic at 0 GPa: 1416 K, 4.30 wt% C
Fe-C eutectic at 10 GPa: 1696 K, 4.21 wt% C
Fe-C eutectic at 20 GPa: 1942 K, 4.06 wt% C
8 wt% S at 6 GPa: 1783 K, dT/dP -3.3 K/GPa
8 wt% S at 12 GPa: 1722 K, dT/dP -16.4 K/GPa
8 wt% S at 22 GPa: 1962 K, dT/dP 98.3 K/GPa
8 wt% S at 30 GPa: 2253 K, dT/dP 13.6 K/GPa
```

The Fe-S eutectic falls from 1 bar to 14 GPa, and the liquidus of 8 wt% S falls from 5.0 to 15.6 GPa. In a core at these pressures, iron therefore starts to freeze at the top, not at the centre.

!!! warning "The steep slope at 22 GPa has no data behind it"
    At 22 GPa the liquidus is steep because the change of S units adds to its slope. No data supports this slope. The [validation](../Validation/core_alloy_liquidus.md) states how far the liquidus is from the measured points below 15 GPa.

## 5. The alloy in the core module

This step builds the core budget of the `core_module` boundary condition with the alloy liquidus, and compares it with the default iron curve. `melting_curve = "alloy"` takes the bulk mass fractions `w_S`, `w_C`, `w_O`, `w_Si`, `w_H` and `w_N` of the core; an unset one is 0. In a configuration file they go under `[boundary_conditions.core_module_params]`.

```python
from aragog.core import build_core_module_budget

for params in ({'melting_curve': 'iron'}, {'melting_curve': 'alloy', 'w_S': 0.01, 'w_Si': 0.04}):
    budget = build_core_module_budget(params, r_cmb=3480e3, p_cmb_fallback=136e9)
    curve = type(budget.melting_curve).__name__
    print(f'{curve}: onset {budget.t_onset:.0f} K, freeze-out {budget.t_freeze:.0f} K')
```

```text
IronMeltingCurve: onset 4715 K, freeze-out 4192 K
AlloyLiquidus: onset 4334 K, freeze-out 4068 K
```

The onset is the CMB temperature at which the inner core starts to grow at the centre, and the freeze-out is the CMB temperature at which the whole core is solid, for a core without partition keys as here. With this alloy the inner core starts to grow 381 K colder than with the iron curve. Without the partition keys `D_S` to `D_N` (each 1 when unset) the outer core keeps the bulk composition as the inner core grows. With a key below 1 it gets richer in that element ([light elements in the outer core](../Explanations/core_bc.md#light-elements-in-the-outer-core)). An alloy core has no fixed bound on the outer-core mass. The iron curve with a gravitational term (`alpha_c`, `c_light`) or a light-element depression, and the quadratic curve with a gravitational term, refuse a state whose outer core holds less than 0.9 of the core mass; with enrichment, the [limits of the enrichment](../Explanations/core_bc.md#partition-coefficients-and-limits-of-the-enrichment) apply. [The validation](../Validation/core.md#20-the-alloy-melting-curve-in-the-core-budget) shows what a fixed composition means for the growth of the inner core.

## 6. Adding a binary

This step lists what a new light element that lowers the melting point needs. It needs 5 parts in `aragog/core/alloy.py` and its data folder `aragog/core/eutectics/`:

1. A table `fe_<el>_composition.csv` of the eutectic liquid composition against pressure. The composition is a mass fraction. The header of the table names its source.
2. The eutectic temperature. This is a Simon fit in `_SIMON`, or a table read like `fe_o_temperature.csv`.
3. The Fe$_k$X$_m$ unit of the binary, like `_UNIT_O`, in the units of `_liquidus`. The element also goes in `DEPRESSING`, with its atomic weight in `_MOLAR`.
4. The pressure range of its data in `_data()`, and its branch in `_eutectic_in_data`. A binary with points below its fit, like S and C, also has a table `fe_<el>_low_pressure.csv`. This table lists pressure, eutectic temperature and composition.
5. The element in the tuple `('S', 'C')` of `_data()` when it has such a low-pressure table; the last 3 rows of its composition table must then pass `_end_join`. Without that table, or with a temperature table like that of O, it also needs its branch in `node_pressures()`.

Then add the binary to the end-point test `tests/test_core_alloy_liquidus.py::test_each_binary_runs_through_pure_iron_and_its_eutectic`. If the source paper draws liquidus curves, also add a test like `::test_the_fe_s_liquidus_curves_of_mori_are_the_ideal_form_on_fe3s_units`.
