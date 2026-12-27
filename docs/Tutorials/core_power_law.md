# The power-law core adiabat

This tutorial builds the core of an Earth-size planet with the 2 forms of the core adiabat, `"exact"` and `"power_law"`, and compares their temperatures and heat flows. You need an installed aragog and nothing else: the code needs no EOS tables. [The temperature profile of the core](../Explanations/core_bc.md#the-temperature-profile-of-the-core) explains the 2 forms, and [the core temperature law](../Validation/core_adiabat.md) shows the checks against published data.

## 1. The centre temperature

This step fits a Gaussian core to a core mass, a CMB radius and the pressures at the CMB and the centre. It then prints the ratio of the centre temperature to the CMB temperature for each form.

```python
from aragog.core import GaussianCoreProfiles

core = dict(m_core=1.941e24, p_cen=367.6e9, r_cmb=3438.7e3, p_cmb=133.3e9, alpha=1.35e-5, c_p=840.0)
exact = GaussianCoreProfiles.from_structure(**core)
power = GaussianCoreProfiles.from_structure(**core, adiabat_mode='power_law')
for name, p in (('exact', exact), ('power_law', power)):
    print(f'{name}: T_cen / T_cmb = {float(p.t_cen(1.0)):.4f}')
print(f'Shifted pressure ratio to the power 0.37 = {((367.6 + 21) / (133.3 + 21)) ** 0.37:.4f}')
print(f'same density: rho_cen {exact.rho_cen:.1f} and {power.rho_cen:.1f} kg/m3')
```

```text
exact: T_cen / T_cmb = 1.3807
power_law: T_cen / T_cmb = 1.4074
Shifted pressure ratio to the power 0.37 = 1.4074
same density: rho_cen 12931.9 and 12931.9 kg/m3
```

The power law gives the ratio $[(P_\text{cen}+P_h)/(P_\text{cmb}+P_h)]^{0.37}$ with $P_h=21$ GPa exactly. The form of the adiabat does not change the density fit, so the core mass and pressures stay the same.

## 2. The heat flow down the adiabat

This step builds the energy and entropy budgets of each core and prints the adiabatic temperature gradient at the CMB, the heat flow $Q_k$ that conduction carries down the adiabat at the CMB and the entropy sink $E_k$ of that conduction, for a CMB temperature of 4000 K and a conductivity of 130 W m$^{-1}$ K$^{-1}$.

```python
from aragog.core import CoreEnergyBudget, IronMeltingCurve
from aragog.core.entropy import CoreEntropyBudget

for name, p in (('exact', exact), ('power_law', power)):
    budget = CoreEnergyBudget(p, IronMeltingCurve(), ds_fusion=172.8, icn_width=10.0)
    ent = CoreEntropyBudget(budget, k_core=130.0)
    q_k = float(ent.adiabatic_heat_flow(4000.0))
    print(f'{name}: dT/dr at the CMB {1e3 * float(p.adiabat_gradient(p.r_cmb, 4000.0)):.3f} K/km, '
          f'Q_k {q_k / 1e12:.2f} TW, E_k {float(ent.conduction_sink()) / 1e6:.1f} MW/K')
```

```text
exact: dT/dr at the CMB -0.704 K/km, Q_k 13.61 TW, E_k 443.2 MW/K
power_law: dT/dr at the CMB -1.098 K/km, Q_k 21.21 TW, E_k 678.9 MW/K
```

At the CMB the local exponent is 0.21 for constant $\alpha$ and 0.32 for the power law. The magnitude of the gradient and $Q_k$ rise by 56 %. A core needs a larger CMB heat flow to convect by its heat alone. Li et al. (2022)[^cite-li2022] give an exponent of 0.322 at a nearby state, 136 GPa and 4000 K ([validation](../Validation/core_adiabat.md)).

## 3. The exponent and pressure shift

Set the shift in Pa. A zero shift gives a constant exponent. The constant-expansivity modes reject both parameters.

```python
for n, shift in ((0.35, 0.0), (0.35, 21e9), (0.37, 21e9)):
    p = GaussianCoreProfiles.from_structure(**core, adiabat_mode='power_law', adiabat_exponent=n,
                                               adiabat_pressure_shift=shift)
    print(f'n = {n}, shift = {shift/1e9:g} GPa: T_cen / T_cmb = {float(p.t_cen(1.0)):.4f}')
try:
    GaussianCoreProfiles.from_structure(**core, adiabat_mode='exact', adiabat_exponent=0.35)
except ValueError as err:
    print('ValueError:', err)
```

```text
n = 0.35, shift = 0 GPa: T_cen / T_cmb = 1.4262
n = 0.35, shift = 21 GPa: T_cen / T_cmb = 1.3816
n = 0.37, shift = 21 GPa: T_cen / T_cmb = 1.4074
ValueError: adiabat_exponent applies to the power_law mode only, not to 'exact'
```

## 4. The power law in the core module

The core module takes the 3 keys in its flat parameter dict. This step builds a budget fitted to the same core.

```python
from aragog.core import build_core_module_budget

params = {'adiabat_mode': 'power_law', 'adiabat_exponent': 0.37, 'adiabat_pressure_shift': 21e9,
           'm_core': 1.941e24, 'p_cen': 367.6e9}
budget = build_core_module_budget(params, r_cmb=3438.7e3, p_cmb_fallback=133.3e9)
print(budget.profiles.adiabat_mode, budget.profiles.adiabat_exponent, budget.profiles.adiabat_pressure_shift)
print(f'T_cen / T_cmb = {float(budget.profiles.t_cen(1.0)):.4f}')
```

```text
power_law 0.37 21000000000.0
T_cen / T_cmb = 1.4074
```

In PROTEUS, set `adiabat_mode`, `adiabat_exponent` and `adiabat_pressure_shift` (Pa) in `[interior_energetics.aragog.core_module]`.

[^cite-li2022]: Q. Li, J.-W. Xian, Y. Zhang, T. Sun, L. Vočadlo, *[Thermal properties of liquid iron at conditions of planetary cores](https://doi.org/10.1029/2021JE007015)*, Journal of Geophysical Research: Planets, 127, e2021JE007015, 2022.
