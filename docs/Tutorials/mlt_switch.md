# The switch of the mixing-length law at zero entropy gradient

How does the eddy diffusivity change where the entropy gradient of a melt changes sign? This tutorial evaluates the mixing-length law on 7 gradients around $\partial S/\partial r = 0$, with the default hard switch and with the smooth switch, and then does the same for the diffusivity floor.

The smooth switch turns the drive, the floor and the chemical eddy diffusivity $\kappa_c$ on over a width $w$ = `energy.mlt_switch_width` (here $10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$); the default $w = 0$ gives the hard switch. The blocks below use the JAX function `compute_mlt` with material properties given by hand, so they need no tables of the equation of state (EOS). They need the JAX extra (`pip install -e '.[jax]'`). Run them in one Python session from the root of the repository.

[The switch at zero entropy gradient](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient) explains the law, and [its validation](../Validation/numerics.md#the-switch-at-zero-entropy-gradient) shows the checks.

## 1. The mixing-length diffusivity of a melt

The melt has a mixing length of 100 km and a kinematic viscosity of $10^{-6}$ m$^2$ s$^{-1}$, so the law is on its inviscid branch, $\kappa_h = a\,d^{1/2}$ with the drive $d$. The floor is off. Node 0 is the CMB node, which follows its own rule ([Eddy diffusivity at the CMB node](../Explanations/heat_transport.md#eddy-diffusivity-at-the-cmb-node)), so the loop prints nodes 1 to 7. The last column is the convective flux $F_\mathrm{conv} = -\rho T \kappa_h\,\partial S/\partial r$ of the smooth switch; a positive flux goes up.

```python
import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp

from aragog.jax.phase import MeshArrays, PhaseParams, PhaseProperties, compute_mlt

n = 8  # basic nodes: 0 is the CMB node, 1 to 7 take the gradients below
w = 1.0e-8  # J/kg/K/m, energy.mlt_switch_width of the smooth switch
r = jnp.linspace(3.5e6, 6.371e6, n)
p = jnp.linspace(120e9, 1e9, n)
mesh = MeshArrays(
    d_dr_matrix=jnp.zeros((n, n - 1)),
    quantity_matrix=jnp.zeros((n, n - 1)),
    area=jnp.ones(n),
    volume=jnp.ones(n),
    radii_basic=r,
    radii_stag=0.5 * (r[1:] + r[:-1]),
    mixing_length=jnp.full(n, 1.0e5),  # m
    mixing_length_sq=jnp.full(n, 1.0e10),
    mixing_length_cu=jnp.full(n, 1.0e15),
    P_stag=0.5 * (p[1:] + p[:-1]),
    P_basic=p,
    dP_dr_basic=jnp.gradient(p, r),
    gravity=jnp.full(n, 9.81),
)
ones = jnp.ones(n)
melt = PhaseProperties(
    temperature=4000.0 * ones,  # K
    density=4500.0 * ones,  # kg/m^3
    heat_capacity=1000.0 * ones,  # J/kg/K
    thermal_expansivity=3.0e-5 * ones,  # 1/K
    dTdPs=1.0e-8 * ones,  # K/Pa
    melt_fraction=ones,
    viscosity=0.1 * ones,  # Pa s
    kinematic_viscosity=1.0e-6 * ones,  # m^2/s, inviscid branch
    thermal_conductivity=4.0 * ones,  # W/m/K
    latent_heat=4.0e5 * ones,  # J/kg
    capacitance=4500.0 * 4000.0 * ones,  # rho T, kg K/m^3
)
dsdr = w * jnp.array([-20.0, 20.0, 5.0, 1.0, 0.0, -1.0, -5.0, -20.0])
base = dict(phi_rheo=0.4, phi_width=0.15, eddy_diff_thermal=1.0)
laws = {
    'hard': PhaseParams(kappah_floor=0.0, mlt_switch_width=0.0, **base),
    'smooth': PhaseParams(kappah_floor=0.0, mlt_switch_width=w, **base),
}
kh = {name: compute_mlt(dsdr, melt, mesh, law)[0] for name, law in laws.items()}
print('dS/dr / w   kh hard [m^2/s]   kh smooth [m^2/s]   F_conv smooth [W/m^2]')
for i in range(1, n):  # node 0 follows the CMB rule
    f = -4500.0 * 4000.0 * float(kh['smooth'][i]) * float(dsdr[i])
    hard, smooth = float(kh['hard'][i]), float(kh['smooth'][i])
    print(f'{float(dsdr[i]) / w:+9.0f}   {hard:15.4g}   {smooth:17.4g}   {f:+21.4g}')
```

```text
dS/dr / w   kh hard [m^2/s]   kh smooth [m^2/s]   F_conv smooth [W/m^2]
      +20                 0              0.3894                  -1.402
       +5                 0               702.9                  -632.6
       +1                 0                4801                  -864.2
       +0                 0                7141                      -0
       -1              8578                9830                   +1769
       -5         1.918e+04           1.919e+04              +1.727e+04
      -20         3.836e+04           3.836e+04              +1.381e+05
```

On the unstable side ($\partial S/\partial r < 0$) the 2 laws differ by 15 % at $-w$ and by less than 0.1 % from $-5w$. At $\partial S/\partial r = 0$ the smooth law gives $a (w \ln 2)^{1/2}$ = 7141 m$^2$ s$^{-1}$, but the flux is 0. On the stable side the smooth law carries heat down the entropy gradient, which mixes the face; at $+20w$ that flux is 1.4 W m$^{-2}$.

## 2. The diffusivity floor

A kinematic viscosity of $10^{12}$ m$^2$ s$^{-1}$ puts the law on its viscous branch, where the mixing-length diffusivity is far below the floor. `kappah_floor` is 10 m$^2$ s$^{-1}$, and the melt fraction 1 gives the full floor.

```python
import equinox as eqx

floor = {
    name: PhaseParams(kappah_floor=10.0, mlt_switch_width=width, **base)
    for name, width in (('hard', 0.0), ('smooth', w))
}
slow = eqx.tree_at(lambda q: q.kinematic_viscosity, melt, 1.0e12 * ones)  # viscous branch
for name, law in floor.items():
    kh, _ = compute_mlt(dsdr, slow, mesh, law)
    print(f'{name:6s} kh [m^2/s]:', '  '.join(f'{float(k):8.3g}' for k in kh[1:]))
```

```text
hard   kh [m^2/s]:        0         0         0         0        10        10        10
smooth kh [m^2/s]: 2.06e-08    0.0669      2.69         5      7.31      9.93        10
```

The hard switch gives the floor only on the unstable side. The smooth switch weights the floor by the logistic function $1/(1 + e^{(\partial S/\partial r)/w})$: half the floor at $\partial S/\partial r = 0$, and $2.1 \times 10^{-9}$ of it at $+20w$.
