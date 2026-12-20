# The switch of the mixing-length law at zero entropy gradient

How does the eddy diffusivity change where the entropy gradient of a melt changes sign? This tutorial evaluates the mixing-length law on 7 gradients around $\partial S/\partial r = 0$, with the hard switch and with the default onset law, and then does the same for the diffusivity floor.

The onset law turns the drive, the floor and the chemical eddy diffusivity $\kappa_c$ on over a width $w$ = `energy.mlt_switch_width` (default $10^{-8}$ J kg$^{-1}$ K$^{-1}$ m$^{-1}$) on the unstable side of $\partial S/\partial r = 0$; $w = 0$ gives the hard switch. The blocks below use the JAX function `compute_mlt` with material properties given by hand, so they need no tables of the equation of state (EOS). They need the JAX extra (`pip install -e '.[jax]'`). Run them in one Python session from the root of the repository.

[The switch at zero entropy gradient](../Explanations/mixing_length.md#the-switch-at-zero-entropy-gradient) explains the law, and [its validation](../Validation/numerics.md#the-switch-at-zero-entropy-gradient) shows the checks.

## 1. The mixing-length diffusivity of a melt

The melt has a mixing length of 100 km and a kinematic viscosity of $10^{-6}$ m$^2$ s$^{-1}$, so the law is on its inviscid branch, $\kappa_h = a\,d^{1/2}$ with the drive $d$. The floor is off. Node 0 is the CMB node; it follows the same law at its own gradient ([Eddy diffusivity at the CMB node](../Explanations/heat_transport.md#eddy-diffusivity-at-the-cmb-node)), and the loop prints nodes 1 to 7. The last column is the convective flux $F_\mathrm{conv} = -\rho T \kappa_h\,\partial S/\partial r$ of the onset law; a positive flux goes up.

```python
import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp

from aragog.jax.phase import MeshArrays, PhaseParams, PhaseProperties, compute_mlt

n = 8  # basic nodes: 0 is the CMB node, 1 to 7 take the gradients below
w = 1.0e-8  # J/kg/K/m, the default energy.mlt_switch_width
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
dsdr = w * jnp.array([-20.0, 5.0, 1.0, 0.0, -0.5, -1.0, -5.0, -20.0])
base = dict(phi_rheo=0.4, phi_width=0.15, eddy_diff_thermal=1.0)
laws = {
    'hard': PhaseParams(kappah_floor=0.0, mlt_switch_width=0.0, **base),
    'onset': PhaseParams(kappah_floor=0.0, **base),  # default width
}
kh = {name: compute_mlt(dsdr, melt, mesh, law)[0] for name, law in laws.items()}
print('dS/dr / w   kh hard [m^2/s]   kh onset [m^2/s]   F_conv onset [W/m^2]')
for i in range(1, n):  # nodes 1 to 7
    f = -4500.0 * 4000.0 * float(kh['onset'][i]) * float(dsdr[i]) + 0.0  # + 0.0: no -0
    hard, onset = float(kh['hard'][i]), float(kh['onset'][i])
    print(f'{float(dsdr[i]) / w:+9.1f}   {hard:15.4g}   {onset:16.4g}   {f:+20.4g}')
```

```text
dS/dr / w   kh hard [m^2/s]   kh onset [m^2/s]   F_conv onset [W/m^2]
     +5.0                 0                  0                     +0
     +1.0                 0                  0                     +0
     +0.0                 0                  0                     +0
     -0.5              6065               3502                 +315.2
     -1.0              8578               6065                  +1092
     -5.0         1.918e+04          1.751e+04             +1.576e+04
    -20.0         3.836e+04          3.744e+04             +1.348e+05
```

On the stable side ($\partial S/\partial r \ge 0$) both laws give $\kappa_h = 0$, so no heat flows by convection. On the unstable side the onset law gives $(x/(x+w))^{1/2}$ times the hard-switch value, with $x = -\partial S/\partial r$: 0.707 times at $-w$ and 0.976 times at $-20w$. The flux of the onset law starts at 0 with a slope of 0.

Use the same melt to check the chemical weight with the thermal floor off. At node 4 the gradient is $-w/2$, so the cubic weight is 0.5. Both diffusivity factors are 1. The following call evaluates the coefficients directly, without a boundary solve.

```python
thermal, chemical = compute_mlt(dsdr, melt, mesh, laws['onset'], surface_floor=False)
assert thermal[4] > 0
assert jnp.isclose(chemical[4] / thermal[4], 0.5, rtol=1e-12, atol=0)
```

The [surface test](../Validation/mixing_flux.md#chemical-diffusivity-at-a-fixed-surface-temperature) compares both routines on a surface held at fixed temperature.

## 2. The diffusivity floor

A kinematic viscosity of $10^{12}$ m$^2$ s$^{-1}$ puts the law on its viscous branch, where the mixing-length diffusivity is far below the floor. `kappah_floor` is 10 m$^2$ s$^{-1}$, and the melt fraction 1 gives the full floor.

```python
import equinox as eqx

floor = {
    name: PhaseParams(kappah_floor=10.0, mlt_switch_width=width, **base)
    for name, width in (('hard', 0.0), ('onset', w))
}
slow = eqx.tree_at(lambda q: q.kinematic_viscosity, melt, 1.0e12 * ones)  # viscous branch
for name, law in floor.items():
    kh, _ = compute_mlt(dsdr, slow, mesh, law)
    print(f'{name:6s} kh [m^2/s]:', '  '.join(f'{float(k):8.3g}' for k in kh[1:]))
```

```text
hard   kh [m^2/s]:        0         0         0        10        10        10        10
onset  kh [m^2/s]:        0         0         0         5        10        10        10
```

The hard switch gives the full floor on every unstable face. The onset law weights the floor by $r = s^2(3 - 2s)$, $s = \min(\max(x/w, 0), 1)$: half the floor at $-w/2$, the full floor from $-w$ on, and none on a stable face.
