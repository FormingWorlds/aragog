# The eddy diffusivity at the CMB node

What eddy diffusivity does Aragog give the core-mantle boundary (CMB) node, and how does the convective heat flux out of the core follow from it? This tutorial evaluates the rule on 3 kinds of CMB state and then moves the entropy gradient of the CMB node through 0, with the node above it once unstable and once stable.

With `inner_boundary_condition = 1` the CMB node follows the law of every other node: the mixing-length eddy diffusivity of its own gradient or its own floor, whichever is larger. The blocks use the default onset law of the mixing-length switch ([The switch of the mixing-length law](mlt_switch.md)), so a stable gradient gives exactly 0. The blocks below use the JAX function `compute_mlt` with material properties given by hand, so they need no tables of the equation of state (EOS). Run them in one Python session from the root of the repository.

[Eddy diffusivity at the CMB node](../Explanations/heat_transport.md#eddy-diffusivity-at-the-cmb-node) explains the rule, and [its validation](../Validation/cmb_eddy_flux.md) shows the checks.

## 1. The rule in 3 kinds of CMB state

The mesh has 4 basic nodes with a mixing length of 100 km. A kinematic viscosity of $10^{12}$ m$^2$ s$^{-1}$ puts the law on its viscous branch, far below the floor. The mush has the melt fraction 0.6 at the CMB node and 0.4 above it. With `kappah_floor` = 10 m$^2$ s$^{-1}$ the floor is about 9.35 m$^2$ s$^{-1}$ at the CMB node and 5 m$^2$ s$^{-1}$ at node 1.

```python
import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp

from aragog.jax.phase import MeshArrays, PhaseParams, PhaseProperties, compute_mlt

n = 4  # basic nodes: 0 is the CMB, 1 the node above it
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


def phase(phi0, phi1):
    """A mush with the melt fraction phi0 at the CMB node and phi1 above it."""
    ones = jnp.ones(n)
    return PhaseProperties(
        temperature=4000.0 * ones,  # K
        density=4500.0 * ones,  # kg/m^3
        heat_capacity=1000.0 * ones,  # J/kg/K
        thermal_expansivity=3.0e-5 * ones,  # 1/K
        dTdPs=1.0e-8 * ones,  # K/Pa
        melt_fraction=jnp.array([phi0, phi1, 0.4, 0.4]),
        viscosity=4.5e15 * ones,  # Pa s
        kinematic_viscosity=1.0e12 * ones,  # m^2/s, viscous branch below the floor
        thermal_conductivity=4.0 * ones,  # W/m/K
        latent_heat=4.0e5 * ones,  # J/kg
        capacitance=4500.0 * 4000.0 * ones,  # rho T, kg K/m^3
    )


params = PhaseParams(kappah_floor=10.0, phi_rheo=0.4, phi_width=0.15, eddy_diff_thermal=1.0)
states = {  # default mlt_switch_width, 1e-8 J/kg/K/m
    'stable CMB, node 1 unstable': (1.0e-4, -1.0e-8),
    'unstable CMB, node 1 unstable': (-1.0e-8, -1.0e-8),
    'unstable CMB, node 1 stable': (-1.0e-8, 1.0e-4),
}
for name, (g0, g1) in states.items():
    kh, _ = compute_mlt(jnp.array([g0, g1, -1.0e-4, -1.0e-4]), phase(0.6, 0.4), mesh, params)
    print(f'{name:35s} kh[0] = {float(kh[0]):9.3g} m^2/s, kh[1] = {float(kh[1]):9.3g} m^2/s')
```

```text
stable CMB, node 1 unstable         kh[0] =         0 m^2/s, kh[1] =         5 m^2/s
unstable CMB, node 1 unstable       kh[0] =      9.35 m^2/s, kh[1] =         5 m^2/s
unstable CMB, node 1 stable         kh[0] =      9.35 m^2/s, kh[1] =         0 m^2/s
```

Over a stable CMB gradient the CMB node has no eddy diffusivity, also when node 1 convects. Over an unstable CMB gradient it keeps its own floor, also when node 1 is stable and has no eddy diffusivity at all. So $\kappa_h[0]$ depends on node 0 alone.

## 2. The CMB flux across the onset at the CMB

Both nodes now have the melt fraction 0.4, so the floor is 5 m$^2$ s$^{-1}$. The loop moves the CMB gradient from $-2w$ to $+w$ and prints the convective CMB flux $F_\mathrm{conv}[0] = -\rho T \kappa_h[0]\,\partial S/\partial r[0]$, with node 1 unstable and with node 1 stable.

```python
rho_t = 4500.0 * 4000.0  # kg K / m^3
w = 1.0e-8  # J/kg/K/m, the default mlt_switch_width
print('dS/dr[0] / w   F_conv[0], node 1 unstable   F_conv[0], node 1 stable   [W/m^2]')
for u in (-2.0, -1.0, -0.5, -0.1, 0.0, 1.0):
    g0, f = u * w, []
    for g1 in (-1.0e-4, 1.0e-4):
        kh, _ = compute_mlt(jnp.array([g0, g1, -1.0e-4, -1.0e-4]), phase(0.4, 0.4), mesh, params)
        f.append(-rho_t * float(kh[0]) * g0 + 0.0)  # + 0.0: no -0
    print(f'{u:+12.1f}   {f[0]:+26.4g}   {f[1]:+24.4g}')
```

```text
dS/dr[0] / w   F_conv[0], node 1 unstable   F_conv[0], node 1 stable   [W/m^2]
        -2.0                         +1.8                       +1.8
        -1.0                         +0.9                       +0.9
        -0.5                       +0.225                     +0.225
        -0.1                     +0.00252                   +0.00252
        +0.0                           +0                         +0
        +1.0                           +0                         +0
```

The 2 columns are equal: the CMB flux does not depend on node 1. From $-w$ on the CMB node has its full floor, so the flux grows with the gradient. Between $-w$ and 0 the weight $r$ takes the floor to 0, and the flux goes to 0 with a slope of 0. On a stable CMB gradient the flux is 0, and heat crosses the CMB by conduction only.

With `inner_boundary_condition = 1` and `core_bc` `energy_balance` or `gradient`, $\kappa_h[0]$ is part of the CMB heat flux. There the solver refuses the `nearest_boundary` mixing length, which is 0 at the CMB ([The mixing-length profile and the core-mantle boundary](../Explanations/mixing_length.md#the-mixing-length-profile-and-the-core-mantle-boundary)).
