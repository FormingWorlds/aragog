"""Liquid iron free energy of Li et al. (2022) and the reference values of the power-law core adiabat checks.

Li et al. (2022), JGR Planets 127, e2021JE007015, https://doi.org/10.1029/2021JE007015, Eqs. 1-4 and
Table 1 (pp. 3-4): the Helmholtz energy per atom

    F = -sum_{i != 1} c_ij (t^i - t) / (i - 1) f^j - sum_j c_1j f^j t ln t + F0(f) t,
    F0 = sum_j d_j f^j,  t = T / 10^4 K,  f = ((V0 / V)^(2/3) - 1) / 2,  V0 = 6.97 A^3/atom,

in eV/atom. Pressure, entropy, heat capacities, expansion coefficient, bulk moduli and the
Grueneisen parameter follow by automatic differentiation. Isentropes integrate d ln T / d ln V =
-gamma in ln V (RK4). ``python tools/verification/li2022_liquid_iron.py`` writes
``tests/validation/data/li2022_liquid_iron.csv`` and its provenance file.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import constants as sc

jax.config.update('jax_enable_x64', True)

# Table 1 of Li et al. (2022): C[j, i] = c_ij for i = 0, 1, 2; D[j] = d_j
C = jnp.array(
    [
        [-6.33398, 4.15051, 0.04097],
        [33.15671, 2.82654, -0.36173],
        [145.08894, -4.00514, -0.30364],
        [95.85711, 1.28082, 0.19107],
        [-75.13252, -122.99523, 34.88034],
    ]
)
D = jnp.array([-15.35200, 51.89954, 124.67947, 97.72656, -153.06548])
T0, V0 = 1.0e4, 6.97
EV_A3_GPA = sc.e * 1e30 / 1e9  # eV/A^3 in GPa
M_FE = 55.845 * sc.physical_constants['atomic mass constant'][0]  # kg per atom
J = jnp.arange(5)


def free_energy(v, t_k):
    """Helmholtz energy [eV/atom] at volume ``v`` [A^3/atom] and temperature ``t_k`` [K]."""
    t, f = t_k / T0, 0.5 * ((V0 / v) ** (2.0 / 3.0) - 1.0)
    fj = f**J
    out = jnp.sum(C[:, 0] * fj) * (1.0 - t) - jnp.sum(C[:, 2] * fj) * (t**2 - t)
    return out - jnp.sum(C[:, 1] * fj) * t * jnp.log(t) + jnp.sum(D * fj) * t


def pressure(v, t_k):
    """Pressure [GPa]."""
    return -jax.grad(free_energy, 0)(v, t_k) * EV_A3_GPA


def entropy(v, t_k):
    """Entropy [eV/K/atom]."""
    return -jax.grad(free_energy, 1)(v, t_k)


def props(v, t_k) -> dict:
    """Density [kg/m3], P, K_T, K_S [GPa], S, c_v, c_p [J/kg/K], alpha [1/K] and gamma."""
    v, t_k = jnp.asarray(v, dtype=jnp.float64), jnp.asarray(t_k, dtype=jnp.float64)
    cv = t_k * jax.grad(entropy, 1)(v, t_k)
    dpdt = jax.grad(pressure, 1)(v, t_k)
    k_t = -v * jax.grad(pressure, 0)(v, t_k)
    alpha = dpdt / k_t
    gamma = v * dpdt / EV_A3_GPA / cv
    per_kg = sc.e / M_FE
    return dict(
        rho=M_FE / (v * 1e-30),
        P=pressure(v, t_k),
        S=entropy(v, t_k) * per_kg,
        cv=cv * per_kg,
        cp=cv * (1 + alpha * gamma * t_k) * per_kg,
        alpha=alpha,
        KT=k_t,
        KS=k_t * (1 + alpha * gamma * t_k),
        gamma=gamma,
    )


_P_JIT = jax.jit(pressure)
_GAMMA_JIT = jax.jit(lambda v, t_k: props(v, t_k)['gamma'])


def volume(p_gpa, t_k, lo=2.0, hi=14.0) -> float:
    """Volume [A^3/atom] at ``p_gpa`` [GPa] and ``t_k`` [K], by bisection on the falling P(V)."""
    if not float(_P_JIT(hi, t_k)) <= p_gpa <= float(_P_JIT(lo, t_k)):
        raise ValueError(
            f'{p_gpa} GPa lies outside the volume bracket {lo} to {hi} A^3 at {t_k} K'
        )
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(_P_JIT(mid, t_k)) > p_gpa else (lo, mid)
    return 0.5 * (lo + hi)


def isentrope(p_start, t_start, p_end, n=2000) -> np.ndarray:
    """Rows (P [GPa], T [K], V [A^3/atom]) at constant entropy from (``p_start``, ``t_start``) to
    ``p_end``, RK4 in ln V on d ln T / d ln V = -gamma; the last row is interpolated to ``p_end``."""
    if not p_end > p_start:  # also refuses NaN
        raise ValueError(f'p_end ({p_end} GPa) must exceed p_start ({p_start} GPa)')
    v, t_k = volume(p_start, t_start), t_start
    rows = [(p_start, t_k, v)]
    h = np.log(0.55) / n

    def slope(lv, lt):
        return -float(_GAMMA_JIT(np.exp(lv), np.exp(lt)))

    for _ in range(n):
        lv, lt = np.log(v), np.log(t_k)
        k1 = slope(lv, lt)
        k2 = slope(lv + h / 2, lt + h / 2 * k1)
        k3 = slope(lv + h / 2, lt + h / 2 * k2)
        k4 = slope(lv + h, lt + h * k3)
        v, t_k = float(np.exp(lv + h)), float(np.exp(lt + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)))
        rows.append((float(_P_JIT(v, t_k)), t_k, v))
        if rows[-1][0] >= p_end:
            break
    a = np.array(rows)
    if not a[-1, 0] >= p_end:  # also a state that turned NaN
        raise ValueError('the volume range does not reach p_end')
    w = (p_end - a[-2, 0]) / (a[-1, 0] - a[-2, 0])
    a[-1] = a[-2] + w * (a[-1] - a[-2])
    return a


# Isentropes from an Earth-like CMB (assumed state) and the liquid CMB states of
# Gonzalez-Cataldo & Militzer (2023), Table I, to their centre pressures
ISENTROPES = {
    'earth': (136.0, 4000.0, 330.0),
    'gc23_2me_liquid': (273.0, 6822.0, 768.0),
    'gc23_5me_liquid': (678.0, 10236.0, 1997.0),
}
# Kraus et al. (2022) p. 3: gamma 1.51(5) along the Hugoniot, 280-320 GPa, 6000-8000 K;
# Li et al. (2022) p. 8: alpha 2.5e-5 at 100 GPa and 0.5e-5 at 1 TPa
STATES = [(p, t) for p in (280.0, 300.0, 320.0) for t in (6000.0, 7000.0, 8000.0)] + [
    (100.0, 4000.0),
    (100.0, 5000.0),
    (1000.0, 11000.0),
]
COLUMNS = ('kind', 'case', 'P_GPa', 'T_K', 'rho', 'gamma', 'KS_GPa', 'alpha', 'cp')


def _row(kind, case, v, t_k):
    q = {k: float(x) for k, x in props(v, t_k).items()}
    return (kind, case, q['P'], t_k, q['rho'], q['gamma'], q['KS'], q['alpha'], q['cp'])


def main(out_dir: Path) -> None:
    """Write the reference rows (12 points per isentrope, the end point included, and the states)."""
    rows = []
    for case, (p0, t0, p1) in ISENTROPES.items():
        a = isentrope(p0, t0, p1)
        for i in sorted(set(np.linspace(0, len(a) - 1, 12).round().astype(int))):
            rows.append(_row('isentrope', case, a[i, 2], a[i, 1]))
    for p, t_k in STATES:
        rows.append(_row('state', f'{p:g}GPa_{t_k:g}K', volume(p, t_k), t_k))
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / 'li2022_liquid_iron.csv'
    with csv.open('w') as fh:
        fh.write(','.join(COLUMNS) + '\n')
        for r in rows:
            fh.write(','.join([r[0], r[1]] + [f'{x:.10g}' for x in r[2:]]) + '\n')
    here = Path(__file__).resolve()
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=here.parent
    ).stdout.strip()
    dirty = subprocess.run(
        ['git', 'status', '--porcelain', '--', here.name],
        capture_output=True,
        text=True,
        cwd=here.parent,
    ).stdout.strip()
    prov = dict(
        source='Li et al. (2022), JGR Planets 127, e2021JE007015, Eqs. 1-4, Table 1',
        doi='https://doi.org/10.1029/2021JE007015',
        script='tools/verification/li2022_liquid_iron.py',
        commit=commit,
        script_has_uncommitted_changes=bool(dirty),
        columns='P GPa, T K, rho kg/m3, KS GPa, alpha 1/K, cp J/kg/K, gamma dimensionless',
        isentropes=ISENTROPES,
        python=sys.version.split()[0],
        jax=jax.__version__,
    )
    (out_dir / 'li2022_liquid_iron_provenance.json').write_text(
        json.dumps(prov, indent=1) + '\n'
    )
    print(f'wrote {len(rows)} rows to {csv}')


if __name__ == '__main__':
    main(Path(__file__).resolve().parents[2] / 'tests' / 'validation' / 'data')
