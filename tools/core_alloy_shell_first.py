"""Where an Earth-like core with 1 wt% S starts to freeze: the Limits of the core alloy liquidus.

usage: PYTHONPATH=src python tools/core_alloy_shell_first.py

Returns and prints the numbers of the Explanations page ``core_alloy_liquidus.md`` (Limits): the
core-mantle boundary temperature T_c at which the centre reaches the liquidus of 1 wt% S, the first
contact of the adiabat with the 40 and 20 GPa fades, the stages of the cooling from 5 K above to
7 K below T_c (the crossings of the adiabat with the liquidus, in steps of 0.01 K, each stage with
the start, end and range of every crossing, highest pressure first), the touch points of the
crossing pairs, the slopes from 259 to 275 GPa, the first contact with the straight line from the
last read node to the 330 GPa anchor in place of the cubic join, and the rise of the liquidus at
the centre when the Fe-S data end at 275 GPa. The core uses the core module defaults, a radius of
3480 km and 136 GPa at the core-mantle boundary, on a grid of 40001 radii.
"""

from __future__ import annotations

import numpy as np

import aragog.core.alloy as al
from aragog.core import build_core_module_budget
from aragog.core.alloy import AlloyLiquidus
from aragog.core.module import _FACTORY_DEFAULTS

COMP = {'S': 0.01}
CORE = {k: _FACTORY_DEFAULTS[k] for k in ('rho_cen', 'length_scale', 'alpha', 'c_p')}
R_CMB_M = 3480e3
P_CMB_PA = 136e9
STEP_K = 0.01
COOLING_K = (-5.0, 7.0)


def profile():
    """Pressure [Pa], radius [m] and the adiabat for 1 K at the core-mantle boundary."""
    b = build_core_module_budget(CORE, r_cmb=R_CMB_M, p_cmb_fallback=P_CMB_PA)
    r = np.linspace(0.0, R_CMB_M, 40001)
    return np.asarray(b.profiles.pressure(r)), r, np.asarray(b.profiles.adiabat(r, 1.0))


def crossings(p, ad1, tm, t_cmb):
    """Pressures [GPa] where the adiabat for t_cmb crosses the liquidus, highest first: the
    linear root between the 2 grid points of each sign change."""
    sh = ad1 * t_cmb - tm
    k = np.nonzero(np.sign(sh[1:]) != np.sign(sh[:-1]))[0]
    root = p[k] - sh[k] * (p[k + 1] - p[k]) / (sh[k + 1] - sh[k])
    return np.sort(root / 1e9)[::-1]


def stages(p, ad1, tm, t_c):
    """Runs of the cooling with a fixed number of crossings, from 5 K above to 7 K below t_c.

    Each stage holds ``below`` (its first and last temperature below t_c [K]), ``n`` and, per
    crossing from the highest pressure, its ``start``, ``end``, ``low`` and ``high`` [GPa].
    """
    below = np.round(np.arange(COOLING_K[0], COOLING_K[1] + STEP_K / 2, STEP_K), 2)
    cs = [crossings(p, ad1, tm, t_c - b) for b in below]
    out, first = [], 0
    for k in range(1, len(below) + 1):
        if k == len(below) or len(cs[k]) != len(cs[first]):
            run = np.array(cs[first:k]).reshape(k - first, len(cs[first]))
            out.append(
                {
                    'below': (float(below[first]), float(below[k - 1])),
                    'n': run.shape[1],
                    'start': run[0],
                    'end': run[-1],
                    'low': run.min(axis=0),
                    'high': run.max(axis=0),
                }
            )
            first = k
    return out


def _fade_40(p, ad1, tm, ratio, t_c):
    """Stages, touch points, crossings at fixed temperatures and slopes of the 40 GPa fade."""
    ext = [
        k
        for k in range(1, len(ratio) - 1)
        if (ratio[k] - ratio[k - 1]) * (ratio[k + 1] - ratio[k]) <= 0
    ]
    g = np.asarray(AlloyLiquidus(COMP).gradient(p)) * 1e9
    dad = np.gradient(ad1, p) * 1e9 * (t_c - 5.0)
    near = (p >= 259e9) & (p <= 275e9)
    return {
        'stages': stages(p, ad1, tm, t_c),
        'touch': [(float(p[k]) / 1e9, float(t_c - ratio[k])) for k in ext],
        'at': {b: crossings(p, ad1, tm, t_c - b) for b in (0.3, 5.0, 5.94, 5.96, 7.0)},
        'slopes': (g[near].min(), g[near].max(), dad[near].min(), dad[near].max()),
    }


def _cut_s_rise(p_centre):
    """Rise [K] of the liquidus of 1 and 2 wt% S at p_centre [Pa] with the Fe-S data cut at 275 GPa."""
    w = (0.01, 0.02)
    anchor = float(al._data()['composition']['S'][-1, 1])
    base = [float(AlloyLiquidus({'S': x}).t_melt(p_centre)) for x in w]
    real = al._table
    al._table = lambda name: real(name)[:-1] if name == 'fe_s_composition' else real(name)
    al._data.cache_clear()
    try:
        end = float(al._data()['range']['S'][1])
        cut = [float(AlloyLiquidus({'S': x}).t_melt(p_centre)) for x in w]
    finally:
        al._table = real
        al._data.cache_clear()
    return {'end': end, 'anchor': anchor, 'w': w, 'rise': [c - b for c, b in zip(cut, base)]}


def numbers():
    """The numbers of the Limits example, in GPa, km, K, K/GPa, kg/m^3, 1/K and J/kg/K."""
    p, r, ad1 = profile()
    out = {
        'core': dict(CORE, r_cmb_km=R_CMB_M / 1e3, p_cmb_gpa=P_CMB_PA / 1e9),
        'p_centre': p[0] / 1e9,
        'table_end': float(al._data()['range']['S'][1]),
        'step_k': STEP_K,
        'w_s': COMP['S'],
    }
    fade = al.HOMOLOGOUS_FADE_GPA
    out['fade_window'] = (out['table_end'], out['table_end'] + fade)
    try:
        for width in (fade, 20.0):
            al.HOMOLOGOUS_FADE_GPA = width
            tm = np.asarray(AlloyLiquidus(COMP).t_melt(p))
            ratio = tm / ad1
            t_c, i = ratio[0], int(np.argmax(ratio))
            key = 'fade40' if width == fade else 'fade20'
            out[key] = {
                'width': width,
                't_c': t_c,
                'p_first': p[i] / 1e9,
                'r_first': r[i] / 1e3,
                'hotter': ratio[i] - t_c,
                'k324': ratio[int(np.argmin(np.abs(p - 324e9)))] - t_c,
            }
            if width == fade:
                band = (p >= 259e9) & (p <= p[0])
                out[key]['above'] = np.max(ad1[band] * ratio[i] - tm[band])
                out[key].update(_fade_40(p, ad1, tm, ratio, t_c))
    finally:
        al.HOMOLOGOUS_FADE_GPA = fade
    data = al._data()
    try:
        for el in ('S', 'C'):
            x, y, d = data['joins'][el]
            data['joins'][el] = (x, y, np.array([d[1], d[1]]))
        i = int(np.argmax(np.asarray(AlloyLiquidus(COMP).t_melt(p)) / ad1))
        out['line'] = {'p_first': p[i] / 1e9, 'r_first': r[i] / 1e3}
    finally:
        al._data.cache_clear()
    out['cut_s'] = _cut_s_rise(p[0])
    return out


def flat(value, key=''):
    """(key, value) lines of a nested result, numbers to 6 significant digits."""
    if isinstance(value, dict):
        return [line for k, v in value.items() for line in flat(v, f'{key}.{k}'.lstrip('.'))]
    if isinstance(value, (list, tuple)) and value and isinstance(value[0], (dict, list, tuple)):
        return [line for k, v in enumerate(value) for line in flat(v, f'{key}.{k}')]
    return [(key, [float(f'{x:.6g}') for x in np.ravel(np.asarray(value, dtype=float))])]


def main():
    for key, value in flat(numbers()):
        print(f'{key}: {value}')


if __name__ == '__main__':
    main()
