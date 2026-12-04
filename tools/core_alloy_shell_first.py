"""Where an Earth-like core with 1 wt% S starts to freeze: the Limits of the core alloy liquidus.

usage: PYTHONPATH=src python tools/core_alloy_shell_first.py

Prints the numbers of the Explanations page ``core_alloy_liquidus.md`` (Limits, the bullet on the
liquidus of 1 wt% S and the adiabat): the core-mantle boundary temperature T_c at which the centre
reaches the liquidus, the depth and margin of the first contact of the adiabat with the 40 and 20
GPa fades, the 2 windows below T_c with 3 crossings (ends from the touch points and from a scan in
steps of 0.01 K, and the pressure range of each crossing), the touch points of the crossing pairs,
the slopes from 259 to 275 GPa and the first contact with the straight line from the last read
node to the 330 GPa anchor in place of the cubic join. The core uses the core module defaults
(central density 12500 kg/m^3, length scale 7272 km, thermal expansivity 1.35e-5 1/K, heat
capacity 840 J/kg/K), a radius of 3480 km and 136 GPa at the core-mantle boundary, on a grid of
40001 radii.
"""

from __future__ import annotations

import numpy as np

import aragog.core.alloy as al
from aragog.core import build_core_module_budget
from aragog.core.alloy import AlloyLiquidus
from aragog.core.module import _FACTORY_DEFAULTS

COMP = {'S': 0.01}
CORE = {k: _FACTORY_DEFAULTS[k] for k in ('rho_cen', 'length_scale', 'alpha', 'c_p')}


def profile():
    """Pressure [Pa], radius [m] and the adiabat for 1 K at the core-mantle boundary."""
    b = build_core_module_budget(CORE, r_cmb=3480e3, p_cmb_fallback=136e9)
    r = np.linspace(0.0, 3480e3, 40001)
    return np.asarray(b.profiles.pressure(r)), r, np.asarray(b.profiles.adiabat(r, 1.0))


def crossings(p, ad1, tm, t_cmb):
    """Pressures [GPa] where the adiabat for t_cmb crosses the liquidus."""
    sh = ad1 * t_cmb - tm
    return p[np.nonzero(np.sign(sh[1:]) != np.sign(sh[:-1]))[0]] / 1e9


def _windows(p, ad1, tm, t_c, ratio):
    """Touch points, 3-crossing windows and the crossing pressures inside them."""
    out = {}
    ext = [
        k
        for k in range(1, len(ratio) - 1)
        if (ratio[k] - ratio[k - 1]) * (ratio[k + 1] - ratio[k]) <= 0
    ]
    out['touch'] = [(float(p[k]) / 1e9, float(t_c - ratio[k])) for k in ext]
    three = [b for b in np.arange(0.0, 7.0, 0.01) if len(crossings(p, ad1, tm, t_c - b)) == 3]
    runs = np.split(np.array(three), np.nonzero(np.diff(three) > 0.015)[0] + 1)
    out['scan'] = [(float(run[0]), float(run[-1])) for run in runs]
    out['ranges'] = []
    for lo, hi in out['scan']:
        cs = np.array([crossings(p, ad1, tm, t_c - b) for b in np.arange(lo, hi + 1e-9, 0.002)])
        out['ranges'].append([(float(c.min()), float(c.max())) for c in cs.T])
    out['at'] = {b: crossings(p, ad1, tm, t_c - b) for b in (0.3, 5.0, 5.94, 5.96)}
    g = np.asarray(AlloyLiquidus(COMP).gradient(p)) * 1e9
    dad = np.gradient(ad1, p) * 1e9 * (t_c - 5.0)
    near = (p >= 259e9) & (p <= 275e9)
    out['slopes'] = (g[near].min(), g[near].max(), dad[near].min(), dad[near].max())
    return out


def numbers():
    """The numbers of the Limits example, in GPa, km, K and K/GPa."""
    p, r, ad1 = profile()
    out = {'length_scale_km': CORE['length_scale'] / 1e3, 'p_centre': p[0] / 1e9}
    fade = al.HOMOLOGOUS_FADE_GPA
    try:
        for width in (40.0, 20.0):
            al.HOMOLOGOUS_FADE_GPA = width
            tm = np.asarray(AlloyLiquidus(COMP).t_melt(p))
            ratio = tm / ad1
            t_c, i = ratio[0], int(np.argmax(ratio))
            key = f'fade{width:g}'
            out[key] = {'t_c': t_c, 'p_first': p[i] / 1e9, 'r_first': r[i] / 1e3}
            out[key]['k324'] = ratio[int(np.argmin(np.abs(p - 324e9)))] - t_c
            if width == 40.0:
                out[key]['hotter'] = ratio[i] - t_c
                band = (p >= 259e9) & (p <= p[0])
                out[key]['above'] = np.max(ad1[band] * ratio[i] - tm[band])
                out[key].update(_windows(p, ad1, tm, t_c, ratio))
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
    return out


def main():
    n = numbers()
    f40, f20 = n['fade40'], n['fade20']
    print(
        f'length scale {n["length_scale_km"]:.0f} km; centre pressure {n["p_centre"]:.1f} GPa'
    )
    print(
        f'fade 40 GPa: T_c {f40["t_c"]:.1f} K; first contact {f40["p_first"]:.1f} GPa, '
        f'r {f40["r_first"]:.0f} km, {f40["hotter"]:+.2f} K against T_c; '
        f'adiabat up to {f40["above"]:.1f} K above the liquidus over 259 GPa to the centre'
    )
    for (lo, hi), rng in zip(f40['scan'], f40['ranges']):
        print(
            f'  3 crossings (0.01 K steps) from {lo:.2f} to {hi:.2f} K below T_c, at',
            ', '.join(f'{a:.1f} to {b:.1f}' for a, b in rng),
            'GPa',
        )
    for b, c in f40['at'].items():
        print(f'  {b} K below T_c: crossings at', np.round(c, 1), 'GPa')
    print('  touch points', [(round(a, 1), round(b, 2)) for a, b in f40['touch']], '(GPa, K)')
    print(
        '  259 to 275 GPa: liquidus {:.2f} to {:.2f} K/GPa, adiabat {:.2f} to {:.2f} K/GPa'.format(
            *f40['slopes']
        )
    )
    print(
        f'fade 20 GPa: first contact {f20["p_first"]:.1f} GPa (centre {n["p_centre"]:.1f}), '
        f'r {f20["r_first"]:.0f} km; at 324 GPa {f20["k324"]:+.2f} K against its T_c'
    )
    line = n['line']
    print(f'straight line: first contact {line["p_first"]:.1f} GPa, r {line["r_first"]:.0f} km')


if __name__ == '__main__':
    main()
