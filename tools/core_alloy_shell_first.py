"""Where an Earth-like core with 1 wt% S starts to freeze, for the Limits of the core alloy liquidus.

usage: PYTHONPATH=src python tools/core_alloy_shell_first.py

Prints the numbers of the Explanations page ``core_alloy_liquidus.md`` (Limits, the bullet on the
liquidus of 1 wt% S and the adiabat): the core-mantle boundary temperature T_c at which the centre
reaches the liquidus, the depth and margin of the first contact of the adiabat with the 40 and 20
GPa fades, the windows below T_c with 3 crossings, the touch points of the crossing pairs, the
slopes near 268 GPa and the first contact with the straight line from the last read node to the
330 GPa anchor in place of the cubic join. The core uses the core module defaults (central
density 12500 kg/m^3, length scale 7272 km, thermal expansivity 1.35e-5 1/K, heat capacity 840
J/kg/K), a radius of 3480 km and 136 GPa at the core-mantle boundary, on a grid of 40001 radii.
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


def _fade_40(p, ad1, tm, ratio, t_c, i):
    """Print the crossing windows, touch points and slopes of the 40 GPa fade."""
    band = (p >= 259e9) & (p <= p[0])
    print(
        f'  at first contact the adiabat lies up to {np.max(ad1[band] * ratio[i] - tm[band]):.1f} K '
        f'above the liquidus over 259 to {p[0] / 1e9:.0f} GPa'
    )
    three = [
        round(b, 2)
        for b in np.arange(0.0, 7.0, 0.01)
        if len(crossings(p, ad1, tm, t_c - b)) == 3
    ]
    runs = np.split(np.array(three), np.nonzero(np.diff(three) > 0.015)[0] + 1)
    print(
        '  3 crossings (0.01 K steps) from',
        ', '.join(f'{run[0]:.2f} to {run[-1]:.2f} K' for run in runs),
        'below T_c',
    )
    for b in (0.3, 5.0, 5.94, 5.96):
        print(
            f'  {b} K below T_c: crossings at',
            np.round(crossings(p, ad1, tm, t_c - b), 1),
            'GPa',
        )
    ext = [
        k
        for k in range(1, len(ratio) - 1)
        if (ratio[k] - ratio[k - 1]) * (ratio[k + 1] - ratio[k]) <= 0
    ]
    print(
        '  touch points',
        [(round(float(p[k]) / 1e9, 1), round(float(t_c - ratio[k]), 2)) for k in ext],
        '(GPa, K below T_c)',
    )
    g = np.asarray(AlloyLiquidus(COMP).gradient(p)) * 1e9
    dad = np.gradient(ad1, p) * 1e9 * (t_c - 5.0)
    near = (p >= 259e9) & (p <= 275e9)
    print(
        f'  259 to 275 GPa: liquidus {g[near].min():.2f} to {g[near].max():.2f} K/GPa, '
        f'adiabat {dad[near].min():.2f} to {dad[near].max():.2f} K/GPa (5 K below T_c)'
    )


def _fades(p, r, ad1):
    """Print the first contact for the 40 and 20 GPa fades."""
    for fade in (40.0, 20.0):
        al.HOMOLOGOUS_FADE_GPA = fade
        tm = np.asarray(AlloyLiquidus(COMP).t_melt(p))
        ratio = tm / ad1
        t_c, i = ratio[0], int(np.argmax(ratio))
        print(
            f'fade {fade:g} GPa: T_c {t_c:.1f} K; first contact {p[i] / 1e9:.1f} GPa, '
            f'r {r[i] / 1e3:.0f} km, {ratio[i] - t_c:+.2f} K against T_c'
        )
        if fade == 40.0:
            _fade_40(p, ad1, tm, ratio, t_c, i)
        else:
            k = int(np.argmin(np.abs(p - 324e9)))
            print(f'  contact at 324 GPa {ratio[k] - t_c:+.2f} K against T_c')


def main():
    p, r, ad1 = profile()
    print(f'centre pressure {p[0] / 1e9:.1f} GPa')
    fade = al.HOMOLOGOUS_FADE_GPA
    try:
        _fades(p, r, ad1)
    finally:
        al.HOMOLOGOUS_FADE_GPA = fade
    data = al._data()
    try:
        for el in ('S', 'C'):
            x, y, d = data['joins'][el]
            data['joins'][el] = (x, y, np.array([d[1], d[1]]))
        ratio = np.asarray(AlloyLiquidus(COMP).t_melt(p)) / ad1
        i = int(np.argmax(ratio))
        print(
            f'straight line, fade {fade:g} GPa: first contact {p[i] / 1e9:.1f} GPa, '
            f'r {r[i] / 1e3:.0f} km'
        )
    finally:
        al._data.cache_clear()


if __name__ == '__main__':
    main()
