"""Build ``tests/validation/data/paleos_mush_cut.npz`` from a folder of PALEOS P-S tables.

Usage: ``python tests/reference/build_paleos_mush_cut.py <eos_dir>`` with the ``data/spider_eos``
folder of a PROTEUS run. The cut keeps every 4th pressure from 4 to 145 GPa and every 2nd entropy
from 2300 to 5200 J/kg/K, in SI units, which covers a partly molten Earth-size mantle below 5 GPa.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).parents[1] / 'validation' / 'data' / 'paleos_mush_cut.npz'
PRESSURES, ENTROPIES = (4.0e9, 1.45e11), (2300.0, 5200.0)  # Pa, J/kg/K
QUANTITIES = ('temperature', 'density', 'heat_capacity', 'adiabat_temp_grad')


def read(path: Path) -> tuple[list[int], np.ndarray]:
    """Return the grid sizes of a SPIDER-format table and its columns in SI units."""
    with path.open() as f:
        head = [next(f).lstrip('#').split() for _ in range(5)]
    sizes, scales = [int(n) for n in head[0][1:]], [float(x) for x in head[4]]
    return sizes, np.loadtxt(path) * scales


def kept(x: np.ndarray, limits: tuple[float, float], step: int) -> np.ndarray:
    """Return the indices of every ``step``-th value of ``x`` inside ``limits``."""
    return np.flatnonzero((x >= limits[0]) & (x <= limits[1]))[::step]


def main(eos_dir: Path) -> None:
    """Write the cut of the 8 property tables and the 2 phase boundaries of ``eos_dir``."""
    out = {}
    for name in ('solidus_P-S', 'liquidus_P-S'):
        _, d = read(eos_dir / f'{name}.dat')
        out[name] = d[kept(d[:, 0], PRESSURES, 4)].T
    for phase in ('solid', 'melt'):
        for quantity in QUANTITIES:
            (n_p, n_s), d = read(eos_dir / f'{quantity}_{phase}.dat')
            p, s, v = d[:n_p, 0], d[::n_p, 1], d[:, 2].reshape(n_s, n_p)
            i, j = kept(p, PRESSURES, 4), kept(s, ENTROPIES, 2)
            out[f'P_{phase}'], out[f'S_{phase}'] = p[i], s[j]
            out[f'{quantity}_{phase}'] = v[np.ix_(j, i)].T.astype(np.float32)
    np.savez_compressed(OUT, **out)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
