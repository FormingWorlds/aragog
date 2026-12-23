"""Lid runs of the permanent lid of the mush base on the extended PALEOS table.

Writes ``surface_lid_permanent.npz`` for ``tests/test_surface_lid_permanent.py``. The table is
the one named by ``ARAGOG_LOWT_EOS_DIR``. Each case takes 2 to 30 min on one core.

``ARAGOG_LOWT_EOS_DIR=<table> PYTHONPATH=src:. python <this file> [<case> ...]`` runs the
named cases, or all of them, and keeps the stored values of the others.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from tests.reference.surface_lid_v2_column import melt_start, permanent_lid_column, shell  # noqa: E402
from tests.test_surface_lid_permanent import lowt_eos, resolved_crust  # noqa: E402

OUT = Path(__file__).with_name('surface_lid_permanent.npz')
DEEP_TIMES_YR = np.geomspace(1.0e4, 5.0e7, 60)
REMELT_YR = 6000.0  # the crust of the 20-node shell fills the growth stop
REMELT_TIMES_YR = REMELT_YR + np.geomspace(1.0, 12000.0, 50)


def molten_shell(n_nodes: int, eos) -> dict:
    """The molten shell at the times of the resolved mesh."""
    return permanent_lid_column(n_nodes, resolved_crust()[0], eos)


def deep_column(n_nodes: int, eos) -> dict:
    """The conduction-only column of 406 km, 2 % melt at the start."""
    return permanent_lid_column(n_nodes, DEEP_TIMES_YR, eos, deep=True)


def remelted_shell(eos) -> dict:
    """The 20-node shell grown to ``REMELT_YR``, then with 30 % melt in every cell below its lid."""
    grown = permanent_lid_column(20, np.geomspace(1.0, REMELT_YR, 12), eos)
    y = grown['y'].copy()
    y[:-2] = melt_start(shell(20, True, eos, 1.0, mush_base=True), eos, 0.3)
    run = permanent_lid_column(20, REMELT_TIMES_YR, eos, start=(REMELT_YR, y))
    return {**run, 'delta0': y[-2]}


CASES = {
    'shell_20': lambda eos: molten_shell(20, eos),
    'shell_10': lambda eos: molten_shell(10, eos),
    'deep_58km': lambda eos: deep_column(8, eos),
    'deep_10km': lambda eos: deep_column(41, eos),
    'remelt': remelted_shell,
}


def main() -> None:
    """Run the cases of the command line and store them."""
    names = sys.argv[1:] or list(CASES)
    stored = dict(np.load(OUT)) if OUT.exists() else {}
    for name in names:
        run = CASES[name](lowt_eos())
        stored |= {f'{name}_{k}': v for k, v in run.items() if k != 'y'}
        np.savez_compressed(OUT, **stored)
        rest = run['state'][-1] / run['lost'][-1] - 1.0
        print(name, 'largest lid', np.max(run['delta']), 'residual', rest)


if __name__ == '__main__':
    main()
