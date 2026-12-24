"""Build ``tests/reference/separation_columns.npz``: 2 stored interior columns of coupled PROTEUS
runs and the P-S tables that they read, for the tests of the separation flux.

The columns are interior snapshots of 1 Earth mass, 79 cells, with the mixing heat flux off
(``pulse``, 335,563 yr) and on (``slab``, 84,503 yr). Each has the basic radii [m], the cell
entropies [J/kg/K], the structure profile (radius [m], pressure [Pa], density [kg/m^3], gravity
[m/s^2], temperature [K]), the CMB entropy gradient [J/kg/K/m], the heat loss of the surface
[W/m^2], the core density [kg/m^3], the core heat capacity [J/kg/K] and the equilibrium
temperature [K]. The tidal heat production of the runs, 3.4e-11 W/kg, is left out: it is about
0.1 % of the surface loss or less.

``pulse_face_state`` holds the time [yr] and the top-cell entropy [J/kg/K] of a replay of the
coupled step that starts from ``pulse``, with aragog c04589f7, which takes the separation flux at
1 melt fraction per face; the replay ends within 1e-7 J/kg/K of the stored end state of the run.

The tables are the PALEOS-2phase MgSiO3 P-S tables, every second pressure up to 140 GPa and the
entropies from the solidus and the liquidus to the hottest cell, in single precision. The nodes
that stay hold the values of the full tables.

Usage: ``python tests/reference/build_separation_columns.py <P-S dir> <out npz>
<replay npz> <pulse case> <pulse tag> <slab case> <slab tag>``, where a case directory holds
``runtime_helpfile.csv`` and ``<tag>_int.nc`` with the ``*_zalmoxis.dat`` of its mesh, and the
replay file the times ``t`` [yr] and the entropies ``S`` of the upper cells.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from aragog.eos.entropy import EntropyEOS

THIN = 2
P_MAX, S_MAX = 140e9, 4800.0  # Pa, J/kg/K


def tables(eos_dir: str) -> dict[str, np.ndarray]:
    """Cut tables of ``eos_dir``: ``P``, ``S_<phase>``, the 2 phase boundaries and the values."""
    eos = EntropyEOS(eos_dir)
    P = eos._tables['temperature_melt']['P']
    P = P[: np.searchsorted(P, P_MAX) + 2 * THIN + 1 : THIN]
    out = {'P': P, 'solidus': eos.solidus_entropy(P), 'liquidus': eos.liquidus_entropy(P)}
    ranges = {
        'solid': (out['solidus'].min(), out['solidus'].max()),
        'melt': (out['liquidus'].min(), S_MAX),
    }
    for name, table in eos._tables.items():
        quantity, phase = name.rsplit('_', 1)
        if quantity == 'thermal_exp':
            continue
        lo, hi = np.searchsorted(table['S'], ranges[phase]) + (-3, 3)
        lo = max(lo, 0)
        np.testing.assert_array_equal(table['P'][: THIN * P.size : THIN], P)
        out[f'S_{phase}'] = table['S'][lo:hi]
        out[name] = table['values'][: THIN * P.size : THIN, lo:hi].astype('f4')
    return out


def column(case: str, tag: str) -> dict[str, np.ndarray]:
    """Snapshot ``tag`` of the run in ``case`` with its structure profile and its boundary values."""
    import netCDF4

    with netCDF4.Dataset(Path(case) / f'{tag}_int.nc') as f:
        f.set_auto_mask(False)
        time = float(f['time'][...])
        radii = np.asarray(f['radius_b'][:], dtype=float) * 1e3
        entropy = np.asarray(f['entropy_s'][:], dtype=float)
        gradient = float(f['dSdr_cmb_state'][...])
    with open(Path(case) / 'runtime_helpfile.csv') as f:
        row = min(csv.DictReader(f, delimiter='\t'), key=lambda r: abs(float(r['Time']) - time))
    assert abs(float(row['Time']) - time) < 1e-3
    fits = [
        z
        for z in map(np.loadtxt, sorted(Path(case).glob('*_zalmoxis.dat')))
        if abs(z[[0, -1], 0] - radii[[0, -1]]).max() < 1e-4
    ]
    assert fits and all(np.array_equal(z, fits[0]) for z in fits)
    names = ('F_atm', 'core_density', 'core_heatcap', 'T_eqm')
    scalars = [gradient, *(float(row[k]) for k in names)]
    return {'radii': radii, 'S': entropy, 'structure': fits[0], 'scalars': np.array(scalars)}


def main(eos_dir: str, out: str, replay: str, *cases: str) -> None:
    """Write the tables and the 2 columns to ``out``."""
    store = tables(eos_dir)
    history = np.load(replay)
    store['pulse_face_state'] = np.array([history['t'] - history['t'][0], history['S'][:, -1]])
    for name, case, tag in zip(('pulse', 'slab'), cases[::2], cases[1::2], strict=True):
        store.update({f'{name}_{key}': value for key, value in column(case, tag).items()})
    np.savez_compressed(out, **store)
    print(out, Path(out).stat().st_size, 'bytes')


if __name__ == '__main__':
    main(*sys.argv[1:])
