"""Build ``tests/validation/data/mantle_structures.npz``: the mantle profiles of two coupled
PROTEUS runs with the entropy that the mantle had in them, and the entropy tables of the runs.

The runs couple aragog to Zalmoxis with the ``PALEOS-2phase:MgSiO3`` mantle: ``wet`` is GJ 9827 d
with water dissolved in its magma ocean, ``dry`` is 1 Earth mass without water in the mantle. Per
state the file holds the 5 columns of the structure file (radius [m], pressure [Pa], density
[kg/m^3], gravity [m/s^2], temperature [K]) of the last structure update, and the pressure [Pa]
and entropy [J/kg/K] of the cells. The tables are the pressure-entropy tables of the wet run on
every ``STEP``-th entropy and a coarser pressure grid; the dry run uses the same equation of state.

Usage: ``python tests/reference/build_mantle_structures.py <wet run> <dry run> <table folder>``,
where a run folder holds ``data/<time>_int.nc`` and ``data/<time>_zalmoxis.dat``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import netCDF4
import numpy as np
from scipy.interpolate import RectBivariateSpline

OUT = Path(__file__).resolve().parents[1] / 'validation' / 'data'
# time stamps of the snapshots, each the first row on a new structure
STATES = {
    'wet': ('7794p186', '50655p615', '152564p914', '720609p714', '3027694p514'),
    'dry': ('3382p383', '14261p185', '33780p515'),
}
# unit of the values in each table file, and of the pressure and entropy columns
TABLES = {
    'temperature': 1.0e3,
    'density': 1.0e3,
    'heat_capacity': 1.0e3,
    'thermal_exp': 1.0e-5,
    'adiabat_temp_grad': 1.0e-9,
}
SCALE_P, SCALE_S = 1.0e9, 4824266.84604467
P_TOP, N_P, STEP = 460.0e9, 91, 5  # the wet core-mantle boundary is below 430 GPa


def _digits(x, n):
    """``x`` rounded to ``n`` significant digits."""
    x = np.asarray(x, dtype=float)
    power = np.floor(np.log10(np.abs(np.where(x == 0.0, 1.0, x))))
    return np.round(x / 10.0**power, n - 1) * 10.0**power


def _profile(run, stamp):
    """The structure columns whose end radii are the mesh ends of the snapshot, and its cells."""
    with netCDF4.Dataset(run / 'data' / f'{stamp}_int.nc') as d:
        P, S = (np.array(d[k][:], dtype=float) for k in ('pres_s', 'entropy_s'))
        ends = np.array(d['radius_b'][:], dtype=float)[[0, -1]] * 1.0e3
    for path in sorted((run / 'data').glob('*_zalmoxis.dat')):
        a = np.loadtxt(path)
        a = a[np.argsort(a[:, 0])]
        if np.all(np.abs(a[[0, -1], 0] - ends) < 2.0):
            return a, np.stack([P * 1.0e9, S], axis=1), path
    raise SystemExit(f'{run}: no structure file for the mesh of {stamp}')


def main():
    """Write the npz and its provenance."""
    wet, dry, tables = map(Path, sys.argv[1:4])
    out, sums = {}, {}
    for name, run in (('wet', wet), ('dry', dry)):
        for i, stamp in enumerate(STATES[name]):
            columns, cells, path = _profile(run, stamp)
            out[f'{name}{i}_structure'] = _digits(columns, 9)
            out[f'{name}{i}_cells'] = _digits(cells, 7)
            sums[f'{name}/{path.name}'] = hashlib.sha256(path.read_bytes()).hexdigest()
    for phase in ('solid', 'melt'):
        for table, unit in TABLES.items():
            path = tables / f'{table}_{phase}.dat.cache.npz'
            a = np.load(path)['data']
            P, S = np.unique(a[:, 0]) * SCALE_P, np.unique(a[:, 1]) * SCALE_S
            values = unit * a[:, 2].reshape(S.size, P.size).T
            grid = np.linspace(P[0], P_TOP, N_P)
            out['P'], out[f'S_{phase}'] = grid, S[::STEP]
            coarse = RectBivariateSpline(P, S, values, kx=1, ky=1)(grid, S[::STEP])
            out[f'{table}_{phase}'] = _digits(coarse, 6).astype(np.float32)
            sums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ('solidus', 'liquidus'):
        path = tables / f'{name}_P-S.dat'
        a = np.loadtxt(path)
        out[name] = _digits(np.interp(out['P'], a[:, 0] * SCALE_P, a[:, 1] * SCALE_S), 8)
        sums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(OUT / 'mantle_structures.npz', **out)
    record = {
        'runs': {
            'wet': 'PROTEUS with aragog 26.12.18, GJ 9827 d, 6325 ppmw H',
            'dry': 'PROTEUS, 1 Earth mass, no water in the mantle',
        },
        'eos': 'PALEOS-2phase:MgSiO3 (Zalmoxis pressure-entropy tables)',
        'states': STATES,
        'units': 'm, Pa, kg/m^3, m/s^2, K, J/kg/K',
        'builder': 'tests/reference/build_mantle_structures.py',
        'sha256': sums,
    }
    lines = [f'{json.dumps(k)}: {json.dumps(v)}' for k, v in record.items()]
    (OUT / 'mantle_structures_provenance.json').write_text('{\n' + ',\n'.join(lines) + '\n}\n')


if __name__ == '__main__':
    main()
