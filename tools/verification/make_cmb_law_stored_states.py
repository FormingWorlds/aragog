"""Inputs of the CMB flux at the stored states of a coupled PROTEUS run, for the law by phase.

Each snapshot ``data/<t>_int.nc`` of the run is rebuilt through PROTEUS
``AragogRunner.setup_solver`` on the structure it ran on: the helpfile row whose ``R_core``
is the stored CMB radius (to 1 m), that row's Zalmoxis file, and ``T_surf`` of the row before
``t`` (the row and the Zalmoxis file of time ``t`` hold the state of the next step). The CMB
flux of the bottom cell is then evaluated under ``ra_crit_cmb = 'phase'``, and the keyword
arguments that the solver passes to ``aragog.core.cmb_boundary_layer_flux`` are written with
the melt fraction ``phi_b`` and the melt coordinate ``g`` of the bottom cell at the CMB
pressure, the solver's weight and flux, and the flux stored in the snapshot. The provenance
file next to the CSV names the PROTEUS commit and Aragog version of the run, and the commits
that rebuilt the states.

Usage: python make_cmb_law_stored_states.py <run_dir> <out.csv> [<run label>]
(needs PROTEUS and the run's own EOS tables in ``<run_dir>/data/spider_eos``).
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

import netCDF4
import numpy as np
import pandas as pd

import aragog
import aragog.core

ARGS = (
    't_core',
    't_mantle',
    'conductivity',
    'density',
    'heat_capacity',
    'expansivity',
    'viscosity',
    'gravity',
    'dr_half',
    'shell_thickness',
    'shell_contrast',
    'interior_viscosity',
)


def _time(path):
    return float(os.path.basename(path).split('_')[0].replace('p', '.'))


def _first(values):
    return float(np.asarray(values).flat[0])


def _states(cfg, hf, meshes, data, run, seen):
    """Rebuild each snapshot with a CMB flux; return its rows, the last phase evaluator and mixing."""
    from proteus.interior_energetics.aragog import AragogRunner
    from proteus.interior_energetics.common import Interior_t

    rows, bl, pm = [], None, None
    for nc in sorted(glob.glob(os.path.join(data, '[0-9]*_int.nc')), key=_time):
        with netCDF4.Dataset(nc) as d:
            r_b = np.asarray(d['radius_b'][:], float)
            f_run = float(np.asarray(d['Ftotal_b'][:], float)[np.argmin(r_b)])
            order = np.argsort(np.asarray(d['radius_s'][:], float))
            S = np.asarray(d['entropy_s'][:], float)[order]
            t_core = float(d['T_core_state'][()])
        if f_run == 0.0:
            continue  # the initial snapshot, before any flux
        dr = np.abs(hf['R_core'].to_numpy() - r_b.min() * 1e3)
        if dr.min() > 1.0:
            raise SystemExit(
                f'{nc}: no helpfile row has the stored CMB radius (off {dr.min()} m)'
            )
        row = hf.iloc[int(np.flatnonzero(dr == dr.min())[0])].to_dict()
        mesh = min(meshes, key=lambda f: abs(_time(f) - row['Time']))
        now = int(np.argmin(np.abs(hf['Time'] - _time(nc))))
        if now < 1:
            raise SystemExit(f'{nc}: the step has no helpfile row before it')
        seen.clear()
        row['Time'], row['T_surf'] = (
            float(hf['Time'].iloc[now]),
            float(hf['T_surf'].iloc[now - 1]),
        )
        io = Interior_t(
            cfg.interior_energetics.num_levels, eos_dir=os.path.join(data, 'spider_eos')
        )
        io._spider_eos_dir = os.path.join(data, 'spider_eos')
        AragogRunner.setup_solver(cfg, row, io, run, mesh_file=mesh)
        solver = io.aragog_solver
        solver.initialize()
        solver._core_module_ra_crit_cmb = 'phase'
        f_new = solver._core_module_cmb_flux(t_core, S[0], S[-1])
        pm = solver.parameters.phase_mixed
        eos, p_cmb, bl = solver.entropy_eos, float(solver._P_basic_flat[0]), solver._bl_phase
        s_sol, s_liq = _first(eos.solidus_entropy(p_cmb)), _first(eos.liquidus_entropy(p_cmb))
        rows.append(
            dict(
                t=_time(nc),
                phi_b=_first(bl.melt_fraction()),
                g=(S[0] - s_sol) / max(s_liq - s_sol, 1e-10),
                **{k: float(seen[k]) for k in ARGS},
                s_new_solver=float(seen['liquid_weight']),
                f_new_solver=f_new,
                f_run=f_run,
            )
        )
        print(
            f'{rows[-1]["t"]:12.3f} phi_b {rows[-1]["phi_b"]:.4f} F/F_run(old) '
            f'{f_new / f_run:.6f}',
            flush=True,
        )
    return rows, bl, pm


def main(run, out, label=None):
    from proteus.config import read_config_object

    data = os.path.join(run, 'data')
    cfg = read_config_object(os.path.join(run, 'init_coupler.toml'))
    object.__setattr__(cfg.params, 'resume', True)  # the frozen core profile of each snapshot
    hf = pd.read_csv(os.path.join(run, 'runtime_helpfile.csv'), sep='\t')
    meshes = glob.glob(os.path.join(data, '[0-9]*_zalmoxis.dat'))
    if not meshes:
        raise SystemExit(f'no Zalmoxis structure files in {data}')
    seen = {}
    flux = aragog.core.cmb_boundary_layer_flux

    def record(t_core, t_mantle, **kw):
        seen.update(t_core=t_core, t_mantle=t_mantle, **kw)
        return flux(t_core, t_mantle, **kw)

    aragog.core.cmb_boundary_layer_flux = record
    try:
        rows, bl, pm = _states(cfg, hf, meshes, data, run, seen)
    finally:
        aragog.core.cmb_boundary_layer_flux = flux
    if not rows:
        raise SystemExit(f'no snapshot with a CMB flux in {data}')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows({k: f'{v:.17g}' for k, v in r.items()} for r in rows)

    def sha(path):
        return hashlib.sha256(open(path, 'rb').read()).hexdigest()

    def git(path, *args):
        return subprocess.run(['git', '-C', path, *args], capture_output=True, text=True).stdout

    def head(path):
        dirty = git(path, 'status', '--porcelain', '--', '.').strip()
        return git(path, 'rev-parse', 'HEAD').strip() + ('-dirty' if dirty else '')

    log = open(os.path.join(run, 'proteus_00.log')).read()

    import proteus

    prov = dict(
        script='tools/verification/make_cmb_law_stored_states.py',
        run=label or os.path.basename(os.path.normpath(run)),
        states=len(rows),
        proteus_run=re.search(r'PROTEUS git hash\s+(\S+)', log).group(1),
        aragog_run_version=re.search(r'aragog version\s+(\S+)', log).group(1),
        aragog_tool=head(os.path.dirname(aragog.__file__)),
        proteus_tool=head(os.path.dirname(proteus.__file__)),
        rheological_transition_melt_fraction=float(pm.rheological_transition_melt_fraction),
        rheological_transition_width=float(pm.rheological_transition_width),
        matprop_smooth_width=float(pm.matprop_smooth_width),
        visc_single_threshold=float(bl._rheology.visc_single_threshold),
        sha256_config=sha(os.path.join(run, 'init_coupler.toml')),
        sha256_helpfile=sha(os.path.join(run, 'runtime_helpfile.csv')),
    )
    with open(out.replace('.csv', '_provenance.json'), 'w') as fh:
        fh.write(
            '{\n'
            + ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in prov.items())
            + '\n}\n'
        )


if __name__ == '__main__':
    main(*sys.argv[1:4])
