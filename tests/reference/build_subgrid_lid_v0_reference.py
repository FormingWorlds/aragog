"""Build the stored results for the sub-grid lid comparison.

Run this script from the repository root with the source at BASE_COMMIT first
on PYTHONPATH. Then run it once per flag in MODE_COMMITS, with the corresponding
source first on PYTHONPATH. Each flag writes one core mode and its source commit.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import aragog
from tests.reference.subgrid_lid_v0_probe import CASES, MODES, case_name, mode_probe, probe

BASE_COMMIT = '65e0d18ef13606515da9fa6ecba917e0620208d1'
CORE_MODULE_COMMIT = '03962559665104b50d7893c1a2c1cefec38d43aa'
MODE_COMMITS = {
    '--energy-balance': ('energy_balance', '146164a34ab56d4b24f84e77dd6f89d1419da994'),
    '--core-module': ('core_module', CORE_MODULE_COMMIT),
}
OUT = Path(__file__).resolve().parent / 'subgrid_lid_v0_reference.npz'

if __name__ == '__main__':
    src = Path(aragog.__file__).resolve().parent.parent
    head = subprocess.run(
        ['git', '-C', str(src), 'rev-parse', 'HEAD'], capture_output=True, text=True
    )
    eos_dir = os.environ['ARAGOG_TEST_EOS_DIR']
    flags = [f for f in MODE_COMMITS if f in sys.argv[1:]]
    assert len(flags) <= 1, f'one mode flag at a time, not {flags}'
    flag = flags[0] if flags else None
    if flag:
        mode, commit = MODE_COMMITS[flag]
        assert head.stdout.strip() == commit, f'aragog from {src} is at {head.stdout}'
        with np.load(OUT) as old:
            arrays = {k: old[k] for k in old.files if not k.startswith(f'mode_{mode}/')}
        for key, value in mode_probe(mode, eos_dir).items():
            arrays[f'mode_{mode}/{key}'] = value
        arrays[f'mode_{mode}/commit'] = np.array(commit)
        np.savez_compressed(OUT, **arrays)
        print(OUT, len(arrays), 'arrays')
        sys.exit(0)
    assert head.stdout.strip() == BASE_COMMIT, f'aragog from {src} is at {head.stdout.strip()}'
    arrays = {}
    for rheology, jax in CASES:
        for key, value in probe(rheology, jax, os.environ['ARAGOG_TEST_EOS_DIR']).items():
            arrays[f'{case_name(rheology, jax)}/{key}'] = value
    for mode in MODES:
        if mode in {name for name, _ in MODE_COMMITS.values()}:
            continue
        for key, value in mode_probe(mode, os.environ['ARAGOG_TEST_EOS_DIR']).items():
            arrays[f'mode_{mode}/{key}'] = value
    np.savez_compressed(OUT, base_commit=np.array(BASE_COMMIT), **arrays)
    print(OUT, len(arrays), 'arrays')
