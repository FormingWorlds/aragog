"""Build ``tests/reference/ssc_case_06_onset_law.json``: the steady state of the stagnant-lid
scaling case ``case_06`` with the mixing-length onset law at its default width.

The state comes from ``run_single_steady_case`` of
``tools/verification/generate_ssc_scaling_exponents_benchmarks.py``, the function that made the
``case_06`` snapshot of ``ssc_scaling_exponents_benchmarks.json`` with the hard switch (width 0),
on the case list of that file. The file holds the fields of that snapshot, the width
``mlt_switch_width`` [J/kg/K/m] and the commit that built it. The script refuses to write a solve
that did not end with status 0 or whose largest |dS/dt| exceeds ``MAX_RHS``, and a build from a
source tree with changes to ``src`` or ``tools``.

Usage: ``python tests/reference/build_ssc_case_06_law.py <out json>``
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT  # noqa: E402
from tools.verification._ssc_helpers import write_compact_json  # noqa: E402
from tools.verification.generate_ssc_scaling_exponents_benchmarks import (  # noqa: E402
    build_scaling_case_params,
    run_single_steady_case,
)

REFERENCE = Path(__file__).parent / 'ssc_scaling_exponents_benchmarks.json'
MAX_RHS = 1.0e-9  # J/kg/K/yr, the steady-state bound of the BC 5 test


def commit() -> str:
    """HEAD of the repository, refused when ``src`` or ``tools`` has changes."""
    git = ['git', '-C', str(ROOT)]
    run = dict(capture_output=True, text=True, check=True)
    dirty = subprocess.run([*git, 'status', '--porcelain', '--', 'src', 'tools'], **run).stdout
    sha = subprocess.run([*git, 'rev-parse', 'HEAD'], **run).stdout.strip()
    if dirty or not re.fullmatch('[0-9a-f]{40}', sha):
        raise RuntimeError(f'no clean commit to record: {sha!r}, changes {dirty!r}')
    return sha


def main(dst: str) -> None:
    data = json.loads(REFERENCE.read_text(encoding='utf-8'))
    spec = next(s for s in data['cases_spec'] if s['case_id'] == 'case_06')
    width = build_scaling_case_params(spec).energy.mlt_switch_width
    assert width == MLT_SWITCH_WIDTH_DEFAULT > 0.0, width
    sha = commit()
    row, snap = run_single_steady_case(spec)
    rhs = snap['max_abs_rhs_J_kg_K_yr']
    if row['status'] != 0 or not rhs <= MAX_RHS:
        raise RuntimeError(f'case_06 is not steady: status {row["status"]}, max |dS/dt| {rhs}')
    out = {
        'mlt_switch_width': width,
        'git_commit': sha,
        'generator': 'tools/verification/generate_ssc_scaling_exponents_benchmarks.py',
        **snap,
    }
    write_compact_json(Path(dst), out)
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == '__main__':
    main(sys.argv[1])
