"""Build ``tests/reference/ssc_case_06_onset_law.json``: the steady state of the stagnant-lid
scaling case ``case_06`` with the mixing-length onset law at its default width.

The state comes from ``run_single_steady_case`` of
``tools/verification/generate_ssc_scaling_exponents_benchmarks.py``, the function that made the
``case_06`` snapshot of ``ssc_scaling_exponents_benchmarks.json`` with the hard switch (width 0),
on the case list of that file. The file holds the fields of that snapshot, the width
``mlt_switch_width`` [J/kg/K/m] and the commit that built it.

Usage: ``python tests/reference/build_ssc_case_06_law.py <out json>``
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
from tools.verification._ssc_helpers import write_compact_json
from tools.verification.generate_ssc_scaling_exponents_benchmarks import (
    build_scaling_case_params,
    run_single_steady_case,
)

REFERENCE = Path(__file__).parent / 'ssc_scaling_exponents_benchmarks.json'


def main(dst: str) -> None:
    data = json.loads(REFERENCE.read_text(encoding='utf-8'))
    spec = next(s for s in data['cases_spec'] if s['case_id'] == 'case_06')
    width = build_scaling_case_params(spec).energy.mlt_switch_width
    assert width == MLT_SWITCH_WIDTH_DEFAULT > 0.0, width
    _, snap = run_single_steady_case(spec)
    sha = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=Path(__file__).parent
    ).stdout.strip()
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
