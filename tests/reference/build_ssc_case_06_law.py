"""Build ``tests/reference/ssc_case_06_onset_law.json``: the steady state of the stagnant-lid
scaling case ``case_06`` with the mixing-length onset law at its default width.

The state comes from ``run_single_steady_case`` of
``tools/verification/generate_ssc_scaling_exponents_benchmarks.py``, the function that made the
``case_06`` snapshot of ``ssc_scaling_exponents_benchmarks.json`` with the hard switch (width 0),
on the case list of that file. The file holds the fields of that snapshot, the width
``mlt_switch_width`` [J/kg/K/m] and the commit that built it. ``tests/test_reference_builders.py``
checks that the stored state is steady. The script refuses a build from a source tree with changes
to ``src``, ``tools``, this script or the case list, and an aragog that is not imported from
``src`` of this repository.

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

REFERENCE = Path(__file__).resolve().parent / 'ssc_scaling_exponents_benchmarks.json'


def commit() -> str:
    """HEAD of the repository; refused when ``src``, ``tools``, this script or the case list has
    changes, or when aragog is not imported from ``src`` of this repository."""
    import aragog

    git = ['git', '-C', str(ROOT)]
    run = dict(capture_output=True, text=True, check=True)
    paths = [
        'src',
        'tools',
        *(str(f.relative_to(ROOT)) for f in (Path(__file__).resolve(), REFERENCE)),
    ]
    dirty = subprocess.run(
        [*git, 'status', '--porcelain', '--untracked-files=all', '--', *paths], **run
    ).stdout
    sha = subprocess.run([*git, 'rev-parse', 'HEAD'], **run).stdout.strip()
    ours = Path(aragog.__file__).resolve().is_relative_to(ROOT / 'src')
    if dirty or not ours or not re.fullmatch('[0-9a-f]{40}', sha):
        raise RuntimeError(
            f'no clean commit to record: {sha!r}, changes {dirty!r}, {aragog.__file__}'
        )
    return sha


def main(dst: str) -> None:
    data = json.loads(REFERENCE.read_text(encoding='utf-8'))
    spec = next(s for s in data['cases_spec'] if s['case_id'] == 'case_06')
    sha = commit()
    snap = run_single_steady_case(spec, MLT_SWITCH_WIDTH_DEFAULT)[1]
    out = {
        'mlt_switch_width': build_scaling_case_params(
            spec, MLT_SWITCH_WIDTH_DEFAULT
        ).energy.mlt_switch_width,
        'git_commit': sha,
        'generator': 'tools/verification/generate_ssc_scaling_exponents_benchmarks.py',
        **snap,
    }
    write_compact_json(Path(dst), out)
    print({k: v for k, v in out.items() if not isinstance(v, list)})


if __name__ == '__main__':
    main(sys.argv[1])
