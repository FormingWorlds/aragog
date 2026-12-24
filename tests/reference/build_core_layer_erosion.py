"""Build ``tests/reference/core_layer_erosion.json``: the temperature change of every core cell in
the erosion call of ``tests/test_cvode_options_smoke.py``, from Radau of SciPy.

The cell below the stable layer convects while it departs from the adiabat by only 2e-10 K more than
the cell below it, so a small integration error can change its convection and its temperature. The
script therefore solves the call from ``STARTS`` starts that differ by a relative 1e-13, and stores
the solution of the unchanged start only if all solutions that end agree to ``MAX_SPREAD_K``. A start
whose step size collapses is stopped after ``MAX_EVALUATIONS`` and counted in ``starts_not_ended``;
more than 2 of them are an error.

Run from the repository root (about 1 min):
``PYTHONPATH=src:. python tests/reference/build_core_layer_erosion.py``.
"""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import jax
import numpy as np
import scipy
from scipy.integrate import solve_ivp

from tests.test_cvode_options_smoke import EROSION, core_shell, eroding_start

OUT = Path(__file__).resolve().parent / 'core_layer_erosion.json'
RTOL, ATOL_K = 3e-11, 3e-9
STARTS, START_SHIFT = 8, 1e-13
MAX_SPREAD_K = 1e-8
MAX_EVALUATIONS = 60_000


class NotEnded(Exception):
    """The solve used ``MAX_EVALUATIONS`` evaluations of the rates."""


def temperature_change(programs, start, shift):
    """Temperature change [K] of every cell over the erosion call from ``start + shift`` [K],
    relative to ``start``."""
    _, rates, derivative = programs
    q_cmb, evaluations = EROSION['q_cmb'], 0

    def rhs(t, y):
        """Temperature rates [K/yr]; stops a solve whose step size collapses."""
        nonlocal evaluations
        evaluations += 1
        if evaluations > MAX_EVALUATIONS:
            raise NotEnded
        return np.asarray(rates(y + start, q_cmb))

    solution = solve_ivp(
        rhs,
        (0.0, EROSION['years']),
        shift,
        method='Radau',
        jac=lambda t, y: np.asarray(derivative(y + start, q_cmb)),
        rtol=RTOL,
        atol=ATOL_K,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:, -1]


def main():
    """Solve from every start, check the spread and write the file."""
    programs = core_shell()
    start = eroding_start(programs[0])
    random = np.random.default_rng(5)
    changes = [temperature_change(programs, start, np.zeros(start.size))]
    for _ in range(STARTS - 1):
        try:
            shift = START_SHIFT * start * random.uniform(-1.0, 1.0, start.size)
            changes.append(temperature_change(programs, start, shift))
        except NotEnded:
            pass
    spread, stopped = float(np.ptp(changes, axis=0).max()), STARTS - len(changes)
    if spread > MAX_SPREAD_K or stopped > 2:
        raise RuntimeError(f'spread {spread:.2e} K, {stopped} starts not ended')
    head = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True
    )
    record = {
        'description': 'Temperature change [K] of every core cell, from the shell base to the CMB, '
        'in the erosion call of tests/test_cvode_options_smoke.py. spread_k is the largest '
        'difference in a cell between the solutions of all starts that ended.',
        'commit': head.stdout.strip(),
        'versions': {
            'python': platform.python_version(),
            'numpy': np.__version__,
            'scipy': scipy.__version__,
            'jax': jax.__version__,
            'machine': platform.machine(),
        },
        'solver': {'method': 'Radau', 'rtol': RTOL, 'atol_k': ATOL_K},
        'call': EROSION,
        'starts': {
            'number': STARTS,
            'relative_shift': START_SHIFT,
            'starts_not_ended': stopped,
        },
        'spread_k': spread,
        'temperature_change_k': changes[0].tolist(),
    }
    rows = [
        f'{json.dumps(k)}:{json.dumps(v, separators=(",", ":"))}' for k, v in record.items()
    ]
    OUT.write_text('{\n' + ',\n'.join(rows) + '\n}\n')
    print(OUT, f'spread {spread:.2e} K, {stopped} starts not ended')


if __name__ == '__main__':
    main()
