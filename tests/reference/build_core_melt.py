"""Reproduce the core melt state with the SPIDER test tables.

Set ARAGOG_TEST_EOS_DIR to the spider_eos directory of test-data-v1 and run
``python -m tests.reference.build_core_melt`` from the repository root.
The command writes core_melt.npz in the current directory so the reference in
tests/reference stays intact. Compare the printed SHA-256 with MELT_SHA256
in test_core_warming_solver.py before replacing the reference.
The reference uses Python 3.12.16, NumPy 2.5.5, SciPy 1.17.1, sundials4py 7.9.0
and JAX 0.10.2 on macOS arm64. Other platforms can select different steps.

The state holds time in yr, mantle entropies in J/kg/K, the entropy gradient
at the core boundary in J/kg/K/m and core temperature in K. The two energies
are core heat uptake and outward heat transport across the boundary in J.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from aragog.solver.energy_stream import EnergyQuadrature, feed
from tests.conftest import EOS_DIR, entropy_eos_copy
from tests.test_core_warming_solver import MISS, _initial_solver


def build():
    """Save the quadrature node nearest 585 yr and integrate up to that node."""
    rtol = 1e-8
    s, _ = _initial_solver(entropy_eos_copy(EOS_DIR), rtol)
    s.keep_energy_trace = True
    s.solve()
    t, y = s._solution.energy_trace
    j = int(np.argmin(abs(t - 585.0)))
    assert abs(t[j] - 585.0) < 3 and s._core_module_budget.r_icb(y[-1, j]) > 0
    prefix = SimpleNamespace(t=t[: j + 1], y=y[:, : j + 1])
    q = EnergyQuadrature(s)
    # Use changes from the initial core temperature before rounding to absolute K.
    feed([q], prefix.t, prefix.y, s._solution.energy_change[s._n_stag + 1 :, : j + 1])
    heat = q.result(prefix)
    energy = np.array([heat['core'], heat['F_cmb']])
    assert energy[0] > 0 > energy[1]
    assert abs(energy[1] / energy[0] + 1.0) <= MISS[rtol]
    path = Path('core_melt.npz')
    np.savez(path, time=t[j], y=y[:, j], energy=energy, rtol=rtol)
    print(path, t[j], 'yr', sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    build()
