"""Replay of one stored CVODE call of a coupled run against its Radau reference.

Module under test: ``aragog.solver.entropy_solver`` (``_cvode_options``, ``_scikits_cvode``) with
the JAX right-hand side and Jacobian of ``aragog.solver.cvode_jax`` for ``core_bc =
'energy_balance'``. The fixture ``reference/cvode_call_3099.npz``, its provenance (aragog commit,
PALEOS table record) and its Radau reference come from ``reference/build_cvode_call_3099.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.reference.build_cvode_call_3099 import load_fixture, ratio, replay

pytestmark = [pytest.mark.unit, pytest.mark.timeout(300)]


@pytest.fixture(scope='module')
def call():
    """The stored call and the end state and flag of its CVODE replay."""
    fix = load_fixture(Path(__file__).parent / 'reference' / 'cvode_call_3099.npz')
    y_end, flag, _ = replay(fix)
    return fix, y_end, flag


def test_the_stored_call_replays_to_its_end_inside_the_tables(call):
    """The replay ends with a CVODE success flag and every cell inside the entropy window of the
    cut melt tables."""
    fix, y_end, flag = call
    n = fix['meta']['n']
    assert flag >= 0
    assert np.all((fix['S_window'][0] <= y_end[:n]) & (y_end[:n] <= fix['S_window'][1]))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='the Newton iteration of CVODE converges falsely on this call: the cells end 16 to 36 '
    'times the bound away from the Radau reference, and the CMB node 28 to 56 J/kg/K below its '
    'start against 3.8 J/kg/K for Radau',
)
def test_the_call_ends_within_the_bound_of_its_radau_reference(call):
    """Every cell ends within max(1e-3 J/kg/K, change of the Radau reference within 1e-3 of the
    call length) of the Radau reference."""
    fix, y_end, _ = call
    assert ratio(fix, y_end) <= 1.0
