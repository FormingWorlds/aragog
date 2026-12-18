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

import aragog.solver.entropy_solver as es
from tests.reference.build_cvode_call_3099 import load_fixture, node, on_kept, ratio, replay

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
    pytest.mark.skipif(es._scikits_cvode is None, reason='scikits-odes-sundials not installed'),
]


@pytest.fixture(scope='module')
def call():
    """The stored call and its CVODE replay: states at the output times, end time, flag, counters."""
    fix = load_fixture(Path(__file__).parent / 'reference' / 'cvode_call_3099.npz')
    return (fix, *replay(fix))


def test_the_replay_reaches_the_end_of_the_call_with_the_analytic_jacobian(call):
    """Flag 0 at the end time of the call, every state component finite, and the analytic
    Jacobian in use."""
    fix, y_out, t_end, flag, info = call
    assert flag == 0
    assert t_end == fix['meta']['t1'] == fix['tspan'][-1]
    assert y_out.shape == (fix['tspan'].size, fix['meta']['n'] + 1)
    assert np.all(np.isfinite(y_out))
    assert info['jac_calls'] > 0


def test_the_replay_reads_the_melt_tables_on_kept_entries(call):
    """Every cell and the CMB node of every output state lie on table entries that the cut kept,
    so no output state reads a padded entry."""
    fix, y_out, *_ = call
    mesh, n = fix['data'][0], fix['meta']['n']
    p_cells, p_node = np.ravel(mesh.P_stag), float(np.ravel(mesh.P_basic)[0])
    for y in y_out:
        assert on_kept(fix, p_cells, y[:n]).all()
        assert on_kept(fix, p_node, node(fix, y))


def test_every_cell_and_the_cmb_node_cool_as_in_the_radau_reference(call):
    """The Radau reference cools every cell and the CMB node over the call; so does the replay."""
    fix, y_out, *_ = call
    n, y0 = fix['meta']['n'], fix['y0'] * fix['sc']
    for y in (fix['yr'], y_out[-1]):
        assert np.all(y[:n] < y0[:n])
        assert node(fix, y) < node(fix, y0)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='the Newton iteration of CVODE converges falsely on this call: the cells end 16 to 36 '
    'times the bound away from the Radau reference, and the CMB node 28 to 56 J/kg/K below its '
    'start against 3.8 J/kg/K for Radau',
)
def test_the_call_ends_within_the_bound_of_its_radau_reference(call):
    """Every cell and the CMB node end within max(1e-3 J/kg/K, change of the Radau reference within
    1e-3 of the call length) of the Radau reference."""
    fix, y_out, *_ = call
    assert ratio(fix, y_out[-1]) <= 1.0
    assert abs(node(fix, y_out[-1]) - node(fix, fix['yr'])) <= fix['tube_node']
