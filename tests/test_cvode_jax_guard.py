"""Column groups and the choice of Jacobian for CVODE.

Module under test: aragog.solver.cvode_jax. A distant derivative changes the choice for one
factory. A non-finite state changes the choice for one call.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

jax = pytest.importorskip('jax')

from aragog.jax.phase import PhaseParams  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from aragog.solver import cvode_jax as cj  # noqa: E402
from tests.test_cvode_jax_factory import _build_factory  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
EXTRA = {'quasi_steady': (), 'energy_balance': (1,), 'core_module': (1, 2)}
LOCAL_CREEP = SolidRheologyParams(enabled=True, stress_closure_mode='local')


@pytest.mark.parametrize('mode', EXTRA)
@pytest.mark.parametrize('n', [3, 4, 5, 320])
def test_the_states_of_a_group_share_no_rate(mode, n):
    """1 product per group gives each entry once, for each remainder of the cell number by 3; the
    count is 3, and 5 for core_module, whose core rate takes the top cell."""
    size = n + len(EXTRA[mode])
    rows, columns, group = cj._local_support(mode, size)
    assert len(set(zip(rows, group[columns]))) == len(rows)
    assert len(set(group)) == (5 if mode == 'core_module' else 3)
    entries = set(zip(rows.tolist(), columns.tolist()))
    assert {(i, j) for i in range(n) for j in range(n) if abs(i - j) < 2} <= entries
    assert ((size - 1, n - 1) in entries) == (mode == 'core_module' or n == size)


def test_rates_that_sum_over_the_column_take_the_dense_form():
    """The sub-grid lid, the shell of a stratified core and the lid stress law of the solid
    rheology sum over many cells, and 2 cells have no 3 groups: no local form for them."""
    creep = PhaseParams(rheology=SolidRheologyParams(enabled=True, stress_closure_mode='lid'))
    off = PhaseParams(rheology=SolidRheologyParams(enabled=False, stress_closure_mode='lid'))
    assert cj._is_local(3, None, None, PhaseParams(rheology=LOCAL_CREEP))
    assert cj._is_local(3, None, None, off) and cj._is_local(3, None, None, None)
    for case in (
        (3, None, None, creep),
        (3, object(), None, off),
        (3, None, object(), off),
        (2, None, None, off),
    ):
        assert not cj._is_local(*case)


@pytest.fixture
def dispatch(monkeypatch):
    """Record each program call. The derivative is finite even if the state contains NaN."""
    calls = []
    original = cj._jacobian_form

    def rates(mode, radio, t, y, data, consts):
        """One unit diagonal, one zero row and a distant column proportional to time."""
        return y.at[1].set(0.0).at[2].add(0.5 * t * y[5])

    def record(run, local, dense, size, info):
        """Keep a record of the probe and the limit for each local call."""

        def observe(kind, program, *state):
            """Count dispatches even when both programs are already compiled."""
            result = run(kind, program, *state)
            calls.append((kind, state[-1], result))
            return result

        return original(observe, local, dense, size, info)

    cj.clear_jit_cache()
    monkeypatch.setattr(cj, '_eval_core', rates)
    monkeypatch.setattr(cj, '_jacobian_form', record)
    yield calls
    cj.clear_jit_cache()


def _factory():
    """Build the callbacks for 6 dimensionless states."""
    return _build_factory(np.ones(6), None, 1.0, np.zeros(6), 'quasi_steady')[1:]


def test_fresh_probes_and_a_positive_floor(dispatch):
    """Two calls take distinct probes and use the matrix scale for a row of zeros."""
    jac, info = _factory()
    for _ in range(2):
        J = np.empty((6, 6))
        assert jac(0.0, np.ones(6), None, J) == 0
        np.testing.assert_array_equal(J, np.diag([1, 0, 1, 1, 1, 1]))
    assert info['local_jac'] and len(dispatch) == 2
    assert not np.array_equal(dispatch[0][1], dispatch[1][1])
    limit = np.asarray(dispatch[0][2][2])
    np.testing.assert_allclose(limit[[0, 1]], [3e-6, 1e-30], rtol=1e-14, atol=0)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_bad_state_with_finite_derivative_does_not_disable_the_check(dispatch, bad, caplog):
    """An invalid state needs the dense matrix even if its derivative masks the bad entry."""
    jac, info = _factory()
    y, J = np.ones(6), np.empty((6, 6))
    y[1] = bad
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        assert jac(2.0, y, None, J) == 0
    assert info['local_jac'] and not caplog.records
    assert J[2, 5] == 1 and dispatch[-1][0] == 'dense_jac'
    assert jac(0.0, np.ones(6), None, J) == 0
    assert info['local_jac'] and dispatch[-1][0] == 'jac'


def test_finite_miss_switches_only_this_factory(dispatch):
    """The first miss runs both programs, the next call only the dense one."""
    jac, info = _factory()
    J = np.empty((6, 6))
    assert jac(2.0, np.ones(6), None, J) == 0
    assert not info['local_jac'] and J[2, 5] == 1
    assert jac(0.0, np.ones(6), None, J) == 0
    assert J[2, 5] == 0
    other, fresh = _factory()
    assert other(0.0, np.ones(6), None, J) == 0 and fresh['local_jac']
    assert [c[0] for c in dispatch] == ['jac', 'dense_jac', 'dense_jac', 'jac']


def test_single_precision_state_uses_the_same_program(dispatch):
    """The tangent and state have the same dtype, also for a single precision input array."""
    jac, info = _factory()
    J = np.empty((6, 6))
    for dtype in (np.float32, np.float64):
        assert jac(0.0, np.ones(6, dtype=dtype), None, J) == 0
        assert info['local_jac']
        np.testing.assert_array_equal(J, np.diag([1, 0, 1, 1, 1, 1]))
    assert cj._TRACE_COUNTERS['jac'] == 1 and cj._TRACE_COUNTERS['dense_jac'] == 0


@pytest.mark.parametrize('factor', [0.999, 1.001])
def test_first_probe_detects_a_distant_column_above_the_row_limit(dispatch, factor):
    """Columns 2 and 5 share a group. Their probe difference sets the detection limit."""
    jac, info = _factory()
    probe = np.random.default_rng(0).uniform(-1.0, 1.0, 6)
    gap = abs(probe[2] - probe[5])
    # The reconstructed diagonal is 1 + coupling and the discrepancy is coupling * gap.
    coupling = factor * 3e-6 / (gap - 3e-6)
    J = np.empty((6, 6))
    assert jac(2 * coupling, np.ones(6), None, J) == 0
    np.testing.assert_array_equal(dispatch[0][1], probe)
    assert info['local_jac'] == (factor < 1)
    if factor < 1:
        assert J[2, 5] == 0 and J[2, 2] == pytest.approx(1 + coupling, abs=1e-15)
    else:
        assert J[2, 5] == coupling and J[2, 2] == 1


def test_cache_clear_reaches_a_retained_dense_callback(dispatch):
    """A retained factory and a new one share the same dense program across cache clears."""
    old, info = _factory()
    y, J = np.ones(6), np.empty((6, 6))
    assert old(2.0, y, None, J) == 0 and not info['local_jac']
    assert J[2, 5] == 1
    cj.clear_jit_cache()
    assert old(0.0, y, None, J) == 0 and J[2, 5] == 0
    assert cj._TRACE_COUNTERS['dense_jac'] == 1
    new, fresh = _factory()
    assert new(2.0, y, None, J) == 0 and not fresh['local_jac']
    assert J[2, 5] == 1
    traces = cj._TRACE_COUNTERS['dense_jac']
    cj.clear_jit_cache()
    assert old(2.0, y, None, J) == 0 and J[2, 5] == 1
    assert (traces, cj._TRACE_COUNTERS['dense_jac']) == (1, 1)
