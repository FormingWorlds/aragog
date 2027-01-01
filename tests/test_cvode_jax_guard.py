"""Column groups and the choice of Jacobian for CVODE.

Module under test: aragog.solver.cvode_jax. A distant derivative changes the choice for one
factory. A non-finite state changes the choice for one call.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import Julian_year

jax = pytest.importorskip('jax')

from aragog.jax.phase import PhaseParams, _held_lid  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from aragog.rheology_lid import LID_SHARED  # noqa: E402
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
    core, top = range(n, size), [n - 1] if mode == 'core_module' else []
    expected = {(i, j) for i in range(n) for j in range(n) if abs(i - j) < 2}
    expected |= {(i, j) for i in (0, *core) for j in (0, 1, *top, *core)}
    assert entries == expected


def test_the_held_lid_numbers_refuse_a_fixed_lid_base():
    """With a fixed lid base the mask also follows from the heat flux of the whole profile, which
    the held numbers leave out: a derivative at held numbers raises."""
    profile = SimpleNamespace(melt_fraction=np.zeros(4), solidus_temperature=np.full(4, 1500.0))
    state, T = dict.fromkeys(LID_SHARED, 1.0), np.linspace(2000.0, 300.0, 4)

    def held(mode):
        params = PhaseParams(rheology=SolidRheologyParams(enabled=True, lid_base_mode=mode))
        return _held_lid(state, np.zeros(len(LID_SHARED)), T, profile, params)[0]

    assert np.isfinite(held('rheological')['w_lid']).all()
    with pytest.raises(ValueError, match='flux fraction'):
        held('fixed')


@pytest.mark.parametrize('n', [3, 4, 5, 6, 7, 8, 80, 320])
def test_the_lid_stress_law_adds_the_cmb_slope_to_cell_1(n):
    """The mask of the second face takes the temperature of the CMB node, so the rate of cell 1
    depends on the CMB slope. The slope then has the group of cell 4, which no basal rate and not
    cell 1 reads, and the groups still share no rate."""
    lid = PhaseParams(rheology=SolidRheologyParams(enabled=True, stress_closure_mode='lid'))
    assert cj._reach(lid) == 2
    rows, columns, group = cj._local_support('core_module', n + 2, 2, lid_stress=True)
    entries = set(zip(rows.tolist(), columns.tolist()))
    without = cj._local_support('core_module', n + 2, 2)
    assert entries - set(zip(without[0].tolist(), without[1].tolist())) == {(1, n)}
    assert len(set(zip(rows, group[columns]))) == len(rows)
    assert group[n] == 4 and np.count_nonzero(group == 5) == np.count_nonzero(group == 6) == 1


@pytest.mark.parametrize('n', [*range(3, 41), 160, 320])
def test_the_sub_grid_lid_adds_its_2_states_to_the_groups_of_the_cells(n):
    """The rates of the top cell, the lid thickness and the lid heat read the 3 top cells and the 2
    lid states, and the cell below the top one reads the thickness. No other entry is new, the
    matrix still needs 7 products, and the states of a group share no rate."""
    rows, columns, group = cj._local_support('core_module', n + 4, 2, lid_stress=True, lid=True)
    without = cj._local_support('core_module', n + 2, 2, lid_stress=True)
    entries = set(zip(rows.tolist(), columns.tolist()))
    top, lid = range(n - 3, n), (n + 2, n + 3)
    expected = {(i, j) for i in (n - 1, *lid) for j in (*top, *lid)} | {(n - 2, n + 2)}
    assert entries == expected | set(zip(without[0].tolist(), without[1].tolist()))
    assert len(set(zip(rows, group[columns]))) == len(rows) == len(entries)
    np.testing.assert_array_equal(group[:-2], without[2])
    assert group.max() == without[2].max() == 6


def test_rates_that_sum_over_the_column_take_the_dense_form():
    """The shell of a stratified core sums over many cells, and 2 cells have no 3 groups: no local
    form for them. The lid stress law has one in core_module with a rheological lid base, and not
    in the other modes or with a fixed base temperature. The sub-grid lid has one with this law
    only."""

    def params(**rheology):
        return PhaseParams(rheology=SolidRheologyParams(**rheology))

    off, lid = params(enabled=False), params(enabled=True, stress_closure_mode='lid')
    fixed = params(enabled=True, lid_base_mode='fixed')
    for case in (
        (3, None, None, PhaseParams(rheology=LOCAL_CREEP), 'energy_balance'),
        (3, None, None, off, 'energy_balance'),
        (3, None, None, None, 'quasi_steady'),
        (3, None, None, lid, 'core_module'),
        (3, object(), None, lid, 'core_module'),
    ):
        assert cj._is_local(*case)
    for case in (
        (3, None, None, lid, 'energy_balance'),
        (3, None, None, lid, 'quasi_steady'),
        (3, None, None, fixed, 'core_module'),
        (3, object(), None, lid, 'energy_balance'),
        (3, object(), None, fixed, 'core_module'),
        (3, object(), object(), lid, 'core_module'),
        (3, None, object(), lid, 'core_module'),
        (3, object(), None, off, 'core_module'),
        (3, None, object(), off, 'core_module'),
        (2, None, None, lid, 'core_module'),
        (2, object(), None, lid, 'core_module'),
        (2, None, None, off, 'core_module'),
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
    """Two calls take distinct probes and apply the absolute floor to a row of zeros."""
    jac, info = _factory()
    for _ in range(2):
        J = np.empty((6, 6))
        assert jac(0.0, np.ones(6), None, J) == 0
        np.testing.assert_array_equal(J, np.diag([1, 0, 1, 1, 1, 1]))
    assert info['local_jac'] and len(dispatch) == 2
    assert not np.array_equal(dispatch[0][1], dispatch[1][1])
    _, _, (_, _, limit) = dispatch[0]
    np.testing.assert_allclose(limit[:2], [3e-6, 1e-30 * Julian_year], rtol=1e-14, atol=0)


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


def test_the_log_names_a_program_at_its_first_call_only(dispatch, caplog):
    """The first call of a factory writes if its program is new, and the later calls write none."""
    with caplog.at_level(logging.DEBUG, logger='fwl.aragog'):
        for jac, _ in (_factory(), _factory()):
            for _ in range(3):
                assert jac(0.0, np.ones(6), None, np.empty((6, 6))) == 0
    start = 'JAX Jacobian first call: program '
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ('INFO', start + 'compiled for new inputs'),
        ('DEBUG', start + 'reused'),
    ]


def test_infinite_derivative_at_a_finite_state(dispatch, monkeypatch, caplog):
    """A derivative that is not finite takes the dense matrix in this call only."""

    def rates(mode, radio, t, y, data, consts):
        """The derivative of rate 2 by state 5 is infinite where this state is 1."""
        return y.at[2].add(jax.numpy.sqrt(y[5] - 1.0))

    monkeypatch.setattr(cj, '_eval_core', rates)
    jac, info = _factory()
    y, J = np.ones(6), np.empty((6, 6))
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        assert jac(0.0, y, None, J) == 0
    assert J[2, 5] == np.inf and info['local_jac'] and not caplog.records
    y[5] = 5.0
    assert jac(0.0, y, None, J) == 0
    assert [kind for kind, *_ in dispatch][:2] == ['jac', 'dense_jac']


def test_a_time_that_is_not_finite_takes_the_dense_matrix_at_once(dispatch):
    """No forward product runs at such a time, and the next call has the local form again."""
    jac, info = _factory()
    J = np.empty((6, 6))
    for t in (np.nan, 0.0):
        assert jac(t, np.ones(6), None, J) == 0
    assert [kind for kind, *_ in dispatch] == ['dense_jac', 'jac'] and info['local_jac']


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
    """The tangent and state have the same dtype, also for a single precision input array. A double
    precision state keeps all its digits."""
    rhs, jac, info = _build_factory(np.ones(6), None, 1.0, np.zeros(6), 'quasi_steady')
    J, rates = np.empty((6, 6)), np.empty(6)
    for dtype in (np.float32, np.float64):
        y = np.full(6, 1 / 3, dtype=dtype)
        assert jac(0.0, y, None, J) == 0
        assert rhs(0.0, y, rates) == 0
        assert info['local_jac']
        np.testing.assert_array_equal(J, np.diag([1, 0, 1, 1, 1, 1]))
        np.testing.assert_array_equal(rates, np.float64(y) * [1, 0, 1, 1, 1, 1])
    assert [cj._TRACE_COUNTERS[kind] for kind in ('rhs', 'jac', 'dense_jac')] == [1, 1, 0]


@pytest.mark.parametrize('factor', [0.999, 1.001])
def test_first_probe_detects_a_distant_column_above_the_row_limit(dispatch, factor):
    """Columns 2 and 5 share a group. Their probe difference sets the detection limit."""
    jac, info = _factory()
    probe = cj._jacobian_probe(np.random.default_rng(0), 6)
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


@pytest.mark.parametrize('row, found', [(1, True), (2, False)])
def test_the_limit_takes_the_largest_entry_of_the_row(dispatch, monkeypatch, row, found):
    """The derivative 1000 of rate 2 by state 1 is the largest entry of row 2 and of column 1. So a
    distant derivative of 1e-4 is above the limit in row 1 and below it in row 2."""

    def rates(mode, radio, t, y, data, consts):
        """Unit diagonal, 1 large entry beside it and 1 small entry of a distant state."""
        return y.at[2].add(1e3 * y[1]).at[row].add(1e-4 * y[5])

    monkeypatch.setattr(cj, '_eval_core', rates)
    jac, info = _factory()
    J = np.empty((6, 6))
    assert jac(0.0, np.ones(6), None, J) == 0
    assert info['local_jac'] != found
    assert J[row, 5] == pytest.approx(1e-4 * found, rel=1e-14, abs=0)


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


def test_probe_components_are_separated():
    """Each interval has one sample, also for an odd number of states."""
    rng = np.random.default_rng(23)
    for n in range(3, 323):
        v = cj._jacobian_probe(rng, n)
        centres = 2 * np.arange(n) + 1 - n
        assert np.all(np.abs(n * np.sort(v) - centres) <= 0.5 + 1e-13)
        assert np.abs(v).min() >= 0.5 / n
        assert np.diff(np.sort(v)).min() >= (1 - 1e-13) / n
        assert not np.array_equal(v, np.sort(v)) or n < 8


def test_a_distant_column_in_the_same_group_triggers_the_first_check(dispatch, monkeypatch):
    """The first probe of each factory detects a derivative of 1% in a distant cell."""

    def rates(mode, radio, t, y, data, consts):
        """Columns 283 and 292 both contribute to rate 283."""
        return y.at[283].add(0.01 * y[292])

    monkeypatch.setattr(cj, '_eval_core', rates)
    y, J = np.ones(320), np.empty((320, 320))
    for _ in range(2):
        _, jac, info = _build_factory(y, None, 1.0, np.zeros(320), 'quasi_steady')
        assert jac(0.0, y, None, J) == 0
        assert not info['local_jac']
        assert J[283, 283] == 1 and J[283, 292] == pytest.approx(0.01, rel=1e-14, abs=0)


@pytest.mark.parametrize('seconds', [1.0, 1e5])
def test_floor_scales_with_the_reference_time(dispatch, monkeypatch, seconds):
    """A missing derivative of 1e-31 per second is negligible. One 100 times the floor is not."""

    def rates(mode, radio, t, y, data, consts):
        """Set a small rate with a distant derivative, in units of the reference time."""
        return y.at[2].set(t * seconds * y[5])

    monkeypatch.setattr(cj, '_eval_core', rates)
    y, J = np.ones(6), np.empty((6, 6))
    _, jac, info = _build_factory(y, None, seconds / Julian_year, np.zeros(6), 'quasi_steady')
    assert jac(1e-31, y, None, J) == 0 and info['local_jac']
    _, _, (_, _, limit) = dispatch[0]
    floor = float(limit[2]) / seconds  # limit of the rate with the distant derivative
    assert 0 < floor * 4000 * Julian_year <= 1.3e-19
    assert floor == pytest.approx(1e-30, rel=1e-14, abs=0)
    assert jac(100 * floor, y, None, J) == 0 and not info['local_jac']
    assert J[2, 5] == pytest.approx(100 * floor * seconds, rel=1e-14, abs=0)
