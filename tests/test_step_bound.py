"""A call stops with a clear error at its first CVODE step past ``solver.max_steps_per_call``.

The 15-node solver of ``tests/test_cmb_closure_ledger.py`` takes a few hundred CVODE steps over
its rate-cap segments for a 20-yr call, so a bound of 50 stops it inside the call.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aragog.config.solver import SolverConfig
from aragog.parser import _SolverParameters
from tests.conftest import needs_eos
from tests.test_cmb_closure_ledger import _solver

pytestmark = pytest.mark.unit

BOUND = 50


def _steps(solver) -> int:
    """CVODE steps of the last call, summed over its segments."""
    return int(solver._solution.get('cvode_nst', 0))


@needs_eos
def test_unbounded_call_needs_more_steps_than_the_bound():
    """Precondition: without a bound the call takes more than BOUND steps."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.solve()
    assert _steps(solver) > BOUND


@needs_eos
def test_a_call_may_take_exactly_its_bound():
    """A call that needs N steps ends under the bound N, and under the bound N - 1 it stops at step N."""
    free = _solver(0.9, end_time=20.0, solver_method='cvode')
    free.solve()
    n = free._call_steps
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = n
    solver.solve()
    assert solver._call_steps == n
    assert solver._solution.t[-1] == pytest.approx(20.0)
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = n - 1
    with pytest.raises(RuntimeError) as info:
        solver.solve()
    assert (info.value.steps, info.value.bound) == (n, n - 1)


@needs_eos
def test_call_stops_at_the_step_bound_with_a_clear_error():
    """The call raises at the bound and the message names the call, the time, the steps and the bound."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = BOUND
    with pytest.raises(RuntimeError) as info:
        solver.solve()
    err = info.value
    assert type(err).__name__ == 'AragogStepBoundError'
    assert err.steps == BOUND + 1
    assert err.bound == BOUND
    assert solver._call_steps == BOUND + 1  # summed over the segments, not counted per segment
    assert err.t_start == pytest.approx(0.0)
    assert err.t_end == pytest.approx(20.0)
    assert err.t_start < err.t_stop < err.t_end
    msg = str(err)
    for part in (
        f'{err.t_start:.9g}',
        f'{err.t_end:.9g}',
        f'{err.t_stop:.9g}',
        f'{BOUND + 1} CVODE steps',
    ):
        assert part in msg, (part, msg)


@needs_eos
def test_per_interval_limit_fires_first_when_it_is_smaller():
    """With mxstep below the call bound the call fails with CV_TOO_MUCH_WORK, not the bound."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = BOUND
    solver._max_steps = 2
    solver.solve()
    assert solver._solution.status == -1
    assert solver._solution.cvode_flag_name == 'TOO_MUCH_WORK'
    assert solver._call_steps == 2


@needs_eos
def test_call_bound_fires_first_when_it_is_smaller():
    """With the call bound below mxstep the call stops at its first step past the bound."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = 3
    solver._max_steps = 10
    with pytest.raises(
        RuntimeError, match=r'after 4 CVODE steps \(bound solver\.max_steps_per_call = 3\)'
    ):
        solver.solve()


def _solver_fields(**kw):
    return _SolverParameters(start_time=0.0, end_time=1.0, **kw)


@settings(max_examples=60, deadline=None)
@given(
    st.one_of(
        st.booleans(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=3),
        st.none(),
        st.integers(max_value=0),
    )
)
def test_max_steps_per_call_rejects_non_positive_and_non_integer(value):
    """Booleans, floats (NaN, inf), strings, None and integers below 1 are refused."""
    with pytest.raises((TypeError, ValueError)):
        _solver_fields(max_steps_per_call=value)
    with pytest.raises((TypeError, ValueError)):
        SolverConfig(start_time=0.0, end_time=1.0, max_steps_per_call=value)


@settings(max_examples=30, deadline=None)
@given(st.integers(min_value=1, max_value=10**12))
def test_max_steps_per_call_accepts_positive_integers(value):
    """Every integer from 1 up is accepted and kept."""
    assert _solver_fields(max_steps_per_call=value).max_steps_per_call == value
    assert (
        SolverConfig(start_time=0.0, end_time=1.0, max_steps_per_call=value).max_steps_per_call
        == value
    )


def test_max_steps_per_call_default():
    """The default bound is 500000 in the parameters and in the config schema."""
    assert _solver_fields().max_steps_per_call == 500000
    assert SolverConfig(start_time=0.0, end_time=1.0).max_steps_per_call == 500000


@needs_eos
def test_a_call_after_a_stopped_call_equals_a_fresh_call():
    """A call stopped at the bound leaves no state: the next call equals one of a fresh solver."""
    import numpy as np

    fresh = _solver(0.9, end_time=20.0, solver_method='cvode')
    fresh.solve()
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = BOUND
    with pytest.raises(RuntimeError, match='max_steps_per_call'):
        solver.solve()
    solver.parameters.solver.max_steps_per_call = 500000
    solver.solve()
    assert solver._call_steps == fresh._call_steps
    np.testing.assert_array_equal(solver._solution.t, fresh._solution.t)
    np.testing.assert_array_equal(solver._solution.y, fresh._solution.y)


@needs_eos
def test_bound_counts_the_repeats_inside_one_solve(monkeypatch):
    """A solve that runs its call twice (a CMB ledger repeat or a floor rerun) sums the steps of
    both runs against one bound: a bound of 700 that 1 run (460 steps) stays below stops the
    second run."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    run = solver._solve_call

    def twice(floor_discard, start):
        run(floor_discard, start)
        assert solver._call_steps < 700
        run(floor_discard, start)

    monkeypatch.setattr(solver, '_solve_call', twice)
    solver.parameters.solver.max_steps_per_call = 700
    with pytest.raises(RuntimeError, match=r'after 701 CVODE steps'):
        solver.solve()


@needs_eos
def test_bound_counts_a_rerun_through_solve(monkeypatch):
    """An EOS floor rerun calls solve() again with ``_start``; its steps add to the count of the
    same call, so a bound of 700 that 1 run (460 steps) stays below stops the rerun."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    run, calls = solver._solve_call, []

    def rerun(floor_discard, start):
        if calls:
            return run(floor_discard, start)
        calls.append(start)
        run(floor_discard, start)
        assert solver._call_steps < 700
        return solver.solve(_start=start)

    monkeypatch.setattr(solver, '_solve_call', rerun)
    solver.parameters.solver.max_steps_per_call = 700
    with pytest.raises(RuntimeError, match=r'after 701 CVODE steps'):
        solver.solve()
