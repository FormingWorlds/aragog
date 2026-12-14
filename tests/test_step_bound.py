"""A call stops with a clear error at its first CVODE step past ``solver.max_steps_per_call``.

The 15-node solver of ``tests/test_cmb_closure_ledger.py`` takes a few hundred CVODE steps over
its rate-cap segments for a 20-yr call, so a bound of 50 stops it inside the call.
"""

from __future__ import annotations

import pytest

from tests.conftest import needs_eos
from tests.test_cmb_closure_ledger import _solver

pytest.importorskip('scikits_odes_sundials')

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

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


def test_the_step_bound_error_survives_pickle_and_deepcopy():
    """The error crosses a process boundary and a deep copy with its attributes and message."""
    import copy
    import pickle

    from aragog.solver.entropy_solver import AragogStepBoundError

    err = AragogStepBoundError(1.0, 2.0, 1.5, 11, 10)
    for out in (pickle.loads(pickle.dumps(err)), copy.deepcopy(err)):
        assert type(out) is AragogStepBoundError and str(out) == str(err)
        assert (out.t_start, out.t_end, out.t_stop, out.steps, out.bound) == (
            1.0,
            2.0,
            1.5,
            11,
            10,
        )


@needs_eos
@pytest.mark.parametrize(('max_steps', 'warned'), [(10**6, 1), (500000, 1), (499999, 0)])
def test_max_steps_at_or_above_the_call_bound_warns_once(caplog, max_steps, warned):
    """max_steps at or above max_steps_per_call (500000) logs one warning over 2 calls: one output
    interval could then use the whole bound of the call."""
    solver = _solver(0.9, end_time=1.0, solver_method='cvode')
    solver._max_steps = max_steps
    with caplog.at_level('WARNING'):
        solver.solve()
        solver.solve()
    hits = [r.getMessage() for r in caplog.records if 'max_steps_per_call' in r.getMessage()]
    assert len(hits) == warned
    assert all(f'max_steps {max_steps} per output interval' in m for m in hits)
