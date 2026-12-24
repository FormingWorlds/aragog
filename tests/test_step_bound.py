"""A call stops with a clear error at its first CVODE step past ``solver.max_steps_per_call``."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

import pytest

from aragog.solver.entropy_solver import AragogStepBoundError
from tests.conftest import needs_eos
from tests.test_cmb_closure_ledger import _solver

pytest.importorskip('sundials4py')

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

BOUND = 50
# [yr]; about 465 steps, 9 times BOUND. A 20 yr call takes twice the time for the same check.
END_TIME = 2.0


def _short_solver():
    """Return a fresh CVODE solver for the 2 yr call."""
    return _solver(0.9, end_time=END_TIME, solver_method='cvode')


@needs_eos
def test_unbounded_call_needs_more_steps_than_the_bound():
    """Precondition: without a bound the call takes more than BOUND steps and ends at the entropy
    [J/kg/K] that Radau gives for the lowest cell at a relative tolerance of 1e-8. With the CVODE
    defaults for the Newton controls it ends 0.6 to 115 J/kg/K away, by round-off in the start."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.solve()
    assert int(solver._solution.get('cvode_nst', 0)) > BOUND
    assert solver._solution.y[0, -1] == pytest.approx(8188.7635, abs=0.05)


@needs_eos
def test_a_call_may_take_exactly_its_bound():
    """A call that needs N steps ends under the bound N, and under the bound N - 1 it stops at step N."""
    free = _short_solver()
    free.solve()
    n = free._call_steps
    solver = _short_solver()
    solver.parameters.solver.max_steps_per_call = n
    solver.solve()
    assert solver._solution.status == 0 and solver._solution.cvode_flag_name == 'SUCCESS'
    assert solver._call_steps == n
    assert solver._solution.t[-1] == pytest.approx(END_TIME)
    solver = _short_solver()
    solver.parameters.solver.max_steps_per_call = n - 1
    with pytest.raises(RuntimeError) as info:
        solver.solve()
    assert (info.value.steps, info.value.bound) == (n, n - 1)


@needs_eos
def test_the_bound_counts_the_steps_of_all_rate_segments(monkeypatch):
    """The first bound stops the call on the first step of the second segment.

    The largest segment count stops the call only if the count carries across segments.
    """
    free = _short_solver()
    run, steps = free._solve_cvode, []

    def segment(*args, **kwargs):
        out = run(*args, **kwargs)
        steps.append(out.cvode_nst)
        assert free._call_steps == sum(steps)
        return out

    monkeypatch.setattr(free, '_solve_cvode', segment)
    free.solve()
    assert len(steps) == len(free._solution.segments) >= 2
    assert max(steps) < sum(steps) == free._call_steps
    assert free._solution.cvode_nst == sum(steps)

    starts = [segment[0] for segment in free._solution.segments] + [END_TIME]
    cumulative = list(accumulate(steps))

    for bound in (steps[0], max(steps)):
        solver = _short_solver()
        solver.parameters.solver.max_steps_per_call = bound
        with pytest.raises(AragogStepBoundError) as error:
            solver.solve()
        assert (error.value.steps, error.value.bound) == (bound + 1, bound)
        assert solver._call_steps == bound + 1
        i = bisect_right(cumulative, bound)
        assert starts[i] < error.value.t_stop <= starts[i + 1]


@needs_eos
def test_call_stops_at_the_step_bound_with_a_clear_error():
    """The call raises at the bound and the message names the call, the time, the steps and the bound."""
    solver = _short_solver()
    solver.parameters.solver.max_steps_per_call = BOUND
    with pytest.raises(RuntimeError) as info:
        solver.solve()
    err = info.value
    assert type(err).__name__ == 'AragogStepBoundError'
    assert err.steps == BOUND + 1
    assert err.bound == BOUND
    assert solver._call_steps == BOUND + 1  # summed over the segments, not counted per segment
    assert err.t_start == pytest.approx(0.0)
    assert err.t_end == pytest.approx(END_TIME)
    assert err.t_start < err.t_stop < err.t_end
    assert str(err).startswith(
        f'Aragog call 0 -> {END_TIME:.9g} yr stopped at t = {err.t_stop:.9g} yr '
        f'after {BOUND + 1} CVODE steps'
    )


@needs_eos
@pytest.mark.parametrize('bound', [2, BOUND])
def test_per_interval_limit_fires_first_at_or_below_the_call_bound(bound):
    """The first output interval alone needs more than 2 steps, so CVODE stops at 2."""
    solver = _short_solver()
    solver.parameters.solver.max_steps_per_call = bound
    solver._max_steps = 2
    solver.solve()
    assert solver._solution.status == -1
    assert solver._solution.cvode_flag_name == 'TOO_MUCH_WORK'
    assert solver._call_steps == 2


@needs_eos
def test_call_bound_fires_first_when_it_is_smaller():
    """With the call bound below mxstep the call stops at its first step past the bound."""
    solver = _short_solver()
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

    fresh = _short_solver()
    fresh.solve()
    solver = _short_solver()
    solver.parameters.solver.max_steps_per_call = BOUND
    with pytest.raises(RuntimeError, match='max_steps_per_call'):
        solver.solve()
    solver.parameters.solver.max_steps_per_call = 500000
    solver.solve()
    assert solver._call_steps == fresh._call_steps
    np.testing.assert_array_equal(solver._solution.t, fresh._solution.t)
    np.testing.assert_array_equal(solver._solution.y, fresh._solution.y)


@needs_eos
@pytest.mark.parametrize('recursive', [False, True], ids=['repeat', 'rerun'])
def test_bound_counts_the_repeats_inside_one_solve(monkeypatch, recursive):
    """The first run fits the budget. A direct repeat or a recursive rerun exhausts it."""
    free = _short_solver()
    free.solve()
    n = free._call_steps
    bound = n + n // 2
    assert free.solution.status == 0 and n < bound < 2 * n

    solver = _short_solver()
    run, starts = solver._solve_call, []

    def twice(floor_discard, start):
        starts.append(solver._call_steps)
        run(floor_discard, start)
        if len(starts) == 1:
            if recursive:
                solver.solve(_start=start)
            else:
                solver._solve_call(floor_discard, start)

    monkeypatch.setattr(solver, '_solve_call', twice)
    solver.parameters.solver.max_steps_per_call = bound
    with pytest.raises(AragogStepBoundError) as error:
        solver.solve()
    assert (error.value.steps, error.value.bound) == (bound + 1, bound)
    assert starts == [0, n]


def test_the_step_bound_error_survives_pickle_and_deepcopy():
    """The error crosses a process boundary and a deep copy with its attributes and message."""
    import copy
    import pickle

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
    assert all('At equal limits CVODE can stop' in message for message in hits)
    assert all(f'max_steps {max_steps} per output interval' in m for m in hits)
