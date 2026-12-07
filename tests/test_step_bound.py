"""A call stops with a clear error when its CVODE steps reach ``solver.max_steps_per_call``.

The 15-node solver of ``tests/test_cmb_closure_ledger.py`` takes a few hundred CVODE steps over
its rate-cap segments for a 20-yr call, so a bound of 50 stops it inside the call.
"""

from __future__ import annotations

import pytest

from tests.conftest import needs_eos
from tests.test_cmb_closure_ledger import _solver

pytestmark = [needs_eos, pytest.mark.unit]

BOUND = 50


def _steps(solver) -> int:
    """CVODE steps of the last call, summed over its segments."""
    return int(solver._solution.get('cvode_nst', 0))


def test_unbounded_call_needs_more_steps_than_the_bound():
    """Precondition: without a bound the call takes more than BOUND steps."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.solve()
    assert _steps(solver) > BOUND


def test_call_stops_at_the_step_bound_with_a_clear_error():
    """The call raises at the bound and the message names the call, the time, the steps and the bound."""
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    solver.parameters.solver.max_steps_per_call = BOUND
    with pytest.raises(RuntimeError) as info:
        solver.solve()
    err = info.value
    assert type(err).__name__ == 'AragogStepBoundError'
    assert err.steps == BOUND
    assert err.bound == BOUND
    assert err.t_start == pytest.approx(0.0)
    assert err.t_end == pytest.approx(20.0)
    assert err.t_start < err.t_stop < err.t_end
    msg = str(err)
    for part in (
        f'{err.t_start:.9g}',
        f'{err.t_end:.9g}',
        f'{err.t_stop:.9g}',
        f'{BOUND} CVODE steps',
    ):
        assert part in msg, (part, msg)
