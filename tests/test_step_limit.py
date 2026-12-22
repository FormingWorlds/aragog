"""Unit tests of ``_StepLimit``: how the step limit of a rate-cap call grows and falls between events."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.optimize import OptimizeResult

import aragog.solver.entropy_solver as es
from aragog.solver.entropy_solver import EntropySolver, _PhaseBoundarySegmentRoot

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

LONGEST = 100.0  # yr; the unit tests run in years, t_ref = 1


@pytest.mark.reference_pinned
@pytest.mark.parametrize('H', [1.0, 3.0, 60.0, 89.9])
def test_raise_times_follow_the_closed_form(H):
    """With a state that permits 100 yr, raise k comes at t_e + aim / fraction, aim = min(2 c, 99 yr).

    Closed form for the limit f (t - t_e): the limit doubles, so the aims are 2 H, 4 H, ... and
    99 yr last, after which no raise follows.
    """
    limit = es._StepLimit(lambda t, y: 100.0, 7.0, H, LONGEST)
    f, aims, c = limit.fraction, [], H
    while c < 90.0:
        c = min(2.0 * c, 99.0)
        aims.append(c)
    assert 1 <= len(aims) <= 7
    for aim in aims:
        t = 7.0 + aim / f
        assert limit.component(t * (1.0 - 1e-6), None) > 0.0
        assert limit.component(t * (1.0 + 1e-6), None) <= 0.0
        assert limit.follow(t, None) == pytest.approx(aim, rel=1e-12)
    assert limit.component(1e9, None) == 1.0  # at 99 yr: no further raise, and no fall


def test_no_rate_is_evaluated_before_a_raise_is_possible():
    """Up to t_e + 2 H / fraction the component needs no dS/dt; from there it needs one."""
    calls = []
    limit = es._StepLimit(lambda t, y: calls.append(t) or 0.5, 0.0, 2.0, LONGEST)
    first = 4.0 / limit.fraction
    values = [limit.component(x * first, None) for x in (0.0, 0.3, 0.999)]
    assert values == pytest.approx([1.0, 0.7, 0.001]) and calls == []
    # the state permits 0.5 yr only: positive component, no raise
    assert limit.component(1.001 * first, None) == pytest.approx(1.0 - 0.5 / 4.0)
    assert calls == [1.001 * first]


@pytest.mark.parametrize('failed', [0.0, np.nan])
def test_a_failed_rate_gives_no_raise_and_no_fall(failed):
    """A rate cap of 0 or NaN leaves the limit as it is, before and after a raise."""
    h = [failed]
    limit = es._StepLimit(lambda t, y: h[0], 0.0, 1.0, LONGEST)
    assert limit.component(5000.0, None) == 1.0
    h[0] = 100.0
    assert limit.follow(5000.0, None) == pytest.approx(12.5)
    h[0] = failed
    assert limit.component(5001.0, None) == 1.0 and limit.now == pytest.approx(12.5)


def test_a_fall_comes_at_half_the_limit_and_restarts_the_raises():
    """A limit of 12.5 yr falls when the rate cap reaches 6.25 yr; the next raise counts from there."""
    h = [100.0]
    limit = es._StepLimit(lambda t, y: h[0], 0.0, 1.0, LONGEST)
    limit.follow(5000.0, None)
    h[0] = 6.26
    assert limit.component(5010.0, None) > 0.0
    h[0] = 6.24
    assert limit.component(5010.0, None) < 0.0
    assert limit.follow(5010.0, None) == 6.24 and limit.t_e == 5010.0
    h[0] = 100.0
    assert limit.component(5010.0 + 0.999 * 12.48 / limit.fraction, None) > 0.0
    assert limit.component(5010.0 + 1.001 * 12.48 / limit.fraction, None) < 0.0


def test_a_fall_never_goes_below_the_limit_of_the_event():
    """The limit read at the event is the floor: the present 1 yr rule stays the shortest step."""
    h = [100.0]
    limit = es._StepLimit(lambda t, y: h[0], 0.0, 3.0, LONGEST)
    limit.follow(8000.0, None)
    h[0] = 1e-3
    assert limit.component(8001.0, None) < 0.0 and limit.follow(8001.0, None) == 3.0
    assert limit.component(8002.0, None) > 0.0  # at the floor a small rate cap ends nothing


def test_a_limit_outside_its_range_raises():
    """Time that runs backwards gives a limit below H: a RuntimeError, not a wrong step."""
    limit = es._StepLimit(lambda t, y: 100.0, 1000.0, 2.0, LONGEST)
    with pytest.raises(RuntimeError, match='outside'):
        limit.follow(1000.5, None)


def _bounds(limit, h):
    assert limit.H <= limit.now <= LONGEST
    assert limit.now <= max(limit.H, h) * (1.0 + 1e-12)


@settings(max_examples=200, deadline=None)
@given(
    H=st.floats(1.0, 89.99),
    walk=st.lists(
        st.tuples(
            st.floats(1e-3, 3e4),
            st.floats(1e-9, 100.0) | st.sampled_from([0.0, np.inf]),
            st.booleans(),
        ),
        min_size=1,
        max_size=60,
    ),
)
@example(H=1.0, walk=[(8000.0, 100.0, False), (1.0, 1e-9, False), (4e4, 100.0, False)])
@example(H=89.99, walk=[(39_700.0, 100.0, False), (1.0, 49.0, True)])
@example(H=1.0, walk=[(8000.0, np.inf, False), (4e4, np.inf, False), (1.0, 1.0, False)])
def test_limit_stays_in_range_for_any_rate(H, walk):
    """For any rate cap in time: H <= c <= 100 yr, c <= max(H, h) at a change, few changes.

    The number of raises is at most fraction * T / 2 yr and each raise pays for at most 7 falls.
    """
    now = [100.0]
    limit = es._StepLimit(lambda t, y: now[0], 0.0, H, LONGEST)
    t, raises, falls = 0.0, 0, 0
    for dt, h, event in walk:
        t, now[0] = t + dt, h
        g = limit.component(t, None)
        assert np.isfinite(g) and g <= 1.0
        if h == 0.0:
            assert g > 0.0
        if event:
            limit.event(t, H)
            assert limit.now == H and limit.component(t, None) == 1.0
        elif g <= 0.0:
            before = limit.now
            after = limit.follow(t, None)
            _bounds(limit, h)
            if after > before:
                raises += 1
                assert after >= min(2.0 * before, 0.99 * LONGEST) * (1.0 - 1e-12)
                assert after <= limit.fraction * (t - limit.t_e) * (1.0 + 1e-12)
            else:
                falls += 1
                assert after <= max(H, 0.5 * before) * (1.0 + 1e-12) and limit.t_e == t
            assert limit.component(t, None) > 0.0  # the next segment starts clear of its end
    assert raises <= limit.fraction * t / 2.0 + 1e-9
    assert falls <= 7 * raises


def _roots(y, inside=None):
    return _PhaseBoundarySegmentRoot(
        np.full(3, 1300.0), np.full(3, 1000.0), y, 10.0, inside, np.ones(2), 2
    )


def test_the_component_joins_the_segment_root_by_name():
    """``arm`` adds ``rate`` as the last component; ``fired`` names it when it is the zero."""
    y = np.array([1100.0, 1150.0])
    roots, plain = _roots(y), _roots(y)
    h = [100.0]
    limit = es._StepLimit(lambda t, y: h[0], 0.0, 1.0, LONGEST)
    roots.arm(limit)
    assert roots.names == [*plain.names, 'rate'] and roots.n_roots == plain.n_roots + 1
    g = roots.components(400.0, y)
    np.testing.assert_array_equal(g[:-1], plain.components(400.0, y))
    assert g[-1] == pytest.approx(0.5)
    assert roots.fired(2.0 / limit.fraction, y) == 'rate'
    assert plain.fired(2.0 / limit.fraction, y) != 'rate'


def _segments(h_events, rate_h, ends, end=1e5, free=None):
    """Run ``_solve_cvode_segments`` on fake CVODE segments that end at ``ends``.

    Returns the segment log, whether each segment had the ``rate`` component, and its
    ``max_step``. ``free`` collects whether each segment lets the order change.
    """
    s = EntropySolver.__new__(EntropySolver)
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 5)
    s._build_nondim_scales = lambda: MagicMock(state_scale=np.ones(2))
    armed, steps, y0 = [], [], np.array([1100.0, 1150.0])
    marks, reads = iter(ends), iter(h_events)

    def fake(**kw):
        steps.append(kw['max_step'])
        if free is not None:
            free.append(kw.get('free_order', False))
        roots = kw['phi_cap_rootfn']
        armed.append('rate' in roots.names)
        t1, name = next(marks, (end, None))
        roots.fired = lambda t, y: name
        res = OptimizeResult(t=np.array([kw['start_time'], t1]), y=np.column_stack([y0, y0]))
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = 2 if name else 0
        return res

    s._solve_cvode = fake
    res = s._solve_cvode_segments(
        start_time=0.0,
        end_time=end,
        y0=y0,
        h_at=lambda t, y: next(reads),
        roots_at=_roots,
        t_ref=1.0,
        h_min=1.0,
        rate_h=rate_h,
        rtol=1e-8,
        atol=1e-8,
    )
    return res.segments, armed, steps


@pytest.mark.parametrize('start', [90.0, 99.0, 100.0])
def test_a_call_from_90_yr_never_reads_the_rate_between_events(start):
    """A call whose first limit is at least 90 yr has no ``rate`` component, also after an event at 2 yr."""

    def forbidden(t, y):
        raise AssertionError('rate read between events')

    log, armed, steps = _segments([start, 2.0], forbidden, [(5e4, 'progress')])
    assert armed == [False, False] and steps == [start, 2.0]
    assert [n for _, n, _ in log] == ['start', 'progress']


def test_segments_take_the_new_limit_at_a_rate_end_and_the_event_limit_elsewhere():
    """Rate ends give 2, 4 and 99 yr; a phase-boundary event reads its own limit and starts again."""
    ends = [
        (800.0, 'rate'),
        (1600.0, 'rate'),
        (5e4, 'rate'),
        (6e4, 'progress'),
        (6.4e4, 'rate'),
    ]
    log, armed, steps = _segments([1.0, 5.0], lambda t, y: 100.0, ends)
    assert steps == pytest.approx([1.0, 2.0, 4.0, 100.0, 5.0, 10.0])
    assert armed == [True] * 6
    assert [n for _, n, _ in log] == ['start', 'rate', 'rate', 'rate', 'progress', 'rate']


def test_only_a_raised_limit_lets_the_order_change():
    """Order changes are free from a raise to the next event, and never in a call from 90 yr."""
    free, ends = [], [(800.0, 'rate'), (1600.0, 'rate'), (6e4, 'progress'), (6.4e4, 'rate')]
    _segments([1.0, 5.0], lambda t, y: 100.0, ends, free=free)
    assert free == [False, True, True, False, True]
    free.clear()
    _segments([90.0, 2.0], lambda t, y: 100.0, [(5e4, 'progress')], free=free)
    assert free == [False, False]


def test_a_solid_column_keeps_its_limit_above_100_yr():
    """Below the solidus an event can give more than 100 yr: the limit holds, no component."""
    ends = [(800.0, 'rate'), (3e4, 'progress'), (5e4, 'solidus')]
    log, armed, steps = _segments([1.0, 500.0, 3.0], lambda t, y: np.inf, ends)
    assert steps == [1.0, 2.0, 500.0, 3.0] and armed == [True, True, False, True]


def test_without_a_rate_the_limit_holds_between_events():
    """``rate_h=None`` gives the fixed limit: no ``rate`` component in any segment."""
    _, armed, steps = _segments([1.0, 5.0], None, [(6e4, 'progress')])
    assert armed == [False, False] and steps == [1.0, 5.0]
