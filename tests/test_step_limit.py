"""Unit tests of ``_StepLimit``: how the step limit of a rate-cap call grows and falls between events."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.optimize import OptimizeResult

import aragog.solver.entropy_solver as es
from aragog.solver.entropy_solver import EntropySolver, _PhaseBoundarySegmentRoot
from tests.test_phase_boundary_cap import _FakeCap

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

LONGEST = 100.0  # yr; the unit tests run in years, t_ref = 1


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('H', [1.0, 3.0, 60.0, 89.9])
def test_raise_times_follow_the_closed_form(H):
    """With a state that permits 100 yr, raise k comes at t_e + 400 aim, aim = min(2 c, 99 yr).

    Closed form for the limit (t - t_e) / 400: the limit doubles, so the aims are 2 H, 4 H, ...
    and 99 yr last. No raise follows from 90 yr on.
    """
    limit = es._StepLimit(lambda t, y: 100.0, 7.0, H, LONGEST)
    aims, c = [], H
    while c < 90.0:
        c = min(2.0 * c, 99.0)
        aims.append(c)
    assert 1 <= len(aims) <= 7 and limit.moves
    for aim in aims:
        t = 7.0 + 400.0 * aim
        assert limit.component(t * (1.0 - 1e-6), None) > 0.0
        assert limit.component(t * (1.0 + 1e-6), None) <= 0.0
        assert limit.follow(t, None) == pytest.approx(aim, rel=1e-12)
    assert limit.component(1e9, None) == 1.0  # from 90 yr on: no further raise, and no fall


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
    h = failed
    limit = es._StepLimit(lambda t, y: h, 0.0, 1.0, LONGEST)
    assert limit.component(5000.0, None) == 1.0
    h = 100.0
    assert limit.follow(5000.0, None) == pytest.approx(12.5)
    h = failed
    assert limit.component(5001.0, None) == 1.0 and limit.now == pytest.approx(12.5)


@pytest.mark.parametrize('failed', [0.0, np.nan])
@pytest.mark.parametrize('after', [100.0, 0.1])
@pytest.mark.parametrize('yr', [1.0, 1.0 / 315.0])
def test_a_rate_that_fails_after_the_root_starts_from_the_event_limit(failed, after, yr):
    """A raise or a fall reads the rate again. Without a value the limit goes back to ``H``.

    CVODE only finds a change of sign, so the component must start above zero for every rate cap
    that is read later. With the raised limit kept, a cap of 0.1 yr would never end a segment.
    The solver passes its own time unit, in which 1 yr is ``yr``.
    """
    h, H = 100.0 * yr, 3.0 * yr
    limit = es._StepLimit(lambda t, y: h, 0.0, H, LONGEST * yr)
    limit.follow(5000.0 * yr, None)
    assert limit.raised
    h = failed
    assert limit.follow(1e4 * yr, None) == H and (limit.t_e, limit.H) == (1e4 * yr, H)
    assert not limit.raised
    h = after * yr
    assert limit.component((1e4 + 1.0) * yr, None) > 0.0
    assert (limit.component((1e4 + 2401.0) * yr, None) <= 0.0) == (after == 100.0)


def test_a_fall_comes_at_half_the_limit_and_restarts_the_raises():
    """A limit of 12.5 yr falls when the rate cap reaches 6.25 yr; the next raise counts from there."""
    h = 100.0
    limit = es._StepLimit(lambda t, y: h, 0.0, 1.0, LONGEST)
    limit.follow(5000.0, None)
    h = 6.26
    assert limit.component(5010.0, None) > 0.0
    h = 6.24
    assert limit.component(5010.0, None) < 0.0
    assert limit.follow(5010.0, None) == 6.24 and limit.t_e == 5010.0
    h = 100.0
    assert limit.component(5010.0 + 0.999 * 12.48 / limit.fraction, None) > 0.0
    assert limit.component(5010.0 + 1.001 * 12.48 / limit.fraction, None) < 0.0


def test_a_fall_never_goes_below_the_limit_of_the_event():
    """The limit read at the event is the floor: the present 1 yr rule stays the shortest step."""
    h = 100.0
    limit = es._StepLimit(lambda t, y: h, 0.0, 3.0, LONGEST)
    limit.follow(8000.0, None)
    h = 1e-3
    assert limit.component(8001.0, None) < 0.0 and limit.follow(8001.0, None) == 3.0
    assert limit.component(8002.0, None) > 0.0  # at the floor a small rate cap ends nothing


def test_a_limit_outside_its_range_raises():
    """Calling follow after only 0.5 yr gives a limit below H and raises RuntimeError."""
    limit = es._StepLimit(lambda t, y: 100.0, 1000.0, 2.0, LONGEST)
    with pytest.raises(RuntimeError, match='outside'):
        limit.follow(1000.5, None)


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
    h = 100.0
    limit = es._StepLimit(lambda t, y: h, 0.0, H, LONGEST)
    t, raises, falls = 0.0, 0, 0
    for dt, h, event in walk:
        t += dt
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
            assert limit.H <= limit.now <= LONGEST
            assert limit.now <= max(limit.H, h) * (1.0 + 1e-12)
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


def _roots(y, inside=None, cap=None):
    """Segment root of two cells and the CMB cell with constant boundaries."""
    return _PhaseBoundarySegmentRoot(
        np.full(3, 1300.0), np.full(3, 1000.0), y, 10.0, inside, np.ones(2), 2, cap
    )


def test_the_component_joins_the_segment_root_by_name():
    """``arm`` adds ``rate`` as the last component; ``fired`` names it when it is the zero."""
    y = np.array([1100.0, 1150.0])
    roots, plain = _roots(y), _roots(y)
    limit = es._StepLimit(lambda t, y: 100.0, 0.0, 1.0, LONGEST)
    roots.arm(limit)
    assert roots.names == [*plain.names, 'rate'] and roots.n_roots == plain.n_roots + 1
    g = roots.components(400.0, y)
    np.testing.assert_array_equal(g[:-1], plain.components(400.0, y))
    assert g[-1] == pytest.approx(0.5)
    assert roots.fired(2.0 / limit.fraction, y) == 'rate'
    assert plain.fired(2.0 / limit.fraction, y) != 'rate'


def test_the_roots_that_cvode_found_name_the_event():
    """A rate that jumps ends a segment far from its zero, where another component can be closer.

    The rate cap drops from 100 to 1 yr, so ``rate`` goes from 1 to -0.8 at once, while a cell is
    1e-3 of its way from the ``progress`` event. The mask of CVODE decides; of two events that
    CVODE finds together, the step cap goes first, as it ends the call.
    """
    y0 = np.array([1100.0, 1150.0])
    roots = _roots(y0)
    h = 100.0
    limit = es._StepLimit(lambda t, y: h, 0.0, 1.0, LONGEST)
    limit.follow(4000.0, None)
    roots.arm(limit)
    y = y0 - 0.999 * float(np.min(roots.reach))
    assert roots.components(4001.0, y)[-1] > 0.0
    h = 1.0
    assert roots.components(4001.0, y)[-1] == pytest.approx(-0.8)
    assert roots.fired(4001.0, y) == 'progress'  # by distance only
    for name in roots.names:
        assert roots.fired(4001.0, y, [int(n == name) for n in roots.names]) == name
    assert roots.fired(4001.0, y, [-1] * roots.n_roots) == 'progress'
    capped = _roots(y0, cap=_FakeCap(0.5))
    capped.arm(limit)
    assert capped.fired(4001.0, y, [-1] * capped.n_roots) == 'cap'


def _segments(h_events, rate_h, ends, *, ceiling=LONGEST, t_ref=1.0):
    """Return the segment log, rate flags, step limits and order flags for simulated segments."""
    end = 1e5
    s = EntropySolver.__new__(EntropySolver)
    s.parameters = SimpleNamespace(energy=SimpleNamespace(phase_boundary_max_step_yr=ceiling))
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 5)
    armed, steps, free = [], [], []
    y0 = np.array([1100.0, 1150.0])
    marks, reads = iter(ends), iter(h_events)

    def fake(**kw):
        steps.append(kw['max_step'])
        free.append(kw['keep_high_order'])
        roots = kw['phi_cap_rootfn']
        armed.append('rate' in roots.names)
        t1, name = next(marks, (end, None))
        roots.fired = lambda t, y, found=None: name
        res = OptimizeResult(t=np.array([kw['start_time'], t1]), y=np.column_stack([y0, y0]))
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = 2 if name else 0
        return res

    s._solve_cvode = fake
    res = s._solve_cvode_segments(
        start_time=0.0,
        end_time=end,
        y0=y0,
        h_at=lambda t, y: next(reads, 0.5),  # 0.5 yr shows a read that no test expects
        roots_at=_roots,
        t_ref=t_ref,
        h_min=1.0 / t_ref,
        rate_h=rate_h,
        rtol=1e-8,
        atol=1e-8,
    )
    return res.segments, armed, steps, free


def test_phase_boundary_max_step_yr_limits_raises_in_solver_units():
    """With a 10 yr time scale, an 80 yr start can rise to 1000 yr and fall to its floor."""
    log, armed, steps, _ = _segments(
        [8.0],
        lambda t, y: 200.0 if t < 9e4 else 4.0,
        [(8e4, 'rate'), (9e4, 'rate')],
        ceiling=1000.0,
        t_ref=10.0,
    )
    assert steps == pytest.approx([8.0, 100.0, 8.0])
    assert [h for _, _, h in log] == pytest.approx([80.0, 1000.0, 80.0])
    assert armed == [True, True, True]


@pytest.mark.parametrize('start', [90.0, 99.0, 100.0])
@pytest.mark.parametrize('ceiling', [100.0, 1000.0])
def test_a_call_from_90_yr_never_reads_the_rate_between_events(start, ceiling):
    """A call whose first limit is at least 90 yr has no ``rate`` component, also after an event at 2 yr."""

    def forbidden(t, y):
        raise AssertionError('rate read between events')

    log, armed, steps, _ = _segments(
        [start, 2.0], forbidden, [(5e4, 'progress')], ceiling=ceiling
    )
    assert armed == [False, False] and steps == [start, 2.0]
    assert [n for _, n, _ in log] == ['start', 'progress']


def test_a_call_just_below_90_yr_can_raise_its_limit():
    """A first limit of 89.9 yr has the ``rate`` component and rises to 100 yr after 40 kyr."""
    log, armed, steps, _ = _segments([89.9], lambda t, y: 100.0, [(4e4, 'rate')])
    assert armed == [True, True] and steps == [89.9, 100.0]
    assert [n for _, n, _ in log] == ['start', 'rate']


def test_segments_take_the_new_limit_at_a_rate_end_and_the_event_limit_elsewhere():
    """A late rate update reaches 100 yr. A progress event resets the limit and clock."""
    ends = [
        (800.0, 'rate'),
        (1600.0, 'rate'),
        (5e4, 'rate'),
        (6e4, 'progress'),
        (6.4e4, 'rate'),
    ]
    log, armed, steps, _ = _segments([1.0, 5.0], lambda t, y: 100.0, ends)
    assert steps == pytest.approx([1.0, 2.0, 4.0, 100.0, 5.0, 10.0])
    assert armed == [True] * 6
    assert [n for _, n, _ in log] == ['start', 'rate', 'rate', 'rate', 'progress', 'rate']


def test_only_a_raised_limit_lets_the_order_change():
    """Order changes are free from a raise to the next event, and never in a call from 90 yr."""
    ends = [(800.0, 'rate'), (1600.0, 'rate'), (6e4, 'progress'), (6.4e4, 'rate')]
    _, _, _, free = _segments([1.0, 5.0], lambda t, y: 100.0, ends)
    assert free == [False, True, True, False, True]
    _, _, _, free = _segments([90.0, 2.0], lambda t, y: 100.0, [(5e4, 'progress')])
    assert free == [False, False]


def test_a_solid_column_keeps_its_limit_above_100_yr():
    """Below the solidus an event can give more than 100 yr: the limit holds, no component."""
    ends = [(800.0, 'rate'), (3e4, 'progress'), (5e4, 'solidus')]
    _, armed, steps, _ = _segments([1.0, 500.0, 3.0], lambda t, y: np.inf, ends)
    assert steps == [1.0, 2.0, 500.0, 3.0] and armed == [True, True, False, True]


def test_without_a_rate_the_limit_holds_between_events():
    """``rate_h=None`` gives the fixed limit: no ``rate`` component in any segment."""
    _, armed, steps, _ = _segments([1.0, 5.0], None, [(6e4, 'progress')])
    assert armed == [False, False] and steps == [1.0, 5.0]
