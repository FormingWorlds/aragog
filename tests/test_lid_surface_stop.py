"""The first temperature limit ends the interior call without a change of cover."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import OptimizeResult

from aragog.lid_balance import LidFluxError
from aragog.solver.entropy_solver import SECS_PER_YEAR
from aragog.solver.lid_events import LidEvents
from tests.test_entropy_solver_bc_dispatch_smoke import needs_eos
from tests.test_lid_folds import DURATION, _ramp

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize('method', ['radau', 'cvode'])
@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('cap', [0.0, 0.02])
def test_first_surface_stop(monkeypatch, method, sign, cap):
    """A 25 K ramp ends at the 10 K limit of a colder or the 5 K limit of a warmer surface."""
    solver = _ramp(monkeypatch, method, lambda u: 3.0)
    solver.parameters.energy.phi_step_cap = cap
    bc = solver.parameters.boundary_conditions
    initial = bc.surface_temperature
    bc.open_surface_range = (10.0 / initial, 5.0 / initial)
    share = 0.4 if sign < 0 else 0.2
    rhs = solver._dSdt_single

    def ramp(t, y):
        """Impose a temperature in K on the event diagnostic while retaining the heat budget."""
        rate = rhs(t, y)
        ev = solver._lid_last
        temp = initial + sign * 25.0 * t / DURATION
        solver._lid_last = replace(ev, surf=replace(ev.surf, T_s=temp))
        return rate

    monkeypatch.setattr(solver, '_dSdt_single', ramp)
    solver.solve()
    sol = solver.solution
    assert sol.t[-1] / DURATION == pytest.approx(share, abs=1.0e-7)
    assert sol.lid_events == () and sol.lid_surface_stop
    if method == 'cvode':
        assert sol.cvode_flag == 2
    times, states = sol.energy_trace
    assert times[-1] == pytest.approx(sol.t[-1], abs=1.0e-18)
    np.testing.assert_array_equal(states[:, -1], sol.y[:, -1])
    flux = []
    for t, y in zip(times, states.T, strict=True):
        ramp(t, y)
        flux.append(solver._lid_last.surface.net)
    loss = -sol.energy_integrals['F_int'] / (solver._lid_area * SECS_PER_YEAR)
    assert loss == pytest.approx(np.trapezoid(flux, times), rel=1.0e-10, abs=0.0)
    assert abs(loss / sol.t[-1] - 1.95) < 0.02
    assert abs(loss / DURATION - 1.95) > 1.0


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize('method', ['cvode', 'radau'])
def test_stop_on_temperature_jump_at_closure(monkeypatch, method):
    """The surface jump at 80 mm crosses 0.01 K and leaves both flux samples at closure."""
    s = _ramp(monkeypatch, method, lambda u: 3 - 2 * u)
    ref = s.parameters.boundary_conditions.surface_temperature
    s.parameters.boundary_conditions.open_surface_range = (0.01 / ref, 0.01 / ref)
    s.solve()
    sol = s.solution
    (event,) = sol.lid_events
    t, before, after = event
    assert 3 - 2 * t / DURATION == pytest.approx(1.374925289, abs=2e-4)
    assert after - before > 0.8
    assert sol.t[-1] == pytest.approx(t, abs=1.0e-17, rel=0.0)
    assert sol.lid_surface_stop
    times, states = sol.energy_trace
    assert times[-1] == times[-2] == t
    np.testing.assert_array_equal(states[:, -2], states[:, -1])
    flux = []
    changes = []
    for i, time in enumerate(times):
        s._lid_side = 1 if i == len(times) - 1 else -1
        s._dSdt_single(time, states[:, i])
        flux.append(s._lid_last.surface.net)
        changes.append(abs(s._lid_last.surf.T_s - ref))
    assert max(changes[:-1]) < 0.01 < changes[-1]
    loss = -sol.energy_integrals['F_int'] / (s._lid_area * SECS_PER_YEAR)
    assert loss == pytest.approx(np.trapezoid(flux, times), rel=1.0e-10, abs=0.0)
    assert flux[-1] - flux[-2] == pytest.approx(-0.013805206, abs=2.0e-7)


@needs_eos
def test_without_a_range_the_call_runs_to_its_end(monkeypatch):
    """The surface moves by 0.9 K at the closure, and the default range has no limit."""
    s = _ramp(monkeypatch, 'cvode', lambda u: 3 - 2 * u)
    assert s.parameters.boundary_conditions.open_surface_range is None
    s.solve()
    assert s.solution.t[-1] == pytest.approx(DURATION, rel=1e-10, abs=0)
    assert len(s.solution.lid_events) == 1 and not s.solution.lid_surface_stop


@pytest.mark.parametrize(
    ('change', 'margin'),
    [
        (-0.0125, 0.0),
        (-0.0126, -1e-4),
        (0.006, 0.0),
        (0.0061, -1e-4),
        (0.0125, -0.0065),
        (0, 0.006),
    ],
)
def test_the_margin_is_the_distance_to_the_nearer_limit(change, margin):
    """A range of 1.25 percent colder and 0.6 percent warmer than the reference in K."""
    from aragog.solver.lid_events import surface_range_margin

    reference = 1552.4349
    got = surface_range_margin(reference * (1.0 + change), reference, (0.0125, 0.006))
    assert got == pytest.approx(margin, abs=1.0e-14)


_bad = st.one_of(
    st.booleans(),
    st.text(max_size=3),
    st.floats(max_value=0.0),
    st.sampled_from([np.nan, np.inf, None]),
)


@settings(deadline=None)
@given(bad=_bad, good=st.floats(1e-6, 0.99), first=st.booleans())
def test_an_invalid_range_is_refused_by_name(bad, good, first):
    """Each limit is a finite number above 0; a wrong type, 0, a sign, NaN and inf are refused."""
    from aragog.config.boundary import check_open_surface_range

    check_open_surface_range((good, good), True)
    with pytest.raises(ValueError, match='open_surface_range'):
        check_open_surface_range((bad, good) if first else (good, bad), True)


@pytest.mark.parametrize('value', [0.01, (0.01,), (0.01, 0.01, 0.01), '12', (1.0, 0.1)])
def test_a_range_that_is_no_pair_of_shares_is_refused(value):
    """One number, another length, a text and a cooling to 0 K are no range."""
    from aragog.config.boundary import check_open_surface_range

    with pytest.raises(ValueError, match='open_surface_range'):
        check_open_surface_range(value, True)


def test_a_range_needs_the_open_part():
    """A range without the 4 fields of the open part has no surface that it limits."""
    from aragog.config.boundary import check_open_surface_range

    check_open_surface_range(None, False)
    with pytest.raises(ValueError, match='open_surface_range needs the open-part fields'):
        check_open_surface_range((0.0125, 0.006), False)


@pytest.mark.parametrize('reference', [0.0, -1.0, float('nan'), float('inf')])
def test_event_rejects_an_invalid_held_temperature(reference):
    """The fractional surface change needs a finite positive reference in K."""
    with pytest.raises(ValueError, match='surface_temperature'):
        LidEvents(SimpleNamespace(_lid_surface_range=lambda: (reference, None)), None)


def test_endpoint_beyond_the_temperature_range_is_rejected(monkeypatch):
    """A completed segment cannot skip the temperature stop."""
    ev = LidEvents(
        SimpleNamespace(
            _lid_surface_range=lambda: (1500.0, (0.0125, 0.006)),
            _lid_last=SimpleNamespace(surf=SimpleNamespace(T_s=1400.0)),
        ),
        None,
    )
    monkeypatch.setattr(ev, 'surface', lambda *args: SimpleNamespace(margin=0.5, w=0.3))
    completed = OptimizeResult(status=0, t=np.array([0.0, 1.0]), y=np.ones((1, 2)))
    with pytest.raises(LidFluxError, match='temperature range'):
        ev.advance(
            lambda *args: completed, 0.0, np.ones(1), 1.0, SimpleNamespace(close=lambda: None)
        )


@pytest.mark.parametrize(
    ('change', 'error'),
    [(-0.0126, 'range'), (0.0061, 'range'), (np.nan, 'finite'), (0.0, None)],
)
def test_a_start_outside_the_range_has_the_error_class_of_a_refused_lid(change, error):
    """The caller can take a new column of the atmosphere after a refused call, so a start beyond
    1.25 percent colder or 0.6 percent warmer than the column is no fault of the input."""
    solver = SimpleNamespace(
        _lid_surface_range=lambda: (1500.0, (0.0125, 0.006)),
        _lid_last=SimpleNamespace(surf=SimpleNamespace(T_s=1500.0 * (1.0 + change))),
        _lid_seed=0.3,
    )
    ev = LidEvents(solver, None)
    ev.surface = lambda *_: SimpleNamespace(margin=0.5, w=0.3, side=-1)
    refusal = pytest.raises(LidFluxError, match=error)
    with nullcontext() if error is None else refusal:
        ev.start(0.0, np.ones(1))
    assert solver._lid_side == -1
