"""The first temperature limit ends the interior call without a change of cover."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from aragog.solver.entropy_solver import SECS_PER_YEAR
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
    from aragog.solver import lid_events

    initial = bc.surface_temperature
    monkeypatch.setattr(lid_events, 'LID_SURFACE_COOLING', 10.0 / initial)
    monkeypatch.setattr(lid_events, 'LID_SURFACE_WARMING', 5.0 / initial)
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
    from aragog.solver import lid_events

    s = _ramp(monkeypatch, method, lambda u: 3 - 2 * u)
    ref = s.parameters.boundary_conditions.surface_temperature
    monkeypatch.setattr(lid_events, 'LID_SURFACE_COOLING', 0.01 / ref)
    monkeypatch.setattr(lid_events, 'LID_SURFACE_WARMING', 0.01 / ref)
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


@pytest.mark.parametrize(
    ('change', 'inside'),
    [
        (-0.0125, True),
        (-0.0126, False),
        (0.006, True),
        (0.0061, False),
        (0.0125, False),
        (0.0, True),
    ],
)
def test_a_warmer_surface_leaves_the_range_of_its_column_first(change, inside):
    """The line of the column flux holds down to 1.25 percent, but only up to 0.6 percent."""
    from aragog.solver.lid_events import surface_range_margin

    reference = 1552.4349
    # half a unit in the last place of the limit keeps the edge itself inside
    margin = surface_range_margin(reference * (1.0 + change), reference)
    assert (margin >= -1.0e-15) is inside
    nearest = min(0.0125 + change, 0.006 - change)
    assert margin == pytest.approx(nearest, abs=1.0e-14)


@pytest.mark.parametrize('reference', [0.0, -1.0, float('nan'), float('inf')])
def test_event_rejects_an_invalid_held_temperature(reference):
    """The fractional surface change needs a finite positive reference in K."""
    from types import SimpleNamespace

    from aragog.solver.lid_events import LidEvents

    with pytest.raises(ValueError, match='surface_temperature'):
        LidEvents(SimpleNamespace(_lid_held_surface=lambda: reference), None)


def test_endpoint_beyond_the_temperature_range_is_rejected(monkeypatch):
    """A completed segment cannot skip the temperature stop."""
    from types import SimpleNamespace

    from scipy.optimize import OptimizeResult

    from aragog.solver.lid_events import LidEvents

    ev = LidEvents(
        SimpleNamespace(
            _lid_held_surface=lambda: 1500.0,
            _lid_last=SimpleNamespace(surf=SimpleNamespace(T_s=1400.0)),
        ),
        None,
    )
    monkeypatch.setattr(ev, 'surface', lambda *args: SimpleNamespace(margin=0.5, w=0.3))
    completed = OptimizeResult(status=0, t=np.array([0.0, 1.0]), y=np.ones((1, 2)))
    with pytest.raises(ValueError, match='temperature range'):
        ev.advance(
            lambda *args: completed, 0.0, np.ones(1), 1.0, SimpleNamespace(close=lambda: None)
        )
