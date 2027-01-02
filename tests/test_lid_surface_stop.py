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
from aragog.solver import entropy_solver as es
from aragog.solver.entropy_solver import SECS_PER_YEAR
from aragog.solver.lid_events import LidEvents
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_folds import DURATION, _ramp
from tests.test_lid_mush_base import _solver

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
    assert sol.lid_cover == solver.get_state().lid_weight != solver._lid_seed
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


def _warming_lid(method, depth, age=0.0):
    """A closed lid of ``depth`` [m] with a straight profile up to a surface of 1000 K. The
    atmosphere flux equals the flux at its base and rises by 5 W/m2 per K. The melt below supplies
    almost nothing, so the lid grows and its surface warms."""
    s = _solver(
        entropy_eos_copy(EOS_DIR),
        outer=4,
        F_atm=1800.0,
        thin=True,
        end=age + 0.1,
        lid_delta_on=depth,
        surface_temperature=1000.0,
        open_skin_conductance=200.0,
        open_lid_flux=0.0,
        open_lid_conductance=0.0,
        open_surface_slope=5.0,
        open_surface_range=(0.0125, 0.006),
    )
    s.parameters.energy.solver_method = method
    s.parameters.energy.phase_boundary_cap = 'off'
    s.parameters.solver.start_time = age
    base = s._lid_T_sol
    flux = s._lid_k * (base - 1000.0) / depth
    s.parameters.boundary_conditions.outer_boundary_value = s._outer_bc_value = flux
    s.set_initial_lid(depth, depth * s._lid_hv.profile_heat(0.0, 1000.0, base))
    s.set_initial_entropy(s._lid_S_sol + 1.0)
    return s, flux


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize(
    'method', ['cvode', pytest.param('cvode-jax', marks=pytest.mark.timeout(300)), 'radau']
)
def test_a_warming_lid_stops_at_its_limit_with_the_flux_of_the_line(method, caplog):
    """The thermal state itself brings the surface to 1006 K, where the line gives 30 W/m2 more
    than at 1000 K; the lost heat is the integral of the line, and no step cap is reported."""
    s, flux = _warming_lid(method.removesuffix('-jax'), 1.0)
    calls = []
    if method == 'cvode-jax':  # the right-hand side of a coupled run
        pytest.importorskip('jax')
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs

        def factory(*_):
            rhs, jacobian, info = _factory_rhs(s, s.jax_lid_params())
            calls.append(info)
            return rhs, jacobian

        s.parameters.energy.use_jax_jacobian = True
        s.set_jax_cvode_factory(factory)
    with caplog.at_level('INFO'):
        s.solve()
    assert [info['rhs_calls'] > 0 for info in calls] == [True] * (method == 'cvode-jax')
    sol, state = s.solution, s.get_state()
    assert sol.lid_surface_stop and sol.lid_events == ()
    assert 0.0 < sol.t[-1] < 1.0e-4
    assert state.lid_T_surface == pytest.approx(1006.0, abs=1.0e-6)
    assert state.heat_flux[-1] == pytest.approx(flux + 30.0, abs=1.0e-5)
    mean = -sol.energy_integrals['F_int'] / (s._lid_area * SECS_PER_YEAR * sol.t[-1])
    assert flux + 1.0 < mean < flux + 29.0
    assert 'step cap' not in caplog.text
    times, states = sol.energy_trace
    line = []
    for t, y in zip(times, states.T, strict=True):
        s._dSdt_single(t, y)
        line.append(flux + 5.0 * (s._lid_last.surf.T_s - 1000.0))
    assert mean == pytest.approx(np.trapezoid(line, times) / sol.t[-1], rel=1.0e-9)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['cvode', 'radau'])
def test_a_short_step_at_a_large_age_is_a_step(method):
    """At 1e7 yr the 5.6e-6 yr to the limit of a 1 m lid are 3000 times the spacing of the ages:
    the call ends at 1006 K with the heat between the fluxes at 1000 K and at 1006 K. CVODE finds a
    limit to 100 of these spacings, here 0.2 K."""
    s, flux = _warming_lid(method, 1.0, age=1.0e7)
    s.solve()
    sol = s.solution
    years = sol.t[-1] - sol.t[0]
    assert sol.lid_surface_stop
    assert 1000.0 < years / np.spacing(1.0e7) < 5000.0
    assert s.get_state().lid_T_surface == pytest.approx(1006.0, abs=0.2)
    lost = sol.energy_integrals['F_int']
    mean = -lost / (s._lid_area * SECS_PER_YEAR * years)
    assert flux + 1.0 < mean < flux + 29.0
    assert lost == pytest.approx(sol.energy_integrals['state_heat'], rel=2.0e-3)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize(('age', 'depth'), [(1.0e9, 1.88), (1.0e9, 4.26), (4.5e9, 3.02)])
def test_the_heat_of_a_very_short_step_is_exact_to_some_spacings_of_the_age(age, depth):
    """The solver rounds the time of each of its steps to the spacing of the age, so the heat loss
    differs from the change of the state by the loss of up to about 40 spacings."""
    s, _ = _warming_lid('cvode', depth, age=age)
    s.solve()
    sol, heat = s.solution, s.solution.energy_integrals
    spacings = (sol.t[-1] - sol.t[0]) / np.spacing(age)
    assert sol.lid_surface_stop and 80.0 < spacings < 3000.0
    assert heat['F_int'] < 0.0
    assert abs(heat['F_int'] / heat['state_heat'] - 1.0) * spacings < 50.0


@needs_eos
def test_a_stop_without_time_is_refused():
    """At 1e8 yr the 4e-8 yr to the limit of a 0.1 m lid are 3 times the spacing of the ages: the
    solver changes the state and returns the start time, so no heat would be counted."""
    s, _ = _warming_lid('cvode', 0.1, age=1.0e8)
    with pytest.raises(es.LidRangeError, match='without a step in time'):
        s.solve()
    assert s.solution is None


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['cvode', 'radau'])
@pytest.mark.parametrize('reference', [1013.0, 994.0])
def test_a_start_outside_the_range_has_its_own_error_and_leaves_the_solver_as_it_was(
    method, reference
):
    """The surface starts at 1000 K, 1.28 percent below or 0.60 percent above the column. After the
    refusal the same solver without a range gives the bits of a solver that never had one."""

    def lid():
        s, flux = _warming_lid(method, 1.0)
        bc = s.parameters.boundary_conditions
        bc.surface_temperature = reference
        bc.outer_boundary_value = flux + 5.0 * (reference - 1000.0)  # the same line
        s.parameters.solver.end_time = 1.0e-4
        return s

    refused, free = lid(), lid()
    start, entropy = refused._lid_init, refused._S0.copy()
    with pytest.raises(es.LidRangeError, match='starts outside the temperature range'):
        refused.solve()
    assert refused.solution is None
    np.testing.assert_array_equal(refused._S0, entropy)
    assert start[0] == 1.0
    np.testing.assert_array_equal(refused._lid_init, start)
    assert (refused._lid_T_m0, refused._lid_side, refused._lid_seed) == (None, 0, 0.0)
    for s in (refused, free):
        s.parameters.boundary_conditions.open_surface_range = None
        s.solve()
        assert s.solution.t[-1] == pytest.approx(1.0e-4, rel=1.0e-12)
    np.testing.assert_array_equal(refused.solution.t, free.solution.t)
    np.testing.assert_array_equal(refused.solution.y, free.solution.y)


@needs_eos
@pytest.mark.parametrize('reference', [1012.0, 994.1])
def test_a_start_just_inside_the_range_is_accepted(reference):
    """1.19 percent below and 0.59 percent above the column are inside: the call takes a step."""
    s, flux = _warming_lid('cvode', 1.0)
    bc = s.parameters.boundary_conditions
    bc.surface_temperature = reference
    bc.outer_boundary_value = flux + 5.0 * (reference - 1000.0)
    s.solve()
    assert s.solution.lid_surface_stop
    limit = 1.006 * reference  # the surface warms
    assert s.get_state().lid_T_surface == pytest.approx(limit, abs=1.0e-5)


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
    assert sol.lid_cover == after == s.get_state().lid_weight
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
    """The surface moves by 0.03 K at the closure, and the default range has no limit."""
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

    check_open_surface_range((good, 30.0 * good), True)
    with pytest.raises(ValueError, match='open_surface_range'):
        check_open_surface_range((bad, good) if first else (good, bad), True)


@pytest.mark.parametrize('value', [0.01, (0.01,), (0.01, 0.01, 0.01), '12', (1.0, 0.1)])
def test_a_range_that_is_no_pair_of_shares_is_refused(value):
    """One number, another length, a text and a cooling to 0 K are no range."""
    from aragog.config.boundary import check_open_surface_range

    with pytest.raises(ValueError, match='open_surface_range'):
        check_open_surface_range(value, True)


def test_a_range_needs_the_open_part():
    """A range without the 4 fields of the open part, or without the reference temperature [K],
    has no surface that it limits; the error names both."""
    from aragog.config.boundary import check_lid_surface, check_open_surface_range

    check_open_surface_range(None, False)
    with pytest.raises(ValueError, match='open_surface_range needs the open-part fields'):
        check_open_surface_range((0.0125, 0.006), False)
    with pytest.raises(ValueError, match='and surface_temperature'):
        check_lid_surface(4, True, None, None, None, (1.0, 0.0, 100.0, 0.0), (0.0125, 0.006))


@pytest.mark.parametrize('reference', [0.0, -1.0, float('nan'), float('inf')])
def test_event_rejects_an_invalid_held_temperature(reference):
    """The fractional surface change needs a finite positive reference in K."""
    with pytest.raises(ValueError, match='surface_temperature'):
        LidEvents(SimpleNamespace(_lid_surface_range=lambda: (reference, None)), None)


def test_a_trial_state_below_zero_kelvin_is_outside_the_range():
    """A solver can try a state far beyond the limit, here at -150 K; the negative distance lets
    it find the earlier limit. A surface that is not finite stays an error."""
    surf = SimpleNamespace(T_s=-150.0)
    ev = LidEvents(
        SimpleNamespace(
            _lid_surface_range=lambda: (1500.0, (0.0125, 0.006)),
            _lid_last=SimpleNamespace(surf=surf),
        ),
        None,
    )
    assert ev.temperature_margin() == pytest.approx(0.0125 - 1.1, abs=1.0e-14)
    ev.surface = lambda *_: SimpleNamespace(margin=0.5)
    assert ev(0.0, np.ones(1)) == pytest.approx(1.1 - 0.0125, abs=1.0e-14)
    surf.T_s = float('inf')
    with pytest.raises(LidFluxError, match='finite'):
        ev.temperature_margin()


@pytest.mark.parametrize('temperature', [1400.0, 1520.0])
def test_endpoint_beyond_the_temperature_range_is_rejected(monkeypatch, temperature):
    """A completed segment cannot skip the stop at 1481.25 K or at 1509 K."""
    ev = LidEvents(
        SimpleNamespace(
            _lid_surface_range=lambda: (1500.0, (0.0125, 0.006)),
            _lid_last=SimpleNamespace(surf=SimpleNamespace(T_s=temperature)),
        ),
        None,
    )
    monkeypatch.setattr(ev, 'surface', lambda *args: SimpleNamespace(margin=0.5, w=0.3))
    completed = OptimizeResult(status=0, t=np.array([0.0, 1.0]), y=np.ones((1, 2)))
    with pytest.raises(LidFluxError, match='temperature range') as caught:
        ev.advance(
            lambda *args: completed, 0.0, np.ones(1), 1.0, SimpleNamespace(close=lambda: None)
        )
    assert type(caught.value) is LidFluxError


@pytest.mark.parametrize(
    ('change', 'error'),
    [
        (-0.0126, 'range'),
        (-0.0125, 'range'),
        (0.006, 'range'),
        (0.0061, 'range'),
        (np.nan, 'finite'),
        (0.0, None),
    ],
)
def test_a_start_outside_the_range_has_the_error_class_of_a_refused_lid(change, error):
    """The caller can take a new column of the atmosphere after a refused call, so a start 1.25
    percent colder or 0.6 percent warmer than the column, or beyond, is no fault of the input."""
    solver = SimpleNamespace(
        _lid_surface_range=lambda: (1500.0, (0.0125, 0.006)),
        _lid_last=SimpleNamespace(surf=SimpleNamespace(T_s=1500.0 * (1.0 + change))),
        _lid_seed=0.3,
    )
    ev = LidEvents(solver, None)
    ev.surface = lambda *_: SimpleNamespace(margin=0.5, w=0.3, side=-1)
    refusal = pytest.raises(LidFluxError, match=error)
    with nullcontext() if error is None else refusal as caught:
        ev.start(0.0, np.ones(1))
    assert solver._lid_side == -1
    if error:  # a surface that is not finite is no case for a call without the range
        assert type(caught.value) is (es.LidRangeError if error == 'range' else LidFluxError)


@pytest.mark.parametrize(('spacings', 'refused'), [(99, True), (101, False)])
def test_a_stop_needs_a_step_of_100_spacings_of_the_solver_time(spacings, refused):
    """A solver that ends less than 100 spacings of its dimensionless time after the start can
    change the state in a time that the age does not resolve."""
    age = 1.5
    solver = SimpleNamespace(
        _lid_surface_range=lambda: (1500.0, (0.0125, 0.006)),
        _lid_last=SimpleNamespace(surf=SimpleNamespace(T_s=1509.0)),
    )
    ev = LidEvents(solver, None)
    ev.surface = lambda *_: SimpleNamespace(margin=0.5, w=0.3)
    end = age + spacings * np.spacing(age)
    segment = OptimizeResult(
        status=1, t=np.array([age, end]), y=np.ones((1, 2)), lid_handover=True
    )
    nodes = SimpleNamespace(close=lambda: None, add=lambda *_: None)
    refusal = pytest.raises(es.LidRangeError, match='without a step in time')
    with refusal if refused else nullcontext():
        res = ev.advance(lambda *_: segment, age, np.ones(1), 2.0, nodes)
        assert res.lid_surface_stop and res.t[-1] == end
