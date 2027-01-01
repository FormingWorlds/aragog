"""Loss of a stable lid cover with a prescribed change of basal supply."""

from __future__ import annotations

import re
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from aragog import lid_balance
from aragog import surface_lid as lid
from aragog.lid_balance import LidFluxError
from aragog.solver import entropy_solver as es
from aragog.solver.entropy_solver import SECS_PER_YEAR
from aragog.solver.lid_events import LidEvents
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600)]

F, G = 1.95, 200.0
DURATION = 1.0e-8


def _ramp(monkeypatch, method, supply, depth=0.08, duration=DURATION):
    """Prescribe the basal flux in units of F, as a function of elapsed time fraction.

    Use a short interval [yr] to keep the layer close to the initial linear profile.
    The actual rates advance the entropy, thickness and heat.
    """
    s = _solver(
        entropy_eos_copy(EOS_DIR),
        outer=4,
        F_atm=F,
        thin=True,
        end=duration,
        lid_delta_on=0.02,
        surface_temperature=1400.0,
        open_skin_conductance=G,
        open_lid_flux=0.0,
        open_lid_conductance=0.0,
        open_surface_slope=0.5,
    )
    s.parameters.energy.solver_method = method
    s.parameters.energy.phase_boundary_cap = 'off'
    base = s._lid_T_sol
    s.parameters.boundary_conditions.surface_temperature = base - F / G
    s.set_initial_lid(depth, depth * s._lid_hv.profile_heat(0.0, base - 1.0, base))
    s.set_initial_entropy(s._lid_S_sol + 6.3)
    rhs = s._dSdt_single
    fraction = 0.0

    def timed(t, y):
        """Set the time of the external supply before each evaluation."""
        nonlocal fraction
        fraction = t / duration
        return rhs(t, y)

    monkeypatch.setattr(lid, 'mush_base_flux', lambda *args: F * supply(fraction))
    monkeypatch.setattr(s, '_dSdt_single', timed)
    return s


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize('method', ['cvode', 'radau'])
@pytest.mark.parametrize('side,ratio', [(-1, 1.374925289), (1, 2.463779591)])
def test_fold_keeps_the_thermal_state_and_both_flux_samples(monkeypatch, method, side, ratio):
    """An 80 mm layer reaches an extremum of the inverse supply law in either direction."""
    s = _ramp(monkeypatch, method, lambda u: 2 + side * (2 * u - 1))
    s.solve()
    sol = s.solution
    assert sol.status == 0
    assert sol.t[-1] == pytest.approx(DURATION, rel=1e-10, abs=0)
    (event,) = sol.lid_events
    t, before, after = event
    assert 2 + side * (2 * t / DURATION - 1) == pytest.approx(ratio, abs=2e-4)
    assert side * (before - after) > 0.8
    times, states = sol.energy_trace
    i, j = np.flatnonzero(times == t)
    assert j == i + 1
    np.testing.assert_array_equal(states[:, i], states[:, j])
    loss = -sol.energy_integrals['F_int'] / (s._lid_area * DURATION * SECS_PER_YEAR)
    assert 1.935 < loss < 1.951
    expected = []
    for k, time in enumerate(times):
        s._lid_side = side if k <= i else -side
        s._dSdt_single(time, states[:, k])
        face = s._lid_last.surface
        expected.append(face.open + face.w * face.lid)
    assert np.trapezoid(expected, times) / DURATION == pytest.approx(loss, abs=1.0e-12)
    jump = -0.013805206 if side < 0 else 0.012142419
    assert expected[j] - expected[i] == pytest.approx(jump, abs=2e-7)
    assert abs(sol.energy_integrals['state_heat'] / sol.energy_integrals['F_int'] - 1) < 0.01
    assert abs(sol.energy_integrals['solver_residual']) < 1.0e-6 * abs(
        sol.energy_integrals['F_int']
    )


@needs_eos
@pytest.mark.physics_invariant
def test_previous_cover_selects_the_stable_surface_when_the_solver_restarts(
    monkeypatch, caplog
):
    """At the same supply and heat, a saved closed lid follows the high-cover equilibrium. The
    log names the saved cover next to the one that the call takes."""
    caplog.set_level('INFO', logger='fwl.aragog')
    s = _ramp(monkeypatch, 'radau', lambda u: 2)
    y = s._S0.copy()
    s.set_initial_lid(*y[-2:], cover=1.0)
    s.solve()
    assert s.solution.lid_events == ()
    assert s.get_state().lid_weight > 0.99
    s.set_initial_lid(*y[-2:], cover=0.0)
    s.set_initial_entropy(y[:-2])
    s.solve()
    assert s.solution.lid_events == ()
    assert s.get_state().lid_weight < 0.01
    covers = re.findall(r'Lid cover at the call start (\S+), saved (\S+)', caplog.text)
    assert [round(float(c)) for pair in covers for c in pair] == [1, 1, 0, 0]


@needs_eos
@pytest.mark.physics_invariant
def test_the_structure_report_reads_the_surface_of_the_saved_cover(monkeypatch):
    """At a state with 2 stable covers the report takes the one that the next call starts from."""
    s = _ramp(monkeypatch, 'radau', lambda u: 2)
    y = s._S0.copy()
    seen = []
    for cover, side in ((0.0, -1), (1.0, 1)):
        s.set_initial_lid(*y[-2:], cover=cover)
        s.set_initial_entropy(y[:-2])
        seen.append(s._lid_surface_state()[1:])
        s._lid_side = side
        s._dSdt_single(0.0, s._S0)
        s._lid_side = 0
        np.testing.assert_array_equal(seen[-1], [s._lid_last.surf.T_s, s._lid_last.rates.F_top])
    assert seen[0][0] - seen[1][0] > 1.0e-3


@needs_eos
@pytest.mark.parametrize('place', ['start', 'fold'])
def test_a_surface_without_a_stable_cover_ends_the_call(monkeypatch, place):
    """The call stops at its start, or at the fold where a closed lid finds no open cover, with the
    error class of a refused lid. The start state stays, also for the next call."""
    s = _ramp(monkeypatch, 'cvode', lambda u: 2 if place == 'start' else 1 + 2 * u)
    s.set_initial_lid(*s._S0[-2:], cover=1.0)
    first, prior = s._S0.copy(), getattr(s, '_solution', None)
    found = lid_balance.held_surface

    def unstable(*args):
        """No side is stable at the start, or the open side has no stable cover."""
        surf, out = found(*args)
        return surf, out if place == 'fold' and args[-1] > 0 else out._replace(margin=-1.0)

    with monkeypatch.context() as patch:
        patch.setattr(lid_balance, 'held_surface', unstable)
        with pytest.raises(LidFluxError, match='No stable lid cover'):
            s.solve()
    np.testing.assert_array_equal(s._S0, first)
    assert s._solution is prior and s._lid_side == 0
    s.set_initial_lid(*first[-2:], cover=1.0)
    s.solve()
    assert s._solution.status == 0
    assert len(s._solution.lid_events) == (place == 'fold')


@pytest.mark.parametrize('margin', [0.0, -1.0e-9, np.nan])
def test_a_final_cover_beyond_a_fold_ends_the_call(margin):
    """An integrator that misses the root of a fold cannot return a cover beyond it. A cover
    exactly at the fold passes."""
    solver = SimpleNamespace(_lid_surface_range=lambda: (1500.0, None))
    events, seen = LidEvents(solver, None), []
    events.surface = lambda *state: seen.append(state) or SimpleNamespace(margin=margin, w=0.5)
    call = OptimizeResult(t=np.array([0.0, 1.0]), y=np.array([[3.0, 4.0]]), status=0)
    nodes = SimpleNamespace(close=lambda: None)
    refusal = pytest.raises(LidFluxError, match='beyond a fold')
    with nullcontext() if margin == 0.0 else refusal:
        assert events.advance(lambda *_: call, 0.0, call.y[:, 0], 1.0, nodes).lid_cover == 0.5
    assert [(t, *y) for t, y in seen] == [(1.0, 4.0)]  # the state at the end of the call


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('offset,count', [(-1.0e-7, 0), (1.0e-7, 1)])
def test_vanishing_jump_at_the_cusp(monkeypatch, offset, count):
    """The extrema coalesce where (n-1)^2 (G-k/d) = 4 n (p+k/d)."""
    n = 20 / np.log(10.0)
    ratio = 4 * n / (n - 1) ** 2
    depth = 4 * (1 + ratio) / (G - 0.5 * ratio)
    s = _ramp(monkeypatch, 'cvode', lambda u: 3 - 2 * u, depth=depth + offset)
    s.parameters.energy.phase_boundary_cap = 'rate'
    s.solve()
    assert s.solution.status == 0
    assert len(s.solution.lid_events) == count
    assert s.solution.lid_cover > 0.98
    for _, before, after in s.solution.lid_events:
        assert 0.0 < after - before < 0.005


@needs_eos
def test_event_limit_refuses_the_call_and_restores_the_branch(monkeypatch):
    """A refused fold must not move the saved state or the surface used by a retry."""
    from aragog.solver import lid_events

    s = _ramp(monkeypatch, 'cvode', lambda u: 1 + 4 * abs(u - 0.5))
    first = s._S0.copy()
    prior = getattr(s, '_solution', None)
    with monkeypatch.context() as limits:
        limits.setattr(lid_events, 'MAX_LID_EVENTS', 1)
        with pytest.raises(RuntimeError, match='More than 1 lid folds'):
            s.solve()
    np.testing.assert_array_equal(s._S0, first)
    assert s._solution is prior
    assert s._lid_side == 0
    s.solve()
    close, open_ = s.solution.lid_events
    assert 0.0 < close[0] < DURATION / 2 < open_[0] < DURATION
    assert close[1] < close[2] and open_[1] > open_[2]
    assert s.solution.lid_cover < 0.001


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('fraction', [0.7, 0.85])
def test_restore_on_either_side_of_a_fold(monkeypatch, side, fraction):
    """A new solver with the saved cover must follow the same branch as a second call."""

    def supply(u):
        """Return the instantaneous supply relative to the reference loss."""
        return 2 + side * (2 * u - 1)

    s = _ramp(monkeypatch, 'radau', supply)
    cut = fraction * DURATION
    s.parameters.solver.end_time = cut
    s.solve()
    saved = s.solution.y[:, -1].copy()
    cover = s.solution.lid_cover
    assert len(s.solution.lid_events) == int(fraction > 0.8)
    s.parameters.solver.start_time = cut
    s.parameters.solver.end_time = DURATION
    s.set_initial_entropy(saved[:-2])
    s.solve()
    assert len(s.solution.lid_events) == int(fraction < 0.8)
    other = _ramp(monkeypatch, 'radau', supply)
    other.parameters.solver.start_time = cut
    other.set_initial_lid(*saved[-2:], cover=cover)
    other.set_initial_entropy(saved[:-2])
    other.solve()
    assert other.solution.status == s.solution.status == 0
    assert other.solution.lid_events == s.solution.lid_events
    np.testing.assert_array_equal(other.solution.y[:, -1], s.solution.y[:, -1])
    assert other.solution.energy_integrals['F_int'] == s.solution.energy_integrals['F_int']


@needs_eos
def test_resume_validates_cover_before_changing_the_start(monkeypatch):
    """A bad cover cannot replace a live lid or select the branch of a handed-over lid."""
    from hypothesis import example, given, settings
    from hypothesis import strategies as st

    s = _ramp(monkeypatch, 'radau', lambda u: 2)

    @settings(max_examples=100, deadline=None)
    @given(st.one_of(st.floats(), st.sampled_from(['', True, False, '0', 0, 1, -1, 2])))
    @example(np.nan)
    @example(np.inf)
    @example(-np.inf)
    @example(True)
    @example(0.0)
    @example(1.0)
    def check(value):
        """Check valid fractions and reject the other scalar types and values."""
        prior = (s._lid_init, s._lid_start_cover)
        if type(value) in (float, int) and 0 <= value <= 1:
            s.set_initial_lid(*s._S0[-2:], cover=value)
            assert s._lid_start_cover == value
            if value:
                with pytest.raises(ValueError, match='cover'):
                    s.set_initial_lid(0.0, 0.0, cover=value)
            return
        with pytest.raises(ValueError, match='cover'):
            s.set_initial_lid(0.08, -1.5e7, cover=value)
        assert (s._lid_init, s._lid_start_cover) == prior

    check()


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
def test_the_column_keeps_its_heat_from_the_opening_until_the_remnant_is_gone(monkeypatch):
    """A cold lid of 10 m opens and hides below open melt. The heat of the cells and of the lid
    then follows the boundary powers, first while the lid lies outside the family of heat
    profiles, then until it has the smallest thickness."""
    years, depth = 230.0, 10.0
    s = _ramp(
        monkeypatch, 'cvode', lambda x: 1.0 + 1499.0 * min(1.0, x * years / 0.05), depth, years
    )
    base = s._lid_T_sol
    cold = depth * s._lid_hv.profile_heat(0.0, base - F * depth / 4.0, base)
    s.set_initial_lid(depth, cold, cover=1.0)
    s.solve()
    sol = s._solution
    ((opening, before, after),) = sol.lid_events
    assert before > 0.999 and after < 1.0e-9
    t, y = sol.energy_trace
    t, y = t[t >= opening], y[:, t >= opening]  # both states at the opening, on the open side
    T, H, power, outside = [], [], [], []
    area = s._lid_area
    for time, state in zip(t, y.T, strict=True):
        p = s._step_powers(float(time), state)
        ev = s._lid_last
        T.append(np.ravel(s.state.phase_staggered.temperature()).copy())
        H.append(ev.H_f)
        power.append((p[0] + p[1] + p[4] + p[5]) / area)
        outside.append(ev.surf.clipped != 0)

    def mean(x):
        """Values between the accepted states."""
        return 0.5 * (np.asarray(x)[1:] + np.asarray(x)[:-1])

    thickness, heat = y[-2:]
    mass = np.tile(s._mass_flat / area, (t.size - 1, 1))  # [kg/m²]
    mass[:, -1] *= 1.0 - mean(thickness) / s._lid_h_top
    cells = np.sum(mass * mean(T) * np.diff(y[: s._n_stag].T, axis=0), axis=1)
    gain = cells + np.diff(heat) - mean(H) * np.diff(thickness)
    miss = np.cumsum(gain - mean(power) * np.diff(t) * SECS_PER_YEAR)
    assert np.abs(miss).max() < 1.0e-3 * sol.lid_lost_heat
    assert thickness[0] > 9.9 and thickness[-1] == pytest.approx(s._lid_delta_lo, rel=0.01)
    assert t[1] == t[0] and sol.lid_remnant_nodes == np.sum(outside[1:]) > 20
    assert outside[0] and not outside[-1]
    end = t[np.flatnonzero(outside)[-1]]
    assert sol.lid_remnant_time == pytest.approx(end - opening, rel=0.01)
    assert sol.lid_lost_heat > 0.1 * abs(heat[0] - thickness[0] * heat[-1] / thickness[-1])
    assert (sol.lid_lost, sol.lid_remnant_heat) == (1, 0.0)  # the remnant is gone


def _remnant_beside_a_closed_lid(monkeypatch, method='cvode'):
    """A column whose cold lid of 10 m opens at 0.4 percent of 1 yr. The supply then falls to 5 F,
    where the remnant and a closed lid with the same heat are both stable, and has a second peak at
    0.9 yr."""
    peaks = 0.05, 0.9

    def supply(x):
        """Basal flux in units of F at the time x [yr]."""
        return 5.0 + 1495.0 * max(0.0, *(1.0 - abs(x - peak) / 0.05 for peak in peaks))

    s = _ramp(monkeypatch, method, supply, 10.0, 1.0)
    base = s._lid_T_sol
    cold = 10.0 * s._lid_hv.profile_heat(0.0, base - F * 10.0 / 4.0, base)
    s.set_initial_lid(10.0, cold, cover=1.0)
    return s


@needs_eos
@pytest.mark.physics_invariant
def test_the_number_of_calls_does_not_change_a_remnant_beside_a_closed_lid(monkeypatch):
    """The lid opens once in 1 yr, in 1 call, in 2 calls and in 4 calls with a restart before each.
    The start of a call does not close the remnant, so no call opens the lid and counts its cold
    heat again."""
    runs = []
    for calls in (1, 2, 4):
        s = _remnant_beside_a_closed_lid(monkeypatch)
        ages, folds, lost = np.linspace(0.0, 1.0, calls + 1), 0, 0.0
        for start, end in zip(ages[:-1], ages[1:], strict=True):
            s.parameters.solver.start_time, s.parameters.solver.end_time = start, end
            if start:
                y = s._solution.y[:, -1].copy()
                if calls == 4:
                    out = s.get_state()
                    s._solution = None
                    s.set_initial_lid(
                        *y[-2:], cover=out.lid_weight, remnant=out.lid_remnant_heat
                    )
                s.set_initial_entropy(y[: s._n_stag])
            s.solve()
            sol = s._solution
            folds, lost = folds + len(sol.lid_events), lost + sol.lid_lost_heat
            assert sol.lid_cover < 1.0e-3 and sol.lid_remnant_heat > 1.0e7
        runs.append((folds, lost, sol.y[-2, -1]))
    assert [run[0] for run in runs] == [1, 1, 1]
    np.testing.assert_allclose([run[1] for run in runs], runs[0][1], rtol=1.0e-3)
    np.testing.assert_allclose([run[2] for run in runs], runs[0][2], rtol=1.0e-2)


@needs_eos
@pytest.mark.physics_invariant
def test_the_structure_report_reads_the_surface_of_a_remnant(monkeypatch):
    """An update to the same structure keeps the warm surface of the open melt above a remnant,
    not the colder one of a closed lid with the same heat. The heat of the remnant comes from the
    solution or from the lid that a restart sets, and the report does not change the saved one."""
    s = _remnant_beside_a_closed_lid(monkeypatch)
    s.parameters.solver.end_time = 0.5
    s.solve()
    end = s._solution
    assert end.lid_cover < 1.0e-3 and end.lid_remnant_heat > 1.0e7
    s._lid_side = -1
    s._dSdt_single(end.t[-1], end.y[:, -1])
    surface = s._lid_last.surf.T_s
    assert s._lid_surface_state()[1] == pytest.approx(surface, abs=1.0e-9)
    assert s._lid_start_remnant == 0.0
    heat, end.lid_remnant_heat = end.lid_remnant_heat, 0.0  # only the set lid holds the heat
    s.set_initial_lid(*end.y[-2:, -1], cover=end.lid_cover, remnant=heat)
    assert s._lid_surface_state()[1] == pytest.approx(surface, abs=1.0e-9)
    assert s._lid_start_remnant == heat
    s._lid_side = 1
    s._dSdt_single(end.t[-1], end.y[:, -1])
    assert s._lid_last.surface.margin > 0.0 and s._lid_last.surf.T_s < surface - 1.0


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['cvode', 'radau'])
def test_a_failed_call_hands_its_remnant_to_the_next_call(monkeypatch, method):
    """A call opens a lid and then fails. The state that it keeps is the remnant with its heat, and
    the next call goes on from it."""
    s = _remnant_beside_a_closed_lid(monkeypatch, method)
    _failed_after(monkeypatch, s, 0.5)
    s.solve()
    failed = s._solution
    assert failed.status < 0 and 0.1 < failed.t[-1] <= 0.5 and len(failed.lid_events) == 1
    assert failed.lid_cover < 1.0e-3 and failed.get('lid_remnant_heat', 0.0) > 1.0e7
    monkeypatch.delattr(s, '_eos_table_failure')
    s.parameters.solver.start_time, s.parameters.solver.end_time = 0.5, 0.500001
    s.set_initial_entropy(failed.y[: s._n_stag, -1])
    s.solve()
    assert s._solution.lid_events == () and s._solution.lid_cover < 1.0e-3
    assert s._solution.lid_lost == 0


@needs_eos
@pytest.mark.physics_invariant
def test_a_cold_lid_that_opens_in_part_ends_the_call_with_its_own_error(monkeypatch):
    """4.67 J/kg/K above the solidus the floor weight is 0.88, so an open surface keeps a cover of
    0.12. A cold lid of 10 m opens to it, and no profile holds its heat there. The NumPy checks
    and the batch of the JAX functions give the same error, and the solver keeps the start."""
    from aragog.solver.energy_stream import EnergyQuadrature
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs

    s = _remnant_beside_a_closed_lid(monkeypatch)
    s.set_initial_entropy(s._lid_S_sol + 4.67)
    start = s._S0.copy()
    with pytest.raises(es.PartialLidError, match=r'misses the stored heat.* cover 0\.12'):
        s.solve()
    np.testing.assert_array_equal(s._S0, start)
    pytest.importorskip('jax')
    s._lid_side = -1
    s._dSdt_single(0.0, start)
    batch = _factory_rhs(s, s.jax_lid_params())[0].step_powers
    monkeypatch.setattr(s, '_cvode_step_powers_batch', batch)
    quad = EnergyQuadrature(s)
    quad.add(np.array([0.0, 0.1]), np.stack((start, start), axis=1))
    assert type(quad.errors['loop']) is es.PartialLidError


def _hot_call(monkeypatch, depth, colder):
    """A call that starts with a closed lid and gets a basal flux of 3e4 W/m².

    The call before ends with a lid of ``depth`` [m] that is linear, ``colder`` [K] at its surface
    than at its base, and conducts the surface flux. Returns the solver, the heat of this lid
    outside the profile of an open surface [J/m²] and the change of the 89 km top cell by it [K].
    """
    flux = 4.0 * colder / depth
    s = _solver(
        entropy_eos_copy(EOS_DIR),
        outer=4,
        F_atm=flux,
        n_nodes=40,
        end=1.0e-6,
        lid_delta_on=0.02,
        surface_temperature=1400.0,
        open_skin_conductance=G,
        open_lid_flux=0.0,
        open_lid_conductance=0.0,
        open_surface_slope=0.03,
    )
    s.parameters.energy.solver_method = 'cvode'
    s.parameters.energy.phase_boundary_cap = 'off'
    base, entropy = s._lid_T_sol, s._lid_S_sol + 6.3
    s.parameters.boundary_conditions.surface_temperature = base - colder
    cold = s._lid_hv.profile_heat(0.0, base - colder, base)
    warm = s._lid_hv.profile_heat(lid.LID_SHAPE_MIN, base - lid.LID_DT_MIN, base)
    s.set_initial_lid(depth, depth * cold, cover=1.0)
    s.set_initial_entropy(entropy)
    supply = 0.5 * flux
    monkeypatch.setattr(lid, 'mush_base_flux', lambda *args: supply)
    s.solve()
    assert s._solution.lid_cover > 0.999 and s._solution.lid_lost == 0
    supply = 3.0e4
    s.parameters.solver.start_time, s.parameters.solver.end_time = 1.0e-6, 2.0e-6
    s.set_initial_entropy(s._solution.y[: s._n_stag, -1])
    # the blend of the solid and melt tables has no heat of melting
    cp = float(s.entropy_eos.heat_capacity(s._P_stag_flat[-1], entropy))
    heat = depth * (warm - cold)
    return s, heat, heat * s._lid_area / (s._mass_flat[-1] * cp)


@needs_eos
@pytest.mark.physics_invariant
def test_the_loss_of_a_thin_closed_lid_is_counted(monkeypatch, caplog):
    """The heat of a lid of 4 m, 200 K colder at its surface, changes the top cell by 4 mK."""
    s, heat, kelvin = _hot_call(monkeypatch, 4.0, 200.0)
    s.solve()
    sol = s._solution
    assert sol.lid_cover < 1.0e-6 and sol.lid_lost == 1
    assert sol.lid_lost_heat == pytest.approx(heat, rel=0.02)
    assert kelvin == pytest.approx(0.0044, rel=0.05)
    assert 'a cold lid of 4' in caplog.text and 'of the heat lost in the call' in caplog.text


@needs_eos
@pytest.mark.physics_invariant
def test_the_loss_of_a_thick_closed_lid_ends_the_call_with_the_lid_kept(monkeypatch):
    """The heat of a lid of 10 km, 300 K colder at its surface, would change the top cell by
    17 K. The call ends, and the solver keeps the closed lid of the call before."""
    s, _, kelvin = _hot_call(monkeypatch, 1.0e4, 300.0)
    assert kelvin == pytest.approx(16.6, rel=0.05)
    before = s._solution
    with pytest.raises(RuntimeError, match=r'cold lid of 10000 m is lost.*; the limit is 5 K'):
        s.solve()
    assert s._solution is before
    assert before.lid_cover > 0.999 and before.y[-2, -1] == pytest.approx(1.0e4, rel=1.0e-6)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('cover', [None, 1.0, 0.5, 0.0, 'solution without a cover'])
def test_no_saved_cover_lets_a_thick_lid_pass_as_a_remnant(monkeypatch, cover):
    """A lid of 10 km that a caller sets with any cover or without one, or hands over in a
    solution without one, ends the call: the limit holds for its cold heat."""
    s, _, _ = _hot_call(monkeypatch, 1.0e4, 300.0)
    entropy, stored = s._solution.y[: s._n_stag, -1], s._solution.y[-2:, -1]
    if isinstance(cover, str):
        del s._solution['lid_cover']
    else:
        s.set_initial_lid(*stored, **({} if cover is None else {'cover': cover}))
    s.set_initial_entropy(entropy)
    with pytest.raises(es.LostLidError, match='a cold lid of 10000 m is lost'):
        s.solve()


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'depth, colder, supply', [(1.0e4, 300.0, 6.65e4), (4.0, 200.0, 4.43e4)]
)
def test_a_partly_open_lid_before_a_remnant_does_not_hide_its_loss(
    monkeypatch, caplog, depth, colder, supply
):
    """The lid is closed, has a cover near 0.3 under a black surface at a lower temperature, and
    is then a remnant below strongly heated melt. The lid of 10 km ends the call, and the one of
    4 m is counted with its heat."""
    s, heat, _ = _hot_call(monkeypatch, depth, colder)
    bc, time = s.parameters.boundary_conditions, s.parameters.solver
    held = bc.outer_boundary_value, bc.open_surface_slope
    bc.outer_boundary_value, bc.open_surface_slope = 0.7 * G * (colder + 5.0), 500.0
    monkeypatch.setattr(lid, 'mush_base_flux', lambda *args: supply)
    s.solve()
    before = s._solution
    assert before.lid_cover == pytest.approx(0.3, abs=0.05)
    assert (before.lid_lost, before.lid_remnant_nodes) == (0, 0)
    bc.outer_boundary_value, bc.open_surface_slope = held
    monkeypatch.setattr(lid, 'mush_base_flux', lambda *args: 3.0e4)
    time.start_time, time.end_time = 2.0e-6, 3.0e-6
    s.set_initial_entropy(before.y[: s._n_stag, -1])
    if depth > 1.0e3:
        with pytest.raises(es.LostLidError, match='a cold lid of 10000 m is lost'):
            s.solve()
        assert s._solution is before
        return
    s.solve()
    assert s._solution.lid_lost == 1
    assert s._solution.lid_lost_heat == pytest.approx(heat, rel=0.02)
    assert re.search(r'lost at t=2\.0+e-06 yr, after a cover of 0\.(2|3)', caplog.text)


@needs_eos
@pytest.mark.physics_invariant
def test_the_last_cover_without_the_open_part_reaches_the_next_call(monkeypatch):
    """Under a held surface temperature without the 4 open-part settings there is no fold to
    follow. The ledger keeps the cover of the last state, not the largest or the first one."""
    s = _ramp(monkeypatch, 'radau', lambda u: 0.8 + 0.4 * u)
    bc = s.parameters.boundary_conditions
    for name in ('lid_flux', 'surface_slope', 'skin_conductance', 'lid_conductance'):
        setattr(bc, f'open_{name}', None)
    s.reset()
    s.set_initial_lid(*s._S0[-2:], cover=1.0)
    s.set_initial_entropy(s._S0[:-2])
    s.solve()
    out = s.get_state()
    assert 0.05 < out.lid_weight < out.lid_weight_max - 0.05 < 0.95
    assert s._solution.lid_cover == out.lid_weight
    s.set_initial_entropy(s._solution.y[: s._n_stag, -1])
    assert s._lid_start_cover == out.lid_weight


def _failed_after(monkeypatch, s, kept):
    """End the next call of ``s`` as failed, with the states up to the time ``kept`` [yr]."""
    later = np.nextafter(kept, np.inf)
    monkeypatch.setattr(s, '_eos_table_failure', lambda sol, guard: (later, 'cut by the test'))


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['cvode', 'radau'])
@pytest.mark.parametrize('open_part', [True, False])
def test_a_failed_call_keeps_the_cover_of_its_last_state(monkeypatch, method, open_part):
    """The cover falls through the call. A call that fails gives the cover of the last state that it
    keeps, not the saved one and not the one of a state that it drops."""
    s = _ramp(monkeypatch, method, lambda u: 0.8 + 0.4 * u)
    if not open_part:
        bc = s.parameters.boundary_conditions
        for name in ('lid_flux', 'surface_slope', 'skin_conductance', 'lid_conductance'):
            setattr(bc, f'open_{name}', None)
        s.reset()
    start = s._S0.copy()
    s.set_initial_lid(*start[-2:], cover=1.0)
    s.set_initial_entropy(start[:-2])
    s.solve()
    last = s._solution.lid_cover
    _failed_after(monkeypatch, s, 0.5 * DURATION)
    s.set_initial_lid(*start[-2:], cover=1.0)
    s.set_initial_entropy(start[:-2])
    s.solve()
    failed = s._solution
    assert failed.status < 0 and failed.t[-1] <= 0.5 * DURATION
    state = failed.y[:, -1]
    s._lid_side, s._lid_seed = 0, 1.0
    s._dSdt_single(failed.t[-1], state)
    want = s._lid_weight_now()
    assert failed.lid_cover == pytest.approx(want, rel=1.0e-9)
    assert last < want - 1.0e-6 and want < 1.0 - 1.0e-7
    s.set_initial_entropy(state[:-2])
    assert s._lid_start_cover == failed.lid_cover


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('last', ['before', 'at', 'after'])
def test_a_call_that_fails_at_a_fold_keeps_the_side_of_its_last_state(monkeypatch, last):
    """A closed lid opens at a fold. The states before it have the closed cover. The state at the
    fold and those behind it have the open one, also where both covers are stable."""
    s = _ramp(monkeypatch, 'cvode', lambda u: 1 + 2 * u)
    s.set_initial_lid(*s._S0[-2:], cover=1.0)
    start = s._S0.copy()
    s.solve()
    ((age, closed, opened),) = s._solution.lid_events
    assert closed > opened + 0.1
    times = s._solution.t
    assert age in times
    ends = {'before': times[times < age].max(), 'at': age, 'after': times[times > age].min()}
    kept = ends[last]
    s.set_initial_lid(*start[-2:], cover=1.0)
    s.set_initial_entropy(start[:-2])
    _failed_after(monkeypatch, s, kept)
    s.solve()
    assert s._solution.status < 0 and s._solution.t[-1] == kept
    cover = closed if last == 'before' else opened
    assert s._solution.lid_cover == pytest.approx(cover, abs=0.1)


@needs_eos
@pytest.mark.physics_invariant
def test_a_failed_call_between_2_stable_covers_keeps_the_side_of_its_last_fold(monkeypatch):
    """The supply opens a closed lid and then falls. The kept state has an open and a closed
    stable cover, and the lid is on the open side since the fold."""
    s = _ramp(monkeypatch, 'cvode', lambda u: 3 - 4 * abs(u - 0.5))
    s.set_initial_lid(*s._S0[-2:], cover=1.0)
    start = s._S0.copy()
    s.solve()
    (opens, _, opened), (closes, _, closed) = s._solution.lid_events
    times = s._solution.t
    kept = times[(times > opens) & (times < closes)].max()
    s.set_initial_lid(*start[-2:], cover=1.0)
    s.set_initial_entropy(start[:-2])
    _failed_after(monkeypatch, s, kept)
    s.solve()
    assert s._solution.status < 0 and s._solution.t[-1] == kept
    cover, y = s._solution.lid_cover, s._solution.y[:, -1]
    side = {}
    for name, seed in (('open', opened), ('closed', closed)):
        s._lid_side, s._lid_seed = 0, seed
        s._dSdt_single(kept, y)
        side[name] = s._lid_weight_now()
    assert side['closed'] > side['open'] + 0.1
    assert cover == pytest.approx(side['open'], rel=1.0e-9)
    s._lid_side = 1  # the side after the second fold
    assert s._lid_of_failed_call(s._solution)[0] == pytest.approx(cover, rel=1.0e-9)
    assert s._lid_side == 1


@needs_eos
@pytest.mark.physics_invariant
def test_a_failed_call_without_a_lid_keeps_no_remnant(monkeypatch):
    """The lid of a call that starts with a remnant goes over to the mesh, and then the call fails.
    The state that it keeps has no lid, so it has no heat of a remnant."""
    s = _remnant_beside_a_closed_lid(monkeypatch)
    y = s._S0.copy()
    s.set_initial_lid(*y[-2:], cover=1.0e-6, remnant=5.0e7)
    s.set_initial_entropy(y[:-2])
    y[-2:] = 0.0
    failed = SimpleNamespace(t=np.array([0.5]), y=y[:, None], lid_events=())
    assert s._lid_start_remnant == 5.0e7
    assert s._lid_of_failed_call(failed) == (0.0, 0.0)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('saved, lost', [(0.0, 1), (0.5, 0), (1.0, 0), (2.0, 0)])
def test_a_remnant_of_the_call_before_is_not_counted_again(monkeypatch, saved, lost):
    """A remnant at the start with no heat saved is new. One that the last call or a restart
    gives with its heat, here in units of the heat that it has, adds only what it gains."""
    s, heat, _ = _hot_call(monkeypatch, 4.0, 200.0)
    state = s._solution.y[:, -1].copy()
    s.set_initial_lid(*state[-2:], cover=1.0e-6, remnant=0.0)
    s.set_initial_entropy(state[: s._n_stag])
    s.solve()
    full = s._solution.lid_remnant_heat
    assert full == pytest.approx(heat, rel=0.02)
    s.set_initial_lid(*state[-2:], cover=1.0e-6, remnant=saved * full)
    s.set_initial_entropy(state[: s._n_stag])
    s.solve()
    sol = s._solution
    assert sol.lid_lost == lost
    assert sol.lid_lost_heat == pytest.approx(max(1.0 - saved, 0.0) * full, abs=1e-9 * full)
    assert sol.lid_remnant_heat == pytest.approx(max(saved, 1.0) * full, rel=1.0e-9)
    s.set_initial_entropy(sol.y[: s._n_stag, -1])  # the next call reads it from the solution
    s.solve()
    assert (s._solution.lid_lost, s._solution.lid_cover <= 1.0e-3) == (0, True)
    assert s._solution.lid_lost_heat <= 1.0e-9 * full


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [0.99, 1.01])
def test_the_limit_of_a_lost_lid_is_5_kelvin_of_the_top_cell(monkeypatch, scale):
    """Two lids whose heat changes the real top cell by 4.95 and 5.05 K pass and end the call."""
    trial = _hot_call(monkeypatch, 1.0e3, 300.0)[-1]
    s, _, kelvin = _hot_call(monkeypatch, 1.0e3 * 5.0 * scale / trial, 300.0)
    assert kelvin == pytest.approx(5.0 * scale, rel=1.0e-9)
    if scale < 1.0:
        s.solve()
        assert s._solution.lid_lost == 1
        return
    with pytest.raises(RuntimeError, match=r'is lost.* 5\.0\d* K of the top cell'):
        s.solve()


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['cvode', 'radau'])
def test_a_call_of_length_zero_checks_the_heat_of_its_state(monkeypatch, caplog, method):
    """A closed surface without a profile for the stored heat is refused before any step. Over
    strongly heated melt the same lid is a cold remnant, which the output counts."""
    s = _ramp(monkeypatch, method, lambda u: 2)
    s.parameters.solver.end_time = s.parameters.solver.start_time
    entropy = s._S0[:-2].copy()
    s.set_initial_lid(0.08, -1.5e7, cover=1.0)
    s.set_initial_entropy(entropy)
    with pytest.raises(RuntimeError, match='misses the stored heat -15000000 J/m²'):
        s.solve()
    monkeypatch.setattr(lid, 'mush_base_flux', lambda *args: 100.0 * F)
    s.set_initial_lid(0.08, -1.5e7, cover=1.0)
    s.set_initial_entropy(entropy)
    s.solve()
    assert s._solution.lid_lost == 1
    assert (
        'a cold lid of 0.08 m is lost at t=0.000000e+00 yr, after a cover of 1' in caplog.text
    )
    assert 'inf' not in caplog.text
    s.set_initial_lid(0.08, -1.5e7, cover=0.0)
    s.set_initial_entropy(entropy)
    s.solve()
    out = s.get_state()
    assert out.lid_weight < 0.001 and out.lid_remnant_nodes == s._solution.t.size
    assert out.lid_weight_max == s._solution.lid_cover == out.lid_weight
    assert out.lid_remnant_time == 0.0 and 1.0e6 < out.lid_remnant_heat < 3.0e6


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['cvode', 'radau'])
def test_a_call_of_length_zero_checks_the_range_of_the_heat_table(monkeypatch, method):
    """A melt entropy outside the heat table of the lid has no heat: the call refuses the start
    state without the solid rheology too, and it keeps the state."""
    s = _ramp(monkeypatch, method, lambda u: 2)
    s.parameters.solver.end_time = s.parameters.solver.start_time
    first = s._S0.copy()
    table = s._lid_S_range
    monkeypatch.setattr(type(s), '_lid_S_range', (table[0], s._lid_S_sol))
    with pytest.raises(RuntimeError, match='outside the lid heat table'):
        s.solve()
    np.testing.assert_array_equal(s._S0, first)


@needs_eos
def test_a_structure_update_without_the_lid_reads_no_lid():
    """The last 2 entries of a gradient state are no lid, so a reset after a solve passes."""
    from tests.test_entropy_solver_bc_dispatch_smoke import _build

    p = _build(core_bc='gradient', outer_bc=1, inner_bc=2, n_nodes=10, end_time=0.01)
    s = es.EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR))
    s.initialize()
    s.set_initial_entropy(3050.0)
    s.solve()
    assert s._solution.status == 0 and s._solution.y.shape[0] == s._n_stag + 2
    s.reset()
    assert s.lid_structure_change == (0.0, 0.0)
    assert s._lid_surface_state() is None
