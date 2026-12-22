"""CVODE runs of the step limit that follows the state: sudden change, fall, boundary jump, unchanged calls."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import entropy_eos_copy
from tests.test_phase_boundary_cap import _fake_rate, _solver
from tests.test_phi_step_cap_armed_smoke import (
    EOS_DIR,
    _build_mushy_parameters,
    _pick_mushy_S,
    needs_eos,
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(120),
    needs_eos,
    pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='sundials4py CVODE not installed'),
]

T_FAST = 42e3  # yr at which the prescribed cooling speeds up
KICK, TAU = 1e4, 1e-3  # start pulse [J/kg/K/yr], its decay time [yr]: 1 yr limit at the start


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


def _present(s):
    """Let ``s`` keep each limit until the next phase-boundary event (no ``rate_h``)."""
    run = s._solve_cvode_segments
    s._solve_cvode_segments = lambda **kw: run(**{**kw, 'rate_h': None})
    return s


def _column(eos, y0, end, flux, core_bc='quasi_steady'):
    """A column of the mushy fixture that loses ``flux`` [W/m2] at the surface."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=12, end_time=end)
    p.energy = dataclasses.replace(
        p.energy, phase_boundary_cap='rate', phi_step_cap=None, convective_threshold=0.0
    )
    p.boundary_conditions = dataclasses.replace(
        p.boundary_conditions,
        outer_boundary_condition=4,
        outer_boundary_value=flux,
        core_bc=core_bc,
    )
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(y0)
    return s


def _suddenly_cooled(eos, flux, spin=100.0, drop=5.0):
    """Mushy column after ``spin`` yr, with the top cell then ``drop`` J/kg/K colder."""
    s = _column(eos, _pick_mushy_S(eos), spin, flux)
    s.solve()
    S = s._solution.y[: s._n_stag, -1].copy()
    S[-1] -= drop
    return S


def _temperature(eos, s):
    return np.ravel(eos.temperature(s._P_stag_flat, s._solution.y[: s._n_stag, -1]))


def test_steps_after_a_sudden_change_follow_the_closed_form_count(eos):
    """2,000 yr after a sudden change take 700 steps less than at 1 yr, with the same end state.

    The limit is 1, 2 and 4 yr up to 800, 1,600 and 2,000 yr: 800 + 400 + 100 steps in place of
    2,000. Both runs share the short steps right after the change. The end temperatures agree
    with those at 1 yr steps to 1e-5 K, the accepted error of a call after a sudden change.
    """
    S = _suddenly_cooled(eos, 1e4)
    new, old = _column(eos, S, 2000.0, 1e4), _present(_column(eos, S, 2000.0, 1e4))
    for s in (new, old):  # tight Newton solves, so that the limit sets the step
        s.set_cvode_newton_options(
            nonlin_conv_coef=1e-4, lsetup_frequency=1, jac_eval_frequency=50
        )
        s.solve()
    log = new._solution.segments
    assert [n for _, n, _ in log] == ['start', 'rate', 'rate']
    np.testing.assert_allclose([t for t, _, _ in log], [0.0, 800.0, 1600.0], atol=1e-3)
    np.testing.assert_allclose([h for _, _, h in log], [1.0, 2.0, 4.0], rtol=1e-6)
    saved = old._solution.cvode_nst - new._solution.cvode_nst
    assert old._solution.cvode_nst >= 2000 and saved == pytest.approx(700, rel=0.02)
    assert np.abs(_temperature(eos, new) - _temperature(eos, old)).max() < 1e-5
    # the call did change the state by far more than this
    start = np.ravel(eos.temperature(new._P_stag_flat, S))
    assert np.abs(_temperature(eos, new) - start).max() > 1e-2


def _cooling(fast, width):
    """Prescribed loss rate [J/kg/K/yr], 0.001 and then ``fast`` from T_FAST on, and its integral."""

    def rate(t):
        up = 0.5 * fast * (1.0 + np.tanh((t - T_FAST) / width))
        return KICK * np.exp(-t / TAU) + 1e-3 + up

    def lost(t):
        ln = np.logaddexp(x := (t - T_FAST) / width, -x) - T_FAST / width
        return KICK * TAU * -np.expm1(-t / TAU) + 1e-3 * t + 0.5 * fast * (t + width * ln)

    return rate, lost


def _no_fall(monkeypatch):
    """Take the fall out of ``_StepLimit``: a raised limit then holds until the next event."""

    def component(self, t, y, full=es._StepLimit.component):
        H, self.H = self.H, self.now
        try:
            return full(self, t, y)
        finally:
            self.H = H

    monkeypatch.setattr(es._StepLimit, 'component', component)


def _prescribed(eos, monkeypatch, rate, end, share=np.ones_like, above=200.0):
    """Solver ``above`` J/kg/K over its solidus whose cells lose ``rate(t) share(S - S_sol)``."""
    s = _solver(eos, 'rate', end_time=end)
    S_sol = np.ravel(eos.solidus_entropy(s._P_stag_flat))
    s.set_initial_entropy(S_sol + above)
    _fake_rate(
        monkeypatch,
        s,
        lambda t, y: -rate(float(np.ravel(t)[0])) * share(np.ravel(y)[: s._n_stag] - S_sol),
    )
    return s, S_sol


def test_the_limit_falls_when_the_cooling_speeds_up(eos, monkeypatch):
    """The limit rises to 99 yr, then halves four times while the loss rate grows thousands of times.

    Outside the stiff zone the rate cap is 0.1 (S - S_sol) / |dS/dt|, known in closed form here.
    Without the fall the 99 yr limit holds until the column has lost half of its distance to the
    solidus, where it is more than 10 times too long.
    """
    above, end = 600.0, T_FAST - 40.0
    rate, lost = _cooling(15.0, 100.0)

    def state_limit(t):
        return 0.1 * (above - lost(t)) / rate(t)

    s, S_sol = _prescribed(eos, monkeypatch, rate, end, above=above)
    s.solve()
    log = s._solution.segments
    limits = [h for _, _, h in log]
    assert [n for _, n, _ in log[:12]] == ['start'] + ['rate'] * 11
    np.testing.assert_allclose(limits[:8], [1, 2, 4, 8, 16, 32, 64, 99], rtol=1e-6)
    np.testing.assert_allclose(limits[8:12], 99.0 / 2.0 ** np.arange(1, 5), rtol=1e-5)
    np.testing.assert_allclose(
        limits[8:12], [state_limit(t) for t, _, _ in log[8:12]], rtol=5e-3
    )
    np.testing.assert_allclose(
        s._solution.y[: s._n_stag, -1], S_sol + above - lost(end), atol=0.2
    )
    _no_fall(monkeypatch)
    s, _ = _prescribed(eos, monkeypatch, rate, end, above=above)
    s.solve()
    t, name, _ = s._solution.segments[8]
    assert name == 'progress' and 99.0 > 10.0 * state_limit(t)


def _band(x):
    """Share of the loss rate near the solidus: 0.05 at S_sol, 1 far from it, 5 J/kg/K wide."""
    return 1.0 - 0.95 / np.cosh(np.clip(x / 5.0, -300.0, 300.0)) ** 2


def test_no_step_jumps_over_a_zone_at_the_solidus(eos, monkeypatch):
    """The column slows down 20 times in a zone of 5 J/kg/K at the solidus; the run must see it.

    Exact: the integral of dS / share(S) equals the integral of the loss rate. Without the fall
    and the phase-boundary components, a step of 99 yr passes the zone in one stride and the
    entropy is wrong by more than 30 J/kg/K, the delay that the zone causes.
    """
    end = T_FAST + 500.0
    rate, lost = _cooling(1.0, 5.0)
    x = np.linspace(0.0, 600.0, 600_001)
    dt = 1.0 / _band(200.0 - x)
    path = np.concatenate(([0.0], np.cumsum(0.5 * (dt[1:] + dt[:-1]) * np.diff(x))))
    moved = float(np.interp(lost(end), path, x))
    assert moved > 250.0  # past the solidus and its zone

    def error(s, S_sol):
        s.solve()
        assert s._solution.status == 0
        return np.abs(s._solution.y[: s._n_stag, -1] - (S_sol + 200.0 - moved)).max()

    new = error(*_prescribed(eos, monkeypatch, rate, end, _band))
    s, S_sol = _prescribed(eos, monkeypatch, rate, end, _band)
    old = error(_present(s), S_sol)
    assert new < 0.5 and new < 1.5 * old

    _no_fall(monkeypatch)

    def blind(self, t, y, full=es._PhaseBoundarySegmentRoot.components):
        g = full(self, t, y)
        g[[n != 'rate' for n in self.names]] = 1.0
        return g

    monkeypatch.setattr(es._PhaseBoundarySegmentRoot, 'components', blind)
    assert error(*_prescribed(eos, monkeypatch, rate, end, _band)) > 30.0


def _runs(eos, core_bc, end, flux, S0):
    """The solutions of one call from ``S0`` with the new and the present code."""
    for change in (lambda s: s, _present):
        s = change(_column(eos, S0, end, flux, core_bc))
        s.solve()
        yield s._solution


@pytest.mark.parametrize('core_bc', ['quasi_steady', 'energy_balance'])
def test_a_call_that_starts_at_90_yr_or_more_is_unchanged(eos, monkeypatch, core_bc):
    """A slow start has no ``rate`` component: states, output times and segments are bit-equal."""
    armed = []
    arm = es._PhaseBoundarySegmentRoot.arm
    monkeypatch.setattr(
        es._PhaseBoundarySegmentRoot, 'arm', lambda self, x: armed.append(x) or arm(self, x)
    )
    new, old = _runs(eos, core_bc, 1000.0, 1.0, _pick_mushy_S(eos))
    assert new.segments[0][2] >= 90.0 and not armed
    np.testing.assert_array_equal(new.t, old.t)
    np.testing.assert_array_equal(new.y, old.y)
    assert new.segments == old.segments and new.cvode_nst == old.cvode_nst


def test_reading_the_rate_between_events_does_not_change_the_run(eos, monkeypatch):
    """dS/dt at every accepted step leaves the states bit-equal: the read has no side effect."""
    reads = []

    def read_only(self, t, y):
        reads.append(self.rate_h(t, y))
        return 1.0

    monkeypatch.setattr(es._StepLimit, 'component', read_only)
    new, old = _runs(eos, 'energy_balance', 200.0, 1e4, _suddenly_cooled(eos, 1e4, spin=20.0))
    assert len(reads) > 200 and min(reads) > 0.0
    np.testing.assert_array_equal(new.y, old.y)
    assert new.cvode_nst == old.cvode_nst


def test_the_rate_between_events_keeps_the_lid_state():
    """The read evaluates the lid at its own state and then restores the lid values of the solver."""
    from tests.test_subgrid_lid_jax_rhs import _lid_solver

    s = _lid_solver()
    s.parameters.energy.solver_method = 'cvode'
    S = np.full(s._n_stag, 3050.0)
    S[0] = float(s.entropy_eos.solidus_entropy(s._P_stag_flat[:1])[0]) + 50.0  # one mushy cell
    s.set_initial_entropy(S)
    seen, run = {}, s._solve_cvode_segments

    def spy(**kw):
        seen.update(kw)
        return run(**kw)

    s._solve_cvode_segments = spy
    s.solve()
    y = np.array(seen['y0'], dtype=float)
    y[-2:] *= 1.5
    before = {n: getattr(s, n) for n in ('_lid_y', '_lid_active', '_lid_last')}
    kept = before['_lid_y'].copy()
    assert seen['rate_h'](seen['start_time'], y) > 0.0
    for name, value in before.items():
        assert getattr(s, name) is value
    np.testing.assert_array_equal(s._lid_y, kept)
    seen['h_at'](seen['start_time'], y)  # the read at an event does move them
    assert s._lid_y is not before['_lid_y'] and not np.array_equal(s._lid_y, kept)
