"""CVODE runs of the step limit that follows the state: sudden change, fall, boundary jump, unchanged calls."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import assert_legend_clear, entropy_eos_copy, opaque_legend
from tests.test_phase_boundary_cap import _fake_rate, _solver, _step_ends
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


def _hold_between_events(s):
    """Disable rate updates between phase-boundary events."""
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


def _temperatures(eos, s):
    S = s._solution.y[: s._n_stag]
    return np.array([np.ravel(eos.temperature(s._P_stag_flat, x)) for x in S.T]).T


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.timeout(240, method='signal')
@pytest.mark.usefixtures('keep_energy_trace')
def test_steps_after_a_sudden_change_follow_the_closed_form_count(
    eos, validation_plot, stored_marks, limits_set
):
    """4,000 yr after a sudden change take 2,300 steps less than at 1 yr, with the same state.

    The limit is 1, 2, 4 and 8 yr up to 800, 1,600, 3,200 and 4,000 yr: 800 + 400 + 400 + 100
    steps in place of 4,000. Up to 800 yr both runs are equal bit by bit. From 800 yr on the
    temperatures agree with 1 yr steps at rtol 1e-9 to 1e-5 K at every output time and at each
    raise, the accepted error of a call after a sudden change. The solver lowers a raised limit by
    1e-6 while a step equals it. The surface loses the prescribed flux, 4 pi R^2 F dt, and the
    heat of the call closes as well as with 1 yr steps.
    """
    S, end = _suddenly_cooled(eos, 1e4), 4000.0
    new, old, ref = (_column(eos, S, end, 1e4) for _ in range(3))
    for s in (old, ref):
        _hold_between_events(s)
    ref.parameters.solver.rtol = 1e-9
    seen = []
    for s in (new, old, ref):  # tight Newton solves, so that the limit sets the step
        s.set_cvode_newton_options(
            nonlin_conv_coef=1e-4, lsetup_frequency=1, jac_eval_frequency=50
        )
        limits_set.clear()
        s.solve()
        seen.append(np.array(limits_set))
    log = new._solution.segments
    assert [n for _, n, _ in log] == ['start', 'rate', 'rate', 'rate']
    times = [t for t, _, _ in log]
    np.testing.assert_allclose(times, [0.0, 800.0, 1600.0, 3200.0], rtol=0.0, atol=1e-3)
    np.testing.assert_allclose([h for _, _, h in log], [1.0, 2.0, 4.0, 8.0], rtol=1e-6)
    assert [x.size for x in seen[1:]] == [1, 1]  # 1 yr limit: set once
    top = seen[1][0] * np.array([1.0, 2.0, 4.0, 8.0])
    lower = 1.0 - seen[0] / top[np.searchsorted(top, seen[0] * (1.0 - 1e-5))]
    assert set(np.round(lower * 1e6)) == {0, 1} and lower.max() < 1.1e-6
    assert lower[seen[0] < 1.5 * top[0]].max() < 1e-9  # only a raised limit is lowered
    saved = old._solution.cvode_nst - new._solution.cvode_nst
    assert old._solution.cvode_nst >= end and saved == pytest.approx(2300, rel=0.02)

    T_ref, error = _temperatures(eos, ref), {}
    for name, s in (('new', new), ('old', old)):  # a raise adds an output time to 'new'
        shared, i, j = np.intersect1d(s._solution.t, ref._solution.t, return_indices=True)
        assert shared.size >= ref._solution.t.size - 1 and shared[-1] == end
        error[name] = shared, np.abs(_temperatures(eos, s)[:, i] - T_ref[:, j]).max(axis=0)
        assert error[name][1][shared >= 800.0].max() < 1e-5
    t, y = ref._solution.energy_trace  # its steps, at most 1 yr apart: linear in between
    T_new = _temperatures(eos, new)
    for raised in times[1:]:
        i = int(np.abs(new._solution.t - raised).argmin())
        S_at = [np.interp(raised, t, row) for row in y[: ref._n_stag]]
        dT = T_new[:, i] - np.ravel(eos.temperature(ref._P_stag_flat, S_at))
        assert new._solution.t[i] == pytest.approx(raised) and np.abs(dT).max() < 1e-5
    first = old._solution.t < 800.0  # no raise yet: the same steps, bit by bit
    np.testing.assert_array_equal(
        new._solution.y[:, new._solution.t < 800.0], old._solution.y[:, first]
    )
    assert np.abs(T_ref[:, -1] - T_ref[:, 0]).max() > 1e-2  # the call did change the state
    out = [s.get_state() for s in (new, old)]
    miss = [
        abs(o.step_dE_state_heat_J / (o.step_dE_F_int_J + o.step_dE_F_cmb_J) - 1) for o in out
    ]
    radius = float(np.ravel(new.evaluator.mesh.basic.radii)[-1])
    loss = -4.0 * np.pi * radius**2 * 1e4 * end * es.SECS_PER_YEAR
    assert [o.step_dE_F_int_J for o in out] == pytest.approx([loss] * 2, rel=1e-12)
    # BDF of order 1 errs by dt / 2 |d ln(sum m T) / dt| in the heat; dt is at most 1 yr
    heat = old._mass_flat @ _temperatures(eos, old)[:, [0, -1]]
    order_1 = 0.5 * abs(heat[1] / heat[0] - 1.0) / end
    print('heat error, growing limit and 1 yr steps', *miss, 'order 1', order_1)
    assert order_1 == pytest.approx(1.54e-7, rel=0.02)
    assert miss[1] < 1.05 * order_1 and miss[0] < miss[1] + 1e-8

    at = [*np.linspace(1.0, end - 10.0, 45), *(t + d for t in times[1:] for d in (-9, 9))]
    data = {}
    for name, s in (('old', old), ('new', new)):
        ends, (x, dT) = _step_ends(s), error[name]
        some = np.unique(np.searchsorted(ends[:-1], at))
        data[f'{name}_step'] = ends[some], np.diff(ends)[some - 1]
        data[f'{name}_error'] = x[x > 0], np.maximum(dT[x > 0], 1e-12)
    marks = stored_marks('rate_cap_steps_after_a_change', data)

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(2, 1, figsize=(5.4, 5.2), sharex=True)
        for name, label, color in (
            ('old', '1 yr limit', 'C0'),
            ('new', 'limit follows the state', 'C1'),
        ):
            top.plot(*marks[f'{name}_step'], color=color, label=label)
            low.plot(*marks[f'{name}_error'], color=color)
        x = np.linspace(0.0, end, 61)
        text = plt.rcParams['text.color']
        top.plot(
            x, np.maximum(x / 400.0, 1.0), ':', color=text, label='largest permitted limit'
        )
        low.axhline(1e-5, ls='--', lw=0.8, color=text, label='tolerance')
        top.set(ylabel='step [yr]', yscale='log', xlim=(0.0, end), ylim=(0.3, 300.0))
        low.set(ylabel='error in T [K]', xlabel='time [yr]', yscale='log')
        low.set_ylim(1e-10, 1e-2)
        opaque_legend(top, loc='upper left')
        opaque_legend(low, loc='upper right')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'rate_cap_steps_after_a_change')


def _cooling(fast, width):
    """Prescribed loss rate [J/kg/K/yr], 0.001 and then ``fast`` from T_FAST on, and its integral."""

    def rate(t):
        up = 0.5 * fast * (1.0 + np.tanh((t - T_FAST) / width))
        return _initial_cooling(t) + up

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


def _prescribed(
    eos, monkeypatch, rate, end, share=np.ones_like, above=200.0, boundary='solidus', tol=None
):
    """Solver ``above`` J/kg/K over ``boundary`` whose cells lose ``rate(t) share(S - S_b)``."""
    s = _solver(eos, 'rate', end_time=end, tol=tol)
    S_b = np.ravel(getattr(eos, f'{boundary}_entropy')(s._P_stag_flat))
    s.set_initial_entropy(S_b + above)
    _fake_rate(
        monkeypatch,
        s,
        lambda t, y: -rate(float(np.ravel(t)[0])) * share(np.ravel(y)[: s._n_stag] - S_b),
    )
    return s, S_b


@pytest.mark.physics_invariant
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
    """Share of the loss rate near a boundary: 0.05 at the boundary, 1 far from it, 5 J/kg/K wide."""
    return 1.0 - 0.95 / np.cosh(np.clip(x / 5.0, -300.0, 300.0)) ** 2


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.usefixtures('keep_energy_trace')
def test_no_step_jumps_over_a_zone_at_a_phase_boundary(
    eos, monkeypatch, validation_plot, stored_marks
):
    """A column crosses the solidus, or the liquidus, after its limit rose to 99 yr.

    From ``T_FAST`` on the column cools 1000 times faster, and it slows down 20 times in a zone
    of 5 J/kg/K at the boundary. Exact: the integral of dS / share(S) equals the integral of the
    loss rate. From four start distances the end state stays within 0.1 J/kg/K of it and the
    crossing within 0.05 yr, as when the limit only changes at a boundary. Without the fall and the
    events at the boundaries it depends on the start whether a step passes the zone in one
    stride; the state is then wrong by more than 30 J/kg/K, at each of the two boundaries.
    """
    end = T_FAST + 500.0
    rate, lost = _cooling(1.0, 5.0)
    times = np.linspace(T_FAST - 500.0, end, 100_001)

    def path(above):
        """Exact distance to the boundary [J/kg/K] at ``times``."""
        x = np.linspace(0.0, 600.0, 600_001)
        dt = 1.0 / _band(above - x)
        spent = np.concatenate(([0.0], np.cumsum(0.5 * (dt[1:] + dt[:-1]) * np.diff(x))))
        return above - np.interp(lost(times), spent, x)

    def runs(boundary, change=lambda s: s, starts=(170.0, 190.0, 210.0, 230.0)):
        """Per start: error of the end state [J/kg/K], of the crossing [yr], and the steps."""
        for above in starts:
            s, S_b = _prescribed(
                eos, monkeypatch, rate, end, _band, above=above, boundary=boundary, tol=1e-8
            )
            change(s).solve()
            assert s._solution.status == 0
            t, y = (np.asarray(v, dtype=float) for v in s._solution.energy_trace)
            S, exact = y[: s._n_stag] - S_b[:, None], path(above)
            assert exact[-1] < -20.0  # past the boundary and its zone
            at = np.array([np.interp(0.0, -row, t) for row in S])
            late = np.abs(at - np.interp(0.0, -exact, times)).max()
            yield np.abs(S[:, -1] - exact[-1]).max(), late, (t, S[0], exact)

    kept = {b: list(runs(b)) for b in ('solidus', 'liquidus')}
    for boundary, new in kept.items():
        for state, late, _ in new + list(runs(boundary, _hold_between_events, (200.0,))):
            assert state < 0.1 and late < 0.05
    _no_fall(monkeypatch)

    def blind(self, t, y, full=es._PhaseBoundarySegmentRoot.components):
        g = full(self, t, y)
        g[[n != 'rate' for n in self.names]] = 1.0
        return g

    monkeypatch.setattr(es._PhaseBoundarySegmentRoot, 'components', blind)
    jumps = {b: list(runs(b, starts=np.arange(160.0, 231.0, 10.0))) for b in kept}
    assert all(max(state for state, _, _ in jumps[b]) > 30.0 for b in jumps)

    def shown(t, S):
        i = np.unique(np.searchsorted(t, T_FAST + np.arange(-40.0, 450.0, 20.0)))
        return t[i] - T_FAST, S[i]

    data = {b: [shown(*r[b][-1][2][:2]) for r in (kept, jumps)] for b in kept}  # start 230
    marks, exact = stored_marks('rate_cap_crossing_after_a_raise', data), path(230.0)

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(5.4, 6.2), sharex=True)
        for ax, boundary in zip(axes, kept):
            ax.plot(
                times[::400] - T_FAST, exact[::400], '-', lw=1.0, color='C0', label='integral'
            )
            for (t, S), mark, color, label in zip(
                marks[boundary],
                'os',
                ('C1', 'C2'),
                ('limit follows the state', 'no fall and no events'),
            ):
                ax.plot(t, S, mark, ms=4, color=color, label=label)
            ax.axhline(0.0, ls='--', lw=0.8, color=plt.rcParams['text.color'])
            ax.set(ylabel=rf'$S - S_\mathrm{{{boundary[:3]}}}$ [J/kg/K]')
            ax.set(xlim=(-50, 450), ylim=(-150, 300))
            ax.minorticks_off()
        axes[1].set_xlabel('time since the cooling speeds up [yr]')
        opaque_legend(axes[0], loc='upper right')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'rate_cap_crossing_after_a_raise')


def _runs(eos, core_bc, end, flux, S0):
    """Solve from S0 with and without limit updates between events."""
    for change in (lambda s: s, _hold_between_events):
        s = change(_column(eos, S0, end, flux, core_bc))
        s.solve()
        yield s._solution


@pytest.mark.parametrize('core_bc', ['quasi_steady', 'energy_balance'])
def test_a_call_that_starts_at_90_yr_or_more_is_unchanged(
    eos, monkeypatch, limits_set, core_bc
):
    """A slow start has no ``rate`` component: states, output times and segments are bit-equal.

    CVODE receives its largest step once per segment and never during a run.
    """
    armed = []
    arm = es._PhaseBoundarySegmentRoot.arm
    monkeypatch.setattr(
        es._PhaseBoundarySegmentRoot, 'arm', lambda self, x: armed.append(x) or arm(self, x)
    )
    new, old = _runs(eos, core_bc, 1000.0, 1.0, _pick_mushy_S(eos))
    assert new.segments[0][2] == 100.0 and not armed
    assert len(limits_set) == len(new.segments) + len(old.segments)
    np.testing.assert_array_equal(new.t, old.t)
    np.testing.assert_array_equal(new.y, old.y)
    assert new.segments == old.segments and new.cvode_nst == old.cvode_nst


def _initial_cooling(t):
    """Loss rate [J/kg/K/yr] of the start pulse and a slow cooling at time t [yr]."""
    return KICK * np.exp(-t / TAU) + 1e-3


def test_a_rate_that_permits_no_raise_leaves_the_run_unchanged(eos, monkeypatch, limits_set):
    """From 800 yr on the time permits a raise, but the cooling is then too fast for it.

    The rate cap is read at each step from there and never reaches 2 yr. The run is still equal
    bit by bit to the run without updates, with one largest step.
    """
    reads, sums = [], []
    cap = es._rate_phase_boundary_max_step
    monkeypatch.setattr(
        es,
        '_rate_phase_boundary_max_step',
        lambda *a, **kw: reads.append(cap(*a, **kw)) or reads[-1],
    )

    def rate(t):
        return _initial_cooling(t) + 10.0 * (1.0 + np.tanh(t - 799.0))

    for change in (lambda s: s, _hold_between_events):
        s, _ = _prescribed(eos, monkeypatch, rate, 802.0, above=190.0, tol=1e-8)
        limits_set.clear()
        change(s).solve()
        assert len(limits_set) == len(s._solution.segments) == 1
        sums.append(s._solution)
    assert len(reads) > 100 and 0.0 < min(reads) < max(reads) < 2.0
    np.testing.assert_array_equal(sums[0].t, sums[1].t)
    np.testing.assert_array_equal(sums[0].y, sums[1].y)


@pytest.mark.parametrize('cap, above', [(20.0, 600.0), (0.0, 350.0)])
def test_a_jump_of_the_rate_is_not_taken_for_another_event(eos, monkeypatch, cap, above):
    """At 900 yr the cooling jumps to 200 J/kg/K/yr, and the limit of 2 yr falls at once.

    ``rate`` passes zero by a jump, so another component is closest to zero there. An entropy
    cap of 20 J/kg/K must still end the call at 20 J/kg/K, after 0.0455 yr of fast cooling:
    20 = 10 of the start pulse + 0.9 + 200 dt. Without a cap the next segment is a fall.
    """

    def rate(t):
        return _initial_cooling(t) + 200.0 * (t >= 900.0)

    s, _ = _prescribed(eos, monkeypatch, rate, 900.1, above=above, tol=1e-8)
    s.parameters.energy.entropy_step_cap = cap
    nearest, fired = [], es._PhaseBoundarySegmentRoot.fired

    def spy(self, t, y, found=None):
        """Note the component closest to zero, then use the mask of CVODE."""
        nearest.append(fired(self, t, y))
        return fired(self, t, y, found)

    monkeypatch.setattr(es._PhaseBoundarySegmentRoot, 'fired', spy)
    s.solve()
    sol = s._solution
    names = [n for _, n, _ in sol.segments]
    assert names == ['start', 'rate', 'rate'] and sol.segments[2][0] == pytest.approx(900.0)
    assert nearest[1] != 'rate'
    if cap:
        assert np.abs(sol.y[:, -1] - sol.y[:, 0]).max() == pytest.approx(cap, abs=1e-3)
        assert sol.t[-1] == pytest.approx(900.0 + (cap - 10.9) / 200.0, abs=1e-4)
    else:
        assert sol.t[-1] == 900.1


@pytest.mark.parametrize('mode', ['fixed', 'rate'])
@pytest.mark.parametrize('tie', [False, True])
def test_a_step_cap_goes_before_the_hand_over_of_the_lid(eos, monkeypatch, mode, tie):
    """An entropy cap of 5 J/kg/K ends the call after ln(2) decay times of the start pulse.

    The lid root is 5e-7 below its zero, or it passes zero at the same time as the cap. In both
    cases the call must stop at the cap: a hand-over would let it run on to 1 yr.
    """
    s, _ = _prescribed(eos, monkeypatch, _initial_cooling, 1.0, above=600.0, tol=1e-8)
    s.parameters.energy.phase_boundary_cap = mode
    s.parameters.energy.entropy_step_cap = 5.0
    run, g = s._solve_cvode, np.zeros(1)

    def with_lid(**kw):
        """Add a lid root to the call; the cap must win on both paths."""
        roots = kw['phi_cap_rootfn']
        cap = getattr(roots, 'step_cap', roots)
        kw['lid_rootfn'] = lambda t, y: -g[0] if tie and not cap.evaluate(t, y, g) else -5e-7
        result = run(**kw)
        assert not result.lid_handover
        return result

    s._solve_cvode = with_lid
    s.solve()
    sol = s._solution
    assert (np.asarray(sol.cvode_roots)[[0, -1]] != 0).tolist() == [True, tie]
    assert sol.cap_label == 'entropy'
    assert np.abs(sol.y[:, -1] - sol.y[:, 0]).max() == pytest.approx(5.0, abs=1e-3)
    assert sol.t[-1] == pytest.approx(TAU * np.log(2.0), rel=1e-4)


def test_a_rate_root_is_no_hand_over_of_an_armed_lid(eos, monkeypatch):
    """The limit rises at 800 yr while a lid root is armed and far from its zero: no hand-over."""
    s, _ = _prescribed(eos, monkeypatch, _initial_cooling, 900.0, above=600.0, tol=1e-8)
    run, merged = s._solve_cvode, []

    def with_lid(**kw):
        """Add a lid root that never reaches zero."""
        result = run(**{**kw, 'lid_rootfn': lambda t, y: -0.5})
        merged.append(bool(result.lid_handover))
        result.lid_handover = False
        return result

    s._solve_cvode = with_lid
    s.solve()
    assert merged == [False, False] and s._solution.t[-1] == pytest.approx(900.0)
    assert [n for _, n, _ in s._solution.segments] == ['start', 'rate']
    # the start pulse permits less than 1 yr, the lower bound at an event
    assert [h for _, _, h in s._solution.segments] == pytest.approx([1.0, 2.0], rel=1e-6)


def _break_the_rate_estimate(monkeypatch, factor, when=lambda: True):
    """Multiply the cell mass that the rate cap reads by ``factor`` while ``when()`` holds."""
    rate_cap = es._rate_phase_boundary_max_step

    def broken(S, dSdt, S_liq, S_sol, mass, *args, **kw):
        return rate_cap(S, dSdt, S_liq, S_sol, mass * factor if when() else mass, *args, **kw)

    monkeypatch.setattr(es, '_rate_phase_boundary_max_step', broken)


def test_a_rate_that_fails_for_some_steps_keeps_the_raised_limit(eos, monkeypatch, caplog):
    """The cell mass has no value from 1,700 to 3,300 yr, after the raises to 2 and 4 yr.

    The limit stays 4 yr there, also at 3,200 yr where the time permits 8 yr. The first step
    after 3,300 yr raises it to 1/400 of the time.
    """
    last = [0.0]

    def rate(t):
        last[0] = t
        return _initial_cooling(t)

    s, _ = _prescribed(eos, monkeypatch, rate, 3400.0, above=600.0, tol=1e-8)
    _break_the_rate_estimate(monkeypatch, np.nan, lambda: 1700.0 < last[0] < 3300.0)
    with caplog.at_level('WARNING'):
        s.solve()
    times, names, limits = zip(*s._solution.segments)
    assert names == ('start', 'rate', 'rate', 'rate')
    assert s._solution.t[-1] == pytest.approx(3400.0)
    np.testing.assert_allclose(times, [0.0, 800.0, 1600.0, 3302.0], atol=2.01)
    np.testing.assert_allclose(limits, [1.0, 2.0, 4.0, times[3] / 400.0], rtol=1e-6)
    assert sum('max_step not raised' in m for m in caplog.messages) == 1


@pytest.mark.parametrize('broken', [np.nan, np.inf])
def test_a_rate_that_is_not_finite_gives_one_warning_per_place(
    eos, monkeypatch, caplog, broken
):
    """A cell mass without a value gives no rate estimate: 1 yr at the start and no raise at 800 yr.

    Each place warns once.
    """
    s, _ = _prescribed(eos, monkeypatch, _initial_cooling, 1000.0, above=600.0, tol=1e-8)
    _break_the_rate_estimate(monkeypatch, broken)
    with caplog.at_level('WARNING'):
        s.solve()
    assert s._solution.status == 0 and s._solution.t[-1] == 1000.0
    assert [h for _, _, h in s._solution.segments] == [1.0]
    for place in ('no finite rate); max_step 1 yr', 'no finite rate); max_step not raised'):
        assert sum(place in m for m in caplog.messages) == 1


def test_a_call_without_a_raise_never_changes_the_largest_step(eos, limits_set):
    """200 yr from a 1 yr limit: ``rate`` is armed but no raise is possible before 800 yr.

    The segment sets the limit once and matches the run with updates disabled bit for bit.
    """
    S = _suddenly_cooled(eos, 1e4, spin=20.0)
    limits_set.clear()
    runs = _runs(eos, 'energy_balance', 200.0, 1e4, S)
    new = next(runs)
    seen = limits_set.copy()
    old = next(runs)
    t_ref = new.segments[0][2] / seen[0]  # the first segment sets the time unit
    assert new.segments[0][2] == pytest.approx(1.0) and new.cvode_nst > 200
    np.testing.assert_allclose(np.multiply(seen, t_ref), [h for _, _, h in new.segments])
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
