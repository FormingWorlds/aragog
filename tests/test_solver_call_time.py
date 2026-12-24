"""The integrators count time from the start of the call.

At 4.5e9 yr neighbouring floats are 9.5e-7 yr apart, more than the steps the solver takes at a
phase boundary. A call therefore gives the same result at each start time, while the decay heat,
the events and the returned times keep the absolute time.
"""

from __future__ import annotations

import math
import re
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as hst
from scipy.integrate import quad

from aragog.solver import energy_stream as st
from aragog.solver import entropy_solver as es
from tests.conftest import EOS_DIR, entropy_eos_copy, needs_eos

GYR = 4.5e9  # start time [yr] with a float spacing of 9.5e-7 yr
LENGTHS = (2.0**-6, 16.0)  # call lengths [yr] that add exactly to each start time
PATHS = ['radau', *(['cvode-fixed', 'cvode-rate', 'cvode-jax'] if es._CVODE_AVAILABLE else [])]


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


def _use(s, path):
    """Select the integrator path of ``s``; ``cvode-jax`` has the JAX callbacks of PROTEUS."""
    en = s.parameters.energy
    en.solver_method = path.split('-')[0]
    en.use_jax_jacobian = path == 'cvode-jax'
    en.phase_boundary_cap = 'fixed' if path == 'cvode-fixed' else 'rate'
    if en.use_jax_jacobian:
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs

        s.set_jax_cvode_factory(lambda scales, core_bc: _factory_rhs(s, None)[:2])
    s.keep_energy_trace = True
    return s


def _on_the_absolute_clock(s):
    """Let CVODE count time from 0 yr: the fault that the call clock removes. The right-hand
    side of ``s`` must not depend on time."""
    solve, t0 = s._solve_cvode, s.parameters.solver.start_time / s._build_nondim_scales().t_ref

    def shifted(start_time, end_time, nodes, tspan, **kw):
        res = solve(
            start_time=t0 + start_time,
            end_time=t0 + end_time,
            nodes=SimpleNamespace(add=lambda t, y: nodes.add(t - t0, y)),
            tspan=t0 + tspan,
            **kw,
        )
        res.t = res.t - t0
        return res

    s._solve_cvode = shifted


def _mush(eos, path, start, length, S0, n_nodes=8, absolute=False):
    """Solve a mushy mantle over an energy_balance core, with a constant surface flux of
    1e5 W/m^2, from ``start``."""
    from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters

    p = _build_mushy_parameters(solver_method='cvode', n_nodes=n_nodes, end_time=start + length)
    p.solver.start_time = start
    p.solver.rtol = p.solver.atol = 1e-8
    p.energy.phi_step_cap = None
    bc = p.boundary_conditions
    bc.outer_boundary_condition, bc.outer_boundary_value = 4, 1.0e5
    bc.core_bc, bc.inner_boundary_condition = 'energy_balance', 1
    p.mesh.mixing_length_profile = 'constant'
    s = es.EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(S0[: s._n_stag])
    if S0.size > s._n_stag:
        s._S0 = S0.copy()  # with the CMB gradient an earlier call reached
    _use(s, path)
    if absolute:
        _on_the_absolute_clock(s)
    s.solve()
    return s


def _burst_start(eos, path, n_nodes):
    """The state after 2 yr of cooling, with the top cell then cooled at once by 50 J/kg/K."""
    from tests.test_phi_step_cap_armed_smoke import _pick_mushy_S

    S0 = np.full(n_nodes - 1, _pick_mushy_S(eos))
    y = _mush(eos, path, 0.0, 2.0, S0, n_nodes)._solution.y[:, -1].copy()
    y[n_nodes - 2] -= 50.0
    return y


@pytest.fixture
def step_times(monkeypatch):
    """The nondimensional times of the states CVODE accepts, in the order it reaches them."""
    seen, record = [], st.CallNodes.record
    monkeypatch.setattr(
        st.CallNodes, 'record', lambda c, t, y: (seen.append(float(t)), record(c, t, y))[1]
    )
    return seen


def _repeated(times):
    """Number of states whose time equals the largest time before it."""
    t = np.asarray(times)
    return int(np.count_nonzero(t[1:] == np.maximum.accumulate(t)[:-1]))


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', PATHS)
def test_a_restart_gives_the_same_bits_at_each_start_time(eos, path, step_times):
    """A call from the state a first call reached, with the top cell cooled at once by
    50 J/kg/K, gives the same end state, steps and step energies when it starts at 0, at the
    restart time and at 4.5e9 yr, and no 2 successive accepted steps have the same time."""
    n_nodes = 8 if path == 'radau' else 40
    y1, runs = _burst_start(eos, path, n_nodes), []
    for start in (0.0, 2.0, GYR):
        step_times.clear()
        s = _mush(eos, path, start, 3.0, y1, n_nodes)
        repeated = _repeated(step_times) if step_times else 0
        runs.append((start, s._solution, s.get_state(), repeated))
    assert path == 'radau' or len(step_times) > 50
    assert [repeated for *_, repeated in runs] == [0, 0, 0]
    _, zero, out0, _ = runs[0]
    assert np.abs(zero.y[:, -1] - y1).max() > 1e-3  # the call changes the state
    for _, sol, _, _ in runs:
        assert sol.status == 0
        np.testing.assert_array_equal(sol.y, zero.y)
        np.testing.assert_equal(sol.energy_integrals, zero.energy_integrals)
        assert sol.nfev == zero.nfev and sol.get('cvode_nst') == zero.get('cvode_nst')
    for start, sol, out, _ in runs:
        np.testing.assert_array_equal(sol.tau, zero.tau)
        np.testing.assert_array_equal(sol.t, start + sol.tau)
        assert np.all(np.diff(sol.tau) > 0) and sol.tau[0] == 0.0
        assert out.time == sol.t[-1] == pytest.approx(start + 3.0, rel=1e-15)
        assert out.dt_actual == out0.dt_actual == zero.tau[-1]
        if path != 'radau':
            np.testing.assert_array_equal(sol.energy_trace[0], start + sol.trace_tau)
        if path in ('cvode-rate', 'cvode-jax'):
            assert sol.segments == [(start + t, *rest) for t, *rest in zero.segments]


@needs_eos
@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='requires sundials4py')
def test_a_burst_of_short_steps_is_the_same_at_each_start_time(
    eos, step_times, validation_plot
):
    """The call of a mushy mantle whose top cell cools at once by 50 J/kg/K gives the end state
    of the call from 0 yr at each start time up to 4.5e9 yr, to the last bit. With the solver on
    the absolute clock the same call repeats times and ends more than 100 round-off spreads
    away from it, so the check would find a clock that counts from 0 yr."""
    starts, y0 = (1e5, 1e7, 1e8, 1e9, GYR), _burst_start(eos, 'cvode-jax', 60)
    result = {}

    def run(start, length, y, absolute=False):
        step_times.clear()
        s = _mush(eos, 'cvode-jax', start, length, y, 60, absolute)
        sol, e = s._solution, s._solution.energy_integrals
        assert sol.status == 0
        T = np.ravel(eos.temperature(s._P_stag_flat, sol.y[: s._n_stag, -1]))
        gap = (e['state_heat'] - e['F_int'] - e['F_cmb']) / abs(e['F_int'])
        t_ref = s._build_nondim_scales().t_ref
        t = np.array(step_times) * t_ref
        return SimpleNamespace(
            T=T, y=sol.y[:, -1], t=t, nst=sol.cvode_nst, rep=_repeated(t), gap=gap
        )

    rng = np.random.default_rng(1)
    for length in LENGTHS:
        zero = run(0.0, length, y0)
        ulps = [rng.integers(-2, 3, y0.size) * np.spacing(y0) for _ in range(3)]
        noise = max(np.abs(run(0.0, length, y0 + d).T - zero.T).max() for d in ulps)
        for start in starts:
            call, fault = run(start, length, y0), run(start, length, y0, absolute=True)
            np.testing.assert_array_equal(call.y, zero.y)
            assert (call.nst, call.rep, call.gap) == (zero.nst, 0, zero.gap)
            fault.dT = np.abs(fault.T - zero.T).max()
            result[length, start] = call, fault
            print(
                f'{length:g} yr from {start:.3g} yr: {fault.rep} of {fault.nst} steps repeat, '
                f'dT {fault.dT:.2e} K, noise {noise:.1e} K, '
                f'energy gap {call.gap:.6e} and {fault.gap:.6e}'
            )
        assert fault.rep > 100 and fault.dT > 100.0 * noise  # at 4.5e9 yr
        result[length] = noise

    def figure():
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(2, 1, figsize=(5.8, 6.0))
        call, fault = result[LENGTHS[0], GYR]
        for r, t0, label in (
            (fault, GYR, 'absolute time'),
            (call, 0.0, 'time from the call start'),
        ):
            t = np.maximum.accumulate(r.t - t0)[:260]
            a.semilogy(np.flatnonzero(t > 0.0), t[t > 0.0], label=label)
        a.set(xlabel='accepted step', ylabel='elapsed time [yr]')
        a.legend(fontsize='small', loc='lower right')
        for i, length in enumerate(LENGTHS):
            dT = [result[length, x][1].dT for x in starts]
            b.loglog(starts, dT, 'o-', color=f'C{i + 2}', label=f'after {length:.2g} yr')
            b.axhline(result[length], color=f'C{i + 2}', ls=':')
        b.set(xlabel='start time of the call [yr]', ylabel=r'largest $|\Delta T|$ [K]')
        b.set_ylim(1e-11, 0.1)
        b.legend(fontsize='small', loc='upper left')
        for ax in (a, b):
            ax.minorticks_off()  # they fill most of the file on log axes
        fig.tight_layout()
        return fig

    validation_plot(figure, 'solver_call_time_burst')


@needs_eos
@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.parametrize('path', PATHS)
def test_decay_heat_sets_the_absolute_time_of_an_entropy_cap(eos, path, caplog):
    """Without transport each cell obeys ``T dS = H(t) dt``, so the cap of 50 J/kg/K fires at the
    time when the decay heat since 4.5e9 yr equals ``int T dS`` of the coldest cell. The heat has
    a half-life of 1e3 yr: heating that counts from the call start overflows, and heating held
    at its value at the start gives an event more than 100 yr too early."""
    from aragog.parser import _Radionuclide
    from tests.test_entropy_solver_bc_dispatch_smoke import _build

    p = _build(
        core_bc='quasi_steady',
        outer_bc=4,
        inner_bc=2,
        n_nodes=5,
        end_time=GYR + 4e3,
        outer_bc_value=0.0,
    )
    p.solver.start_time, half_life, H0, S0, cap = GYR, 1e3, 6e-6, 3050.0, 50.0
    p.solver.rtol = p.solver.atol = 1e-8
    p.energy.conduction = p.energy.convection = False
    p.energy.radionuclides, p.energy.entropy_step_cap = True, cap
    p.radionuclides = [_Radionuclide('X', GYR - half_life, 1.0, 1.0, 2.0 * H0, half_life)]
    s = es.EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(S0)
    with caplog.at_level('INFO'):
        _use(s, path).solve()
    sol, out = s._solution, s.get_state()
    assert re.search(r'fired at t=4\.500e\+09 yr', caplog.text)

    def heat(P):  # int T dS [J/kg] of a cell from S0 to the cap
        T = lambda S: float(np.ravel(eos.temperature(np.array([P]), np.array([S])))[0])  # noqa: E731
        return quad(T, S0, S0 + cap, limit=200)[0]

    rate = math.log(2.0) / half_life
    q = min(heat(P) for P in s._P_stag_flat) / es.SECS_PER_YEAR
    tau = -math.log(1.0 - q * rate / H0) / rate
    frozen = q / H0  # the event time with the heating of the call start
    assert tau - frozen > 100.0
    assert sol.t[-1] == pytest.approx(GYR + tau, abs=1e-4 * tau)
    assert out.dt_actual == pytest.approx(tau, rel=1e-4) and out.time == sol.t[-1]
    mass = float(np.dot(np.ravel(s.evaluator.mesh.staggered_effective_density), s._volume_flat))
    released = mass * H0 * (1.0 - math.exp(-rate * tau)) / rate * es.SECS_PER_YEAR
    assert out.step_dE_Q_radio_cons_J == pytest.approx(released, rel=2e-3)


@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('path', [p for p in PATHS if p != 'cvode-jax'])
def test_the_lid_hands_over_at_its_absolute_time(eos, path):
    """A hand-over trigger at 4.5e9 + 0.4 yr merges the lid at that time; the 2 states of the
    merge are 2 nodes at the same time after the call start."""
    from tests.test_subgrid_lid_solver import _solver

    s = _solver(eos, end=GYR + 1.0)
    s.parameters.solver.start_time = GYR
    _use(s, path)
    s._lid_handover_armed = lambda: True
    s._lid_root_value = lambda t, y: -1.0 if y[-2] == 0.0 else t - (GYR + 0.4)
    s.solve()
    sol, out = s._solution, s.get_state()
    assert out.lid_handover_time == pytest.approx(GYR + 0.4, abs=4e-6)
    assert sol.t[-1] == GYR + 1.0 and np.all(sol.y[-2:, -1] == 0.0)
    merge = out.lid_handover_time - GYR
    assert np.count_nonzero(np.isclose(sol.trace_tau, merge, rtol=0, atol=2e-6)) >= 2
    assert np.count_nonzero(np.diff(sol.trace_tau) == 0.0) == 1
    if path == 'cvode-rate':
        assert [seg[0] for seg in sol.segments if seg[1] == 'lid'] == [out.lid_handover_time]


@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('path', [p for p in PATHS if p != 'cvode-jax'])
def test_a_table_guard_cut_keeps_both_times(eos, path):
    """A cell that leaves the EOS tables 1.5e-3 yr after 4.5e9 yr ends the result there; the
    duration stays exact below the float spacing of the absolute time."""
    from tests.test_subgrid_lid_solver import _solver

    s = _solver(eos, lid=False, end=GYR + 0.05, heating='bottom_cell')
    s.parameters.solver.start_time = GYR
    S = np.full(s._n_stag, 3050.0)
    S[0] = float(eos.S_max) - 0.02
    s.set_initial_entropy(S)
    _use(s, path).solve()
    sol, out = s._solution, s.get_state()
    assert sol.status == -1 and f't={GYR:.6e} yr' in str(sol.message)
    assert sol.t.size == sol.tau.size == sol.y.shape[1] >= 2
    np.testing.assert_array_equal(sol.t, GYR + sol.tau)
    assert 0.0 < out.dt_actual == sol.tau[-1] < 2e-3


@needs_eos
@pytest.mark.smoke
@pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='requires sundials4py')
def test_the_step_bound_error_holds_the_absolute_stop_time(eos):
    """A call from 1e9 yr that passes its step bound names a stop time inside the call."""
    from tests.test_phi_step_cap_armed_smoke import _pick_mushy_S
    from tests.test_subgrid_lid_solver import _solver

    s = _solver(eos, lid=False, end=1e9 + 100.0, S0=_pick_mushy_S(eos))
    s.parameters.solver.start_time, s.parameters.solver.max_steps_per_call = 1e9, 20
    with pytest.raises(es.AragogStepBoundError) as error:
        _use(s, 'cvode-fixed').solve()
    assert 1e9 < error.value.t_stop < 1e9 + 100.0


@pytest.mark.unit
@settings(max_examples=200, deadline=None)
@given(
    start=hst.floats(0.0, 1e10),
    steps=hst.lists(hst.floats(1e-12, 1e3), min_size=2, max_size=20),
    chunk=hst.integers(1, 8),
)
def test_the_node_stream_keeps_every_step_at_each_start_time(start, steps, chunk):
    """The nodes and their times after the call start do not depend on the start time, so the
    trapezoid weights do not either; the absolute time is the start time plus that time."""
    t_ref, got = 0.003168808781402895, {}
    t_nd = np.concatenate(([0.0], np.cumsum(steps)))
    old, st.CHUNK = st.CHUNK, chunk
    try:
        for t0 in (0.0, start):
            nodes = st.SolveNodes([], t_ref, np.ones(2), np.zeros(2), 2, keep=True, t_start=t0)
            for t in t_nd:
                nodes.add(float(t), np.array([t, 1.0]))
            nodes.close()
            (t_abs, y), _, tau = nodes.kept()
            np.testing.assert_array_equal(t_abs, t0 + tau)
            got[t0] = (tau, y)
    finally:
        st.CHUNK = old
    np.testing.assert_array_equal(got[start][0], got[0.0][0])
    np.testing.assert_array_equal(got[start][1], got[0.0][1])
    np.testing.assert_array_equal(got[0.0][0], np.unique(t_nd * t_ref))


@pytest.mark.unit
def test_a_callback_from_the_call_start_gets_the_absolute_time():
    """The wrapped callback gets the start time added, passes its other arguments on and returns
    the code of the callback; without a Jacobian there is nothing to wrap."""
    seen = []

    def callback(t, *args):
        seen.append((t, args))
        return 7

    assert es._from_call_start(callback, 3.0)(0.5, 'y', 'out') == 7
    assert seen == [(3.5, ('y', 'out'))]
    assert es._from_call_start(None, 3.0) is None
