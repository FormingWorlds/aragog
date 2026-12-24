"""The integrators count time from the start of the call.

At 4.5e9 yr neighbouring floats are 9.5e-7 yr apart, more than the steps the solver takes at a
phase boundary. A call therefore gives the same result at each start time, while the decay heat,
the events and the returned times keep the absolute time.
"""

from __future__ import annotations

import json
import math
import platform
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad

from aragog.solver import energy_stream as st
from aragog.solver import entropy_solver as es
from tests.conftest import (
    EOS_DIR,
    assert_legend_clear,
    entropy_eos_copy,
    needs_eos,
    opaque_legend,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300), needs_eos]

GYR = 4.5e9  # start time [yr] with a float spacing of 9.5e-7 yr
BURST = Path(__file__).parent / 'validation/data/solver_call_time_burst.json'
LENGTHS = (2.0**-6, 16.0)  # call lengths [yr] that add exactly to each start time
NUMPY_PATHS = ['radau', *(['cvode-fixed', 'cvode-rate'] if es._CVODE_AVAILABLE else [])]
PATHS = [*NUMPY_PATHS, *(['cvode-jax'] if es._CVODE_AVAILABLE else [])]


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


def _use(s, path):
    """Select the integrator path of ``s``; ``cvode-jax`` has the JAX callbacks of PROTEUS.
    ``s.times`` holds the times [yr] that reach the NumPy rates and the JAX Jacobian."""
    en = s.parameters.energy
    en.solver_method = path.split('-')[0]
    en.use_jax_jacobian = path == 'cvode-jax'
    en.phase_boundary_cap = 'fixed' if path == 'cvode-fixed' else 'rate'
    dSdt, s.times = s._dSdt_single, {'rates': []}
    s._dSdt_single = lambda t, y: s.times['rates'].append(t) or dSdt(t, y)
    if en.use_jax_jacobian:
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs

        def factory(scales, core_bc):
            rhs, jac = _factory_rhs(s, None)[:2]
            called = s.times['jacobian'] = []
            return rhs, lambda t, *a: called.append(t * scales.t_ref) or jac(t, *a)

        s.set_jax_cvode_factory(factory)
    s.keep_energy_trace = True
    return s


def _on_the_absolute_clock(s):
    """Let CVODE count time from 0 yr: the fault that the call clock removes. The root function
    of the caps keeps the call clock; the right-hand side of ``s`` must not depend on time."""
    solve, t0 = s._solve_cvode, s.parameters.solver.start_time / s._build_nondim_scales().t_ref

    def shifted(start_time, end_time, nodes, tspan, phi_cap_rootfn=None, **kw):
        with pytest.MonkeyPatch.context() as patch:
            if phi_cap_rootfn is not None:
                roots = phi_cap_rootfn.evaluate
                patch.setattr(phi_cap_rootfn, 'evaluate', lambda t, *a: roots(t - t0, *a))
            res = solve(
                start_time=t0 + start_time,
                end_time=t0 + end_time,
                nodes=SimpleNamespace(add=lambda t, y: nodes.add(t - t0, y)),
                tspan=t0 + tspan,
                phi_cap_rootfn=phi_cap_rootfn,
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
    if not absolute:
        assert all(start <= min(t) <= start + length for t in s.times.values())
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
    """The nondimensional time of the start and of each step CVODE accepts, by (CVODE solve, step
    number). CVODE shows a step that passes an output first at the output time, then at its end."""
    seen, solvers, record, cvode = {}, [], st.CallNodes.record, es._cvode

    def create(*args, **options):
        solvers.append(cvode(*args, **options))
        return solvers[-1]

    def record_step(call, t, y):
        seen[len(solvers), solvers[-1].num_steps] = float(t)
        record(call, t, y)

    monkeypatch.setattr(es, '_cvode', create)
    monkeypatch.setattr(st.CallNodes, 'record', record_step)
    return seen


def _repeated(times):
    """Number of steps that end at the largest time before them."""
    t = np.asarray(times)
    return int(np.count_nonzero(t[1:] == np.maximum.accumulate(t)[:-1]))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', PATHS)
def test_a_restart_gives_the_same_bits_at_each_start_time(eos, path, step_times, caplog):
    """A call from the state a first call reached, with the top cell cooled at once by
    50 J/kg/K, gives the same end state, steps and step energies when it starts at 0, at the
    restart time and at 4.5e9 yr, and no 2 successive accepted steps have the same time."""
    n_nodes = 8 if path == 'radau' else 40
    y1, runs, logs = _burst_start(eos, path, n_nodes), [], []
    for start in (0.0, 2.0, GYR):
        step_times.clear()
        caplog.clear()
        with caplog.at_level('INFO'):
            s = _mush(eos, path, start, 3.0, y1, n_nodes)
        logs.append([m for m in caplog.messages if 'internal steps' in m])
        repeated = _repeated(list(step_times.values()))
        runs.append((start, s._solution, s.get_state(), repeated))
    assert path == 'radau' or len(step_times) > 50
    assert [repeated for *_, repeated in runs] == [0, 0, 0]
    assert len(logs[0]) == 1 and logs[0] == logs[1] == logs[2]  # with the step statistics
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


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='requires sundials4py')
def test_a_burst_of_short_steps_is_the_same_at_each_start_time(
    eos, step_times, validation_plot, request
):
    """The call of a mushy mantle whose top cell cools at once by 50 J/kg/K gives the end state
    of the call from 0 yr at each start time up to 4.5e9 yr, to the last bit. With the solver on
    the absolute clock the same call repeats times and ends more than 100 round-off spreads
    away from it, so the check would find a clock that counts from 0 yr. The figure shows the
    stored values of one platform, which ``--validation-plots`` measures again."""
    starts, y0 = (1e5, 1e7, 1e8, 1e9, GYR), _burst_start(eos, 'cvode-jax', 60)

    def run(start, length, y, absolute=False):
        step_times.clear()
        s = _mush(eos, 'cvode-jax', start, length, y, 60, absolute)
        sol, e = s._solution, s._solution.energy_integrals
        assert sol.status == 0
        T = np.ravel(eos.temperature(s._P_stag_flat, sol.y[: s._n_stag, -1]))
        gap = (e['state_heat'] - e['F_int'] - e['F_cmb']) / abs(e['F_int'])
        assert len(step_times) == sol.cvode_nst + 1  # each step and the start
        t = np.array(list(step_times.values())) * s._build_nondim_scales().t_ref
        return SimpleNamespace(
            T=T, y=sol.y[:, -1], t=t, nst=sol.cvode_nst, rep=_repeated(t), gap=gap
        )

    rng = np.random.default_rng(1)
    data = {'platform': f'{platform.system()} {platform.machine()}', 'call_clock': []}
    data |= {'columns': ['length', 'start', 'repeated', 'steps', 'dT', 'gap'], 'rows': []}
    for length in LENGTHS:
        zero = run(0.0, length, y0)
        ulps = [rng.integers(-2, 3, y0.size) * np.spacing(y0) for _ in range(3)]
        noise = max(np.abs(run(0.0, length, y0 + d).T - zero.T).max() for d in ulps)
        data['call_clock'].append([length, zero.nst, noise, zero.gap])
        for start in starts:
            call, fault = run(start, length, y0), run(start, length, y0, absolute=True)
            np.testing.assert_array_equal(call.y, zero.y)
            assert (call.nst, call.rep, call.gap) == (zero.nst, 0, zero.gap)
            dT = np.abs(fault.T - zero.T).max()
            data['rows'].append([length, start, fault.rep, fault.nst, dT, fault.gap])
        assert fault.rep > 100 and dT > 100.0 * noise  # at 4.5e9 yr
        if length == LENGTHS[0]:
            clocks = (fault.t - GYR, call.t)
            data['elapsed'] = [np.maximum.accumulate(t)[:260].tolist() for t in clocks]

    if request.config.getoption('validation_plots') is not None:
        lines = [f'{json.dumps(k)}: {json.dumps(v)}' for k, v in data.items()]
        BURST.write_text('{\n' + ',\n'.join(lines) + '\n}\n')
    stored = json.loads(BURST.read_text())
    assert [r[:2] for r in stored['rows']] == [r[:2] for r in data['rows']]

    def figure():
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(2, 1, figsize=(5.8, 6.0))
        labels = 'absolute time', 'time from the call start'
        for t, label in zip(np.array(stored['elapsed']), labels, strict=True):
            a.semilogy(np.flatnonzero(t > 0.0), t[t > 0.0], label=label)
        a.set(xlabel='accepted step', ylabel='elapsed time [yr]')
        opaque_legend(a, fontsize='small', loc='lower right')
        for i, (length, _, noise, _) in enumerate(stored['call_clock']):
            dT = [r[4] for r in stored['rows'] if r[0] == length]
            b.loglog(starts, dT, 'o-', color=f'C{i + 2}', label=f'after {length:.2g} yr')
            b.axhline(noise, color=f'C{i + 2}', ls=':')
        b.set(xlabel='start time of the call [yr]', ylabel=r'largest $|\Delta T|$ [K]')
        b.set_ylim(1e-11, 0.1)
        opaque_legend(b, fontsize='small', loc='upper left')
        for ax in (a, b):
            ax.minorticks_off()  # they fill most of the file on log axes
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'solver_call_time_burst')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('path', PATHS)
def test_decay_heat_sets_the_absolute_time_of_an_entropy_cap(
    eos, path, caplog, monkeypatch, request
):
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
    limit, rates = es._rate_phase_boundary_max_step, []  # dS/dt that sets the step limit
    monkeypatch.setattr(
        es,
        '_rate_phase_boundary_max_step',
        lambda S, dSdt, *a, **kw: rates.append(dSdt) or limit(S, dSdt, *a, **kw),
    )
    with caplog.at_level('INFO'):
        _use(s, path).solve()
    sol, out = s._solution, s.get_state()
    if path in ('cvode-rate', 'cvode-jax'):
        T0 = np.ravel(eos.temperature(s._P_stag_flat, np.full(s._n_stag, S0)))
        np.testing.assert_allclose(rates[0][:-1], H0 * es.SECS_PER_YEAR / T0, rtol=1e-6)
    assert path != 'radau' or sol.t_events[0][0] == sol.t[-1]
    assert re.search(r'fired at t=4\.500e\+09 yr', caplog.text)
    assert all(GYR <= min(t) <= sol.t[-1] for t in s.times.values())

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

    def figure():
        import matplotlib.pyplot as plt

        k = int(np.argmin([heat(P) for P in s._P_stag_flat]))  # the coldest cell stops the call
        dS = np.linspace(0.0, cap, 60)
        T = np.ravel(eos.temperature(np.full(60, s._P_stag_flat[k]), S0 + dS))
        H = H0 * es.SECS_PER_YEAR
        t = np.r_[0.0, np.cumsum(0.5 * (T[1:] + T[:-1]) * np.diff(dS))] / H  # at constant H0
        fig, ax = plt.subplots(figsize=(5.8, 3.8))
        ax.plot(sol.tau, sol.y[k] - S0, 'o', ms=4, zorder=3, label='solver')
        ax.plot(
            -np.log(1.0 - rate * t) / rate,
            dS,
            label=r'$\int T\,dS=\int H_0e^{-\lambda\tau}d\tau$',
        )
        ax.plot(t, dS, '--', label=r'$H$ held at $H_0$')
        ax.axhline(cap, ls=':', color='C3', label='entropy cap')
        ax.set(
            xlabel='time after the call start [yr]', ylabel=r'$\Delta S$ [J kg$^{-1}$ K$^{-1}$]'
        )
        opaque_legend(ax, fontsize='small', loc='lower right')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    if path == 'cvode-jax':
        request.getfixturevalue('validation_plot')(figure, 'solver_call_time_decay')


@pytest.mark.parametrize('path', NUMPY_PATHS)
def test_the_lid_hands_over_at_its_absolute_time(eos, path):
    """A hand-over trigger at 4.5e9 + 0.5 yr merges the lid at that time, with the energies of a
    trigger at 0.5 yr in a call from 0. The 2 states of the merge are 2 nodes at one time."""
    from tests.test_subgrid_lid_solver import _solver

    energies = []
    for start in (0.0, GYR):
        s = _solver(eos, end=start + 1.0)
        s.parameters.solver.start_time = start
        _use(s, path)
        s._lid_handover_armed = lambda: True
        s._lid_root_value = lambda t, y, at=start + 0.5: -1.0 if y[-2] == 0.0 else t - at
        s.solve()
        sol, out = s._solution, s.get_state()
        assert out.lid_handover_time == pytest.approx(start + 0.5, abs=4e-6)
        assert sol.t[-1] == start + 1.0 and np.all(sol.y[-2:, -1] == 0.0)
        merge = out.lid_handover_time - start
        assert np.count_nonzero(np.isclose(sol.trace_tau, merge, rtol=0, atol=2e-6)) >= 2
        assert np.count_nonzero(np.diff(sol.trace_tau) == 0.0) == 1
        np.testing.assert_array_equal(sol.energy_trace[0], start + sol.trace_tau)
        if path == 'cvode-rate':
            assert [g[0] for g in sol.segments if g[1] == 'lid'] == [out.lid_handover_time]
        energies.append([sol.energy_integrals[k] for k in ('F_int', 'F_cmb', 'state_heat')])
    np.testing.assert_allclose(energies[1], energies[0], rtol=1e-5)


@pytest.mark.parametrize(('heating', 'length'), [(1e-2, 0.0625), (100.0, 2.0**-18)])
@pytest.mark.parametrize('path', NUMPY_PATHS)
def test_a_table_guard_cut_keeps_the_states_before_it(eos, path, heating, length):
    """A cell heated at 0.01 or 100 W/kg leaves the EOS tables 1.5e-3 or 1.6e-7 yr after the
    call start, the second below the float spacing of the absolute time. The failed call keeps
    the same states before that point at 0 and at 4.5e9 yr and does not blame the start state."""
    from tests.test_subgrid_lid_solver import _solver

    runs = []
    for start in (0.0, GYR):
        s = _solver(eos, lid=False, end=start + length, heating='bottom_cell')
        s.parameters.solver.start_time = start
        s.parameters.energy.tidal_array = np.eye(1, 9).ravel() * heating
        s.initialize()
        S = np.full(s._n_stag, 3050.0)
        S[0] = float(eos.S_max) - 0.02
        s.set_initial_entropy(S)
        _use(s, path).solve()
        sol, message = s._solution, str(s._solution.message)
        assert sol.status == -1 and 'at the call start' not in message
        assert start == 0.0 or f't={GYR:.6e} yr' in message
        assert not {'energy_trace', 'energy_change', 'trace_tau'} & set(sol)
        np.testing.assert_array_equal(sol.t, start + sol.tau)
        assert s.get_state().dt_actual == (sol.tau[-1] if sol.t[-1] > start else 0.0)
        runs.append(sol)
    zero, late = runs
    np.testing.assert_array_equal(late.tau, zero.tau)
    np.testing.assert_array_equal(late.y, zero.y)
    if path != 'radau':  # whose first step can pass the table edge
        assert zero.tau.size > 1 and 0.0 < zero.tau[-1] < 1.6e-5 / heating


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core_bc', ['energy_balance', 'core_module'])
@pytest.mark.parametrize('path', NUMPY_PATHS)
def test_a_stop_below_the_float_spacing_keeps_its_result_and_its_checks(eos, path, core_bc):
    """An entropy cap that stops a call about 1e-7 yr after its start gives the same states, step
    energies and CMB closure check at 0 and at 4.5e9 yr, where its end rounds to the start time.
    ``dt_actual`` is then 0 and the status 1, an event without an advance that PROTEUS retries;
    with an armed EOS floor the call is refused and returns the start state."""
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build

    params, runs = CORE_MODULE_PARAMS if core_bc == 'core_module' else None, []
    for start, margin in ((0.0, 0.0), (GYR, 0.0), (GYR, 100.0)):
        s = _build(core_bc, eos, params, end_time=start + 1.0)
        bc, en = s.parameters.boundary_conditions, s.parameters.energy
        bc.outer_boundary_condition, bc.outer_boundary_value = 4, 1.0e6
        en.entropy_step_cap, en.eos_floor_margin = 2e-6, margin
        s.parameters.solver.start_time = start
        s.initialize()
        s.set_initial_entropy(3050.0)
        _use(s, path).solve()
        assert s._solution.status == (1 if path == 'radau' or start else 0)
        runs.append((s, s._solution, vars(s.get_state())))
    (zero_s, zero, zero_out), (late_s, late, late_out), (_, refused, refused_out) = runs
    assert 0.0 < zero.tau[-1] < 4e-7 and zero.tau[-1] == zero_out['dt_actual']
    assert late.t[-1] == late.t[0] == GYR and late_out['dt_actual'] == 0.0
    np.testing.assert_array_equal(late.tau, zero.tau)
    np.testing.assert_array_equal(late.y, zero.y)
    for name in set(zero_out) - {'time', 'dt_actual', 'status'}:
        np.testing.assert_equal(late_out[name], zero_out[name], err_msg=name)
    assert zero_s.cmb_ledger is not None and late_s.cmb_ledger == zero_s.cmb_ledger
    if path == 'radau':  # the event record holds the times of the result
        assert [sol.t_events[0][0] for sol in (zero, late)] == [zero.t[-1], GYR]
    assert 'does not advance' in refused.message and refused_out['dt_actual'] == 0.0
    assert np.all(refused.y == zero.y[:, :1]) and refused_out['step_dE_F_int_J'] == 0.0


@pytest.mark.parametrize('path', NUMPY_PATHS)
def test_the_call_length_does_not_depend_on_the_number_type(eos, path):
    """Start and end times that are NumPy scalars of 32 bits give the call length of the exact
    difference, not of 32-bit arithmetic, where 1e9 + 3 rounds to 1e9."""
    S0 = np.full(7, 3050.0)
    s = _mush(eos, path, 0.0, 3.0, S0)
    s.parameters.solver.start_time, s.parameters.solver.end_time = np.float32(1e9), 1e9 + 3.0
    s.set_initial_entropy(S0)
    s.solve()
    assert s.get_state().dt_actual == pytest.approx(3.0, rel=1e-12)
    assert type(s._solution.t[-1]) is np.float64


@pytest.mark.parametrize(
    'times',
    [(math.nan, 1.0), (0.0, math.nan), (math.inf, 1.0), (0.0, math.inf), (-math.inf, 1.0)],
)
def test_a_call_with_a_time_that_is_not_finite_is_refused(eos, times):
    """Start and end times that are not finite raise before the solver runs and leave the
    solution of the last call in place."""
    s = _mush(eos, NUMPY_PATHS[-1], 0.0, 1e-3, np.full(7, 3050.0))
    before = s._solution
    s.parameters.solver.start_time, s.parameters.solver.end_time = times
    with pytest.raises(ValueError, match='must be finite'):
        s.solve()
    assert s._solution is before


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
