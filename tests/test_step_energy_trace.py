"""Per-call energy quadrature over CVODE's accepted internal steps (``energy_stream``)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import Julian_year
from scipy.optimize import OptimizeResult

from aragog.solver import entropy_solver as es
from tests.conftest import needs_eos

pytestmark = [
    pytest.mark.skipif(es._scikits_cvode is None, reason='scikits-odes-sundials not installed'),
]

AMP, T_PULSE, WIDTH = 3.0, 0.37, 3e-3


def _pulse(t: float) -> float:
    return np.exp(-(((t - T_PULSE) / WIDTH) ** 2))


def _solve(n_out=2, rootfn=None, max_steps=100000, nodes=None):
    """Integrate y' = -AMP pulse(t) over [0, 1] through ``_solve_cvode``."""
    s = es.EntropySolver.__new__(es.EntropySolver)
    s._core_bc, s._cvode_output_points, s._max_steps = 'quasi_steady', n_out, max_steps
    # A time-only pulse has no state signature, so a step cap makes CVODE step through it.
    return s._solve_cvode(
        start_time=0.0,
        end_time=1.0,
        y0=np.array([0.0]),
        atol=1e-14,
        rtol=1e-10,
        max_step=0.01,
        rhs=lambda t, y: np.array([-AMP * _pulse(t)]),
        phi_cap_rootfn=rootfn,
        nodes=nodes,
    )


def _trap(t, p):
    return float(np.sum(0.5 * (p[:-1] + p[1:]) * np.diff(t)))


@pytest.mark.unit
def test_trace_filters_nodes():
    t, y = np.array([0.0, 1.0]), np.array([[1.0, 5.0], [2.0, 6.0]])
    nodes = [(0.3, [1.1, 2.1]), (0.2, [9, 9]), (0.5, [1.2, 2.2]), (0.5, [9, 9]), (1.5, [9, 9])]
    sink = es.ListSink()
    call = es.CallNodes(sink, t[0], y[:, 0], t)
    for tn, yn in nodes:
        call.record(tn, yn)
    call.end(t, y)
    ts, ys = sink.arrays()
    np.testing.assert_array_equal(ts, [0.0, 0.3, 0.5, 1.0])
    np.testing.assert_array_equal(ys, [[1, 1.1, 1.2, 5], [2, 2.1, 2.2, 6]])


@pytest.mark.unit
def test_pulse_between_outputs_is_integrated():
    res = _solve()
    t, y = res.energy_trace
    exact = -AMP * np.sqrt(np.pi) * WIDTH
    assert res.t.size == 2 and t[0] == 0.0 and t[-1] == 1.0 and np.all(np.diff(t) > 0)
    assert np.array_equal(y[:, -1], res.y[:, -1])
    assert abs(_trap(t, -AMP * _pulse(t)) / exact - 1.0) < 1e-3
    assert abs(_trap(res.t, -AMP * _pulse(res.t)) / exact) < 1e-6


@pytest.mark.unit
def test_trace_holds_every_output():
    res = _solve(n_out=9)
    assert np.all(np.isin(res.t, res.energy_trace[0]))


@pytest.mark.unit
def test_trace_ends_at_the_root():
    half = -0.5 * AMP * np.sqrt(np.pi) * WIDTH

    def root(t, y, g):
        g[0] = y[0] - half

    root.phi0 = 0.0  # read when a cap root fires
    res = _solve(n_out=65, rootfn=root)
    t, y = res.energy_trace
    assert res.cvode_flag == 2 and t[-1] == res.t[-1] == pytest.approx(T_PULSE, abs=1e-6)
    assert np.all(np.diff(t) > 0) and y[0, -1] == res.y[0, -1]
    assert abs(_trap(t, -AMP * _pulse(t)) / half - 1.0) < 1e-3


@pytest.mark.unit
def test_a_never_firing_root_leaves_the_solution_unchanged():
    """The recording root function relies on this CVODE property."""

    def rhs(t, y, ydot):
        ydot[0] = -AMP * _pulse(t) - 0.1 * y[0]
        return 0

    def never(t, y, g):
        g[0] = 1.0

    def run(**extra):
        s = es._scikits_cvode(
            rhs, old_api=False, rtol=1e-10, atol=1e-14, max_step_size=0.01, **extra
        )
        return s.solve(np.linspace(0.0, 1.0, 9) ** 2, np.array([0.0])), s.get_info()

    (ref, ref_info), (sol, info) = run(), run(rootfn=never, nr_rootfns=1)
    assert np.array_equal(ref.values.t, sol.values.t)
    assert np.array_equal(ref.values.y, sol.values.y)
    assert ref_info['NumSteps'] == info['NumSteps']


@pytest.mark.unit
def test_recording_a_firing_root_leaves_the_solution_unchanged():
    """Outputs before the root and the root time match an unwrapped root function."""

    def rhs(t, y, ydot):
        ydot[0] = -np.cos(t)
        return 0

    def root(t, y, g):
        g[0] = y[0] + 0.5

    seen = []

    def recorded(t, y, g):
        seen.append(t)
        return root(t, y, g)

    def run(fn):
        s = es._scikits_cvode(
            rhs, old_api=False, rtol=1e-10, atol=1e-14, rootfn=fn, nr_rootfns=1
        )
        # Smooth y, so the step that holds the root at pi/6 also holds the output at 0.52.
        return s.solve(np.array([0.0, 0.45, 0.52, 1.0]), np.array([0.0]))

    ref, sol = run(root), run(recorded)
    assert sol.flag == 2 and np.array_equal(sol.values.t, [0.0, 0.45, 0.52])
    assert np.array_equal(ref.values.y, sol.values.y) and ref.roots.t[0] == sol.roots.t[0]
    assert np.any(np.diff(seen) < 0), 'the root search must revisit earlier times'


@pytest.mark.unit
def test_an_error_of_the_node_stream_is_raised_after_the_solve():
    """A sink that raises on its 3rd node, inside the CVODE root function, makes the call raise
    that KeyError once CVODE returns, not fail as "rootfinding function failed" (status -1)."""

    class Broken(es.ListSink):
        def add(self, t, y):
            if len(self.t) == 2:
                raise KeyError('injected')
            super().add(t, y)

    sink = Broken()
    with pytest.raises(KeyError, match='injected'):
        _solve(n_out=11, nodes=sink)
    assert len(sink.t) == 2 and sink.t[0] == 0.0 and 0.0 < sink.t[1] < 0.1


@pytest.mark.unit
def test_a_node_stream_error_in_a_root_call_stops_the_solve_at_that_call():
    """A sink that raises once, on its 3rd node inside the CVODE root function, and then takes
    nodes again: the call raises that KeyError when CVODE returns, and no later node reaches
    the sink, neither from a later root call nor from the end of the call."""

    class Once(es.ListSink):
        def __init__(self):
            super().__init__()
            self.tries, self.raised = 0, False

        def add(self, t, y):
            self.tries += 1
            if len(self.t) == 2 and not self.raised:
                self.raised = True
                raise KeyError('injected')
            super().add(t, y)

    sink = Once()
    with pytest.raises(KeyError, match='injected'):
        _solve(n_out=11, nodes=sink)
    assert sink.raised and sink.tries == 3 and len(sink.t) == 2
    assert sink.t[0] == 0.0 and 0.0 < sink.t[1] < 0.1  # the start node and 1 root-call node


@pytest.mark.unit
def test_a_failed_call_passes_no_node_past_its_returned_end():
    """With 30 steps per output interval of 0.1 and steps of at most 0.01, CVODE stops before
    t = 1: the root function saw steps past the last returned output time, and none of them
    reaches the nodes, which end at that time as the stored-list filter did."""
    seen = []

    def watch(t, y, g):
        seen.append(float(t))
        g[0] = 1.0
        return 0

    sink = es.ListSink()
    res = _solve(n_out=11, rootfn=watch, max_steps=12, nodes=sink)
    t_nodes = np.asarray(sink.t)
    assert res.status == -1 and res.t[-1] < 1.0
    assert max(seen) > res.t[-1] + 1e-3  # the call stepped past the returned end
    assert t_nodes[-1] == res.t[-1] and np.all(np.diff(t_nodes) > 0)
    assert t_nodes.size > 2 * res.t.size  # the steps before the end are kept


@pytest.mark.unit
@pytest.mark.parametrize('join', [False, True])
def test_a_zero_span_call_passes_its_start_state_as_a_node(join):
    """A call of zero span, as after a lid hand-over at the call end, passes its start state
    (the merged lid) to the nodes and returns it; joined to the previous call, it passes
    nothing, since that call's end is the same node."""
    s = es.EntropySolver.__new__(es.EntropySolver)
    sink = es.ListSink()
    res = s._solve_cvode(
        start_time=2.0,
        end_time=2.0,
        y0=np.array([5.0, -1.0]),
        atol=1e-10,
        rtol=1e-10,
        max_step=1.0,
        nodes=sink,
        join=join,
    )
    assert res.status == 0 and res.t.tolist() == [2.0] and res.y[:, -1].tolist() == [5.0, -1.0]
    assert sink.t == ([] if join else [2.0])
    if not join:
        np.testing.assert_array_equal(sink.y[0], [5.0, -1.0])


@pytest.mark.smoke
def test_cmb_energy_matches_the_core_energy_change():
    """bower2018 evolves T_core by -F_cmb A_cmb / C_core, so int F_cmb A_cmb dt = -C_core dT_core.

    With only the two call endpoints as outputs, the integral over the internal steps
    still closes the core energy budget.
    """
    from .test_entropy_verification import EOS_DIR, TestCvodeEnergyOutputGrid

    if not EOS_DIR.exists():
        pytest.skip(f'SPIDER P-S tables not found at {EOS_DIR}')
    s = TestCvodeEnergyOutputGrid._build_greybody_solver('cvode', n_out=2, core_bc='bower2018')
    s.solve()
    core = -s._core_cap * float(s._solution.y[-1, -1] - s._solution.y[-1, 0])
    assert abs(core) > 1e24, 'the core must exchange a non-trivial amount of heat'
    assert s._solution.energy_integrals['F_cmb'] == pytest.approx(core, rel=1e-6)


@pytest.mark.smoke
@pytest.mark.usefixtures('keep_energy_trace')
def test_integral_up_to_a_fired_cap_matches_a_dense_reference():
    """A temperature cap ends the call at a root after a steep grey-body flux decay.

    The kept nodes increase in time and give the surface integral of a dense-output
    run over the same span; the call's two endpoints alone miss it by 27 percent.
    """
    from .test_entropy_verification import EOS_DIR, TestCvodeEnergyOutputGrid

    if not EOS_DIR.exists():
        pytest.skip(f'SPIDER P-S tables not found at {EOS_DIR}')
    s = TestCvodeEnergyOutputGrid._build_greybody_solver('cvode', n_out=65)
    s.parameters.energy.temperature_step_cap = 1000.0
    s.solve()
    sol = s._solution
    t = sol.energy_trace[0]
    assert sol.cap_label == 'temperature' and t[-1] == sol.t[-1]
    assert t.size > 100 and np.all(np.diff(t) > 0)
    ref = TestCvodeEnergyOutputGrid._build_greybody_solver('cvode', n_out=1025)
    ref.parameters.solver.end_time = float(sol.t[-1])
    ref.solve()
    ref._solution.energy_trace = None
    F_ref = ref._compute_step_energy_integrals()['F_int']
    assert s._compute_step_energy_integrals()['F_int'] == pytest.approx(F_ref, rel=1e-5)
    sol.energy_trace = (sol.t[[0, -1]], sol.y[:, [0, -1]])
    assert abs(s._compute_step_energy_integrals()['F_int'] / F_ref - 1.0) > 0.1


def _spy_cvode(real, calls):
    """CVODE class that keeps each call: right-hand side, options, arguments and solution."""

    class Spy:
        def __init__(self, rhs, **opts):
            self.rhs, self.opts, self._s = rhs, opts, real(rhs, **opts)
            calls.append(self)

        def solve(self, tspan, y0):
            self.args = (np.array(tspan), np.array(y0))
            self.sol = self._s.solve(tspan, y0)
            return self.sol

        def __getattr__(self, name):
            return getattr(self._s, name)

    return Spy


def _plain_solve(call, rootfn):
    """Repeat a recorded CVODE call without the recording, with this root function or none."""
    opts = dict(call.opts)
    if rootfn is None:
        del opts['rootfn'], opts['nr_rootfns']
    else:
        opts['rootfn'] = getattr(rootfn, 'evaluate', rootfn)
    return type(call._s)(call.rhs, **opts).solve(*call.args)


class _Cap:
    """Root function object in the step-cap shape: CVODE reaches it through ``evaluate``."""

    phi0, binding_cap, cap, evals = 0.0, 'phi', 0.5, 0

    def evaluate(self, t, y, g, userdata=None):
        g[0] = y[0] + 0.5 * AMP * np.sqrt(np.pi) * WIDTH
        return 0


@pytest.mark.unit
@pytest.mark.parametrize('cap', [None, _Cap()])
def test_recording_leaves_the_solution_bitwise_unchanged(monkeypatch, cap):
    spies = []
    monkeypatch.setattr(es, '_scikits_cvode', _spy_cvode(es._scikits_cvode, spies))
    res = _solve(n_out=9, rootfn=cap)
    ref = _plain_solve(spies[0], cap)
    if cap is None:
        assert ref.flag == 0 and res.cvode_flag == 0
        assert np.array_equal(res.t, ref.values.t) and np.array_equal(res.y, ref.values.y.T)
    else:
        assert ref.flag == 2 and res.cvode_flag == 2 and res.cap_fired
        assert res.t[-1] == ref.roots.t[-1] and np.array_equal(res.y[:, -1], ref.roots.y[-1])


END_YR = 25.0


def _replay_each_call(monkeypatch, cap):
    """Solve a 60-node grey-body case, then repeat each CVODE call without the recording.

    Each plain solve takes the same right-hand side, options, output times and start state, and
    the root function of the caller in place of the recording wrapper. CVODE gives a root
    function a copy of the state, so the recording can change the solution only through ``g``,
    its return value, or what the right-hand side reads. The case runs the NumPy right-hand side
    with a finite-difference Jacobian: no JAX path and no root of the sub-grid lid.
    """
    from .test_entropy_verification import TestCvodeEnergyOutputGrid

    solve_cvode, calls, user = es.EntropySolver._solve_cvode, [], []

    def record_rootfn(self, *args, **kwargs):
        user.append((kwargs.get('phi_cap_rootfn'), args, kwargs))
        return solve_cvode(self, *args, **kwargs)

    monkeypatch.setattr(es, '_scikits_cvode', _spy_cvode(es._scikits_cvode, calls))
    monkeypatch.setattr(es.EntropySolver, '_solve_cvode', record_rootfn)
    s = TestCvodeEnergyOutputGrid._build_greybody_solver(
        'cvode', n_out=2, core_bc='bower2018', n_nodes=60
    )
    s.parameters.solver.end_time = END_YR
    s.parameters.energy.temperature_step_cap = cap
    s.solve()
    assert len(calls) == len(user) > 0
    assert all(fn is not None for fn, _, _ in user), 'the caller root must be in every call'
    return s, calls, [_plain_solve(c, fn) for c, (fn, _, _) in zip(calls, user)], user


def _assert_solution_ends_at(sol, call, t, y):
    """The solution is the scaled end of this call: one factor links the times, one the entropies."""
    assert sol.t[-1] == pytest.approx(t * END_YR / call.args[0][-1], rel=1e-10)
    ratio = sol.y[:-1, -1] / y[:-1]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)


def _assert_bitwise_equal(calls, replays):
    for call, ref in zip(calls, replays):
        sol = call.sol
        assert sol.flag == ref.flag
        assert np.array_equal(sol.values.t, ref.values.t)
        assert np.array_equal(sol.values.y, ref.values.y)
        if sol.flag == 2:
            assert np.array_equal(sol.roots.t, ref.roots.t)
            assert np.array_equal(sol.roots.y, ref.roots.y)


@needs_eos
@pytest.mark.integration
@pytest.mark.physics_invariant
@pytest.mark.timeout(500)
def test_recording_leaves_a_physical_run_bitwise_unchanged(monkeypatch):
    """Recording the quadrature nodes changes no time and no state of a physical run.

    Bower2018 core and a grey-body surface over 25 yr, with the mush front in the mesh and
    the dense Jacobian in use. The core must cool, so a run that does nothing cannot pass.
    Most calls of the run end at a root of the caller after a short span, so their root states
    carry the compare. After the run, the longest call runs again from its start state with no
    root of the caller, which runs the recording alone over many steps.
    """
    s, calls, replays, user = _replay_each_call(monkeypatch, None)
    sol = s._solution
    assert sol.t[-1] == pytest.approx(END_YR, rel=1e-12)
    assert sol.y.shape[0] == 60 and sol.y[-1, -1] < sol.y[-1, 0]
    assert all(call.opts['linsolver'] == 'dense' and 'jacfn' not in call.opts for call in calls)
    assert any(call.sol.flag == 2 for call in calls), 'no root of the caller fired'
    Ps = np.asarray(s.evaluator.mesh.staggered_pressure).ravel()
    S_liq = np.asarray(s.entropy_eos.liquidus_entropy(Ps)).ravel()
    S_sol = np.asarray(s.entropy_eos.solidus_entropy(Ps)).ravel()
    assert np.any((sol.y[:59, -1] < S_liq) & (sol.y[:59, -1] > S_sol)), 'no cell in the mush'
    _assert_bitwise_equal(calls, replays)
    _assert_solution_ends_at(sol, calls[-1], replays[-1].values.t[-1], replays[-1].values.y[-1])

    _, args, kwargs = max(zip(calls, user), key=lambda pair: pair[0].get_info()['NumSteps'])[1]
    calls.clear()
    es.EntropySolver._solve_cvode(s, *args, **{**kwargs, 'phi_cap_rootfn': None})
    assert len(calls) == 1 and calls[0].sol.flag == 0 and calls[0].get_info()['NumSteps'] > 100
    _assert_bitwise_equal(calls, [_plain_solve(calls[0], None)])


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.timeout(60)
def test_recording_leaves_a_fired_temperature_cap_bitwise_unchanged(monkeypatch):
    """A temperature cap that fires gives the same root time and root state with the recording.

    A cap of 100 K ends the steep first flux decay well before the end of the call.
    """
    s, calls, replays, _ = _replay_each_call(monkeypatch, 100.0)
    sol = s._solution
    assert sol.cap_fired and sol.cap_label == 'temperature' and sol.t[-1] < 1.0
    _assert_bitwise_equal(calls, replays)
    _assert_solution_ends_at(sol, calls[-1], replays[-1].roots.t[-1], replays[-1].roots.y[-1])


def _fake_solver(sol):
    s = es.EntropySolver.__new__(es.EntropySolver)
    s._solution, s.entropy_eos = sol, object()
    s._r_basic_flat = np.array([1.0, 2.0])
    s.state = SimpleNamespace(_pb_cache_hits=3, _pb_cache_misses=4)
    s._stag_entropy, s._step_heat_content = (lambda y: y), (lambda a, b: 0.0)
    s._warned = set()
    seen = []

    def powers(t, y):
        seen.append((t, y.copy()))
        s.state._pb_cache_hits += 1
        return np.array([t, 2 * t, 3 * t, 4 * t, 5 * t, 6 * t, 7 * t])

    s._step_powers = powers
    return s, seen


@pytest.mark.unit
@pytest.mark.parametrize('traced', [True, False])
def test_integrals_evaluate_the_powers_at_every_node(traced):
    sol = OptimizeResult(t=np.array([0.0, 2.0]), y=np.array([[1.0, 3.0]]))
    if traced:
        sol.energy_trace = (np.array([0.0, 0.5, 2.0]), np.array([[1.0, 1.5, 3.0]]))
    nodes_t, nodes_y = sol.energy_trace if traced else (sol.t, sol.y)
    s, seen = _fake_solver(sol)
    out = s._compute_step_energy_integrals()
    assert [t for t, _ in seen] == list(nodes_t)
    assert all(np.array_equal(y, nodes_y[:, i]) for i, (_, y) in enumerate(seen))
    t_int = _trap(nodes_t, nodes_t) * es.SECS_PER_YEAR
    keys = ['F_int', 'F_cmb', 'Q_radio', 'Q_tidal', 'Q_radio_cons', 'Q_tidal_cons']
    for k, key in enumerate(keys + ['solver_residual'], start=1):
        assert out[key] == pytest.approx(k * t_int, rel=1e-12)
    assert (s.state._pb_cache_hits, s.state._pb_cache_misses) == (3, 4)


@pytest.mark.unit
def test_integrals_compute_bower2018_core_energy():
    """bower2018 records C_core * Delta T_core in the step integrals."""
    sol = OptimizeResult(
        t=np.array([0.0, 1.0]),
        y=np.array([[2000.0, 2000.0], [4000.0, 3900.0]]),
    )
    s, _ = _fake_solver(sol)
    s._core_bc = 'bower2018'
    s._n_stag = 1
    s._core_cap = 1.5e27
    out = s._compute_step_energy_integrals()
    assert out['core'] == pytest.approx(1.5e27 * (3900.0 - 4000.0))
    assert out['core'] != 0.0


@pytest.mark.unit
def test_integrals_split_quadrature_at_inner_core_onset():
    """step_dE_core splits Gauss-Legendre quadrature across inner-core onset."""
    import jax

    from aragog.core.budget import CoreEnergyBudget
    from aragog.core.melting import QuadraticMeltingCurve
    from aragog.core.profiles import GaussianCoreProfiles

    prof = GaussianCoreProfiles(
        rho_cen=12500.0,
        length_scale=7272e3,
        r_cmb=3480e3,
        p_cmb=136e9,
        alpha=1.35e-5,
        c_p=840.0,
    )
    curve = QuadraticMeltingCurve(t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25)
    budget = CoreEnergyBudget(
        prof,
        curve,
        ds_fusion=170.0,
        icn_width=10.0,
        latent_heat=750e3,
        alpha_c=1.0,
        c_light=560.0 / 12150.0,
    )
    t_onset = float(budget.t_onset)
    assert budget.superheat(0.0, t_onset) == pytest.approx(0.0, abs=1e-6)
    assert budget.superheat(prof.r_cmb, budget.t_freeze) == pytest.approx(0.0, abs=1e-6)

    # Reference integral via high-order substitution quadrature across onset:
    # 128-point GL in T on [t_onset + 25, t_onset] and 128-point GL in u = sqrt(t_onset - T)
    # on [t_onset, t_onset - 25].
    c_eff_vmap = jax.jit(jax.vmap(budget.effective_capacity))
    ref_nodes, ref_weights = np.polynomial.legendre.leggauss(128)
    h1 = 0.5 * (-25.0)
    m1 = 0.5 * (2.0 * t_onset + 25.0)
    ref_t1 = m1 + h1 * ref_nodes
    ref_dE1 = float(h1 * np.sum(ref_weights * np.asarray(c_eff_vmap(ref_t1))))

    u_max = np.sqrt(25.0)
    ref_u_nodes = 0.5 * u_max * (1.0 + ref_nodes)
    ref_t2 = t_onset - ref_u_nodes**2
    ref_dE2 = float(
        -np.sum(0.5 * u_max * ref_weights * 2.0 * ref_u_nodes * np.asarray(c_eff_vmap(ref_t2)))
    )
    i_ref = ref_dE1 + ref_dE2

    sol = OptimizeResult(
        t=np.array([0.0, 1.0]),
        y=np.array([[2000.0, 2000.0], [t_onset + 25.0, t_onset - 25.0]]),
    )
    s, _ = _fake_solver(sol)
    s._core_bc = 'core_module'
    s._n_stag = 0
    s._core_module_budget = budget

    out = s._compute_step_energy_integrals()
    dE_core = out['core']
    rel_err = abs(dE_core - i_ref) / abs(i_ref)
    assert rel_err < 1e-10

    # Unsplit comparison: standard 32-point Gauss-Legendre quadrature across onset
    h_mut = 0.5 * (-50.0)
    m_mut = 0.5 * (2.0 * t_onset)
    mut_nodes, mut_weights = np.polynomial.legendre.leggauss(32)
    t_mut = m_mut + h_mut * mut_nodes
    dE_mut = float(h_mut * np.sum(mut_weights * np.asarray(c_eff_vmap(t_mut))))
    mut_err = abs(dE_mut - i_ref) / abs(i_ref)
    assert mut_err > 1e-4


@pytest.mark.unit
def test_integrals_sub_interval_below_onset_resolves_cusp():
    """step_dE_core resolves the square root cusp on sub-intervals strictly below onset."""
    import jax

    from aragog.core.budget import CoreEnergyBudget
    from aragog.core.melting import QuadraticMeltingCurve
    from aragog.core.profiles import GaussianCoreProfiles

    prof = GaussianCoreProfiles(
        rho_cen=12500.0,
        length_scale=7272e3,
        r_cmb=3480e3,
        p_cmb=136e9,
        alpha=1.35e-5,
        c_p=840.0,
    )
    curve = QuadraticMeltingCurve(t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25)
    budget = CoreEnergyBudget(
        prof,
        curve,
        ds_fusion=170.0,
        icn_width=10.0,
        latent_heat=750e3,
        alpha_c=1.0,
        c_light=560.0 / 12150.0,
    )
    t_onset = float(budget.t_onset)
    c_eff_vmap = jax.jit(jax.vmap(budget.effective_capacity))

    # Interval strictly below onset: starting 1e-5 K below onset
    ta = t_onset - 1e-5
    tb = t_onset - 1.0
    ua = np.sqrt(max(0.0, t_onset - ta))
    ub = np.sqrt(max(0.0, t_onset - tb))
    gl_nodes_ref, gl_weights_ref = np.polynomial.legendre.leggauss(512)
    u_nodes_ref = 0.5 * (ua + ub) + 0.5 * (ub - ua) * gl_nodes_ref
    t_ref = t_onset - u_nodes_ref**2
    w_ref = (ua - ub) * gl_weights_ref * u_nodes_ref
    i_ref = float(np.sum(w_ref * np.asarray(c_eff_vmap(t_ref))))

    sol = OptimizeResult(
        t=np.array([0.0, 1.0]),
        y=np.array([[2000.0, 2000.0], [ta, tb]]),
    )
    s, _ = _fake_solver(sol)
    s._core_bc = 'core_module'
    s._n_stag = 0
    s._core_module_budget = budget

    out = s._compute_step_energy_integrals()
    dE_core = out['core']
    rel_err = abs(dE_core - i_ref) / abs(i_ref)
    assert rel_err < 1e-10

    # Canary: standard 32-point Gauss-Legendre in T without u-substitution has err > 5e-7
    h_std = 0.5 * (tb - ta)
    m_std = 0.5 * (tb + ta)
    nodes_std, weights_std = np.polynomial.legendre.leggauss(32)
    t_std = m_std + h_std * nodes_std
    dE_std = float(h_std * np.sum(weights_std * np.asarray(c_eff_vmap(t_std))))
    std_err = abs(dE_std - i_ref) / abs(i_ref)
    assert std_err > 5e-7


@pytest.mark.unit
def test_a_trace_short_of_the_steps_warns(monkeypatch, caplog):
    monkeypatch.setattr(es.CallNodes, 'record', lambda self, t, y: None)  # start and end only
    with caplog.at_level('WARNING', logger=es.logger.name):
        res = _solve()
    assert any(f'2 nodes for {res.cvode_nst} CVODE steps' in r.message for r in caplog.records)


def _heated_bower_call(tidal_rate=None, **source):
    """Solve a 500-yr bower2018 grey-body call with one heat source; check the budget.

    ``tidal_rate(t)`` [W/kg] replaces the constant tidal rate at every RHS evaluation.
    """
    from .test_entropy_verification import EOS_DIR, TestCvodeEnergyOutputGrid

    if not EOS_DIR.exists():
        pytest.skip(f'SPIDER P-S tables not found at {EOS_DIR}')
    s = TestCvodeEnergyOutputGrid._build_greybody_solver(
        'cvode', n_out=2, core_bc='bower2018', **source
    )
    s.parameters.solver.end_time = 500.0
    if tidal_rate is not None:
        update = s.state.update

        def timed_update(entropy, time, **kw):
            s.state._tidal_array = [tidal_rate(float(time))]
            return update(entropy, time, **kw)

        s.state.update = timed_update
    s.solve()
    assert (s.state._pb_cache_hits, s.state._pb_cache_misses) == (0, 0)
    d, t = s._solution.energy_integrals, s._solution.t
    mass = float(np.dot(np.ravel(s.evaluator.mesh.staggered_effective_density), s._volume_flat))
    # The heat the RHS adds follows the live cell mass, so the budget closes with Q_radio and
    # Q_tidal (measured 7.1e-5 radiogenic, 6.9e-5 tidal); the source is 6.5x |state_heat|.
    heat = d['Q_radio'] + d['Q_tidal']
    assert abs(heat) > 3.0 * abs(d['state_heat'])
    assert d['F_int'] + d['F_cmb'] + heat == pytest.approx(d['state_heat'], rel=5e-4)
    assert abs(d['solver_residual']) < 1e-9 * abs(d['F_int'])
    return d, float(t[0]), float(t[-1]), mass


@pytest.mark.smoke
def test_radiogenic_energy_matches_the_decay_integral():
    """A source decaying by 1.2 percent over the call integrates to the analytic value."""
    from aragog.parser import _Radionuclide

    iso = _Radionuclide(
        'X',
        t0_years=0.0,
        abundance=1.0,
        concentration=1e3,
        heat_production=1.0,
        half_life_years=3e4,
    )
    d, t0, t1, mass = _heated_bower_call(radionuclides=[iso])
    k = np.log(2) / 3e4
    exact = mass * 1e-3 / k * (np.exp(-k * t0) - np.exp(-k * t1)) * es.SECS_PER_YEAR
    assert d['Q_radio_cons'] == pytest.approx(exact, rel=1e-8)
    assert d['Q_tidal'] == d['Q_tidal_cons'] == 0.0


@pytest.mark.smoke
def test_tidal_energy_follows_a_time_varying_rate():
    """A 70-yr oscillation in the tidal rate integrates to the analytic value over the nodes.

    The trapezoid over the call's two endpoints misses it by 19 percent.
    """
    w = 2.0 * np.pi / 70.0
    d, t0, t1, mass = _heated_bower_call(
        tidal=1e-3, tidal_rate=lambda t: 1e-3 * (1 + 0.5 * np.sin(w * t))
    )
    exact = (
        mass
        * 1e-3
        * ((t1 - t0) + 0.5 * (np.cos(w * t0) - np.cos(w * t1)) / w)
        * es.SECS_PER_YEAR
    )
    assert d['Q_tidal_cons'] == pytest.approx(exact, rel=1e-5)
    assert d['Q_radio'] == d['Q_radio_cons'] == 0.0


@pytest.mark.unit
def test_a_one_node_trace_integrates_to_zero():
    sol = OptimizeResult(t=np.array([0.0, 2.0]), y=np.ones((1, 2)))
    sol.energy_trace = (np.array([3.0]), np.ones((1, 1)))
    s, seen = _fake_solver(sol)
    out = s._compute_step_energy_integrals()
    assert len(seen) == 1 and out['F_cmb_step_avg'] is None
    keys = [
        'F_int',
        'F_cmb',
        'Q_radio',
        'Q_tidal',
        'Q_radio_cons',
        'Q_tidal_cons',
        'solver_residual',
    ]
    assert [out[k] for k in keys] == [0.0] * 7


@pytest.mark.unit
def test_a_failed_call_does_not_warn_about_the_trace(monkeypatch, caplog):
    monkeypatch.setattr(es.CallNodes, 'record', lambda self, t, y: None)  # start and end only
    s = es.EntropySolver.__new__(es.EntropySolver)
    s._core_bc, s._cvode_output_points, s._max_steps = 'quasi_steady', 2, 200
    with caplog.at_level('WARNING', logger=es.logger.name):
        res = s._solve_cvode(
            start_time=0.0,
            end_time=1.0,
            y0=np.array([0.0]),
            atol=1e-14,
            rtol=1e-10,
            max_step=0.01,
            rhs=lambda t, y: np.array([-AMP * _pulse(t)]),
        )
    assert res.cvode_flag < 0 and res.cvode_nst >= 200
    assert not any('CVODE steps' in r.message for r in caplog.records)


def _const_properties_solver(max_steps=100000, inner_flux=0.0):
    """Use CVODE with 10 nodes, constant properties and a prescribed inner flux in W/m²."""
    from .test_entropy_solver_const_properties_smoke import _build_const_properties_parameters

    p = _build_const_properties_parameters(n_nodes=10, end_time=5.0)
    p.boundary_conditions.inner_boundary_value = inner_flux
    p.energy.solver_method, p.solver.max_steps = 'cvode', max_steps
    s = es.EntropySolver(p, entropy_eos=None)
    s.initialize()
    s.set_initial_entropy(3050.0)
    return s


_FIELDS = {
    'F_int': 'step_dE_F_int_J',
    'F_cmb': 'step_dE_F_cmb_J',
    'F_cmb_step_avg': 'F_cmb',
    'F_cmb_down': 'step_dE_F_cmb_down_J',
    'Q_radio': 'step_dE_Q_radio_J',
    'Q_tidal': 'step_dE_Q_tidal_J',
    'Q_radio_cons': 'step_dE_Q_radio_cons_J',
    'Q_tidal_cons': 'step_dE_Q_tidal_cons_J',
    'solver_residual': 'step_solver_residual_J',
    'state_heat': 'step_dE_state_heat_J',
    'core': 'step_dE_core_J',
    'core_tol': 'step_core_tol_J',
}


@pytest.mark.unit
def test_get_state_reports_the_integrals_of_one_solve(monkeypatch):
    values = {key: float(i + 1) for i, key in enumerate(_FIELDS)}
    traces = []

    def integrals(self, quad=None):
        traces.append(self._solution.energy_trace[0].copy())
        return dict(values)

    monkeypatch.setattr(es.EntropySolver, '_compute_step_energy_integrals', integrals)
    monkeypatch.setattr(es.EntropySolver, 'keep_energy_trace', True)
    s = _const_properties_solver()
    s.solve()
    first, second = s.get_state(), s.get_state()
    assert len(traces) == 1
    np.testing.assert_array_equal(traces[0][[0, -1]], [0.0, 5.0])
    for key, field in _FIELDS.items():
        assert getattr(first, field) == getattr(second, field) == values[key]


def _energy_solver(method='cvode'):
    """Drive a CMB heat flux over a 2 yr interval with several output times."""
    from .conftest import entropy_eos_copy
    from .test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build

    solver = _build(
        'core_module',
        entropy_eos_copy(identity_alpha=True),
        CORE_MODULE_PARAMS,
        end_time=2.0,
        solver_method=method,
        s_init='driven',
        core_offset=50.0,
        cvode_output_points=9,
    )
    solver.parameters.energy.phase_boundary_cap = 'fixed'
    return solver


def _assert_failed_energy(solver):
    """Check all stored integrals and the public fields, including the mean flux."""
    integrals = solver.solution.get('energy_integrals', {})
    assert integrals.keys() == es._ZERO_ENERGY_INTEGRALS.keys()
    assert all(value is not None and math.isnan(value) for value in integrals.values())
    out = solver.get_state()
    assert out.failed and out.status == -1
    assert all(math.isnan(getattr(out, field)) for field in _FIELDS.values())
    return out


@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('case', ['first', 'partial', 'jacobian_failure'])
def test_failed_callback_invalidates_step_energy(monkeypatch, case):
    """A rejected step has no integral even if CVODE returned part of the interval."""

    def hot_start():
        """Keep the core molten even when the mantle table gives a cold CMB."""
        s = _energy_solver()
        t_core = max(s._S0[s._n_stag + 1], s._core_module_budget.t_onset + 50.0)
        s.set_initial_core_temperature(t_core)
        s.set_initial_entropy(s._S0[: s._n_stag].copy())
        return s

    solver = hot_start()
    initial = solver._S0.copy()
    solver._last_compression_J = 123.0
    solve_cvode = es.EntropySolver._solve_cvode

    def fail_callback(self, **kwargs):
        """Limit overshoot on both trajectories and fail only the test call."""
        kwargs['max_step'] = kwargs['end_time'] / 10
        if self is not solver:
            return solve_cvode(self, **kwargs)

        def rhs(t, y, ydot):
            """Reject the initial state or a step beyond half the interval."""
            if case == 'first' or t > 0.55 * kwargs['end_time']:
                return -1
            ydot[:] = kwargs['rhs'](t, y)
            return 0

        if case == 'jacobian_failure':
            kwargs['cvode_jacfn'] = lambda t, y, fy, jac, user_data=None: -1
        else:
            kwargs['cvode_rhs_fn_override'] = rhs
        return solve_cvode(self, **kwargs)

    monkeypatch.setattr(es.EntropySolver, '_solve_cvode', fail_callback)
    solver.solve()
    out = _assert_failed_energy(solver)
    assert out.cvode_flag == (-6 if case == 'jacobian_failure' else -8)
    sol = solver.solution
    assert out.time == pytest.approx(sol.t[-1])
    assert out.dt_actual == pytest.approx(sol.t[-1] - sol.t[0])
    np.testing.assert_array_equal(out.S_final, sol.y[: solver._n_stag, -1])
    if case == 'partial':
        assert 0 < out.dt_actual < 2
        reference = hot_start()
        reference.solve()
        assert reference.solution.status == 0
        np.testing.assert_allclose(sol.t, [0, 0.03125, 0.125, 0.28125, 0.5, 0.78125])
        np.testing.assert_array_equal(reference.solution.t[: len(sol.t)], sol.t)
        expected = reference.solution.y[:, len(sol.t) - 1]
    else:
        assert out.dt_actual == 0
        expected = initial
    n = solver._n_stag
    np.testing.assert_allclose(out.S_final, expected[:n], rtol=1e-12)
    assert out.T_core == pytest.approx(expected[n + 1], rel=1e-12)
    flux = solver._core_module_cmb_flux(expected[n + 1], expected[0], expected[n - 1])
    assert math.isfinite(flux) and out.heat_flux[0] == pytest.approx(flux)
    assert out.step_dE_compression_J == pytest.approx(123.0)


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize(('method', 'status'), [('cvode', 0), ('radau', 1)])
def test_event_keeps_step_energy(method, status):
    """A cap stops a valid call before its requested end."""
    solver = _energy_solver(method)
    solver.parameters.energy.phase_boundary_entropy_margin = 10000.0
    solver.parameters.energy.entropy_step_cap = 5.0
    solver.solve()
    out = solver.get_state()
    assert not out.failed and out.status == status and 0 < out.dt_actual < 2
    if method == 'cvode':
        assert out.cvode_flag == 2
    assert all(math.isfinite(getattr(out, field)) for field in _FIELDS.values())
    assert out.step_dE_F_cmb_J > 0
    area = 4 * np.pi * out.r_basic[0] ** 2
    sol = solver.solution
    if method == 'cvode':
        assert sol.get('energy_trace') is not None
        times, states = sol.energy_trace
    else:
        times, states = sol.t, sol.y
    n = solver._n_stag
    flux = [solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1]) for y in states.T]
    mean = np.trapezoid(flux, times) / (times[-1] - times[0])
    assert 0.5 * (flux[0] + flux[-1]) != pytest.approx(mean, rel=1e-12)
    assert out.heat_flux[0] != pytest.approx(mean, rel=1e-12)
    assert out.F_cmb == pytest.approx(mean, rel=1e-12)
    heat = mean * area * out.dt_actual * Julian_year
    assert heat == pytest.approx(out.step_dE_F_cmb_J, rel=1e-12)


@needs_eos
@pytest.mark.smoke
def test_zero_span_keeps_zero_integrals():
    """A successful call with no elapsed time reports zero heat and the local flux."""
    solver = _energy_solver()
    solver.parameters.solver.end_time = 0.0
    solver.solve()
    out = solver.get_state()
    assert not out.failed and out.dt_actual == 0
    assert out.step_dE_F_cmb_J == out.step_dE_F_int_J == out.step_dE_F_cmb_down_J == 0
    np.testing.assert_equal(
        solver.solution.energy_integrals,
        {
            'F_int': 0.0,
            'F_cmb': 0.0,
            'F_cmb_step_avg': None,
            'F_cmb_down': 0.0,
            'Q_radio': 0.0,
            'Q_tidal': 0.0,
            'Q_radio_cons': 0.0,
            'Q_tidal_cons': 0.0,
            'solver_residual': 0.0,
            'state_heat': 0.0,
            'core': 0.0,
            'core_tol': np.nan,
        },
    )
    assert out.F_cmb == out.heat_flux[0] and math.isfinite(out.F_cmb)


@pytest.mark.unit
def test_a_failed_solve_reports_nan_integrals(monkeypatch):
    """Excess work skips the energy replay and invalidates every integral."""
    calls = []
    monkeypatch.setattr(
        es.EntropySolver,
        '_compute_step_energy_integrals',
        lambda self, quad=None: calls.append(1) or {},
    )
    s = _const_properties_solver(max_steps=1)
    s.solve()
    out = _assert_failed_energy(s)
    assert s.stop_early and not calls
    assert out.cvode_flag == -1
    assert math.isnan(out.step_core_tol_J)


@pytest.mark.unit
def test_a_core_without_a_heat_ledger_has_no_tolerance_scale():
    """step_core_tol_J is NaN where the core is not integrated as a heat content."""
    s = _const_properties_solver(inner_flux=-2.5)
    s.solve()
    assert s._core_bc != 'core_module'
    out = s.get_state()
    assert math.isnan(out.step_core_tol_J)
    assert out.step_dE_F_cmb_J == 0
    assert out.F_cmb == out.heat_flux[0] == pytest.approx(-2.5)


@pytest.mark.unit
def test_physical_trace_keeps_the_last_of_equal_times():
    t_ref = 0.003168808781402895
    t_nd = _colliding_times(t_ref)
    assert np.diff(t_nd * t_ref).min() == 0.0
    y_nd = np.array([[1.0, 2.0, 3.0, 4.0]])
    t, y = es.EntropySolver._physical_trace((t_nd, y_nd), t_ref, np.array([10.0]))
    assert np.all(np.diff(t) > 0) and t[-1] == t_nd[-1] * t_ref
    np.testing.assert_array_equal(y, [[10.0, 30.0, 40.0]])


def _colliding_times(t_ref, t_yr=1e8):
    """Nondimensional times around ``t_yr`` whose middle two round to one year."""
    a = b = t_yr / t_ref
    while b * t_ref != a * t_ref or a == b:
        a, b = b, np.nextafter(b, np.inf)
    return np.array([a - 1e6, a, b, a + 1e6])


@pytest.mark.unit
def test_solve_returns_strictly_increasing_physical_nodes(monkeypatch):
    s = _const_properties_solver()
    scales = s._build_nondim_scales()
    t_nd = _colliding_times(scales.t_ref)
    y_nd = np.outer(np.ones(len(scales.state_scale)), [1.0, 2.0, 3.0, 4.0])

    def fake_cvode(**kw):
        r = OptimizeResult(t=t_nd[[0, -1]], y=y_nd[:, [0, -1]], nfev=0, status=0, message='')
        r.energy_trace = (t_nd, y_nd)
        return r

    monkeypatch.setattr(s, '_solve_cvode', fake_cvode)
    s.solve()
    t, y = s._solution.energy_trace
    assert np.all(np.diff(t) > 0) and t[-1] == t_nd[-1] * scales.t_ref
    np.testing.assert_array_equal(
        y, y_nd[:, [0, 2, 3]] * np.reshape(scales.state_scale, (-1, 1))
    )


@pytest.mark.unit
@pytest.mark.parametrize('case', ['2 outputs', '65 outputs', 'fired root'])
def test_a_complete_call_does_not_warn_about_the_trace(caplog, case):
    def root(t, y, g):
        g[0] = y[0] + 0.5 * AMP * np.sqrt(np.pi) * WIDTH

    root.phi0 = 0.0
    with caplog.at_level('WARNING', logger=es.logger.name):
        res = _solve(
            n_out=65 if case == '65 outputs' else 2,
            rootfn=root if case == 'fired root' else None,
        )
    assert res.cvode_flag == (2 if case == 'fired root' else 0)
    assert not any('CVODE steps' in r.message for r in caplog.records)


@pytest.mark.smoke
@needs_eos
def test_chunked_integrals_of_a_real_call_equal_the_one_chunk_integrals(monkeypatch):
    """A 500 yr grey-body bower2018 call (about 3000 nodes, numpy powers at each node) in
    16-node chunks keeps the same nodes bit for bit, and its integrals equal those of 2048-node
    chunks to 1e-13; only the order of the trapezoid sums differs. Without kept nodes (the
    default) the call stores none and its integrals are the same bit for bit."""
    from aragog.solver import energy_stream as st

    from .test_entropy_verification import TestCvodeEnergyOutputGrid

    runs = []
    for chunk, keep in ((2048, True), (16, True), (2048, False)):
        monkeypatch.setattr(st, 'CHUNK', chunk)
        monkeypatch.setattr(es.EntropySolver, 'keep_energy_trace', keep)
        s = TestCvodeEnergyOutputGrid._build_greybody_solver(
            'cvode', n_out=2, core_bc='bower2018'
        )
        s.parameters.solver.end_time = 500.0
        s.solve()
        runs.append((s._solution.get('energy_trace'), s._solution.energy_integrals))
    # the default keeps no node and computes the same integrals bit for bit
    assert runs[2][0] is None
    np.testing.assert_equal(runs[2][1], runs[0][1])  # NaN core_tol equals NaN
    (t_a, y_a), ref = runs[0]
    (t_b, y_b), got = runs[1]
    assert t_a.size > 2048  # two chunks at the default size, 187 at 16
    np.testing.assert_array_equal(t_b, t_a)
    np.testing.assert_array_equal(y_b, y_a)
    for key in ('F_int', 'F_cmb', 'Q_radio', 'Q_tidal', 'core', 'state_heat'):
        assert got[key] == pytest.approx(ref[key], rel=1e-13, abs=1e-13 * abs(ref['F_int']))
    # the budget still closes: the CMB and surface energies against the state heat change
    assert ref['F_int'] + ref['F_cmb'] == pytest.approx(ref['state_heat'], rel=5e-3)
