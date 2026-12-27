"""CVODE callbacks, output intervals and failure states."""

from __future__ import annotations

import gc
import signal
import sys
import weakref
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def binding():
    """Require the production integrator."""
    from aragog.solver import cvode

    assert cvode.available(), cvode.IMPORT_ERROR
    return cvode


def decay(t, y, d):
    """Solve exponential decay in dimensionless time."""
    d[:] = -y


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_asymmetric_jacobian(binding, monkeypatch):
    """Compare x' = -x + k y, y' = -2y with the exact triangular solution."""
    from sundials4py import core, cvodes

    k = 4096 + 2**-20
    a = np.array([[-1.0, k], [0.0, -2.0]])
    assert not np.array_equal(a, a.T)
    assert not np.array_equal(a, a.astype('f4'))
    seen = []
    register = cvodes.CVodeSetJacFn

    def rhs(t, y, d):
        """Apply the triangular operator."""
        d[:] = a @ y

    def jac(t, y, f, matrix):
        """Supply the derivative in row and column order."""
        matrix[:] = a

    def observe(mem, callback):
        """Read the native columns with independent matrix products."""

        def inspect(t, y, f, matrix, user, x, z, w):
            """Use the temporary vectors as basis and product."""
            rc = callback(t, y, f, matrix, user, x, z, w)
            for unit in np.eye(2):
                core.N_VGetArrayPointer(x)[:] = unit
                code = core.SUNMatMatvec(matrix, x, z)
                seen.append((code, core.N_VGetArrayPointer(z).copy()))
            return rc

        return register(mem, inspect)

    monkeypatch.setattr(cvodes, 'CVodeSetJacFn', observe)
    solver = binding.CVODE(
        rhs,
        jacfn=jac,
        rtol=1e-7,
        atol=np.full(2, 1e-10),
        order=2,
        max_steps=100000,
        max_nonlin_iters=10,
        max_conv_fails=25,
    )
    result = solver.solve([0.0, 1.0], np.ones(2))
    info = solver.get_info()
    assert result.flag == 0 and result.values.t[-1] == pytest.approx(1.0)
    assert 0 < info['NumSteps'] <= 1500
    assert len(seen) == 2 * info['NumJacEvals'] > 0
    for i, (code, column) in enumerate(seen):
        assert code == 0
        np.testing.assert_array_equal(column, a[:, i % 2])
    expected = [np.exp(-1) + k * (np.exp(-1) - np.exp(-2)), np.exp(-2)]
    np.testing.assert_allclose(result.values.y[-1], expected, rtol=2e-5)


@pytest.mark.parametrize('linear', ['band', 'dense'])
def test_roots_and_live_steps(binding, linear):
    """Ignore the initial zero and return the next root before the last output."""
    counts = []

    def roots(t, y, g):
        """Record the work at the callback, including the initial point."""
        counts.append(solver.num_steps)
        g[:] = [t, t - 0.5]

    solver = binding.CVODE(
        decay,
        rtol=1e-8,
        atol=1e-10,
        linsolver=linear,
        lband=0,
        uband=0,
        rootfn=roots,
        nr_rootfns=2,
    )
    result = solver.solve([0.0, 0.25, 1.0], np.ones(2))
    assert result.flag == 2
    assert counts[0] == 0 and max(counts) == solver.get_info()['NumSteps'] > 0
    np.testing.assert_array_equal(result.values.t, [0, 0.25])
    np.testing.assert_allclose(result.roots.t, [0.5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result.roots.y, np.full((1, 2), np.exp(-0.5)), rtol=1e-6)


def test_get_info_returns_independent_counters(binding):
    """A caller can edit a report without a change to the solver's step count."""
    solver = binding.CVODE(decay, rtol=1e-8, atol=1e-10)
    assert solver.solve([0, 1], np.ones(1)).flag == 0
    steps = solver.num_steps
    assert steps > 0
    report = solver.get_info()
    report['NumSteps'] = 0
    assert solver.get_info()['NumSteps'] == solver.num_steps == steps


@pytest.mark.parametrize(('state', 'reason'), [([np.nan], 'finite state'), ([1.0], 'lband')])
def test_failed_restart_clears_counters(binding, state, reason):
    """A validation or setup error leaves no counters from the preceding solve."""
    solver = binding.CVODE(decay, rtol=1e-8, atol=1e-10, linsolver='band', lband=1, uband=0)
    assert solver.solve([0, 1], np.ones(2)).flag == 0
    assert solver.num_steps == solver.get_info()['NumSteps'] > 0
    with pytest.raises(ValueError, match=reason):
        solver.solve([0, 1], state)
    assert solver.get_info() == {}
    assert solver.num_steps == 0


@pytest.mark.parametrize('fault', [None, RuntimeError, KeyboardInterrupt])
def test_counter_error_preserves_callback_error(binding, monkeypatch, fault):
    """Only an interrupt during the step query can replace the callback error."""
    error = ValueError('callback')
    failure = fault() if fault else None
    queries = 0

    def fail(*args):
        """Interrupt the integration."""
        raise error

    def query(mem):
        """Fail the native step query by status code or exception."""
        nonlocal queries
        queries += 1
        if failure is not None:
            raise failure
        return -1, 0

    solver = binding.CVODE(decay, rtol=1e-8, atol=1e-10)
    assert solver.solve([0, 1], np.ones(2)).flag == 0
    assert solver.num_steps > 0
    solver.rhs = fail
    monkeypatch.setattr(binding.cvodes, 'CVodeGetNumSteps', query)
    observed = None
    try:
        solver.solve([0, 1], np.ones(2))
    except (ValueError, RuntimeError, KeyboardInterrupt) as exc:
        observed = exc
    if fault is KeyboardInterrupt:
        assert observed is failure
        assert observed.__context__ is error
    else:
        assert observed is error
    assert queries == 1
    assert solver.get_info() == {}
    assert solver.num_steps == 0


@pytest.mark.parametrize('error', [RuntimeError, KeyboardInterrupt])
def test_interrupted_segment_keeps_accepted_steps(binding, monkeypatch, error):
    """Include the interrupted segment in the step count after a callback error."""
    from aragog.solver import entropy_solver as es

    solver = es.EntropySolver.__new__(es.EntropySolver)
    solver._core_bc, solver._cvode_output_points, solver._max_steps = 'quasi_steady', 2, 100000
    failure = error(51)
    solver._call_steps = 46
    segment = None

    def observe(*args, **kwargs):
        """Keep the live integrator for the step query in the callback."""
        nonlocal segment
        segment = binding.CVODE(*args, **kwargs)
        return segment

    def stop(t, y, g):
        """Stop at the first accepted step past the limit."""
        g[0] = 1.0
        steps = solver._call_steps + segment.num_steps
        if steps > 50:
            assert steps == 51
            raise failure

    monkeypatch.setattr(es, '_cvode', observe)
    with pytest.raises(error) as caught:
        solver._solve_cvode(
            start_time=0.0,
            end_time=1.0,
            y0=np.ones(3),
            atol=1e-10,
            rtol=1e-8,
            max_step=np.inf,
            rhs=lambda t, y: -y,
            phi_cap_rootfn=stop,
        )
    assert caught.value is failure
    assert segment.get_info() == {'NumSteps': 5}
    assert segment.num_steps == 5
    assert solver._call_steps == 51


@pytest.mark.parametrize('site', ['rhs', 'jacfn', 'rootfn'])
@pytest.mark.parametrize('kind', [ValueError, KeyboardInterrupt, SystemExit])
def test_callback_error_identity(binding, site, kind):
    """A callback failure must escape with its original exception."""
    error = kind(143)

    def fail(*args):
        """Raise the same exception object."""
        raise error

    kwargs = {} if site == 'rhs' else {site: fail}
    solver = binding.CVODE(fail if site == 'rhs' else decay, rtol=1e-6, atol=1e-9, **kwargs)
    with pytest.raises(kind) as caught:
        solver.solve([0.0, 1.0], np.ones(2))
    assert caught.value is error
    assert caught.value.args == (143,)


@pytest.mark.parametrize('interrupted', [False, True])
def test_failed_callback_lifetime(binding, monkeypatch, interrupted):
    """An exception traceback must not keep the native solver and its callback alive."""
    if interrupted:
        advance = binding.cvodes.CVode

        def interrupt(*args):
            """Interrupt the caller after CVODE reports the callback failure."""
            flag, _ = advance(*args)
            assert flag == -8
            raise KeyboardInterrupt('interrupt after callback')

        monkeypatch.setattr(binding.cvodes, 'CVode', interrupt)

    def integrate():
        """Release the caller's references after the exception leaves the solver."""

        def fail(t, y, d):
            """Fail after CVODE accepts its first steps."""
            if t > 0.1:
                raise ValueError('stop integration')
            d[:] = -y

        solver = binding.CVODE(fail, rtol=1e-6, atol=1e-9)
        kind = KeyboardInterrupt if interrupted else ValueError
        message = 'interrupt after callback' if interrupted else 'stop integration'
        with pytest.raises(kind, match=message):
            solver.solve([0, 1], np.ones(2))
        return weakref.ref(solver), weakref.ref(fail)

    solver, rhs = integrate()
    gc.collect()
    assert solver() is None
    assert rhs() is None


@pytest.mark.parametrize(('code', 'flag'), [(-1, -8), (1, -9)])
def test_rhs_failure_message(binding, code, flag):
    """Preserve the flag and explain the failed operation."""
    solver = binding.CVODE(lambda t, y, d: code, rtol=1e-6, atol=1e-9)
    result = solver.solve([0, 1], np.ones(2))
    assert result.flag == flag
    assert 'right-hand side' in result.message


def test_failure_explanations(binding):
    """Every negative CVODES status must identify the operation that failed."""
    failures = {s.name for s in binding.StatusEnum if s < 0}
    assert {'TOO_MUCH_WORK', 'FIRST_RHSFUNC_ERR', 'RTFUNC_FAIL'} <= failures
    assert set(binding.FAILURE_REASONS) == failures
    assert all(reason.strip() for reason in binding.FAILURE_REASONS.values())


def test_native_statistics_failure(binding, monkeypatch):
    """Report a native counter error even after CVODE stops at the work limit."""
    solver = binding.CVODE(decay, rtol=1e-8, atol=1e-10, max_steps=1)
    monkeypatch.setattr(binding.cvodes, 'CVodeGetNumJacEvals', lambda mem: (-1, 0))
    with pytest.raises(ValueError, match='NumJacEvals returned SUNDIALS code -1'):
        solver.solve([0, 1], np.ones(2))
    assert solver.get_info() == {'NumSteps': 1}
    assert solver.num_steps == 1


def test_failed_interval(binding):
    """A work limit retains the last output and the partial state separately."""
    solver = binding.CVODE(decay, rtol=1e-8, atol=1e-10, max_steps=1)
    result = solver.solve([0.0, 1.0], np.ones(2))
    assert result.flag == -1
    assert solver.get_info()['NumSteps'] == solver.num_steps == 1
    assert result.message.startswith('TOO_MUCH_WORK (')
    assert 'step' in result.message
    assert 0 < result.errors.t < 1
    assert np.all(result.errors.y < 1)
    np.testing.assert_array_equal(result.values.y, [[1.0, 1.0]])


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        ('order', 6),
        ('max_steps', True),
        ('max_steps', 1.5),
        ('max_steps', 2**80),
        ('rtol', np.nan),
        ('atol', [1.0]),
        ('atol', np.inf),
    ],
)
def test_bad_option_before_rhs(binding, key, value):
    """A rejected option must leave the right hand side untouched."""
    calls = []
    options = dict(rtol=1e-6, atol=1e-9)
    options[key] = value
    with pytest.raises(ValueError, match=key) as error:
        binding.CVODE(lambda *a: calls.append(a), **options).solve([0.0, 1.0], np.ones(2))
    assert key in str(error.value)
    assert not calls


_OPTIONS = {
    'nonlin_conv_coef': ('NonlinConvCoef', 0.02),
    'lsetup_frequency': ('LSetupFrequency', 2),
    'jac_eval_frequency': ('JacEvalFrequency', 3),
}


@pytest.mark.parametrize('keys', [(), *((k,) for k in _OPTIONS), tuple(_OPTIONS)])
@pytest.mark.parametrize('analytic', [False, True])
@pytest.mark.parametrize(
    'core_bc, stratified',
    [('quasi_steady', False), ('core_module', False), ('core_module', True)],
)
def test_newton_options(binding, monkeypatch, keys, analytic, core_bc, stratified):
    """Observe the native calls on a real integration and on reset."""
    from aragog.solver.entropy_solver import EntropySolver

    calls = []
    for name, _ in _OPTIONS.values():
        setter = 'CVodeSet' + name
        original = getattr(binding.cvodes, setter)

        def record(mem, value, name=name, original=original):
            """Call the library with the observed value."""
            calls.append((name, value))
            return original(mem, value)

        monkeypatch.setattr(binding.cvodes, setter, record)
    solver = EntropySolver.__new__(EntropySolver)
    solver._core_bc, solver._cvode_output_points, solver._max_steps = core_bc, 2, 100000
    solver._warned = set()
    solver._core_module_budget = SimpleNamespace(
        shell=SimpleNamespace(n_cells=2) if stratified else None
    )

    def jacobian(t, y, f, matrix):
        """Differentiate the exponential decay law."""
        matrix[:] = -np.eye(len(y))
        return 0

    def integrate(end, rtol):
        """Compare both Jacobian paths with exponential decay."""
        res = solver._solve_cvode(
            start_time=0.0,
            max_step=np.inf,
            end_time=end,
            y0=np.ones(3),
            atol=1e-10,
            rtol=rtol,
            rhs=lambda t, y: -y,
            cvode_jacfn=jacobian if analytic else None,
        )
        assert res.cvode_flag == 0
        np.testing.assert_allclose(res.y[:, -1], np.exp(-end), rtol=2e-5)

    if keys:
        solver.set_cvode_newton_options(**{k: _OPTIONS[k][1] for k in keys})
    integrate(0.0, 1e-8)
    assert calls == []
    interval = {(True, True): 1, (True, False): 1, (False, True): 10, (False, False): 50}
    defaults = {'LSetupFrequency': 1, 'JacEvalFrequency': interval[analytic, stratified]}
    coefficient = {(True, True): 1e-2, (True, False): 1e-6, (False, False): 1e-4}
    if (analytic, stratified) in coefficient:
        defaults['NonlinConvCoef'] = coefficient[analytic, stratified]
    expected = defaults | dict(_OPTIONS[k] for k in keys)
    for rtol in (1e-8, 1e-7):
        integrate(1.0, rtol)
        assert sorted(calls) == sorted(expected.items())
        calls.clear()
    solver.set_cvode_newton_options(jac_eval_frequency=1)
    integrate(1.0, 1e-8)
    assert sorted(calls) == sorted((defaults | {'JacEvalFrequency': 1}).items())
    calls.clear()
    solver.set_cvode_newton_options()
    integrate(1.0, 1e-8)
    assert sorted(calls) == sorted(defaults.items())


@pytest.mark.parametrize('key', _OPTIONS)
def test_newton_setter_error(binding, monkeypatch, key):
    """Do not evaluate the RHS after a rejected setting."""
    name, value = _OPTIONS[key]
    monkeypatch.setattr(binding.cvodes, 'CVodeSet' + name, lambda mem, value: -22)
    calls = []
    solver = binding.CVODE(lambda *a: calls.append(a), rtol=1e-7, atol=1e-10, **{key: value})
    with pytest.raises(ValueError, match=name) as exc:
        solver.solve([0.0, 1.0], np.ones(2))
    assert '-22' in str(exc.value)
    assert not calls


@pytest.mark.parametrize('key', _OPTIONS)
@given(value=st.one_of(st.booleans(), st.integers(), st.floats(), st.text()))
@example(value=np.nan)
@example(value=np.inf)
@example(value=0)
@example(value=1.5)
@example(value=2**63)
@example(value=2**1024)
@example(value=1)
@example(value=2**63 - 1)
def test_newton_domain(key, value):
    """Allow finite positive coefficients and strictly positive C long counts."""
    from aragog.solver.entropy_solver import EntropySolver

    solver = EntropySolver.__new__(EntropySolver)
    solver.set_cvode_newton_options(nonlin_conv_coef=0.25)
    valid = (
        type(value) in (float, int) and 0 < value <= sys.float_info.max
        if key == 'nonlin_conv_coef'
        else type(value) is int and 0 < value < 2**63
    )
    if valid:
        solver.set_cvode_newton_options(**{key: value})
        expected = float(value) if key == 'nonlin_conv_coef' else value
        assert solver._cvode_newton_options == {key: expected}
    else:
        with pytest.raises(ValueError, match=key):
            solver.set_cvode_newton_options(**{key: value})
        assert solver._cvode_newton_options == {'nonlin_conv_coef': 0.25}


@pytest.mark.parametrize(
    ('signum', 'kind'),
    [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)],
)
def test_signal_in_rhs(binding, signum, kind):
    """Propagate a stop signal from the first RHS call through the native solver."""
    calls = []

    def stop(number, frame):
        """Keep the received signal number in the exception."""
        raise kind(number)

    def interrupt(t, y, d):
        """Deliver the signal on the thread that evaluates the RHS."""
        calls.append(t)
        signal.raise_signal(signum)

    previous = signal.signal(signum, stop)
    try:
        with pytest.raises(kind) as caught:
            binding.CVODE(interrupt, rtol=1e-6, atol=1e-9).solve([0, 1], np.ones(2))
    finally:
        signal.signal(signum, previous)
    assert caught.value.args == (signum,)
    assert calls == [0]


def test_callback_lifetime(binding):
    """Release each solver and its callback after repeated short integrations."""
    references = []

    def integrate():
        """Keep weak references only, so a native reference leak remains visible."""

        def rhs(t, y, d):
            """Integrate exponential decay."""
            d[:] = -y

        solver = binding.CVODE(rhs, rtol=1e-6, atol=1e-9)
        references.extend((weakref.ref(solver), weakref.ref(rhs)))
        result = solver.solve([0, 1], np.ones(2))
        assert result.flag == 0
        np.testing.assert_allclose(result.values.y[-1], np.exp(-1), rtol=1e-5)

    for _ in range(300):
        integrate()
    gc.collect()
    assert all(ref() is None for ref in references)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('free', [True, False])
def test_order_can_change_at_the_largest_step(binding, free):
    """y' = -0.01 (y - sin 0.05 t) with steps held at ``max_step_size``: order 1 or order 2.

    CVODE applies a new order only together with a new step size. A step equal to
    ``max_step_size`` keeps its size, so a run can stay at order 1 for all its steps.
    ``keep_high_order`` permits the change: order 2 for nearly all steps, a smaller error and the
    same number of steps. The solution is ``A (sin wt - w/k cos wt) + (1 + A w/k) exp(-kt)``.
    """
    k, w, end = 0.01, 0.05, 5.0
    A = k**2 / (k**2 + w**2)
    wave = A * (np.sin(w * end) - w / k * np.cos(w * end))
    exact = wave + (1.0 + A * w / k) * np.exp(-k * end)
    low, error, steps = [], [], []
    for longest in np.random.default_rng(1).uniform(0.002, 0.02, 20):
        orders = {}

        def rhs(t, y, d):
            """Relax towards the slow wave."""
            d[0] = -k * (y[0] - np.sin(w * t))

        def root(t, y, g):
            """Keep the order of each step; no event."""
            g[0] = 1.0
            assert binding._counter(solver._mem, 'LastStep') <= longest * (1.0 + 1e-12)
            orders[solver.num_steps] = binding._counter(solver._mem, 'LastOrder')

        solver = binding.CVODE(
            rhs, rtol=1e-6, atol=1e-9, rootfn=root, order=2, max_steps=10**5,
            max_step_size=longest, keep_high_order=free,
        )  # fmt: skip
        result = solver.solve([0.0, end], np.ones(1))
        assert result.flag == 0
        low.append(np.mean([q == 1 for q in orders.values()]))
        error.append(abs(result.values.y[-1, 0] - exact))
        steps.append(solver.get_info()['NumSteps'] - end / longest)
    assert max(steps) < 20  # the largest step sets the number of steps in both cases
    if free:
        assert max(low) < 0.05 and max(error) < 1e-6
    else:
        assert np.median(low) > 0.95 and np.median(error) > 5e-6


@pytest.mark.parametrize('highest', [1, 2, 3])
def test_every_step_sets_the_limit_and_the_growth_bounds(
    binding, limits_set, bounds_set, highest
):
    """The settings at the end of a step, for 200 approaches to ``max_step_size``.

    A part that follows its target fast sets the first steps. The target jumps at half time, which
    brings failed steps and a lower order back. CVODE drops a new order when the step
    equals the limit, so the limit is 1e-6 lower while a step equals it. A step at the limit keeps
    its size and order if the step before it had the highest order; the bounds are otherwise 0
    and 1.5, the defaults of CVODE.
    """
    rng = np.random.default_rng(3)
    largest = rng.uniform(0.02, 0.06, 200)
    starts = zip(
        largest, 10.0 ** rng.uniform(-6, -3, 200), 10.0 ** rng.uniform(0, 3, 200) / largest
    )
    failed = held = lowered = 0
    for longest, part, rate in starts:
        log = []

        def rhs(t, y, d):
            """Relax towards a slow wave, next to a part that follows its target at ``rate``."""
            target = part * (t > 50 * longest)
            d[:] = -0.01 * (y[0] - np.sin(0.05 * t)), -rate * (y[1] - target)

        def root(t, y, g):
            """Keep the order and the size of each step and the last settings; no event."""
            g[0], count = 1.0, partial(binding._counter, solver._mem)
            log.append((count('LastOrder'), count('LastStep'), limits_set[-1], *bounds_set[-1]))

        solver = binding.CVODE(
            rhs, rtol=1e-6, atol=1e-9, rootfn=root, order=highest, max_steps=10**4,
            max_step_size=longest, keep_high_order=True,
        )  # fmt: skip
        assert solver.solve([0.0, 100 * longest], np.array([1.0, part])).flag == 0
        order, size, limit, low, high = np.array(log).T
        assert size.size == solver.num_steps + 1 and size.max() <= longest * (1.0 + 1e-12)
        full = size > longest * (1.0 - 5e-7)
        np.testing.assert_array_equal(limit, np.where(full, longest * (1.0 - 1e-6), longest))
        hold = (size[1:] > longest * (1.0 - 1e-5)) & (order[:-1] == highest)
        np.testing.assert_array_equal(high[1:], np.where(hold, np.inf, 1.5))
        assert not low.any() and high[0] == 1.5
        failed += solver.get_info()['NumErrTestFails']
        held, lowered = held + hold.sum(), lowered + full.sum()
        if highest == 2:  # order 1 ends soon after the steps reach the limit
            at_limit = ''.join(str(int(q)) for q in order[size > 0.999 * longest])
            assert max(map(len, at_limit.split('2'))) <= 6
    assert failed > 200 and held > 1000 and lowered > 200


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'a, part, period, phase, pulse, decay_rate, longest, steps, bound',
    [
        (2.5e-9, 0.47, 3.0, 5.0, 0.0, 1.0, 1.0, 300, 2e-8),
        (8.36e-9, 0.903, 3.0, 2.136, 0.0, 1.0, 1.0, 150, 3e-8),
        (
            2.4903449869576194e-9,
            0.921348402405088,
            2.0,
            6.039697777759289,
            2.4648644232313186e-8,
            1.6798677741853039,
            0.8785826288632148,
            300,
            1e-8,
        ),
    ],
)
@pytest.mark.parametrize('change', [1e-7, 1e-6, 1e-5])
def test_a_forcing_in_phase_with_the_limit_keeps_order_two(
    binding,
    monkeypatch,
    limits_set,
    change,
    a,
    part,
    period,
    phase,
    pulse,
    decay_rate,
    longest,
    steps,
    bound,
):
    """A forcing with a period of 2 or 3 steps shows three ways to lose order 2.

    y' = a (t + part sin(2 pi t / (period longest) + phase)) + pulse exp(-decay_rate t). A limit
    that repeats after 3 steps blocks order 2 in the first case (error 3.75e-7). A return to
    order 1 at the limit happens 16 times in the second case (error 2.6e-7), and in the third at
    the first step that reaches the limit, for all later steps (error 2.9e-7). Round-off decides
    this, so the third case needs all its digits. The size of the change of the limit has no effect.
    """
    monkeypatch.setattr(binding, 'LIMIT_CHANGE', change)
    w, log = 2.0 * np.pi / (period * longest), []

    def rhs(t, y, d):
        """Grow with the time, with a wave and a pulse on top."""
        d[0] = a * (t + part * np.sin(w * t + phase)) + pulse * np.exp(-decay_rate * t)

    def root(t, y, g):
        """Keep the order and the number of failed error tests of each step; no event."""
        g[0] = 1.0
        log.append([binding._counter(solver._mem, k) for k in ('LastOrder', 'NumErrTestFails')])

    solver = binding.CVODE(
        rhs, rtol=1e-8, atol=1e-8, rootfn=root, order=2, max_step_size=longest,
        keep_high_order=True,
    )  # fmt: skip
    end = steps * longest
    result = solver.solve([0.0, end], np.zeros(1))
    exact = a * (0.5 * end**2 + part / w * (np.cos(phase) - np.cos(w * end + phase)))
    exact -= pulse / decay_rate * np.expm1(-decay_rate * end)
    orders, fails = np.array(log).T
    assert result.flag == 0 and np.mean(orders == 1) < 0.05
    assert min(limits_set) == pytest.approx(longest * (1.0 - change), rel=1e-12)
    assert not np.any((np.diff(orders) < 0) & (np.diff(fails) == 0))  # no return to order 1
    assert abs(result.values.y[-1, 0] - exact) < bound


@settings(max_examples=60, deadline=None)
@given(
    value=st.one_of(
        st.none(), st.text(), st.integers(), st.floats(), st.lists(st.booleans()).map(np.array)
    )
)
@example(value=1)
@example(value=float('nan'))
@example(value='false')
def test_keep_high_order_takes_only_true_or_false(value):
    """A text, a number or a list would switch the change of order on without a message."""
    from aragog.solver import cvode

    with pytest.raises(ValueError, match='keep_high_order'):
        cvode.CVODE(decay, rtol=1e-6, atol=1e-9, max_step_size=1.0, keep_high_order=value)


def test_keep_high_order_needs_a_largest_step(binding):
    """Without ``max_step_size`` no step can equal the limit, so the option has no meaning."""
    with pytest.raises(ValueError, match='needs max_step_size'):
        binding.CVODE(decay, rtol=1e-6, atol=1e-9, keep_high_order=True)
    solver = binding.CVODE(decay, rtol=1e-6, atol=1e-9, keep_high_order=False)
    assert 'MaxStep' not in solver.settings and not solver.keep_high_order


@pytest.mark.physics_invariant
@pytest.mark.parametrize('start', [0.0, 14e9])
@pytest.mark.parametrize('keep', [True, False])
def test_the_order_does_not_depend_on_the_start_time(binding, limits_set, start, keep):
    """y' = a (t - start) over 300 steps at a limit of 2.0002 yr, from 0 and from 14 Gyr.

    Order 1 misses y = a (t - start)^2 / 2 by 1.5e-7, order 2 by 1.3e-9. A time of 14e9 yr has a
    round-off of 1e-6 of the limit, so the size of a step cannot come from two times. CVODE
    also evaluates y' at times beyond the limit to estimate its first step; that is no step yet.
    """
    longest = 2.0002
    a, estimate = 1e-9 / longest**2, []

    def rhs(t, y, d):
        """Grow with the time since the start; keep the evaluations before the first step."""
        d[0] = a * (t - start)
        if binding._counter(solver._mem, 'CurrentStep') == 0.0:
            estimate.append((t - start, limits_set[-1]))

    solver = binding.CVODE(
        rhs, rtol=1e-8, atol=1e-8, order=2, max_step_size=longest, keep_high_order=keep
    )
    result = solver.solve([start, start + 300 * longest], np.zeros(1))
    error = abs(result.values.y[-1, 0] - a * (300 * longest) ** 2 / 2.0)
    assert result.flag == 0 and 300 <= solver.num_steps < 310
    assert error < 5e-9 if keep else 1e-7 < error < 2e-7
    times, limits = np.array(estimate).T
    assert times.max() > longest and np.all(limits == longest)


HELD, LOWERED = 1.0 - 1e-5, 1.0 - 5e-7  # largest shares without a held order, a lower limit


@pytest.mark.parametrize(
    'share, order, limit, high',
    [
        (0.0, 2, 1.0, 1.5),
        (np.nextafter(HELD, 0.0), 2, 1.0, 1.5),
        (HELD, 2, 1.0, 1.5),
        (np.nextafter(HELD, 1.0), 2, 1.0, np.inf),
        (np.nextafter(LOWERED, 0.0), 2, 1.0, np.inf),
        (LOWERED, 2, 1.0, np.inf),
        (np.nextafter(LOWERED, 1.0), 2, 0.999999, np.inf),
        (1.0, 1, 0.999999, 1.5),
    ],
)
def test_the_settings_follow_from_the_size_and_the_order_of_the_step(
    binding, monkeypatch, limits_set, bounds_set, share, order, limit, high
):
    """The limit is 1e-6 lower for a step at the limit; order 2 is held from 1e-5 below it."""
    monkeypatch.setattr(binding.cvodes, 'CVodeGetCurrentStep', lambda mem: (0, 0.5 * share))
    monkeypatch.setattr(binding.cvodes, 'CVodeGetLastOrder', lambda mem: (0, order))

    def root(t, y, g):
        """End the run after 5 steps."""
        g[0] = 4.5 - solver.num_steps

    solver = binding.CVODE(
        decay, rtol=1e-6, atol=1e-9, rootfn=root, order=2, max_step_size=0.5,
        keep_high_order=True,
    )  # fmt: skip
    assert solver.solve([0.0, 1.0], np.ones(1)).flag == 2
    assert limits_set[0] == 0.5
    assert set(bounds_set) == {(0.0, high)}
    np.testing.assert_allclose(limits_set[1:], 0.5 * limit, rtol=1e-12)


def test_a_step_that_newton_cannot_solve_is_cut_and_grows_again(binding, bounds_set):
    """A right-hand side that fails once at the limit cuts the step by 4, with no failed error test.

    The second try has the default bounds, and the steps then come back to the limit at order 2.
    """
    log, tries = [], []

    def rhs(t, y, d):
        """Solve exponential decay; ask for a shorter step once, at the first try of step 41."""
        d[:] = -1e-3 * y
        if solver.num_steps == 40:
            tries.append(bounds_set[-1][1])
            return len(tries) == 1

    def root(t, y, g):
        """Keep the size and the order of each step; no event."""
        g[0] = 1.0
        log.append([binding._counter(solver._mem, k) for k in ('LastStep', 'LastOrder')])

    solver = binding.CVODE(
        rhs, rtol=1e-6, atol=1e-9, rootfn=root, order=2, max_step_size=1.0,
        keep_high_order=True,
    )  # fmt: skip
    assert solver.solve([0.0, 100.0], np.ones(1)).flag == 0
    size, order = np.array(log)[1:].T
    assert tries[:2] == [np.inf, 1.5] and solver.get_info()['NumErrTestFails'] == 0
    assert size[40] == pytest.approx(0.25, rel=1e-5) and np.all(order[30:] == 2)
    assert size[39] == pytest.approx(1.0, rel=1e-5) == size[-2]


@pytest.mark.parametrize('highest', [1, 2])
@pytest.mark.parametrize('stop', [0.0503, 0.1117, 0.7391])
def test_a_root_search_leaves_the_settings_of_its_step(
    binding, limits_set, bounds_set, stop, highest
):
    """No call of ``root`` changes a setting of CVODE, also in the step that holds the zero.

    CVODE calls ``root`` once per step and several times more in the step with the zero at
    ``stop``. A second solve must repeat the first bit for bit.
    """
    by_step = {}

    def root(t, y, g):
        """Zero at ``stop``; note how many settings came before this call."""
        g[0] = np.tanh(40.0 * (stop - t))
        by_step.setdefault(solver.num_steps, []).append((len(limits_set), len(bounds_set)))

    solver = binding.CVODE(
        decay, rtol=1e-6, atol=1e-9, rootfn=root, order=highest, max_steps=10**4,
        max_step_size=0.01, keep_high_order=True,
    )  # fmt: skip
    runs = []
    for _ in range(2):
        limits_set.clear(), bounds_set.clear(), by_step.clear()
        result = solver.solve([0.0, 1.0], np.ones(1))
        assert result.flag == 2 and result.roots.t[0] == pytest.approx(stop, abs=1e-6)
        runs.append((result.roots.t[0], result.roots.y[0, 0], *limits_set, *bounds_set))
    calls = [len(v) for v in by_step.values()]
    assert calls[-1] >= 3 and max(calls[1:-1]) == 1  # the search is inside the last step
    assert all(len(set(v)) == 1 for v in by_step.values())
    assert set(limits_set) == {0.01, 0.01 * (1.0 - 1e-6)} or highest == 1
    assert solver.settings['MaxStep'] == 0.01 and runs[0] == runs[1]


def test_without_keep_high_order_the_limit_is_set_once(binding, limits_set, bounds_set):
    """Only the set-up of the run writes the limit, and nothing changes the growth bounds."""
    solver = binding.CVODE(decay, rtol=1e-6, atol=1e-9, max_step_size=0.01)
    assert solver.solve([0.0, 1.0], np.ones(1)).flag == 0 and solver.num_steps >= 100
    assert limits_set == [0.01] and bounds_set == []


def test_a_failed_root_query_keeps_only_the_step_count(binding, monkeypatch):
    """A native error of ``CVodeGetRootInfo`` leaves ``NumSteps`` and no other counter."""

    def root(t, y, g):
        """Zero at 0.5."""
        g[0] = 0.5 - t

    solver = binding.CVODE(decay, rtol=1e-6, atol=1e-9, rootfn=root)
    assert solver.solve([0.0, 1.0], np.ones(1)).flag == 2
    assert len(solver.get_info()) > 2 and solver.get_info()['RootsFound'] == (-1,)
    monkeypatch.setattr(binding.cvodes, 'CVodeGetRootInfo', lambda mem, found: -22)
    with pytest.raises(ValueError, match='CVodeGetRootInfo returned SUNDIALS code -22'):
        solver.solve([0.0, 1.0], np.ones(1))
    assert solver.get_info() == {'NumSteps': solver.num_steps} and solver.num_steps > 0
