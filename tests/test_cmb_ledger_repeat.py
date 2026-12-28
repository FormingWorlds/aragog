"""A call that the CMB ledger check refuses is solved once more at rtol 1e-10.

The 15-node solver of ``tests/test_cmb_closure_ledger.py`` runs one Radau call from a mush
profile. A closure with ``c_p/T`` of the blend in place of the slope misses the ledger by about
40 B at rtol 1e-8 and 22 B at rtol 1e-10; the exact closure stays at about 0.2 B and 0.02 B.
The repeat is kept only when its check ran and its miss is within 10 times the bound of the
refused attempt and 10 times its own.
"""

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.conftest import needs_eos
from tests.test_cmb_closure_ledger import _solver

RTOL = 1.0e-8


def _blend_cp(self):
    """``c_p`` of the node blend, the closure that misses the ledger in the mush."""
    return float(np.asarray(self.state.phase_basic.heat_capacity()).flat[0])


def _closure(monkeypatch, fault):
    """Set the CMB closure: ``fault(rtol)`` True gives the blend ``c_p``, else the exact one."""
    from aragog.solver.entropy_solver import EntropySolver

    exact = EntropySolver._cmb_closure_cp
    monkeypatch.setattr(
        EntropySolver,
        '_cmb_closure_cp',
        lambda self: _blend_cp(self) if fault(self.parameters.solver.rtol) else exact(self),
    )


def _record_starts(monkeypatch):
    """Record t_span, y0 and rtol of every scipy integrator call."""
    from aragog.solver import entropy_solver as es

    calls, run = [], es.solve_ivp

    def recorded(fun, t_span, y0, **kw):
        calls.append((tuple(t_span), np.array(y0, dtype=float), kw['rtol']))
        return run(fun, t_span, y0, **kw)

    monkeypatch.setattr(es, 'solve_ivp', recorded)
    return calls


def _call(rtol=RTOL, end_time=20.0):
    """Solver with one accepted 2-yr call, set for a call to ``end_time`` at ``rtol``."""
    solver = _solver(0.9, end_time=2.0, solver_method='radau')
    solver.parameters.solver.rtol = rtol
    solver.solve()
    solver.parameters.solver.end_time = end_time
    return solver


def _solve_without_a_miss(solver, solve):
    """Run ``solve(solver)``; a ledger miss fails the test (the call should have been repeated)."""
    from aragog.solver.entropy_solver import CMBLedgerMissError

    try:
        solve(solver)
    except CMBLedgerMissError as exc:
        pytest.fail(f'a refused call at rtol {solver.parameters.solver.rtol} raised: {exc}')


@pytest.mark.physics_invariant
@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
@pytest.mark.parametrize('rtol', [RTOL, 1.0e-9])
def test_a_refused_call_passes_on_the_repeat_and_the_run_keeps_it(monkeypatch, caplog, rtol):
    """The call misses by more than 10 B at rtol 1e-8 or 1e-9; its repeat at 1e-10 passes. The
    run keeps the repeat, which equals a solve at 1e-10 from the call start, and the rtol is back
    at its value."""
    solver = _call(rtol=rtol)
    _closure(monkeypatch, lambda rtol: rtol > 1.0e-10)
    direct = copy.deepcopy(solver)
    direct.parameters.solver.rtol = 1.0e-10
    direct.solve()
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        _solve_without_a_miss(solver, type(solver).solve)
    assert solver.parameters.solver.rtol == rtol
    np.testing.assert_array_equal(solver._solution.y, direct._solution.y)
    assert solver._solution.t[-1] == pytest.approx(20.0)
    ledger = solver.cmb_ledger
    assert abs(ledger['r']) <= ledger['bound']
    assert {'r', 'bound', 'rel', 'excluded', 'repeat_of'} <= set(ledger)
    refused = ledger['repeat_of']
    assert refused['rtol'] == rtol and abs(refused['r']) > 10.0 * refused['bound']
    assert solver._solution.cmb_ledger_repeat is True
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 0}
    assert solver._cmb_ledger_counts == {'missed': 0, 'excluded': 0}
    lines = [r.getMessage() for r in caplog.records if 'repeat at rtol' in r.getMessage()]
    assert len(lines) == 1 and 'passed' in lines[0], lines


@pytest.mark.physics_invariant
@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
def test_a_call_that_fails_twice_raises_and_keeps_the_call_start(monkeypatch, caplog):
    """The blend closure misses at both tolerances: the call raises the ledger miss with both
    misses, the solver holds the last accepted state and the rtol of the run, and the call
    counts once as missed."""
    from aragog.solver.entropy_solver import CMBClosureError, CMBLedgerMissError

    solver = _call()
    _closure(monkeypatch, lambda rtol: True)
    accepted = solver.get_current_dSdr_cmb()
    with (
        caplog.at_level(logging.WARNING, logger='fwl.aragog'),
        pytest.raises(CMBLedgerMissError, match='repeat at rtol 1e-10') as info,
    ):
        solver.solve()
    assert isinstance(info.value, CMBClosureError)
    assert isinstance(info.value.__cause__, CMBLedgerMissError)
    assert solver.get_current_dSdr_cmb() == accepted
    assert solver.parameters.solver.rtol == RTOL
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}
    assert solver._cmb_ledger_counts['missed'] == 1
    ledger = solver.cmb_ledger
    assert ledger['rtol'] == RTOL and abs(ledger['r']) > 10.0 * ledger['bound']
    assert abs(ledger['repeat']['r']) > 10.0 * ledger['repeat']['bound']
    lines = [r.getMessage() for r in caplog.records if 'repeat at rtol' in r.getMessage()]
    assert len(lines) == 1 and 'failed' in lines[0], lines


@pytest.mark.physics_invariant
@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
@pytest.mark.parametrize(('scale', 'blend'), [(1.03, 0.0), (1.0, 0.30), (1.0, 0.45)])
def test_a_closure_error_is_not_kept_by_the_repeat(monkeypatch, scale, blend):
    """A closure 3 % off, or blended 30 % or 45 % toward the blend ``c_p``, is refused at
    rtol 1e-8. Its miss hardly falls at 1e-10, while the bound of the repeat grows, so a repeat
    judged against its own bound alone would be kept; the keep rule refuses it."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    solver = _call()
    exact = EntropySolver._cmb_closure_cp
    monkeypatch.setattr(
        EntropySolver,
        '_cmb_closure_cp',
        lambda self: scale * (exact(self) + blend * (_blend_cp(self) - exact(self))),
    )
    with pytest.raises(CMBLedgerMissError, match='keep rule'):
        solver.solve()
    ledger = solver.cmb_ledger
    assert abs(ledger['r']) > 10.0 * ledger['bound']
    # the repeat keeps the miss, so the bound of the refused attempt refuses it again
    assert abs(ledger['repeat']['r']) > 10.0 * ledger['bound']
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
def test_the_repeat_starts_from_the_call_start(monkeypatch):
    """Both attempts start the integrator from the same time span and the same state."""
    solver = _call()
    _closure(monkeypatch, lambda rtol: rtol > 1.0e-10)
    calls = _record_starts(monkeypatch)
    solver.solve()
    assert [c[2] for c in calls] == [RTOL, 1.0e-10]
    assert calls[0][0] == calls[1][0]
    np.testing.assert_array_equal(calls[0][1], calls[1][1])


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(900)
def test_the_repeat_starts_from_the_call_start_with_the_lid(monkeypatch):
    """With the sub-grid lid and a lid set before the call, both attempts start from the same
    state, the lid slots included, and the kept solution starts from the set lid. The CMB heat
    of this call is far below its bound, so the check raises the miss at rtol 1e-8 by hand."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.conftest import EOS_DIR, entropy_eos_copy
    from tests.test_entropy_solver_bc_dispatch_smoke import _build

    p = _build(core_bc='energy_balance', outer_bc=1, inner_bc=1, n_nodes=10, end_time=1.0)
    p.boundary_conditions.subgrid_lid = True
    p.boundary_conditions.normalize()
    p.solver.solver_method, p.solver.rtol = 'radau', RTOL
    solver = EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR))
    solver.initialize()
    solver.set_initial_entropy(3050.0)
    solver.set_initial_lid(2.0, -1.0e9)
    _refused_at_1e8(monkeypatch)
    calls = _record_starts(monkeypatch)
    solver.solve()
    assert solver._lid_on and solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 0}
    assert [c[2] for c in calls] == [RTOL, 1.0e-10]
    assert calls[0][0] == calls[1][0]
    np.testing.assert_array_equal(calls[0][1], calls[1][1])
    np.testing.assert_array_equal(solver._solution.y[-2:, 0], [2.0, -1.0e9])


def _refused_at_1e8(monkeypatch):
    """Let the ledger check raise its miss after the real check while the rtol is above 1e-10,
    with a refused miss of 20 B, as a solver error that falls at the repeat would give."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    check = EntropySolver._check_cmb_ledger

    def refuse(self, *args, **kw):
        check(self, *args, **kw)
        if self.parameters.solver.rtol > 1.0e-10:
            self.cmb_ledger = {**self.cmb_ledger, 'r': 20.0 * self.cmb_ledger['bound']}
            raise CMBLedgerMissError('CMB closure fault in the probe call')

    monkeypatch.setattr(EntropySolver, '_check_cmb_ledger', refuse)


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(1200)
@pytest.mark.parametrize(
    ('core_bc', 'method'), [('energy_balance', 'cvode'), ('core_module', 'radau')]
)
def test_the_kept_repeat_equals_a_solve_at_1e10_on_cvode_and_core_module(
    monkeypatch, core_bc, method
):
    """On the CVODE integrator and with the core_module ledger (in K), a call refused at rtol
    1e-8 keeps a repeat equal to a solve at 1e-10 from the same start."""
    from tests.conftest import EOS_DIR, entropy_eos_copy
    from tests.test_cmb_closure_ledger import _profile
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build

    if method == 'cvode':
        pytest.importorskip('sundials4py')
        solver = _solver(0.9, end_time=20.0, solver_method='cvode', use_jax_jacobian=False)
    else:
        eos = entropy_eos_copy(EOS_DIR)
        solver = _build(
            'core_module', eos, CORE_MODULE_PARAMS, end_time=2.0, solver_method=method
        )
        S = _profile(solver, eos, 0.9)
        solver.set_initial_entropy(S)
        t_m = float(np.asarray(eos.temperature(solver._P_basic_flat[:1], S[:1])).item())
        solver.set_initial_core_temperature(t_m + 50.0)
        solver.set_initial_entropy(S)
    assert solver._core_bc == core_bc
    solver.parameters.solver.rtol = RTOL
    _refused_at_1e8(monkeypatch)
    direct = copy.deepcopy(solver)
    direct.parameters.solver.rtol = 1.0e-10
    direct.solve()
    solver.solve()
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 0}
    assert solver.parameters.solver.rtol == RTOL
    np.testing.assert_array_equal(solver._solution.y, direct._solution.y)
    assert solver.cmb_ledger['repeat_of']['rtol'] == RTOL


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(900)
def test_the_repeat_counters_add_up_over_calls(monkeypatch):
    """2 refused calls that pass on repeat count 2 repeats; a call that passes at once adds
    none and keeps ``cmb_ledger_repeat`` False."""
    fault = {'on': True}
    solver = _call(end_time=10.0)
    _closure(monkeypatch, lambda rtol: fault['on'] and rtol > 1.0e-10)
    solver.solve()
    solver.parameters.solver.end_time = 20.0
    solver.solve()
    assert solver._cmb_ledger_repeats == {'repeated': 2, 'failed': 0}
    fault['on'] = False
    solver.parameters.solver.end_time = 25.0
    solver.solve()
    assert solver._cmb_ledger_repeats == {'repeated': 2, 'failed': 0}
    assert solver._solution.cmb_ledger_repeat is False
    assert 'repeat_of' not in solver.cmb_ledger


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
@pytest.mark.parametrize('rtol', [5.0e-10, 1.0e-10, 5.0e-11])
def test_no_repeat_below_rtol_1e9(monkeypatch, rtol):
    """A call at an rtol below 1e-9 raises its ledger miss at once: from there the repeat at
    1e-10 cannot tell a solver error from a closure error."""
    from aragog.solver.entropy_solver import CMBLedgerMissError

    solver = _call(rtol=rtol)
    _closure(monkeypatch, lambda r: True)
    calls = _record_starts(monkeypatch)
    with pytest.raises(CMBLedgerMissError, match='CMB closure fault') as info:
        solver.solve()
    assert info.value.__cause__ is None and len(calls) == 1
    assert solver._cmb_ledger_repeats == {'repeated': 0, 'failed': 0}
    assert solver.parameters.solver.rtol == rtol


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
def test_no_repeat_for_a_slope_fault(monkeypatch):
    """A slope fault is not a ledger miss: it raises at once, with no repeat."""
    from aragog.solver import entropy_solver as es

    solver = _call()

    def faulty(self):
        raise es.CMBClosureError('CMB fault at the probe')

    monkeypatch.setattr(es.EntropySolver, '_cmb_closure_cp', faulty)
    calls = _record_starts(monkeypatch)
    with pytest.raises(es.CMBClosureError, match='at the probe') as info:
        solver.solve()
    assert not isinstance(info.value, es.CMBLedgerMissError) and len(calls) == 1
    assert solver._cmb_ledger_repeats == {'repeated': 0, 'failed': 0}


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
@pytest.mark.parametrize('kind', ['slope', 'closure', 'status', 'range', 'value', 'runtime'])
def test_a_repeat_that_fails_another_way(monkeypatch, kind):
    """A slope fault, a CMB closure fault from the integrator, a failed integrator status or a state outside the
    EOS tables in the repeat raises the ledger miss chained to it; a ValueError or a plain
    RuntimeError propagates as it is. Either way the solver is at the call start, with the rtol, tolerances and stop flag of
    the refused attempt and its ledger terms; the repeat's terms are None, as its check did
    not run."""
    from scipy.optimize import OptimizeResult

    from aragog.solver import entropy_solver as es

    exact = es.EntropySolver._cmb_closure_cp

    def closure(self):
        if self.parameters.solver.rtol > 1.0e-10:
            return _blend_cp(self)
        if kind == 'slope':
            raise es.CMBClosureError('CMB closure: node slope (dT/dS)_P = -1 at the probe')
        return exact(self)

    solver = _call()
    monkeypatch.setattr(es.EntropySolver, '_cmb_closure_cp', closure)
    accepted = solver.get_current_dSdr_cmb()
    run = es.solve_ivp

    def integrator(fun, t_span, y0, **kw):
        if kw['rtol'] > 1.0e-10 or kind == 'slope':
            return run(fun, t_span, y0, **kw)
        if kind == 'value':
            raise ValueError('integrator probe')
        if kind == 'runtime':
            raise RuntimeError('integrator probe')
        if kind == 'range':
            raise es.AcceptedStateRangeError('range probe')
        if kind == 'closure':
            raise es.CMBClosureError('closure probe')
        y = np.asarray(y0, dtype=float).reshape(-1, 1)
        return OptimizeResult(t=np.array(t_span[:1]), y=y, status=-1, message='probe', nfev=1)

    monkeypatch.setattr(es, 'solve_ivp', integrator)
    if kind in ('value', 'runtime'):
        with pytest.raises((ValueError, RuntimeError), match='integrator probe') as info:
            solver.solve()
        assert type(info.value) is {'value': ValueError, 'runtime': RuntimeError}[kind]
    else:
        with pytest.raises(es.CMBLedgerMissError, match='repeat at rtol 1e-10') as info:
            solver.solve()
        err = info.value.__cause__
        assert err is not None and info.value.__context__ is err
        assert isinstance(err.__context__, es.CMBLedgerMissError), repr(err.__context__)
    assert solver.get_current_dSdr_cmb() == accepted
    assert solver.parameters.solver.rtol == RTOL
    assert solver._call_tol[1] == solver._lid_call_tol[1] == RTOL
    assert solver.stop_early is False
    ledger = solver.cmb_ledger
    assert abs(ledger['r']) > 10.0 * ledger['bound'] and ledger['rtol'] == RTOL
    assert ledger['repeat'] is None
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}


_LID_ATTRS = ('_lid_handover_time', '_lid_y', '_lid_active', '_lid_last')


def _stub_solver(rtol, outcomes):
    """Object with the attributes ``EntropySolver.solve`` reads, and a stub of the call body
    that acts by ``outcomes``, one per attempt: 'pass' (a small miss), 'miss' (refused),
    'same' (checked, with the miss of the refused attempt), 'skip' (check skipped), 'stop'
    (failed status), 'closure' (a slope fault), 'range' (a state outside the tables),
    'diffusivity' (an invalid eddy diffusivity), 'error'
    (a ValueError), 'interrupt' (a KeyboardInterrupt), 'surface' (the surface passes its
    temperature cap) or 'nested' (a floor-discard solve inside
    the call), 'early' (a slope fault before its ledger is set), 'skip_small' (check skipped,
    with a miss within both bounds); 'wide' is a refusal at (30, 2)
    and 'r15', 'r25', 'r15b1', 'r25b3' checked repeats at (15, 2), (25, 2), (15, 1), (25, 3).
    Each attempt leaves its own lid state."""
    from aragog.solver.entropy_solver import (
        AcceptedStateRangeError,
        CMBClosureError,
        CMBLedgerMissError,
        EntropySolver,
        MLTDiffusivityError,
        SurfaceChangeError,
    )

    start = SimpleNamespace(tag='start')
    stub = EntropySolver.__new__(EntropySolver)
    vars(stub).update(
        parameters=SimpleNamespace(solver=SimpleNamespace(rtol=rtol, end_time=1.0)),
        _solution=start,
        _S0=np.arange(4.0),
        _cmb_ledger_counts={'missed': 0, 'excluded': 0},
        _cmb_ledger_repeats={'repeated': 0, 'failed': 0},
        cmb_ledger=None,
        stop_early=False,
        _call_tol=(0.0, rtol),
        _lid_call_tol=(0.0, rtol),
        seen=[],
        lid_left=[],
    )
    terms = {
        'pass': (0.001, 1.0),
        'miss': (1.0, 0.01),
        'wide': (30.0, 2.0),
        'same': (1.0, 1.0),
        'skip': (1.0, 1.0),
        'skip_small': (0.001, 1.0),
        'r15': (15.0, 2.0),
        'r25': (25.0, 2.0),
        'r15b1': (15.0, 1.0),
        'r25b3': (25.0, 3.0),
    }

    def body(_floor_discard=None, _start=None):
        kind = outcomes[len(stub.seen)]
        k = len(stub.seen)
        stub.seen.append((stub.parameters.solver.rtol, _start, _floor_discard))
        if kind == 'early':
            raise CMBClosureError('early probe')
        stub.stop_early = kind == 'stop'
        stub._call_tol = stub._lid_call_tol = (0.0, stub.parameters.solver.rtol)
        lid = (float(k), np.array([k, 1.0]), bool(k % 2), SimpleNamespace(k=k))
        for name, value in zip(_LID_ATTRS, lid):
            setattr(stub, name, value)
        stub.lid_left.append(lid)
        r, b = terms.get(kind, (None, None))
        excluded = kind in ('skip', 'skip_small')
        stub.cmb_ledger = None if r is None else {'r': r, 'bound': b, 'excluded': excluded}
        if kind == 'nested':
            EntropySolver.solve(stub, _floor_discard='probe floor', _start=_start)
        if kind in ('miss', 'wide'):
            stub._cmb_ledger_counts['missed'] += 1
            stub._solution = _start
            raise CMBLedgerMissError('CMB closure fault in the probe call')
        errors = {
            'closure': CMBClosureError,
            'range': AcceptedStateRangeError,
            'diffusivity': MLTDiffusivityError,
            'error': ValueError,
            'interrupt': KeyboardInterrupt,
            'surface': SurfaceChangeError,
        }
        if kind in errors:
            raise errors[kind]('probe')
        stub._solution = SimpleNamespace(tag='new', t=np.array([0.0, 1.0]))

    stub._solve_call = body
    return stub, start


@pytest.mark.unit
@pytest.mark.parametrize('first', ['miss', 'nested'])
def test_step_total_resets_only_at_call_entry(first):
    """A ledger repeat or floor call retains the work of the first attempt."""
    from aragog.solver.entropy_solver import EntropySolver

    stub, _ = _stub_solver(1e-8, [first, 'pass'])
    body = stub._solve_call
    stub._call_steps = 17
    counts = []

    def counted(*args, **kwargs):
        """Record the total before each attempt and charge its steps."""
        counts.append(stub._call_steps)
        stub._call_steps += 3
        body(*args, **kwargs)

    stub._solve_call = counted
    EntropySolver.solve(stub)
    assert counts == [0, 3]
    assert stub._call_steps == 6


_REPEAT_RTOLS = st.one_of(
    st.floats(1.0e-12, 1.0e-6),
    st.sampled_from([1.0e-8, 1.0e-9, np.nextafter(1.0e-9, 0.0), 5.0e-10, 1.0e-10, 1.0e-7]),
)


@pytest.mark.unit
@settings(max_examples=400, deadline=None)
@given(
    rtol=_REPEAT_RTOLS,
    first=st.sampled_from(['pass', 'miss']),
    second=st.sampled_from(
        ['pass', 'miss', 'same', 'skip', 'stop', 'closure', 'range', 'error']
    ),
)
def test_the_repeat_restores_the_rtol_and_counts_each_call_once(rtol, first, second):
    """Over the rtol range and every outcome pair: a repeat runs only after a miss at an rtol of
    1e-9 or above and starts from the call start; it is kept only on a small checked miss; a
    ValueError propagates as it is and every other failure raises the ledger miss; a raise
    leaves the call-start solution, stop flag, tolerances and lid state of the refused attempt;
    the rtol is restored and the counters agree with the outcome."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, start = _stub_solver(rtol, [first, second])
    repeat = bool(first == 'miss' and rtol >= 1.0e-9)
    kept = repeat and second == 'pass'
    fails = first == 'miss' and not kept
    if fails:
        error = ValueError if repeat and second == 'error' else CMBLedgerMissError
        with pytest.raises(error) as info:
            EntropySolver.solve(stub)
        assert type(info.value) is error
        assert stub._solution is start and stub.stop_early is False
        assert stub._call_tol == stub._lid_call_tol == (0.0, rtol)
        left = stub.lid_left[0]
        assert stub._lid_handover_time == left[0] and stub._lid_last is left[3]
        assert stub._lid_y is left[1] and stub._lid_active is left[2]
        if repeat:
            assert stub.cmb_ledger['rtol'] == rtol and stub.cmb_ledger['r'] == 1.0
    else:
        _solve_without_a_miss(stub, EntropySolver.solve)
        assert stub._solution.tag == 'new'
        assert stub._solution.cmb_ledger_repeat is repeat
    assert stub.parameters.solver.rtol == rtol
    assert [s[0] for s in stub.seen] == ([rtol, 1.0e-10] if repeat else [rtol])
    assert all(s[1] is start for s in stub.seen)
    assert stub._cmb_ledger_repeats == {
        'repeated': int(repeat),
        'failed': int(repeat and not kept),
    }
    assert stub._cmb_ledger_counts['missed'] == int(fails)


@pytest.mark.unit
@settings(max_examples=500, deadline=None)
@given(
    b_ref=st.floats(1.0e-30, 1.0e30),
    r_rep=st.floats(-1.0e31, 1.0e31, allow_nan=False),
    b_rep=st.floats(1.0e-30, 1.0e30),
)
def test_the_keep_rule_is_the_check_at_both_bounds(b_ref, r_rep, b_rep):
    """A repeat is kept exactly when it misses by at most 10 times both bounds; a NaN miss or
    bound is never kept."""
    from aragog.solver.entropy_solver import _repeat_keeps

    assert _repeat_keeps(b_ref, r_rep, b_rep) == (abs(r_rep) <= 10.0 * min(b_ref, b_rep))
    assert not _repeat_keeps(b_ref, float('nan'), b_rep)
    assert not _repeat_keeps(b_ref, r_rep, float('nan'))
    assert not _repeat_keeps(float('nan'), r_rep, b_rep)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('b_ref', 'r_rep', 'b_rep', 'kept'),
    [
        (2.0, 20.0, 3.0, True),
        (3.0, -20.0, 2.0, True),
        (2.0, 21.0, 3.0, False),
        (3.0, 21.0, 2.0, False),
    ],
)
def test_the_keep_rule_at_the_edge_of_each_bound(b_ref, r_rep, b_rep, kept):
    """A miss of exactly 10 times the smaller bound is kept; one 5 % above it is not, at
    either bound."""
    from aragog.solver.entropy_solver import _repeat_keeps

    assert _repeat_keeps(b_ref, r_rep, b_rep) is kept


@pytest.mark.unit
def test_a_skipped_check_of_the_repeat_is_not_kept_whatever_its_miss():
    """A repeat whose check skipped the call is not kept even when its miss is within both
    bounds: the skipped check gives no miss to judge."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, start = _stub_solver(RTOL, ['miss', 'skip_small'])
    with pytest.raises(CMBLedgerMissError, match='its check did not run'):
        EntropySolver.solve(stub)
    assert stub._solution is start and stub._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}


@pytest.mark.unit
@pytest.mark.parametrize(
    ('second', 'kept'), [('r15', True), ('r25', False), ('r15b1', False), ('r25b3', False)]
)
def test_the_keep_rule_takes_the_smaller_of_the_2_bounds(second, kept):
    """A call refused at (30, 2): a repeat at (15, 2) is kept; (25, 2) misses by more than 10
    times both bounds, (15, 1) by more than 10 times its own and (25, 3) by more than 10 times
    the refused one, so these 3 raise."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, start = _stub_solver(RTOL, ['wide', second])
    if kept:
        EntropySolver.solve(stub)
        assert stub._solution.cmb_ledger_repeat is True
    else:
        with pytest.raises(CMBLedgerMissError, match='keep rule'):
            EntropySolver.solve(stub)
        assert stub._solution is start
    assert stub._cmb_ledger_repeats == {'repeated': 1, 'failed': int(not kept)}


@pytest.mark.unit
def test_a_repeat_whose_surface_passes_its_cap_is_not_a_failed_one(caplog):
    """The caller answers a passed surface cap with a shorter call. The repeat hands the error on,
    puts back the call start and the refused terms, and counts and logs no failed repeat."""
    from aragog.solver.entropy_solver import EntropySolver, SurfaceChangeError

    stub, start = _stub_solver(RTOL, ['miss', 'surface'])
    with pytest.raises(SurfaceChangeError, match='probe'):
        EntropySolver.solve(stub)
    assert stub._cmb_ledger_repeats == {'repeated': 1, 'failed': 0} and not caplog.records
    assert stub._solution is start and stub.cmb_ledger['r'] == 1.0


@pytest.mark.unit
def test_repeat_preserves_the_diffusivity_fault_as_the_cause():
    """A failed repeat at the threshold restores the start and retains both exceptions."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, MLTDiffusivityError

    solver, start = _stub_solver(1e-9, ['miss', 'diffusivity'])
    with pytest.raises(CMBLedgerMissError, match='repeat at rtol 1e-10') as info:
        solver.solve()

    fault = info.value.__cause__
    assert isinstance(fault, MLTDiffusivityError)
    assert isinstance(fault.__context__, CMBLedgerMissError)
    assert solver._solution is start
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}


@pytest.mark.unit
def test_a_repeat_that_fails_before_its_check_records_no_repeat_terms():
    """A repeat that fails before it sets its ledger leaves None under 'repeat', not the
    refused terms."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, _ = _stub_solver(RTOL, ['miss', 'early'])
    with pytest.raises(CMBLedgerMissError, match='early probe'):
        EntropySolver.solve(stub)
    assert stub.cmb_ledger['r'] == 1.0 and stub.cmb_ledger['repeat'] is None


@pytest.mark.unit
@pytest.mark.parametrize('rtol', [0.0, float('nan')])
def test_a_zero_or_nan_rtol_raises_the_miss_without_a_repeat(rtol):
    """An rtol of 0 or NaN gives no repeat; the call raises its ledger miss as it is."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, start = _stub_solver(rtol, ['miss', 'pass'])
    with pytest.raises(CMBLedgerMissError) as info:
        EntropySolver.solve(stub)
    assert info.value.__cause__ is None and len(stub.seen) == 1
    assert stub._cmb_ledger_repeats == {'repeated': 0, 'failed': 0}


@pytest.mark.unit
def test_an_interrupt_in_the_repeat_restores_the_call_start_and_is_not_a_failed_repeat():
    """A KeyboardInterrupt in the repeat propagates as it is, with the solver at the call
    start, and does not count as a failed repeat."""
    from aragog.solver.entropy_solver import EntropySolver

    stub, start = _stub_solver(RTOL, ['miss', 'interrupt'])
    with pytest.raises(KeyboardInterrupt):
        EntropySolver.solve(stub)
    assert stub._solution is start and stub.parameters.solver.rtol == RTOL
    assert stub._cmb_ledger_repeats == {'repeated': 1, 'failed': 0}
    assert stub.cmb_ledger['rtol'] == RTOL and stub.cmb_ledger['repeat'] is None
    assert stub._cmb_ledger_counts['missed'] == 1 and stub.stop_early is False
    assert stub._call_tol == stub._lid_call_tol == (0.0, RTOL)
    left = stub.lid_left[0]
    assert stub._lid_handover_time == left[0] and stub._lid_y is left[1]
    assert stub._lid_active is left[2] and stub._lid_last is left[3]


@pytest.mark.unit
@pytest.mark.parametrize('second', ['skip', 'same'])
def test_a_repeat_without_a_small_checked_miss_is_not_kept(caplog, second):
    """A repeat whose check is skipped (a flat table cell) gives no miss to judge, and a repeat
    with the refused miss shows a closure error: both raise the ledger miss."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, start = _stub_solver(RTOL, ['miss', second])
    with (
        caplog.at_level(logging.WARNING, logger='fwl.aragog'),
        pytest.raises(CMBLedgerMissError, match='keep rule'),
    ):
        EntropySolver.solve(stub)
    assert stub._solution is start and stub._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}
    assert stub.cmb_ledger['repeat']['excluded'] is (second == 'skip')
    assert 'the repeat at rtol 1e-10 failed (the keep rule' in caplog.text


@pytest.mark.unit
def test_a_floor_discard_solve_inside_a_call_does_not_repeat():
    """The floor-discard solve that a call starts inside itself raises its miss without a
    repeat, so a refused call is repeated once at most."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, _ = _stub_solver(RTOL, ['nested', 'miss', 'miss', 'pass'])
    with pytest.raises(CMBLedgerMissError):
        EntropySolver.solve(stub)
    assert stub._cmb_ledger_repeats == {'repeated': 1, 'failed': 1}
    assert [(s[0], s[2]) for s in stub.seen] == [
        (RTOL, None),
        (RTOL, 'probe floor'),
        (1.0e-10, None),
    ]


@pytest.mark.unit
@pytest.mark.timeout(30)
@settings(deadline=None)
@given(time=st.one_of(st.just(np.nan), st.floats(min_value=0, allow_infinity=False)))
def test_failed_repeat_keeps_the_accepted_handover_time(time):
    """Neither rejected attempt supplies the handover time of the accepted state."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver

    stub, start = _stub_solver(RTOL, ['miss', 'miss'])
    stub._lid_on = True
    stub._lid_handover_time = time
    with pytest.raises(CMBLedgerMissError, match='repeat at rtol'):
        EntropySolver.solve(stub)
    assert stub._solution is start and len(stub.seen) == 2
    np.testing.assert_equal(stub._lid_handover_time, time)


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
def test_a_failed_repeat_keeps_only_the_lid_diagnostics_of_the_refused_attempt(monkeypatch):
    """The lid hands over inside the call at both rtol values, at 2 times. After a failed repeat
    the arrays describe the refused attempt and the handover time belongs to the call start."""
    from aragog.solver.entropy_solver import CMBLedgerMissError, EntropySolver
    from tests.conftest import EOS_DIR, entropy_eos_copy
    from tests.test_subgrid_lid_solver import _top_at

    solver = _top_at(entropy_eos_copy(EOS_DIR), 0.2)
    solver.parameters.solver.rtol = RTOL
    original = solver._lid_handover_time
    left, body = [], EntropySolver._solve_call

    def refused(self, *args, **kw):
        raise CMBLedgerMissError('CMB closure fault in the probe call')

    def recorded(self, *args, **kw):
        try:
            return body(self, *args, **kw)
        finally:
            left.append({n: copy.deepcopy(getattr(self, n, None)) for n in _LID_ATTRS})

    monkeypatch.setattr(EntropySolver, '_compute_step_energy_integrals', refused)
    monkeypatch.setattr(EntropySolver, '_solve_call', recorded)
    with pytest.raises(CMBLedgerMissError, match='repeat at rtol 1e-10'):
        solver.solve()
    assert len(left) == 2 and left[0]['_lid_handover_time'] != left[1]['_lid_handover_time']
    assert 0.0 < left[0]['_lid_handover_time'] < 1.0
    np.testing.assert_equal(solver._lid_handover_time, original)
    for name in _LID_ATTRS[1:3]:
        np.testing.assert_array_equal(getattr(solver, name), left[0][name])
    assert solver._lid_last.delta == left[0]['_lid_last'].delta


@pytest.mark.unit
@pytest.mark.parametrize('changed', ['state', 'solution'])
def test_a_changed_start_state_stops_the_repeat(changed):
    """The repeat refuses to run when the refused attempt changed the state vector or left
    another solution than the one held at the call start."""
    from aragog.solver.entropy_solver import EntropySolver

    stub, _ = _stub_solver(RTOL, ['miss', 'pass'])
    body = stub._solve_call

    def moves_the_start(*args):
        if changed == 'state':
            stub._S0 = stub._S0 + 1.0
        try:
            body(*args)
        finally:
            if changed == 'solution':
                stub._solution = SimpleNamespace(tag='stale')

    stub._solve_call = moves_the_start
    with pytest.raises(RuntimeError, match='start state'):
        EntropySolver.solve(stub)
    assert len(stub.seen) == 1


@pytest.mark.smoke
@needs_eos
@pytest.mark.timeout(600)
def test_a_step_bound_stop_in_the_repeat_is_not_a_failed_repeat(monkeypatch, caplog):
    """A repeat that the step bound stops ends the call with the step-bound error itself: it is
    not counted as a failed repeat, not logged as a repeat outcome, and the solver is back at
    the call start with the rtol of the refused attempt."""
    from aragog.solver import entropy_solver as es

    solver = _call()
    _closure(monkeypatch, lambda rtol: rtol > 1.0e-10)
    accepted = solver.get_current_dSdr_cmb()
    run = es.solve_ivp

    def integrator(fun, t_span, y0, **kw):
        if kw['rtol'] > 1.0e-10:
            return run(fun, t_span, y0, **kw)
        raise es.AragogStepBoundError(2.0, 20.0, 5.0, 11, 10)

    monkeypatch.setattr(es, 'solve_ivp', integrator)
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        with pytest.raises(es.AragogStepBoundError, match='after 11 CVODE steps'):
            solver.solve()
    assert solver._cmb_ledger_repeats == {'repeated': 1, 'failed': 0}
    assert not any('the repeat at rtol' in r.getMessage() for r in caplog.records)
    assert solver.get_current_dSdr_cmb() == accepted
    assert solver.parameters.solver.rtol == RTOL
