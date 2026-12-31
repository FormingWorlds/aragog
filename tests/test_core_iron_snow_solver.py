"""The falling-crystal core in the entropy solver: commit, retry, lifts, stops and the ledger.

The shell state of the core moves only when ``set_initial_entropy`` accepts the end of the
last call, by a start T_core equal to its end bit for bit: a call starts from the committed
state and writes its end apart. So a call that the caller rejects (the entry state vector or
the solution before the call put back, a shorter call) counts 0 times. The
core sits at 300 GPa at its top, which puts its first crystals (5918 K at 1 wt% S) above a
liquid mantle base, so a call of a few decades crosses many knots.
"""

from __future__ import annotations

import importlib.util
import logging

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from tests.conftest import entropy_eos_copy, needs_eos

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(300),
    needs_eos,
    pytest.mark.skipif(importlib.util.find_spec('sundials4py') is None, reason='needs CVODE'),
]

FALL = {
    'rho_cen': 12500.0,
    'length_scale': 7200e3,
    'alpha': 1.35e-5,
    'c_p': 840.0,
    'p_cmb': 300e9,
    'adiabat_mode': 'power_law',
    'melting_curve': 'alloy',
    'w_S': 0.01,
    'D_S': 0.0,
    'beta_S': 0.5,
    'latent_heat': 7.0e5,
    'q_radio': 0.0,
    'freezing': 'fall',
}
# A steeper adiabat: the core freezes from the top in zones (the sweep acts), which the centre
# model refuses (top-down growth); first crystals at 5719.7 K over a base at 5604 K.
SNOW = {**FALL, 'adiabat_exponent': 0.6, 'w_S': 0.005}


@pytest.fixture(scope='module')
def eos():
    from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR

    return entropy_eos_copy(EOS_DIR, identity_alpha=True)


@pytest.fixture(scope='module')
def centre_end(eos):
    """The centre model on the 60 yr call from 0.5 K above the first crystals of FALL, which
    freezes from the centre, at tight tolerances: its core temperature [K] at the end."""
    from aragog.solver.entropy_solver import EntropySolver

    t0 = _solver(eos, 1.0).core_snow.path.t_first + 0.5
    p = _params(60.0, core={**FALL, 'freezing': 'centre'}, tight=True)
    centre = EntropySolver(p, entropy_eos=eos)
    centre.initialize()
    centre.set_initial_core_temperature(t0)
    centre.set_initial_entropy(np.linspace(7000.0, 6700.0, centre._n_stag))
    centre.solve()
    return float(_end(centre)[centre._n_stag + 1])


def _miss(out):
    return abs(out.step_dE_core_J / out.step_dE_F_cmb_J + 1.0)


def _params(end, lid=False, method='cvode', core=None, tight=False):
    from tests.test_entropy_solver_bc_dispatch_smoke import _build

    p = _build(core_bc='core_module', outer_bc=1, inner_bc=1, n_nodes=10, end_time=end)
    if tight:  # the ledger miss falls with both; at 1e-6 it scatters from 1e-5 to 5e-5
        p.solver.rtol, p.solver.atol = 1e-8, 1e-11
    p.energy.solver_method = method
    p.energy.use_jax_jacobian = False
    p.boundary_conditions.core_module_params = dict(core or FALL)
    p.boundary_conditions.subgrid_lid = lid
    p.boundary_conditions.normalize()
    return p


def _solver(eos, end, lid=False, above=0.5, core=None, tight=False):
    """A solver whose core starts ``above`` K over its first crystals, on a liquid base."""
    from aragog.solver.entropy_solver import EntropySolver

    s = EntropySolver(_params(end, lid, core=core, tight=tight), entropy_eos=eos)
    s.initialize()
    s.set_initial_core_temperature(s.core_snow.path.t_first + above)
    s.set_initial_entropy(np.linspace(7000.0, 6700.0, s._n_stag))
    return s


def _end(s):
    return np.asarray(s._solution.y)[:, -1]


def _end_t0(s):
    """T_core at the start of the last call."""
    return float(np.asarray(s._solution.y)[s._n_stag + 1, 0])


def _next_call(s, start, end, t_core=None):
    """The next call as a coupled run makes it: reset, then the entropy of the last end."""
    y = _end(s)
    s.parameters.solver.start_time, s.parameters.solver.end_time = start, end
    s.reset()
    s.set_initial_core_temperature(float(y[s._n_stag + 1]) if t_core is None else t_core)
    s.set_initial_entropy(y[: s._n_stag])


@pytest.mark.physics_invariant
@pytest.mark.timeout(790)  # 3x the 261 s of a slow runner
@pytest.mark.parametrize('lid', [False, True])
def test_a_rejected_call_counts_zero_times(eos, lid):
    """A call the caller rejects, followed by a shorter call from the same entry state vector
    (``reset()``, the entry vector, solve again), ends bit for bit where the shorter call alone
    ends, in the state vector and in the shells; the next call then starts from its end."""
    a = _solver(eos, 100.0, lid)
    entry = a._S0.copy()
    a.solve()
    rejected = a.core_snow.result
    a.parameters.solver.end_time = 40.0
    a.reset()
    a._S0 = entry.copy()
    a.solve()
    b = _solver(eos, 40.0, lid)
    b.solve()
    np.testing.assert_array_equal(_end(a), _end(b))
    assert a.core_snow.result == b.core_snow.result
    # the rejected call grew more crystals, so counting it would show
    assert rejected.inner_core > 1.2 * b.core_snow.result.inner_core > 0.0
    for s in (a, b):
        _next_call(s, 40.0, 60.0)
    assert a.core_snow.entry == b.core_snow.entry == b.core_snow.result


def _accepted_then(eos, lid, end_b):
    """A solver after an accepted call of 20 yr and a returned call to ``end_b`` yr."""
    s = _solver(eos, 20.0, lid)
    s.solve()
    _next_call(s, 20.0, end_b)
    accepted, before = s.core_snow.entry, s._solution
    entry = s._S0.copy()
    s.solve()
    assert s.core_snow.result.t_min < accepted.t_min  # the returned call grew crystals
    return s, accepted, before, entry


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lid', [False, True])
@pytest.mark.parametrize('path', ['exception', 'restore'])
def test_a_rejected_call_leaves_the_accepted_state(eos, lid, path):
    """A returned call that the caller rejects, by the entry state vector as its solution (the
    path of a failed step) or by the solution before the call put back, leaves the accepted
    state; the next call from there ends bit for bit where the same call ends without it."""
    s, accepted, before, entry = _accepted_then(eos, lid, 40.0)
    if path == 'exception':
        s._solution = OptimizeResult(y=entry.reshape(-1, 1), t=np.array([20.0]), status=0)
    else:
        s._solution = before
    s.parameters.solver.start_time, s.parameters.solver.end_time = 20.0, 30.0
    s.reset()
    s.set_initial_core_temperature(None)
    s.set_initial_entropy(entry[: s._n_stag])
    assert s.core_snow.entry == accepted
    s.solve()
    alone = _solver(eos, 20.0, lid)
    alone.solve()
    _next_call(alone, 20.0, 30.0)
    alone.solve()
    np.testing.assert_array_equal(_end(s), _end(alone))
    assert s.core_snow.result == alone.core_snow.result


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lid', [False, True])
@pytest.mark.parametrize('offset', ['ulp_up', 'ulp_down', 1.7e-4, -1.7e-4])
def test_a_start_near_a_returned_end_does_not_take_it(eos, lid, offset):
    """The end of a returned call is taken only by a start T_core equal to it bit for bit: a
    start 1 ulp or 1.7e-4 K from it, which is also not
    the start of the call, stops with a message and leaves the accepted state. 1 ulp is the
    smallest row step of the core temperature in coupled core_module runs."""
    s, accepted, _, _ = _accepted_then(eos, lid, 40.0)
    end = s.core_snow.result.t_core
    if isinstance(offset, str):
        t0 = float(np.nextafter(end, np.inf if offset == 'ulp_up' else -np.inf))
    else:
        t0 = end + offset
    assert t0 != end
    with pytest.raises(ValueError, match='neither'):
        _next_call(s, 40.0, 41.0, t_core=t0)
    assert s.core_snow.entry == accepted


@pytest.mark.parametrize('shift', [30.0, -30.0])
def test_a_hot_core_takes_a_changed_start(eos, shift):
    """Above the first crystals no shell moves, so a start T_core that the caller changes (a
    structure carry, a lift) after a call goes on with no message, also 30 K lower."""
    s = _solver(eos, 1.0, above=200.0)
    s.solve()
    first = s.core_snow.path.t_first
    _next_call(s, 1.0, 2.0, t_core=s.core_snow.result.t_core + shift)
    s.solve()
    assert s.core_snow.entry.t_min == s.core_snow.result.t_min == first
    assert s.core_snow.result.inner_core == 0.0


@pytest.mark.physics_invariant
def test_a_longer_table_changes_no_bit(eos):
    """The table a call reads does not depend on how far the path reaches below it: the same
    call on a path extended 300 K further ends bit for bit where it ends on its own."""
    a, b = _solver(eos, 20.0), _solver(eos, 20.0)
    b.core_snow.path.extend(b.core_snow.path.t_first - 300.0)
    for s in (a, b):
        s.solve()
    np.testing.assert_array_equal(_end(a), _end(b))
    assert a.core_snow.result == b.core_snow.result


@pytest.mark.physics_invariant
@pytest.mark.timeout(990)  # 3x the 329 s with its fixture on a slow runner
def test_the_table_end_root_continues_the_call(monkeypatch, eos):
    """With a look-ahead of 0.25 K the call meets the end of its table many times; at each the
    table grows and the call goes on, to the end that the 50 K look-ahead gives, and the ledger
    closes to 8e-6 (starts moved by up to 0.2 K give 3.0e-6 to 4.0e-6). A table ends at least 0.25 K
    and less than 0.25 K plus 1 knot below where it is built, which bounds the count by the
    cooling."""
    from aragog.core import iron_snow as snow

    ref = _solver(eos, 40.0, tight=True)
    ref.solve()
    monkeypatch.setattr(snow, 'LOOKAHEAD', 0.25)
    s = _solver(eos, 40.0, tight=True)
    s.solve()
    out = s.get_state()
    n = s.core_snow.roots.count('table_end')
    drop = s.core_snow.path.t_first - s.core_snow.result.t_core
    assert n >= 2 and drop / (0.25 + s.core_snow.path.step) - 1.0 < n <= drop / 0.25
    assert s.core_snow.result.t_core == pytest.approx(ref.core_snow.result.t_core, abs=1e-3)
    assert s.core_snow.result.inner_core == pytest.approx(
        ref.core_snow.result.inner_core, rel=2e-3
    )
    assert _miss(out) < 8e-6


@pytest.mark.physics_invariant
def test_ten_calls_follow_the_knots_of_one_call(eos):
    """The knots start at the first crystals, not at a call start: 10 calls of 5 yr build the
    same knots as 1 call of 50 yr, and end within the call tolerance of it."""
    one = _solver(eos, 50.0)
    one.solve()
    ten = _solver(eos, 5.0)
    ten.solve()
    for k in range(1, 10):
        _next_call(ten, 5.0 * k, 5.0 * (k + 1))
        ten.solve()
    k1, k10 = one.core_snow.path.knots, ten.core_snow.path.knots
    m = min(k1.size, k10.size)
    assert m > 8
    np.testing.assert_array_equal(k1[:m], k10[:m])
    assert k1[0] == one.core_snow.path.t_first
    r1, r10 = one.core_snow.result, ten.core_snow.result
    assert r10.t_core == pytest.approx(r1.t_core, abs=1e-3)
    assert r10.inner_core == pytest.approx(r1.inner_core, rel=2e-3)


@pytest.mark.physics_invariant
@pytest.mark.timeout(990)  # 67 s with its fixture on a Mac
def test_the_core_ledger_closes_through_the_first_crystals(eos, centre_end):
    """A call from 0.5 K above the first crystals ends at the core temperature of the centre
    model on the same call to 1e-5 K (this core freezes from the centre, where both models
    apply), and its ledger closes to 5e-6 (starts moved by up to 0.2 K give 2.0e-6 to 2.7e-6):
    both are errors of the integrator that fall with rtol and atol. The released latent and
    gravitational heat is a part of the core heat that a ledger without the shells would miss.
    """
    s = _solver(eos, 60.0, tight=True)
    s.solve()
    out = s.get_state()
    res = s.core_snow.result
    assert res.inner_core > 0.0 and res.t_min == res.t_core
    assert res.t_core == pytest.approx(centre_end, abs=1e-5)
    assert _miss(out) < 5e-6
    released = s.core_snow.path.released_at(res.t_min)
    assert 0.05 < released / abs(out.step_dE_core_J) < 0.95
    # the secular heat and the heat the path releases, to the bit of the path table
    secular = float(s._core_module_budget.secular_capacity()) * (res.t_core - _end_t0(s))
    assert out.step_dE_core_J == pytest.approx(secular - released, rel=1e-9)


@pytest.mark.physics_invariant
def test_the_ledger_closes_where_the_sweep_acts(eos):
    """A core that freezes from the top in zones, a regime the centre model refuses: the call
    books the secular heat and the heat of the path, and the ledger closes to 2e-6 (starts moved
    by up to 0.2 K give 2.6e-7 to 7.1e-7)."""
    s = _solver(eos, 100.0, core=SNOW, tight=True)
    s.solve()
    out = s.get_state()
    res = s.core_snow.result
    released = s.core_snow.path.released_at(res.t_min)
    # the zone iron melts in the liquid below: all released heat is sulfur that rises
    assert res.inner_core == 0.0 and released > 0.0
    secular = float(s._core_module_budget.secular_capacity()) * (res.t_core - _end_t0(s))
    assert out.step_dE_core_J == pytest.approx(secular - released, rel=1e-9)
    assert _miss(out) < 2e-6


@pytest.mark.physics_invariant
def test_the_core_heat_closes_through_first_crystals_at_a_raised_step_limit(eos, monkeypatch):
    """A mushy mantle raises its step limit at 800, 1,600 and 3,200 yr of a 4,000 yr call, and the
    core below it reaches its first crystals between the last 2. The part of the call after that
    event keeps the raised limit and the control of the BDF order. The core heat then closes to
    2.5e-5 of the CMB heat, and to 1.2e-4 without that control."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_step_limit_smoke import _column, _suddenly_cooled

    S, flux, end = _suddenly_cooled(eos, 1e4), 1e4, 4000.0
    p = _column(eos, S, end, flux).parameters
    p.energy.use_jax_jacobian = False
    p.boundary_conditions.inner_boundary_condition = 1
    p.boundary_conditions.core_bc = 'core_module'
    p.boundary_conditions.core_module_params = {**FALL, 'p_cmb': 236e9}
    p.boundary_conditions.normalize()
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_core_temperature(s.core_snow.path.t_first + 0.0025)
    s.set_initial_entropy(S)
    solve, parts = s._solve_cvode, []

    def recorded(**kw):
        parts.append((kw['max_step'], kw.get('keep_high_order', False)))
        return solve(**kw)

    monkeypatch.setattr(s, '_solve_cvode', recorded)
    s.solve()
    t, names, limits = zip(*s._solution.segments)
    assert names == ('start', 'rate', 'rate', 'rate') and s.core_snow.roots == ['cross']
    h = limits[2] / limits[0] * parts[0][0]  # the limit of the segment with the event
    assert [k for m, k in parts if m == pytest.approx(h)] == [True, True]
    assert _miss(s.get_state()) < 6e-5


@pytest.mark.physics_invariant
@pytest.mark.timeout(600)  # 80 s on a busy Mac
def test_a_repeated_call_grows_its_crystals_once(eos, monkeypatch):
    """A call that the CMB ledger refuses after its first crystals runs again at rtol 1e-10. The
    crystals then grow from the start of the call and end as in a call at 1e-10 alone, bit by
    bit; the shells of the refused attempt count for nothing. The table of the call is short, so
    that it ends inside the call and the refused attempt lowers its lowest temperature."""
    from aragog.core import iron_snow as snow
    from tests.test_cmb_ledger_repeat import _refused_at_1e8

    monkeypatch.setattr(snow, 'LOOKAHEAD', 0.05)
    s, direct = _solver(eos, 5.0, above=0.02), _solver(eos, 5.0, above=0.02)
    s.parameters.solver.rtol, direct.parameters.solver.rtol = 1e-8, 1e-10
    start = s.core_snow.result
    _refused_at_1e8(monkeypatch)
    direct.solve()
    s.solve()
    assert s._cmb_ledger_repeats == {'repeated': 1, 'failed': 0}
    np.testing.assert_array_equal(s._solution.y, direct._solution.y)
    end = s.core_snow.result
    assert end == direct.core_snow.result and s.core_snow.roots == ['cross', 'table_end']
    assert end.t_min == _end(s)[s._n_stag + 1] < start.t_min == s.core_snow.path.t_first


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lid', [False, True], ids=['no_lid', 'lid'])
def test_a_core_that_turns_keeps_its_lowest_temperature(eos, lid):
    """A core that cools below its first crystals and then warms (its internal heat lies between
    the CMB heat flow at the start and the end of the call, which falls on a cold mantle base)
    stops at the turn: the lowest temperature is the minimum of the call, the crystals stay,
    and the warming releases no heat back."""

    def call(end, q_radio=0.0):
        s = _solver(eos, end, lid, above=0.002, core={**FALL, 'q_radio': q_radio})
        s.set_initial_entropy(np.linspace(6000.0, 6600.0, s._n_stag))
        s.solve()
        r_cmb = float(s._core_module_budget.profiles.r_cmb)
        return s, s.get_state().F_cmb * 4.0 * np.pi * r_cmb**2

    # the middle of the internal heat that gives a turn: 0.4 to 0.75 of the way from the CMB
    # heat flow at 60 yr to the one at the start (measured without a lid)
    q0, q60 = call(0.1)[1], call(60.0)[1]
    s = call(60.0, q60 + 0.6 * (q0 - q60))[0]
    t_core = np.asarray(s._solution.y)[s._n_stag + 1]
    res, path = s.core_snow.result, s.core_snow.path
    assert s.core_snow.roots == ['cross', 'turn']
    # the turn is a root of the rate: the step before it can end lower by the interpolation
    # error (1.4e-7 K seen), far below the solver tolerance of 6e-3 K and the rise of 1e-4 K
    assert res.t_min == pytest.approx(float(t_core.min()), abs=1e-6)
    assert res.t_min < path.t_first and res.t_core > res.t_min + 1e-4
    assert res.inner_core == path.inner_core_at(res.t_min) > 0.0
    secular = float(s._core_module_budget.secular_capacity()) * (res.t_core - _end_t0(s))
    released = path.released_at(res.t_min)
    assert s.get_state().step_dE_core_J == pytest.approx(secular - released, rel=1e-9)


@pytest.mark.physics_invariant
def test_a_lifted_core_holds_its_crystals_and_warns_once(eos, caplog):
    """A core lifted 50 K above its lowest temperature (as an impact does) after its last call
    is accepted keeps its crystals: the call goes on, and 1 warning names both limits (no
    melting, no mixing) and gives T_core - T_min; a second call of the same excursion does
    not warn again."""
    s = _solver(eos, 40.0)
    s.solve()
    _next_call(s, 40.0, 40.0)
    held = s.core_snow.entry
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        _next_call(s, 40.0, 42.0, t_core=held.t_core + 50.0)
        s.solve()
        _next_call(s, 42.0, 44.0)
        s.solve()
    notes = [r.getMessage() for r in caplog.records if 'mix' in r.getMessage()]
    assert len(notes) == 1
    assert 'melt' in notes[0] and f'{held.t_core + 50.0 - held.t_min:.1f} K' in notes[0]
    assert s.core_snow.result.inner_core == held.inner_core
    assert s.core_snow.result.t_min == held.t_min


def test_cooling_set_outside_a_call_stops(eos):
    """A start below the lowest temperature of a core with crystals would skip the heat of the
    crystals between them: it stops with a message, and the committed state stays."""
    s = _solver(eos, 40.0)
    s.solve()
    _next_call(s, 40.0, 41.0)
    before = s.core_snow.entry
    with pytest.raises(ValueError, match='below'):
        _next_call(s, 41.0, 42.0, t_core=before.t_min - 5.0)
    assert s.core_snow.entry == before


def test_a_start_below_the_first_crystals_stops(eos):
    """A solver that starts with crystals (a resume or a cold start) has no shell history to
    start from: it stops with a message that names the first crystals."""
    with pytest.raises(ValueError, match='first crystals'):
        _solver(eos, 1.0, above=-1.0)


def test_a_structure_change_with_crystals_stops(eos):
    """A new core structure with crystals present stops with a message; the same change on a
    core without crystals goes on."""
    s = _solver(eos, 40.0)
    s.solve()
    s.parameters.boundary_conditions.core_module_params = {**FALL, 'p_cmb': 301e9}
    with pytest.raises(ValueError, match='structure'):
        _next_call(s, 40.0, 41.0)
    hot = _solver(eos, 0.5, above=200.0)
    hot.solve()
    hot.parameters.boundary_conditions.core_module_params = {**FALL, 'p_cmb': 301e9}
    _next_call(hot, 0.5, 1.0)
    assert hot.core_snow.path.t_first != s.core_snow.path.t_first


@pytest.mark.parametrize('method', ['radau', 'bdf'])
def test_fall_needs_cvode(eos, method):
    """The scipy methods are refused with 'fall' by name; the present budget still takes them."""
    from aragog.solver.entropy_solver import EntropySolver

    with pytest.raises(ValueError, match='cvode'):
        EntropySolver(_params(1.0, method=method), entropy_eos=eos).initialize()
    plain = {k: v for k, v in FALL.items() if k != 'freezing'}
    EntropySolver(_params(1.0, method=method, core=plain), entropy_eos=eos).initialize()


def test_fall_without_cvode_is_refused(monkeypatch, eos):
    """'cvode' without sundials4py would run the scipy method: refused with 'fall'."""
    from aragog.solver import entropy_solver
    from aragog.solver.entropy_solver import EntropySolver

    monkeypatch.setattr(entropy_solver, '_CVODE_AVAILABLE', False)
    with pytest.raises(ValueError, match='cvode'):
        EntropySolver(_params(1.0), entropy_eos=eos).initialize()


def test_fall_refuses_the_jax_right_hand_side(eos):
    """The JAX right-hand side holds the budget of the call start and has no shell table:
    refused with 'fall' when it is installed and asked for."""
    s = _solver(eos, 1.0)
    s.parameters.energy.use_jax_jacobian = True
    s.set_jax_cvode_factory(lambda scales, core_bc: (None, None))
    with pytest.raises(ValueError, match='use_jax_jacobian'):
        s.solve()
