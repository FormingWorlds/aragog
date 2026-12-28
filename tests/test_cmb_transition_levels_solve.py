"""Calls of the entropy solver that end at a melt level of the lowest cell, on the real tables.

All heat flow between the cells is off and the lowest cell loses a constant power per mass, so it
cools with ``T dS/dt = H`` and the time of each level is an integral over its own entropy. The power
follows from the melting interval of the tables, so that the times hold for any tables.
"""

from __future__ import annotations

import netCDF4
import numpy as np
import pytest
from scipy.constants import Julian_year
from scipy.integrate import cumulative_trapezoid

import aragog.solver.entropy_solver as es
from tests.conftest import assert_legend_clear, entropy_eos_copy, opaque_legend

from .test_entropy_solver_core_module_smoke import _build
from .test_phase_boundary_cap import _solver
from .test_phi_step_cap_armed_smoke import needs_eos

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(300),
    needs_eos,
    pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='sundials4py CVODE not installed'),
]

FREEZING = 1.0e3  # time [yr] of the lowest cell from liquidus to solidus, at its liquidus T


@pytest.fixture(scope='module')
def shared_eos():
    """The entropy tables, read once for this file."""
    return entropy_eos_copy()


def _cooling_mantle(eos, start, end, levels=32, method='cvode', sign=-1.0, **energy):
    """Solver of a mantle with a heat source in its lowest cell and no heat flow between the cells.

    Parameters
    ----------
    eos : EntropyEOS
        Tables.
    start : float
        Melt fraction of the lowest cell at time 0, linear in entropy; every cell has its entropy.
    end : float
        End of the call [yr].
    levels : int
        ``energy.cmb_transition_levels``.
    method : str
        ``energy.solver_method``.
    sign : float
        -1 cools the lowest cell, 1 heats it, both with the power that freezes it in
        ``FREEZING`` years.
    **energy
        Other fields of the energy parameters.

    Returns
    -------
    solver : EntropySolver
        Ready to solve from 0 to ``end``.
    S_sol, S_liq : float
        Solidus and liquidus entropy at the pressure of the lowest cell [J/kg/K].
    power : float
        Heat source of the lowest cell [W/kg].
    """
    s = _build(
        'quasi_steady', eos, None, solver_method=method, n_nodes=8, end_time=end,
        tidal_array=np.zeros(7),
    )  # fmt: skip
    fields = dict(conduction=False, convection=False, cmb_transition_levels=levels, **energy)
    for name, value in fields.items():
        setattr(s.parameters.energy, name, value)
    bc = s.parameters.boundary_conditions
    bc.outer_boundary_condition, bc.outer_boundary_value = 4, 0.0
    bc.inner_boundary_condition, bc.inner_boundary_value = 2, 0.0
    s.initialize()
    P = s._P_stag_flat[:1]
    S_sol, S_liq = (float(f(P)[0]) for f in (eos.solidus_entropy, eos.liquidus_entropy))
    T_liq = float(eos.temperature(P, np.array([S_liq])).item())
    power = sign * T_liq * (S_liq - S_sol) / (FREEZING * Julian_year)
    s.parameters.energy.tidal_array[0] = power
    s.initialize()
    s.set_initial_entropy(np.full(s._n_stag, S_sol + start * (S_liq - S_sol)))
    return s, S_sol, S_liq, power


@pytest.mark.parametrize(
    ('start', 'level', 'end'),
    [
        (1.03, 1.0, 60.0),
        (1.0002, 1.0, 60.0),
        (0.80, 25 / 32, 60.0),
        (0.785, 25 / 32, 60.0),
        (0.02, 0.0, 30.0),
    ],
)
def test_a_call_ends_where_the_lowest_cell_reaches_its_next_melt_level(
    shared_eos, tmp_path, start, level, end
):
    """From above the liquidus, inside the transition and just above the solidus, the call ends
    early, at the first of the 33 levels below its start and nowhere else, also when this level is
    0.006 or 0.12 of an interval away; the snapshot file has the level."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, start, end)
    s.solve()
    out = s.get_state()
    assert out.status == 0 and 0.0 < out.dt_actual < 0.9 * end
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) == pytest.approx(level, abs=1e-6)
    assert out.cmb_melt_level == level
    out.to_netcdf(tmp_path / 'end.nc')
    with netCDF4.Dataset(tmp_path / 'end.nc') as ds:
        assert ds['cmb_melt_level'][...].item() == level


def test_a_call_that_reaches_no_level_equals_the_call_without_levels(shared_eos):
    """A call that stops before the next level takes the same steps with 32 levels as with 0: the
    same times, states and heat, bit for bit, and no level in the output."""
    runs = []
    for levels in (32, 0):
        s, *_ = _cooling_mantle(shared_eos, 0.80, 5.0, levels)
        s.solve()
        runs.append((s._solution, s.get_state()))
    (a, out_a), (b, out_b) = runs
    np.testing.assert_array_equal(a.t, b.t)
    np.testing.assert_array_equal(a.y, b.y)
    np.testing.assert_equal(a.energy_integrals, b.energy_integrals)
    assert a.cvode_nst == b.cvode_nst
    assert np.isnan(out_a.cmb_melt_level) and np.isnan(out_b.cmb_melt_level)


def test_a_melting_cell_passes_the_levels_without_a_stop(shared_eos):
    """With the heat source turned positive the lowest cell melts from 0.40 through several levels
    and the call runs to its end."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.40, 100.0, sign=1.0)
    s.solve()
    out = s.get_state()
    assert out.dt_actual == pytest.approx(100.0) and np.isnan(out.cmb_melt_level)
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) > 0.40 + 2 / 32


@pytest.mark.parametrize(
    ('cap', 'label'),
    [
        ({'entropy_step_cap': 0.4}, 'entropy'),
        ({'temperature_step_cap': 0.05}, 'temperature'),
        ({'phi_step_cap': 0.005}, 'phi'),
        ({'entropy_step_cap': 6.0, 'temperature_step_cap': 6.0}, 'cmb_level'),
        ({'phi_step_cap': 0.4, 'eos_floor_margin': 5.0}, 'cmb_level'),
    ],
)
def test_the_first_stop_ends_the_call(shared_eos, cap, label):
    """Next to a step cap that binds first the call ends at the cap and names no level; next to
    wider caps, or with the EOS floor on, it ends at the level. The entropy cap, the temperature
    cap and the floor margin are in units of the change of the lowest cell down to the level."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    S = S_sol + np.array([0.80, 25 / 32]) * (S_liq - S_sol)
    T = shared_eos.temperature(np.full(2, s._P_stag_flat[0]), S)
    unit = dict(entropy_step_cap=S[0] - S[1], temperature_step_cap=T[0] - T[1])
    unit['eos_floor_margin'] = unit['entropy_step_cap']
    for name, value in cap.items():
        setattr(s.parameters.energy, name, value * float(unit.get(name, 1.0)))
    s.solve()
    sol, out = s._solution, s.get_state()
    assert sol.cap_fired and sol.cap_label == label and out.status == 0
    x_end = (out.S_final[0] - S_sol) / (S_liq - S_sol)
    if label == 'cmb_level':
        assert out.cmb_melt_level == 25 / 32 == pytest.approx(x_end, abs=1e-6)
        assert sol.cap_value == pytest.approx(out.S_final[0], rel=1e-6)
    else:
        assert np.isnan(out.cmb_melt_level) and 25 / 32 < x_end < 0.80


@pytest.mark.parametrize('method', ['cvode', 'radau', 'bdf'])
@pytest.mark.parametrize(
    ('share', 'named'), [(0.99, False), (1.0 - 1e-6, True), (1.0 + 1e-6, True)]
)
def test_a_cap_next_to_a_level(shared_eos, method, share, named):
    """A cap at 1e-6 of the distance before or after the level gives the level; a cap at 0.99 of
    the way to it gives none."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0, method=method)
    s.parameters.energy.entropy_step_cap = share * (0.80 - 25 / 32) * (S_liq - S_sol)
    s.solve()
    out = s.get_state()
    x_end = (out.S_final[0] - S_sol) / (S_liq - S_sol)
    assert x_end == pytest.approx(0.80 - min(share, 1.0) * (0.80 - 25 / 32), abs=1e-6)
    np.testing.assert_equal(out.cmb_melt_level, 25 / 32 if named else np.nan)


def _roots_named(monkeypatch, name, shift=0.0):
    """Make the root function call every stop ``name`` and look for the level ``shift`` intervals
    lower: the name of the last evaluation can belong to a stop that did not end the call."""

    class Root(es._PhiCapRootFunction):
        def __init__(self, **kw):
            kw['melt_level_entropy'] -= shift * kw['melt_level_scale']
            super().__init__(**kw)

        def evaluate(self, t, y, g, userdata=None):
            flag = super().evaluate(t, y, g, userdata)
            self.binding_cap = name
            return flag

    monkeypatch.setattr(es, '_PhiCapRootFunction', Root)


@pytest.mark.parametrize('name', ['cmb_level', 'entropy', None])
def test_a_cap_before_the_level_is_no_error_whatever_its_name(shared_eos, monkeypatch, name):
    """A call that ends at a cap at 0.99 of the way to the level keeps its result and names no
    level, also when the last evaluation of the root names the level."""
    _roots_named(monkeypatch, name)
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.parameters.energy.entropy_step_cap = 0.99 * (0.80 - 25 / 32) * (S_liq - S_sol)
    s.solve()
    out = s.get_state()
    assert out.status == 0 and np.isnan(out.cmb_melt_level)
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) > 25 / 32


@pytest.mark.parametrize('name', ['cmb_level', 'entropy', None])
def test_a_missed_level_does_not_end_the_call(shared_eos, monkeypatch, caplog, name):
    """A call that ends 0.0015 of an interval below its level names it. When every root is found
    0.003 of an interval too low, the solver says so for the 2 levels on the way and passes them:
    the call then has the states and the heat of the call without levels, bit for bit."""
    _roots_named(monkeypatch, name, shift=1.5e-3)
    s, *_ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.solve()
    assert s.get_state().cmb_melt_level == 25 / 32
    assert 'solved again' not in caplog.text
    _roots_named(monkeypatch, name, shift=3e-3)
    s.set_initial_entropy(s._S0)
    s.solve()
    out = s.get_state()
    assert (
        out.status == 0
        and out.dt_actual == pytest.approx(60.0)
        and np.isnan(out.cmb_melt_level)
    )
    skipped = [r.args[0] for r in caplog.records if 'solved again' in r.getMessage()]
    assert skipped == [25 / 32, 24 / 32]
    plain = _cooling_mantle(shared_eos, 0.80, 60.0, levels=0)[0]
    plain.solve()
    np.testing.assert_array_equal(s._solution.t, plain._solution.t)
    np.testing.assert_array_equal(s._solution.y, plain._solution.y)
    np.testing.assert_equal(s._solution.energy_integrals, plain._solution.energy_integrals)


def test_a_state_just_above_a_level_stands_for_it_and_is_passed(shared_eos):
    """A cap that ends a call 0.0015 of an interval above the level names the level, and the next
    call goes to the level below: the band of the name is the band that a start skips."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.parameters.energy.entropy_step_cap = (0.80 - (25 + 1.5e-3) / 32) * (S_liq - S_sol)
    s.solve()
    first = s.get_state()
    assert (first.S_final[0] - S_sol) / (S_liq - S_sol) * 32 == pytest.approx(25.0015, abs=1e-5)
    assert first.cmb_melt_level == 25 / 32
    s.parameters.energy.entropy_step_cap = None
    s.set_initial_entropy(first.S_final)
    s.solve()
    assert s.get_state().cmb_melt_level == 24 / 32


@pytest.mark.parametrize('method', ['cvode', 'radau', 'bdf'])
def test_a_call_that_nothing_stopped_names_no_level(shared_eos, method):
    """A call that runs to its end 0.001 of an interval above 25/32 keeps NaN, and the next call
    from this state ends at 24/32."""
    s, *_ = _cooling_mantle(shared_eos, 0.80, 60.0, method=method)
    s.solve()
    to_level = s.get_state().dt_actual
    s, S_sol, S_liq, _ = _cooling_mantle(
        shared_eos, 0.80, to_level * (1 - 1e-3 / 0.6), method=method
    )
    s.solve()
    out = s.get_state()
    height = (out.S_final[0] - S_sol) / (S_liq - S_sol) * 32 - 25
    assert 0.0 < height < 0.002 and np.isnan(out.cmb_melt_level)
    s.parameters.solver.end_time = 60.0
    s.set_initial_entropy(out.S_final)
    s.solve()
    assert s.get_state().cmb_melt_level == 24 / 32


def test_each_repeat_goes_to_the_next_lower_level(shared_eos, monkeypatch):
    """When no level can end the call, each of the 4 levels below the start is passed 1 time, from
    the highest to the solidus, and the last repeat has no level."""
    passed = []

    def pass_every_level(sol, melt_level_entropy, melt_level_scale):
        passed.append((melt_level_entropy - S_sol) / (S_liq - S_sol))
        assert len(passed) < 2 or passed[-1] < passed[-2], 'the repeat has the same level'
        return True

    monkeypatch.setattr(es, '_passes_melt_level', pass_every_level)
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 1.0, levels=4)
    s.solve()
    assert passed == pytest.approx([0.75, 0.5, 0.25, 0.0], abs=1e-9)
    assert s.get_state().status == 0 and s.get_state().dt_actual == pytest.approx(1.0)


def test_a_repeat_that_raises_leaves_the_solution_of_the_call_start(shared_eos, monkeypatch):
    """When the repeat without a passed level raises before it integrates, the solver holds the
    solution of the last accepted call, not the discarded one."""
    s, *_ = _cooling_mantle(shared_eos, 0.80, 1.0)
    s.solve()
    accepted, arm = s.solution, es.EntropySolver._melt_level_stop

    def refuse_the_repeat(self, S_low, S_sol, S_liq, below=np.inf):
        if below < np.inf:
            raise ZeroDivisionError
        return arm(self, S_low, S_sol, S_liq, below)

    monkeypatch.setattr(es.EntropySolver, '_melt_level_stop', refuse_the_repeat)
    monkeypatch.setattr(es, '_passes_melt_level', lambda sol, **level: True)
    s.parameters.solver.end_time = 60.0
    with pytest.raises(ZeroDivisionError):
        s.solve()
    assert s.solution is accepted


def test_a_cap_above_a_passed_level_names_no_level(shared_eos, monkeypatch):
    """When the first solve passes 25/32 and a cap ends the repeat 0.5 of an interval above this
    level, the call names no level, also not the armed 24/32."""
    answers = iter([True, False])
    monkeypatch.setattr(es, '_passes_melt_level', lambda sol, **level: next(answers))
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.parameters.energy.entropy_step_cap = (0.80 - 25.5 / 32) * (S_liq - S_sol)
    s.solve()
    out = s.get_state()
    assert next(answers, None) is None and np.isnan(out.cmb_melt_level)
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) * 32 == pytest.approx(25.5, abs=1e-5)


def _hot_lowest_cell(
    eos,
    age,
    start,
    others,
    levels,
    cap,
    core='energy_balance',
    method='cvode',
    length=0.01,
    floor=0.0,
):
    """Solver of a convecting mantle at ``age`` [yr] whose lowest cell is hotter than the others:
    it falls through several levels within 1e-3 yr. The surface loses 3e5 W/m2 for ``length`` [yr]."""
    s = _build(core, eos, solver_method=method, n_nodes=8, end_time=age + length)
    s.parameters.solver.start_time = age
    s.parameters.energy.eos_floor_margin = floor
    bc = s.parameters.boundary_conditions
    bc.outer_boundary_condition, bc.outer_boundary_value = 4, 3.0e5
    s.parameters.energy.cmb_transition_levels = levels
    s.parameters.energy.phi_step_cap = cap
    s.initialize()
    P = s._P_stag_flat[:1]
    S_sol, S_liq = (float(f(P)[0]) for f in (eos.solidus_entropy, eos.liquidus_entropy))
    x = np.full(s._n_stag, others)
    x[0] = start
    s.set_initial_entropy(S_sol + x * (S_liq - S_sol))
    return s


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('age', 'start', 'others', 'cap', 'level'),
    [
        (1.0e6, 0.80, 0.69, 0.05, 25 / 32),  # 1.7e-5 yr to the level; the clock has 2.2e-8 yr
        (
            1.0e7,
            0.80,
            0.69,
            0.05,
            None,
        ),  # the clock has 2.2e-7 yr: 0.003 of an interval too low
        (1.0e8, 0.78136, 0.75, None, None),
        (
            4.5e9,
            0.78136,
            0.75,
            0.05,
            None,
        ),  # the clock has 1e-4 yr: no time passes to the level
    ],
)
def test_a_level_never_ends_a_call_that_the_clock_cannot_resolve(
    shared_eos, age, start, others, cap, level
):
    """A cell that falls through a level faster than the integrator can place it in the model time
    passes this level: the call is then the call without levels, also when that one is refused by
    the check of the core heat. A call that ends at a level advances in time, lies on the level
    and closes its heat balance to 1 %."""
    ends = []
    for levels in (32, 0):
        s = _hot_lowest_cell(shared_eos, age, start, others, levels, cap)
        try:
            s.solve()
            ends.append((s._solution, s.get_state()))
        except es.CMBLedgerMissError as refused:
            ends.append((type(refused), None))
    (sol, out), (plain, plain_out) = ends
    if level is None and plain_out is None:
        assert out is None and sol is plain
        return
    assert out.status == 0 and out.dt_actual > 0.0
    if level is None:
        assert np.isnan(out.cmb_melt_level)
        np.testing.assert_array_equal(sol.t, plain.t)
        np.testing.assert_array_equal(sol.y, plain.y)
    else:
        assert out.cmb_melt_level == level and out.dt_actual < plain_out.dt_actual
        heat = out.step_dE_F_int_J + out.step_dE_F_cmb_J
        assert out.step_dE_state_heat_J == pytest.approx(heat, rel=0.01)


@pytest.mark.parametrize(
    ('method', 'age', 'start', 'others', 'cap', 'length', 'floor'),
    [
        ('cvode', 4.5e9, 0.78136, 0.69, 0.05, 1.2e-4, 5.0),  # with the EOS floor [J/kg/K] armed
        ('radau', 4.5e9, 0.78135, 0.74, None, 4.0e-5, 0.0),  # returns the start state
        ('radau', 1.0e9, 0.80, 0.69, 0.05, 1.1e-4, 0.0),  # returns a state above the band
    ],
    ids=['floor', 'start_state', 'above_the_band'],
)
def test_a_level_that_takes_no_resolved_time_does_not_end_the_call(
    shared_eos, method, age, start, others, cap, length, floor
):
    """The cell meets the level faster than the clock resolves. The call then advances to the
    state of the call without levels, also with the EOS floor armed and when the integrator
    returns a state above the level."""
    calls = []
    for levels in (32, 0):
        s = _hot_lowest_cell(
            shared_eos, age, start, others, levels, cap, 'quasi_steady', method, length, floor
        )
        s.solve()
        calls.append((s.solution, s.get_state()))
    (sol, out), (plain, plain_out) = calls
    assert out.status == plain_out.status == 0 and np.isnan(out.cmb_melt_level)
    assert out.dt_actual == pytest.approx(length, rel=0.02)
    np.testing.assert_array_equal(sol.t, plain.t)
    np.testing.assert_array_equal(sol.y, plain.y)


@pytest.mark.parametrize('method', ['cvode', 'radau', 'bdf'])
def test_a_cap_on_a_melting_cell_names_no_level(shared_eos, method):
    """A cell that melts from 0.40 to the cap at 0.44 passes 13/32 and 14/32 upward. The armed
    level 12/32 lies below its start, so the call names none."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.40, 100.0, method=method, sign=1.0)
    s.parameters.energy.entropy_step_cap = 0.04 * (S_liq - S_sol)
    s.solve()
    out = s.get_state()
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) == pytest.approx(0.44, abs=1e-5)
    assert out.dt_actual < 99.0 and np.isnan(out.cmb_melt_level)


def test_a_cap_far_above_the_level_ends_a_fast_call_at_once(shared_eos):
    """At 4.5 Gyr a cap on the melt fraction ends a call of 1.5e-5 yr 0.6 of an interval above the
    level. The call takes the integrator steps of the call without levels, and no more."""
    calls = []
    for levels in (200, 0):
        s = _hot_lowest_cell(
            shared_eos, 4.5e9, 0.80, 0.75, levels, 0.002, 'quasi_steady', length=1.0
        )
        s.solve()
        calls.append((s.solution.y, s._call_steps, s.get_state().cmb_melt_level))
    (y, steps, level), (y_plain, steps_plain, _) = calls
    np.testing.assert_array_equal(y, y_plain)
    assert steps == steps_plain and np.isnan(level)


@pytest.mark.parametrize('method', ['cvode', 'radau', 'bdf'])
def test_a_cap_above_the_solidus_leaves_the_level_0_to_the_next_call(shared_eos, method):
    """A cap 0.22 of an interval above the solidus names no level; the next call ends at the
    solidus and names the level 0."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.012, 60.0, method=method)
    s.parameters.energy.entropy_step_cap = 0.005 * (S_liq - S_sol)
    s.solve()
    first = s.get_state()
    s.parameters.energy.entropy_step_cap = None
    s.set_initial_entropy(first.S_final)
    s.solve()
    assert np.isnan(first.cmb_melt_level) and s.get_state().cmb_melt_level == 0.0


def test_a_call_that_passes_a_level_ends_at_a_lower_one(shared_eos):
    """At 3 Myr the cell falls too fast for 25/32 and slower at 24/32 = 3/4. The call ends there,
    with the times and the states of a call that has only the levels k/4."""
    calls = []
    for levels in (32, 4):
        s = _hot_lowest_cell(shared_eos, 3.0e6, 0.80, 0.69, levels, None, length=1.1e-4)
        s.solve()
        calls.append((s.solution, s.get_state()))
    (sol, out), (plain, plain_out) = calls
    assert out.cmb_melt_level == plain_out.cmb_melt_level == 3 / 4
    assert 0.0 < out.dt_actual < 1.1e-4
    np.testing.assert_array_equal(sol.t, plain.t)
    np.testing.assert_array_equal(sol.y, plain.y)


@pytest.mark.parametrize(('start', 'n', 'level'), [(0.08, 32, 2 / 32), (0.034, 200, 6 / 200)])
def test_a_cap_on_the_edge_of_the_band_gives_each_level_1_state(shared_eos, start, n, level):
    """A cap exactly 0.002 of an interval above a level names the level or leaves it to the next
    call, whatever the round-off of the 2 comparisons: 1 of the 2 calls names it, never both."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, start, 60.0, levels=n, method='radau')
    s.parameters.energy.entropy_step_cap = (start - level - 0.002 / n) * (S_liq - S_sol)
    s.solve()
    first = s.get_state()
    assert (first.S_final[0] - S_sol) / (S_liq - S_sol) * n == pytest.approx(level * n + 0.002)
    s.parameters.energy.entropy_step_cap = None
    s.set_initial_entropy(first.S_final)
    s.solve()
    assert [first.cmb_melt_level, s.get_state().cmb_melt_level].count(level) == 1


@pytest.mark.parametrize('method', ['radau', 'bdf'])
def test_the_scipy_integrators_end_at_the_same_level_and_time(shared_eos, method):
    """Radau and BDF stop at the level that CVODE stops at, at the same time to 1e-4, with the
    status 1 of a terminal event and the level in the output."""
    ends = []
    for name in ('cvode', method):
        s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0, method=name)
        s.solve()
        ends.append((s.get_state(), S_sol, S_liq))
    (cvode, _, _), (out, S_sol, S_liq) = ends
    assert (cvode.status, out.status) == (0, 1)
    assert out.cmb_melt_level == cvode.cmb_melt_level == 25 / 32
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) == pytest.approx(25 / 32, abs=1e-6)
    assert out.dt_actual == pytest.approx(cvode.dt_actual, rel=1e-4)


@pytest.mark.parametrize('share', [None, 0.5])
def test_a_repeated_call_names_its_own_level(shared_eos, monkeypatch, share):
    """When the ledger of the core boundary refuses the first attempt, the repeat at the tighter
    tolerance ends at the same level; a repeat that ends at a cap halfway names no level."""
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    real, tried = s._compute_step_energy_integrals, []
    distance = (0.80 - 25 / 32) * (S_liq - S_sol)

    def refuse_once(quad=None):
        tried.append(s.parameters.solver.rtol)
        s.cmb_ledger = {'r': 0.0, 'bound': 1.0, 'rel': 0.0, 'excluded': False}
        if len(tried) == 1:
            if share:
                s.parameters.energy.entropy_step_cap = share * distance
            raise es.CMBLedgerMissError('refused by the test')
        return real(quad)

    monkeypatch.setattr(s, '_compute_step_energy_integrals', refuse_once)
    s.solve()
    out = s.get_state()
    assert len(tried) == 2 and tried[1] < tried[0]
    assert s._solution.cmb_ledger_repeat
    np.testing.assert_equal(out.cmb_melt_level, np.nan if share else 25 / 32)
    x_end = 0.80 - (share or 1.0) * (0.80 - 25 / 32)
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) == pytest.approx(x_end, abs=1e-6)


def test_a_call_without_a_root_passes_the_level(shared_eos, monkeypatch, caplog):
    """When the root function cannot be built, the solver warns and integrates without stops: the
    lowest cell passes its level, which is then no error."""

    def broken(**_kw):
        raise ValueError('no root in this test')

    monkeypatch.setattr(es, '_PhiCapRootFunction', broken)
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.solve()
    out = s.get_state()
    assert 'integrating without cap' in caplog.text
    assert out.dt_actual == pytest.approx(60.0) and np.isnan(out.cmb_melt_level)
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) < 25 / 32 - 1e-3


def test_a_failed_call_that_ends_on_a_level_names_no_level(shared_eos, monkeypatch):
    """A call whose last state is on a level, but which the EOS table guard fails, names none."""
    monkeypatch.setattr(es.EntropySolver, '_eos_table_failure', lambda *_: (np.inf, 'stub'))
    s, S_sol, S_liq, _ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.solve()
    out = s.get_state()
    assert out.S_final[0] == pytest.approx(S_sol + 25 / 32 * (S_liq - S_sol), rel=1e-6)
    assert out.failed and np.isnan(out.cmb_melt_level)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_an_end_state_that_is_not_finite_names_no_level(shared_eos, monkeypatch, bad):
    """A call that a level stopped, but whose lowest cell ends at NaN or infinity where the table
    guard lets it through, names no level. The repeat without this level runs for the 20 yr."""
    decide, ends = es._passes_melt_level, []

    def spoil_the_first_end(sol, **level):
        if not ends:
            sol.y[0, -1] = bad
        ends.append(sol.y[0, -1])
        return decide(sol, **level)

    monkeypatch.setattr(es, '_passes_melt_level', spoil_the_first_end)
    monkeypatch.setattr(es.EntropySolver, '_eos_table_failure', lambda *_: None)
    s, *_ = _cooling_mantle(shared_eos, 0.80, 20.0)
    s.solve()
    assert not np.isfinite(ends[0]) and np.isnan(s.solution.get('cmb_melt_level', np.nan))
    out = s.get_state()
    assert np.isfinite(out.S_final).all() and out.dt_actual == pytest.approx(20.0)


def test_a_refused_call_after_a_level_names_no_level(shared_eos):
    """A call refused for the EOS floor does not advance and does not keep the level at which the
    call before it ended."""
    s, *_ = _cooling_mantle(shared_eos, 0.80, 60.0)
    s.solve()
    assert s.get_state().cmb_melt_level == 25 / 32
    s.solve(_floor_discard='refused for the test')
    out = s.get_state()
    assert out.dt_actual == 0.0 and np.isnan(out.cmb_melt_level)


def test_a_failed_call_names_no_level(shared_eos):
    """A call whose top cell leaves the entropy tables before the lowest cell reaches its level
    fails and holds a state before the level: the output has no level."""
    s, S_sol, S_liq, power = _cooling_mantle(shared_eos, 0.80, 60.0)
    S = np.full(s._n_stag, s._S0[0])
    S[-1] = shared_eos.S_min + 1.0
    s.parameters.energy.tidal_array[-1] = power
    s.initialize()
    s.set_initial_entropy(S)
    s.solve()
    out = s.get_state()
    assert out.failed and s._solution.cap_label == 'cmb_level'
    assert np.isnan(out.cmb_melt_level)
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) > 25 / 32


@pytest.mark.physics_invariant
def test_the_parts_of_a_cut_call_add_up_to_the_uncut_call(shared_eos):
    """A mantle with a hot core and a cold surface, cut at each of 200 levels that its lowest cell
    meets in 400 yr and continued, ends with the entropy of 1 uncut call to 1e-5 of the melting
    interval and with its CMB and surface heat to 5e-6."""

    def run(levels):
        s = _solver(
            shared_eos, 'rate', end_time=400.0, tol=1e-8, max_steps=20000,
            cmb_transition_levels=levels,
        )  # fmt: skip
        s.parameters.boundary_conditions.inner_boundary_value = 50.0
        s.initialize()
        s.set_initial_entropy(s._S0)
        heat, met = np.zeros(2), []
        for _ in range(20):
            s.solve()
            out = s.get_state()
            assert out.status == 0 and out.dt_actual > 0.0
            heat += out.step_dE_F_int_J, out.step_dE_F_cmb_J
            if out.time >= 400.0 - 1e-6:
                return s, out.S_final, heat, met
            met.append(out.cmb_melt_level)
            s.parameters.solver.start_time = out.time
            s.set_initial_entropy(out.S_final)
        pytest.fail('the calls do not reach 400 yr')

    s, S_cut, heat_cut, met = run(200)
    whole, S_whole, heat_whole, none_met = run(0)
    assert len(met) >= 4 and none_met == [] and len(whole._solution.segments) > 1
    np.testing.assert_allclose(np.diff(met), -1 / 200, rtol=1e-9)
    P = s._P_stag_flat[:1]
    span = float((shared_eos.liquidus_entropy(P) - shared_eos.solidus_entropy(P))[0])
    np.testing.assert_allclose(S_cut, S_whole, rtol=0.0, atol=1e-5 * span)
    assert np.all(heat_whole * [-1.0, 1.0] > 0.0)
    np.testing.assert_allclose(heat_cut, heat_whole, rtol=5e-6)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_times_of_the_levels_against_the_closed_form(shared_eos, validation_plot):
    """With a heat loss H as the only heat term, T dS/dt = -H at the fixed pressure of the lowest
    cell, so it reaches the entropy S at t = int_S^S0 T(P, S') dS' / H. Successive calls meet all
    33 levels in order, each at this time to 1e-3 and at its melt fraction to 1e-6."""
    start = 1.03
    s, S_sol, S_liq, power = _cooling_mantle(shared_eos, start, 1.2 * FREEZING)
    P, span = s._P_stag_flat[:1], S_liq - S_sol
    S_start = float(s._S0[0])

    def closed_form(S):
        """Time [yr] at which the cell reaches the entropies ``S``."""
        path = np.linspace(S_start, S_sol - 0.05 * span, 40001)
        T = shared_eos.temperature(np.full(path.size, P[0]), path)
        t = cumulative_trapezoid(T, S_start - path, initial=0.0) / -power / Julian_year
        return np.interp(-np.asarray(S), -path, t)

    levels, times, reached = [], [], []
    for _ in range(33):
        s.solve()
        out = s.get_state()
        levels.append(out.cmb_melt_level)
        times.append(out.time)
        reached.append((out.S_final[0] - S_sol) / span)
        s.parameters.solver.start_time = out.time
        s.set_initial_entropy(out.S_final)
    np.testing.assert_array_equal(levels, np.arange(32, -1, -1) / 32)
    np.testing.assert_allclose(reached, levels, rtol=0.0, atol=1e-6)
    S_levels = S_sol + np.array(levels) * span
    expected = closed_form(S_levels)
    np.testing.assert_allclose(times, expected, rtol=1e-3)
    # the start temperature held constant misses by more than 3 tolerances
    T_start = float(shared_eos.temperature(P, np.array([S_start])).item())
    constant = (S_start - S_levels) * T_start / -power / Julian_year
    assert np.abs(constant / expected - 1.0).max() > 3e-3
    # a level taken at the pressure of the core boundary would miss the limit on the melt fraction
    S_core = float(shared_eos.solidus_entropy(s._P_basic_flat[:1])[0])
    assert abs(S_core - S_sol) / span > 1e-5

    def figure():
        import matplotlib.pyplot as plt

        x = np.linspace(start, 0.0, 200)
        t = closed_form(S_sol + x * span)
        fig, (top, low) = plt.subplots(
            2, 1, figsize=(6.4, 6.6), sharex=True, height_ratios=[3, 2]
        )
        top.plot(t, x, '-', color='C0', label='closed form')
        top.plot(times, levels, 'o', color='C1', ms=4.5, label='end of a call')
        top.set_ylabel('melt fraction')
        opaque_legend(top)
        low.semilogy(times, np.abs(np.array(times) / expected - 1.0), 'o', color='C1', ms=4.5)
        low.axhline(1e-3, ls='--', color='C2', label='tolerance')
        low.set_xlabel('time [yr]')
        low.set_ylabel('relative error')
        low.set_ylim(1e-9, 0.3)
        opaque_legend(low, loc='upper right')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'cmb_transition_levels')
