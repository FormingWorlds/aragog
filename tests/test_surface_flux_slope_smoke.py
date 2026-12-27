"""The surface flux with a slope in the NumPy and JAX right-hand sides, and its step cap."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from aragog.solver import entropy_solver as es

from .conftest import needs_cvode
from .surface_flux_cases import YEAR, Column, entropy, write_tables

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

METHODS = [pytest.param('cvode', marks=needs_cvode), 'radau']
PATHS = ['numpy', pytest.param('jax', marks=needs_cvode)]
F, SLOPE, T_REF = 5.0e4, 40.0, 1990.0  # [W/m^2], [W/m^2/K], [K]


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    return write_tables(tmp_path_factory.mktemp('constant_property_melt'))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('dT', [-3.0, 0.5], ids=['extrapolated_node', 'top_cell'])
def test_both_right_hand_sides_give_the_line_at_the_surface_node(tables, dT):
    """The surface flux is F + s (T_node - T_ref) with the temperature of the top basic node: the
    extension of the top 2 cells, or the top cell where it lies above its neighbour."""
    column = Column(tables, depth=100.0, path='jax')
    S = entropy(2000.0 + dT * np.arange(4.0))
    solver = column.solver
    solver.set_initial_entropy(S)
    column.set_law(F, SLOPE, T_REF)
    rate = np.ravel(solver.dSdt(0.0, S))
    node = solver.state.top_temperature.item()
    assert node == pytest.approx(1989.5 if dT < 0 else 2001.5, abs=0.01)
    assert solver.state._heat_flux[-1] == pytest.approx(F + SLOPE * (node - T_REF), rel=1e-12)
    scales = solver._build_nondim_scales()
    rhs, _ = column._factory(scales, 'quasi_steady')
    out = np.empty(4)
    assert rhs(0.0, S / scales.state_scale, out) == 0
    assert out / scales.rhs_scale == pytest.approx(rate, rel=1e-6, abs=1e-12 * abs(rate[-1]))
    column.set_law(F)
    assert np.ravel(solver.dSdt(0.0, S))[-1] != pytest.approx(rate[-1], rel=1e-4)
    assert solver.state._heat_flux[-1] == F


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', PATHS)
def test_the_first_flux_counts_from_the_reference_temperature(tables, path):
    """A surface 5 K above the reference temperature loses F + 5 K s = 1500 W/m^2 from the first
    moment of the call. A law that starts at the temperature of the surface loses 1000 W/m^2."""
    column = Column(tables, path=path)
    out = column.call(column.layer(2000.0), 1000.0, 1e-3, 100.0, 1995.0)
    assert column.mean_flux(out) == pytest.approx(1500.0, abs=1.0)
    assert column.mean_flux(column.call(column.layer(2000.0), 1000.0, 1e-3)) < 1001.0


@pytest.mark.parametrize('path', PATHS)
def test_a_slope_of_0_gives_the_bits_of_the_held_flux(tables, path):
    """With the slope 0 every state of the call equals the held flux bit for bit."""
    column = Column(tables, path=path)
    T = column.layer(2000.0)
    held = column.call(T, 80.0, 1000.0)
    y, t = np.array(column.solver.solution.y), np.array(column.solver.solution.t)
    flat = column.call(T, 80.0, 1000.0, 0.0, 1500.0)
    np.testing.assert_array_equal(column.solver.solution.y, y)
    np.testing.assert_array_equal(column.solver.solution.t, t)
    assert flat.step_dE_F_int_J == held.step_dE_F_int_J


@pytest.mark.parametrize('dT', [-3.0, 0.5], ids=['extrapolated_node', 'top_cell'])
def test_the_banded_jacobian_holds_the_slope(tables, dT):
    """The slope adds -s dT_node/dS / (C T) to the row of the top cell, in the columns of the top 2
    cells: the banded matrix equals the dense one, and the check of the bands stays quiet."""
    column = Column(tables, cells=8, depth=100.0, conductivity=4.0, path='jax')
    y = entropy(2000.0 + dT * np.arange(8.0))
    column.solver.set_initial_entropy(y)
    scales = column.solver._build_nondim_scales()
    J = {}
    for slope in (0.0, SLOPE):
        column.set_law(F, slope, T_REF)
        rhs, jac = column._factory(scales, 'quasi_steady')
        J[slope] = np.empty((8, 8))
        assert jac(0.0, y / scales.state_scale, None, J[slope]) == 0
        assert column.info['local_jac']
        J['dense', slope] = np.empty((8, 8))
        for j in range(8):
            ends = []
            for sign in (1.0, -1.0):
                y_j, out = y / scales.state_scale, np.empty(8)
                y_j[j] += sign * 1e-6
                rhs(0.0, y_j, out)
                ends.append(out)
            J['dense', slope][:, j] = (ends[0] - ends[1]) / 2e-6
        size = np.abs(J[slope]).max()
        np.testing.assert_allclose(J[slope], J['dense', slope], atol=1e-5 * size)
    change = J[SLOPE] - J[0.0]
    whole = -SLOPE / column.C[-1] * scales.t_ref * YEAR  # [1 / t_ref] for the top cell alone
    w = 1.5 if dT < 0 else 1.0
    assert change[-1, -1] == pytest.approx(w * whole, rel=0.02)
    assert change[-1, -2] == pytest.approx((1.0 - w) * whole, abs=0.02 * abs(whole))
    assert np.all(change[:-1] == 0.0) and np.all(change[-1, :-2] == 0.0)


@pytest.mark.parametrize('path', PATHS)
def test_a_call_refuses_a_law_that_changed_to_an_invalid_one(tables, path):
    """The caller sets the law between calls, so each call checks it again: a slope below 0, a
    slope without its temperature or without a finite flux, a cap that is no number, and a cap on
    the gradient core are refused."""
    column = Column(tables, path=path)
    T = column.layer(2000.0)
    with pytest.raises(ValueError, match='surface_flux_slope must be'):
        column.call(T, F, 10.0, -1.0, 2000.0)
    with pytest.raises(ValueError, match='set together'):
        column.call(T, F, 10.0, 1.0, None)
    for flux in (np.nan, np.inf):
        with pytest.raises(ValueError, match='outer_boundary_value must be finite'):
            column.call(T, flux, 10.0, 1.0, 2000.0)
    column.energy.surface_temperature_step_cap = float('nan')
    with pytest.raises(ValueError, match='surface_temperature_step_cap'):
        column.call(T, F, 10.0)
    # the gradient core holds entropy gradients in its state
    column.energy.surface_temperature_step_cap, column.solver._core_bc = 30.0, 'gradient'
    with pytest.raises(ValueError, match='surface_temperature_step_cap needs'):
        column.call(T, F, 10.0)


@needs_cvode
def test_a_jax_right_hand_side_of_an_older_law_ends_the_call(tables):
    """A factory that keeps the law of an earlier call is refused, not integrated: an old slope,
    an old reference temperature and an old flux value."""
    column = Column(tables, path='jax')
    T = column.layer(2000.0)
    kept = {}

    def stale(scales, mode):
        return kept.setdefault('pair', column._factory(scales, mode))

    column.solver.set_jax_cvode_factory(stale)
    column.call(T, F, 10.0, 7.0, 2000.0)
    accepted, state = column.solver.solution, column.solver.solution.y.copy()
    for flux, slope, T_ref in ((F, 9.0, 2000.0), (F, 7.0, 1999.0), (-F, 7.0, 2000.0)):
        with pytest.raises(ValueError, match='surface_flux_slope'):
            column.call(T, flux, 10.0, slope, T_ref)
        assert column.solver.solution is accepted
        np.testing.assert_array_equal(accepted.y, state)


@pytest.mark.parametrize('kind', [np.float32, np.float16])
def test_a_law_in_a_narrow_number_type_keeps_the_surface_temperature(tables, kind):
    """A slope and a reference temperature of 16 or 32 bits give the flux of the same values in
    64 bits: 0.4 K above T_ref the flux rises by 0.4 K s, although 16 bits step by 1 K there."""
    column = Column(tables)
    S = entropy(column.layer(2000.4))
    column.solver.set_initial_entropy(S)
    column.set_law(100.0, kind(1000.0), kind(2000.0))
    column.solver.dSdt(0.0, S)
    node = column.solver.state.top_temperature.item()
    assert node == pytest.approx(2000.4, abs=0.01)
    flux = column.solver.state._heat_flux[-1]
    assert flux == pytest.approx(100.0 + 1000.0 * (node - 2000.0), rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('sign', [1.0, -1.0], ids=['fall', 'rise'])
def test_the_cap_ends_the_call_where_the_surface_has_changed_by_it(
    tables, method, sign, caplog
):
    """A layer far above its melting curve cools or heats at a constant rate; the call ends when
    the surface has changed by the cap, at the exact time, in the solver and in its fallback."""
    column = Column(tables, rtol=1e-8)
    column.energy.solver_method = method
    column.energy.surface_temperature_step_cap = 30.0
    whole = 90.0 * column.C[-1] / F / YEAR  # time for 90 K [yr]
    with caplog.at_level(logging.INFO, logger='fwl.aragog'):
        out = column.call(column.layer(2000.0), sign * F, whole)
    assert out.dt_actual == pytest.approx(whole / 3.0, rel=1e-4)
    assert column.T[-1] == pytest.approx(2000.0 - sign * 30.0, abs=1e-2)
    assert any('ΔT_surface cap' in r.getMessage() for r in caplog.records)
    short = column.call(column.layer(2000.0), sign * F, whole / 6.0)
    assert short.dt_actual == pytest.approx(whole / 6.0, rel=1e-12)


@pytest.mark.parametrize(
    'late, label',
    [(None, 'phi'), (30.0, 'phi'), (30.0, None)],
    ids=['no_root', 'root_of_another_cap', 'failed_lookup'],
)
@pytest.mark.parametrize('method', [*METHODS, 'bdf'])
def test_a_call_that_passes_the_cap_is_refused(tables, monkeypatch, method, late, label):
    """The end state is checked against the cap: where the stop is missed, or a stop with another
    ``label`` ends the call ``late`` [K] after it, the call ends in an error in each method."""
    column = Column(tables)
    column.energy.solver_method = method
    column.energy.surface_temperature_step_cap = 30.0
    whole = 90.0 * column.C[-1] / F / YEAR
    column.call(column.layer(2000.0), F, whole / 6.0)
    accepted = column.solver.solution
    margin, make = es._PhiCapRootFunction.evaluate, es._phi_cap_event_factory

    def moved(g):
        return 1.0 if late is None else g + late

    def root(self, t, y, g, userdata=None):
        margin(self, t, y, g)
        g[0], self.binding_cap = moved(g[0]), label
        return 0

    def factory(**kw):
        made = make(**kw)

        def event(t, y):
            event.binding_cap = label
            return moved(made(t, y))

        event.terminal, event.direction = made.terminal, made.direction
        return event

    monkeypatch.setattr(es._PhiCapRootFunction, 'evaluate', root)
    monkeypatch.setattr(es, '_phi_cap_event_factory', factory)
    with pytest.raises(es.SurfaceChangeError, match='surface_temperature_step_cap'):
        column.call(column.layer(2000.0), F, whole)
    assert column.solver.solution is accepted
    assert column.call(column.layer(2000.0), F, whole / 6.0).dt_actual > 0.0


@pytest.mark.parametrize('method', METHODS)
def test_the_cap_holds_at_a_great_age(tables, method):
    """At 1e10 yr, a 1e-4 yr timing error shifts the stop by about 0.16 K at F * YEAR / C."""
    column = Column(tables, depth=250.0, rtol=1e-8)
    column.energy.solver_method = method
    column.energy.surface_temperature_step_cap = 30.0
    whole = 90.0 * column.C[-1] / F / YEAR
    out = column.call(column.layer(2000.0), F, whole, start=1.0e10)
    assert out.dt_actual == pytest.approx(whole / 3.0, rel=0.01)
    assert column.T[-1] == pytest.approx(1970.0, abs=0.3)


@pytest.mark.parametrize(
    'cell_cap, floor',
    [(None, None), (None, 100.0), (0.009, None), (0.009, 100.0)],
    ids=['surface_cap', 'surface_cap_and_floor', 'cell_cap', 'cell_cap_and_floor'],
)
@pytest.mark.parametrize('method', METHODS)
def test_a_stop_that_takes_no_time_is_refused(tables, method, cell_cap, floor):
    """At 1e10 yr a layer of 1 m passes the cap in less time than the age resolves. The call would
    return a colder mantle at its own start time, so it fails and keeps the last solution, also
    where the cap on the cell temperatures stops it."""
    column = Column(tables, depth=1.0, rtol=1e-8)
    column.energy.solver_method = method
    column.energy.temperature_step_cap, column.energy.eos_floor_margin = cell_cap, floor
    column.energy.phase_boundary_entropy_margin = 2500.0  # arms the cell cap in the melt
    column.call(column.layer(2000.0), F, 1e-7)
    accepted = column.solver.solution
    column.energy.surface_temperature_step_cap = 0.01
    with pytest.raises(es.SurfaceChangeError, match='surface_temperature_step_cap .* no time'):
        column.call(column.layer(2000.0), F, 1.0, start=1.0e10)
    assert column.solver.solution is accepted


@needs_cvode
def test_a_stop_far_past_the_cap_is_refused(tables):
    """At 1e10 yr a layer of 1 m changes by 3.8 K in 5 units of the last digit of the age. The stop
    of this cap then comes 40 % too late, which is no use of the cap. Within 5 % a stop passes."""
    column = Column(tables, depth=1.0, rtol=1e-8)
    in_1_unit = F * np.spacing(1.0e10) * YEAR / column.C[-1]  # [K]
    column.energy.surface_temperature_step_cap = 50.0 * in_1_unit
    column.call(column.layer(2000.0), F, 100.0, start=1.0e10)
    assert column.solver.solution.cap_label == 'surface'
    assert 1.001 < (2000.0 - column.T[-1]) / (50.0 * in_1_unit) < 1.05
    column.energy.surface_temperature_step_cap = 5.0 * in_1_unit
    with pytest.raises(es.SurfaceChangeError, match='the surface changed by .* in 1 call'):
        column.call(column.layer(2000.0), F, 10.0, start=1.0e10)


@pytest.mark.parametrize(
    'S_start, age', [(700.0, 0.0), (800.001, 1.0e10)], ids=['start', 'stop']
)
@pytest.mark.parametrize('method', METHODS)
def test_a_call_that_the_entropy_floor_refuses_keeps_its_result(tables, method, S_start, age):
    """A mantle at the lowest entropy of the tables does not start, and one that reaches the floor
    in less time than its age resolves is discarded: both calls return the start state with 0 yr.
    The surface did not change, so a cap on it leaves this result as it is."""
    column = Column(tables, depth=1.0, rtol=1e-8)
    solver, times = column.solver, column.parameters.solver
    column.energy.solver_method, column.energy.eos_floor_margin = method, 100.0
    column.set_law(F)
    times.start_time, times.end_time = age, age + 1.0
    start = np.full(4, S_start)
    for cap in (None, 100.0):
        column.energy.surface_temperature_step_cap = cap
        solver.set_initial_entropy(start)
        solver.solve()
        out = solver.get_state()
        assert out.status == 1 and out.dt_actual == 0.0
        assert out.S_final == pytest.approx(start, rel=1e-12)


def test_a_factory_with_a_lid_refuses_the_slope(tables):
    """The lid is given beside the boundary parameters, so the builder checks the pair."""
    column = Column(tables, path='jax')
    column.solver.set_initial_entropy(entropy(column.layer(2000.0)))
    column.set_law(F, 1.0, 2000.0)
    scales = column.solver._build_nondim_scales()
    with pytest.raises(ValueError, match='surface_flux_slope needs .* subgrid_lid = false'):
        column._factory(scales, 'quasi_steady', lid_params=object())


@pytest.mark.physics_invariant
@needs_cvode
@pytest.mark.parametrize('fall, limit', [(0.1, 0.01), (10.0, 1e-3), (100.0, 1e-3)])
def test_the_heat_of_a_call_at_the_tolerance_of_a_coupled_run(tables, fall, limit):
    """Mean flux [W/m^2] and temperature [K] after x response times at rtol = 1e-8."""
    column = Column(tables, rtol=1e-8)
    slope, T_0 = 100.0, 2000.0  # [W/m^2/K], [K]
    flux = slope * fall  # initial flux [W/m^2] for a drop of fall [K] to equilibrium
    for x in (2.0, 20.0):
        years = x * column.C[-1] / slope / YEAR
        out = column.call(column.layer(T_0), flux, years, slope, T_0)
        fraction = 1.0 - np.exp(-x)
        assert column.mean_flux(out) == pytest.approx(flux * fraction / x, rel=limit)
        assert column.T[-1] == pytest.approx(T_0 - fall * fraction, abs=max(5e-4, 1e-4 * fall))
