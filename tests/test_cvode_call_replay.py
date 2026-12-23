"""Replay of two stored CVODE calls of coupled runs against a Radau reference.

Module under test: ``aragog.solver.entropy_solver`` (``_cvode_options``, ``_cvode``,
``EntropySolver._solve_cvode``) with the JAX right-hand side and Jacobian of
``aragog.solver.cvode_jax``. The fixtures ``reference/cvode_call_3099.npz`` and
``reference/cvode_call_126106.npz``, their provenance (aragog commit, PALEOS table record) and
their Radau references come from ``reference/build_cvode_call_3099.py``.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import aragog.solver.entropy_solver as es
from aragog.core import CoreEnergyBudget, GaussianCoreProfiles
from aragog.core.melting import QuadraticMeltingCurve
from aragog.jax.nondim import NonDimScales
from tests.reference import build_cvode_call_3099 as b3099
from tests.reference.build_cvode_call_3099 import (
    basic,
    load_fixture,
    node,
    poisoned,
    programs,
    ratio,
    replay,
)

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
]


def inside(fix, y):
    """The cells and basic nodes of the physical state y lie inside the entropy window of the cut
    melt tables [J/kg/K]; a NaN state does not."""
    lo, hi = fix['S_window']
    s = np.append(y[: fix['meta']['n']], basic(fix, y))
    return bool(np.all((lo <= s) & (s <= hi)))


@pytest.fixture(scope='module')
def call():
    """The stored call and its CVODE replay: output states, output times, flag, counters."""
    fix = load_fixture(Path(__file__).parent / 'reference' / 'cvode_call_3099.npz')
    return (fix, *replay(fix))


def test_the_replay_reaches_the_end_of_the_call_with_the_analytic_jacobian(call):
    """Flag 0, every output time of the call reached, the first output the start state, every
    state component finite, and the analytic Jacobian in use."""
    fix, y_out, t_out, flag, info = call
    assert flag == 0
    np.testing.assert_array_equal(t_out, fix['tspan'])
    assert y_out.shape == (fix['tspan'].size, fix['meta']['n'] + 1)
    np.testing.assert_array_equal(y_out[0], fix['y0'] * fix['sc'])
    assert np.all(np.isfinite(y_out))
    assert info['jac_calls'] == info['NumJacEvals'] > 0


def test_the_padded_table_entries_do_not_change_the_returned_replay(call, monkeypatch):
    """With the right-hand side on tables whose padded entries are NaN and the Jacobian on the cut
    tables, the replay returns the same flag, times and states bit for bit, and the right-hand side
    is finite at every state inside the entropy window of the cut melt tables (a trial state far
    outside it can read a padded entry); every output state lies inside that window."""
    fix, y_out, t_out, flag, _ = call
    pois, used, bad = poisoned(fix), [], []

    def spy(core_bc, data, consts):
        f, *rest = programs(core_bc, data, consts)
        used.append(consts)

        def rhs(t, y):
            out = f(t, y)
            if not np.all(np.isfinite(out)) and inside(fix, y * fix['sc']):
                bad.append(t)
            return out

        return rhs, *rest

    monkeypatch.setattr(b3099, 'programs', spy)
    y_nan, t_nan, flag_nan, _ = replay(fix, rhs_consts=pois)
    assert [c is pois for c in used] == [True, False] and bad == []
    assert flag_nan == flag
    np.testing.assert_array_equal(t_nan, t_out)
    np.testing.assert_array_equal(y_nan, y_out)
    assert all(inside(fix, y) for y in y_out)


def test_the_poisoned_tables_are_nan_where_a_state_reads_padded_entries(call):
    """At the start state the right-hand side on the poisoned tables equals that on the cut tables;
    with the outermost cell at 8000 J/kg/K, inside the entropy window but far from the cells, it
    reads padded entries and is NaN, where the cut tables give a finite value."""
    fix, n = call[0], call[0]['meta']['n']
    t0, y0 = fix['meta']['t0'], fix['y0']
    f = programs(fix['meta']['core_bc'], fix['data'], fix['consts'])[0]
    f_nan = programs(fix['meta']['core_bc'], fix['data'], poisoned(fix))[0]
    np.testing.assert_array_equal(f_nan(t0, y0), f(t0, y0))
    y = y0.copy()
    y[n - 1] = 8000.0 / fix['sc'][n - 1]
    assert fix['S_window'][0] < 8000.0 < fix['S_window'][1]
    assert np.all(np.isfinite(f(t0, y))) and np.isnan(f_nan(t0, y)).any()


def test_the_cmb_node_takes_the_offset_of_the_mesh(call):
    """S_node = S_0 + off g with off = r_b0 - r_s0, r_s0 the midpoint of the first 2 basic radii;
    the stored off of the call is 1.6e-13 from the mesh value (round-off of the run)."""
    fix, y_out, *_ = call
    r_b = np.ravel(fix['data'][0].radii_basic)
    off, n = fix['meta']['off'], fix['meta']['n']
    assert off == pytest.approx(r_b[0] - 0.5 * (r_b[0] + r_b[1]), rel=1e-12)
    for y in (fix['y0'] * fix['sc'], y_out[-1]):
        assert node(fix, y) == y[0] + off * y[n]
        assert basic(fix, y)[0] == node(fix, y)


@pytest.mark.physics_invariant
def test_every_cell_and_the_cmb_node_cool_as_in_the_radau_reference(call):
    """The Radau reference cools every cell and the CMB node over the call; so does the replay."""
    fix, y_out, *_ = call
    n, y0 = fix['meta']['n'], fix['y0'] * fix['sc']
    for y in (fix['yr'], y_out[-1]):
        assert np.all(y[:n] < y0[:n])
        assert node(fix, y) < node(fix, y0)


def test_every_cell_ends_within_the_bound_of_its_radau_reference(call):
    """Every cell ends within max(1e-3 J/kg/K, change of the Radau reference within 1e-3 of the
    call length) of the Radau reference."""
    fix, y_out, *_ = call
    assert ratio(fix, y_out[-1]) <= 1.0


def test_the_cmb_node_ends_within_the_bound_of_its_radau_reference(call):
    """The CMB node ends within its tube of the Radau reference, max(1e-3 J/kg/K, change of the
    Radau node within 1e-3 of the call length)."""
    fix, y_out, *_ = call
    assert abs(node(fix, y_out[-1]) - node(fix, fix['yr'])) <= fix['tube_node']


def test_strict_newton_meets_both_radau_bounds(call):
    """The cells and the CMB node meet the stored bounds with a fresh Jacobian each step."""
    fix = call[0]
    states, times, flag, info = replay(fix, strict_newton=True)
    assert flag == 0
    np.testing.assert_array_equal(states, call[1])
    np.testing.assert_array_equal(times, fix['tspan'])
    assert info['jac_calls'] == info['NumJacEvals'] > 0
    assert ratio(fix, states[-1]) <= 1.0
    assert abs(node(fix, states[-1]) - node(fix, fix['yr'])) <= fix['tube_node']


def test_a_replay_that_stops_early_returns_only_the_times_it_reached(call):
    """A budget of 5 steps per output interval stops the call: a CVODE error flag, and the output
    times reached, one per returned state."""
    fix = call[0]
    y, t, flag, _ = replay(dict(fix, meta=dict(fix['meta'], max_steps=5)))
    assert flag < 0 and 1 <= t.size < fix['tspan'].size and y.shape[0] == t.size
    np.testing.assert_array_equal(t, fix['tspan'][: t.size])


def entropy_call(fix, rhs, jac, y0, atol, budget=None, temperature_scale=1.0):
    """The stored call with the Newton controls that the entropy solver chooses for it. The core
    temperatures of ``y0`` and ``atol`` are in units of ``temperature_scale`` [K]."""
    solver = es.EntropySolver.__new__(es.EntropySolver)
    solver._core_bc = 'energy_balance' if budget is None else 'core_module'
    solver._core_module_budget = budget
    solver._max_steps, solver._warned = fix['meta']['max_steps'], set()

    def jacfn(t, y, fy, J, user_data=None):
        J[...] = jac(t, y)
        return 0

    return solver._solve_cvode(
        start_time=fix['tspan'][0],
        end_time=fix['tspan'][-1],
        y0=y0,
        atol=atol,
        rtol=fix['meta']['rtol'],
        max_step=fix['meta']['max_step'],
        rhs=rhs,
        cvode_jacfn=None if jac is None else jacfn,
        tspan=fix['tspan'],
        temperature_scale=temperature_scale,
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_finite_differences_meet_both_radau_bounds(call):
    """Without an analytic Jacobian the cells and the CMB node meet the stored bounds too. With the
    CVODE defaults for the Newton controls the cells end 44 times outside theirs, with flag 0."""
    fix = call[0]
    rhs = programs(fix['meta']['core_bc'], fix['data'], fix['consts'])[0]
    result = entropy_call(fix, rhs, None, fix['y0'], fix['atol'])
    end = result.y[:, -1] * fix['sc']
    assert result.cvode_flag == 0
    assert ratio(fix, end) <= 1.0
    assert abs(node(fix, end) - node(fix, fix['yr'])) <= fix['tube_node']


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.timeout(300)
def test_the_newton_settings_of_a_stratified_core_on_a_mantle_with_finite_differences(call):
    """The Newton settings of a stratified core with finite differences, on this mantle without a
    layer: the cells meet their stored bound and the CMB node ends within 1 J/kg/K of its Radau
    reference (0.02 J/kg/K is typical, 5 times its stored bound). With a Jacobian that serves up to
    50 steps the cells end 112 times outside their bound and the node 160 J/kg/K away, with flag 0.
    Other starts can miss the bounds also with these settings, so the solver logs a warning."""
    fix = call[0]
    rhs = programs(fix['meta']['core_bc'], fix['data'], fix['consts'])[0]
    budget = SimpleNamespace(shell=SimpleNamespace(n_cells=1))
    result = entropy_call(fix, rhs, None, fix['y0'], fix['atol'], budget)
    end = result.y[:, -1] * fix['sc']
    assert result.cvode_flag == 0
    assert ratio(fix, end) <= 1.0
    assert abs(node(fix, end) - node(fix, fix['yr'])) < 1.0


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.timeout(300)
def test_a_stratified_core_leaves_the_mantle_at_its_radau_reference():
    """A partially molten mantle with a molten top cell, over a stratified core that starts 50 K
    above the mantle base: every cell and the CMB node end within 1e-3 J/kg/K of a Radau solve
    with the same Jacobian, in which the top cell cools by 14.08 J/kg/K. With the CVODE defaults
    for the Newton controls the top cell cools by 11.12 J/kg/K only, with flag 0. Radau takes
    1e-4 K as the absolute tolerance of the core states: at 1e-8 K its Newton tolerance is below
    the spacing of doubles near 5000 K."""
    fix = load_fixture(Path(__file__).parent / 'reference' / 'cvode_call_126106.npz')
    data, (phase_params, eos, _), n = fix['data'], fix['consts'], fix['meta']['n']
    mantle, mesh = fix['y0'] * fix['sc'], data[0]
    r_cmb, p_cmb = (float(np.ravel(x)[0]) for x in (mesh.radii_basic, mesh.P_basic))
    budget = CoreEnergyBudget(
        GaussianCoreProfiles(
            rho_cen=12500.0,
            length_scale=7272e3,
            r_cmb=r_cmb,
            p_cmb=p_cmb,
            alpha=1.25e-5,
            c_p=840.0,
        ),
        QuadraticMeltingCurve(t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25),
        ds_fusion=170.0,
        icn_width=10.0,
        alpha_c=1.0,
        c_light=0.05,
        stratification=True,
        k_core=130.0,
    )
    t_core = 50.0 + float(
        eos.temperature(jnp.array([p_cmb]), jnp.array([node(fix, mantle)]))[0]
    )
    core = np.append(t_core, budget.shell.adiabatic_profile(t_core))
    offset = np.append(np.zeros(n + 1), core)
    scale = np.append(fix['sc'], np.full(core.size, 4000.0))
    atol = np.append(fix['atol'], np.full(core.size, 1e-8 / 4000.0))
    scales = NonDimScales(state_scale=scale, t_ref=float(data[6]), state_offset=offset)
    state = (jnp.asarray(scales.state_scale), jnp.asarray(scales.rhs_scale), data[6])
    zero, unset = jnp.float64(0.0), jnp.float64(jnp.nan)
    data = (*data[:4], *state, jnp.asarray(offset), zero, unset, unset, zero)
    rhs, jac = programs('core_module', data, (phase_params, eos, budget))
    y0 = np.append(fix['y0'], np.zeros(core.size))
    result = entropy_call(fix, rhs, jac, y0, atol, budget, temperature_scale=float(scale[-1]))
    atol[n + 1 :] *= 1e4
    span, rtol = fix['tspan'][[0, -1]], fix['meta']['rtol']
    ref = solve_ivp(rhs, span, y0, method='Radau', jac=jac, rtol=rtol, atol=atol)
    assert ref.success and result.cvode_flag == 0
    assert ref.y[n - 1, -1] * scale[n - 1] < mantle[n - 1] - 10.0  # the top cell cools
    error = (result.y[:, -1] - ref.y[:, -1]) * scale
    assert np.abs(error[:n]).max() < 1e-3
    assert abs(error[0] + fix['meta']['off'] * error[n]) < 1e-3  # the CMB node
    assert np.abs(error[n + 1 :]).max() < 1e-4
