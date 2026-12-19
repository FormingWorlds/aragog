"""Replay of one stored CVODE call of a coupled run against its Radau reference.

Module under test: ``aragog.solver.entropy_solver`` (``_cvode_options``, ``_cvode``) with
the JAX right-hand side and Jacobian of ``aragog.solver.cvode_jax`` for ``core_bc =
'energy_balance'``. The fixture ``reference/cvode_call_3099.npz``, its provenance (aragog commit,
PALEOS table record) and its Radau reference come from ``reference/build_cvode_call_3099.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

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
CVODE_FAULT = (
    'the Newton iteration of CVODE converges falsely on this call: in round-off perturbed starts on '
    'arm64 and x86 the cells end 16 to 56 times the bound away from the Radau reference, and the CMB '
    'node 28 to 85 J/kg/K below its start against 3.8 J/kg/K for Radau'
)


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


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=CVODE_FAULT)
def test_every_cell_ends_within_the_bound_of_its_radau_reference(call):
    """Every cell ends within max(1e-3 J/kg/K, change of the Radau reference within 1e-3 of the
    call length) of the Radau reference."""
    fix, y_out, *_ = call
    assert ratio(fix, y_out[-1]) <= 1.0


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=CVODE_FAULT)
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
