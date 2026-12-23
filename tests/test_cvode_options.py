"""The CVODE options of an entropy call.

Module under test: ``aragog.solver.entropy_solver._cvode_options``.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import aragog.solver.entropy_solver as es

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

BASE = {
    'old_api': False,
    'rtol': 1e-9,
    'atol': None,
    'lmm_type': 'BDF',
    'nonlinsolver': 'newton',
    'max_steps': 500,
    'order': 2,
    'max_nonlin_iters': 10,
    'max_conv_fails': 25,
    'lsetup_frequency': 1,
    'jac_eval_frequency': 50,
    'nonlin_conv_coef': 1e-4,
}
BAND = {'linsolver': 'band', 'lband': 2, 'uband': 2}
DENSE = {'linsolver': 'dense'}


@pytest.mark.parametrize(
    'atol, max_step, banded, tail',
    [
        (1e-8, 31557.6, True, {**BAND, 'max_step_size': 31557.6}),
        (np.array([3.3e-10, 2.1e-2]), 1.0, False, {**DENSE, 'max_step_size': 1.0}),
        (1e-8, np.inf, False, DENSE),
        (1e-8, -np.inf, True, BAND),
        (1e-8, np.nan, False, DENSE),
        (1e-8, None, False, DENSE),
    ],
    ids=['band-capped', 'dense-vector-atol', 'inf', '-inf', 'nan', 'none'],
)
def test_the_options_follow_the_solver_and_the_step_cap(atol, max_step, banded, tail):
    """The fixed BDF and Newton options, rtol, atol of the same shape and values as given (one
    value or one per component) with the given atol unchanged, the step budget, the banded or dense
    solver, and max_step_size only for a finite cap, in this order."""
    before = np.copy(atol)
    opts = es._cvode_options(1e-9, atol, 500, max_step, banded)
    want = {**BASE, 'atol': before, **tail}
    assert list(opts) == list(want)
    assert np.shape(opts['atol']) == np.shape(before)
    np.testing.assert_equal(opts, want)
    np.testing.assert_array_equal(atol, before)


def test_the_newton_controls_follow_the_jacobian():
    """Every call sets up its linear solver on each step. The analytic Jacobian is new on each step
    and takes the smaller coefficient; all other options are equal."""
    numerical = es._cvode_options(1e-9, 1e-8, 500, None, False)
    analytic = es._cvode_options(1e-9, 1e-8, 500, None, False, jacfn=np.eye)
    assert analytic == numerical | {'nonlin_conv_coef': 1e-6, 'jac_eval_frequency': 1}
    assert numerical == analytic | {'nonlin_conv_coef': 1e-4, 'jac_eval_frequency': 50}
    assert numerical['lsetup_frequency'] == analytic['lsetup_frequency'] == 1


@pytest.mark.parametrize(
    'shell_atol, coefficient',
    [(1e-7, 1e-4), (1e-8, 1e-3), (1e-9, 1e-2), (1e-11, 1e-2)],
    ids=['solid-mantle', 'melt', 'switch', 'tight'],
)
def test_the_coefficient_of_a_stratified_core_follows_its_tolerance(shell_atol, coefficient):
    """1e-11 K over the tolerance of the shell cells, and at most 1e-2. Finite differences keep the
    CVODE default for every tolerance."""
    analytic = es._cvode_newton_defaults(np.eye, shell_atol)
    assert analytic['nonlin_conv_coef'] == pytest.approx(coefficient, rel=1e-12)
    assert analytic['lsetup_frequency'] == analytic['jac_eval_frequency'] == 1
    numerical = es._cvode_newton_defaults(None, shell_atol)
    assert numerical == {'lsetup_frequency': 1, 'jac_eval_frequency': 10}


@pytest.mark.physics_invariant
@settings(deadline=None)
@given(st.floats(1e-16, 1e3), st.floats(1.0, 1e6))
def test_the_coefficient_times_the_tolerance_has_a_limit_at_every_tolerance(atol, factor):
    """The product of coefficient and tolerance is at most 1e-11 K, and one of the two limits holds.
    A looser tolerance never gives a larger coefficient."""
    coef = es._cvode_newton_defaults(np.eye, atol)['nonlin_conv_coef']
    assert 0.0 < coef <= 1e-2
    assert coef * atol <= 1e-11 * (1 + 1e-12)
    assert coef == 1e-2 or coef * atol == pytest.approx(1e-11, rel=1e-12, abs=0.0)
    assert es._cvode_newton_defaults(np.eye, atol * factor)['nonlin_conv_coef'] <= coef


@settings(deadline=None)
@given(
    n_mantle=st.integers(1, 5),
    shell=st.lists(st.floats(1e-14, 1e-3), min_size=1, max_size=5),
    n_lid=st.sampled_from([0, 2]),
    scale=st.floats(1.0, 1e4),
)
def test_the_shell_tolerance_is_the_largest_of_the_shell_cells_in_kelvin(
    n_mantle, shell, n_lid, scale
):
    """The entries of the mantle and of the lid states do not count, one value for all components
    gives that value, and a state in units of ``scale`` kelvin gives ``scale`` times the entry. With
    the largest entry the coefficient times the tolerance keeps its limit in every shell cell."""
    atol = np.concatenate([np.full(n_mantle, 1.0), shell, np.full(n_lid, 1.0)])
    core = SimpleNamespace(n_cells=len(shell))
    solver = SimpleNamespace(_core_shell=lambda: core, _n_lid=n_lid)
    shell_atol = es.EntropySolver._shell_atol
    assert shell_atol(solver, atol, atol.size, scale) == pytest.approx(
        max(shell) * scale, abs=0.0
    )
    assert shell_atol(solver, shell[0], atol.size, scale) == pytest.approx(
        shell[0] * scale, abs=0.0
    )
    solver._core_shell = lambda: None
    assert shell_atol(solver, atol, atol.size, scale) is None
