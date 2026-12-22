"""The CVODE options of an entropy call.

Module under test: ``aragog.solver.entropy_solver._cvode_options``.
"""

from __future__ import annotations

import numpy as np
import pytest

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
    given = np.copy(atol)
    opts = es._cvode_options(1e-9, atol, 500, max_step, banded)
    want = {**BASE, 'atol': given, **tail}
    assert list(opts) == list(want)
    assert np.shape(opts['atol']) == np.shape(given)
    np.testing.assert_equal(opts, want)
    np.testing.assert_array_equal(atol, given)


def test_the_newton_controls_follow_the_jacobian():
    """Every call sets up its linear solver on each step. The analytic Jacobian is new on each step
    and takes the smaller coefficient; all other options are equal."""
    numerical = es._cvode_options(1e-9, 1e-8, 500, None, False)
    analytic = es._cvode_options(1e-9, 1e-8, 500, None, False, jacfn=np.eye)
    assert analytic == numerical | {'nonlin_conv_coef': 1e-6, 'jac_eval_frequency': 1}
    assert numerical == analytic | {'nonlin_conv_coef': 1e-4, 'jac_eval_frequency': 50}
    assert numerical['lsetup_frequency'] == analytic['lsetup_frequency'] == 1
