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
    'nonlin_conv_coef': 1e-6,
    'lsetup_frequency': 1,
    'jac_eval_frequency': 50,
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


def test_analytic_jacobian_requests_an_update_on_every_step():
    """Only the refresh interval changes when a dense Jacobian is supplied."""
    numerical = es._cvode_options(1e-9, 1e-8, 500, None, False)
    analytic = es._cvode_options(1e-9, 1e-8, 500, None, False, jacfn=np.eye)
    assert numerical['jac_eval_frequency'] == 50
    assert analytic == {**numerical, 'jac_eval_frequency': 1}


@pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='needs sundials4py')
@pytest.mark.parametrize('banded,analytic', [(True, False), (False, False), (False, True)])
def test_the_wrapper_accepts_the_replay_options(banded, analytic):
    """Integrate exponential decay with the options passed directly to CVODE."""

    def rhs(t, y, dy):
        """Use a unit decay time."""
        dy[:] = -y

    def jac(t, y, f, matrix):
        """Supply the negative identity for a dense solve."""
        matrix[:] = -np.eye(y.size)

    callback = jac if analytic else None
    opts = es._cvode_options(1.0e-9, 1.0e-10, 5000, None, banded, jacfn=callback)
    solver = es._cvode(rhs, **opts, jacfn=callback)
    assert solver.settings['JacEvalFrequency'] == (1 if analytic else 50)
    assert solver.band == ((2, 2) if banded else None)
    result = solver.solve([0.0, 0.1], np.ones(4))
    assert result.flag == 0
    np.testing.assert_allclose(result.values.y[-1], np.exp(-0.1), rtol=1.0e-6)
