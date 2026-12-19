"""CVODE callbacks, output intervals and failure states."""

from __future__ import annotations

import numpy as np
import pytest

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


def test_failed_interval(binding):
    """A work limit retains the last output and the partial state separately."""
    solver = binding.CVODE(decay, rtol=1e-8, atol=1e-10, max_steps=1)
    result = solver.solve([0.0, 1.0], np.ones(2))
    assert result.flag == -1
    assert result.message == 'TOO_MUCH_WORK'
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
