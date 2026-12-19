"""Serial double-precision CVODE integration for the entropy solver."""

from __future__ import annotations

import math
from enum import IntEnum
from importlib.metadata import version
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np

try:
    from sundials4py import core, cvodes

    if version('sundials4py') != '7.9.0':
        raise ImportError('Aragog requires sundials4py==7.9.0')
except (ImportError, OSError) as exc:
    IMPORT_ERROR = f'{type(exc).__name__}: {" ".join(str(exc).split())}'
    StatusEnum = None
else:
    IMPORT_ERROR = None
    StatusEnum = IntEnum(
        'StatusEnum',
        {
            name[3:]: value
            for name, value in vars(cvodes).items()
            if name.startswith('CV_')
            and isinstance(value, int)
            and (
                value < 0
                or name in ('CV_SUCCESS', 'CV_TSTOP_RETURN', 'CV_ROOT_RETURN', 'CV_WARNING')
            )
        },
    )


def available() -> bool:
    """Return whether the required SUNDIALS extension loaded."""
    return IMPORT_ERROR is None


class Samples(NamedTuple):
    """Output times and states in the caller's units."""

    t: np.ndarray | float | None = None
    y: np.ndarray | None = None


class Result(NamedTuple):
    """Keep requested output separate from root and failure states."""

    flag: int
    message: str
    values: Samples
    roots: Samples
    errors: Samples


def _check(name, code):
    """Reject failed initialisation, option and counter calls."""
    if code != 0:
        raise ValueError(f'{name} returned SUNDIALS code {code}')


def _positive(name, value):
    """Check a finite positive scalar before conversion to double."""
    if isinstance(value, Real) and not isinstance(value, bool):
        try:
            scalar = float(value)
        except OverflowError as exc:
            raise ValueError(f'{name} exceeds the double precision range') from exc
        if math.isfinite(scalar) and scalar > 0:
            return scalar
    raise ValueError(f'{name} must be finite and positive')


def _integer(name, value, low=1, high=2**31 - 1):
    """Check the range before passing an integer to the C interface."""
    if isinstance(value, bool) or not isinstance(value, Integral) or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    return int(value)


def newton_options(nonlin_conv_coef=None, lsetup_frequency=None, jac_eval_frequency=None):
    """Check optional Newton controls and omit unset parameters."""
    options = {}
    if nonlin_conv_coef is not None:
        options['nonlin_conv_coef'] = _positive('nonlin_conv_coef', nonlin_conv_coef)
    for name, value in (
        ('lsetup_frequency', lsetup_frequency),
        ('jac_eval_frequency', jac_eval_frequency),
    ):
        if value is not None:
            options[name] = _integer(name, value, high=np.iinfo('l').max)
    return options


def _counter(mem, name):
    """Read one CVODE statistic."""
    code, value = getattr(cvodes, 'CVodeGet' + name)(mem)
    _check(name, code)
    return value


class CVODE:
    """BDF integration with Newton iteration and a direct linear solver."""

    def __init__(
        self,
        rhs,
        *,
        rtol,
        atol,
        linsolver='dense',
        lband=0,
        uband=0,
        jacfn=None,
        rootfn=None,
        nr_rootfns=1,
        order=None,
        max_steps=None,
        max_nonlin_iters=None,
        max_conv_fails=None,
        max_step_size=None,
        nonlin_conv_coef=None,
        lsetup_frequency=None,
        jac_eval_frequency=None,
    ):
        """Store the callbacks and check scalar controls in the caller's units."""
        if not available():
            raise ImportError(IMPORT_ERROR)
        if linsolver not in ('dense', 'band') or (linsolver == 'band' and jacfn is not None):
            raise ValueError('Use a dense solver for a supplied Jacobian')
        self.rhs, self.jacfn, self.rootfn = rhs, jacfn, rootfn
        self.nroots = _integer('nr_rootfns', nr_rootfns)
        self.rtol = _positive('rtol', rtol)
        self.atol = np.asarray(atol)
        self.band = (lband, uband) if linsolver == 'band' else None
        options = newton_options(nonlin_conv_coef, lsetup_frequency, jac_eval_frequency)
        self.settings = {
            setter: options[name]
            for name, setter in (
                ('nonlin_conv_coef', 'NonlinConvCoef'),
                ('lsetup_frequency', 'LSetupFrequency'),
                ('jac_eval_frequency', 'JacEvalFrequency'),
            )
            if name in options
        }
        for name, value, setter, limit in (
            ('order', order, 'MaxOrd', 5),
            ('max_steps', max_steps, 'MaxNumSteps', np.iinfo('l').max),
            ('max_nonlin_iters', max_nonlin_iters, 'MaxNonlinIters', 2**31 - 1),
            ('max_conv_fails', max_conv_fails, 'MaxConvFails', 2**31 - 1),
        ):
            if value is not None:
                self.settings[setter] = _integer(name, value, high=limit)
        if max_step_size is not None:
            self.settings['MaxStep'] = _positive('max_step_size', max_step_size)
        self._mem = None
        self._info = {}

    @property
    def num_steps(self):
        """Read the step count inside a callback or after integration."""
        if self._mem is not None:
            return _counter(self._mem, 'NumSteps')
        return self._info.get('NumSteps', 0)

    def get_info(self):
        """Return the counters for the last integration."""
        return self._info.copy()

    def solve(self, ts, y0):
        """Integrate to each requested time, stopping at the first event or error."""
        y0 = np.asarray(y0, dtype=float)
        ts = np.asarray(ts, dtype=float)
        if y0.ndim != 1 or not y0.size or not np.isfinite(y0).all():
            raise ValueError('Expected a finite state vector')
        if (
            ts.ndim != 1
            or ts.size < 2
            or not np.isfinite(ts).all()
            or not np.all(np.diff(ts) > 0)
        ):
            raise ValueError('Expected increasing finite output times')
        n = y0.size
        atol = self.atol
        if (
            atol.shape not in ((), y0.shape)
            or atol.dtype.kind not in 'iuf'
            or not np.isfinite(atol).all()
            or np.any(atol <= 0)
        ):
            raise ValueError('atol must be a positive scalar or one positive value per state')
        code, ctx = core.SUNContext_Create(core.SUN_COMM_NULL)
        _check('SUNContext_Create', code)
        vec = core.N_VNew_Serial(n, ctx)
        array = core.N_VGetArrayPointer
        array(vec)[:] = y0
        if self.band is None:
            matrix = core.SUNDenseMatrix(n, n, ctx)
            linear = core.SUNLinSol_Dense(vec, matrix, ctx)
        else:
            lo, hi = self.band
            matrix = core.SUNBandMatrix(
                n, _integer('uband', hi, 0, n - 1), _integer('lband', lo, 0, n - 1), ctx
            )
            linear = core.SUNLinSol_Band(vec, matrix, ctx)
        handle = cvodes.CVodeCreate(cvodes.CV_BDF, ctx)
        mem = handle.get()
        faults = []

        def protect(callback):
            """Return control to Python before raising a callback exception."""

            def wrapped(*args):
                """Save the first exception, including interrupts."""
                if faults:
                    return -1
                try:
                    return int(callback(*args) or 0)
                except BaseException as exc:
                    faults.append(exc)
                    return -1

            return wrapped

        @protect
        def rhs(t, y, d, user):
            """Fill the derivative vector."""
            return self.rhs(t, array(y), array(d))

        @protect
        def jac(t, y, f, j, *rest):
            """Write the native dense matrix through its column-major view."""
            return self.jacfn(t, array(y), array(f), core.SUNDenseMatrix_Data(j))

        @protect
        def root(t, y, g, user):
            """Evaluate the energy ledger and event functions."""
            return self.rootfn(t, array(y), g)

        _check('CVodeInit', cvodes.CVodeInit(mem, rhs, float(ts[0]), vec))
        if atol.ndim:
            tolerances = core.N_VNew_Serial(n, ctx)
            array(tolerances)[:] = atol
            _check('atol', cvodes.CVodeSVtolerances(mem, self.rtol, tolerances))
        else:
            _check('atol', cvodes.CVodeSStolerances(mem, self.rtol, float(atol)))
        _check('CVodeSetLinearSolver', cvodes.CVodeSetLinearSolver(mem, linear, matrix))
        if self.jacfn is not None:
            _check('CVodeSetJacFn', cvodes.CVodeSetJacFn(mem, jac))
        if self.rootfn is not None:
            _check('CVodeRootInit', cvodes.CVodeRootInit(mem, self.nroots, root))
        for name, value in self.settings.items():
            _check(name, getattr(cvodes, 'CVodeSet' + name)(mem, value))

        states = [y0.copy()]
        roots = errors = Samples()
        self._info = {}
        self._mem = mem
        try:
            for t in ts[1:]:
                flag, now = cvodes.CVode(mem, float(t), vec, cvodes.CV_NORMAL)
                if faults:
                    raise faults.pop()
                y = array(vec).copy()
                if flag == 0 or (flag == cvodes.CV_ROOT_RETURN and now == t):
                    states.append(y)
                if flag == cvodes.CV_ROOT_RETURN:
                    roots = Samples(np.array([now]), y[None, :])
                elif flag < 0:
                    errors = Samples(now, y)
                if flag:
                    break
            self._info = {
                name: _counter(mem, name)
                for name in (
                    'NumSteps',
                    'NumRhsEvals',
                    'NumLinSolvSetups',
                    'NumErrTestFails',
                    'LastOrder',
                    'CurrentOrder',
                    'LastStep',
                    'CurrentStep',
                    'NumJacEvals',
                    'NumNonlinSolvIters',
                    'NumNonlinSolvConvFails',
                )
            }
        finally:
            self._mem = None
        message = StatusEnum(flag).name if flag in StatusEnum else f'FLAG_{flag}'
        if flag == cvodes.CV_RHSFUNC_FAIL:
            message += ' (unrecoverable failure in the right-hand side)'
        return Result(
            flag, message, Samples(ts[: len(states)].copy(), np.asarray(states)), roots, errors
        )
