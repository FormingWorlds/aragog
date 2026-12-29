"""Serial double-precision CVODE integration for the entropy solver."""

from __future__ import annotations

import math
from contextlib import suppress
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


FAILURE_REASONS = {
    'TOO_MUCH_WORK': 'step limit reached before the requested output time',
    'TOO_MUCH_ACC': 'requested accuracy exceeds machine precision',
    'ERR_FAILURE': 'error test failed repeatedly or at the minimum step size',
    'CONV_FAILURE': 'corrector failed to converge repeatedly or at the minimum step size',
    'LINIT_FAIL': 'linear solver initialisation failed',
    'LSETUP_FAIL': 'linear solver setup failed',
    'LSOLVE_FAIL': 'linear solve failed',
    'RHSFUNC_FAIL': 'unrecoverable failure in the right-hand side',
    'FIRST_RHSFUNC_ERR': 'right-hand side failed on the first call',
    'REPTD_RHSFUNC_ERR': 'right-hand side failed repeatedly',
    'UNREC_RHSFUNC_ERR': 'solver cannot retry the right-hand side',
    'RTFUNC_FAIL': 'root function failed',
    'NLS_INIT_FAIL': 'nonlinear solver initialisation failed',
    'NLS_SETUP_FAIL': 'nonlinear solver setup failed',
    'CONSTR_FAIL': 'solution violates an inequality constraint',
    'NLS_FAIL': 'nonlinear solve failed',
    'MEM_FAIL': 'memory allocation failed',
    'MEM_NULL': 'solver memory is missing',
    'ILL_INPUT': 'invalid solver input',
    'NO_MALLOC': 'solver is not initialised',
    'BAD_K': 'invalid derivative order',
    'BAD_T': 'derivative time lies outside the last step',
    'BAD_DKY': 'derivative output vector is missing',
    'TOO_CLOSE': 'initial time and first output time are too close',
    'VECTOROP_ERR': 'vector operation failed',
    'NO_QUAD': 'quadrature is not initialised',
    'QRHSFUNC_FAIL': 'unrecoverable failure in the quadrature right-hand side',
    'FIRST_QRHSFUNC_ERR': 'quadrature right-hand side failed on the first call',
    'REPTD_QRHSFUNC_ERR': 'quadrature right-hand side failed repeatedly',
    'UNREC_QRHSFUNC_ERR': 'solver cannot retry the quadrature right-hand side',
    'NO_SENS': 'sensitivity analysis is not enabled',
    'SRHSFUNC_FAIL': 'unrecoverable failure in the sensitivity right-hand side',
    'FIRST_SRHSFUNC_ERR': 'sensitivity right-hand side failed on the first call',
    'REPTD_SRHSFUNC_ERR': 'sensitivity right-hand side failed repeatedly',
    'UNREC_SRHSFUNC_ERR': 'solver cannot retry the sensitivity right-hand side',
    'BAD_IS': 'invalid sensitivity index',
    'NO_QUADSENS': 'quadrature sensitivity analysis is not enabled',
    'QSRHSFUNC_FAIL': 'unrecoverable failure in the quadrature sensitivity right-hand side',
    'FIRST_QSRHSFUNC_ERR': 'quadrature sensitivity right-hand side failed on the first call',
    'REPTD_QSRHSFUNC_ERR': 'quadrature sensitivity right-hand side failed repeatedly',
    'UNREC_QSRHSFUNC_ERR': 'solver cannot retry the quadrature sensitivity right-hand side',
    'CONTEXT_ERR': 'SUNDIALS context reported an error',
    'PROJ_MEM_NULL': 'projection memory is missing',
    'PROJFUNC_FAIL': 'projection function failed',
    'REPTD_PROJFUNC_ERR': 'projection function failed repeatedly',
    'BAD_TINTERP': 'invalid interpolation time',
    'UNRECOGNIZED_ERR': 'unrecognised solver error',
    'NO_ADJ': 'adjoint solver is not initialised',
    'NO_FWD': 'forward integration has not run',
    'NO_BCK': 'no backward problem is defined',
    'BAD_TB0': 'backward initial time lies outside the forward interval',
    'REIFWD_FAIL': 'forward solver reinitialisation failed',
    'FWD_FAIL': 'forward integration failed',
    'GETY_BADT': 'forward state is unavailable at the requested time',
}


LIMIT_CHANGE = 1e-6  # relative change of the longest step that lets CVODE apply a new order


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
    """BDF integration with Newton iteration and a direct linear solver.

    After a solve that ended at a root, ``fired`` holds a flag per root component; more than 1
    is True where components change sign at 1 time.
    """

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
        keep_high_order=False,
        nonlin_conv_coef=None,
        lsetup_frequency=None,
        jac_eval_frequency=None,
    ):
        """Store the callbacks and check scalar controls in the caller's units.

        CVODE chooses the order that permits the longest step, but applies it only together with
        a new step size (``cvStep`` in cvodes.c). When all steps equal ``max_step_size``, round-off
        then decides the order. ``keep_high_order`` prevents this: the limit is lower by
        ``LIMIT_CHANGE`` while a step equals it, so a higher order takes effect, and at the
        highest order CVODE keeps its order and a step at the limit until a step fails.
        """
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
        if not isinstance(keep_high_order, (bool, np.bool_)):
            raise ValueError(f'keep_high_order must be a bool, got {type(keep_high_order)}')
        if keep_high_order and max_step_size is None:
            raise ValueError('keep_high_order needs max_step_size')
        self.keep_high_order = keep_high_order
        self._mem = self._dense = None
        self._info = {}

    @property
    def num_steps(self):
        """Read the step count inside a callback or after integration."""
        if self._mem is not None:
            return _counter(self._mem, 'NumSteps')
        return self._info.get('NumSteps', 0)

    def interpolate(self, t):
        """State at ``t`` inside the last accepted step, from the polynomial of the step.

        For the root function during :meth:`solve`; None before the first step.
        """
        if self._mem is None or self.num_steps == 0:
            return None
        _check('CVodeGetDky', cvodes.CVodeGetDky(self._mem, float(t), 0, self._dense))
        return core.N_VGetArrayPointer(self._dense).copy()

    def get_info(self):
        """Return the counters for the most recent solve, and after a root ``RootsFound``: for
        each root component whether CVODE found it (nonzero) or not (0).

        An input or setup error leaves no counters. If integration or a native
        counter query raises, only NumSteps is available, and only if its query
        succeeds. A negative solver flag alone leaves all counters available.
        """
        return self._info.copy()

    def solve(self, ts, y0):
        """Integrate to each requested time, stopping at the first event or error."""
        self._info, self.fired = {}, None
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

        def control_order():
            """Set the longest step and the growth bounds that act at the end of this step."""
            top, highest = self.settings['MaxStep'], self.settings.get('MaxOrd', 5)
            share = _counter(mem, 'CurrentStep') / top  # 0 before the first step
            limit = top * (1.0 - LIMIT_CHANGE) if share > 1.0 - 0.5 * LIMIT_CHANGE else top
            _check('CVodeSetMaxStep', cvodes.CVodeSetMaxStep(mem, limit))
            # CVODE keeps step and order while the step may grow by less than this factor
            hold = share > 1.0 - 10.0 * LIMIT_CHANGE and _counter(mem, 'LastOrder') == highest
            code = cvodes.CVodeSetEtaFixedStepBounds(mem, 0.0, np.inf if hold else 1.5)
            _check('CVodeSetEtaFixedStepBounds', code)

        @protect
        def rhs(t, y, d, user):
            """Fill the derivative vector."""
            if self.keep_high_order:
                control_order()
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
        self._mem, self._dense = mem, core.N_VNew_Serial(n, ctx)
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
                    found = np.zeros(self.nroots, dtype=np.int32)
                    _check('CVodeGetRootInfo', cvodes.CVodeGetRootInfo(mem, found))
                    self.fired = found != 0
                elif flag < 0:
                    errors = Samples(now, y)
                if flag:
                    break
            info = {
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
            if flag == cvodes.CV_ROOT_RETURN:
                found = np.zeros(self.nroots, dtype=np.int32)
                _check('CVodeGetRootInfo', cvodes.CVodeGetRootInfo(mem, found))
                info['RootsFound'] = tuple(found.tolist())
            self._info = info
        except BaseException:
            # A failed counter query must not replace the callback error.
            with suppress(Exception):
                self._info['NumSteps'] = self.num_steps
            raise
        finally:
            faults.clear()
            self._mem = self._dense = None
        message = StatusEnum(flag).name if flag in StatusEnum else f'FLAG_{flag}'
        if message in FAILURE_REASONS:
            message += f' ({FAILURE_REASONS[message]})'
        return Result(
            flag, message, Samples(ts[: len(states)].copy(), np.asarray(states)), roots, errors
        )
