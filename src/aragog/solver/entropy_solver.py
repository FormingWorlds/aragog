"""Entropy-formulation solver for Aragog.

Solves the entropy equation:
    rho * T * dS/dt = -(1/r^2) d/dr [r^2 F_total] + rho * H

where S is specific entropy [J/kg/K], F_total is the total energy flux
[W/m^2], positive outward, and H is the internal heating rate [W/kg]. The density of a cell
is its mass from the structure over its volume, so rho * T * volume is the
mass times T; the table density enters the transport terms only.

This replaces the temperature-based Solver for PALEOS EOS runs.
Uses the same BDF time integrator (scipy solve_ivp) and staggered
finite-volume mesh.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import math
import numbers
import time
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import scipy
from scipy.constants import Stefan_Boltzmann
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import OptimizeResult, brentq

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from aragog.jax.nondim import NonDimScales

# Import SECS_PER_YEAR directly to avoid circular import with solver/__init__.py
from scipy import constants as _sp_constants

from aragog import lid_balance as _balance
from aragog import lid_supply as _supply
from aragog import surface_lid as _lid
from aragog.config.boundary import (
    _is_real,
    check_atmosphere_reference,
    check_lid_mush_base,
    check_lid_supply,
    check_lid_surface,
    check_subgrid_lid,
    check_surface_temperature,
    held_lid_surface,
    open_part_of,
)
from aragog.config.energy import EOS_FLOOR_MARGIN_DEFAULT
from aragog.config.phases import (
    MATPROP_SMOOTH_WIDTH_DEFAULT,
    SEPARATION_BUOYANCY_DEFAULT,
    SEPARATION_VISCOSITY_DEFAULT,
    SolidRheologyParams,
    check_viscosity_ceiling,
)
from aragog.config.solver import check_eos_domain_mode, check_eos_domain_tolerance
from aragog.eos.domain import EOSDomainError
from aragog.eos.entropy import EntropyEOS
from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from aragog.parser import Parameters, read_structure_file
from aragog.rheology import R_GAS as _R_GAS
from aragog.separation import (
    check_moving_melt_heat,
    check_no_missing_phase,
    check_single_peak,
    heat_flux_law,
    heat_of_moving_melt,
)
from aragog.solver.boundary import BoundaryConditions
from aragog.solver.cvode import CVODE as _cvode
from aragog.solver.cvode import IMPORT_ERROR as _CVODE_IMPORT_ERROR
from aragog.solver.cvode import StatusEnum as _CV_StatusEnum
from aragog.solver.cvode import available, newton_options
from aragog.solver.cvode_jax import LidFactoryMismatch, UnsupportedCoreBCError
from aragog.solver.energy_stream import (
    CallNodes,
    CMBLedger,
    DomainCheck,
    EnergyQuadrature,
    FloorMin,
    ListSink,
    RegimeCheck,
    SolveNodes,
    TableGuard,
    feed,
    outside_limits,
    stored_errors,
)
from aragog.solver.entropy_state import (
    EntropyState,
    MLTDiffusivityError,
    stable_face_mixing,
)
from aragog.solver.lid_events import LidEvents
from aragog.solver.lid_remnant import RemnantLedger
from aragog.utilities import positive_gravity

_CVODE_AVAILABLE = available()
_CV_ROOTFN_AVAILABLE = _CVODE_AVAILABLE

SECS_PER_YEAR: float = _sp_constants.Julian_year


_SHELL_FD_WARNING = (
    'EntropySolver: CVODE computes the Jacobian of a call with a stratified core by finite '
    'differences and by default uses it for several steps; the end state can then be wrong '
    'without an error flag. Register a JAX CVODE factory and set use_jax_jacobian = true'
)

# Largest scale of the Newton error [K] and largest coefficient for the shell of a stratified core.
_SHELL_NEWTON_ERROR = 1.0e-11
_SHELL_NEWTON_COEF = 1.0e-2


def _cvode_newton_defaults(jacfn: 'Callable | None', shell_atol: float | None = None) -> dict:
    """Return the Newton controls of a call for its Jacobian and its core.

    CVODE scales the Newton correction in its convergence test with an estimate of the convergence
    rate. The estimate can fall by a factor of 0.3 per iteration, and by default up to 20 steps
    pass before a setup of the linear solver resets it to 1. The iteration can then stop far from
    the solution of the implicit step, with flag 0. A setup on every step resets the estimate. An
    old Jacobian that is much stiffer than the present one also makes the correction too small; the
    coefficient and the interval of the Jacobian limit this error but do not exclude it.

    Parameters
    ----------
    jacfn : callable or None
        Analytic Jacobian callback, or None for finite differences.
    shell_atol : float or None
        Largest absolute tolerance of the shell temperatures of a stratified core [K]; None
        without a stratified core.

    Returns
    -------
    dict
        Step intervals of the setup and of the Jacobian, and the dimensionless convergence
        coefficient where it is not the CVODE default of 0.1. An analytic Jacobian is new on every
        step. A dense one by finite differences costs a right-hand side per state variable and
        serves up to 50 steps; CVODE replaces it earlier when the iteration does not converge.

        With an analytic Jacobian the coefficient of a stratified core is ``min(1e-2, 1e-11 K /
        shell_atol)``. The iteration stops when the root mean square of its correction, in units
        of the tolerance, is below a limit proportional to the coefficient. Coefficient times
        tolerance is thus the scale of the error in a shell temperature, at most 1e-11 K; the error
        of one cell can be larger. Two cells of the shell can convect on a departure from the
        adiabat of 6e-10 K: an error of that size switches the convection off and on, and the step
        size collapses. The upper limit holds because calls at a tolerance of 1e-11 K did not end
        with 1e-3. CVODE adds to the tolerance ``rtol`` times the change of a temperature since the
        start of the call, so the scale grows with a change above ``shell_atol / rtol``. With
        finite differences the coefficient stays 0.1 and the Jacobian serves up to 10 steps.
    """
    stratified = shell_atol is not None
    interval = 1 if jacfn is not None else 10 if stratified else 50
    options = {'lsetup_frequency': 1, 'jac_eval_frequency': interval}
    if not stratified:
        options['nonlin_conv_coef'] = 1e-4 if jacfn is None else 1e-6
    elif jacfn is not None:
        valid = 0.0 < shell_atol < np.inf  # CVODE refuses any other tolerance
        limit = _SHELL_NEWTON_ERROR / shell_atol if valid else np.inf
        options['nonlin_conv_coef'] = min(_SHELL_NEWTON_COEF, limit)
    return options


def _cvode_options(
    rtol: float,
    atol: float | npt.NDArray,
    max_steps: int,
    max_step: float | None,
    banded: bool,
    jacfn: 'Callable | None' = None,
) -> dict:
    """Return base CVODE options for a replay without a stratified core.

    Here ``jacfn`` selects the Newton controls. The replay removes ``old_api``, ``lmm_type``
    and ``nonlinsolver`` before it passes the options and the separate Jacobian callback
    to CVODE.

    BDF to order 2: orders 1 and 2 are A-stable, while orders 3 to 5 have stability gaps near the
    imaginary axis that the phase-boundary discontinuities of the right-hand side can reach.
    Newton takes up to 10 iterations per step (CVODE default 3) and 25 convergence failures
    (default 10) before CVODE lowers the order, since the stiffness near the crystallisation front
    otherwise locks the order at 1. ``max_steps`` bounds the steps per output interval (SUNDIALS
    mxstep). A ``banded`` call (quasi_steady without a lid) uses the banded linear solver of
    bandwidth 2; the extra state of energy_balance and gradient couples distant nodes, so those
    calls use the dense one. ``max_step`` sets ``max_step_size`` when it is finite.

    Parameters
    ----------
    rtol : float
        Relative tolerance.
    atol : float or ndarray
        Absolute tolerance, one value or one per state component.
    max_steps : int
        Step budget per output interval.
    max_step : float or None
        Largest internal step [solver time units]; None or inf leaves it to CVODE.
    banded : bool
        Use the banded linear solver instead of the dense one.
    jacfn : callable or None
        Analytic Jacobian callback, or None for finite differences.

    Returns
    -------
    dict
        Keyword options for CVODE through sundials4py.
    """
    opts = {
        'old_api': False,
        'rtol': float(rtol),
        'atol': atol,
        'lmm_type': 'BDF',
        'nonlinsolver': 'newton',
        'max_steps': max_steps,
        'order': 2,
        'max_nonlin_iters': 10,
        'max_conv_fails': 25,
        **_cvode_newton_defaults(jacfn),
    }
    opts.update(
        {'linsolver': 'band', 'lband': 2, 'uband': 2} if banded else {'linsolver': 'dense'}
    )
    if max_step is not None and np.isfinite(max_step):
        opts['max_step_size'] = float(max_step)
    return opts


def _cvode_flag_name(flag: int) -> str:
    """Map a raw CVODE return flag to its status-enum name.

    Parameters
    ----------
    flag : int
        Raw CVODE return flag as stored on the solver result, e.g. ``0``,
        ``-1`` (step budget exhausted), ``-4`` (nonlinear-solver failure).

    Returns
    -------
    str
        The CVODE ``StatusEnum`` member name for the
        flag (e.g. ``'SUCCESS'``, ``'TOO_MUCH_WORK'``, ``'CONV_FAILURE'``),
        or ``'FLAG_<flag>'`` when the flag is unknown or the enum is
        unavailable.
    """
    if _CV_StatusEnum is not None:
        try:
            return _CV_StatusEnum(flag).name
        except ValueError:
            pass
    return f'FLAG_{flag}'


# Extra ODE states after the N staggered entropies, in slot order, per core_bc mode: the
# one authority for the extended layout. 'gradient' replaces the whole state vector
# (N+1 gradients plus S_surf) instead of appending, so it is absent.
EXTRA_STATE_SLOTS: dict[str, tuple[str, ...]] = {
    'quasi_steady': (),
    'energy_balance': ('dSdr_cmb',),
    'bower2018': ('T_core',),
    'core_module': ('dSdr_cmb', 'T_core'),
}

logger = logging.getLogger('fwl.' + __name__)

# Lid scalars of SolverOutput in the netCDF snapshot: name, unit, description.
_LID_OUTPUT_FIELDS = (
    ('lid_delta', 'm', 'Sub-grid lid thickness'),
    ('lid_E', 'J m-2', 'Sub-grid lid energy per area'),
    ('lid_T_mean', 'K', 'Mean temperature of the sub-grid lid'),
    ('lid_T_surface', 'K', 'Surface temperature of the sub-grid lid'),
    ('lid_T_base', 'K', 'Base temperature of the sub-grid lid'),
    ('lid_weight', '1', 'Weight of the sub-grid lid'),
    ('lid_delta_eff', 'm', 'Conductive thickness of the sub-grid lid'),
    ('lid_conductance', 'W m-2 K-1', 'Conductance of the sub-grid lid, surface to base'),
    ('lid_F_base', 'W m-2', 'Flux into the base of the sub-grid lid'),
    ('lid_handover_time', 'yr', 'Time of the hand-over of the sub-grid lid to the mesh'),
    ('lid_remnant_nodes', '1', 'Accepted states of the call with a cold lid remnant'),
    ('lid_remnant_time', 'yr', 'Time of the call with a cold lid remnant'),
    (
        'lid_remnant_heat',
        'J m-2',
        'Largest heat outside its profile of the cold lid remnant at the end',
    ),
    ('lid_lost', '1', 'Lids that the call lost to a cold remnant'),
    (
        'lid_lost_heat',
        'J m-2',
        'Heat outside the profiles that the cold lid remnants gained in the call',
    ),
)


class AcceptedStateRangeError(RuntimeError):
    """An accepted EOS state fails a range check at a cell or a basic node.

    For a local violation, limit_kind is cold, hot, missing or nonfinite.
    pressure_pa gives the node pressure in Pa. Both are None for global errors.
    """

    def __init__(
        self, message: str, limit_kind: str | None = None, pressure_pa: float | None = None
    ):
        super().__init__(message)
        self.limit_kind, self.pressure_pa = limit_kind, pressure_pa


class AragogStepBoundError(RuntimeError):
    """One call took a CVODE step past ``solver.max_steps_per_call``.

    Attributes ``t_start``, ``t_end`` and ``t_stop`` [yr] give the call span and the time the
    call stopped at; ``steps`` and ``bound`` the CVODE steps of the call and the bound.
    """

    def __init__(self, t_start: float, t_end: float, t_stop: float, steps: int, bound: int):
        self.t_start, self.t_end, self.t_stop = t_start, t_end, t_stop
        self.steps, self.bound = steps, bound
        super().__init__(
            f'Aragog call {t_start:.9g} -> {t_end:.9g} yr stopped at t = {t_stop:.9g} yr after '
            f'{steps} CVODE steps (bound solver.max_steps_per_call = {bound})'
        )

    def __reduce__(self):
        return type(self), (self.t_start, self.t_end, self.t_stop, self.steps, self.bound)


class LostLidError(RuntimeError):
    """A lid is lost with too much cold heat (``lid_remnant.LOST_LID_KELVIN``). The solver keeps
    the state from before the call, with its lid."""


PartialLidError = _balance.PartialLidError  # a caller finds the errors of a lid in 1 module
LidRangeError = _balance.LidRangeError


class CMBClosureError(RuntimeError):
    """The CMB closure of a call fails its ledger check, or the node slope is not positive."""


# Faults of the CMB terms that end a call: CVODE turns them into a failed step, and the call
# goes back to its start solution.
_CMB_FAULTS = (CMBClosureError,)
# Faults of the NumPy right-hand side, in CVODE or in the energy replay: the call raises and
# goes back to its start solution.
_RHS_FAULTS = (*_CMB_FAULTS, MLTDiffusivityError)


# Volumetric heat capacity [J/m^3/K] of rock, for the solver scale of the lid energy state.
_LID_E_DENSITY_SCALE = 3.6e6
# Entropy intervals of the lid enthalpy table below the solidus, in the melt band and above it;
# the JAX table is padded to the most knots the slice below the solidus holds.
_LID_TABLE_COUNTS = (2048, 512, 2048)
LID_TABLE_KNOTS = _LID_TABLE_COUNTS[0] + 1
_CALL_START = object()  # solve() reads the call-start solution itself
_LEDGER_REPEAT_RTOL = 1.0e-10  # rtol of the one repeat of a call that the CMB ledger refuses


class CMBLedgerMissError(CMBClosureError):
    """A call misses the CMB ledger check by more than 10 times the solver bound."""


class _RepeatRefused(Exception):
    """The repeat of a refused call stopped early or failed the keep rule."""


# The repeat runs for a call at an rtol of at least 10 times _LEDGER_REPEAT_RTOL: the rtol 1e-9
# that PROTEUS sets by default, the default 1e-8 and the retry ladder values above them.
# The keep rule is measured at 1e-8 only: at 1e-9 no measured call missed 10 B, so no repeat ran.
_LEDGER_REPEAT_MAX_RHO = 0.1
_REPEAT_FAULTS = (*_RHS_FAULTS, AcceptedStateRangeError, _RepeatRefused)
_LID_DIAGNOSTICS = ('_lid_handover_time', '_lid_y', '_lid_active', '_lid_last')


def _repeat_keeps(b_ref, r_rep, b_rep) -> bool:
    """Whether the run keeps the checked repeat of a call refused for its CMB ledger miss.

    ``b_ref`` is the bound of the refused attempt, ``r_rep``, ``b_rep`` the miss and bound of
    the repeat. The repeat must miss by at most 10 times both bounds: the check then passes it
    at the refused bound too, which a larger bound of the repeat (more steps, the same atol)
    must not loosen. A closure error keeps its size at the repeat, so a call refused for one
    is refused again; one below 10 times the bound is kept with a warning, as on a first
    attempt. A NaN term fails.
    """
    m = abs(r_rep)
    return bool(m <= 10.0 * b_ref and m <= 10.0 * b_rep)


def _eos_domain_of(eos):
    """The table domain of ``eos``; None for no EOS or an EOS class without one."""
    return eos.domain if hasattr(type(eos), 'domain') else None


@dataclass(frozen=True)
class _LidEval:
    """Sub-grid lid at one RHS evaluation: states, base state, surface and rates (SI)."""

    delta: float
    E: float
    V_fluid: float
    rates: '_lid.LidRates'
    surf: '_lid.LidSurface'
    F_b: float
    m_lid: float
    S_f: float
    S_b: float
    T_b: float
    H_b: float
    H_f: float
    rho: float
    surface: _balance.Balance | None = None
    law: _balance.SurfaceLaw | None = None
    F_c: float | None = None  # conduction and convection to the lid base, with the supply law


def _validate_eos_radius_range(mesh_params) -> None:
    """Validate the loaded external-EOS radial grid against the mesh bounds.

    Duplicates the init-time check in ``Parameters.__post_init__`` so that
    ``EntropySolver.reset()`` catches a regenerated external EOS file
    whose radius range no longer matches the solver's current
    inner_radius / outer_radius. Without this guard the downstream
    ``PchipInterpolator`` calls in ``_initialize_internals`` and
    ``jax.phase._build_gravity_array`` would silently extrapolate gravity
    at grid boundaries, producing a subtle physics bug. Raises ValueError
    with a clear message if the file's radius range is inconsistent with
    the mesh; no-op if the file matches.
    """
    er = np.asarray(mesh_params.eos_radius).ravel()
    if er.size < 2:
        return
    inner = float(mesh_params.inner_radius)
    outer = float(mesh_params.outer_radius)
    span_mesh = outer - inner
    span_eos = float(er[-1]) - float(er[0])
    if not np.all(np.diff(er) > 0):
        raise ValueError(
            'External EOS radius array is not monotonically increasing; '
            'downstream PchipInterpolator would silently corrupt gravity / '
            'pressure / density lookups.'
        )
    # Resume from a saved mesh: Zalmoxis recomputes inner/outer R_int
    # from the live planet state, while the EOS table's radii are
    # frozen at the launch-time mesh. Single-ULP drift between the two
    # is harmless for downstream interpolation but trips a strict
    # `<`/`>` check. Use a relative tolerance scaled to the mesh span,
    # with a 1 m floor so absurd configurations (mismatched planet
    # radii) still raise.
    atol = max(1.0, 1.0e-9 * max(span_mesh, 1.0))
    if (
        float(er[0]) < inner - atol
        or float(er[-1]) > outer + atol
        or (span_mesh > 0 and span_eos < 0.75 * span_mesh)
    ):
        raise ValueError(
            f'External EOS radius range [{er[0]:.3e}, {er[-1]:.3e}] m '
            f'inconsistent with mesh bounds [{inner:.3e}, {outer:.3e}] m. '
            'A regenerated Zalmoxis mesh file may have drifted outside '
            'the solver shell; re-run Zalmoxis with the current planet '
            'radius, or rebuild the EOS table with matching bounds.'
        )


def _phase_prop_float(raw) -> float | None:
    """Convert a phase-property config value to float, or return None if that fails.

    Parameters
    ----------
    raw
        Value from _PhaseParameters: a plain float (from PROTEUS) or
        a string expression with an .eval() method (legacy .cfg parser).
    """
    try:
        return float(raw)
    except (TypeError, ValueError):
        pass
    try:
        return float(raw.eval())
    except Exception:
        return None


def _viscosity(raw, setting: str) -> float:
    """Configured viscosity [Pa s]; a ``ValueError`` names ``setting`` if it is not a number."""
    value = None if isinstance(raw, bool) else _phase_prop_float(raw)
    if value is None:
        raise ValueError(f'{setting} must be a number in Pa s, got {raw!r}')
    return value


def _resolve_step_cap(raw: float | None) -> float:
    """Coerce a configured per-call step cap to the solver's float contract.

    The three per-call step caps (``phi_step_cap``, ``temperature_step_cap``,
    ``entropy_step_cap``) use a disabled sentinel at the configuration layer:
    ``None`` (unset), zero, or any non-positive or non-finite value all mean
    "cap off". The SUNDIALS root function downstream requires a plain float and
    treats a strictly-positive value as the armed cap, so this maps every
    disabled spelling to ``0.0`` and passes a genuine positive cap through
    unchanged. Centralising the coercion keeps the arming inequality
    (``> 0.0``) unambiguous: only a finite positive value can arm a cap, so a
    sentinel can never be misread as a tiny positive threshold.

    Parameters
    ----------
    raw : float or None
        The configured cap value, or ``None`` when unset.

    Returns
    -------
    float
        ``0.0`` when the cap is disabled (``None``, non-finite, or ``<= 0``),
        otherwise the positive cap.
    """
    if raw is None:
        return 0.0
    value = float(raw)
    if not np.isfinite(value) or value <= 0.0:
        return 0.0
    return value


# Single source of truth for the phase-boundary proximity band. The config
# layers (config/energy.py, parser.py) carry their own literal default so a
# user editing a config sees the number in place; this constant is the
# solver-side fallback and must move with them.
_DEFAULT_PHASE_BOUNDARY_ENTROPY_MARGIN = 200.0


def _resolve_entropy_margin(raw: float | None) -> float:
    """Coerce the configured phase-boundary proximity band to a usable float.

    Unlike the step caps, zero is not a valid "disabled" state for this band:
    a non-positive or non-finite margin would make every ``abs(margin) <
    entropy_margin`` test false and silently stop arming the tighter stepping
    across a phase crossing. So a missing (``None``), non-finite, or
    non-positive value falls back to the default rather than disabling the
    band; a genuine positive value passes through unchanged.

    Parameters
    ----------
    raw : float or None
        The configured margin, or ``None`` when the attribute is absent (e.g.
        a coupled build predating the field).

    Returns
    -------
    float
        The default (:data:`_DEFAULT_PHASE_BOUNDARY_ENTROPY_MARGIN`) when the
        input is ``None``, non-finite, or ``<= 0``, otherwise the positive
        margin.
    """
    if raw is None:
        return _DEFAULT_PHASE_BOUNDARY_ENTROPY_MARGIN
    value = float(raw)
    if not np.isfinite(value) or value <= 0.0:
        return _DEFAULT_PHASE_BOUNDARY_ENTROPY_MARGIN
    return value


def _phase_boundary_max_step_clamp(
    near_liq: bool,
    near_sol: bool,
    in_mushy: bool,
    cmb_margin_to_liq: float,
    cmb_margin_to_sol: float,
    entropy_margin: float,
) -> bool:
    """Whether the phase-boundary step control applies (``phase_boundary_cap``).

    The clamp resolves the stiff RHS a cell sees while crossing the
    solidus/liquidus. It fires when any staggered cell is within
    ``entropy_margin`` of either phase boundary (``near_liq``/``near_sol``), any
    cell is inside the mushy band (``in_mushy``), the CMB cell is near the
    liquidus, or the CMB cell is itself inside the mushy band. A
    fully-frozen mantle far below the solidus has no phase-boundary
    stiffness to resolve, so the clamp must NOT fire there: the CMB
    liquidus margin is tested two-sided (``abs``) so a deeply sub-liquidus
    CMB cell (large negative ``cmb_margin_to_liq``) does not trip it, which
    would otherwise pin CVODE to 1-yr steps for the entire post-solidus
    thermal history.

    Parameters
    ----------
    near_liq, near_sol : bool
        Any staggered cell within ``entropy_margin`` of the liquidus / solidus.
    in_mushy : bool
        Any staggered cell strictly inside the two-phase window.
    cmb_margin_to_liq : float
        CMB-cell entropy minus liquidus entropy at the CMB pressure
        [J kg^-1 K^-1]; negative when the CMB cell is sub-liquidus.
    cmb_margin_to_sol : float
        CMB-cell entropy minus solidus entropy at the CMB pressure
        [J kg^-1 K^-1]; positive when the CMB cell is super-solidus.
    entropy_margin : float
        Proximity band in specific-entropy units [J kg^-1 K^-1] within which a
        cell counts as near a phase boundary. Required (no default), so the
        production margin the caller resolves is never silently shadowed by a
        signature default the real path does not use.

    Returns
    -------
    bool
        True when ``max_step`` is 1 yr (``'fixed'``) or set by the rate segments
        (``'rate'``).
    """
    cmb_near_liq = abs(cmb_margin_to_liq) < entropy_margin
    cmb_in_mushy = cmb_margin_to_liq < 0.0 and cmb_margin_to_sol > 0.0
    return bool(near_liq or near_sol or in_mushy or cmb_near_liq or cmb_in_mushy)


# Rate-cap stiff-zone half-width floor [J/kg/K].
_RATE_CAP_MIN_DELTA = 10.0
# rtol above which the rate cap logs one warning (its accuracy is measured at 1e-8).
_RATE_CAP_RTOL_LIMIT = 1.0e-7
# solver.rtol above which Aragog warns once; a looser rtol can lock CVODE (0 of 1026 at 1e-8)
_CVODE_TOL_LIMIT = 1.0e-8
# Relative slack of the lid thickness above the growth stop in the step check: the integrator
# can leave a lid at the stop a little above it (2.5e-5 measured at rtol 1e-6, 1.4e-8 at 1e-7).
_LID_CAP_SLACK = 1.0e-3
# Upper limits of rtol and of the physical atol in rate-cap segments that start sub-solidus.
_SUBSOLIDUS_RTOL = 1.0e-9
_SUBSOLIDUS_ATOL = 1.0e-8
# Least absolute tolerance of the lid heat over the heat: 1e-6 of it, the Newton limit with an
# analytic Jacobian, is 10 round-offs of the heat.
_LID_HEAT_ATOL = 1.0e7 * np.finfo(float).eps


def _subsolidus(S: npt.NDArray, S_sol: npt.NDArray) -> bool:
    """Whether every entry of ``S`` is at or below its solidus entropy ``S_sol``."""
    return bool(np.all(S <= S_sol))


def _boundary_distance(S: npt.NDArray, S_liq: npt.NDArray, S_sol: npt.NDArray) -> npt.NDArray:
    """Distance [J/(kg K)] of each entry of ``S`` to its nearer phase boundary."""
    return np.minimum(np.abs(S - S_liq), np.abs(S - S_sol))


def _segment_arming_margin(
    margin: float, delta: float, cap_mode: str, core_bc: str, use_cvode: bool
) -> float:
    """Entropy margin [J/kg/K] within which a call arms the phase-boundary step control.

    A ``'rate'`` call on CVODE (not the gradient core) also arms for a cell inside the stiff
    zone, whose half-width ``delta`` can exceed ``margin``; every other call, and the step
    caps, use ``margin``.
    """
    if cap_mode == 'rate' and core_bc != 'gradient' and use_cvode:
        return max(margin, delta)
    return margin


def _rate_phase_boundary_times(
    S: npt.NDArray,
    dSdt: npt.NDArray,
    S_liq: npt.NDArray,
    S_sol: npt.NDArray,
    mass: npt.NDArray,
    delta: float,
    rate_floor: bool = True,
) -> npt.NDArray | None:
    """Time [yr] of each entry to its step-setting boundary (see ``_rate_phase_boundary_max_step``).

    Returns an array with a non-finite entry where no boundary counts, or None when ``S``,
    ``dSdt``, the boundaries or the floor are not finite.
    """
    dist = _boundary_distance(S, S_liq, S_sol)
    rate = np.abs(dSdt)
    with np.errstate(invalid='ignore'):  # the check below refuses a mass that is not finite
        floor = float(np.sum(mass * rate) / np.sum(mass)) if rate_floor else 0.0
    if not all(np.isfinite(a).all() for a in (S, rate, floor, S_liq, S_sol)):
        return None
    down = np.where(S > S_liq, S_liq, np.where(S > S_sol, S_sol, np.nan))
    up = np.where(S < S_sol, S_sol, np.where(S < S_liq, S_liq, np.nan))
    ahead = np.abs(np.where(dSdt < 0.0, down, up) - S)
    d_near = np.maximum(dist, _PhaseBoundarySegmentRoot.alpha * delta)
    d = np.where((dist < delta) | ((rate < floor) & (S > S_sol)), d_near, ahead)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        return d / np.maximum(rate, floor)


def _rate_phase_boundary_max_step(
    S: npt.NDArray,
    dSdt: npt.NDArray,
    S_liq: npt.NDArray,
    S_sol: npt.NDArray,
    mass: npt.NDArray,
    delta: float,
    fraction: float = 0.1,
    bounds: tuple[float, float] = (1.0, 100.0),
    rate_floor: bool = True,
) -> float:
    """``max_step`` [yr] from the rate at which cells approach a phase boundary.

    Every cell with a boundary ahead counts: its time to the next boundary in
    the direction it moves is ``|S - S_b| / |dS/dt|``. A cell inside the stiff
    zone (within ``delta`` of either boundary) or a super-solidus cell
    (``S > S_sol``) slower than the mass-weighted mean ``|dS/dt|`` rate floor
    uses the distance to the nearer boundary floored at
    ``_PhaseBoundarySegmentRoot.alpha * delta`` (``0.5 * delta``), matching the
    minimum segment progress distance of ``_PhaseBoundarySegmentRoot``. The
    rate floor covers an isentropic molten or mushy start, where interior cells
    have almost no rate until the thermal boundary layers form. Once every
    entry is at or below the solidus (``np.all(S <= S_sol)``), the upper
    bound relaxes from ``bounds[1]`` to ``np.inf``.

    Parameters
    ----------
    S, dSdt : npt.NDArray
        Entropy [J/(kg K)] and its time derivative [J/(kg K yr)].
    S_liq, S_sol : npt.NDArray
        Liquidus and solidus entropy at each entry's pressure [J/(kg K)], ``S_sol <= S_liq``.
    mass : npt.NDArray
        Weight of each entry in the rate floor [kg]; zero excludes an entry.
    delta : float
        Half-width of the stiff zone around each boundary [J/(kg K)], at least
        ``_RATE_CAP_MIN_DELTA``.
    fraction : float, default 0.1
        Fraction of the shortest time to a boundary used as ``max_step``, in ``(0, 1]``.
    bounds : tuple[float, float], default (1.0, 100.0)
        Lower and molten/mushy upper clip [yr], ``0 <= bounds[0] <= bounds[1]``.
    rate_floor : bool, default True
        Whether to apply the mass-weighted mean ``|dS/dt|`` rate floor.

    Returns
    -------
    float
        Maximum CVODE step size ``max_step`` [yr] in ``[bounds[0], hi]``, where
        ``hi = np.inf`` when the upper bound relaxes (see above) and ``bounds[1]``
        otherwise: ``fraction * min(t_c)`` clipped to ``[bounds[0], hi]`` when
        at least one entry has a finite ``t_c``; ``hi`` when no entry has a
        finite ``t_c``; ``bounds[0]`` when ``S``, ``dSdt``, the boundaries, or
        the floor are not finite.
    """
    t_c = _rate_phase_boundary_times(S, dSdt, S_liq, S_sol, mass, delta, rate_floor)
    if t_c is None:
        return bounds[0]
    t_c = t_c[np.isfinite(t_c)]
    hi = np.inf if _subsolidus(S, S_sol) else bounds[1]
    return float(np.clip(fraction * t_c.min(), bounds[0], hi)) if t_c.size else hi


class _PhaseBoundarySegmentRoot:
    """CVODE root components that end one segment of a rate-cap call.

    Entropies are the staggered cells plus the CMB cell against the
    boundaries at the CMB pressure. Components, anchored at the segment start:

    - ``cap``: the per-call step caps (``_PhiCapRootFunction``), when armed;
      it ends the call.
    - ``stiff``: the smallest distance to a boundary minus ``delta`` outside
      the stiff zone (entry), minus ``2 delta`` inside it (exit, hysteresis).
    - ``entry``: inside the stiff zone only, the smallest distance minus
      ``delta`` over the entries that start outside it.
    - ``progress``: ``alpha`` times each entry's start distance to its nearer
      boundary, at least ``delta``, minus the distance it has moved.
    - ``solidus``: with every entry at or below its solidus at the start, the
      smallest ``S_sol + beyond * delta - S``; it ends the segment once an entry
      passes its solidus, so the next segment starts mushy (an entry left exactly
      at the solidus would count as sub-solidus again).
    - ``rate``: ``_StepLimit.component`` after ``arm``; it ends the segment at a new limit.

    Parameters
    ----------
    S_liq, S_sol : npt.NDArray
        Boundary entropies for the extended entries [J/kg/K].
    y0 : npt.NDArray
        Nondimensional state at the segment start.
    delta : float
        Stiff-zone half-width [J/kg/K].
    inside : bool or None
        Whether the segment starts inside the stiff zone; ``None`` decides
        from ``y0`` (any entry within ``delta`` of a boundary).
    state_scale : npt.NDArray
        Nondimensional state scale; the first ``n_stag`` entries are entropy.
    n_stag : int
        Number of staggered cells.
    cap : _PhiCapRootFunction or None
        Step-cap root function to include as the first component.
    """

    alpha = 0.5  # fraction of the start distance that ends a segment
    beyond = 1e-6  # fraction of delta past the solidus at which 'solidus' fires

    def __init__(self, S_liq, S_sol, y0, delta, inside, state_scale, n_stag, cap=None):
        self.S_liq, self.S_sol, self.delta, self.step_cap = S_liq, S_sol, delta, cap
        self.scale = np.asarray(state_scale, dtype=float).ravel()[:n_stag]
        self.n_stag = n_stag
        self.S0 = self._entropy(y0)
        self.d0 = _boundary_distance(self.S0, self.S_liq, self.S_sol)
        self.inside = bool(np.any(self.d0 < delta)) if inside is None else inside
        self.watch = (self.d0 >= delta) if self.inside else np.isfinite(self.d0)
        self.moving = np.isfinite(self.d0)
        self.reach = self.alpha * np.maximum(self.d0, delta)
        self.solid = _subsolidus(self.S0, self.S_sol)
        self.names = (
            (['cap'] if cap is not None else [])
            + ['stiff']
            + (['entry'] if self.inside and self.watch.any() else [])
            + (['progress'] if self.moving.any() else [])
            + (['solidus'] if self.solid else [])
        )
        self.n_roots, self.limit = len(self.names), None

    def arm(self, limit: '_StepLimit') -> None:
        """Add the component ``rate`` of ``limit``."""
        self.limit, self.names = limit, [*self.names, 'rate']
        self.n_roots += 1

    def _entropy(self, y):
        S = np.asarray(y, dtype=float)[: self.n_stag] * self.scale
        return np.append(S, S[0])

    def components(self, t, y):
        """Root component values at nondimensional ``(t, y)``, in ``names`` order."""
        g = []
        if self.step_cap is not None:
            gc = np.zeros(1)
            self.step_cap.evaluate(t, y, gc)
            g.append(float(gc[0]))
        S = self._entropy(y)
        d = _boundary_distance(S, self.S_liq, self.S_sol)
        g.append(float(d.min()) - (2.0 if self.inside else 1.0) * self.delta)
        if 'entry' in self.names:
            g.append(float(d[self.watch].min()) - self.delta)
        if 'progress' in self.names:
            moved = np.abs(S - self.S0)[self.moving]
            g.append(float(np.min(self.reach[self.moving] - moved)))
        if self.solid:
            g.append(float(np.min(self.S_sol + self.beyond * self.delta - S)))
        if self.limit is not None:
            g.append(self.limit.component(t, y))
        g = np.asarray(g, dtype=float)
        return np.where(np.isfinite(g), g, 1.0)

    def evaluate(self, t, y, g, userdata=None):
        g[:] = self.components(t, y)
        return 0

    def fired(self, t, y, found=None):
        """Name of the component that CVODE found at the root ``(t, y)``.

        A component that jumps through zero is not near zero at its root, so ``found`` (nonzero
        for each component that CVODE found) decides. If it names several, ``cap`` comes first,
        then the component closest to zero, which also decides without ``found``.
        """
        found = () if found is None else found[: self.n_roots]
        if self.step_cap is not None and any(found[:1]):
            return 'cap'
        g = np.abs(self.components(t, y))
        if any(found):
            g = np.where(found, g, np.inf)
        scale = {'stiff': self.delta, 'entry': self.delta, 'solidus': self.delta, 'rate': 1.0}
        if self.step_cap is not None:
            c = self.step_cap  # scaled by the cap that binds, in that cap's own unit
            by_cap = dict(
                phi=c.cap, temperature=c.cap_T, entropy=c.cap_S, eos_floor=c.floor_margin
            )
            scale['cap'] = by_cap.get(c.binding_cap) or max(by_cap.values())
        if 'progress' in self.names:
            scale['progress'] = float(np.min(self.reach[self.moving]))
        g = g / np.array([scale[n] for n in self.names])
        return self.names[int(np.argmin(g))]

    def __getattr__(self, name):
        # Step-cap attributes read by ``_solve_cvode`` on a root; ``phi0`` is 0 without a cap.
        step_cap = self.__dict__.get('step_cap')
        if step_cap is not None:
            return getattr(step_cap, name)
        if name == 'phi0':
            return 0.0
        raise AttributeError(name)


class _StepLimit:
    """Track the step limit between events for calls starting below 90 yr.

    The call start and phase, cap or lid events set the floor ``H`` and origin ``t_e``.
    Below 90 yr, raise ``c = self.now`` to ``min(h, (t - t_e) / 400, 100 yr)`` when that
    minimum reaches ``min(2 c, 99 yr)``. When ``h`` falls to half a raised limit, restart
    the clock and set ``c = max(H, h)``, keeping the same floor.

    All times use the caller's time unit. A solid segment can start above 100 yr.

    Parameters
    ----------
    rate_h : callable
        Return the rate cap ``h`` without the 1 yr floor, or 0 if it cannot be read.
    t, H : float
        Time of the call start and limit there.
    longest : float
        100 yr in the caller's units, the ceiling for raises.
    """

    fraction = 1.0 / 400.0  # limit over the time since the event

    def __init__(self, rate_h, t, H, longest):
        self.rate_h, self.longest = rate_h, longest
        self.event(t, H)

    def event(self, t, H):
        """Start again at time ``t`` from the limit ``H``."""
        self.t_e, self.H, self.now = t, H, H

    @property
    def raised(self) -> bool:
        """Whether the current limit exceeds the event floor."""
        return self.now > self.H

    @property
    def moves(self) -> bool:
        """Whether the present limit can rise or fall."""
        return self.now < 0.9 * self.longest or self.raised

    def component(self, t, y) -> float:
        """Root component: 1 at an event, zero at a raise or a fall."""
        raised = self.raised
        grown = self.fraction * (t - self.t_e)
        aim = np.inf
        if self.now < 0.9 * self.longest:
            aim = min(2.0 * self.now, 0.99 * self.longest)
        if grown < aim and not raised:  # no raise possible yet: no dS/dt needed
            return 1.0 - grown / aim
        h = self.rate_h(t, y)
        if not h > 0.0:
            return 1.0
        rise = 1.0 - min(h, grown) / aim
        return min(rise, 2.0 * h / self.now - 1.0) if raised else rise

    def follow(self, t, y) -> float:
        """Return the limit after a zero of ``component`` at ``(t, y)``, or the floor ``H`` if
        the rate cannot be read there."""
        h = self.rate_h(t, y)
        if not h > 0.0:
            self.event(t, self.H)
        elif h < self.now:
            self.t_e, self.now = t, max(self.H, h)
        else:
            self.now = min(h, self.fraction * (t - self.t_e), self.longest)
        if not self.H <= self.now <= self.longest:
            raise RuntimeError(
                f'rate cap: step limit {self.now:.6e} outside [{self.H:.6e}, '
                f'{self.longest:.6e}] at t={t:.6e} (nondimensional)'
            )
        return self.now


def _mantle_mass_fraction(xi: npt.NDArray) -> npt.NDArray:
    """Normalised mass coordinate for a staggered mass-radius array.

    The staggered coordinate ``xi`` is length-dimensioned with
    ``xi**3 = r_core**3 + 3 M(r_core, r) / rho_avg``, so ``xi**3`` is affine in
    the enclosed mantle mass. Normalising by the array endpoints,

        f = (xi**3 - xi[0]**3) / (xi[-1]**3 - xi[0]**3),

    cancels the average density and returns a monotone ``[0, 1]`` coordinate in
    which equal ``f`` means equal enclosed mass measured from ``xi[0]``. The
    endpoints ``xi[0]`` and ``xi[-1]`` are the innermost and outermost staggered
    cell centres, not the true core and surface radii, so ``f`` is an affine
    proxy for the enclosed mantle mass fraction: exact as a normalised mass
    coordinate spanning the staggered endpoints under the ``xi**3``-affine-in-
    mass relation, and within about one percent of the fraction referenced to
    the true ``[r_core, r_surf]`` boundaries because the endpoints sit half a
    cell inside them. Interpolating a carried entropy field on ``f`` rather than
    raw ``xi`` keeps each parcel's entropy when the mesh deforms, and conserves
    the mass-weighted mean entropy when the total mantle mass between the
    endpoints is unchanged across the re-solve, which is the SPIDER
    fixed-mass-grid parity condition.

    Parameters
    ----------
    xi : npt.NDArray
        Staggered mass-radius coordinates [m], monotone in radius.

    Returns
    -------
    npt.NDArray
        Normalised mass coordinate at each node, same shape as ``xi``. Zeros
        when every node coincides (zero mass span); the caller treats that
        degenerate case as 'no remap' rather than interpolating on it.
    """
    xi3 = np.asarray(xi, dtype=float).ravel() ** 3
    r3_core = min(xi3[0], xi3[-1])
    r3_surf = max(xi3[0], xi3[-1])
    span = r3_surf - r3_core
    if span <= 0.0:
        # Degenerate (all nodes coincident): no meaningful mass fraction.
        return np.zeros_like(xi3)
    return (xi3 - r3_core) / span


def _floor_entropy(weights: npt.NDArray, S_stag: npt.NDArray) -> float:
    """Smaller of the top basic-node entropy ``weights @ S_stag`` and the smallest cell entropy
    (the smallest cell with ``top_node = 'limited'`` or outer BC 5, where ``weights`` is the top
    cell). Where the linear node is above the top cell, the surface node is that cell."""
    return min(float(np.dot(weights, S_stag)), float(np.min(S_stag)))


def _floor_start_level(weights, S_stag, rate_fn, S_min: float, margin: float, span: float):
    """Root level of the EOS floor for one call start, and whether the call is refused.

    The floor entropy ``s0`` is the smaller of the top basic-node entropy ``weights @ S`` and the
    smallest cell entropy. Above ``S_min + margin/2`` (plus ``1e-6 margin``) the level is
    ``S_min + margin``, or ``S_min + margin/2`` below ``S_min + margin``, without an RHS call.
    Closer to the table, the rate of ``s0`` decides, taken as the smallest rate of every component
    no more than ``1e-6 margin`` above ``s0``; the top-node component uses the larger of its own
    rate and the top-cell rate above ``S_min + 2e-6 margin``, as the extrapolated node can fall
    while no cell does; inside that band its own rate counts. Every such
    start arms half its distance to ``S_min``. Above ``S_min + 2e-6 margin`` the call is refused
    when that rate reaches the level in ``span``; at or below it, on any fall, at every span, and
    when no level fits strictly between ``S_min`` and ``s0`` (every start at or below ``S_min``).

    Parameters
    ----------
    weights : np.ndarray
        Weights of the watched top entropy on the cell entropies: the top basic node, or the top
        cell with ``top_node = 'limited'`` or outer BC 5.
    S_stag : np.ndarray
        Cell entropies at the call start [J/kg/K].
    rate_fn : callable
        Returns the cell entropy rates at the call start [J/kg/K/yr]; called only near the table.
    S_min, margin : float
        Table minimum entropy and floor margin [J/kg/K].
    span : float
        Call span [yr].

    Returns
    -------
    tuple
        ``(level, refuse)``: the root level [J/kg/K] or ``None``, and whether the call does not
        advance. A non-finite start gives ``(None, False)`` (the table guard handles it), a NaN
        rate ``(None, True)``.
    """
    S = np.asarray(S_stag, dtype=float)
    if not np.all(np.isfinite(S)):
        return None, False
    s_top = float(np.dot(weights, S))
    s0, tol = min(s_top, float(S.min())), 1.0e-6 * margin
    for level in (S_min + margin, S_min + 0.5 * margin):
        if s0 > level + tol:
            return level, False
    if s0 <= S_min:  # no level fits; the RHS is not evaluated at a state below the table
        return None, True
    rate = np.asarray(rate_fn(), dtype=float)
    node_rate = float(np.dot(weights, rate))
    if s0 > S_min + 2.0 * tol:  # above the table band the top cell counts too
        node_rate = max(node_rate, float(rate[-1]))
    active = rate[S <= s0 + tol].tolist() + ([node_rate] if s_top <= s0 + tol else [])
    r = float(np.min(active))  # a NaN rate fails both comparisons below, so it refuses
    half = 0.5 * (s0 + S_min)
    if s0 <= S_min + 2.0 * tol:  # at the table: any fall, or no room for a level, refuses
        return (half, False) if r >= 0.0 and S_min < half < s0 else (None, True)
    return (half, False) if s0 + r * span > half else (None, True)


def _mantle_melt_fraction(mass_weight, phi, crust: float) -> float:
    """Melt mass over mantle mass: ``phi`` acts on the cell masses, and in the top cell only on
    the part outside the ``crust``, the share [-] of the cell that the lid fills."""
    return float(mass_weight @ phi) - float(mass_weight[-1] * phi[-1]) * crust


class _PhiCapRootFunction:
    """SUNDIALS root function for the per-call step caps and the EOS floor.

    g[0] is the smallest margin of the armed components: the ΔΦ_global cap below, the per-cell
    temperature and entropy caps, and the EOS floor (``_floor_entropy`` minus its level).
    The ΔΦ_global cap fires (g[0]=0) when the mass-weighted |ΔΦ_global(t, y)| relative to
    the start-of-solve value crosses the configured cap. CVODE returns
    at the exact crossing time, so the achieved |ΔΦ_global| equals
    the cap to within CVODE's root tolerance and there is no rate
    estimation involved. The weights are the fixed cell masses, as in the
    helpfile's mass-weighted Phi_global metric, and a lid is solid (:func:`_mantle_melt_fraction`).

    The integrator passes nondimensional ``t`` and ``y``; this class
    re-scales ``y`` to physical entropy via ``state_scale`` before the
    EOS lookup.

    Parameters
    ----------
    eos : EntropyEOS
        Source for Φ(P, S) lookups.
    P_stag : np.ndarray
        Pressure at staggered nodes [Pa].
    cell_mass : np.ndarray
        Mass [kg] of each cell (same length as ``P_stag``).
    n_stag : int
        Number of staggered cells. The first ``n_stag`` entries of
        ``y`` are entropy; later entries are the extra states of the
        core BC mode, which are not needed for Φ_global.
    phi0_global : float
        Φ_global at the start of solve(). Pre-computed by ``solve()``
        before the rootfn is constructed so the cap is anchored to
        the entry state.
    cap : float
        Maximum |ΔΦ_global| permitted per solve() call.
    state_scale : np.ndarray
        Element-wise nondim scaling for the state vector. The first
        ``n_stag`` entries are entropy scales (S_ref); later entries
        scale the boundary state.
    phi0_per_cell, T0_per_cell, S0_per_cell : np.ndarray, optional
        Per-cell melt fraction, temperature [K] and entropy [J/kg/K] at solve entry.
    cap_temperature, cap_entropy : float
        Per-cell temperature [K] and entropy [J/kg/K] caps; 0 disables them.
    floor_weights : np.ndarray, optional
        Weights of the top entropy the EOS floor watches (``None``: no floor).
    floor_level : float
        Floor entropy at which the floor fires [J/kg/K].
    floor_margin : float
        Floor margin m [J/kg/K], the scale of the floor component.
    lid_full : float
        Lid thickness [m] that would fill the top cell; with a lid, ``y[-2]`` is its thickness.
    """

    def __init__(
        self,
        eos,
        P_stag,
        cell_mass,
        n_stag,
        phi0_global,
        cap,
        state_scale,
        phi0_per_cell=None,
        cap_temperature=0.0,
        T0_per_cell=None,
        cap_entropy=0.0,
        S0_per_cell=None,
        floor_weights=None,
        floor_level=0.0,
        floor_margin=0.0,
        lid_full=math.inf,
    ):
        self.eos = eos
        self.P_stag = np.asarray(P_stag, dtype=float).ravel()
        self.mass_weight = np.ravel(cell_mass) / np.sum(cell_mass)
        self.n_stag = int(n_stag)
        self.phi0 = float(phi0_global)
        self.cap = float(cap)
        self.state_scale = np.asarray(state_scale, dtype=float).ravel()
        self.lid_full = float(lid_full)
        # Per-cell melt fraction at solve entry. The cap fires on the
        # larger of the global mass-weighted |ΔΦ| and the maximum
        # single-cell |Δφ|, so a deep cell that crosses the whole
        # two-phase window in one step (a negligible move in the global
        # mean) still returns control to the integrator before the jump.
        self.phi0_cell = (
            None if phi0_per_cell is None else np.asarray(phi0_per_cell, dtype=float).ravel()
        )
        # Optional per-cell temperature and entropy step caps, anchored at
        # solve entry. The melt-fraction cap goes blind once a cell reaches
        # phi=0 or phi=1 (its derivative saturates), so it cannot bound the
        # temperature drop as a cell cools on the solid adiabat just below
        # the solidus. The temperature cap bounds max_i |T_i - T0_i| directly,
        # and the entropy cap bounds max_i |S_i - S0_i| in the native solver
        # variable. Whichever cap is tightest at a given state arrests the
        # integrator (g is the minimum of the active margins).
        self.cap_T = float(cap_temperature)
        self.T0_cell = (
            None if T0_per_cell is None else np.asarray(T0_per_cell, dtype=float).ravel()
        )
        self.cap_S = float(cap_entropy)
        self.S0_cell = (
            None if S0_per_cell is None else np.asarray(S0_per_cell, dtype=float).ravel()
        )
        # EOS floor: the smaller of the top basic-node entropy (floor_weights @ S) and the
        # smallest cell entropy must stay above floor_level, a margin above the table minimum.
        self.floor_w = None if floor_weights is None else np.asarray(floor_weights, dtype=float)
        self.floor_level, self.floor_margin = float(floor_level), float(floor_margin)
        # Hit counter for diagnostics; CVODE may evaluate the rootfn
        # at every internal step so this can grow large.
        self.evals = 0
        # Margin ('phi', 'entropy', 'temperature', 'eos_floor') behind g[0] of the last
        # evaluate(); None before it and after an evaluate() that raised (g[0] a sentinel).
        self.binding_cap = None

    def evaluate(self, t, y, g, userdata=None):
        try:
            y_arr = np.asarray(y, dtype=float)
            S_stag = y_arr[: self.n_stag] * self.state_scale[: self.n_stag]
            # g is the minimum margin across the active caps; CVODE fires
            # when any one is reached. Each cap's EOS lookups are computed
            # only when that cap is enabled. binding_cap tracks which
            # candidate produced the running minimum.
            margin = np.inf
            binding_cap = None
            if self.cap > 0.0:
                phi = np.asarray(self.eos.melt_fraction(self.P_stag, S_stag)).ravel()
                crust = (
                    y_arr[-2] * self.state_scale[-2] / self.lid_full
                    if math.isfinite(self.lid_full)
                    else 0.0
                )
                dphi = abs(_mantle_melt_fraction(self.mass_weight, phi, crust) - self.phi0)
                if self.phi0_cell is not None and phi.size == self.phi0_cell.size:
                    dphi = max(dphi, float(np.max(np.abs(phi - self.phi0_cell))))
                candidate = self.cap - dphi
                if candidate < margin:
                    margin = candidate
                    binding_cap = 'phi'
            if (
                self.cap_S > 0.0
                and self.S0_cell is not None
                and S_stag.size == self.S0_cell.size
            ):
                candidate = self.cap_S - float(np.max(np.abs(S_stag - self.S0_cell)))
                if candidate < margin:
                    margin = candidate
                    binding_cap = 'entropy'
            if self.cap_T > 0.0 and self.T0_cell is not None:
                T = np.asarray(self.eos.temperature(self.P_stag, S_stag)).ravel()
                if T.size == self.T0_cell.size:
                    candidate = self.cap_T - float(np.max(np.abs(T - self.T0_cell)))
                    if candidate < margin:
                        margin = candidate
                        binding_cap = 'temperature'
            if self.floor_w is not None:
                candidate = _floor_entropy(self.floor_w, S_stag) - self.floor_level
                if candidate < margin:
                    margin = candidate
                    binding_cap = 'eos_floor'
            g[0] = margin if np.isfinite(margin) else 1.0
            self.binding_cap = binding_cap
            self.evals += 1
            return 0
        except Exception:  # pragma: no cover - never crash CVODE on rootfn
            # Returning a positive value keeps CVODE integrating; the
            # cap simply does not fire if EOS lookup fails. The outer
            # solve() result will still be correct. The largest armed cap is
            # a safe positive sentinel (at least one cap is positive whenever
            # this rootfn was constructed).
            self.binding_cap = None
            g[0] = max(self.cap, self.cap_T, self.cap_S, self.floor_margin)
            return 0


def _phi_cap_event_factory(
    eos,
    P_stag,
    cell_mass,
    n_stag,
    phi0_global,
    cap,
    state_scale,
    phi0_per_cell=None,
    cap_temperature=0.0,
    T0_per_cell=None,
    cap_entropy=0.0,
    S0_per_cell=None,
    floor_weights=None,
    floor_level=0.0,
    floor_margin=0.0,
    lid_full=math.inf,
):
    """Build a scipy ``solve_ivp`` event for the per-cell step caps.

    ``solve_ivp`` events are callables ``(t, y) -> float`` with sign
    crossings that trigger termination when ``terminal=True``. The
    semantics mirror :class:`_PhiCapRootFunction`: the event value is the
    minimum margin across the active caps, ``cap - max(|ΔΦ_global|,
    max_i |Δφ_i|)`` and, when enabled, ``cap_temperature - max_i |ΔT_i|``
    and ``cap_entropy - max_i |ΔS_i|``, and with ``floor_weights`` the EOS floor
    ``_floor_entropy - floor_level``. Crossing zero from positive to
    negative terminates the integration, so a single deep cell crossing the
    two-phase window or cooling on the solid adiabat arrests the step even
    when the global mean barely moves. The parameters are those of
    :class:`_PhiCapRootFunction`.
    """
    P_stag_arr = np.asarray(P_stag, dtype=float).ravel()
    mass_weight = np.ravel(cell_mass) / np.sum(cell_mass)
    n_stag_int = int(n_stag)
    phi0 = float(phi0_global)
    cap_float = float(cap)
    scale_arr = np.asarray(state_scale, dtype=float).ravel()
    phi0_cell = (
        None if phi0_per_cell is None else np.asarray(phi0_per_cell, dtype=float).ravel()
    )
    cap_T = float(cap_temperature)
    T0_cell = None if T0_per_cell is None else np.asarray(T0_per_cell, dtype=float).ravel()
    cap_S = float(cap_entropy)
    S0_cell = None if S0_per_cell is None else np.asarray(S0_per_cell, dtype=float).ravel()

    def _event(t_nd, y_nd):
        try:
            y_arr = np.asarray(y_nd, dtype=float)
            S_stag = y_arr[:n_stag_int] * scale_arr[:n_stag_int]
            margin = np.inf
            binding_cap = None
            if cap_float > 0.0:
                phi = np.asarray(eos.melt_fraction(P_stag_arr, S_stag)).ravel()
                crust = y_arr[-2] * scale_arr[-2] / lid_full if math.isfinite(lid_full) else 0.0
                dphi = abs(_mantle_melt_fraction(mass_weight, phi, crust) - phi0)
                if phi0_cell is not None and phi.size == phi0_cell.size:
                    dphi = max(dphi, float(np.max(np.abs(phi - phi0_cell))))
                candidate = cap_float - dphi
                if candidate < margin:
                    margin = candidate
                    binding_cap = 'phi'
            if cap_S > 0.0 and S0_cell is not None and S_stag.size == S0_cell.size:
                candidate = cap_S - float(np.max(np.abs(S_stag - S0_cell)))
                if candidate < margin:
                    margin = candidate
                    binding_cap = 'entropy'
            if cap_T > 0.0 and T0_cell is not None:
                T = np.asarray(eos.temperature(P_stag_arr, S_stag)).ravel()
                if T.size == T0_cell.size:
                    candidate = cap_T - float(np.max(np.abs(T - T0_cell)))
                    if candidate < margin:
                        margin = candidate
                        binding_cap = 'temperature'
            if floor_weights is not None:
                candidate = _floor_entropy(floor_weights, S_stag) - float(floor_level)
                if candidate < margin:
                    margin = candidate
                    binding_cap = 'eos_floor'
            _event.binding_cap = binding_cap
            return margin if np.isfinite(margin) else 1.0
        except Exception:
            _event.binding_cap = None
            return max(cap_float, cap_T, cap_S, float(floor_margin))

    _event.terminal = True
    _event.direction = -1.0  # only fire on positive-to-negative crossing
    _event.binding_cap = None
    return _event


_STATUS_DESCRIPTION = (
    'Solver status (0 success, 1 stop at a step-cap event, other values failure)'
)


def _padded_call(fn, *arrays):
    """``fn(*arrays)`` on arrays padded along their first axis to a power-of-2 length with their
    last entry, so ``fn`` compiles once per size class; the result is cut back to the input
    length."""
    n = len(arrays[0])
    if n == 0:
        return np.zeros(0)
    idx = np.minimum(np.arange(1 << (n - 1).bit_length()), n - 1)  # repeats the last entry
    return np.asarray(fn(*(np.asarray(a)[idx] for a in arrays)))[:n]


_ZERO_ENERGY_INTEGRALS = {
    'F_int': 0.0,
    'F_cmb': 0.0,
    'F_cmb_step_avg': None,
    'F_cmb_down': 0.0,
    'Q_radio': 0.0,
    'Q_tidal': 0.0,
    'Q_radio_cons': 0.0,
    'Q_tidal_cons': 0.0,
    'solver_residual': 0.0,
    'state_heat': 0.0,
    'core': 0.0,
    'core_tol': float('nan'),
}


# EOS table guard tolerance [J/kg/K]. A cell at a table edge fails after about this value over
# its outward rate: at 1e-8 J/kg/K per yr, a call of about 1e5 yr.
_EOS_TABLE_TOL = 1.0e-3


def _status_failed(status: int) -> bool:
    """Whether a solver status is a failure: 0 (success) and 1 (step-cap stop) are not."""
    return status not in (0, 1)


# |jgrav| above which its sign must follow rho_s - rho_l.
JGRAV_SIGN_FLOOR = 1.0e-12  # W/m^2


def _check_separation_sign(jgrav, contrast, viscosity, buoyancy):
    """Raise when the separation heat flux opposes the density contrast or is not finite.

    Notes
    -----
    It checks the numpy output of an accepted state; the JAX right-hand side cannot raise.
    """
    modes = f'separation_viscosity {viscosity!r}, separation_buoyancy {buoyancy!r}'
    nonfinite = np.flatnonzero(~(np.isfinite(jgrav) & np.isfinite(contrast)))
    if nonfinite.size:
        k = nonfinite[0]
        raise RuntimeError(
            f'separation heat flux or density contrast not finite at node {k}: jgrav '
            f'{float(jgrav[k])!r} W/m^2, rho_s - rho_l {float(contrast[k])!r} kg/m^3 ({modes}, '
            f'{nonfinite.size} such nodes)'
        )
    bad = np.flatnonzero((np.abs(jgrav) > JGRAV_SIGN_FLOOR) & (jgrav * contrast < 0.0))
    if bad.size:
        k = bad[0]
        raise RuntimeError(
            f'separation heat flux against the density contrast at node {k}: jgrav '
            f'{jgrav[k]:.6e} W/m^2, rho_s - rho_l {contrast[k]:.6e} kg/m^3 '
            f'({modes}, {bad.size} such nodes)'
        )


@dataclass
class SolverOutput:
    """Complete output from one EntropySolver integration step.

    This dataclass is the public contract between Aragog and PROTEUS.
    All quantities needed by the coupling wrapper are included here,
    so callers never need to reach into solver internals. ``status`` 0 (success)
    and 1 (stop at a step-cap event) are successful runs, any other status is a
    failure; ``failed`` tells the two apart.
    """

    # Profiles at staggered nodes
    S_final: npt.NDArray  # entropy [J/kg/K]
    T_stag: npt.NDArray  # temperature [K]
    phi_stag: npt.NDArray  # melt fraction [-]
    rho_stag: npt.NDArray  # density [kg/m^3]
    visc_stag: npt.NDArray  # dynamic viscosity [Pa s]

    # Mesh geometry
    P_stag: npt.NDArray  # pressure at staggered nodes [Pa]
    r_basic: npt.NDArray  # radii at basic nodes [m]
    r_stag: npt.NDArray  # radii at staggered nodes [m]
    vol: npt.NDArray  # shell volumes [m^3]
    mass_stag: npt.NDArray  # mass per shell [kg]

    # Fluxes and heating (at basic / staggered nodes)
    # Total heat flux at basic nodes [W/m^2]; the end values are the applied BC fluxes,
    # except for inner BC 3 and outer BC 5, which the RHS does not impose.
    heat_flux: npt.NDArray
    heating: npt.NDArray  # internal heating at staggered nodes [W/kg]
    eddy_diff: npt.NDArray  # eddy diffusivity at basic nodes [m^2/s]
    cap_stag: npt.NDArray  # cell density times T at staggered nodes [kg K m^-3]

    # Basic-node diagnostics of the final state (PROTEUS write_flux_diagnostics); the flux
    # components omit the boundary conditions at the end nodes, except core_module node 0, which
    # is the bottom cell carried to the CMB pressure (zero gradient) with the applied CMB flux.
    jcond_b: npt.NDArray  # conductive flux [W/m^2]
    jconv_b: npt.NDArray  # convective flux [W/m^2]
    jgrav_b: npt.NDArray  # grav-sep contribution to heat flux [W/m^2]
    jmix_b: npt.NDArray  # phase-mixing heat flux, Bower et al. (2018) Eq. 9 [W/m^2]
    dSdr_b: npt.NDArray  # entropy gradient [J/kg/K/m]
    phi_basic: npt.NDArray  # EOS melt fraction at basic nodes [-]
    T_basic: npt.NDArray  # temperature at basic nodes [K]
    cp_basic: npt.NDArray  # heat capacity at basic nodes [J/kg/K]
    rho_basic: npt.NDArray  # density at basic nodes [kg/m^3]
    porosity_b: npt.NDArray  # density-derived porosity at basic nodes [-]
    rho_solid_b: npt.NDArray  # solid density at the phase boundary, basic nodes [kg/m^3]
    rho_melt_b: npt.NDArray  # melt density at the phase boundary, basic nodes [kg/m^3]
    g_b: npt.NDArray  # gravitational acceleration at basic nodes [m/s^2]

    # Scalar quantities
    T_magma: float  # surface temperature [K]; mush base and live lid: w T_b + (1 - w) T_m
    T_core: float  # CMB temperature [K]
    Phi_global: float  # mass-weighted melt fraction (= M_mantle_liquid / M_mantle)
    Phi_global_vol: float  # porosity-based volumetric melt fraction
    M_mantle: float  # mantle mass [kg], the sum of mass_stag
    M_mantle_liquid: float  # liquid mantle mass [kg]
    M_mantle_solid: float  # solid mantle mass [kg]
    RF_depth: float  # rheological front depth (dimensionless)
    E_th: float  # thermal energy proxy [J]: sum(m * Cp_apparent * T).
    # NOT a proper enthalpy because Cp_apparent is latent-heat-blended and
    # spikes at the rheological transition. Reported as a diagnostic
    # snapshot; use ``E_state`` for conservation work.
    E_state: float  # mantle integrated specific enthalpy [J] -- EOS-consistent
    # ``sum(m * h(P, S))`` from the precomputed ``EntropyEOS.specific_enthalpy``
    # table. Anchor at table corner is arbitrary; differences across time
    # are the conservation diagnostic. Set to NaN when no entropy_eos is
    # attached (e.g. const_properties path).
    E_state_cons: float  # equal to ``E_state`` [J]
    Cp_eff: float  # cell-mass-weighted specific heat [J/kg/K], NaN without positive mass
    F_heat_total: float  # total heating flux [W/m^2]; the source mass of Q_radio_total
    F_cmb: float  # step-average heat flux at CMB (basic node 0) [W/m^2], signed
    # positive-out-of-core; the trapezoidal time-mean over the solver call. With
    # the call duration in seconds (dt_actual is [yr], times the Julian year),
    # F_cmb * A_cmb * dt equals step_dE_F_cmb_J and the closed-mantle balance
    # holds in step-integrated form. ``heat_flux[0]`` keeps the end-of-step value.
    Q_radio_total: float  # mantle-integrated radiogenic power [W]
    Q_tidal_total: float  # mantle-integrated tidal power [W]
    # Q_radio_total, Q_tidal_total and F_heat_total include the mass of the lid.

    # Per-call energy contributions [J], integrated over the call's quadrature nodes; the
    # caller sums them across calls. Positive adds energy to the mantle (step_dE_F_int_J
    # is negative while the mantle loses heat to the atmosphere).
    step_dE_F_int_J: float  # = -∫ F_int * A_int dt [J]
    step_dE_F_cmb_J: float  # = +∫ F_cmb * A_cmb dt [J]
    step_dE_core_J: float  # = ∫ C_eff dT [J] (negative during core cooling)
    step_dE_Q_radio_J: float  # = +∫ Q_radio_total dt [J]
    step_dE_Q_tidal_J: float  # = +∫ Q_tidal_total dt [J]
    step_dE_Q_radio_cons_J: float  # equal to ``step_dE_Q_radio_J``
    step_dE_Q_tidal_cons_J: float  # equal to ``step_dE_Q_tidal_J``

    # Per-call balance residual of the entropy equation: ``Σ m T dS/dt`` minus the boundary
    # fluxes and sources, integrated over the call. Machine-zero by construction; a non-zero
    # value is a fault in the assembly of the flux divergence, not of the time integration.
    step_solver_residual_J: float  # = ∫ (LHS - RHS) dt [J]

    # Enthalpy change of the last structure update at the carried entropy, ``Σ m (h(P_new, S)
    # - h(P_old, S))`` by cell index, with the old cell masses; 0 without an update. For
    # information only: docs/Explanations/energy_diagnostics.md.
    step_dE_compression_J: float

    # Change of the mantle heat content over the call, ``Σ m ∫ T(P, S) dS`` from the EOS table
    # along the entropy path of each cell: the state side of the energy budget. Negative while
    # the mantle cools. Not an enthalpy change: docs/Explanations/energy_diagnostics.md.
    step_dE_state_heat_J: float

    dt_actual: float  # actual integration time [yr]
    time: float  # absolute time of the returned state [yr], the last output time reached
    status: int  # 0 success, 1 stop at a step-cap event, any other value failure

    # Raw CVODE return flag, apart from ``status`` to tell CV_TOO_MUCH_WORK from CV_CONV_FAILURE.
    # The scipy ``solve_ivp`` path has flag 0 and name 'N/A'. A call the EOS table guard fails
    # keeps its flag and has the name 'EOS_TABLE_GUARD'; its dt_actual reaches the last state kept.
    cvode_flag: int = 0
    cvode_flag_name: str = 'N/A'

    # Per-solve core-temperature excursion: the largest absolute change of
    # the core temperature from its solve-entry value over the returned
    # grid [K]. The flag is set when that change exceeds ``tcore_change_limit``
    # (a phase-boundary crossing within one step) or when any sampled core
    # temperature is non-finite (a corrupted solve), independent of the limit.
    tcore_change_max: float = 0.0
    tcore_change_exceeded: bool = False

    # Stratified core_module: the shell temperatures [K] (a resume passes them back with
    # ``set_initial_shell_temperature``), the stable-layer base [m] and the top shell cell [K].
    core_T_shell: npt.NDArray | None = None
    core_layer_base: float = float('nan')
    core_T_top: float = float('nan')
    step_core_tol_J: float = float('nan')  # tolerance scale of step_dE_core_J [J]; NaN: none

    # Sub-grid lid at the end of the call (NaN with the lid off; thickness and energy 0 after a
    # hand-over): thickness [m], energy [J/m^2], mean, surface and base temperature [K], weight
    # [-], conductive thickness delta / f'(0) [m], conductance [W/m^2/K] and basal flux [W/m^2].
    lid_delta: float = float('nan')
    lid_E: float = float('nan')
    lid_T_mean: float = float('nan')
    lid_T_surface: float = float('nan')
    lid_T_base: float = float('nan')
    lid_weight: float = float('nan')
    lid_delta_eff: float = float('nan')
    lid_conductance: float = float('nan')
    lid_F_base: float = float('nan')
    # Time [yr] of the hand-over of the lid to the mesh; NaN before it, without it, or on a
    # resume of a handed-over lid that does not give the time.
    lid_handover_time: float = float('nan')
    # Largest lid weight [-] over the accepted states of the call; NaN with the lid off.
    lid_weight_max: float = float('nan')
    # True if the cap limited growth over melt at any accepted state. None without supply.
    lid_stop_with_melt: bool | None = None
    # Accepted states of the call whose lid is a remnant outside the family of heat profiles: their
    # number, their time [yr] and the largest heat so far of the remnant at the end [J/m^2].
    lid_remnant_nodes: int = 0
    lid_remnant_time: float = 0.0
    lid_remnant_heat: float = 0.0
    # Lids that the call lost to such a remnant and the heat that the remnants gained [J/m^2].
    lid_lost: int = 0
    lid_lost_heat: float = 0.0
    # CMB energy of the call into the core, the negative part of the linear F_cmb A_cmb [J], <= 0.
    step_dE_F_cmb_down_J: float = 0.0
    # End state of the call, not the call: interior stable faces where |J_conv| > |J_cond|, and
    # the largest |J_conv| and |J_mix| on a stable interior face [W/m^2] (stable_face_mixing).
    stable_mixing_faces: int = 0
    stable_mixing_flux_max: float = 0.0
    stable_mixing_jmix_max: float = 0.0

    # Melt-free, unyielded solid viscosity [Pa s] (eta_diff). With rheology on the basic-node
    # blend uses the yield-limited eta_eff instead. get_state() always sets both.
    visc_solid_stag: npt.NDArray | None = None  # at the staggered nodes
    visc_solid_b: npt.NDArray | None = None  # at the basic nodes

    # ── NetCDF output ──────────────────────────────────────────────
    @property
    def failed(self) -> bool:
        """Whether the integration failed (a status other than 0 and 1)."""
        return _status_failed(self.status)

    def to_netcdf(
        self,
        path: str | Path,
        *,
        time: float | None = None,
        description: str = 'Aragog SolverOutput snapshot',
    ) -> None:
        """Write this solver snapshot to a NetCDF4 file.

        Produces a self-contained file that captures the full
        ``SolverOutput`` dataclass: scalar diagnostics, staggered-node
        profiles (entropy, temperature, melt fraction, density,
        viscosity, ...), basic-node profiles (heat flux, per-component
        flux decomposition, ...), and run-level metadata (Aragog
        version, optional simulation time, status code). All fields
        carry CF-style ``units`` and ``long_name`` attributes so the
        file is interpretable without consulting the source.

        Designed for the standalone solver path: a script that builds
        an ``EntropySolver``, runs ``solve()``, and wants a portable
        record of the final state. PROTEUS-coupled runs do *not* use
        this; they assemble their own per-iteration helpfile rows on
        the wrapper side. The two writers are independent on purpose
        so the standalone schema can evolve without breaking PROTEUS.

        Parameters
        ----------
        path : str or Path
            Destination NetCDF4 file. Overwrites if the file exists.
        time : float, optional
            Simulation time at which this snapshot was taken [yr].
            Stored as the scalar ``time`` variable; defaults to
            ``SolverOutput.time``, the time of the stored state.
        description : str, optional
            Free-form description string written to the dataset's
            ``description`` global attribute.

        Notes
        -----
        - Uses ``netCDF4`` directly (already a hard dependency); no
          xarray import to keep startup lean.
        - All array fields are written as ``f8`` (float64). The
          integer ``status`` field is stored as ``i4``.
        - Reading back: ``netCDF4.Dataset(path)`` or
          ``xarray.open_dataset(path)`` both work; the file follows the
          CF-1.8 attribute convention.
        """
        from datetime import datetime, timezone

        import netCDF4 as nc

        from aragog import __version__

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with nc.Dataset(path, mode='w') as ds:
            ds.description = description
            ds.aragog_version = __version__
            ds.created_utc = datetime.now(timezone.utc).isoformat(timespec='seconds')
            ds.Conventions = 'CF-1.8'

            n_stag = int(np.asarray(self.S_final).size)
            n_basic = int(np.asarray(self.r_basic).size)
            ds.createDimension('staggered', n_stag)
            ds.createDimension('basic', n_basic)

            def _scalar(
                name: str,
                value: float | int,
                units: str,
                long_name: str,
                *,
                fill_value_nan: bool = False,
            ) -> None:
                dtype = 'i4' if isinstance(value, (int, np.integer)) else 'f8'
                # CF convention: ``_FillValue`` must be set at variable
                # creation time, not after, otherwise netCDF4 raises
                # AttributeError. Pass it via the ``fill_value`` kwarg of
                # createVariable.
                if fill_value_nan and dtype == 'f8':
                    v = ds.createVariable(name, dtype, fill_value=np.nan)
                else:
                    v = ds.createVariable(name, dtype)
                v.units = units
                v.long_name = long_name
                v[...] = value

            def _arr(name: str, value, dim: str, units: str, long_name: str) -> None:
                arr = np.asarray(value, dtype=np.float64).ravel()
                v = ds.createVariable(name, 'f8', (dim,))
                v.units = units
                v.long_name = long_name
                v[:] = arr

            # Time stamp: the caller's time if given, else the time of the state.
            t_value = float(time) if time is not None else float(self.time)
            _scalar('time', t_value, 'yr', 'Simulation time of snapshot')

            # ── Scalar diagnostics ──────────────────────────────────
            _scalar(
                'T_magma',
                self.T_magma,
                'K',
                'Surface (magma) temperature; with the mush base and a live lid w T_b + (1 - w) max(T_node, T_b)',
            )
            _scalar('T_core', self.T_core, 'K', 'Core-mantle boundary temperature')
            _scalar(
                'Phi_global',
                self.Phi_global,
                '1',
                'Mass-weighted global mantle melt fraction (M_liq / M_mantle)',
            )
            _scalar(
                'Phi_global_vol',
                self.Phi_global_vol,
                '1',
                'Porosity-derived volume melt fraction (V_liq / V_mantle)',
            )
            _scalar('M_mantle', self.M_mantle, 'kg', 'Total mantle mass')
            _scalar('M_mantle_liquid', self.M_mantle_liquid, 'kg', 'Liquid mantle mass')
            _scalar('M_mantle_solid', self.M_mantle_solid, 'kg', 'Solid mantle mass')
            _scalar('RF_depth', self.RF_depth, '1', 'Dimensionless rheological-front depth')
            _scalar('E_th', self.E_th, 'J', 'Thermal energy proxy (legacy sum m*Cp_apparent*T)')
            # E_state and E_state_cons are documented to be NaN on the
            # ``const_properties`` path (no entropy EOS attached). Mark
            # them with ``_FillValue = NaN`` so xarray correctly treats
            # an absent value as intentional missing data rather than a
            # silent corrupted float.
            _scalar(
                'E_state',
                self.E_state,
                'J',
                'EOS-consistent integrated mantle enthalpy',
                fill_value_nan=True,
            )
            _scalar(
                'E_state_cons',
                self.E_state_cons,
                'J',
                'Equal to E_state',
                fill_value_nan=True,
            )
            _scalar(
                'Cp_eff',
                self.Cp_eff,
                'J kg-1 K-1',
                'Cell-mass-weighted mean specific heat',
                fill_value_nan=True,
            )
            _scalar('F_heat_total', self.F_heat_total, 'W m-2', 'Total internal heating flux')
            _scalar(
                'F_cmb',
                self.F_cmb,
                'W m-2',
                'Step-average heat flux at the CMB (positive out of core)',
            )
            _scalar(
                'Q_radio_total', self.Q_radio_total, 'W', 'Mantle-integrated radiogenic power'
            )
            _scalar('Q_tidal_total', self.Q_tidal_total, 'W', 'Mantle-integrated tidal power')
            _scalar(
                'step_dE_F_int_J',
                self.step_dE_F_int_J,
                'J',
                'Per-call surface heat-loss energy',
            )
            _scalar(
                'step_dE_F_cmb_J', self.step_dE_F_cmb_J, 'J', 'Per-call CMB heat-gain energy'
            )
            _scalar('step_dE_core_J', self.step_dE_core_J, 'J', 'Per-call core energy change')
            _scalar(
                'step_core_tol_J',
                self.step_core_tol_J,
                'J',
                'Tolerance scale of the per-call core energy change',
                fill_value_nan=True,
            )
            _scalar(
                'step_dE_Q_radio_J', self.step_dE_Q_radio_J, 'J', 'Per-call radiogenic energy'
            )
            _scalar('step_dE_Q_tidal_J', self.step_dE_Q_tidal_J, 'J', 'Per-call tidal energy')
            _scalar(
                'step_dE_Q_radio_cons_J',
                self.step_dE_Q_radio_cons_J,
                'J',
                'Equal to step_dE_Q_radio_J',
            )
            _scalar(
                'step_dE_Q_tidal_cons_J',
                self.step_dE_Q_tidal_cons_J,
                'J',
                'Equal to step_dE_Q_tidal_J',
            )
            _scalar(
                'step_solver_residual_J',
                self.step_solver_residual_J,
                'J',
                'Per-call entropy-ODE balance residual',
            )
            _scalar(
                'step_dE_compression_J',
                self.step_dE_compression_J,
                'J',
                'Per-call compression work from the structure re-solve',
            )
            _scalar(
                'step_dE_state_heat_J',
                self.step_dE_state_heat_J,
                'J',
                'Per-call entropy-transported heat content change (EOS quadrature)',
            )
            _scalar('dt_actual', self.dt_actual, 'yr', 'Actual integration time of this step')
            _scalar('status', int(self.status), '1', _STATUS_DESCRIPTION)
            _scalar(
                'cvode_flag',
                int(self.cvode_flag),
                '1',
                'Raw CVODE return flag (0 SUCCESS, -1 TOO_MUCH_WORK, '
                '-4 CONV_FAILURE); scipy solve_ivp path reports 0',
            )
            ds.cvode_flag_name = self.cvode_flag_name
            _scalar(
                'tcore_change_max',
                float(self.tcore_change_max),
                'K',
                'Largest per-solve core-temperature change from solve entry',
            )
            if self.core_T_shell is not None:
                ds.createDimension('shell', int(np.asarray(self.core_T_shell).size))
                _arr('core_T_shell', self.core_T_shell, 'shell', 'K', 'Core shell temperatures')
            _scalar(
                'core_layer_base',
                self.core_layer_base,
                'm',
                'Base of the stable core layer',
                fill_value_nan=True,
            )
            _scalar(
                'core_T_top',
                self.core_T_top,
                'K',
                'Temperature at the top of the core shell',
                fill_value_nan=True,
            )
            if np.isfinite(self.lid_delta):  # 0 after the hand-over, NaN with the lid off
                for name, unit, text in _LID_OUTPUT_FIELDS:
                    if name == 'lid_F_base' and self.lid_stop_with_melt is not None:
                        text = 'Heat flux lost by the cell at the covered base of the lid'
                    _scalar(name, getattr(self, name), unit, text, fill_value_nan=True)
                if self.lid_stop_with_melt is not None:
                    _scalar(
                        'lid_stop_with_melt',
                        int(self.lid_stop_with_melt),
                        '1',
                        'Cell thickness limited lid growth over melt during the call',
                    )
            _scalar(
                'tcore_change_exceeded',
                int(self.tcore_change_exceeded),
                '1',
                'Flag (0/1): per-solve core-temperature change exceeds the '
                'limit, or a sampled core temperature is non-finite',
            )

            # ── Staggered-node profiles ─────────────────────────────
            _arr('r_stag', self.r_stag, 'staggered', 'm', 'Radius at staggered nodes')
            _arr('P_stag', self.P_stag, 'staggered', 'Pa', 'Pressure at staggered nodes')
            _arr('S_final', self.S_final, 'staggered', 'J kg-1 K-1', 'Specific entropy')
            _arr('T_stag', self.T_stag, 'staggered', 'K', 'Temperature at staggered nodes')
            _arr(
                'phi_stag',
                self.phi_stag,
                'staggered',
                '1',
                'Melt mass fraction at staggered nodes',
            )
            _arr('rho_stag', self.rho_stag, 'staggered', 'kg m-3', 'Density at staggered nodes')
            _arr(
                'visc_stag',
                self.visc_stag,
                'staggered',
                'Pa s',
                'Dynamic viscosity at staggered nodes',
            )
            _arr('vol', self.vol, 'staggered', 'm3', 'Per-shell volume')
            _arr('mass_stag', self.mass_stag, 'staggered', 'kg', 'Per-shell mass')
            _arr('heating', self.heating, 'staggered', 'W kg-1', 'Internal heating rate')
            _arr('cap_stag', self.cap_stag, 'staggered', 'kg K m-3', 'Cell density times T')

            # ── Basic-node profiles ─────────────────────────────────
            _arr('r_basic', self.r_basic, 'basic', 'm', 'Radius at basic nodes')
            _arr('heat_flux', self.heat_flux, 'basic', 'W m-2', 'Total radial heat flux')
            _arr('eddy_diff', self.eddy_diff, 'basic', 'm2 s-1', 'Eddy thermal diffusivity')
            _arr('jcond_b', self.jcond_b, 'basic', 'W m-2', 'Conductive heat flux')
            _arr('jconv_b', self.jconv_b, 'basic', 'W m-2', 'Convective (MLT) heat flux')
            _arr(
                'jgrav_b',
                self.jgrav_b,
                'basic',
                'W m-2',
                'Gravitational-separation heat-flux contribution',
            )
            _arr('jmix_b', self.jmix_b, 'basic', 'W m-2', 'phase-mixing heat flux')
            _arr('dSdr_b', self.dSdr_b, 'basic', 'J kg-1 K-1 m-1', 'Radial entropy gradient')
            _arr('phi_basic', self.phi_basic, 'basic', '1', 'Melt mass fraction at basic nodes')
            _arr('T_basic', self.T_basic, 'basic', 'K', 'Temperature at basic nodes')
            _arr(
                'cp_basic',
                self.cp_basic,
                'basic',
                'J kg-1 K-1',
                'Heat capacity at basic nodes',
            )
            _arr('rho_basic', self.rho_basic, 'basic', 'kg m-3', 'Density at basic nodes')
            _arr(
                'porosity_b',
                self.porosity_b,
                'basic',
                '1',
                'Density-derived porosity at basic nodes',
            )
            _arr(
                'rho_solid_b',
                self.rho_solid_b,
                'basic',
                'kg m-3',
                'Solid density at the phase boundary at basic nodes',
            )
            _arr(
                'rho_melt_b',
                self.rho_melt_b,
                'basic',
                'kg m-3',
                'Melt density at the phase boundary at basic nodes',
            )
            _arr('g_b', self.g_b, 'basic', 'm s-2', 'Gravitational acceleration at basic nodes')
            for name, dim in (('visc_solid_stag', 'staggered'), ('visc_solid_b', 'basic')):
                if getattr(self, name) is not None:
                    _arr(
                        name,
                        getattr(self, name),
                        dim,
                        'Pa s',
                        f'Melt-free unyielded solid viscosity at {dim} nodes',
                    )


def _isotherm_depth(T_iso, delta, T_b, T_s_of, z_cells, T_cells) -> float | None:
    """Base of the cold region [m] of the profile ``T_s`` (depth 0), ``T_b`` (``delta``) and
    the cells (top first): the deepest point where it rises through ``T_iso``. ``T_s_of()`` is
    called only when that point can lie in the lid. 0 when the whole profile is at or above
    ``T_iso``, None when it stays below."""
    z = np.asarray(z_cells, dtype=float)
    zs = np.r_[delta, max(z[0], delta * (1.0 + 1e-12)), z[1:]]
    Ts = np.r_[T_b, np.asarray(T_cells, dtype=float)]
    rise = np.nonzero((Ts[:-1] < T_iso) & (Ts[1:] >= T_iso))[0]
    if rise.size == 0:
        T_s = T_s_of()
        zs, Ts = np.r_[0.0, zs], np.r_[T_s, Ts]
        if not T_s < T_iso <= T_b:
            return 0.0 if T_s >= T_iso else None
        i = 1
    else:
        i = int(rise[-1]) + 1
    return float(zs[i - 1] + (T_iso - Ts[i - 1]) * (zs[i] - zs[i - 1]) / (Ts[i] - Ts[i - 1]))


def _real_or_none(value) -> float | None:
    """``value`` as a float; None when it is not a real number or too large for a float. A 0-d
    real array with data counts as a number."""
    if isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in 'fiu':
        value = None if np.ma.is_masked(value) else value.item()
    try:
        return float(value) if _is_real(value) else None
    except OverflowError:
        return None


def _top_cell(cell) -> tuple[float, float]:
    """Density [kg/m^3] and surface area [m^2] of a top cell as floats above 0."""
    try:
        rho, area = (_real_or_none(v) or 0.0 for v in cell)
    except (TypeError, ValueError):
        rho = area = 0.0
    if not (0.0 < rho < math.inf and 0.0 < area < math.inf):
        raise ValueError(
            f'set_initial_lid needs a density and area of the top cell above 0, got {cell}'
        )
    return rho, area


def _lid_slots(solver) -> int:
    """Number of lid states at the end of the state vector of ``solver``: 2 with the lid on,
    else 0. It reads only ``_lid_on``, so an object with the solver methods works too."""
    return 2 if getattr(solver, '_lid_on', False) else 0


@functools.cache
def _warn_once_per_process(message: str) -> None:
    """Log ``message`` as a warning, at its first call with this text in the process."""
    logger.warning(message)


class EntropySolver:
    """Entropy-based interior dynamics solver.

    Drop-in replacement for Solver (T-based) when using PALEOS P-S tables.
    Same interface: initialize() -> set_initial_entropy() -> solve().
    PROTEUS can swap Solver for EntropySolver without changing the wrapper.

    Parameters
    ----------
    parameters : Parameters
        Parsed configuration (same as T-based Solver).
    entropy_eos : EntropyEOS
        Loaded P-S EOS tables.
    """

    # (bound, start [yr], end [yr], t_ref [yr]) of the running call and its CVODE steps over
    # the segments solved so far; set by _solve_call before the CVODE solves.
    _call_bound = None
    _call_steps = 0
    _stable_line_logged = False
    _lid_supply: _supply.LidSupply | None = None
    _lid_budget: _supply.MeltBudget | None = None
    # Relative changes of the top cell pressure and the lid surface flux at the last reset [-].
    lid_structure_change: tuple[float, float] = (0.0, 0.0)

    # callable(t_nodes, Y_nodes, aux) -> ndarray (n, 7), or (n, 8) with the lid
    _cvode_step_powers_batch: Callable[..., Any] | None = None
    # Also keep every quadrature node of a CVODE solve as ``energy_trace`` (for tests).
    keep_energy_trace: bool = False
    _batch_powers_calls: int = 0

    def _sync_top_node(self) -> None:
        """Give a limited top node the entropy range of the current EOS tables; log a new range.

        Raises
        ------
        ValueError
            If the entropy range of the EOS is not an interval (NaN, or S_min >= S_max).
        """
        mesh, eos = self.evaluator.mesh, self.entropy_eos
        if mesh.top_node != 'limited':
            return
        bounds = (-np.inf, np.inf) if eos is None else (float(eos.S_min), float(eos.S_max))
        if not bounds[0] < bounds[1]:
            raise ValueError(f'top node: the EOS entropy range {bounds!r} is not an interval')
        mesh.top_bounds = bounds
        if bounds != getattr(self, '_top_bounds_logged', None):
            self._top_bounds_logged = bounds
            if np.isinf(bounds).all():
                logger.warning(
                    'EntropySolver: top node: limited without EOS table bounds '
                    'equals the linear node'
                )
            else:
                logger.info(
                    'EntropySolver: top node: limited (monotone, inside the table '
                    '[%.6g, %.6g] J/kg/K)',
                    *bounds,
                )

    def __init__(self, parameters: Parameters, entropy_eos: EntropyEOS | None = None):
        self.parameters = parameters
        self.entropy_eos = entropy_eos
        self.evaluator: object
        self.state: EntropyState
        self._solution: OptimizeResult
        self.stop_early: bool = False
        self._warned: set[str] = set()
        self._batch_powers_calls: int = 0
        # Optional factory that builds JAX-derived CVODE callbacks.
        # Signature: factory(scales, core_bc_mode) -> (rhs_fn, jac_fn)
        # where ``scales`` is an aragog.jax.nondim.NonDimScales
        # instance built by ``_build_nondim_scales``. The factory is
        # registered by PROTEUS via ``set_jax_cvode_factory()`` when
        # ``config.interior_energetics.aragog.use_jax_jacobian`` is True.
        self._jax_cvode_factory = None
        self._cmb_node_phase = None
        self._cmb_ledger_counts = {'missed': 0, 'excluded': 0}
        self._cmb_ledger_repeats = {'repeated': 0, 'failed': 0}
        self.cmb_ledger = None
        # Output points CVODE returns per macro-step solve; a root ends the call early.
        self._cvode_output_points = self.parameters.solver.cvode_output_points
        # Maximum internal CVODE steps per output interval (SUNDIALS mxstep); exceeding it
        # returns CV_TOO_MUCH_WORK.
        self._max_steps = self.parameters.solver.max_steps
        # Optional per-solve core-temperature change limit [K]. When set,
        # a solve whose core temperature moves by more than this from the
        # solve-entry value at any point on the returned grid raises a flag
        # on the result. The flag is also raised, independent of this
        # limit, whenever any sampled core temperature is non-finite.
        self._tcore_change_limit = self.parameters.solver.tcore_change_limit
        # Compression enthalpy [J] of the last structure update (``step_dE_compression_J``).
        self._last_compression_J = 0.0
        # Staggered mass coordinates captured before a structure re-solve.
        # The carried entropy is interpolated from these onto the new mass
        # grid per parcel (``_remap_entropy_to_current_mesh``) so a parcel
        # keeps its entropy when the total mantle mass drifts across the
        # re-solve. One-shot: consumed by the next ``set_initial_entropy``.
        self._xi_pre_resolve = None

    def set_cvode_newton_options(
        self,
        *,
        nonlin_conv_coef: float | None = None,
        lsetup_frequency: int | None = None,
        jac_eval_frequency: int | None = None,
    ) -> None:
        """Replace the optional CVODE Newton controls for subsequent solves.

        Parameters
        ----------
        nonlin_conv_coef : float, optional
            Positive dimensionless coefficient for the nonlinear convergence test.
        lsetup_frequency : int, optional
            Maximum number of steps between linear solver setups, at least one.
        jac_eval_frequency : int, optional
            Positive step interval for Jacobian updates at linear solver setup.

        Notes
        -----
        CVODE sets up the linear solver on every step. An analytic Jacobian is new on
        every step, one by finite differences after at most 50 steps, or 10 steps with a
        stratified core. The coefficient is 1e-6 with an analytic Jacobian and 1e-4 with
        finite differences. With a stratified core it is ``min(1e-2, 1e-11 K / atol)`` with
        an analytic Jacobian, for the absolute tolerance of the shell temperatures in the call,
        and the CVODE default of 0.1 with finite differences.
        CVODE checks the Jacobian interval only at linear solver setup.
        Call without arguments to restore these defaults.
        """
        self._cvode_newton_options = newton_options(
            nonlin_conv_coef, lsetup_frequency, jac_eval_frequency
        )

    def set_jax_cvode_factory(self, factory, *, phase_params=None) -> None:
        """Register a factory that produces JAX-derived CVODE callbacks.

        The factory is called inside ``solve()`` when ``use_jax_jacobian``
        is enabled in the config. It is given the current nondim scaling
        spec (NonDimScales) and core-BC mode and must return the
        ``(rhs_fn, jac_fn)`` pair accepted by sundials4py CVODE.

        Parameters
        ----------
        factory : callable
            ``factory(scales, core_bc_mode) -> (rhs_fn, jac_fn)`` where
            ``scales`` is an ``aragog.jax.nondim.NonDimScales`` instance.
            ``rhs_fn`` may optionally carry a ``step_powers(t_nodes, Y_nodes, aux)``
            attribute for batched per-call energy power evaluation. The callbacks
            keep the mesh arrays they are built from, so after a structure update
            the factory must build them from the new mesh.
            May be None to disable the Option Z path even if the flag
            is on. A factory that raises
            ``aragog.solver.cvode_jax.UnsupportedCoreBCError`` (bower2018,
            gradient) gives the NumPy RHS after a warning; any other
            exception it raises propagates out of ``solve()``.
        phase_params : PhaseParams, optional
            The solid rheology, switch width, convective threshold and CMB rule must
            agree with the solver. Before initialisation the configuration supplies
            the onset law and CMB rule. The same checks apply to a factory or RHS
            that carries ``phase_params``. A mismatch raises ValueError.
        """
        for candidate in (phase_params, factory):
            self._check_jax_factory_rheology(candidate)
            self._check_jax_factory_width(candidate)
        self._jax_cvode_factory = factory

    def _solid_rheology(self) -> SolidRheologyParams | None:
        """Return ``parameters.phase_solid.rheology``, or None when any link is missing."""
        return getattr(
            getattr(getattr(self, 'parameters', None), 'phase_solid', None), 'rheology', None
        )

    @property
    def _rheology_enabled(self) -> bool:
        """True when the solid rheology is present and enabled."""
        rheo = self._solid_rheology()
        return bool(rheo is not None and rheo.enabled)

    def _check_jax_factory_rheology(
        self, candidate, *, require_when_enabled: bool = False
    ) -> None:
        """Raise ValueError if a JAX factory or RHS carries a mismatched SolidRheologyParams."""
        if candidate is None:
            return
        solver_rheo = self._solid_rheology()
        if solver_rheo is None:
            return
        cand_rheo = getattr(candidate, 'rheology', None)
        if cand_rheo is None:
            pp = getattr(candidate, 'phase_params', None)
            cand_rheo = getattr(pp, 'rheology', None)
        if cand_rheo is not None and cand_rheo != solver_rheo:
            raise ValueError(
                f'JAX CVODE factory PhaseParams.rheology ({cand_rheo!r}) does not match '
                f'parameters.phase_solid.rheology ({solver_rheo!r})'
            )
        if require_when_enabled and solver_rheo.enabled and cand_rheo is None:
            raise ValueError(
                'JAX CVODE factory rhs_fn does not expose PhaseParams.rheology while '
                f'parameters.phase_solid.rheology.enabled=True ({solver_rheo!r})'
            )

    def _check_jax_factory_width(self, candidate) -> None:
        """Check the onset law, the CMB rule and the heat of the separation flux against the state
        used by NumPy."""
        params = getattr(candidate, 'phase_params', candidate)
        if params is None:
            return
        if hasattr(self, '_inner_bc_kind'):
            width = self.state._mlt_switch_width
            threshold = self.state._convective_threshold
            heat = self.state._separation_heat
            inner_bc = self._inner_bc_kind
            copy_cmb = self.state._cmb_from_node_1
        else:  # A factory can be registered before initialize().
            width = self.parameters.energy.mlt_switch_width
            threshold = self.parameters.energy.convective_threshold
            heat = self.parameters.energy.separation_heat
            inner_bc = self.parameters.boundary_conditions.inner_boundary_condition
            copy_cmb = inner_bc in (2, 3)
        for name, expected in (
            ('mlt_switch_width', width),
            ('convective_threshold', threshold),
            ('separation_heat', heat),
        ):
            actual = getattr(params, name, None)
            if actual is not None and actual != expected:
                raise ValueError(
                    f'JAX CVODE factory PhaseParams.{name} ({actual!r}) does not match '
                    f'the solver value ({expected!r})'
                )
        flag = getattr(params, 'cmb_from_node_1', None)
        if flag is not None and flag != copy_cmb:
            raise ValueError(
                f'JAX CVODE factory PhaseParams.cmb_from_node_1 ({flag!r}) does not match '
                f'inner_boundary_condition {inner_bc!r}'
            )

    def _build_nondim_scales(self) -> 'NonDimScales':
        """Construct the per-component NonDimScales for the active state.

        Single source of truth for state and RHS scaling. Mirrors the
        per-state-component scaling rules:

        - quasi_steady core_bc:
              state = [S_0, ..., S_{N-1}],         scale = S_ref each
        - gradient core_bc:
              state = [dSdr_0, ..., dSdr_{N}, S_surf],
              scale = [dSdr_ref, ..., dSdr_ref, S_ref]
        - every other mode appends the extra states named in
          ``EXTRA_STATE_SLOTS``: each ``dSdr_cmb`` slot scales by
          dSdr_ref and each ``T_core`` slot by T_ref (which matches
          the Bower+2018 Table 1 temperature scale). So
          energy_balance gets [S_ref..., dSdr_ref], bower2018
          [S_ref..., T_ref], and core_module
          [S_ref..., dSdr_ref, T_ref], with T_ref for each shell
          temperature of a stratified core.

        ``rhs_scale = t_ref / state_scale`` is derived inside
        NonDimScales.__post_init__; the same dataclass instance feeds
        both the scipy/CVODE wrapper here and the JAX factory. In
        core_module mode T_core and the shell temperatures are offset by
        their values in the current state, so the solver tolerance acts on
        their change within the call, which closes the core energy budget.
        The lid heat has the same offset; :meth:`_nondim_atol` keeps its
        absolute tolerance above the round-off of the heat.
        """
        from aragog.jax.nondim import NonDimScales

        S_ref = self._S_ref
        t_ref = self._t_ref_yr
        dSdr_ref = self._dSdr_ref
        n_s = self._n_stag
        ss = np.full(len(self._S0), S_ref)
        if self._core_bc == 'gradient':
            nb = n_s + 1
            ss[:nb] = dSdr_ref
            ss[nb] = S_ref
        else:
            slots = EXTRA_STATE_SLOTS.get(self._core_bc, ())
            for i, slot in enumerate(slots):
                ss[n_s + i] = dSdr_ref if slot == 'dSdr_cmb' else self._T_ref
            ss[n_s + len(slots) :] = self._T_ref  # shell temperatures of a stratified core
        offset = np.zeros(len(self._S0))
        if self._core_bc == 'core_module':  # the temperatures are integrated as their change
            stop = offset.size - self._n_lid
            offset[n_s + 1 : stop] = self._S0[n_s + 1 : stop]
        if self._n_lid:
            ss[-2] = self._lid_h_top
            ss[-1] = _LID_E_DENSITY_SCALE * self._T_ref * self._lid_h_top
            offset[-1] = self._S0[-1]
        return NonDimScales(state_scale=ss, t_ref=float(t_ref), state_offset=offset)

    def _nondim_atol(self, atol: float, scales: 'NonDimScales') -> npt.NDArray:
        """Nondimensional absolute tolerance per state of the physical one ``atol``.

        That of the lid heat is at least ``_LID_HEAT_ATOL`` times the heat at the call start: a
        Newton iteration converges only where its limit is above the round-off of the state.
        """
        out = atol / scales.state_scale
        if self._n_lid:
            floor = _LID_HEAT_ATOL * abs(scales.state_offset[-1]) / scales.state_scale[-1]
            out[-1] = max(out[-1], floor)
        return out

    @classmethod
    def from_file(cls, filename: str, eos_dir: str, root: str = '') -> 'EntropySolver':
        """Create EntropySolver from a config file and EOS directory.

        Parameters
        ----------
        filename : str
            Path to TOML configuration file.
        eos_dir : str
            Path to directory with SPIDER-format P-S tables.
        root : str
            Root directory for the config file.
        """
        config_path = Path(root) / Path(filename)
        parameters = Parameters.from_file(config_path)
        entropy_eos = EntropyEOS(Path(eos_dir))
        return cls(parameters, entropy_eos)

    def initialize(self) -> None:
        """Initialize mesh, boundary conditions, and entropy state.

        Unlike the T-based Solver, we only need the mesh and BCs from
        the Evaluator. The T-based phase evaluators (which require
        solidus/liquidus files) are replaced by EntropyPhaseEvaluator.
        """
        logger.info('Initializing EntropySolver')
        self._initialize_internals()
        self._move_lid()

    def _initialize_internals(self) -> None:
        """Build mesh, BCs, and entropy phase evaluators."""

        # Build mesh and BCs without the T-based phases
        from aragog.mesh import Mesh

        mesh = Mesh(self.parameters)
        bc = BoundaryConditions(self.parameters, mesh)

        # Create a lightweight evaluator-like object
        class _EntropyEvaluator:
            pass

        self.evaluator = _EntropyEvaluator()
        self.evaluator.mesh = mesh
        self.evaluator.boundary_conditions = bc

        # Cache flattened (1D) mesh arrays for the hot path.
        # Mesh stores (N,1) column vectors; we flatten once here.
        # The truth source for n_stag is mesh.staggered.radii — some
        # mesh builds give mesh.staggered_pressure a different shape
        # (e.g., one extra entry for boundary handling) so we slice
        # the pressure array to match.
        self._n_stag = int(np.asarray(mesh.staggered.radii).shape[0])
        P_basic = np.asarray(mesh.basic_pressure).ravel()
        P_stag = np.asarray(mesh.staggered_pressure).ravel()
        if P_stag.shape[0] != self._n_stag:
            logger.warning(
                'mesh.staggered_pressure length %d != mesh.staggered.radii '
                'length %d, slicing to the latter',
                P_stag.shape[0],
                self._n_stag,
            )
            P_stag = P_stag[: self._n_stag]
        self._area_flat = np.asarray(mesh.basic.area).ravel()
        self._volume_flat = np.asarray(mesh.basic.volume).ravel()
        self._r_basic_flat = np.asarray(mesh.basic.radii).ravel()
        self._r_stag_flat = np.asarray(mesh.staggered.radii).ravel()
        self._P_stag_flat = P_stag
        self._P_basic_flat = P_basic

        # CMB BC mode, set here from config so dSdt can dispatch before set_initial_entropy
        # is called. The five modes and their state layouts are in ``_dSdt_single``.
        self._core_bc = getattr(
            self.parameters.boundary_conditions, 'core_bc', 'energy_balance'
        )
        # Per-node gravity profile when an external mesh file carries
        # eos_gravity (UserDefinedEOS / Zalmoxis path); otherwise the
        # scalar gravitational_acceleration is broadcast across the
        # mesh. Interpolation from the external eos_radius grid onto
        # aragog's basic and staggered node radii keeps gravity
        # consistent with the other node-aligned fields.
        g_scalar = float(
            getattr(
                mesh.eos,
                '_gravitational_acceleration',
                self.parameters.mesh.gravitational_acceleration,
            )
        )
        eos_gravity_arr = np.asarray(
            getattr(self.parameters.mesh, 'eos_gravity', []), dtype=float
        ).ravel()
        eos_radius_arr = np.asarray(
            getattr(self.parameters.mesh, 'eos_radius', []), dtype=float
        ).ravel()
        if eos_gravity_arr.size > 1 and eos_radius_arr.size == eos_gravity_arr.size:
            if not np.all(np.diff(eos_radius_arr) > 0):
                raise ValueError(
                    'External eos_radius is not monotonically increasing; '
                    'PchipInterpolator would silently corrupt the numpy '
                    'gravity profile. Fix by sorting the external EOS '
                    'file columns 0 and 3 so radius is monotonic.'
                )
            # PchipInterpolator (C^1 monotone cubic Hermite) for parity
            # with the pressure/density interpolations in mesh.pressure_eos
            # and the JAX path in jax.phase._build_gravity_array. Gravity
            # is smooth wherever density is smooth, so the cubic Hermite
            # carries no overshoot risk like the solidus/liquidus
            # entropy curves (where PCHIP was rejected upstream).
            if not np.all(np.isfinite(eos_gravity_arr)):
                raise ValueError('gravity profile eos_gravity must be finite on every row')
            g_interp = PchipInterpolator(eos_radius_arr, eos_gravity_arr)
            g_basic = positive_gravity(g_interp(self._r_basic_flat), 'basic nodes')
            g_stag = positive_gravity(g_interp(self._r_stag_flat), 'staggered nodes')
            logger.info(
                'EntropySolver gravity: per-node profile from external mesh '
                '(n=%d, basic range [%.4f, %.4f] m/s^2)',
                eos_gravity_arr.size,
                float(g_basic.min()),
                float(g_basic.max()),
            )
        else:
            g_basic = positive_gravity(
                np.full(self._r_basic_flat.shape, g_scalar), 'basic nodes'
            )
            g_stag = np.full(self._r_stag_flat.shape, g_scalar)
            logger.info(
                'EntropySolver gravity: scalar broadcast (%.4f m/s^2) — '
                'external eos_gravity not available',
                g_scalar,
            )

        # Create entropy phase evaluators for staggered and basic nodes.
        # cp_blend selects how Cp is computed in the mushy zone:
        #   'latent' = SPIDER-parity, latent-heat-augmented Cp
        #   'linear' = linear blend of pure-phase Cp (no latent term)
        cp_blend = getattr(self.parameters.phase_mixed, 'cp_blend', 'latent')
        # separation_viscosity selects the drag viscosity used in
        # gravitational separation: 'melt' (SPIDER-parity single-phase
        # liquid) or 'mixture' (the rheological-transition-blended bulk
        # viscosity).
        separation_viscosity = getattr(
            self.parameters.phase_mixed, 'separation_viscosity', SEPARATION_VISCOSITY_DEFAULT
        )
        logger.info('Gravitational separation drag viscosity: %s', separation_viscosity)
        separation_buoyancy = getattr(
            self.parameters.phase_mixed, 'separation_buoyancy', SEPARATION_BUOYANCY_DEFAULT
        )
        logger.info('Gravitational separation buoyancy: %s', separation_buoyancy)

        phase_kwargs = dict(
            entropy_eos=self.entropy_eos,
            rheological_transition_melt_fraction=(
                self.parameters.phase_mixed.rheological_transition_melt_fraction
            ),
            rheological_transition_width=(
                self.parameters.phase_mixed.rheological_transition_width
            ),
            grain_size=self.parameters.phase_mixed.grain_size,
            cp_blend=cp_blend,
            separation_viscosity=separation_viscosity,
            separation_buoyancy=separation_buoyancy,
            rheology=self._solid_rheology(),
        )

        # Get viscosity and thermal conductivity from config.
        # Values can be plain floats (from PROTEUS) or string expressions
        # (from Aragog's legacy .cfg parser with .eval()).  Try float()
        # first; fall back to .eval() for legacy strings.
        phase_kwargs['viscosity_solid'] = _viscosity(
            self.parameters.phase_solid.viscosity, 'phase_solid.viscosity'
        )
        phase_kwargs['viscosity_liquid'] = _viscosity(
            self.parameters.phase_liquid.viscosity, 'phase_liquid.viscosity'
        )
        # Width of the property blend at the solidus and liquidus (SPIDER get_smoothing).
        phase_kwargs['matprop_smooth_width'] = float(
            getattr(
                self.parameters.phase_mixed,
                'matprop_smooth_width',
                MATPROP_SMOOTH_WIDTH_DEFAULT,
            )
        )
        cond_s = _phase_prop_float(self.parameters.phase_solid.thermal_conductivity)
        if cond_s is not None:
            phase_kwargs['thermal_conductivity_solid'] = cond_s
        cond_l = _phase_prop_float(self.parameters.phase_liquid.thermal_conductivity)
        if cond_l is not None:
            phase_kwargs['thermal_conductivity_liquid'] = cond_l

        # Constant-properties mode (SPIDER -use_const_properties parity)
        _const = getattr(self.parameters.phase_mixed, 'const_properties', False)
        if _const:
            phase_kwargs['const_properties'] = True
            for k in (
                'const_rho',
                'const_Cp',
                'const_alpha',
                'const_cond',
                'const_log10visc',
                'const_T_ref',
                'const_S_ref',
            ):
                phase_kwargs[k] = float(getattr(self.parameters.phase_mixed, k))

        phase_stag = EntropyPhaseEvaluator(
            gravitational_acceleration=g_stag,
            defer_rheology_viscosity=True,
            **phase_kwargs,
        )
        phase_stag.set_pressure(P_stag)

        phase_basic = EntropyPhaseEvaluator(
            gravitational_acceleration=g_basic,
            **phase_kwargs,
        )
        phase_basic.set_pressure(P_basic)
        # The core_module CMB boundary layer at the CMB pressure: the bottom cell's state and
        # the layer's state, updated together.
        self._bl_phase = EntropyPhaseEvaluator(
            gravitational_acceleration=np.repeat(g_basic[:1], 2),
            defer_rheology_viscosity=True,
            **phase_kwargs,
        )
        self._bl_phase.set_pressure(np.repeat(P_basic[:1], 2))
        # The CMB basic node at its pressure, for the closure check over a call's states.
        self._cmb_node_phase = EntropyPhaseEvaluator(
            gravitational_acceleration=float(g_basic[0]),
            defer_rheology_viscosity=True,
            **phase_kwargs,
        )

        # Energy settings
        energy = self.parameters.energy
        self.state = EntropyState(
            evaluator=self.evaluator,
            phase_staggered=phase_stag,
            phase_basic=phase_basic,
            conduction=energy.conduction,
            convection=energy.convection,
            gravitational_separation=energy.gravitational_separation,
            separation_heat=energy.separation_heat,
            mixing=energy.mixing,
            radionuclides=energy.radionuclides,
            tidal=energy.tidal,
            tidal_array=getattr(energy, 'tidal_array', [0.0]),
            eddy_diffusivity_thermal=getattr(energy, 'eddy_diffusivity_thermal', 1.0),
            eddy_diffusivity_chemical=energy.eddy_diffusivity_chemical,
            kappah_floor=energy.kappah_floor,
            convective_threshold=energy.convective_threshold,
            mlt_switch_width=energy.mlt_switch_width,
            cmb_from_node_1=self.parameters.boundary_conditions.inner_boundary_condition
            in (2, 3),
            phase_smoothing=getattr(energy, 'phase_smoothing', 'tanh'),
        )
        self._mass_flat = self.state.cell_density * self._volume_flat  # [kg] of each cell
        # Store radionuclide data for the state's heating computation.
        # ``Parameters.radionuclides`` is a required dataclass field, so
        # the attribute is always present (an empty list when no
        # radionuclides are configured).
        self.evaluator.radionuclides = self.parameters.radionuclides

        # One-shot scan of the loaded EOS tables against the runtime
        # floors (Cp >= 100 J/kg/K, S_liq - S_sol >= 1 J/kg/K). Catches
        # a non-standard or partially-loaded EOS at load time, before
        # any RHS call where the floors could silently bias the
        # integrand.
        self._check_eos_floors()
        self._validate_rheology_setup()
        self._check_separation_law()

        self._sync_top_node()

        # Cache constant BC and mesh terms so the dSdt hot path
        # doesn't recompute them on every RHS call. None of these
        # depend on entropy.
        self._cache_bc_constants()

        # Nondimensionalisation scales. S_ref matches Bower+2018 Table 1
        # exactly (S_0 = 2993 J/kg/K). t_ref is an Aragog-specific choice
        # (1e5 s ~ 54x the SPIDER value of 1834 s = R_0 (S_0 T_0)^{-1/2});
        # both give an O(1) nondim state vector for CVODE, so the choice
        # is internally arbitrary as long as the same value is used in
        # every path that nondimensionalises (NonDimScales handles this).
        # T_ref matches Bower+2018 Table 1 (T_0 = 4034 K) and is used as
        # the nondim scale for the bower2018 core_bc T_core component;
        # using S_ref there would be a units mismatch (J/kg/K vs K).
        # Why nondim at all: in physical units S ~ 3000 J/kg/K, meaning
        # atol=1e-10 demands ~13 significant digits on a 4-digit number.
        # With nondim, atol=1e-10 needs only ~10 digits on an O(1) number.
        self._S_ref = 2993.025100070677  # entropy0 [J/kg/K] (Bower+2018 Table 1)
        self._T_ref = 4034.0  # temperature0 [K] (Bower+2018 Table 1)
        self._t_ref_yr = 1e5 / SECS_PER_YEAR  # time0 [yr]; Aragog convention, not SPIDER
        self._r_ref = 6.371e7  # radius0 [m]
        self._dSdr_ref = self._S_ref / self._r_ref  # [J/kg/K/m]

    def _check_separation_law(self, eta_solid: npt.NDArray | None = None) -> None:
        """Refuse a separation flux that has more than 1 peak in the melt fraction, or tables that
        leave no heat for the phase change.

        ``initialize`` checks the law of the tables at the configured viscosities. With solid
        rheology and ``separation_viscosity = 'mixture'`` the law follows the solid viscosity of
        the state. ``initialize`` then also refuses a rheological transition with its centre above
        a melt fraction of 0.7 or a width outside 0.05 to 0.2: inside these limits the law keeps
        1 peak for every solid that is not softer than the melt, on the tables of the scan in
        docs/Explanations/separation_flux.md. ``get_state`` checks the law of the output state.

        Parameters
        ----------
        eta_solid : ndarray, shape (n_basic,), optional
            Viscosity of the solid in the output state [Pa s]; None for the check at setup.

        Raises
        ------
        ValueError
            From :func:`aragog.separation.check_moving_melt_heat` and
            :func:`aragog.separation.check_single_peak`; with the mixture drag also for a
            transition width that is below 0.002 or not finite, for a configured solid viscosity
            that is not finite and positive, and for a state or a setting outside the limits above.
        """
        phase = self.state.phase_basic
        if not self.state._grav_sep or phase._const_properties:
            return
        mixture = phase._separation_viscosity == 'mixture'
        follows_state = mixture and phase._rheology.enabled
        drag = "gravitational separation and separation_viscosity = 'mixture'"
        if mixture and not 0.0 < phase._visc_solid < np.inf:
            raise ValueError(
                f'phase_solid.viscosity must be finite and positive with {drag}, '
                f'got {phase._visc_solid}'
            )
        solid = phase._visc_solid if eta_solid is None else np.min(eta_solid[1:-1])
        if follows_state and not solid >= phase._visc_liquid:
            source = 'phase_solid.viscosity' if eta_solid is None else 'output state'
            raise ValueError(
                f'{source} has a solid of {solid:.3g} Pa s, softer than the melt of '
                f'{phase._visc_liquid:.3g} Pa s; solid rheology with {drag} needs a stiffer solid'
            )
        if eta_solid is not None and not follows_state:
            return
        narrowest, widest = (0.05, 0.2) if follows_state else (0.002, np.finfo(float).max)
        if mixture and not narrowest <= phase._phi_width <= widest:
            raise ValueError(
                f'rheological_transition_width must be {narrowest} to {widest:.3g} with {drag}'
                f'{" and solid rheology" * follows_state}, got {phase._phi_width}'
            )
        if follows_state and not phase._phi_rheo <= 0.7:
            raise ValueError(
                f'rheological_transition_melt_fraction must be at most 0.7 with {drag} and '
                f'solid rheology, got {phase._phi_rheo}'
            )
        pressure = self._P_basic_flat[1:-1]
        heat = heat_of_moving_melt(phase._eos, pressure, self.state._separation_heat)
        check_moving_melt_heat(pressure, *heat)
        law = self.state.separation_law(None if eta_solid is None else eta_solid[1:-1])
        check_single_peak(heat_flux_law(law, *heat), pressure)

    def _validate_rheology_setup(self) -> None:
        """Validate static mesh and parameter invariants once at solver setup."""
        liq_rheo = getattr(self.parameters.phase_liquid, 'rheology', None)
        if liq_rheo is not None and liq_rheo != SolidRheologyParams():
            raise ValueError('phase_liquid.rheology must keep default (disabled) values')
        if not self._rheology_enabled:
            return
        rheo = self._solid_rheology()
        rheo.__post_init__()
        r_b = self._r_basic_flat
        if r_b.ndim != 1 or r_b.size < 3:
            raise ValueError('basic-node radii must be a 1-D array with at least 3 nodes')
        if not np.all(np.isfinite(r_b)) or r_b[0] <= 0.0 or not np.all(np.diff(r_b) > 0.0):
            raise ValueError(
                'basic-node radii must be finite, positive, and strictly increasing'
            )
        p_b = self._P_basic_flat
        if not np.all(np.isfinite(p_b)) or np.any(p_b < -1.0):
            raise ValueError('basic-node pressure must be finite and >= -1.0 Pa')
        p_s = np.asarray(self.state.phase_staggered.pressure, dtype=float).ravel()
        if not np.all(np.isfinite(p_s)) or np.any(p_s < -1.0):
            raise ValueError('staggered-node pressure must be finite and >= -1.0 Pa')
        g_b = np.asarray(
            self.state.phase_basic.gravitational_acceleration(), dtype=float
        ).ravel()
        g_s = np.asarray(
            self.state.phase_staggered.gravitational_acceleration(), dtype=float
        ).ravel()
        if (
            not np.all(np.isfinite(g_b))
            or np.any(g_b <= 0.0)
            or not np.all(np.isfinite(g_s))
            or np.any(g_s <= 0.0)
        ):
            raise ValueError(
                'gravitational_acceleration at basic and staggered nodes must be finite and positive'
            )
        ml = self.state._mixing_length
        if not np.all(np.isfinite(ml)) or np.any(ml < 0.0):
            raise ValueError('basic-node mixing_length must be finite and non-negative')
        ph = self.state.phase_basic
        if not np.isfinite(ph._visc_solid) or ph._visc_solid <= 0.0:
            raise ValueError('viscosity_solid must be finite and positive')
        check_viscosity_ceiling(ph._visc_solid, rheo)
        if not np.isfinite(ph._phi_rheo) or not (0.0 <= ph._phi_rheo <= 1.0):
            raise ValueError('rheological_transition_melt_fraction must lie in [0, 1]')
        if not np.isfinite(ph._phi_width) or ph._phi_width <= 0.0:
            raise ValueError('rheological_transition_width must be finite and positive')
        if getattr(self.parameters.phase_mixed, 'const_properties', False):
            logger.info(
                'const_properties=True with rheology.enabled=True: setting melt_fraction '
                'phi=0 (solid) and using Arrhenius solid viscosity (const_log10visc unused).'
            )

    def _check_rheology_invariants(
        self,
        trace_y: npt.NDArray | None = None,
        trace_t: npt.NDArray | None = None,
        *,
        step_idx: int = 0,
        time_yr: float | None = None,
    ) -> None:
        """Check solid rheology invariants on an accepted state when rheology is enabled.

        During ``_compute_step_energy_integrals``, the EOS entropy-range check runs on every
        accepted step on both branches, while RHS-state invariants run on the final step on the
        JAX batch branch and on every step on the NumPy loop branch.
        """
        if not self._rheology_enabled:
            return
        rheo = self._solid_rheology()
        if trace_y is not None:
            y_pts = np.asarray(trace_y, dtype=float)
            if y_pts.ndim == 1:
                y_pts = y_pts.reshape(-1, 1)
            n_steps = y_pts.shape[1]
            t_pts = (
                np.atleast_1d(np.asarray(trace_t, dtype=float)).ravel()
                if trace_t is not None
                else np.zeros(n_steps, dtype=float)
            )
            counters = (self.state._pb_cache_hits, self.state._pb_cache_misses)
            try:
                for k_idx in range(n_steps):
                    t_step = float(t_pts[k_idx]) if k_idx < t_pts.size else 0.0
                    self._check_rheology_eos_range(
                        self._stag_entropy(y_pts[:, k_idx]),
                        step_idx=k_idx,
                        time_yr=t_step,
                    )
                    self._dSdt_single(t_step, y_pts[:, k_idx])
                    self._check_rheology_step_invariants(rheo, step_idx=k_idx, time_yr=t_step)
            finally:
                self.state._pb_cache_hits, self.state._pb_cache_misses = counters
            return
        self._check_rheology_step_invariants(rheo, step_idx=step_idx, time_yr=time_yr)

    def _check_rheology_eos_range(
        self,
        s_stag: npt.ArrayLike,
        step_idx: int = 0,
        time_yr: float | None = None,
    ) -> None:
        """Raise :class:`AcceptedStateRangeError` (a ``RuntimeError``) if an accepted state's
        staggered entropy is not finite or leaves ``[S_min, S_max]`` by more than round-off
        (:func:`~aragog.solver.energy_stream.outside_limits`), with
        ``strict_accepted_range`` on or off; return at once without an EOS table, without one of
        its bounds or with ``const_properties``."""
        eos = getattr(self, 'entropy_eos', None)
        if eos is None or getattr(self.parameters.phase_mixed, 'const_properties', False):
            return
        s_min_raw = getattr(eos, 'S_min', None)
        s_max_raw = getattr(eos, 'S_max', None)
        if s_min_raw is None or s_max_raw is None:
            return
        s_min = float(s_min_raw)
        s_max = float(s_max_raw)
        s_arr = np.asarray(s_stag, dtype=float).ravel()
        below, above = outside_limits(s_arr, s_min, s_max)
        valid = np.isfinite(s_arr) & ~below & ~above
        if not np.all(valid):
            bad_node = int(np.flatnonzero(~valid)[0])
            t_val = (
                float(getattr(self.state, '_time', 0.0)) if time_yr is None else float(time_yr)
            )
            raise AcceptedStateRangeError(
                f'rheology invariant violated at step {step_idx}, t={t_val:.6e} yr, '
                f'node {bad_node}: entropy S={s_arr[bad_node]:.6f} J/(kg K) '
                f'outside EOS table [{s_min:.6f}, {s_max:.6f}] J/(kg K)'
            )

    def _check_rheology_step_invariants(
        self, rheo, step_idx: int = 0, time_yr: float | None = None
    ) -> None:
        """Check solid rheology invariants on ``self.state`` at step ``step_idx``."""
        self._check_rheology_eos_range(
            self.state._entropy_staggered,
            step_idx=step_idx,
            time_yr=float(getattr(self.state, '_time', 0.0))
            if time_yr is None
            else float(time_yr),
        )
        eta_eff = np.asarray(self.state._eta_eff_basic, dtype=float).ravel()
        eta_diff = np.asarray(self.state.phase_basic.eta_diff(), dtype=float).ravel()
        eta_bulk = np.asarray(self.state.phase_basic.viscosity(), dtype=float).ravel()
        valid_visc = (
            np.isfinite(eta_eff)
            & np.isfinite(eta_diff)
            & np.isfinite(eta_bulk)
            & (eta_eff > 0.0)
            & (eta_diff > 0.0)
            & (eta_bulk > 0.0)
        )
        if not np.all(valid_visc):
            bad_node = int(np.flatnonzero(~valid_visc)[0])
            raise RuntimeError(
                f'rheology invariant violated at step {step_idx}, node {bad_node}: '
                f'non-finite or non-positive viscosity (eta_eff={eta_eff[bad_node]!r}, '
                f'eta_diff={eta_diff[bad_node]!r}, eta_bulk={eta_bulk[bad_node]!r})'
            )
        ceiling = (10.0 ** float(rheo.viscosity_max_log10)) * (1.0 + 1.0e-12)
        if np.any(eta_eff > ceiling) or np.any(eta_diff > ceiling):
            raise RuntimeError(
                f'rheology invariant violated at step {step_idx}, '
                f'node {int(np.flatnonzero((eta_eff > ceiling) | (eta_diff > ceiling))[0])}: '
                f'viscosity exceeds viscosity_max_log10 ceiling ({ceiling:.3e} Pa s)'
            )
        if np.any(eta_eff > eta_diff * (1.0 + 1.0e-12)):
            bad_node = int(np.flatnonzero(eta_eff > eta_diff * (1.0 + 1.0e-12))[0])
            raise RuntimeError(
                f'rheology invariant violated at step {step_idx}, node {bad_node}: '
                f'eta_eff ({eta_eff[bad_node]:.3e}) exceeds eta_diff ({eta_diff[bad_node]:.3e})'
            )
        lid = self.state._lid_state
        if rheo.stress_closure_mode == 'lid':
            if lid is None:
                raise RuntimeError(
                    f'rheology invariant violated at step {step_idx}: lid_state is None in lid mode'
                )
            for key in (
                'eta_i',
                'T_i',
                'P_T_i',
                'r_i',
                'theta',
                'tau_d',
                'tau_d_lid',
                'd_lid',
                'd_lid_raw',
            ):
                if not np.isfinite(float(lid[key])):
                    raise RuntimeError(
                        f'rheology invariant violated at step {step_idx}: '
                        f'non-finite lid_state[{key!r}]={lid[key]!r}'
                    )
            for tau_key in ('tau_d', 'tau_d_lid'):
                tau_val = float(lid[tau_key])
                if tau_val < 0.0:
                    raise RuntimeError(
                        f'rheology invariant violated at step {step_idx}: '
                        f'{tau_key}={tau_val!r} < 0'
                    )
            w_lid = np.asarray(lid['w_lid'], dtype=float).ravel()
            if np.any(w_lid < -1.0e-12) or np.any(w_lid > 1.0 + 1.0e-12):
                bad_node = int(np.flatnonzero((w_lid < -1.0e-12) | (w_lid > 1.0 + 1.0e-12))[0])
                raise RuntimeError(
                    f'rheology invariant violated at step {step_idx}, node {bad_node}: '
                    f'w_lid={w_lid[bad_node]!r} outside [0, 1]'
                )
            for w_key in ('w_y', 'w_active'):
                w_val = float(lid[w_key])
                if not (-1.0e-12 <= w_val <= 1.0 + 1.0e-12):
                    raise RuntimeError(
                        f'rheology invariant violated at step {step_idx}: '
                        f'{w_key}={w_val!r} outside [0, 1]'
                    )
            d_shell = float(self._r_basic_flat[-1] - self._r_basic_flat[0])
            for d_key in ('d_lid', 'd_lid_raw'):
                d_val = float(lid[d_key])
                if not (0.0 <= d_val <= d_shell * (1.0 + 1.0e-12)):
                    raise RuntimeError(
                        f'rheology invariant violated at step {step_idx}: '
                        f'{d_key}={d_val!r} outside shell thickness [0, {d_shell!r}]'
                    )

    def _check_eos_floors(self) -> None:
        """Scan loaded EOS tables for proximity to runtime floors.

        Conduction clamps Cp from below at 100 J/kg/K
        (``solver/entropy_state.py`` and ``jax/phase.py``) and the
        two-phase fraction denominator clamps ``S_liq - S_sol`` from
        below at 1 J/kg/K. Both floors guard pathological lookups; a
        production MgSiO3 P-S table stays far above either bound. If a
        loaded table sits close to the floor, the floor will silently
        bias the conduction superadiabatic term or the phi denominator
        once the integrator queries that region.

        Emits one warning per offending quantity, table and process at
        solver setup, so a non-standard EOS is flagged before any RHS
        call and a coupled run, which sets up a solver at each step,
        does not repeat it. Skipped under ``const_properties`` and when
        ``self.entropy_eos`` is None (test stubs).
        """
        eos = self.entropy_eos
        if eos is None or not hasattr(eos, '_tables'):
            return
        cp_warn_threshold = 200.0  # 2x the runtime floor (100 J/kg/K)
        ds_warn_threshold = 10.0  # 10x the runtime floor (1 J/kg/K)
        folder = getattr(eos, '_domain_dir', 'memory')
        cp_min, where = float('inf'), ''
        for phase in ('solid', 'melt'):
            key = f'heat_capacity_{phase}'
            table = eos._tables.get(key)
            if table is None:
                continue
            values = np.asarray(table['values'], dtype=float)
            values = np.where(np.isfinite(values), values, np.inf)
            i, j = np.unravel_index(values.argmin(), values.shape)
            if values[i, j] < cp_min:
                cp_min, P, S = float(values[i, j]), table['P'][i], table['S'][j]
                T = float(eos._tables[f'temperature_{phase}']['interp']((P, S)))
                where = f'{phase} table at {P / 1e9:.4g} GPa and {T:.4g} K'
        if cp_min < cp_warn_threshold:
            _warn_once_per_process(
                f'EntropySolver EOS check: min Cp = {cp_min:.1f} J/kg/K in the {where} '
                f'(tables in {folder}), within 2x of the 100 J/kg/K runtime floor. The '
                'conduction superadiabatic term is biased where Cp clips. If a run can reach '
                'this temperature, verify the EOS heat-capacity tables.'
            )
        sol_dict = getattr(eos, '_solidus', None)
        liq_dict = getattr(eos, '_liquidus', None)
        if sol_dict is not None and liq_dict is not None:
            sol_P = np.asarray(sol_dict.get('P', []), dtype=float).ravel()
            sol_S = np.asarray(sol_dict.get('S', []), dtype=float).ravel()
            liq_P = np.asarray(liq_dict.get('P', []), dtype=float).ravel()
            liq_interp = liq_dict.get('interp')
            if sol_P.size and sol_S.size and liq_P.size and liq_interp is not None:
                # Restrict the scan to the intersection of the solidus
                # and liquidus P ranges. _load_spider_phase_boundary
                # builds the liquidus interpolator with bounds_error=
                # False and endpoint fill_values, so a sol_P entry
                # outside [liq_P.min(), liq_P.max()] returns the
                # liquidus endpoint S, which can be smaller than
                # S_sol(P) at the same P, producing a spurious
                # negative ds and a false phase-collapse warning.
                P_lo = max(float(sol_P.min()), float(liq_P.min()))
                P_hi = min(float(sol_P.max()), float(liq_P.max()))
                mask = (sol_P >= P_lo) & (sol_P <= P_hi)
                sol_P_in = sol_P[mask]
                sol_S_in = sol_S[mask]
                if sol_P_in.size:
                    liq_S_at_sol = np.asarray(liq_interp(sol_P_in), dtype=float).ravel()
                    ds = liq_S_at_sol - sol_S_in
                    ds = ds[np.isfinite(ds)]
                    if ds.size:
                        ds_min = float(ds.min())
                        if ds_min < ds_warn_threshold:
                            _warn_once_per_process(
                                'EntropySolver EOS check: min (S_liq - S_sol) = '
                                f'{ds_min:.2f} J/kg/K over the solidus-liquidus P '
                                f'intersection (tables in {folder}), within 10x of the '
                                '1 J/kg/K runtime floor. The two-phase fraction denominator '
                                'will clip where the solidus and liquidus collapse. Verify '
                                'the phase-boundary tables.'
                            )

    def _cache_bc_constants(self) -> None:
        """Pre-compute BC and mesh constants for the dSdt hot path.

        Lifts core_density, core_heat_capacity, area_cmb, M_core,
        r_cmb, r_above, dr_half, vol_first, tfac_core_avg, and the
        outer/inner BC dispatch keys out of the per-RHS-call path.
        Called from ``_initialize_internals`` after BC + mesh setup.

        Hoisting these onto the solver instance is worth a few
        microseconds per RHS evaluation, which compounds over the
        thousand-plus calls per coupling step in stiff regimes.
        """
        bc = self.evaluator.boundary_conditions._settings
        mesh = self.evaluator.mesh

        # Mesh geometry at the CMB
        r_cmb = float(self._r_basic_flat[0])
        r_above = float(self._r_basic_flat[1])
        self._cmb_r_cmb = r_cmb
        self._cmb_r_above = r_above
        self._cmb_dr_cmb = r_above - r_cmb  # basic-node spacing at CMB
        self._cmb_dr_half = 0.5 * self._cmb_dr_cmb  # basic-to-staggered half-spacing
        self._cmb_area = 4.0 * np.pi * r_cmb**2

        # Core properties (constant in time)
        self._core_density = float(mesh.settings.core_density)
        self._core_cp = float(bc.core_heat_capacity)
        self._core_M = (4.0 / 3.0) * np.pi * r_cmb**3 * self._core_density
        self._core_cap = self._core_M * self._core_cp  # J/K
        self._core_tfac = float(getattr(bc, 'tfac_core_avg', 1.147))

        # Quasi-steady BC alpha factor uses (R_above/R_cmb)^2
        self._cmb_radius_ratio_sq = (r_above / r_cmb) ** 2

        # core_module: build the core budget once; the aragog.core constructors validate
        # the params and the CMB radius comes from the mesh, so the geometries agree.
        if 'core_module' in (getattr(self, '_core_bc', None), getattr(bc, 'core_bc', None)):
            from aragog.core import RA_CRIT_PHASE
            from aragog.core.module import (
                build_core_module_budget,
                core_module_cache_key,
                split_core_module_params,
            )

            params, q_radio, ra_crit = split_core_module_params(
                getattr(bc, 'core_module_params', None)
            )
            pm = self.parameters.phase_mixed
            loc, wid = pm.rheological_transition_melt_fraction, pm.rheological_transition_width
            if ra_crit == RA_CRIT_PHASE and not (math.isfinite(loc) and 0.0 < wid < math.inf):
                raise ValueError(
                    "ra_crit_cmb = 'phase' needs a finite rheological_transition_melt_fraction "
                    f'and a finite rheological_transition_width above 0, got {loc} and {wid}'
                )
            # A reset with the same inputs keeps the budget and its compiled functions.
            p_cmb = float(self._P_basic_flat[0])
            key = core_module_cache_key(params, r_cmb, p_cmb)
            if getattr(self, '_core_module_key', None) != key:
                budget = build_core_module_budget(params, r_cmb=r_cmb, p_cmb_fallback=p_cmb)
                self._core_module_budget, self._core_module_key = budget, key
                self._core_module_budget_rate = budget.rate
                if budget.tabulated:
                    logger.info(
                        'Aragog core_module tabulated profile: %d nodes, M_core=%.4e kg, '
                        'isentropes for T_cmb %.0f to %.0f K',
                        budget.profiles.n_nodes,
                        budget.profiles.m_core,
                        float(budget.profiles.t_grid[0]),
                        float(budget.profiles.t_grid[-1]),
                    )
                else:
                    logger.info(
                        'Aragog core_module Gaussian profile: rho_cen=%.2f kg/m3, '
                        'length_scale=%.1f km',
                        float(budget.profiles.rho_cen),
                        float(budget.profiles.length_scale) / 1e3,
                    )
            self._core_module_q_radio, self._core_module_ra_crit_cmb = q_radio, ra_crit
            self._warn_once(
                'core_fields_unused',
                f"core_bc = 'core_module' does not use core_heat_capacity = {self._core_cp:g} "
                f'J/(kg K) or core_density = {self._core_density:g} kg/m^3; the core module '
                'takes the core density and heat capacity from core_module_params',
                level=logging.INFO,
            )
            if self._core_module_budget.stratification:
                self._warn_once(
                    'core_stratification',
                    'core_module stratification is experimental: on CVODE an eroding layer '
                    'needs the analytic Jacobian, and in the verification against thermal_history the '
                    'centre temperature and the inner-core onset of the layer had not converged '
                    'at a relative tolerance of 1e-8; the solver.rtol a stratified run needs is '
                    'not measured, so compare the run with one at a tenfold tighter solver.rtol '
                    '(see the core verification docs)',
                )

        # BC dispatch keys captured once
        self._outer_bc_kind = int(bc.outer_boundary_condition)
        if self._outer_bc_kind == 5:
            self._check_surface_temperature_settings()
        self._refresh_surface_temperature()
        self._outer_bc_value = float(bc.outer_boundary_value)
        self._outer_bc_emiss = float(bc.emissivity)
        self._outer_bc_T_eq = float(bc.equilibrium_temperature)
        self._outer_bc_utbl = bool(bc.param_utbl)
        self._inner_bc_kind = int(bc.inner_boundary_condition)
        self._inner_bc_value = float(bc.inner_boundary_value)
        profile = self.parameters.mesh.mixing_length_profile
        if (
            self._inner_bc_kind == 1
            and bc.core_bc in ('energy_balance', 'gradient')
            and profile == 'nearest_boundary'
        ):
            raise ValueError(
                f'mixing_length_profile = {profile!r} gives the mixing length 0 at the CMB face, '
                f'which sets F_cmb with inner_boundary_condition = 1 and core_bc = '
                f"{bc.core_bc!r}; use mixing_length_profile = 'constant' or another core_bc"
            )
        self._cache_lid_constants(bc)

    def _cache_lid_constants(self, bc) -> None:
        """Cache the sub-grid lid settings and the top-cell geometry.

        The lid length scales read the mesh: the top-cell width is the radial step of the top
        two basic nodes, and the hand-over depth is the depth of the face below the top
        ``lid_handover_cells`` cells. Refuses what ``check_subgrid_lid`` refuses (also when the
        lid is set after parsing) and a ``lid_delta_on`` the top cell cannot hold.
        """
        check_lid_supply(bc.lid_base_supply, bc.lid_crystal_retention, bc.lid_mush_base)
        self._lid_supply = self._lid_budget = None
        if bc.lid_base_supply:
            floor = self.parameters.energy.kappah_floor
            if not _is_real(floor) or not math.isfinite(floor) or floor < 0:
                raise ValueError('lid_base_supply needs finite kappah_floor >= 0 in m²/s')
            if not self.parameters.energy.gravitational_separation:
                raise ValueError('lid_base_supply needs energy.gravitational_separation = true')
            if self.parameters.phase_mixed.separation_viscosity != 'melt':
                raise ValueError("lid_base_supply needs separation_viscosity = 'melt'")
        self._lid_on = bool(getattr(bc, 'subgrid_lid', False))
        self._lid_y = None
        self._lid_mush = False
        self._lid_side = 0
        self._lid_seed = 0.0
        self._lid_const = False
        if not self._lid_on:
            return
        check_subgrid_lid(
            bc.subgrid_lid,
            bc.lid_delta_on,
            bc.lid_delta_lo,
            bc.lid_handover_cells,
            bc.lid_ra_crit,
            self._outer_bc_kind,
            self._core_bc,
            bc.param_utbl,
            lid_mush_base=bc.lid_mush_base,
        )
        self._lid_convection = bool(self.parameters.energy.convection)  # as the mesh state
        self._lid_const = bool(getattr(self.parameters.phase_mixed, 'const_properties', False))
        if self._lid_const and self.entropy_eos is not None:
            raise ValueError(
                'the constant-property lid needs entropy_eos=None: an attached EOS would give '
                'the lid other physics than the column'
            )
        if self._lid_const and not self._lid_handover_armed():
            raise ValueError(
                "the constant-property lid needs the solid rheology with the stress closure 'lid'"
            )
        if self._lid_const and self._core_bc != 'quasi_steady':
            raise ValueError(
                f"the constant-property lid needs core_bc = 'quasi_steady', got {self._core_bc!r}"
            )
        if self.entropy_eos is None and not self._lid_const:
            raise ValueError('subgrid_lid needs the entropy EOS tables')
        r = self._r_basic_flat
        n_cells = int(bc.lid_handover_cells)
        if n_cells >= r.size - 1:
            raise ValueError(
                f'lid_handover_cells = {n_cells} needs more than {n_cells} mesh cells, '
                f'got {r.size - 1}'
            )
        self._lid_h_top = float(r[-1] - r[-2])
        self._lid_area = float(self._area_flat[-1])
        self._lid_full = (
            float(self._volume_flat[-1]) / self._lid_area
        )  # thickness of a full cell
        self._lid_delta_on = float(bc.lid_delta_on)
        lo = bc.lid_delta_lo
        self._lid_delta_lo = 0.5 * self._lid_delta_on if lo is None else float(lo)
        # atol and rtol of the last solve for the melt-back slack; the configured ones before it
        self._lid_call_tol = (
            max(self.parameters.solver.atol, 1.0e-8),
            self.parameters.solver.rtol,
        )
        self._lid_ra_crit = float(bc.lid_ra_crit)
        self._lid_handover_depth = float(r[-1] - r[-1 - n_cells])
        if self._lid_delta_on >= _lid.LID_CAP_FRAC * self._lid_h_top:
            raise ValueError(
                f'lid_delta_on = {self._lid_delta_on} m must lie below lid growth stop '
                f'{_lid.LID_CAP_FRAC} x the top-cell width {self._lid_h_top:.6g} m '
                f'= {_lid.LID_CAP_FRAC * self._lid_h_top:.6g} m'
            )
        V_top = float(self._volume_flat[-1])
        thickest = _lid.LID_CAP_FRAC * (1.0 + _LID_CAP_SLACK) * self._lid_h_top
        if thickest * self._lid_area >= V_top:
            raise ValueError(
                f'the top cell ({self._lid_h_top:.6g} m) has no room below the growth stop of the '
                f'lid: a lid of {thickest:.6g} m under the surface area is above its volume '
                f'{V_top:.6g} m^3; use a thinner top cell'
            )
        eos, P, ph = self.entropy_eos, float(self._P_stag_flat[-1]), self.state.phase_staggered
        self._lid_P = P
        self._lid_rho = float(self.state.cell_density[-1])  # lid and fluid fill the cell mass
        if self._lid_const:  # no solidus: the values below are not read in this mode
            self._lid_props = _lid.ConstantProperties(
                ph._const_T_ref, ph._const_S_ref, ph._const_rho, ph._const_Cp
            )
            self._lid_S_sol = self._lid_S_liq = self._lid_T_sol = math.nan
            self._lid_k = float(ph._const_cond)
        else:
            self._lid_props = eos
            self._lid_S_sol = float(np.asarray(eos.solidus_entropy(P)).item())
            self._lid_S_liq = float(np.asarray(eos.liquidus_entropy(P)).item())
            self._lid_T_sol = float(np.asarray(eos.temperature(P, self._lid_S_sol)).item())
            self._lid_k = float(ph._k_solid)
        rheo = self._solid_rheology() if self._rheology_enabled else None
        self._lid_rheo = rheo
        check_lid_mush_base(bc.lid_mush_base, self._lid_on)
        self._lid_mush = bc.lid_mush_base
        if self._lid_mush and rheo is None:
            raise ValueError('lid_mush_base needs the solid rheology on')
        if (
            self._lid_mush
            and not bc.lid_base_supply
            and not float(self.parameters.energy.kappah_floor) > 0.0
        ):
            raise ValueError(
                'lid_mush_base needs kappah_floor > 0: the base flux of the mush base is the '
                f'floor flux, got kappah_floor = {self.parameters.energy.kappah_floor!r}'
            )
        if self._lid_mush and self._lid_const:
            raise ValueError(
                'lid_mush_base needs the entropy EOS tables: the constant-property column has no '
                'solidus for the lid base'
            )
        self._lid_H = None
        if rheo is not None and rheo.lid_base_mode != 'fixed':
            from aragog.rheology import compute_arrhenius_enthalpy

            self._lid_H = float(
                compute_arrhenius_enthalpy(
                    pressure=P,
                    g_homologous=rheo.g_homologous,
                    t_sol_0=rheo.t_sol_0,
                    dt_sol_dp=rheo.dt_sol_dp,
                    activation_energy=rheo.activation_energy,
                    activation_volume=rheo.activation_volume,
                    activation_volume_decay_pressure=rheo.activation_volume_decay_pressure,
                )
            )
        self._lid_hv = self._lid_enthalpy_table()
        if self._lid_mush:
            self._lid_Phi, self._lid_Phi_table = self._lid_floor_integral()
            S_melt = self._lid_S_sol + _lid.LID_MELT_BACK_FRACTION * (
                self._lid_S_liq - self._lid_S_sol
            )
            self._lid_dh_melt = float(self._lid_W(S_melt)) / self._lid_rho
            self._lid_S_sol_stag = np.ravel(eos.solidus_entropy(self._P_stag_flat))
            self._lid_k_crust = self._lid_k * float(self.parameters.energy.conduction)
            if bc.lid_base_supply:
                self._lid_supply, self._lid_budget = _supply.build_supply(
                    self, bc.lid_crystal_retention
                )
        r_stag = np.asarray(self.evaluator.mesh.staggered.radii).ravel()
        self._lid_z_stag = (float(r[-1]) - r_stag)[::-1]  # depths [m], top cell first
        self._lid_active = True

    @property
    def surface_temperature_bc(self) -> tuple[float, float, float] | None:
        """Surface entropy [J/kg/K], surface temperature [K] and face half cell [m] of BC 5,
        the ``S_surf``, ``outer_bc_value`` and ``surf_dr_half`` of a JAX ``BoundaryParams``;
        None for the other outer modes. A changed ``outer_boundary_value`` is inverted first,
        and an invalid one raises ``ValueError``."""
        self._refresh_surface_temperature()
        return self.state._surface_temperature_bc

    def cmb_shell_surface_temperature(self) -> float:
        """Surface temperature [K] of the shell contrast of the core_module CMB law: the BC 5
        surface temperature, else the ``surface_temperature`` setting, else NaN (the top cell
        stands in). A setting changed between calls is checked here."""
        if self._outer_bc_kind == 5:
            self._refresh_surface_temperature()
            return float(self.state._surface_temperature_bc[1])
        value = self.evaluator.boundary_conditions._settings.surface_temperature
        check_surface_temperature(value)
        return math.nan if value is None else float(value)

    def _lid_held_surface(self) -> float | None:
        """Surface temperature [K] at which the lid is held through a call, or None."""
        bc = self.evaluator.boundary_conditions._settings
        return held_lid_surface(self._outer_bc_kind, self._lid_mush, bc.surface_temperature)

    def _lid_surface_range(self) -> tuple:
        """Reference surface temperature [K] of the atmosphere flux, and the largest cooling and
        warming from it in a call [1] or None."""
        bc = self.evaluator.boundary_conditions._settings
        return self._lid_held_surface(), bc.open_surface_range

    def _lid_open_part(self) -> tuple | None:
        """The open-part fields ``(L, F', G, G_l)`` as floats [W/m^2, W/m^2/K x 3], or None
        when they are unset (the open part then carries ``(1 - w)`` times the flux value)."""
        values = open_part_of(self.evaluator.boundary_conditions._settings)
        if values[0] is None:
            return None
        check_atmosphere_reference(values[1], self._lid_held_surface())
        return tuple(float(v) for v in values)

    def _set_lid_open_reference(self, y: npt.ArrayLike) -> None:
        """Record the initial melt temperature [K] at the surface for diagnostics."""
        S = self._stag_entropy(np.asarray(y, dtype=float))
        self.state.update(S, float(self.parameters.solver.start_time))
        ph = self.state.phase_staggered
        T_f = float(np.asarray(ph.temperature()).ravel()[-1])
        phi_f = float(np.asarray(ph.melt_fraction()).ravel()[-1])
        T_b = self._lid_base_state(T_f, phi_f, float(S[-1]))['T_b']
        T_node = float(np.asarray(self.state.phase_basic.temperature()).ravel()[-1])
        self._lid_T_m0 = max(T_node, T_b)

    def _refresh_surface_temperature(self) -> None:
        """Invert the BC 5 surface entropy at setup and after a change of
        ``outer_boundary_value``; ValueError unless it is a positive finite real [K]."""
        if self._outer_bc_kind != 5:
            return
        value = self.evaluator.boundary_conditions._settings.outer_boundary_value
        t_surf = math.nan
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            with contextlib.suppress(OverflowError):
                t_surf = float(value)
        if not (math.isfinite(t_surf) and t_surf > 0.0):
            raise ValueError(
                'outer_boundary_value must be a positive finite surface temperature [K] '
                f'with outer_boundary_condition = 5, got {value!r}'
            )
        current = self.state._surface_temperature_bc
        if current is None or t_surf != current[1]:
            s_surf, half_cell = self._invert_surface_temperature(t_surf)
            self.state.set_surface_temperature(s_surf, t_surf, half_cell)

    def _check_surface_temperature_settings(self) -> None:
        """Refuse the settings that have no meaning with BC 5: the UTBL correction, the
        gradient core, conduction off, and any eddy flux through the surface face (a mixing
        length that is not 0 at the surface node, or an eddy_diffusivity_thermal that is
        negative or not finite). Inner BC 1 with core_bc energy_balance or gradient refuses
        the profile that gives the length 0 at the surface node, so BC 5 refuses that pair."""
        bc = self.evaluator.boundary_conditions._settings
        if int(bc.inner_boundary_condition) == 1 and self._core_bc in (
            'energy_balance',
            'gradient',
        ):
            raise ValueError(
                'outer_boundary_condition = 5 cannot run with inner_boundary_condition = 1 and '
                f"core_bc = '{self._core_bc}': BC 5 needs the mixing length 0 at the surface node "
                "(mixing_length_profile = 'nearest_boundary'), and this core_bc refuses that "
                'profile, which gives the mixing length 0 at the CMB face; use another core_bc'
            )
        if bc.param_utbl:
            raise ValueError('param_utbl is a grey-body correction; set it false with BC 5')
        if self._core_bc == 'gradient':
            raise ValueError(
                "outer_boundary_condition = 5 is not available on core_bc = 'gradient'"
            )
        if not self.parameters.energy.conduction:
            raise ValueError('outer_boundary_condition = 5 needs energy.conduction = true')
        surface_length = float(np.ravel(self.state._mixing_length)[-1])
        if surface_length != 0.0:
            raise ValueError(
                'outer_boundary_condition = 5 needs the mixing length 0 at the surface node '
                "(mixing_length_profile = 'nearest_boundary'); mixing_length_profile = "
                f"'{self.parameters.mesh.mixing_length_profile}' gives {surface_length:.6g} m"
            )
        eddy = float(self.state._eddy_diff_thermal)
        if not (math.isfinite(eddy) and eddy >= 0.0):
            raise ValueError(
                'outer_boundary_condition = 5 needs a finite eddy_diffusivity_thermal >= 0 '
                f'(another value puts an eddy flux on the surface face), got {eddy!r}'
            )

    def _invert_surface_temperature(self, t_surf: float) -> tuple[float, float]:
        """Surface entropy [J/kg/K] where ``T(P_s, S) = t_surf`` at the surface pressure, and
        the face distance ``delta_mesh[-1] / dxidr[-1] / 2`` [m], for BC 5.

        Raises
        ------
        ValueError
            For a surface temperature outside the range of the phase evaluator.
        """
        p_surf = float(self._P_basic_flat[-1])
        if self.entropy_eos is None:
            pm = self.parameters.phase_mixed
            s_surf = pm.const_S_ref + pm.const_Cp * np.log(t_surf / pm.const_T_ref)
        else:
            s_surf = self._surface_entropy_on_evaluator(p_surf, t_surf)
        mesh = self.evaluator.mesh
        half_cell = float(np.ravel(mesh.basic.delta_mesh)[-1] / np.ravel(mesh.dxidr)[-1]) / 2.0
        return float(s_surf), half_cell

    def _surface_entropy_on_evaluator(self, p_surf: float, t_surf: float) -> float:
        """Entropy [J/kg/K] where the basic-node phase evaluator, with its property smoothing,
        gives ``t_surf`` at ``p_surf``: a Brent search over the table entropy range. The
        evaluator gets its profile back."""
        eos, pb = self.entropy_eos, self.state.phase_basic
        saved = pb.entropy  # np.array([]) before the first update; set_entropy rebinds it
        width = pb._matprop_smooth_width

        def miss(s):
            pb.set_entropy(np.full_like(self._P_basic_flat, s))
            pb.update()
            return float(np.ravel(pb.temperature())[-1]) - t_surf

        try:
            lo, hi = miss(eos.S_min), miss(eos.S_max)
            if not lo <= 0.0 <= hi:
                raise ValueError(
                    f'outer_boundary_value = {t_surf} K lies outside the range of the phase '
                    f'evaluator at the surface pressure {p_surf:.6g} Pa, {t_surf + lo:.6g} to '
                    f'{t_surf + hi:.6g} K (matprop_smooth_width = {width})'
                )
            s_surf = brentq(
                miss, eos.S_min, eos.S_max, xtol=1e-12, rtol=4 * np.finfo(float).eps
            )
            if not abs(miss(s_surf)) <= 1e-9 * t_surf:
                raise ValueError(
                    f'the phase evaluator has no entropy for outer_boundary_value = {t_surf} K '
                    f'at the surface pressure {p_surf:.6g} Pa: the temperature jumps there '
                    f'(matprop_smooth_width = {width})'
                )
        finally:
            pb.set_entropy(saved)
            if saved.size == self._P_basic_flat.size:
                pb.update()
        return s_surf

    def reset(self) -> None:
        """Reset for a new integration (PROTEUS coupling loop).

        Re-reads the EOS mesh file if eos_method=2, then rebuilds
        the mesh, BCs, and entropy state. Matches Solver.reset().
        """
        logger.info('Resetting EntropySolver')
        # Pressure, entropy and cell masses of the old mesh give the compression enthalpy; its
        # mass coordinates carry the entropy onto the new mesh.
        P_old, S_old, mass_old = self._snapshot_for_compression()
        try:
            self._xi_pre_resolve = self.staggered_mass_coordinates.copy()
        except (AttributeError, TypeError):
            self._xi_pre_resolve = None
        surface = self._lid_surface_state()
        if self.parameters.mesh.eos_method == 2 and self.parameters.mesh.eos_file:
            read_structure_file(self.parameters.mesh)
            _validate_eos_radius_range(self.parameters.mesh)
        self._initialize_internals()
        self._move_lid()
        self._last_compression_J = self._compute_compression_work(P_old, S_old, mass_old)
        self._report_lid_move(surface)

    def _snapshot_for_compression(self):
        """Capture (P_stag, carried entropy, cell mass) before a re-solve.

        Returns ``(None, None, None)`` when any piece is unavailable (the
        first reset before any solve, no EOS, or no solution yet), which
        signals a zero compression term.
        """
        if self.entropy_eos is None:
            return None, None, None
        P_old = getattr(self, '_P_stag_flat', None)
        sol = getattr(self, '_solution', None)
        if P_old is None or sol is None or getattr(sol, 'y', None) is None:
            return None, None, None
        if np.size(sol.y) == 0:
            return None, None, None
        try:
            S_block = self.entropy_staggered
            S_old = (S_block[:, -1] if S_block.ndim > 1 else S_block).ravel()
            mesh = self.evaluator.mesh
            mass_old = (
                np.asarray(mesh.staggered_effective_density).ravel()
                * np.asarray(self._volume_flat).ravel()
            )
        except (AttributeError, TypeError, IndexError):
            return None, None, None
        return (
            np.asarray(P_old, dtype=float).ravel().copy(),
            np.asarray(S_old, dtype=float).copy(),
            np.asarray(mass_old, dtype=float).copy(),
        )

    def _compute_compression_work(self, P_old, S_old, mass_old) -> float:
        """Adiabatic compression enthalpy change across a mesh re-solve [J].

        ``Sum mass (h(P_new, S) - h(P_old, S))`` at the carried entropy and
        the cell masses of the old mesh, cell index by cell index, using the
        EOS specific-enthalpy table. Returns 0.0 when the snapshot is
        unavailable or the mesh resolution changed (the cell count differs, so
        a per-cell pressure delta is undefined).
        """
        if P_old is None or S_old is None or mass_old is None:
            return 0.0
        P_new = np.asarray(self._P_stag_flat, dtype=float).ravel()
        if not (P_new.shape == P_old.shape == S_old.shape == mass_old.shape):
            return 0.0
        h_old = np.asarray(self.entropy_eos.specific_enthalpy(P_old, S_old)).ravel()
        h_new = np.asarray(self.entropy_eos.specific_enthalpy(P_new, S_old)).ravel()
        return float(np.sum(mass_old * (h_new - h_old)))

    @property
    def staggered_mass_coordinates(self) -> npt.NDArray:
        """Lagrangian mass coordinate at each staggered node.

        Labels each mass parcel independently of physical radius, which
        shifts when the structure re-solves. Used to carry the entropy
        field across a re-solve by parcel rather than by node index.
        """
        return np.asarray(self.evaluator.mesh.staggered.mass_radii).ravel()

    def _remap_entropy_to_current_mesh(self, S_arr: npt.NDArray) -> npt.NDArray:
        """Carry an entropy field onto the current mesh by mass parcel.

        When a structure re-solve changed the mesh, ``reset()`` cached the
        pre-resolve staggered mass coordinates. Interpolate the incoming
        entropy from those onto the current mesh at equal cumulative mantle
        mass fraction ``f`` so each mass parcel keeps its entropy, mirroring
        SPIDER's fixed-mass-grid state. The mapping uses ``f``, not the raw
        length coordinate ``xi``: because ``xi**3`` is affine in enclosed mass
        while ``xi`` is not, equal ``xi`` is not equal enclosed mass once the
        core radius, surface radius, or density profile shift across the
        re-solve, and a raw-``xi`` interpolation mis-places parcels and injects
        a spurious energy jump that grows with the entropy gradient. The cached
        grid is consumed (one-shot) so a later isentropic IC set is unaffected.
        Falls back to the input unchanged when no re-solve grid is cached, the
        node count changed, or the mass grid is unchanged.

        Parameters
        ----------
        S_arr : npt.NDArray
            Staggered specific entropy on the pre-resolve mesh [J/kg/K].

        Returns
        -------
        npt.NDArray
            Entropy carried onto the current mass coordinates, same shape as
            ``S_arr``; the input array unchanged when no remap applies.
        """
        xi_old = getattr(self, '_xi_pre_resolve', None)
        self._xi_pre_resolve = None
        if xi_old is None:
            return S_arr
        try:
            xi_new = self.staggered_mass_coordinates
        except (AttributeError, TypeError):
            return S_arr
        xi_old = np.asarray(xi_old, dtype=float).ravel()
        xi_new = np.asarray(xi_new, dtype=float).ravel()
        if xi_old.shape != S_arr.shape or xi_new.shape != S_arr.shape:
            # A cached pre-resolve grid whose length does not match the entropy
            # array is a coupling inconsistency, not a normal no-remap case.
            # Carry the field through unchanged, but flag it so the anomaly is
            # visible rather than silently masked.
            logger.warning(
                'Entropy remap skipped: shape mismatch between cached grid %s, '
                'current grid %s and entropy array %s; carrying entropy through '
                'unchanged.',
                xi_old.shape,
                xi_new.shape,
                S_arr.shape,
            )
            return S_arr
        if np.allclose(xi_new, xi_old, rtol=1e-12, atol=0.0):
            return S_arr
        # Interpolate on the normalised mass coordinate, not raw mass-radius,
        # so each parcel keeps its entropy when the mesh deforms.
        f_old = _mantle_mass_fraction(xi_old)
        f_new = _mantle_mass_fraction(xi_new)
        if f_old[0] == f_old[-1] or f_new[0] == f_new[-1]:
            # Degenerate mass span (coincident nodes) on the cached or current
            # grid: there is no parcel coordinate to map onto, so interpolating
            # would collapse the field to a single value. Fail safe by carrying
            # the entropy through unchanged.
            logger.warning(
                'Entropy remap skipped: degenerate mass span (coincident nodes) '
                'on the cached or current grid; carrying entropy through '
                'unchanged.'
            )
            return S_arr
        # np.interp requires ascending x; the mass coordinate is monotone in xi.
        if f_old[0] > f_old[-1]:
            return np.interp(f_new[::-1], f_old[::-1], S_arr[::-1])[::-1]
        return np.interp(f_new, f_old, S_arr)

    def set_initial_entropy(self, S_init: npt.NDArray | float) -> None:
        """Set the initial entropy profile and (if used) initial T_core.

        Parameters
        ----------
        S_init : array or float
            Entropy at staggered nodes [J/kg/K]. If scalar, sets uniform
            (isentropic) profile.

        Notes
        -----
        State vector length depends on the active core BC mode:
        ``quasi_steady`` uses length N; ``energy_balance`` and
        ``bower2018`` use length N+1 (entropy block plus one extra
        state variable: ``dSdr_cmb`` or ``T_core`` respectively);
        ``gradient`` uses length N+2; ``core_module`` uses length N+2
        (``dSdr_cmb`` and ``T_core``) plus the shell temperatures of a
        stratified core. For the bower2018 mode the
        initial ``T_core`` is taken from the bottom-cell mantle
        temperature derived from ``S_init`` via the EOS unless
        ``set_initial_core_temperature`` has been called first.
        """
        if _lid_slots(self):
            self._check_carried_lid()
        # Prefer the cached _n_stag from _initialize_internals; fall
        # back to the mesh accessor for legacy callers that bypass it.
        if hasattr(self, '_n_stag') and self._n_stag is not None:
            n_stag = self._n_stag
        else:
            n_stag = self.evaluator.mesh.staggered.radii.shape[0]
            self._n_stag = n_stag

        if np.isscalar(S_init):
            S_arr = np.full(n_stag, float(S_init))
        else:
            S_arr = np.asarray(S_init, dtype=float)
            if len(S_arr) != n_stag:
                raise ValueError(f'S_init length {len(S_arr)} != mesh staggered nodes {n_stag}')

        # Carry the entropy onto the current mesh by mass parcel when a
        # structure re-solve changed the mass grid (no-op otherwise, and
        # always consumes the cached pre-resolve grid).
        xi_cached = getattr(self, '_xi_pre_resolve', None)
        S_arr = self._remap_entropy_to_current_mesh(S_arr)
        # the lid start can refuse the state, so it runs before the state changes, and a refusal
        # puts back the one-shot remap grid for the next start
        try:
            lid_start = self._initial_lid(float(S_arr[-1]), S_arr) if _lid_slots(self) else None
        except ValueError:
            self._xi_pre_resolve = xi_cached
            raise

        # Prefer the cached _core_bc from _initialize_internals.
        if hasattr(self, '_core_bc') and self._core_bc is not None:
            core_bc = self._core_bc
        else:
            core_bc = getattr(self.parameters.boundary_conditions, 'core_bc', 'quasi_steady')
            self._core_bc = core_bc
        logger.debug('set_initial_entropy: core_bc=%r, n_stag=%d', core_bc, n_stag)

        if core_bc == 'energy_balance':
            # State [S_0, ..., S_{N-1}, dSdr_cmb]: the CMB gradient evolves by the bc.c:76-131 closure.
            # A cold start takes the one-sided difference of the bottom cells; a hot start keeps
            # the previous solution's gradient across PROTEUS coupling resets.
            dSdr_cmb_init = self._resolve_dSdr_cmb_init(S_arr, n_stag)
            self._S0 = np.empty(n_stag + 1)
            self._S0[:n_stag] = S_arr
            self._S0[n_stag] = float(dSdr_cmb_init)
            logger.info(
                'Initial state (energy_balance): S_min=%.0f, S_max=%.0f, dSdr_cmb_init=%.3e',
                S_arr.min(),
                S_arr.max(),
                dSdr_cmb_init,
            )
        elif core_bc in ('bower2018', 'core_module'):
            # Core temperature as an ODE state: bower2018 [S, T_core] (parity testing only),
            # core_module [S, dSdr_cmb, T_core] with T_core the core budget's state. The CMB
            # flux law takes T_core (the top shell cell with a shell) against the bottom cell.
            slots = EXTRA_STATE_SLOTS[core_bc]
            n_extra = len(slots)
            T_core_slot = n_stag + slots.index('T_core')
            T_core_init = getattr(self, '_T_core_init', None)
            t_core_override = T_core_init is not None
            if T_core_init is None:
                T_core_init = self.get_current_core_temperature()

            dSdr_cmb_init = None
            if 'dSdr_cmb' in slots:
                dSdr_cmb_init = self._resolve_dSdr_cmb_init(S_arr, n_stag)

            T_bottom_eos = None
            if (
                T_core_init is None or core_bc == 'core_module'
            ) and self.entropy_eos is not None:
                # core_module: the bottom cell at the CMB pressure, the mantle side of the
                # contrast of the flux law, so the default start without a shell has no flux.
                P_bot, S_bot = float(self._P_stag_flat[0]), float(S_arr[0])
                if core_bc == 'core_module':
                    P_bot = float(getattr(self, '_P_basic_flat', self._P_stag_flat)[0])
                T_bottom_eos = float(
                    np.asarray(
                        self.entropy_eos.temperature(np.array([P_bot]), np.array([S_bot]))
                    ).item()
                )

            if T_core_init is None:
                if T_bottom_eos is not None:
                    T_core_init = T_bottom_eos
                else:
                    raise ValueError(
                        f"Cannot initialize core temperature for core_bc='{core_bc}': "
                        'entropy EOS is not available and no initial core temperature was provided.'
                    )
            if (
                core_bc == 'core_module'
                and t_core_override
                and not getattr(self, '_t_core_offset_warned', False)
                and T_bottom_eos is not None
                and abs(T_core_init - T_bottom_eos) > 0.2 * max(T_bottom_eos, 1.0)
            ):
                # Once, for a supplied start: a hot start continues the run's own contrast.
                # Under a stiff base the flux relaxes a large offset only slowly.
                self._t_core_offset_warned = True
                logger.warning(
                    'core_module: initial T_core=%.0f K differs from the '
                    'mantle temperature at the CMB %.0f K by more than 20%%; '
                    'the CMB flux relaxes the offset at the rate the basal '
                    'boundary layer allows, which shifts inner-core nucleation timing.',
                    T_core_init,
                    T_bottom_eos,
                )
            shell = self._core_shell() if core_bc == 'core_module' else None
            self._S0 = np.empty(n_stag + n_extra + (0 if shell is None else shell.n_cells))
            self._S0[:n_stag] = S_arr
            self._S0[T_core_slot] = T_core_init
            if 'dSdr_cmb' in slots:
                self._S0[n_stag + slots.index('dSdr_cmb')] = float(dSdr_cmb_init)
            if shell is not None:
                self._S0[n_stag + n_extra :] = self._initial_shell(
                    shell, T_core_init, t_core_override
                )
            logger.info(
                'Initial state (%s): S_min=%.0f, S_max=%.0f, T_core_init=%.0f K',
                core_bc,
                S_arr.min(),
                S_arr.max(),
                T_core_init,
            )
        elif core_bc == 'gradient':
            # Gradient-based formulation mirroring SPIDER's dS/dxi state.
            # State = [dS/dr at N+1 basic nodes, S_surf], length N+2.
            # S at staggered nodes is reconstructed by cumulative sum
            # at each RHS evaluation, providing the global smoothing
            # that prevents BDF overshoot at the solidus.
            mesh = self.evaluator.mesh
            dSdr_init = mesh.d_dr_at_basic_nodes(S_arr).ravel()
            n_basic = len(dSdr_init)
            S_surf = float(S_arr[-1])
            self._S0 = np.empty(n_basic + 1)
            self._S0[:n_basic] = dSdr_init
            self._S0[n_basic] = S_surf
            # Verify roundtrip
            S_check, _ = self._reconstruct_entropy(dSdr_init, S_surf)
            roundtrip_err = float(np.max(np.abs(S_check - S_arr)))
            logger.info(
                'Initial state (gradient): dSdr range [%.3e, %.3e] J/kg/K/m, '
                'S_surf=%.1f, roundtrip err=%.2e J/kg/K',
                dSdr_init.min(),
                dSdr_init.max(),
                S_surf,
                roundtrip_err,
            )
        else:
            # quasi_steady BC: state = [S_0, ..., S_{N-1}]
            self._S0 = S_arr
            logger.info(
                'Initial entropy (quasi_steady BC): S_min=%.0f, S_max=%.0f J/kg/K',
                S_arr.min(),
                S_arr.max(),
            )
        if lid_start is not None:
            self._S0 = np.concatenate([self._S0, lid_start])

    @property
    def _n_lid(self) -> int:
        """Number of lid states at the end of the state vector: 2 with the lid on, else 0."""
        return _lid_slots(self)

    def set_initial_lid(
        self,
        delta: float | None,
        E_lid: float | None = None,
        handover_time: float = float('nan'),
        *,
        cover: float | None = None,
        cell: tuple[float, float] | None = None,
        remnant: float = 0.0,
    ) -> None:
        """Set the initial lid thickness [m] and energy [J/m^2] (a resume).

        It holds in either order with ``set_initial_entropy``, apart from the phantom start of a
        new solver, which with ``lid_mush_base`` needs the top cell the floor gap above the
        solidus (:meth:`_lid_start`): a resume calls it first. A live lid set after
        ``set_initial_entropy`` is written into that start and checked when the solve starts; the
        solve refuses one that is not finite or whose heat the top cell cannot hold, and leaves
        the state as it was. With the lid enabled, a call to ``solve()`` that raises restores the
        supplied lid. A call that returns consumes it, even if the integration reports a failure.
        With ``lid_mush_base`` a lid above the growth stop (0.8 of the top cell) gives its lowest
        part to the rest of the cell at the call start (:meth:`_lid_fit_start`); without it a lid
        above the growth stop is refused. The values belong to the structure in use; a later
        ``reset`` moves them to the new one (:meth:`_lid_from_cell`). ``None``
        clears the stored value: a later start then takes the lid of the previous solution, or
        the phantom lid (``lid_delta_lo``, linear profile). ``(0, 0)`` is a lid handed over to
        the mesh, which does not grow again; ``handover_time`` [yr] is then the
        ``lid_handover_time`` of the output, NaN if not known. A live lid has no hand-over time
        and clears the stored one. A 0-d real value (a scalar read from a NetCDF file) counts as
        a number. The dimensionless cover in [0, 1] selects the stable branch of the
        surface balance at a restart. Without it a live lid counts as closed. A handed-over lid
        takes zero cover, a cleared one leaves that of the start state. ``cell`` is the density
        [kg/m^3] and the surface area [m^2] of the top cell that a stored lid belongs to. On a
        present top cell that differs by more than round-off (1e-9) the lid keeps its total mass
        and heat, as in a ``reset``; before ``initialize`` the cell waits for the setup.
        ``remnant`` is the ``lid_remnant_heat`` [J/m^2] of the call that gave the lid: a cold
        remnant at the start then goes on with its cover, and with 0 it is a lid that is lost now
        (``RemnantLedger``), unless a closed lid holds its heat.

        Raises
        ------
        ValueError
            For a time that is neither NaN nor finite and >= 0, a time with a live or cleared
            lid, an invalid cover, a ``cell`` that is not finite and above 0, a ``remnant`` that
            is not finite and >= 0, or a lid other than ``(0, 0)`` that is not finite with
            ``delta`` of at least half of ``LID_DELTA_FLOOR``: the error test of a call can
            leave a lid at the floor below it (:meth:`_lid_lo_bound`).
        """
        time_yr, delta_m, E = (_real_or_none(v) for v in (handover_time, delta, E_lid))
        weight = float(bool(delta_m)) if cover is None else _real_or_none(cover)
        if weight is None or not 0.0 <= weight <= 1.0 or (not delta_m and weight):
            raise ValueError(f'Invalid initial lid cover {cover!r}')
        held = _real_or_none(remnant)
        if held is None or not 0.0 <= held < math.inf:
            raise ValueError(f'set_initial_lid needs a remnant heat >= 0, got {remnant!r}')
        cell = None if cell is None else _top_cell(cell)
        known = time_yr is not None and not math.isnan(time_yr)
        if time_yr is None or (known and not 0.0 <= time_yr < math.inf):
            raise ValueError(
                f'set_initial_lid needs a hand-over time that is NaN or finite and >= 0, '
                f'got {handover_time!r}'
            )
        if delta is None and not known:
            self._lid_init = None  # the lid in the start state stays, with its cover
            return
        if delta is None:
            raise ValueError(
                'set_initial_lid takes a hand-over time only for a handed-over lid'
            )
        if delta_m is None or E is None:
            raise ValueError(f'set_initial_lid needs numbers, got {delta!r}, {E_lid!r}')
        floor = 0.5 * _lid.LID_DELTA_FLOOR
        if delta_m == 0.0 and E == 0.0:  # a lid handed over to the mesh
            self._lid_init = (0.0, 0.0)
        elif not floor <= delta_m < math.inf or not math.isfinite(E):
            raise ValueError(
                f'set_initial_lid needs a finite delta > 0, at least {floor:g} m, '
                f'and a finite E_lid, got {delta}, {E_lid}'
            )
        elif known:
            raise ValueError(
                'set_initial_lid takes a hand-over time only for a handed-over lid'
            )
        else:
            self._lid_init = (delta_m, E)
            if not self._n_lid:  # the setup moves the lid from its cell to the new one
                self._lid_cell = cell
            elif cell is not None and not np.allclose(
                cell, (self._lid_rho, self._lid_area), rtol=1e-9, atol=0.0
            ):
                self._lid_init = tuple(map(float, self._lid_from_cell((delta_m, E), *cell)))
                logger.info(
                    'sub-grid lid: the lid of %.9g m has %.9g m in the present top cell',
                    delta_m,
                    self._lid_init[0],
                )
        self._lid_start_cover, self._lid_start_remnant = weight, held
        self._lid_handover_time = self._lid_start_handover_time = time_yr
        s0 = getattr(self, '_S0', None)
        if self._n_lid and s0 is not None and s0.size == self._n_core_state() + 2:
            s0[-2:] = self._lid_init

    def _previous_lid(self) -> npt.NDArray | None:
        """Lid states at the end of the previous solution on the present top cell, None without
        one of this layout."""
        prev = getattr(self, '_solution', None)
        y = None if prev is None else getattr(prev, 'y', None)
        if y is None or np.ndim(y) != 2 or np.shape(y)[0] != self._n_core_state() + 2:
            return None
        lid, cell = np.asarray(y)[-2:, -1].copy(), getattr(prev, 'lid_cell', None)
        return lid if cell is None else self._lid_from_cell(lid, *cell)

    def _move_lid(self) -> None:
        """Take the lid from the top cell of the last structure (``_lid_cell``, its density and
        surface area) to the present one, after the setup of the structure has passed: a set lid
        and the start state now, the lid of the previous solution when it is read, for which the
        solution keeps the old cell. A solution without ``lid_cell`` is one on the present cell."""
        cell = getattr(self, '_lid_cell', None)
        self._lid_cell = (self._lid_rho, self._lid_area) if _lid_slots(self) else None
        if cell is None or self._lid_cell is None:
            return
        if getattr(self, '_lid_init', None) is not None:
            self._lid_init = tuple(self._lid_from_cell(self._lid_init, *cell))
        s0 = getattr(self, '_S0', None)
        if s0 is not None and s0.size == self._n_core_state() + 2:
            self._S0 = np.r_[s0[:-2], self._lid_from_cell(s0[-2:], *cell)]
        prev = getattr(self, '_solution', None)
        if prev is not None and getattr(prev, 'lid_cell', None) is None:
            prev.lid_cell = cell

    def _lid_from_cell(self, lid: npt.ArrayLike, rho: float, area: float) -> npt.NDArray:
        """The lid ``(delta, E)`` [m, J/m^2] of a top cell with the density ``rho`` [kg/m^3] and
        the surface ``area`` [m^2], on the present top cell after a structure update.

        The lid keeps its mass and its heat, so its mean temperature stays:
        ``delta' = delta rho area / (rho' area')`` and ``E' = E area / area'``. A denser cell
        does not take it below the melt-back stop ``lid_delta_lo``.
        """
        delta, E = lid
        wider = area / self._lid_area
        kept = delta * (rho / self._lid_rho) * wider
        return np.array([max(kept, min(delta, self._lid_delta_lo)), E * wider])

    def _lid_surface_state(self) -> npt.NDArray | None:
        """Pressure of the top cell [Pa], surface temperature [K] and surface flux [W/m^2] on the
        present structure, None without a live lid and NaN where the next call refuses the state.
        The state is the end of the previous solution, or the start state without one or after a
        failed call, with a set lid before both; an entropy set after a solution is not read. The
        held branch, the cached mesh of the entropy move and the reference of the open part stay."""
        if not _lid_slots(self):
            return None
        prev, lid = getattr(self, '_solution', None), getattr(self, '_lid_init', None)
        y, cover = getattr(self, '_S0', None), getattr(self, '_lid_start_cover', 0.0)
        saved = remnant = getattr(self, '_lid_start_remnant', 0.0)
        t = self.parameters.solver.start_time
        if prev is not None and prev.status >= 0:
            t, y = prev.t[-1], np.asarray(prev.y)[:, -1]
            if lid is None:
                lid, cover = self._previous_lid(), getattr(prev, 'lid_cover', 1.0)
                remnant = getattr(prev, 'lid_remnant_heat', 0.0)
        if y is None or y.size != self._n_core_state() + 2:
            return None
        lid = y[-2:] if lid is None else lid
        if not lid[0]:
            return None
        held = self._lid_side, self._lid_seed, getattr(self, '_lid_last', None)
        cached = self._xi_pre_resolve, getattr(self, '_lid_T_m0', None)
        self._lid_side, self._lid_seed, self._lid_start_remnant = 0, cover, remnant
        try:
            y, n = np.r_[y[:-2], lid], self._n_stag
            y[:n] = self._remap_entropy_to_current_mesh(y[:n])
            self._check_lid_start(float(y[n - 1]), y[-2:])
            y = self._lid_fit_start(t, y)
            self._dSdt_single(t, y)
            last = self._lid_last
            if last.surface is not None and not last.surface.margin > 0.0:
                raise _balance.LidFluxError('No stable lid cover at the start of the call')
            _balance.check_flux(last, self._outer_bc_value)
            outside = _balance.check_heat(last, self._lid_hv)
            RemnantLedger(self).add(np.array([t]), y[:, None], np.array([outside]), [cover])
        except (ValueError, RuntimeError) as error:  # the next call refuses this start
            logger.warning(
                'sub-grid lid: no surface at a top cell pressure of %.6g Pa: %s',
                self._P_stag_flat[-1],
                error,
            )
            return np.full(3, np.nan)
        finally:
            self._lid_side, self._lid_seed, self._lid_last = held
            self._xi_pre_resolve, self._lid_T_m0 = cached
            self._lid_start_remnant = saved
        return np.array([self._P_stag_flat[-1], last.surf.T_s, last.rates.F_top])

    def _report_lid_move(self, before: npt.NDArray | None) -> None:
        """Log what a structure update changes at the surface at an equal atmosphere.

        The lid keeps its mass and heat, but the solidus moves with the pressure of the top cell.
        A change above 1 percent of the pressure or the flux, above 1 K or not finite is a warning.
        ``lid_structure_change`` holds the relative changes of the pressure and the flux [-], 0
        without a live lid and NaN where one of the structures has no surface for it.

        Parameters
        ----------
        before : ndarray or None
            :meth:`_lid_surface_state` on the old structure.
        """
        self.lid_structure_change = (0.0, 0.0)
        after = None if before is None else self._lid_surface_state()
        if after is None or np.array_equal(after, before):
            return
        if np.isnan(before[0] + after[0]):
            self.lid_structure_change = (float('nan'), float('nan'))
            return
        (P_old, T_old, F_old), (P_new, T_new, F_new) = before, after
        with np.errstate(divide='ignore', invalid='ignore'):
            pressure = (P_new - P_old) / P_old
            flux = (F_new - F_old) / abs(F_old)
        self.lid_structure_change = float(pressure), float(flux)
        warmer = T_new - T_old
        small = abs(pressure) <= 0.01 and abs(flux) <= 0.01 and abs(warmer) <= 1.0
        logger.log(
            logging.INFO if small else logging.WARNING,
            'sub-grid lid: the new structure changes the pressure of the top cell by %+.3g '
            'percent, the surface temperature by %+.3g K and the surface flux by %+.3g percent',
            100.0 * pressure,
            warmer,
            100.0 * flux,
        )

    def _check_carried_lid(self) -> None:
        """Without ``lid_mush_base``, refuse a lid of the previous solution above the growth stop
        of the top cell, before a new start changes any state; with it, the solve fits such a
        lid to the cell (:meth:`_lid_fit_start`)."""
        lid = None if getattr(self, '_lid_init', None) is not None else self._previous_lid()
        cap = _lid.LID_CAP_FRAC * self._lid_h_top
        if lid is not None and not self._lid_mush and lid[0] > cap * (1.0 + _LID_CAP_SLACK):
            raise ValueError(
                f'the lid of the previous solution ({lid[0]:.6g} m) lies above the growth stop of '
                f'the top cell ({cap:.6g} m); use a thicker top cell, or call set_initial_lid '
                'with a start and then set_initial_entropy'
            )

    def _initial_lid(self, S_top: float, S_cells: npt.NDArray | None = None) -> npt.NDArray:
        """Lid start: the set values, else the previous solution's, else the phantom lid. A
        start with a live lid has no hand-over time. A carried lid without a known cover counts
        as closed, the phantom lid as open."""
        start = self._lid_start(S_top, S_cells)
        if getattr(self, '_lid_init', None) is None:
            carried = start[0] and self._previous_lid() is not None
            prev = self._solution if carried else None
            self._lid_start_cover = getattr(prev, 'lid_cover', float(bool(carried)))
            self._lid_start_remnant = getattr(prev, 'lid_remnant_heat', 0.0)
        if start[0] != 0.0:
            self._lid_handover_time = float('nan')
        self._lid_start_handover_time = getattr(self, '_lid_handover_time', float('nan'))
        return start

    def _lid_start(self, S_top: float, S_cells: npt.NDArray | None = None) -> npt.NDArray:
        """The start of :meth:`_initial_lid`.

        Raises
        ------
        ValueError
            For a lid or an entropy that is not finite, and without ``lid_mush_base`` for a lid
            above the growth stop (:meth:`_check_lid_start`). With it for the phantom lid over a
            top cell below ``S_sol + LID_FLOOR_GAP``: a new lid does not grow over a solid cell.
        """
        kept = getattr(self, '_lid_init', None) is not None or self._previous_lid() is not None
        start = self._lid_start_values(S_top)
        self._check_lid_start(S_top, start, S_cells)
        if kept or not self._lid_mush:
            return start
        floor = self._lid_S_sol + _lid.LID_FLOOR_GAP
        if not S_top >= floor:
            raise ValueError(
                f'lid_mush_base: the top cell starts at {S_top:.6g} J/kg/K, below the floor '
                f'{floor:.6g} J/kg/K, where a new lid does not grow; start warmer, or give the '
                'crust with set_initial_lid'
            )
        return start

    def _check_lid_start(
        self, S_top: float, start: npt.NDArray, S_cells: npt.NDArray | None = None
    ) -> None:
        """Refuse a live lid ``start`` that is not finite, or over a top cell ``S_top`` or cells
        ``S_cells`` that are not finite; without ``lid_mush_base`` also one above the growth stop
        (``LID_CAP_FRAC``). With it the solve fits the lid (:meth:`_lid_fit_start`)."""
        if start[0] == 0.0:
            return
        cells_ok = S_cells is None or bool(np.all(np.isfinite(S_cells)))
        if not (math.isfinite(S_top) and np.all(np.isfinite(start)) and cells_ok):
            raise ValueError(
                f'the lid start ({float(start[0]):.6g} m, {float(start[1]):.6g} J/m^2) over the '
                f'top cell {float(S_top):.6g} J/kg/K, or a cell entropy, is not finite'
            )
        delta, cap = float(start[0]), _lid.LID_CAP_FRAC * self._lid_h_top
        if not self._lid_mush and delta > cap * (1.0 + _LID_CAP_SLACK):
            raise ValueError(
                f'the lid ({delta:.6g} m) lies above the growth stop of the top cell ({cap:.6g} m); '
                'use a thicker top cell or a thinner lid'
            )

    def _top_node_weights(self) -> npt.NDArray:
        """Weights of the cell entropies in the entropy of the top basic node, or of the top cell
        alone: a limited node stays in the table with its cells, and BC 5 holds it at S_surf."""
        mesh = self.evaluator.mesh
        w = np.asarray(mesh._quantity_transform)[-1]
        if mesh.top_node == 'limited' or self._outer_bc_kind == 5:
            w = np.zeros(w.size)
            w[-1] = 1.0
        return w

    def _prepare_lid_start(self, y: npt.NDArray) -> npt.NDArray:
        """Fit the lid in the top cell and set the cover and open melt reference for a call."""
        self._lid_side = 0
        self._lid_seed = getattr(self, '_lid_start_cover', 0.0)
        start = self._lid_fit_start(self.parameters.solver.start_time, y)
        if self._lid_open_part() is not None:
            self._set_lid_open_reference(start)
        return start

    def check_new_lid_heat(self) -> None:
        """Check the initial heat of a new mush lid on a restored entropy profile.

        Call after the mesh and entropy restore, only for a snapshot without a lid state.

        Raises
        ------
        ValueError
            If the initial profile fails the heat check for an accepted step.
        """
        if not self._lid_mush:
            return
        # The trial uses the same EOS and state workspace but keeps its own lid and start vector.
        trial = copy(self)
        t = self.parameters.solver.start_time
        y = trial._prepare_lid_start(self._S0.copy())
        trial._dSdt_single(t, y)
        ev = trial._lid_last
        try:
            _balance.check_heat(ev, self._lid_hv)
        except _balance.LidFluxError as exc:
            ground = self._lid_held_surface()
            if ground is None:
                ground = ev.surf.T_s
            cell = float(np.asarray(self._lid_props.temperature(self._lid_P, ev.S_f)).item())
            limit = _balance.HEAT_RTOL * abs(ev.E)
            raise ValueError(
                f'Cannot start a new lid at {t:.12g} yr. Ground {ground:.2f} K, '
                f'top cell {cell:.2f} K, solidus {self._lid_T_sol:.2f} K, '
                f'ground minus solidus {ground - self._lid_T_sol:+.2f} K. '
                f'{exc}. Heat limit {limit:.6g} J/m². Start from an earlier row.'
            ) from exc

    def _lid_fit_start(self, t_yr: float, y: npt.NDArray) -> npt.NDArray:
        """The start state ``y`` with the lid of the mush base inside the growth stop.

        A top cell that got thinner since the last call can hold less of the lid. The lid keeps
        its profile down to the growth stop ``d' = LID_CAP_FRAC h_top``, with the heat ``E'`` of
        that part, and the layer below it, also one deeper than the cell, joins the rest of the
        cell: ``(V - A d') W(S') = (V - A d) W(S_f) + A (E - E')``. A lid whose energy no profile
        has is cut at its mean heat, ``E' = E d' / d``. The heat of the cell is exact;
        the base then takes the temperature of the colder rest, which changes the surface flux.

        Raises
        ------
        ValueError
            When the rest of the cell or the top basic node would leave the EOS table.
        """
        cap = _lid.LID_CAP_FRAC * self._lid_h_top
        if not self._lid_mush or y[-2] <= cap * (1.0 + _LID_CAP_SLACK):
            return y
        y = np.array(y, dtype=float)
        if self._lid_open_part() is not None:
            self._set_lid_open_reference(y)
        # only the profile is read: the rates of a lid thicker than its cell have no meaning
        with np.errstate(all='ignore'):
            self._dSdt_single(t_yr, y)
        ev, V, A = self._lid_last, float(self._volume_flat[-1]), self._lid_area
        E = ev.E * cap / ev.delta
        if ev.surf.clipped == 0:
            E = cap * self._lid_hv.profile_heat(
                ev.surf.s, ev.surf.profile_top, ev.T_b, cap / ev.delta
            )
        rest = (V - A * ev.delta) * ev.H_f + A * (ev.E - E)
        y[self._n_stag - 1] = self._lid_S_of_heat(V - A * cap, rest)
        y[-2:] = cap, E
        cells = y[: self._n_stag]  # the surface node is at most the top cell
        S_node = min(float(self._top_node_weights() @ cells), float(cells[-1]))
        if not self.entropy_eos.S_min <= S_node <= self.entropy_eos.S_max:
            raise ValueError(
                f'sub-grid lid: with the lid of {ev.delta:.6g} m in the top cell of '
                f'{self._lid_h_top:.6g} m the entropy of the surface node, {S_node:.6g} J/kg/K, '
                'leaves the EOS table; use a thicker top cell or a thinner lid'
            )
        logger.info(
            'sub-grid lid: the lid of %.6g m is thicker than the growth stop of the top cell; '
            'it starts at %.6g m and its lowest part joins the rest of the cell',
            ev.delta,
            cap,
        )
        return y

    def _lid_start_values(self, S_top: float) -> npt.NDArray:
        """The set, carried or phantom lid start."""
        init = getattr(self, '_lid_init', None)
        if init is not None:
            return np.array(init)
        lid = self._previous_lid()
        if lid is not None:
            return lid
        if getattr(getattr(self, '_solution', None), 'lid_cap_excess', None) is not None:
            logger.warning(
                'sub-grid lid: the lid of the previous solution is not carried to a new node '
                'count, so the phantom lid starts; use set_initial_lid to pass it on'
            )
        self._refresh_surface_temperature()
        eos, P = self._lid_props, self._lid_P
        T_f = float(np.asarray(eos.temperature(P, S_top)).item())
        phi_f = float(np.asarray(eos.melt_fraction(P, S_top)).item())
        base = self._lid_base_state(T_f, phi_f, S_top)
        d, T_s = self._lid_delta_lo, self._lid_T_surf()
        if self._outer_bc_kind == 4:
            T_held = self._lid_held_surface()
            T_s = (
                min(
                    max(base['T_b'] - self._outer_bc_value * d / self._lid_k, _lid.LID_T_S_MIN),
                    base['T_b'] - _lid.LID_DT_MIN,
                )
                if T_held is None
                else min(T_held, base['T_b'] - _lid.LID_DT_MIN)
            )
        elif T_s is None:
            T_s = _lid.linear_lid_surface(
                d, base['T_b'], self._lid_k, self._outer_bc_emiss, self._outer_bc_T_eq
            )
        return np.array([d, d * self._lid_hv.profile_heat(0.0, T_s, base['T_b'])])

    def _lid_T_surf(self) -> float | None:
        """Surface temperature [K] of outer boundary 5, the lid surface there; None on the
        grey body."""
        bc5 = self.state._surface_temperature_bc if self._outer_bc_kind == 5 else None
        return None if bc5 is None else float(bc5[1])

    @contextlib.contextmanager
    def _held_on_fault(self, last_accepted: object):
        """Put back the solution and the lid hand-over time of the call start when the
        integration stops on the step bound or a right-hand-side fault, then re-raise."""
        try:
            yield
        except (AragogStepBoundError, *_RHS_FAULTS):
            self._solution = last_accepted
            if _lid_slots(self):
                self._lid_handover_time = getattr(self, '_lid_start_handover_time', math.nan)
            raise

    def _lid_handover_armed(self) -> bool:
        """True when the isotherm hand-over of the 'lid' stress closure is armed: the solid
        rheology runs that closure, whose stagnant-lid state gives the lid-base isotherm. A run
        without the rheology hands over at the solidus of the top cell, and the lid of the mush
        base stays."""
        rheo = self._solid_rheology() if self._rheology_enabled else None
        return rheo is not None and rheo.stress_closure_mode == 'lid'

    def _n_core_state(self) -> int:
        """Length of the state vector without the lid tail, for a core_bc the lid runs on."""
        return self._n_stag + len(EXTRA_STATE_SLOTS.get(self._core_bc, ())) + self._n_shell()

    def _lid_enthalpy_table(self) -> '_lid.LidEnthalpy':
        """Heat content per volume ``W(S) = integral of rho T dS`` at the top-cell pressure,
        zero at the solidus: the heat per volume of the reported state heat (the mesh
        capacitance blends the phases near the solidus and liquidus and differs there by under
        1e-3), and of the lid where the temperature rises with entropy. It runs over the whole
        table, on 2048, 512 and 2048 entropy intervals (4-point Gauss-Legendre each) from the
        table floor to the solidus, the liquidus and the table top. Sets ``_lid_W_of_S``, ``W``
        in entropy, and returns ``W`` and the density of the solid in temperature between the
        flat floor of the table and the band below the solidus at the solidus temperature.
        With constant properties ``W = rho cp T`` (zero at 0 K), linear in ``T``.

        Raises
        ------
        ValueError
            When the temperature does not rise with entropy between those two parts.
        """
        from scipy.interpolate import PchipInterpolator

        if self._lid_const:
            p = self._lid_props
            return _lid.LidEnthalpy.linear(p.rho, p.cp, 0.0, 0.0)
        eos, P = self.entropy_eos, self._lid_P
        edges = (float(eos.S_min), self._lid_S_sol, self._lid_S_liq, float(eos.S_max))
        counts = _LID_TABLE_COUNTS
        S = np.unique(
            np.concatenate(
                [np.linspace(a, b, n + 1) for a, b, n in zip(edges, edges[1:], counts)]
            )
        )
        g, w = np.polynomial.legendre.leggauss(4)
        half = 0.5 * np.diff(S)[:, None]
        nodes = 0.5 * (S[1:] + S[:-1])[:, None] + half * g
        Pn = np.full(nodes.size, P)
        rhoT = self._lid_rho * np.asarray(eos.temperature(Pn, nodes.ravel()))
        H = np.concatenate([[0.0], np.cumsum((half * w * rhoT.reshape(nodes.shape)).sum(1))])
        H -= H[counts[0]]
        self._lid_W_of_S = PchipInterpolator(S, H)
        S, H = S[: counts[0] + 1], H[: counts[0] + 1]
        T = np.asarray(eos.temperature(np.full(S.size, P), S), dtype=float).ravel()
        tol = 1e-9 * T.max()
        i0 = int(np.flatnonzero(T <= T.min() + tol)[-1])
        i1 = int(np.flatnonzero(T >= T.max() - tol)[0])
        if i1 - i0 < 2 or not np.all(np.diff(T[i0 : i1 + 1]) > 0.0):
            raise ValueError(
                'lid enthalpy table: T(S) at the top-cell pressure is not increasing'
            )
        T, H = T[i0 : i1 + 1], H[i0 : i1 + 1]
        return _lid.LidEnthalpy.table(T, H, np.full(T.size, self._lid_rho))

    def jax_lid_params(self):
        """The sub-grid lid data of this solver for the JAX right-hand side
        (:class:`aragog.jax.surface_lid.LidParams`), from its EOS tables and mesh.

        Where a state has 2 stable covers, the right-hand side keeps the one that the call
        holds. Outside a call it is the one of the last evaluation, or the open one before any."""
        from aragog.jax import surface_lid as jl

        rheo, ph = self._lid_rheo, self.state.phase_staggered
        bc_held = self._lid_held_surface()
        bc_cap = self.evaluator.boundary_conditions._settings.lid_surface_flux_cap
        bc_slope = self.evaluator.boundary_conditions._settings.lid_surface_flux_slope
        if self._lid_const:
            raise ValueError(
                'the constant-property lid runs on the NumPy right-hand side only '
                '(the JAX right-hand side has no constant-property mode)'
            )
        if self._outer_bc_kind == 5:
            raise ValueError(
                'the lid under a fixed surface temperature (outer boundary 5) runs on the NumPy '
                'right-hand side only (the JAX lid has the grey-body surface)'
            )
        S_knots = self._lid_W_of_S.x
        hs = _lid.LidEnthalpy.table(S_knots, self._lid_W_of_S(S_knots), np.zeros(S_knots.size))
        on = rheo is not None
        part = self._lid_open_part()
        open_kw = {}
        if part is not None:
            L, Fp, G, Gl = part
            open_kw = dict(open_on=1.0, open_L=L, open_Fp=Fp, open_G=G, open_Gl=Gl)
            open_kw['open_T_m0'] = self._lid_open_T_m0()
            last = getattr(getattr(self, '_lid_last', None), 'surface', None)
            open_kw['side'] = self._lid_side or (-1 if last is None else int(last.side))
        return jl.LidParams(
            e=jl.enthalpy(self._lid_hv, size=LID_TABLE_KNOTS),
            hs=jl.enthalpy(hs),
            P=self._lid_P,
            S_sol=self._lid_S_sol,
            T_sol=self._lid_T_sol,
            k=self._lid_k,
            emissivity=self._outer_bc_emiss,
            T_eq=self._outer_bc_T_eq,
            delta_on=self._lid_delta_on,
            delta_lo=self._lid_delta_lo,
            h_top=self._lid_h_top,
            area=self._lid_area,
            area_below=float(self._area_flat[-2]),
            volume_top=float(self._volume_flat[-1]),
            rho=self._lid_rho,
            ra_crit=self._lid_ra_crit,
            convection=float(self._lid_convection),
            rheo=float(on),
            closure_lid=float(self._lid_handover_armed()),
            mush=float(self._lid_mush),
            dh_melt=self._lid_dh_melt if self._lid_mush else 0.0,
            k_crust=self._lid_k_crust if self._lid_mush else 0.0,
            supply=self._lid_supply,
            S_sol_cells=self._lid_S_sol_stag if self._lid_mush else np.zeros(self._n_stag),
            flux=float(self._outer_bc_kind == 4),
            held=float(bc_held is not None),
            T_held=float(bc_held) if bc_held is not None else 0.0,
            capped=float(bc_held is not None and bc_cap is not None),
            cap=float(bc_cap) if bc_cap is not None else 0.0,
            slope=float(bc_slope) if bc_cap is not None and bc_slope else 0.0,
            phi_k=jl.enthalpy(self._lid_Phi_table) if self._lid_mush else jl.enthalpy(hs),
            fixed=float(on and rheo.lid_base_mode == 'fixed'),
            T_fixed=float(rheo.lid_base_temperature) if on else 0.0,
            contrast=float(rheo.lid_contrast_coeff) if on else 0.0,
            H_arr=self._lid_H if self._lid_H is not None else 1.0,
            phi_rheo=float(ph._phi_rheo),
            phi_width=float(ph._phi_width),
            **open_kw,
        )

    def _lid_open_T_m0(self) -> float:
        """Initial melt temperature [K], or zero before the solver records the state."""
        return float(getattr(self, '_lid_T_m0', None) or 0.0)

    def _lid_floor_integral(self) -> tuple:
        """The Kirchhoff integral ``Phi(S)`` [W/m] of the eddy-diffusivity floor at the
        top-cell pressure, zero at the solidus, from the solidus to the table top: 2048 and 512
        intervals (4-point Gauss-Legendre each) over and above the melt band. Returns ``Phi``
        in entropy, linear above its knots, and its table for the JAX form.
        """
        from aragog.utilities import tanh_weight, zero_anchored_weight

        eos, P, ph = self.entropy_eos, self._lid_P, self.state.phase_staggered
        S = np.unique(
            np.concatenate(
                [
                    np.linspace(self._lid_S_sol, self._lid_S_liq, 2049),
                    np.linspace(self._lid_S_liq, float(eos.S_max), 513),
                ]
            )
        )
        g, w = np.polynomial.legendre.leggauss(4)
        half = 0.5 * np.diff(S)[:, None]
        nodes = 0.5 * (S[1:] + S[:-1])[:, None] + half * g
        Pn = np.full(nodes.size, P)
        s = nodes.ravel()
        phi = np.asarray(eos.melt_fraction(Pn, s), dtype=float).ravel()
        f = zero_anchored_weight(tanh_weight, phi, ph._phi_rheo, ph._phi_width)
        y = np.asarray(eos.density(Pn, s) * eos.temperature(Pn, s)).ravel() * np.asarray(f)
        y = y * float(self.parameters.energy.kappah_floor)
        Phi = np.concatenate([[0.0], np.cumsum((half * w * y.reshape(nodes.shape)).sum(1))])
        table = _lid.LidEnthalpy.table(S, Phi, np.zeros(S.size))
        return table.H, table

    @property
    def _lid_S_range(self) -> tuple[float, float]:
        """Entropy range [J/kg/K] of the lid heat table with the band of the EOS table guard
        (``_EOS_TABLE_TOL``) at both ends; unbounded with constant properties."""
        if self._lid_const:
            return (-np.inf, np.inf)
        lo, hi = self._lid_W_of_S.x[[0, -1]]
        return float(lo) - _EOS_TABLE_TOL, float(hi) + _EOS_TABLE_TOL

    def _lid_W(self, S: npt.ArrayLike) -> npt.NDArray:
        """Heat content per volume ``W(S)`` [J/m^3] at the top-cell pressure, zero at the
        solidus (:meth:`_lid_enthalpy_table`). Outside the table it continues linearly with
        the end slope, as the JAX table does; :meth:`_check_lid_step` refuses a state more than
        ``_EOS_TABLE_TOL`` outside. With constant properties ``W = rho cp T(S)``."""
        if self._lid_const:
            p = self._lid_props
            return p.rho * p.cp * p.temperature(None, S)
        pp = self._lid_W_of_S
        S = np.asarray(S, dtype=float)
        edge = np.clip(S, *pp.x[[0, -1]])
        return pp(edge) + pp(edge, 1) * (S - edge)

    def _lid_base_state(self, T_f: float, phi_f: float, S_f: float) -> dict:
        """Lid-base state at the top-cell pressure for a sub-lid fluid at ``T_f`` [K] with melt
        fraction ``phi_f`` and entropy ``S_f`` [J/kg/K].

        Above the rheological transition the lid base is the solidus; below it, the
        rheological lid base of the solid rheology, capped at the solidus and at the fluid
        entropy: the lid-base isotherm ``T_lid_iso`` of the stagnant-lid state when the state
        has one, else ``T_f - lid_contrast_coeff R T_f^2 / H`` (or ``lid_base_temperature`` in
        the 'fixed' mode). The two are blended in entropy by the melt ramp of the transition.
        With ``lid_mush_base`` the base is the smaller of the solidus and the fluid entropy at
        any melt fraction. Without rheology the base is the solidus. At the fluid cap
        ``T_b = T_f``, the jump is 0 and the Stefan rate runs at the enthalpy floor
        ``LID_DH_MIN`` by design. With constant properties (no solidus, no melt) the base is
        ``min(T_rh, T_f)``.
        Returns ``S_b``, ``T_b`` [K] and ``rho`` [kg/m^3].
        """
        eos, P, S_sol = self._lid_props, self._lid_P, self._lid_S_sol
        S_b = min(S_sol, float(S_f)) if self._lid_mush else S_sol
        rheo = self._lid_rheo
        if rheo is not None and not self._lid_mush:
            from aragog.rheology_lid import _melt_ramp

            ph = self.state.phase_staggered
            w_phi = float(_melt_ramp(phi_f, ph._phi_rheo, ph._phi_width))
            if w_phi < 1.0:
                ls = getattr(self.state, 'lid_state', None)
                if ls is not None:
                    T_rh = float(np.asarray(ls['T_lid_iso']))
                elif rheo.lid_base_mode == 'fixed':
                    T_rh = rheo.lid_base_temperature
                else:
                    T_rh = T_f - rheo.lid_contrast_coeff * _R_GAS * T_f**2 / self._lid_H
                T_rh = max(T_rh, 1.0)
                if self._lid_const:
                    S_b = min(float(eos.entropy_at_temperature(P, T_rh)), float(S_f))
                else:  # the EOS holds T at the solidus over a band below S_sol: the cap is S_sol
                    S_rh = (
                        S_sol
                        if T_rh >= self._lid_T_sol
                        else eos.entropy_at_temperature(P, T_rh)
                    )
                    S_rh = min(float(S_rh), S_sol, float(S_f))
                    S_b = w_phi * S_sol + (1.0 - w_phi) * S_rh
        return dict(
            S_b=S_b,
            T_b=min(T_f, self._lid_T_sol)
            if self._lid_supply is not None
            else float(np.asarray(eos.temperature(P, S_b)).item()),
            rho=self._lid_rho,
        )

    def _lid_lo_bound(self, delta_lo: float) -> float:
        """Smallest thickness [m] the lid checks accept below the melt-back stop ``delta_lo``.

        The weighted RMS error test of the call lets one of the N state components carry a
        local error of ``sqrt(N)`` times its tolerance, so the bound is
        ``delta_lo - sqrt(N) (atol + rtol delta_lo)`` with the atol and rtol of the last solve.
        """
        atol, rtol = self._lid_call_tol
        return delta_lo - math.sqrt(self._S0.size) * (atol + rtol * delta_lo)

    def _lid_stop_with_melt(self, ev) -> bool:
        """Return whether the thickness limit holds a lid above a cell with melt."""
        return bool(
            self._lid_supply is not None
            and ev.rates.w > 0.0
            and _supply.growth_limited_with_melt(
                ev.delta, self._lid_h_top, ev.S_f - self._lid_S_sol, ev.rates.stop
            )
        )

    def _check_lid_melt(self, ev) -> None:
        """Check the melt that a growing lid takes (:func:`aragog.lid_supply.check_melt_budget`).

        It needs ``separation_heat = 'phase'``. The check leaves out a state in which the
        thickness limit or the last 0.5 J/kg/K above the solidus slow the front.
        """
        r = ev.rates
        if (
            self._lid_budget is None
            or r.w <= 0.0
            or r.stop < 1.0
            or ev.surf.q_b <= ev.F_c
            or _lid.solid_weight(ev.S_f - self._lid_S_sol) > 0.0
        ):
            return
        _supply.check_melt_budget(
            self._lid_budget,
            ev.S_f,
            rho=ev.rho,
            dh=(ev.H_f - ev.H_b) / ev.rho,
            q_b=ev.surf.q_b,
            F_c=ev.F_c,
            F_base=ev.F_b,
            speed=r.speed,
        )

    def _check_lid_step(self, delta_lo: float, step_idx: int, time_yr: float) -> float:
        """Check the lid of an accepted state (the last RHS evaluation) and warn once per run
        when the growth stop, the enthalpy floor or the shape bound acts.

        Returns
        -------
        float
            Heat outside the profile of an admitted remnant [J/m^2] (``check_heat``).

        Raises
        ------
        RuntimeError
            When the profile misses the lid energy, a lid state or rate is not finite, the
            thickness leaves ``[delta_lo, LID_CAP_FRAC h_top]`` (the solver precision of ``_lid_lo_bound``
            below, the relative slack ``_LID_CAP_SLACK`` above), the weight leaves [0, 1] or
            the fluid or lid-base entropy lies more than ``_EOS_TABLE_TOL`` outside the heat
            table, or a growing lid takes more melt than can rise (``_check_lid_melt``). With the
            solid rheology on, its own check refuses any state outside the table before this one
            runs.
        """
        ev = self._lid_last
        r = ev.rates
        cap = _lid.LID_CAP_FRAC * self._lid_h_top
        _balance.check_flux(ev, self._outer_bc_value)
        outside = _balance.check_heat(ev, self._lid_hv)
        if (
            self._outer_bc_kind == 4
            and r.w > 0.5
            and (ev.surf.clipped != 0 or ev.surf.T_s <= _lid.LID_T_S_MIN)
        ):
            self._warn_once(
                'lid_flux_mismatch',
                f'sub-grid lid: at t={time_yr:.6e} yr the lid carries {ev.surf.F_s:.6g} W/m^2 '
                'at a limit of its profile, which can differ from the flux of the atmosphere',
            )
        lo, hi = self._lid_S_range
        values = (ev.delta, ev.E, ev.S_f, ev.S_b, r.ddelta, r.dE, r.F_top, r.F_fluid)
        bad = None
        if not np.all(np.isfinite(values)):
            bad = f'non-finite lid state or rate {values}'
        elif self._lid_supply is not None and not (
            np.isfinite(ev.F_b)
            and 0 < ev.T_b <= np.ravel(self.state.phase_staggered.temperature())[-1]
        ):
            bad = f'base temperature {ev.T_b:.6g} K or cell heat loss {ev.F_b:.6g} W/m²'
        elif not self._lid_lo_bound(delta_lo) <= ev.delta <= cap * (1.0 + _LID_CAP_SLACK):
            bad = (
                f'thickness {ev.delta:.6g} m outside [{self._lid_lo_bound(delta_lo):.6g}, '
                f'{cap * (1.0 + _LID_CAP_SLACK):.6g}] m (stops {delta_lo:.6g} and {cap:.6g} m)'
            )
        elif not 0.0 <= r.w <= 1.0:
            bad = f'weight {r.w!r} outside [0, 1]'
        elif not (lo <= ev.S_f <= hi and lo <= ev.S_b <= hi):
            bad = (
                f'entropy S_f {ev.S_f:.6g}, S_b {ev.S_b:.6g} J/kg/K outside the lid heat table'
            )
        if bad is not None:
            raise RuntimeError(
                f'lid invariant violated at step {step_idx}, t={time_yr:.6e} yr: {bad}'
            )
        try:
            self._check_lid_melt(ev)
        except RuntimeError as err:
            raise RuntimeError(
                f'lid invariant violated at step {step_idx}, t={time_yr:.6e} yr: {err}'
            ) from err
        at_stop = ev.delta > cap - _lid.LID_CAP_WIDTH * self._lid_h_top
        if self._lid_stop_with_melt(ev):
            melt = min(1.0, (ev.S_f - self._lid_S_sol) / (self._lid_S_liq - self._lid_S_sol))
            self._warn_once(
                'lid_stop_with_melt',
                f'Lid growth stops with melt at {time_yr:.6e} yr, thickness {ev.delta:.6g} m, '
                f'melt fraction {melt:.6g}',
            )
        elif r.stop < 1.0 and at_stop:
            self._warn_once(
                'lid_growth_stop',
                f'sub-grid lid: the growth stop holds the lid near {cap:.6g} m '
                f'({_lid.LID_CAP_FRAC} of the top cell) from t={time_yr:.6e} yr',
                logging.INFO if self._lid_mush else logging.WARNING,
            )
        if self._lid_mush and ev.S_f <= self._lid_S_sol and not at_stop:
            self._warn_once(
                'lid_solid_rest',
                f'sub-grid lid: at t={time_yr:.6e} yr the top cell is solid below a lid of '
                f'{ev.delta:.6g} m ({ev.delta / self._lid_h_top:.3g} of the cell), which keeps that '
                'thickness until the cell melts again',
            )
        T_knot = self._lid_hv.first_knot
        if ev.surf.profile_top < T_knot:
            self._warn_once(
                'lid_table_floor',
                f'sub-grid lid: profile temperature {ev.surf.profile_top:.6g} K below the first knot '
                f'{T_knot:.6g} K of the lid heat table at t={time_yr:.6e} yr; the heat content '
                'continues with the slope at that knot',
            )
        dh = (ev.H_f - ev.H_b) / ev.rho
        if dh < _lid.LID_DH_MIN and not self._lid_mush:
            self._warn_once(
                'lid_dh_floor',
                f'sub-grid lid: enthalpy jump {dh:.6g} J/kg below the floor '
                f'{_lid.LID_DH_MIN} J/kg at t={time_yr:.6e} yr; the Stefan rate uses the floor',
            )
        if ev.surf.clipped:
            self._warn_once(
                'lid_shape_bound',
                f'sub-grid lid: the lid energy lies outside the profile family at t={time_yr:.6e} '
                'yr; the bound profile is used',
            )
        return outside

    def _lid_root_value(self, t_yr: float, y: npt.NDArray) -> float:
        """Hand-over root of a physical state: the smallest of the margin
        ``(z_lid - depth) / depth`` and the two terms of :meth:`_lid_solid_regime`. It is
        positive once the lid-base isotherm lies below the face of ``lid_handover_cells`` top
        cells in the solid regime; -1 for a handed-over lid or without the stagnant-lid state.
        It updates only the column, the lid base and, when the crossing can lie in the lid, the
        lid surface; its value equals the root after a full right-hand side evaluation. Without
        the 'lid' closure the root is :meth:`_lid_solidus_root`. The lid of the mush base has no
        hand-over."""
        if float(y[-2]) == 0.0:
            return -1.0
        if not self._lid_handover_armed():
            return self._lid_solidus_root(y)
        n = self._n_stag
        entropy = y[:n]
        self._lid_y, self._lid_active = np.asarray(y[-2:], dtype=float), True
        self._update_column(t_yr, entropy, float(y[n]) if y.size > n + 2 else None)
        ls = getattr(self.state, 'lid_state', None)
        if ls is None:
            return -1.0
        ph = self.state.phase_staggered
        T = np.asarray(ph.temperature()).ravel()
        phi = float(np.asarray(ph.melt_fraction()).ravel()[-1])
        T_b = self._lid_base_state(float(T[-1]), phi, float(entropy[-1]))['T_b']
        z = _isotherm_depth(
            float(np.asarray(ls['T_lid_iso'])),
            float(y[-2]),
            T_b,
            lambda: self._lid_evaluate(entropy).surf.T_s,
            self._lid_z_stag,
            T[::-1],
        )
        if z is None:
            return -1.0
        return min(
            (z - self._lid_handover_depth) / self._lid_handover_depth, *self._lid_solid_regime()
        )

    def _lid_solidus_root(self, y: npt.NDArray) -> float:
        """Freeze-through root without the solid rheology, where the lid base is the solidus:
        ``(S_sol - S_f) / (S_max - S_min)`` of the top cell at the top-cell pressure, positive
        once the cell has cooled through the solidus and the Stefan jump has closed. -1 with
        the solid rheology, whose lid base lies at or below the solidus."""
        if self._lid_rheo is not None:
            return -1.0
        eos = self.entropy_eos
        span = float(eos.S_max) - float(eos.S_min)
        return (self._lid_S_sol - float(y[self._n_stag - 1])) / span

    def _lid_solid_regime(self) -> tuple[float, ...]:
        """Solid-regime terms of the hand-over root at the last RHS state: ``2 w_active - 1``
        of the stagnant-lid state and ``1 - 2 w_phi``, with ``w_phi`` the melt ramp of the top
        cell that also sets the lid base. Both are positive only with an active stagnant lid
        and a top cell below the rheological transition."""
        from aragog.rheology_lid import _melt_ramp

        ph = self.state.phase_staggered
        phi = float(np.asarray(ph.melt_fraction()).ravel()[-1])
        w_phi = float(_melt_ramp(phi, ph._phi_rheo, ph._phi_width))
        w_active = float(np.asarray(self.state.lid_state['w_active']))
        return 2.0 * w_active - 1.0, 1.0 - 2.0 * w_phi

    def _lid_S_of_heat(self, V: float, heat: float) -> float:
        """Entropy [J/kg/K] at which the volume ``V`` [m^3] of the top cell holds ``heat`` [J]:
        ``V W(S) = heat``. A heat outside the EOS table raises a ``ValueError``."""
        from scipy.optimize import brentq

        if self._lid_const:  # W linear in T: T' = heat / (V rho cp)
            p = self._lid_props
            return float(p.entropy_at_temperature(None, heat / (V * p.rho * p.cp)))
        S_lo, S_hi = float(self.entropy_eos.S_min), float(self.entropy_eos.S_max)
        if not V * float(self._lid_W(S_lo)) <= heat <= V * float(self._lid_W(S_hi)):
            raise ValueError(
                f'sub-grid lid: the top cell ({self._lid_h_top:.6g} m) with the heat of the lid, '
                f'{heat / V:.6g} J/m^3 from the solidus, leaves the EOS table; use a thicker top '
                'cell or a thinner lid'
            )
        return brentq(
            lambda S: V * float(self._lid_W(S)) - heat,
            S_lo,
            S_hi,
            xtol=1e-12,
            rtol=4.0 * np.finfo(float).eps,
        )

    def _lid_merge(self, y: npt.NDArray) -> tuple[npt.NDArray, float]:
        """Merge the lid into the top cell (the hand-over), energy-exact in the heat per volume
        ``W`` of the lid and the mesh: ``V_N W(S') = V_N W(S_f) + A (E_lid - W(S_f) delta)``.

        Returns the state with the new top-cell entropy and the lid states at zero, and the
        relative residual of the merge.

        Raises
        ------
        RuntimeError
            When the merge residual exceeds 1e-10.
        """
        y = np.asarray(y, dtype=float).copy()
        i_top = self._n_stag - 1
        S_f, delta, E = float(y[i_top]), float(y[-2]), float(y[-1])
        V, W_f = float(self._volume_flat[-1]), float(self._lid_W(S_f))
        target = V * W_f + self._lid_area * (E - W_f * delta)
        S_new = self._lid_S_of_heat(V, target)
        scale = max(abs(target), self._lid_area * abs(E), V * abs(W_f))
        resid = abs(V * float(self._lid_W(S_new)) - target) / max(scale, 1.0)
        if not resid <= 1e-10:
            raise RuntimeError(f'lid hand-over merge residual {resid:.3e} exceeds 1e-10')
        y[i_top] = S_new
        y[-2:] = 0.0
        return y, resid

    @staticmethod
    def _lid_handover(part1, run, merge):
        """Merge the lid at the root that ended ``part1`` with ``merge(t, y)`` and continue with
        ``run(t0, y0)`` from the merged state (nondimensional); join the two parts (the energy
        trace keeps both states at the hand-over, so its quadrature adds nothing across it)."""
        t_nd = float(np.asarray(part1.t)[-1])
        part2 = run(t_nd, merge(t_nd, np.asarray(part1.y)[:, -1]))
        t1, y1 = np.asarray(part1.t, dtype=float), np.asarray(part1.y, dtype=float)
        t2, y2 = np.asarray(part2.t, dtype=float), np.asarray(part2.y, dtype=float)
        tr1 = part1.get('energy_trace') or (t1, y1)
        tr2 = part2.get('energy_trace') or (t2, y2)
        part2.energy_trace = (np.r_[tr1[0], tr2[0]], np.concatenate([tr1[1], tr2[1]], axis=1))
        part2.t = np.r_[t1[:-1], t2]
        part2.y = np.concatenate([y1[:, :-1], y2], axis=1)
        part2.nfev = int(part1.get('nfev', 0)) + int(part2.get('nfev', 0))
        for key in ('cvode_nst', 'cvode_nfe'):
            if key in part1 and key in part2:
                part2[key] = int(part1[key]) + int(part2[key])
        return part2

    def _lid_heat_change(self, y0: npt.NDArray, y1: npt.NDArray) -> float:
        """Heat content change [J] of the lid between two states, net of the fluid volume
        ``A delta`` the lid takes from the top cell at the fluid heat per volume ``W(S_f)`` (the
        cell quadrature counts the cell whole). Lid and fluid have the density of the cell, so
        the lid takes the mass of the fluid that it replaces."""

        def part(y) -> float:
            if float(y[-2]) == 0.0:  # handed over: no lid
                return 0.0
            W_f = float(self._lid_W(self._stag_entropy(y)[-1]))
            return float(y[-1]) - W_f * float(y[-2])

        return self._lid_area * (part(y1) - part(y0))

    def _lid_link_crust(self, entropy: npt.NDArray, delta: float) -> None:
        """Replace the mesh conduction at the faces of the crust below the lid by the conduction
        to the crystallisation front (:func:`aragog.surface_lid.crust_link_change`)."""
        change = _lid.crust_link_change(
            np.asarray(entropy, dtype=float) - self._lid_S_sol_stag,
            np.asarray(self.state.phase_staggered.temperature()).ravel(),
            self._r_stag_flat,
            self._r_basic_flat,
            delta,
            self._lid_k_crust,
            np.ravel(self.state.jcond),
        )
        self.state._jcond[2:-1] += change
        self.state._heat_flux[2:-1] += change

    def _lid_evaluate(self, entropy: npt.NDArray) -> '_LidEval':
        """Lid rates and top-cell fluxes at the current RHS state.

        Reads the lid states set by ``_dSdt_single``; sets the surface flux the planet loses
        in ``state._heat_flux[-1]`` and returns the flux out of the fluid and its volume. With
        the mush base the weight is ``1 - g (1 - w)``, with ``g`` the floor weight, and the solid
        cells below the lid conduct to the crystallisation front (:meth:`_lid_link_crust`).
        """
        delta, E = float(self._lid_y[0]), float(self._lid_y[1])
        if self._lid_mush:
            self._lid_link_crust(entropy, delta)
        ph = self.state.phase_staggered

        def top(values) -> float:
            return float(np.asarray(values).ravel()[-1])

        T_f, rho_f, cp_f = top(ph.temperature()), top(ph.density()), top(ph.heat_capacity())
        base = self._lid_base_state(T_f, top(ph.melt_fraction()), float(entropy[-1]))
        H_b, H_f = (float(v) for v in self._lid_W([base['S_b'], float(entropy[-1])]))
        q_conv = float(self._lid_convection) * _lid.convective_base_flux(
            T_f - base['T_b'],
            top(ph.thermal_conductivity()),
            rho_f,
            cp_f,
            top(ph.thermal_expansivity()),
            abs(top(ph.gravitational_acceleration())),
            top(ph.viscosity()),
            self._lid_ra_crit,
        )
        F_in, F_grid = float(self.state._heat_flux[-2]), float(self.state._heat_flux[-1])
        eps, T_eq, T_surf = self._outer_bc_emiss, self._outer_bc_T_eq, self._lid_T_surf()
        supply = None
        if self._lid_mush:
            if self._lid_supply is None:
                g = _lid.floor_weight(float(entropy[-1]), self._lid_S_sol)
                Phi = float(self._lid_Phi(float(entropy[-1])))
                F_lo = F_in * float(self._area_flat[-2]) / self._lid_area
                F_b = _lid.mush_base_flux(Phi, self._lid_h_top, delta, F_lo, g, q_conv)
            else:
                g = 1.0
                F_b, supply = _supply.base_heat_supply(
                    self._lid_supply,
                    float(entropy[-1]),
                    q_conv,
                    top(ph.thermal_conductivity()),
                    rho_f,
                    cp_f,
                    top(ph.thermal_expansivity()),
                    abs(top(ph.gravitational_acceleration())),
                    top(ph.viscosity()),
                )
            front = 1.0 - float(_lid.solid_weight(float(entropy[-1]) - self._lid_S_sol))
            dh_melt = self._lid_dh_melt
        else:
            F_b, front, dh_melt = max(q_conv, F_in, 0.0), 1.0, 0.0
        floor, k, T_b = _lid.LID_DELTA_FLOOR, self._lid_k, base['T_b']
        part = self._lid_open_part()
        surface = law = None
        if part is not None:
            _, slope, skin, _ = part
            node = float(np.ravel(self.state.phase_basic.temperature())[-1])
            law = _balance.SurfaceLaw(
                F_grid,
                slope,
                skin,
                T_b - (self._lid_held_surface() or T_b),
                max(node - T_b, 0.0),
                F_b,
                g if self._lid_mush else 1.0,
                k / self._lid_delta_on,
            )
            start = self._lid_side, self._lid_seed, getattr(self, '_lid_start_remnant', 0.0)
            surf, surface = _balance.profile_surface(
                law, delta, E, T_b, k, self._lid_hv, *start
            )
            w = surface.w
        elif self._outer_bc_kind == 4:
            bc = self.evaluator.boundary_conditions._settings
            T_held, cap = self._lid_held_surface(), bc.lid_surface_flux_cap
            if T_held is None:
                surf = _lid.flux_surface_state(delta, E, T_b, k, F_grid, floor, self._lid_hv)
            else:
                T_fix = min(T_held, T_b - _lid.LID_DT_MIN)
                surf = _lid.fixed_surface_state(delta, E, T_b, k, T_fix, floor, self._lid_hv)
                if cap is not None and surf.F_s > cap:
                    # above the cap the lid loses C + F' (T_s - T_held); F' 0 is the cap alone
                    Fp = bc.lid_surface_flux_slope or 0.0
                    surf = _lid.robin_surface_state(
                        delta, E, T_b, k, cap, Fp, T_held, floor, self._lid_hv
                    )
            T_top = T_held if T_held is not None else surf.T_s if F_grid > 0.0 else T_b
            w = _lid.flux_weight(F_b, T_b, T_top, k, eps, T_eq, self._lid_delta_on)
        else:
            w = _lid.existence_weight(F_b, T_b, k, eps, T_eq, self._lid_delta_on, T_surf=T_surf)
            if T_surf is None:
                surf = _lid.surface_state(delta, E, T_b, k, eps, T_eq, floor, self._lid_hv)
            else:
                surf = _lid.fixed_surface_state(delta, E, T_b, k, T_surf, floor, self._lid_hv)
        if surface is None:
            if self._lid_mush:
                w = 1.0 - g * (1.0 - w)
            F_open = None
        else:
            F_open = surface.open
        heating = top(self.state.heating)
        rates = _lid.lid_rates(
            delta=delta,
            E_lid=E,
            surf=surf,
            F_b=F_b,
            F_grid=F_grid,
            w=w,
            rho=base['rho'],
            H_f=H_f,
            T_b=base['T_b'],
            H_b=H_b,
            hv=self._lid_hv,
            h_top=self._lid_h_top,
            delta_lo=self._lid_delta_lo,
            heating=heating,
            F_open_total=F_open,
            front=front,
            dh_melt=dh_melt,
            supply=supply,
        )
        self.state._heat_flux[-1] = rates.F_top
        ev = _LidEval(
            delta=delta,
            E=E,
            V_fluid=float(self._volume_flat[-1]) - self._lid_area * delta,
            rates=rates,
            surface=surface,
            law=law,
            surf=surf,
            F_b=F_b if supply is None else rates.F_base,
            F_c=None if supply is None else F_b,
            m_lid=delta * self._lid_hv.profile_density(surf.s, surf.profile_top, base['T_b']),
            H_b=H_b,
            H_f=H_f,
            S_f=float(entropy[-1]),
            **base,
        )
        self._lid_last = ev
        return ev

    def _resolve_dSdr_cmb_init(self, S_arr: npt.NDArray, n_stag: int) -> float:
        """Resolve the initial CMB entropy gradient for an extended state.

        Resolution order: the ``set_initial_dSdr_cmb`` override, then the
        previous solution's final value when the state shape matches
        (hot start, ``get_current_dSdr_cmb``), then a one-sided FD of
        ``S_arr`` at the bottom (cold start; exactly zero for a uniform
        isentrope, the correct neutral-buoyancy starting point).
        """
        dSdr_cmb_init = getattr(self, '_dSdr_cmb_init', None)
        if dSdr_cmb_init is not None:
            return float(dSdr_cmb_init)
        dSdr_cmb_init = self.get_current_dSdr_cmb()
        if dSdr_cmb_init is not None:
            logger.info('Preserved dSdr_cmb from previous solve: %.3e J/kg/K/m', dSdr_cmb_init)
            return dSdr_cmb_init
        if n_stag >= 2:
            r_basic = np.asarray(self.evaluator.mesh.basic.radii).ravel()
            r_stag_0 = 0.5 * (r_basic[0] + r_basic[1])
            r_stag_1 = 0.5 * (r_basic[1] + r_basic[2])
            dSdr_cmb_init = (float(S_arr[1]) - float(S_arr[0])) / max(r_stag_1 - r_stag_0, 1.0)
        else:
            dSdr_cmb_init = 0.0
        logger.info('Cold-start dSdr_cmb from FD: %.3e J/kg/K/m', dSdr_cmb_init)
        return dSdr_cmb_init

    def _core_shell(self):
        """The resolved shell of a stratified core_module budget, or ``None``."""
        if getattr(self, '_core_bc', None) != 'core_module':
            return None
        return getattr(getattr(self, '_core_module_budget', None), 'shell', None)

    def _n_shell(self) -> int:
        """Number of shell cells in the state (after T_core), zero without a shell."""
        shell = self._core_shell()
        return 0 if shell is None else shell.n_cells

    def _shell_atol(
        self, atol: float | npt.NDArray, size: int, temperature_scale: float
    ) -> float | None:
        """Largest absolute tolerance [K] of the shell temperatures, None without a shell.

        Parameters
        ----------
        atol : float or ndarray
            Absolute tolerance in solver units, one value or one per state component.
        size : int
            Number of state components; the shell cells come last, before the lid states.
        temperature_scale : float
            Kelvin per solver unit of a temperature.
        """
        shell = self._core_shell()
        if shell is None:
            return None
        end = size - self._n_lid
        cells = np.broadcast_to(atol, size)[end - shell.n_cells : end]
        return float(cells.max()) * temperature_scale

    def set_initial_shell_temperature(self, t_shell: npt.NDArray | None) -> None:
        """Set the shell temperatures [K] of a stratified core (a resume).

        Must be called before ``set_initial_entropy``. The profile applies to every later
        call of ``set_initial_entropy``; ``None`` clears it, so the shell starts from the
        previous solution, or on the adiabat of the core without one.
        """
        self._T_shell_init = None if t_shell is None else np.asarray(t_shell, dtype=float)

    def set_initial_core_temperature(self, T_core_init: float | None) -> None:
        """Set the initial core temperature (``bower2018`` / ``core_module``).

        Must be called BEFORE ``set_initial_entropy``. If not called,
        the initial T_core defaults to the previous solution's final value
        (if any), else to the EOS temperature of the bottom cell's entropy
        in S_init, at the CMB pressure for ``core_module`` (no CMB flux at
        the start without a shell) and at the bottom-cell pressure for ``bower2018``.

        The value applies to every later call of ``set_initial_entropy``.
        Pass ``None`` to clear it, restoring the hot-start behaviour; only a
        set value is checked against the mantle temperature at the CMB.
        """
        self._T_core_init = None if T_core_init is None else float(T_core_init)

    def _initial_shell(self, shell, t_core: float, t_core_override: bool) -> npt.NDArray:
        """Shell start: the set profile, else the previous solution's when the core continues
        from it, else the adiabat of the core (no layer)."""
        t_shell = getattr(self, '_T_shell_init', None)
        if t_shell is not None:
            if t_shell.shape != (shell.n_cells,):
                raise ValueError(f'the shell has {shell.n_cells} cells, got {t_shell.shape}')
            return t_shell
        prev = getattr(self, '_solution', None)
        n_shell = shell.n_cells
        if not t_core_override and prev is not None and getattr(prev, 'y', None) is not None:
            y = np.asarray(prev.y)
            if y.ndim == 2 and y.shape[0] == self._n_stag + 2 + n_shell + self._n_lid:
                return y[self._n_stag + 2 : self._n_stag + 2 + n_shell, -1].copy()
        return np.asarray(shell.adiabatic_profile(t_core))

    def get_current_core_temperature(self) -> float | None:
        """Return the most recent core temperature from the solver state.

        Reads ``self._solution.y[T_core_slot, -1]`` (the final T_core from the
        last accepted solve). Returns ``None`` when no solution exists yet,
        or when the state vector lacks the T_core slot (core_bc other than
        ``bower2018`` or ``core_module``).

        Used by PROTEUS's retry ladder to snapshot the pre-solve
        T_core before a sequence of retry attempts and restore it on
        each retry, mirroring ``get_current_dSdr_cmb``.
        """
        return self._final_extra_state('T_core')

    def set_initial_dSdr_cmb(self, dSdr_cmb_init: float | None) -> None:
        """Set the initial CMB entropy gradient (energy_balance / core_module).

        Must be called BEFORE ``set_initial_entropy``. If not called,
        the initial ``dSdr_cmb`` is taken from the previous solution
        (if any), else from a one-sided FD of the staggered S_init at
        the bottom (which is zero for a uniform isentrope).

        Pass ``None`` to clear a previously-set override, restoring
        the hot-start behaviour on the next call to
        ``set_initial_entropy``. Used by PROTEUS's retry ladder to
        restore the pre-solve dSdr_cmb after a rejection, then release
        the override so the subsequent coupling step can hot-start
        from its own ``_solution`` normally.
        """
        self._dSdr_cmb_init = None if dSdr_cmb_init is None else float(dSdr_cmb_init)

    def get_current_dSdr_cmb(self) -> float | None:
        """Return the most recent CMB entropy gradient from the solver state.

        Reads ``self._solution.y[n_stag, -1]`` (the final dSdr_cmb from the
        last accepted solve). Returns ``None`` when no solution exists yet,
        or when the state vector lacks the dSdr_cmb slot (core_bc other
        than ``energy_balance`` or ``core_module``).

        Used by PROTEUS's retry ladder to snapshot the pre-solve
        dSdr_cmb before a sequence of retry attempts and restore it on
        each retry, breaking the positive-feedback loop where a
        rejected attempt's final dSdr_cmb would otherwise become the
        next retry's hot-start IC and drive the boundary state further
        from the pre-solve value each time.
        """
        return self._final_extra_state('dSdr_cmb')

    def _final_extra_state(self, slot: str) -> float | None:
        """Final value of the extra state ``slot`` in the last solution, or None.

        None when no solution exists or the state has no such slot for the
        configured ``core_bc`` (read from the config before the first
        ``set_initial_entropy``).
        """
        n_stag = getattr(self, '_n_stag', None)
        prev_sol = getattr(self, '_solution', None)
        core_bc = getattr(self, '_core_bc', None)
        if core_bc is None and getattr(self, 'parameters', None) is not None:
            core_bc = getattr(self.parameters.boundary_conditions, 'core_bc', None)
        slots = EXTRA_STATE_SLOTS.get(core_bc, ())
        if (
            n_stag is None
            or slot not in slots
            or prev_sol is None
            or getattr(prev_sol, 'y', None) is None
            or prev_sol.y.size == 0
            or prev_sol.y.shape[0] != n_stag + len(slots) + self._n_shell() + _lid_slots(self)
        ):
            return None
        return float(prev_sol.y[n_stag + slots.index(slot), -1])

    def dSdt(
        self,
        time: npt.NDArray | float,
        state_vec: npt.NDArray,
    ) -> npt.NDArray:
        """Time derivative of the full state vector.

        The layout and the length of the state vector depend on the
        core BC mode (``_dSdt_single`` lists the five), and this
        returns the derivative in the same layout.

        The integrator passes ``vectorized=False``; this RHS handles
        the 1D path only.

        Parameters
        ----------
        time : float
            Time [yr].
        state_vec : array
            Solver state vector [J/kg/K for entropy, K for T_core],
            one column of the length of the active core BC mode.

        Returns
        -------
        array
            d(state_vec)/dt with the same shape as the input.
        """
        return self._dSdt_single(time, state_vec)

    def _dSdt_single(
        self,
        time: npt.NDArray | float,
        state_vec: npt.NDArray,
    ) -> npt.NDArray:
        """Time derivative of one state column; with the sub-grid lid the two lid states
        sit at the end of the vector and their rates are appended to the mantle rates."""
        if not getattr(self, '_lid_on', False):
            return self._dSdt_mantle(time, state_vec)
        self._lid_y = np.asarray(state_vec[-2:], dtype=float)
        self._lid_active = bool(self._lid_y[0] != 0.0)
        rates = self._dSdt_mantle(time, state_vec[:-2])
        if not self._lid_active:  # handed over to the mesh: the lid states stay at zero
            return np.concatenate([rates, [0.0, 0.0]])
        lid = self._lid_last.rates
        return np.concatenate([rates, [lid.ddelta * SECS_PER_YEAR, lid.dE * SECS_PER_YEAR]])

    def _update_column(self, time: float, entropy: npt.NDArray, extra: float | None) -> None:
        """Refresh the surface temperature and update the state at ``entropy`` for the layouts
        other than 'gradient'. In energy_balance and core_module ``extra`` is the CMB entropy
        gradient, passed in place of the finite-difference estimate at that node."""
        self._refresh_surface_temperature()
        if self._core_bc in ('energy_balance', 'core_module'):
            self.state.update(entropy, time, dSdr_cmb=extra)
        else:
            self.state.update(entropy, time)

    def _dSdt_mantle(
        self,
        time: npt.NDArray | float,
        state_vec: npt.NDArray,
    ) -> npt.NDArray:
        """Time derivative of one state vector column.

        Five CMB BC modes:

        - 'quasi_steady': state = [S_0, ..., S_{N-1}],
          length N. F_cmb is set by the alpha-factor partition of
          F[1].
        - 'energy_balance' (default, the SPIDER bc.c formula with (dS/dT)_P of the node
          blend): state =
          [S_0, ..., S_{N-1}, dSdr_cmb], length N+1. The boundary
          state dSdr_cmb is passed into ``state.update`` so the
          convective+conductive flux at the CMB basic node uses
          the boundary entropy gradient. d/dt(dSdr_cmb) is computed
          from SPIDER's bc.c:76-131 formula.
        - 'gradient': state = [dS/dr at N+1 basic nodes, S_surf],
          length N+2. Mirrors SPIDER's dS/dxi formulation. S at
          staggered nodes is reconstructed by cumulative sum from
          the surface inward at each RHS evaluation.
        - 'bower2018': state = [S, T_core], length N+1. F_cmb from
          conduction-only Fourier law. Available for parity testing
          only; not recommended.
        - 'core_module': state = [S, dSdr_cmb, T_core], length N+2,
          plus the shell temperatures of a stratified core.
          F_cmb is the boundary-layer flux of T_core (of the top shell
          cell with a shell) against the bottom cell; T_core is
          integrated by the core evolution budget's effective heat
          capacity, replacing the isothermal-reservoir factor.
        """
        n_stag = self._n_stag
        gradient_mode = self._core_bc == 'gradient'
        energy_balance = self._core_bc == 'energy_balance'
        bower = self._core_bc == 'bower2018'
        core_mod = self._core_bc == 'core_module'
        is_extended = energy_balance or bower or core_mod

        # ── Gradient mode: reconstruct S from the gradient state ──
        t_core = t_shell = None
        if gradient_mode:
            n_basic = n_stag + 1
            dSdr_basic = state_vec[:n_basic]
            S_surf = float(state_vec[n_basic])
            entropy, S_basic = self._reconstruct_entropy(dSdr_basic, S_surf)
            self.state.update(entropy, time, dSdr=dSdr_basic, entropy_basic=S_basic)
        elif is_extended:
            entropy = state_vec[:n_stag]
            extra = float(state_vec[n_stag])
            if core_mod:
                t_core = float(state_vec[n_stag + 1])
                t_shell = state_vec[n_stag + 2 :] if self._core_shell() is not None else None
        else:
            entropy = state_vec
            extra = None

        if gradient_mode:
            self._refresh_surface_temperature()  # state.update already called above with dSdr
        else:
            self._update_column(time, entropy, extra)

        # Apply flux BCs directly (not via BC module, which expects 2D arrays).
        # All BC dispatch keys and constants are pre-cached in
        # _cache_bc_constants(); cached values are reused here.

        # Surface: grey-body or prescribed flux
        if self._outer_bc_kind == 1:
            # Grey-body: F = emissivity * sigma * (T_surf^4 - T_eq^4), T_surf UTBL-reduced if set
            T_surf = self.state.top_temperature.item()
            if self._outer_bc_utbl:
                T_surf = float(self.evaluator.boundary_conditions._utbl_tsurf(T_surf))
            self.state._heat_flux[-1] = (
                self._outer_bc_emiss * Stefan_Boltzmann * (T_surf**4 - self._outer_bc_T_eq**4)
            )
        elif self._outer_bc_kind == 4:
            # Prescribed flux (PROTEUS coupling). Note: outer_boundary_value
            # is updated in setup_or_update_solver between coupling steps,
            # so re-read from the live BC object instead of the cache.
            self.state._heat_flux[-1] = float(
                self.evaluator.boundary_conditions._settings.outer_boundary_value
            )

        # CMB boundary condition
        if self._inner_bc_kind == 1:
            if gradient_mode or energy_balance:
                # gradient/energy_balance: heat_flux[0] is the physical
                # flux computed from the state-provided dS/dr at the CMB.
                pass
            elif core_mod:
                t_top = t_core if t_shell is None else float(t_shell[-1])  # the top shell cell
                self.state._heat_flux[0] = self._core_module_cmb_flux(
                    t_top, entropy[0], entropy[-1]
                )
            elif bower:
                # bower2018: F_cmb from molecular conduction across the bottom half cell,
                # orders of magnitude below convective transport; parity testing only.
                T_above = float(np.asarray(self.state.phase_staggered.temperature()).flat[0])
                k_above = (
                    float(np.asarray(self.state.phase_staggered.thermal_conductivity()).flat[0])
                    if hasattr(self.state.phase_staggered, 'thermal_conductivity')
                    else 4.0
                )
                F_cmb = -k_above * (T_above - extra) / max(self._cmb_dr_half, 1.0)
                self.state._heat_flux[0] = F_cmb
            else:
                # quasi_steady BC: the bottom mantle cell and the core share one T, so the
                # cell's net power (outflow minus its internal heating) is split by capacity;
                # the core then changes only through F_cmb.
                mass_first = float(self._mass_flat[0])
                cp_first = float(np.asarray(self.state.phase_staggered.heat_capacity()).flat[0])
                cell_cap = mass_first * cp_first  # J/K
                alpha = self._cmb_radius_ratio_sq / (
                    cell_cap / (self._core_cap * self._core_tfac) + 1.0
                )
                Q_first = float(self.state.heating[0]) * mass_first  # W, its heating
                self.state._heat_flux[0] = alpha * (
                    self.state._heat_flux[1] - Q_first / self._area_flat[1]
                )
        elif self._inner_bc_kind == 2:
            self.state._heat_flux[0] = self._inner_bc_value
        elif self._inner_bc_kind == 3:
            pass  # prescribed T
        else:
            self.state._heat_flux[0] = 0.0  # insulating

        # The sub-grid lid sets the surface loss and leaves the top cell its fluid part.
        lid = None
        if getattr(self, '_lid_on', False) and self._lid_active:
            lid = self._lid_evaluate(entropy)

        # Flux divergence: dE/dr at staggered nodes.
        energy_flux = self.state.heat_flux * self._area_flat
        if lid is not None:
            energy_flux[-1] = lid.rates.F_fluid * self._lid_area
        delta_energy_flux = np.diff(energy_flux)

        # Capacitance: cell mass times T
        cap = np.asarray(self.state.capacitance_staggered()).ravel()
        capacitance = cap * self._volume_flat
        if lid is not None:
            capacitance[-1] = cap[-1] * lid.V_fluid

        # dS/dt from flux divergence [J/kg/K/s]
        dSdt = -delta_energy_flux / capacitance

        # Internal heating: dS/dt += H / T
        H = self.state.heating
        T_stag = np.asarray(self.state.phase_staggered.temperature()).ravel()
        dSdt += H / np.maximum(T_stag, 1.0)

        # Convert to J/kg/K/yr
        dSdt *= SECS_PER_YEAR

        # ── Gradient mode: build d/dt(dS/dr) at basic nodes ──
        if gradient_mode:
            r_stag = self._r_stag_flat
            dr_stag = np.diff(r_stag)  # shape (N-1,)

            # Interior basic nodes (i=1..N-1): SPIDER rhs.c:71-72
            # d/dt(dS/dr)[i] = (dSdt_stag[i] - dSdt_stag[i-1]) / dr_stag[i-1]
            rhs_interior = np.diff(dSdt) / dr_stag  # shape (N-1,)

            # CMB basic node (i=0): core energy balance (SPIDER bc.c:113-122)
            F_cmb = float(self.state._heat_flux[0])
            T_cmb = float(np.asarray(self.state.phase_basic.temperature()).flat[0])
            cp_cmb = self._cmb_closure_cp()
            dSdt_s_cmb_per_s = float(dSdt[0]) / SECS_PER_YEAR
            rhs_cmb_per_s = self._energy_balance_rhs_per_s(
                F_cmb_basic=F_cmb,
                dSdt_s_cmb_per_s=dSdt_s_cmb_per_s,
                T_cmb_basic=T_cmb,
                cp_cmb_basic=cp_cmb,
                dr_node=float(self._r_stag_flat[0] - self._r_basic_flat[0]),
            )
            rhs_cmb = rhs_cmb_per_s * SECS_PER_YEAR

            # Surface basic node (i=N): copy from adjacent interior
            # (SPIDER bc.c:63 convention)
            rhs_surf = rhs_interior[-1]

            # dS_surf/dt = dSdt at the surface staggered node
            dS_surf_dt = dSdt[-1]

            # Assemble: [rhs_cmb, rhs_interior(N-1), rhs_surf, dS_surf_dt]
            n_basic = n_stag + 1
            rhs = np.empty(n_basic + 1)
            rhs[0] = rhs_cmb
            rhs[1 : n_basic - 1] = rhs_interior
            rhs[n_basic - 1] = rhs_surf
            rhs[n_basic] = dS_surf_dt
            return rhs

        if not is_extended:
            return dSdt

        if energy_balance:
            # SPIDER bc.c boundary-state ODE for the CMB entropy
            # gradient. Extracted into the pure helper
            # `_energy_balance_rhs_per_s` for unit testing. The inputs are
            # the F_cmb heat flux computed by state.update() above
            # (which used the boundary dSdr_cmb to set the CMB basic
            # node entropy), and the dS/dt at the bottom staggered
            # cell (dSdt[0], which we just built from the flux
            # divergence).
            F_cmb_basic = float(self.state._heat_flux[0])
            T_cmb_basic = float(np.asarray(self.state.phase_basic.temperature()).flat[0])
            cp_cmb_basic = self._cmb_closure_cp()
            dSdt_s_cmb_per_s = float(dSdt[0]) / SECS_PER_YEAR

            d_dSdr_cmb_dt_per_s = self._energy_balance_rhs_per_s(
                F_cmb_basic=F_cmb_basic,
                dSdt_s_cmb_per_s=dSdt_s_cmb_per_s,
                T_cmb_basic=T_cmb_basic,
                cp_cmb_basic=cp_cmb_basic,
            )
            d_dSdr_cmb_dt = d_dSdr_cmb_dt_per_s * SECS_PER_YEAR

            return np.concatenate([dSdt, [d_dSdr_cmb_dt]])

        if core_mod:
            # [S, dSdr_cmb, T_core]: the gradient evolves by the energy_balance formula with
            # the module's effective capacity in place of the reservoir factor, and T_core
            # integrates the same cooling rate.
            F_cmb_basic = float(self.state._heat_flux[0])
            T_cmb_basic = float(np.asarray(self.state.phase_basic.temperature()).flat[0])
            cp_cmb_basic = self._cmb_closure_cp()
            dSdt_s_cmb_per_s = float(dSdt[0]) / SECS_PER_YEAR

            inputs = (F_cmb_basic, dSdt_s_cmb_per_s, T_cmb_basic, cp_cmb_basic, t_core)
            rates = (
                self._core_module_rhs_per_s(*inputs)
                if t_shell is None
                else self._core_shell_rhs_per_s(*inputs, t_shell)
            )
            return np.concatenate([dSdt, np.r_[rates] * SECS_PER_YEAR])

        # bower2018: T_cmb ODE state drained by the conduction-only flux.
        F_cmb = float(self.state._heat_flux[0])
        dT_core_dt = -F_cmb * self._cmb_area / max(self._core_cap, 1.0)
        dT_core_dt *= SECS_PER_YEAR

        return np.concatenate([dSdt, [dT_core_dt]])

    def _core_module_cmb_flux(self, t_core: float, s_bottom: float, s_top: float) -> float:
        """CMB heat flux [W/m^2] of the core_module boundary layer.

        ``aragog.core.cmb_boundary_layer_flux`` of the core temperature (floored at 1 K)
        against the bottom cell's entropy ``s_bottom`` at the CMB pressure, with the layer's
        properties at the CMB pressure and the mean of the two temperatures (Thiriet et al.
        2019; the heat capacity and the expansivity of the phases, without the phase-change
        terms) and the CMB gravity; mirrors the JAX ``dSdt_core_module``. The internal
        Rayleigh number of eq. 16 takes the mantle thickness of the mesh, the contrast
        across the shell from the core to ``cmb_shell_surface_temperature`` (the top cell's
        temperature, entropy ``s_top`` at its pressure, without one) and the viscosity of the
        bottom cell's own state at the CMB pressure (the interior at ``T_m``). Under
        ``ra_crit_cmb = 'phase'`` the melt weight of the two-stage viscosity blend of that
        same state, ``1 - visc_solid_weight``, sets the weight of the liquid law.
        """
        from aragog.core import RA_CRIT_PHASE, cmb_boundary_layer_flux

        if self.entropy_eos is None:
            raise ValueError(
                "core_bc='core_module' needs the entropy EOS tables: its CMB flux "
                'evaluates the bottom cell at the CMB pressure (no const_properties).'
            )

        def first(values) -> float:
            return float(np.asarray(values).flat[0])

        def layer(values) -> float:
            return float(np.asarray(values).flat[1])

        eos, p_cmb = self.entropy_eos, float(self._P_basic_flat[0])
        t_hot = max(float(t_core), 1.0)
        t_m = first(eos.temperature(p_cmb, s_bottom))
        t_surf = self.cmb_shell_surface_temperature()
        if math.isnan(t_surf):
            t_surf = first(eos.temperature(float(self._P_stag_flat[-1]), s_top))
        s_bl = eos.entropy_at_temperature(p_cmb, 0.5 * (t_hot + t_m))
        bl = self._bl_phase
        bl.set_entropy(np.array([s_bottom, s_bl]))
        bl.update()
        eta_interior = first(bl.viscosity())
        by_phase = self._core_module_ra_crit_cmb == RA_CRIT_PHASE
        weight = 1.0 - first(bl.visc_solid_weight()) if by_phase else None
        if by_phase and not math.isfinite(weight):
            raise ValueError(f'CMB liquid weight {weight!r} of the bottom cell is not finite')
        return float(
            cmb_boundary_layer_flux(
                t_hot,
                t_m,
                conductivity=layer(bl.thermal_conductivity()),
                density=layer(bl.density()),
                heat_capacity=first(eos.heat_capacity(p_cmb, s_bl)),
                expansivity=first(eos.material_expansivity(p_cmb, s_bl)),
                viscosity=layer(bl.viscosity()),
                gravity=first(self.state.phase_basic.gravitational_acceleration()),
                dr_half=self._cmb_dr_half,
                ra_crit=None if by_phase else self._core_module_ra_crit_cmb,
                shell_thickness=float(self._r_basic_flat[-1] - self._r_basic_flat[0]),
                shell_contrast=t_hot - t_surf,
                interior_viscosity=eta_interior,
                liquid_weight=weight,
            )
        )

    def _cmb_closure_cp(self) -> float:
        """Effective heat capacity ``T (dS/dT)_P`` [J/kg/K] of the CMB basic node.

        The closure helpers convert a core temperature rate to the node's entropy rate with
        ``cp/T``; this value makes that factor ``1/(dT/dS)_P`` of the node's phase blend, so
        the node temperature moves at the core rate (in the mush the blend ``c_p`` differs
        by ``T_avg/T_mix``).
        """
        pb = self.state.phase_basic
        T, slope = (
            float(np.asarray(f()).flat[0]) for f in (pb.temperature, pb.temperature_slope)
        )
        if not (np.isfinite(slope) and slope > 0.0):
            raise CMBClosureError(
                f'CMB closure: node slope (dT/dS)_P = {slope:.6g} at T = {T:.6g} K; the closure '
                'needs a finite positive slope'
            )
        return T / slope

    def _energy_balance_rhs_per_s(
        self,
        F_cmb_basic: float,
        dSdt_s_cmb_per_s: float,
        T_cmb_basic: float,
        cp_cmb_basic: float,
        dr_node: float | None = None,
    ) -> float:
        """SPIDER bc.c:76-131 rhs for d(dSdr_cmb)/dt at the CMB.

        Pure numerical helper extracted from ``_dSdt_single`` so the
        formula can be unit-tested without building a full solver
        state. It is the balance of SPIDER's C code in Aragog's radius (dr_node > 0; SPIDER
        divides by xi_cmb - xi_above < 0, which flips the sign of its form):

            fac_cmb = cp_cmb / (cp_core * T_cmb * tfac * M_core)
            rhs     = (dSdt_s_cmb - (-Etot_cmb + Ecore) * fac_cmb) / dr_node

        where ``Etot_cmb = F_cmb_basic * area_cmb`` is the heat flow
        at the CMB basic node, ``Ecore`` is the core internal heat
        source (zero for the simple core-cooling mode used here), and
        ``dr_node`` is the distance from the CMB basic node to the
        staggered node its entropy is extrapolated from.

        All cached constants (``_core_cp``, ``_core_tfac``, ``_core_M``,
        ``_cmb_area``, ``_cmb_dr_cmb``) are taken from
        ``_cache_bc_constants()``.

        Parameters
        ----------
        F_cmb_basic : float
            Heat flux at the CMB basic node [W/m^2]. Positive = heat
            flowing OUT of the core. This is normally the
            state.update()-derived flux, which uses the boundary
            entropy gradient to set the bottom mantle cell value.
        dSdt_s_cmb_per_s : float
            dS/dt at the bottom staggered cell (cell adjacent to the
            CMB) in J/(kg*K*s). This is ``dSdt[0]`` from the flux
            divergence, converted back from per-year to per-second.
        T_cmb_basic : float
            Temperature at the CMB basic node [K], derived from the
            boundary-entropy via the EOS.
        cp_cmb_basic : float
            Effective heat capacity ``T (dS/dT)_P`` of the CMB basic node's phase
            blend [J/(kg*K)] (``_cmb_closure_cp``), so that ``cp/T`` is ``(dS/dT)_P``.
        dr_node : float, optional
            Distance [m] from the CMB basic node to the node its entropy is extrapolated
            from: half the basic spacing (the default; energy_balance), or the staggered
            radius minus the CMB radius for the gradient reconstruction.

        Returns
        -------
        float
            d(dSdr_cmb)/dt in J/(kg*K*m*s). The caller is responsible
            for the per-year conversion (multiply by SECS_PER_YEAR).

        Notes
        -----
        The formula is linear in F_cmb_basic and dSdt_s_cmb_per_s, so
        the zero-flux-plus-zero-dSdt limit trivially returns zero.
        This is used as a smoke-test invariant.
        """
        # Etot_cmb in J/s (= W)
        E_tot_cmb = F_cmb_basic * self._cmb_area

        # fac_cmb in 1/(kg*K). The max(1.0, .) clamps prevent divide-
        # by-zero if T_cmb or M_core is unphysically small during IC
        # wind-up. In production T_cmb ~ 4000 K and M_core ~ 2e24 kg,
        # so the clamps are never active.
        fac_cmb = cp_cmb_basic / (
            self._core_cp * max(T_cmb_basic, 1.0) * self._core_tfac * max(self._core_M, 1.0)
        )

        # Ecore = 0 for simple core cooling (no internal heat source).
        # A future release may read radioactive heating from config
        # and pass it in via a new parameter.
        E_core = 0.0

        # dS_basic_cmb/dt from energy balance [J/(kg*K*s)]
        dS_basic_cmb_dt = (-E_tot_cmb + E_core) * fac_cmb

        # d/dt(dS/dr) at the CMB basic node, from the one-sided
        # centered difference between basic and staggered:
        #
        #   d/dt(dS/dr) = (dSdt_stag - dSdt_basic) / (dr/2)
        #               = (dSdt_stag - dSdt_basic) * 2 / dr
        #
        # SPIDER bc.c writes the algebraically equivalent form
        #     rhs = (dSdt_basic - dSdt_stag) * 2 / (xi_cmb - xi_above)
        # where (xi_cmb - xi_above) < 0 because SPIDER's xi
        # coordinate decreases from surface to CMB. The negative
        # denominator flips the sign to match the formula above.
        # Aragog's radii increase from CMB to surface, so dr > 0
        # and the numerator must be (stag - basic) explicitly.
        if dr_node is None:
            dr_node = self._cmb_dr_half
        return (dSdt_s_cmb_per_s - dS_basic_cmb_dt) / dr_node

    def _core_module_rhs_per_s(
        self,
        F_cmb_basic: float,
        dSdt_s_cmb_per_s: float,
        T_cmb_basic: float,
        cp_cmb_basic: float,
        t_core: float,
    ) -> tuple[float, float]:
        """Boundary-state derivatives for ``core_bc='core_module'``.

        The same balance as ``_energy_balance_rhs_per_s``, with the
        isothermal-reservoir factor replaced by the core evolution
        budget's effective heat capacity:

            dT_core/dt   = (q_radio - F_cmb * A_cmb) / C_eff(T_core)
            dS_basic/dt  = (cp_cmb / T_cmb) * dT_core/dt
            d(dSdr_cmb)/dt = (dSdt_stag - dS_basic/dt) * 2 / dr_cmb

        With ``capacity_mode='legacy'`` (so that ``C_eff`` equals the
        reservoir constant ``cp_core * tfac * M_core``) and zero
        ``q_radio``, the gradient equation reduces exactly to
        ``_energy_balance_rhs_per_s`` for a given flux. In profile mode
        ``C_eff(T_core)`` carries secular, latent, and gravitational
        terms. ``F_cmb`` is the boundary-layer flux of
        ``_core_module_cmb_flux`` and the CMB temperature is ``T_core``, so
        the gradient slot is passive: no other rate depends on it.

        Parameters
        ----------
        F_cmb_basic : float
            Boundary-layer heat flux at the CMB [W/m^2], positive out
            of the core.
        dSdt_s_cmb_per_s : float
            dS/dt at the bottom staggered cell [J/(kg*K*s)].
        T_cmb_basic : float
            Temperature at the CMB basic node [K] (mantle side).
        cp_cmb_basic : float
            Effective heat capacity ``T (dS/dT)_P`` of the CMB basic node [J/(kg*K)].
        t_core : float
            Integrated core temperature state [K]; the budget's
            capacity is evaluated here, not at the mantle-side node.

        Returns
        -------
        tuple of float
            ``(d(dSdr_cmb)/dt, dT_core/dt)`` in per-second units; the
            caller applies the per-year conversion.
        """
        q_cmb = F_cmb_basic * self._cmb_area
        # Floor the state before the budget sees it (as the T_cmb_basic clamp below): the
        # melting curve and adiabat are undefined at non-positive temperature.
        rate = getattr(self, '_core_module_budget_rate', self._core_module_budget.dtcmb_dt)
        dT_core_dt = float(
            rate(max(float(t_core), 1.0), q_cmb, q_sources=self._core_module_q_radio)
        )
        # The CMB basic node rides on the core: its temperature changes
        # at the core cooling rate, converted to an entropy rate through
        # cp/T with cp the effective T (dS/dT)_P (mirrors fac_cmb in the SPIDER formula).
        dS_basic_cmb_dt = (cp_cmb_basic / max(T_cmb_basic, 1.0)) * dT_core_dt
        d_dSdr_cmb_dt = (dSdt_s_cmb_per_s - dS_basic_cmb_dt) * 2.0 / self._cmb_dr_cmb
        return d_dSdr_cmb_dt, dT_core_dt

    def _core_shell_rhs_per_s(
        self, F_cmb_basic, dSdt_s_cmb_per_s, T_cmb_basic, cp_cmb_basic, t_core, t_shell
    ):
        """Boundary-state derivatives [per s] of a stratified core: ``d(dSdr_cmb)/dt``, the
        convecting core's rate and the shell rates; the CMB node rides on the top shell cell."""
        rate = getattr(self, '_core_module_budget_rate', self._core_module_budget.core_rates)
        d_core, d_shell = rate(
            max(float(t_core), 1.0),
            np.maximum(t_shell, 1.0),
            F_cmb_basic * self._cmb_area,
            self._core_module_q_radio,
        )
        d_shell = np.asarray(d_shell)
        dS_basic_cmb_dt = (cp_cmb_basic / max(T_cmb_basic, 1.0)) * float(d_shell[-1])
        d_dSdr_cmb_dt = (dSdt_s_cmb_per_s - dS_basic_cmb_dt) * 2.0 / self._cmb_dr_cmb
        return d_dSdr_cmb_dt, float(d_core), d_shell

    def _reconstruct_entropy(
        self,
        dSdr_basic: npt.NDArray,
        S_surf: float,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Reconstruct S at staggered and basic nodes from dS/dr gradients.

        Integrates from the surface inward, mirroring SPIDER's
        ``set_entropy_reconstruction_from_ctx`` (util.c:85-126).

        Parameters
        ----------
        dSdr_basic : array, shape (N+1,)
            dS/dr at basic nodes (index 0 = CMB, N = surface).
        S_surf : float
            Entropy at the outermost staggered node (index N-1).

        Returns
        -------
        S_stag : array, shape (N,)
            Reconstructed entropy at staggered nodes.
        S_basic : array, shape (N+1,)
            Reconstructed entropy at basic nodes. The surface node follows the surface gradient of
            the state where it falls, and is the top cell where it rises.
        """
        r_basic = self._r_basic_flat
        r_stag = self._r_stag_flat
        n_stag = len(r_stag)
        n_basic = len(r_basic)

        # Staggered nodes: integrate from surface (index N-1) inward.
        # dSdr[i+1] at basic node i+1 (between stag[i] and stag[i+1])
        # gives S[i] = S[i+1] - dSdr[i+1] * (r_stag[i+1] - r_stag[i]).
        S_stag = np.empty(n_stag)
        S_stag[-1] = S_surf
        dr_stag = np.diff(r_stag)  # shape (N-1,)
        for i in range(n_stag - 2, -1, -1):
            S_stag[i] = S_stag[i + 1] - dSdr_basic[i + 1] * dr_stag[i]

        # Basic nodes: half-cell interpolation from adjacent staggered.
        S_basic = np.empty(n_basic)
        for i in range(1, n_basic - 1):
            S_basic[i] = S_stag[i - 1] + dSdr_basic[i] * (r_basic[i] - r_stag[i - 1])
        # Boundary extrapolation
        S_basic[0] = S_stag[0] + dSdr_basic[0] * (r_basic[0] - r_stag[0])
        half_step = dSdr_basic[-1] * (r_basic[-1] - r_stag[-1])
        S_basic[-1] = S_stag[-1] + np.minimum(half_step, 0.0)  # keeps a NaN

        return S_stag, S_basic

    @property
    def solution(self) -> OptimizeResult | None:
        """Last solve_ivp result, or ``None`` if ``solve()`` has not been
        called yet. Returning ``None`` (instead of raising
        ``AttributeError``) matters for the PROTEUS JAX dispatch path,
        where ``AragogJAXRunner`` handles the actual integration and
        the scipy ``EntropySolver`` lives only to hold Parameters / BC
        state — its ``solve()`` is never invoked, so ``_solution`` is
        never set. Callers already handle ``sol is None``.
        """
        return getattr(self, '_solution', None)

    @property
    def _state_is_extended(self) -> bool:
        """True when the state vector has more than N elements.

        - bower2018 / energy_balance: N+1 (entropy + 1 extra)
        - core_module: N+2 (entropy + dSdr_cmb + T_core), plus the
          shell temperatures of a stratified core
        - gradient: N+2 (N+1 gradients + S_surf)
        - quasi_steady: N (entropy only)
        """
        return self._core_bc in (
            'bower2018',
            'core_module',
            'energy_balance',
            'gradient',
        ) or getattr(self, '_lid_on', False)

    @property
    def entropy_staggered(self) -> npt.NDArray:
        """Entropy at staggered nodes from the solution.

        For the bower2018, energy_balance and core_module modes the
        solver state vector is longer than N; we strip the trailing
        extra rows and return only the entropy block. For gradient
        mode, we reconstruct S from the gradient state.
        """
        y = self._solution.y
        if self._core_bc == 'gradient':
            n_basic = self._n_stag + 1
            dSdr = y[:n_basic]
            S_surf_arr = y[n_basic]
            S_surf = float(S_surf_arr[-1]) if S_surf_arr.ndim > 0 else float(S_surf_arr)
            S_stag, _ = self._reconstruct_entropy(
                dSdr[:, -1] if dSdr.ndim > 1 else dSdr, S_surf
            )
            return S_stag.reshape(-1, 1) if y.ndim > 1 else S_stag
        if self._state_is_extended:
            return y[: self._n_stag]
        return y

    @property
    def temperature_staggered(self) -> npt.NDArray:
        """Temperature at staggered nodes (derived from S via EOS)."""
        y = self._solution.y
        if self._core_bc == 'gradient':
            S_stag = self.entropy_staggered
            S = S_stag[:, -1] if S_stag.ndim > 1 else S_stag
        elif self._state_is_extended:
            S = y[: self._n_stag, -1] if y.ndim > 1 else y[: self._n_stag]
        else:
            S = y[:, -1] if y.ndim > 1 else y
        if self.entropy_eos is not None:
            return self.entropy_eos.temperature(self._P_stag_flat, S)
        # const_properties: T = T_ref * exp((S - S_ref) / Cp)
        pm = self.parameters.phase_mixed
        return pm.const_T_ref * np.exp((S - pm.const_S_ref) / pm.const_Cp)

    def _build_jac_sparsity(self) -> 'scipy.sparse.spmatrix':
        """Build the Jacobian sparsity pattern for the BDF solver.

        The entropy equation couples node i to its nearest neighbours
        via the flux divergence operator. The bulk Jacobian is
        tridiagonal, extended to pentadiagonal at the boundaries
        for the 3-point d/dr extrapolation stencil.

        For the extended state modes the state vector grows by the
        trailing slots named in ``EXTRA_STATE_SLOTS`` (one for
        bower2018 and energy_balance, two for core_module) and the
        Jacobian gains one row and column per slot:

          - each extra row couples to S[0..2] (the flux-operator
            reach at the CMB), to itself, and to every other extra
            slot (core_module: dSdr_cmb follows T_core through the
            shared cooling rate)
          - rows 0 and 1 (S[0] and S[1]) gain couplings to every
            extra state via the boundary-flux feedback

        The shell temperatures of a stratified core add tridiagonal
        rows coupled to T_core; the top cell also couples with
        S[0..2] and dSdr_cmb through the CMB flux.

        With this sparsity hint scipy groups finite-difference
        perturbations by graph colouring, giving ~5 RHS evaluations
        per Jacobian instead of N+1.
        """
        from scipy.sparse import lil_matrix

        # Gradient mode: the reconstruction couples all gradients to all
        # staggered nodes, making the Jacobian dense. Use no sparsity
        # hint (scipy will do full finite-difference Jacobian).
        if (
            self._core_bc == 'gradient'
            or getattr(self, '_lid_on', False)
            or (self._rheology_enabled and self._solid_rheology().stress_closure_mode == 'lid')
        ):
            return None

        n_stag = self._n_stag
        n_core = n_stag + len(EXTRA_STATE_SLOTS.get(self._core_bc, ()))
        N = n_core + self._n_shell()

        J = lil_matrix((N, N), dtype=float)
        # Pentadiagonal block for the entropy part
        for i in range(n_stag):
            for k in range(-2, 3):
                j = i + k
                if 0 <= j < n_stag:
                    J[i, j] = 1.0

        # A superset pattern: every extra state couples to S[0..2] and to the other extra
        # states (core_module: dSdr_cmb follows T_core's cooling rate), and S[0], S[1]
        # couple back through the CMB flux.
        for extra in range(n_stag, n_core):
            J[extra, 0] = 1.0
            J[extra, 1] = 1.0
            if n_stag >= 3:
                J[extra, 2] = 1.0
            for other in range(n_stag, n_core):
                J[extra, other] = 1.0
            J[0, extra] = 1.0
            J[1, extra] = 1.0
        # Shell cells: tridiagonal, each on the core adiabat; the top cell sets the CMB flux
        # (S[0..2], dSdr_cmb). T_core's weak dependence on every cell through the layer base
        # is left out, so the coloured differences stay a handful of RHS calls.
        for i in range(n_core, N):
            for j in (i - 1, i, i + 1):
                if n_core <= j < N:
                    J[i, j] = 1.0
            J[i, n_core - 1] = 1.0
        if N > n_core:
            J[n_core - 1, n_core] = 1.0
            for row in (0, 1, n_stag, N - 1):
                for col in (0, 1, 2, n_stag, N - 2, N - 1):
                    J[row, col] = 1.0

        return J.tocsc()

    def _output_grid(self, start_time: float, end_time: float) -> npt.NDArray:
        """CVODE output times for one call: a quadratic grid, dense near the start.

        The first output time sets CVODE's initial step estimate, so the step count and the
        final state shift weakly with the grid; the core-temperature check reads these samples.
        """
        n_out = self._cvode_output_points
        if n_out > 2 and float(end_time) > float(start_time):
            x = np.linspace(0.0, 1.0, n_out) ** 2
            return float(start_time) + (float(end_time) - float(start_time)) * x
        return np.array([start_time, end_time], dtype=float)

    @staticmethod
    def _physical_trace(
        trace: tuple[npt.NDArray, npt.NDArray],
        t_ref: float,
        state_scale: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """Energy quadrature nodes in years and scaled states, strictly increasing in time.

        Distinct nondimensional times can round to the same year at large t; of each run of
        equal times the last node is kept, so the call's end state stays the last node. Nodes
        at an equal nondimensional time (the two states of a lid hand-over) are all kept.

        Parameters
        ----------
        trace : tuple of ndarray
            Nondimensional node times and states, shape (n,) and (n_state, n).
        t_ref : float
            Time scale [yr].
        state_scale : ndarray
            State scale per row (or scalar).

        Returns
        -------
        tuple of ndarray
            Node times [yr] and node states times their scale, without the state offset: the
            change from the call start of an offset row (add the offset for the state).
        """
        t = trace[0] * t_ref
        y = trace[1] * np.reshape(state_scale, (-1, 1))
        keep = np.append((np.diff(t) > 0) | (np.diff(trace[0]) == 0), True)
        return t[keep], y[:, keep]

    def _solve_cvode(
        self,
        start_time: float,
        end_time: float,
        y0: npt.NDArray,
        atol: float | npt.NDArray,
        rtol: float,
        max_step: float,
        rhs: 'Callable | None' = None,
        cvode_rhs_fn_override: 'Callable | None' = None,
        cvode_jacfn: 'Callable | None' = None,
        phi_cap_rootfn: 'Callable | None' = None,
        tspan: 'npt.NDArray | None' = None,
        keep_points_before_root: bool = False,
        lid_rootfn: 'Callable | None' = None,
        nodes=None,
        join: bool = False,
        keep_high_order: bool = False,
        temperature_scale: float = 1.0,
    ) -> 'OptimizeResult':
        """Integrate the entropy equation using SUNDIALS CVODE.

        ``lid_rootfn(t, y)`` (nondimensional) adds the hand-over root of the sub-grid lid as one
        more root component; when it ends the call, ``lid_handover`` is set on the result and
        the step-cap fields are not.

        Returns a scipy.integrate.OdeResult-compatible OptimizeResult
        so the downstream extraction code (``sol.y``, ``sol.t``,
        ``sol.status``, ``sol.nfev``, ``sol.message``) is unchanged.

        CVODE uses the same BDF family as scipy, but the C
        implementation has a modified-Newton nonlinear solver with
        cached Jacobian factorisation and adaptive order 1..5, so it
        handles the crystallisation-front phase transition without
        collapsing its step size to machine epsilon. SPIDER uses the
        same CVODE (via PETSc's TSSUNDIALS interface).

        Parameters
        ----------
        rhs : callable or None
            If provided, used as the RHS function ``rhs(t, y) -> dydt``
            instead of ``self.dSdt``. Used by ``solve()`` to pass
            the nondimensionalised RHS wrapper.
        cvode_rhs_fn_override : callable or None
            Option Z: if provided, used directly as the CVODE RHS
            callback ``rhs_fn(t, y, ydot) -> int`` (in-place signature).
            Bypasses the local rhs wrapping and the nfev counter (the
            caller is responsible for counting). Used in tandem with
            ``cvode_jacfn`` so CVODE's Newton iteration sees a
            self-consistent (RHS, Jacobian) pair.
        cvode_jacfn : callable or None
            Option Z: if provided, installed as the CVODE Jacobian
            callback so CVODE uses this analytic Jacobian instead of
            its default finite-difference approximation. Signature:
            ``jacfn(t, y, fy, J, user_data=None) -> int``.
        tspan : ndarray or None
            Output times; ``None`` uses ``_output_grid(start_time, end_time)``.
        keep_points_before_root : bool
            On a root, keep the output points reached before it; otherwise the
            result holds only the start and the root.
        nodes : object with ``add(t, y)``, optional
            Receives the nondimensional quadrature nodes of the call (see ``CallNodes``);
            without it they are collected as ``energy_trace``.
        join : bool
            The call continues the last node of ``nodes``, so its start state is not added.
        keep_high_order : bool
            Keep the highest BDF order while the steps equal ``max_step`` (see ``CVODE``).
        temperature_scale : float
            Kelvin per unit of the core temperatures in ``y0`` and ``atol``; 1 for a state in K.

        Returns
        -------
        OptimizeResult
            Without ``nodes``, also carries ``energy_trace``, the nondimensional ``(t, y)``
            quadrature nodes of the per-call energy integrals.
        """
        # CVODE calls the root function at t0, every accepted step end, every output and,
        # on a fired root, the root-search points; CallNodes keeps the increasing ones up to
        # the call end as quadrature nodes. Without a user root function a g=1 one records.
        zero_span = not (end_time > start_time)
        collapsed = False
        if tspan is None and not zero_span:
            tspan = self._output_grid(start_time, end_time)
            collapsed = tspan[1] == tspan[0]
        sink = ListSink() if nodes is None else nodes
        call = CallNodes(sink, start_time, y0, [start_time] if zero_span else tspan, not join)
        # A static initialisation succeeds. A positive span whose first output rounds
        # to the start cannot advance on this grid.
        if zero_span or collapsed:
            result = OptimizeResult()
            result.t = np.array([float(start_time)])
            result.y = np.asarray(y0, dtype=float).reshape(-1, 1)
            result.nfev = 0
            result.status = -1 if collapsed else 0
            result.message = (
                'first output time rounds to the start time'
                if collapsed
                else 'zero-span solve, returned initial state'
            )
            result.cvode_flag = int(_CV_StatusEnum.TOO_CLOSE) if collapsed else 0
            result.cvode_flag_name = _cvode_flag_name(result.cvode_flag)
            call.end(result.t, result.y)  # the start state, a merged lid among them
            if nodes is None:
                result.energy_trace = sink.arrays()
            return result

        # Wrap the RHS into the in-place (t, y, ydot) -> int signature
        # that sundials4py CVODE expects. Count RHS calls for parity
        # with scipy's sol.nfev.
        _rhs = rhs if rhs is not None else self.dSdt
        nfev_box = [0]

        if cvode_rhs_fn_override is not None:
            # Option Z: caller supplies a fully-formed CVODE RHS
            # callback (e.g. the JAX-backed rhs_fn from
            # build_jax_rhs_and_jacobian). Wrap it so we still count
            # RHS evaluations for the scipy-compatible nfev field.
            _cvode_rhs = cvode_rhs_fn_override

            def rhs_fn(t: float, y: npt.NDArray, ydot: npt.NDArray) -> int:
                rc = _cvode_rhs(t, y, ydot)
                nfev_box[0] += 1
                return rc
        else:

            def rhs_fn(t: float, y: npt.NDArray, ydot: npt.NDArray) -> int:
                ydot[:] = _rhs(t, y)
                nfev_box[0] += 1
                return 0

        # Keep the tolerance for each component of the scaled state.
        atol_cvode = (
            np.asarray(atol, dtype=float).ravel()
            if isinstance(atol, np.ndarray)
            else float(atol)
        )

        shell_atol = self._shell_atol(atol_cvode, np.size(y0), temperature_scale)
        if shell_atol is not None and cvode_jacfn is None:
            self._warn_once('shell_fd_jacobian', _SHELL_FD_WARNING)
        # Only the local, quasi-steady equations admit a banded Jacobian.
        cvode_options = {
            'rtol': float(rtol),
            'atol': atol_cvode,
            'max_steps': self._max_steps,  # per output interval (SUNDIALS mxstep)
            'order': 2,
            'max_nonlin_iters': 10,
            'max_conv_fails': 25,
            **_cvode_newton_defaults(cvode_jacfn, shell_atol),
            **getattr(self, '_cvode_newton_options', {}),
        }
        lid_nonlocal = bool(
            self._rheology_enabled and self._solid_rheology().stress_closure_mode == 'lid'
        )
        if self._core_bc == 'quasi_steady' and not lid_nonlocal and not self._n_lid:
            cvode_options['linsolver'] = 'band'
            cvode_options['lband'] = cvode_options['uband'] = min(2, len(y0) - 1)
        else:
            cvode_options['linsolver'] = 'dense'
        # max_step is only meaningful when < 1e100; otherwise CVODE
        # picks its own maximum internal step. This is the SAME
        # max_step value computed phase-aware in solve() at the
        # "Tighten max_step when ANY cell is near a phase boundary"
        # block, and applies uniformly to both the FD-Jacobian path
        # and the JAX-Jacobian (option Z) path, since both reach
        # this dispatch via _solve_cvode.
        if max_step is not None and np.isfinite(max_step):
            cvode_options['max_step_size'] = float(max_step)
            if keep_high_order:
                cvode_options['keep_high_order'] = True

        # Install the per-call ΔΦ_global cap as a SUNDIALS root
        # function. CVODE returns at the exact crossing time t* where
        # |Φ_global(t*) − Φ_global(start)| = cap, with flag
        # CV_ROOT_RETURN (=2). The result wrapper below already
        # treats flag==2 as success.
        if phi_cap_rootfn is not None:
            cvode_options['rootfn'] = phi_cap_rootfn
            cvode_options['nr_rootfns'] = int(getattr(phi_cap_rootfn, 'n_roots', 1))

        # Option Z: install the analytic Jacobian callback. When
        # provided, CVODE's Newton iteration uses this instead of the
        # default finite-difference Jacobian. Forcing the linear solver
        # to 'dense' is required because the banded solver path assumes
        # CVODE-provided FD banded Jacobian construction; a user-
        # supplied jacfn must fill a dense matrix.
        if cvode_jacfn is not None:
            cvode_options['jacfn'] = cvode_jacfn
            cvode_options['linsolver'] = 'dense'
            cvode_options.pop('lband', None)
            cvode_options.pop('uband', None)

        user_rootfn = cvode_options.get('rootfn')
        user_rootfn = getattr(user_rootfn, 'evaluate', user_rootfn)
        n_user = int(cvode_options.get('nr_rootfns', 1)) if user_rootfn is not None else 1

        bound, steps0 = self._call_bound, self._call_steps

        def rootfn(t, y, g):
            """Record accepted states and evaluate the active events."""
            call.record(t, y)
            if bound is not None:
                steps = steps0 + solver.num_steps
                if steps > bound[0]:
                    b, t0, t1, t_ref = bound
                    raise AragogStepBoundError(t0, t1, float(t) * t_ref, steps, b)
            if user_rootfn is None:
                g[0] = 1.0
                rc = 0
            else:
                rc = user_rootfn(t, y, g[:n_user] if lid_rootfn is not None else g)
            if lid_rootfn is not None:
                g[n_user] = lid_rootfn(t, y)
            return rc

        cvode_options['rootfn'] = rootfn
        cvode_options['nr_rootfns'] = n_user + (lid_rootfn is not None)

        solver = _cvode(rhs_fn, **cvode_options)
        if not hasattr(EntropySolver, '_cvode_options_logged'):
            EntropySolver._cvode_options_logged = True
            logger.info('CVODE options in use: %s', cvode_options)
        try:
            cvode_sol = solver.solve(tspan, np.asarray(y0, dtype=float).ravel())
        finally:
            self._call_steps += solver.num_steps

        cvode_info: dict | None = None
        try:
            info = solver.get_info()
            cvode_info = info
            logger.info(
                'CVODE stats: nst=%d nfe=%d nsetups=%d netf=%d '
                'order=%d last_step=%.2e cur_step=%.2e '
                'rhs_wrap=%d rhs_wrap/nst=%.1f nsetups/nst=%.2f nje=%d ncf=%d',
                info.get('NumSteps', -1),
                info.get('NumRhsEvals', -1),
                info.get('NumLinSolvSetups', -1),
                info.get('NumErrTestFails', -1),
                info.get('CurrentOrder', info.get('LastOrder', -1)),
                info.get('LastStep', float('nan')),
                info.get('CurrentStep', float('nan')),
                nfev_box[0],
                nfev_box[0] / max(int(info.get('NumSteps', 1)), 1),
                int(info.get('NumLinSolvSetups', 0)) / max(int(info.get('NumSteps', 1)), 1),
                info.get('NumJacEvals', -1),
                info.get('NumNonlinSolvConvFails', -1),
            )
        except Exception as exc:  # pragma: no cover
            logger.debug('CVODE get_info() failed: %s', exc)

        # Build a scipy-compatible result wrapper. scipy's
        # OptimizeResult attributes used downstream:
        #   .t      (1D array of internal time points)
        #   .y      (2D array, shape (n_state, n_time), final state at [:, -1])
        #   .status (0 = success, 1 = termination event, -1 = failure)
        #   .message (human-readable)
        #   .nfev   (RHS call count)
        result = OptimizeResult()
        # True internal BDF step/RHS counts from CVODE, distinct from
        # ``result.t``/``result.nfev`` below, which describe the dense
        # output grid (or the 2-point root array), not CVODE's adaptive
        # step sequence.
        # Set these only when CVODE reported both counters; otherwise
        # leave them unset so the downstream logger falls back to the
        # output-grid counts instead of printing a -1 sentinel.
        if cvode_info is not None and 'NumSteps' in cvode_info and 'NumRhsEvals' in cvode_info:
            result.cvode_nst = int(cvode_info['NumSteps'])
            result.cvode_nfe = int(cvode_info['NumRhsEvals'])
        result.cvode_roots = (cvode_info or {}).get('RootsFound')
        # When the root function fires (flag 2), ``cvode_sol.values`` holds only the outputs
        # before the root and the root is in ``cvode_sol.roots``, so the result is
        # [start, root] and ``dt_actual`` covers the integration up to the root.
        flag = int(getattr(cvode_sol, 'flag', -1))
        roots_obj = getattr(cvode_sol, 'roots', None)
        used_roots = False
        if (
            flag == 2
            and roots_obj is not None
            and getattr(roots_obj, 't', None) is not None
            and np.asarray(roots_obj.t).size > 0
        ):
            roots_t = np.asarray(roots_obj.t, dtype=float).ravel()
            roots_y = np.asarray(roots_obj.y, dtype=float)
            # ``roots.y`` is shape (n_roots_fired, n_state); take the
            # last fired root (in the rare case CVODE captured several
            # before stopping).
            if roots_y.ndim == 2:
                y_root = roots_y[-1, :]
            else:
                y_root = roots_y.ravel()
            t_root = float(roots_t[-1])
            y0_col = np.asarray(y0, dtype=float).reshape(-1, 1)
            y_root_col = np.asarray(y_root, dtype=float).reshape(-1, 1)
            result.t = np.array([float(start_time), t_root], dtype=float)
            result.y = np.concatenate((y0_col, y_root_col), axis=1)
            values = getattr(cvode_sol, 'values', None)
            if keep_points_before_root and values is not None and values.t is not None:
                t_pre = np.asarray(values.t, dtype=float).ravel()
                y_pre = np.asarray(values.y, dtype=float).reshape(t_pre.size, -1).T
                keep = t_pre < t_root
                if keep.any():
                    result.t = np.append(t_pre[keep], t_root)
                    result.y = np.concatenate((y_pre[:, keep], y_root_col), axis=1)
            used_roots = True

        if not used_roots:
            if cvode_sol.values is not None and cvode_sol.values.t is not None:
                t_arr = np.asarray(cvode_sol.values.t, dtype=float).ravel()
                y_arr = np.asarray(cvode_sol.values.y, dtype=float)
                # CVODE stores y as (n_time, n_state); scipy expects
                # (n_state, n_time).
                if y_arr.ndim == 2:
                    y_arr = y_arr.T
                else:
                    y_arr = y_arr.reshape(-1, 1)
                result.t = t_arr
                result.y = y_arr
            else:
                result.t = np.array([float(start_time)])
                result.y = np.asarray(y0, dtype=float).reshape(-1, 1)

        result.nfev = nfev_box[0]
        call.end(result.t, result.y)
        if nodes is None:
            result.energy_trace = sink.arrays()
        # CVODE calls the root function once per accepted step, so a completed call keeps
        # about one node per step.
        nst, n_nodes = int(result.get('cvode_nst', 0)), call.count
        if flag in (0, 2) and n_nodes + max(10, nst // 100) < nst:
            logger.warning('energy quadrature: %d nodes for %d CVODE steps', n_nodes, nst)
        result.message = getattr(cvode_sol, 'message', '')
        # Surface the raw CVODE flag distinctly from result.status: status
        # stays scipy-compatible (0 success, -1 failure), while these two
        # let a caller tell CV_TOO_MUCH_WORK (step budget exhausted) apart
        # from CV_CONV_FAILURE (nonlinear-solver failure).
        result.cvode_flag = flag
        result.cvode_flag_name = _cvode_flag_name(flag)
        # CVODE flag 0 = success, 2 = root found (tstop), negative = failure.
        lid_fired = flag == 2 and lid_rootfn is not None and bool(result.cvode_roots[n_user])
        if getattr(phi_cap_rootfn, 'step_cap', phi_cap_rootfn) is not None:
            # a step cap found at the same root ends the call first
            lid_fired = lid_fired and not result.cvode_roots[0]
        result.lid_handover = lid_fired
        if flag == 0 or flag == 2:
            result.status = 0
            if flag == 2 and phi_cap_rootfn is not None and not lid_fired:
                # Mark the fired cap and its margin so ``solve()`` can log
                # it after the nondim-to-physical time restoration one
                # frame up the stack, rather than the nondim time here.
                result.cap_fired = True
                result.cap_evals = int(getattr(phi_cap_rootfn, 'evals', 0))
                # ``binding_cap`` is None when the terminating rootfn call
                # raised; leave cap_label as None rather than defaulting to
                # 'phi', since that cap may not even be armed.
                result.cap_label = getattr(phi_cap_rootfn, 'binding_cap', None)
                if result.cap_label == 'temperature':
                    result.cap_value = float(phi_cap_rootfn.cap_T)
                elif result.cap_label == 'entropy':
                    result.cap_value = float(phi_cap_rootfn.cap_S)
                elif result.cap_label == 'phi':
                    result.cap_value = float(phi_cap_rootfn.cap)
                elif result.cap_label == 'eos_floor':
                    result.cap_value = float(phi_cap_rootfn.floor_level)
                result.cap_phi0 = float(phi_cap_rootfn.phi0)
        else:
            result.status = -1
            if not result.message:
                result.message = f'CVODE failed with flag {flag}'
        return result

    def _solve_cvode_segments(
        self,
        start_time: float,
        end_time: float,
        y0: npt.NDArray,
        h_at: 'Callable',
        roots_at: 'Callable',
        t_ref: float,
        h_min: float,
        max_segments: int = 10000,
        eos_s_nd_bounds: tuple[float, float] | None = None,
        lid_merge: 'Callable | None' = None,
        rate_h: 'Callable | None' = None,
        **cvode_kw,
    ) -> 'OptimizeResult':
        """Integrate one rate-cap call as CVODE segments with their own ``max_step``.

        Each segment is a new CVODE solve from the previous segment's end. A segment ends at
        the call end, at a ``_PhaseBoundarySegmentRoot`` component, or at the step cap, which
        ends the call. In a call whose first ``max_step`` is below 90 yr, a segment also ends
        where ``rate_h`` permits a longer step or needs a shorter one (``_StepLimit``). A segment
        with a raised limit keeps CVODE at its highest order (``keep_high_order``). The
        segments' trajectories and energy traces are joined. Segments starting with every entry
        at or below the solidus (``np.all(S <= S_sol)``) end where an entry passes its solidus
        (the ``solidus`` component), and they use
        ``rtol`` at most ``_SUBSOLIDUS_RTOL`` and a physical ``atol`` at most
        ``_SUBSOLIDUS_ATOL`` in the unit of each state entry (J/(kg K) for entropy, K for a
        temperature). The limits also hold after a retry loosens ``solver.rtol`` or raises
        ``_atol_sf``; tighter caller tolerances are kept. With them the sub-solidus controller
        case V3-R4 of ``docs/Validation/numerics.md`` stays inside 1.3e-4 K without the
        100 yr ``max_step`` ceiling. Other segments keep the caller's ``rtol`` and ``atol``,
        and so does the segment after ``max_segments``, which has no segment root; a lid merge
        in that segment runs one more such segment to the call end.

        Parameters
        ----------
        start_time, end_time : float
            Nondimensional call span.
        y0 : npt.NDArray
            Nondimensional start state.
        h_at : callable
            ``h_at(t, y) -> max_step`` (nondimensional).
        roots_at : callable
            ``roots_at(y, inside) -> _PhaseBoundarySegmentRoot`` anchored at
            ``y``; ``inside=None`` decides from ``y``.
        t_ref : float
            Time scale [yr] for the log.
        h_min : float
            Nondimensional ``max_step`` fallback for the segment ceiling.
        max_segments : int
            Segment ceiling; the rest of the call then runs at ``h_min``
            with only the step cap and the lid root armed (one more such
            segment after a lid merge).
        lid_merge : callable, optional
            ``lid_merge(t, y) -> y`` (nondimensional): the hand-over of the sub-grid lid,
            applied when a segment ends at the lid root (``lid_rootfn`` in ``cvode_kw``); the
            next segment starts from the merged state. Within the grid tolerance of the call end
            no segment follows, and the merged state is the end state.
        rate_h : callable, optional
            ``rate_h(t, y)``: ``h_at`` without its lower bound (nondimensional), 0 on a failure.
            Without it, ``max_step`` holds from one phase-boundary event to the next.
        **cvode_kw
            Passed to ``_solve_cvode``.

        Returns
        -------
        OptimizeResult
            As ``_solve_cvode``, plus ``segments``: ``(t [yr], trigger,
            max_step [yr])`` per segment.
        """
        grid = self._output_grid(start_time, end_time)
        cap = cvode_kw.pop('phi_cap_rootfn', None)
        t, y, inside = float(start_time), np.asarray(y0, dtype=float).ravel(), None
        ts, ys, log = [np.array([t])], [y.reshape(-1, 1)], []
        nodes = cvode_kw.pop('nodes', None)
        own_nodes = nodes is None
        if own_nodes:
            nodes = ListSink()
        joined = False
        nfev = nst = nfe = 0
        trigger = 'start'
        res = None
        keep_first = False
        atol_cap = None  # nondimensional atol limit, built once per call on first use
        limit = None
        for k in range(max_segments + 2):  # one segment more after a merge in the last
            tspan = np.concatenate(([t], grid[grid > t + 1e-12 * abs(end_time)]))
            if tspan.size < 2:
                if res is not None:  # a root at the call end: complete
                    res.cvode_flag, res.cvode_flag_name = 0, _cvode_flag_name(0)
                    break
                tspan = np.array([t, end_time])  # a call shorter than the grid tolerance
            last = k >= max_segments
            roots = None if last else roots_at(y, inside)
            inside = False if last else roots.inside
            if limit is not None and trigger == 'rate' and not last:
                h = limit.follow(t, y)
            else:
                h = h_min if last else h_at(t, y)
                if limit is not None:
                    limit.event(t, h)
                elif k == 0 and rate_h is not None and h * t_ref < 90.0:
                    limit = _StepLimit(rate_h, t, h, 100.0 / t_ref)
            if limit is not None and limit.moves and not last:
                roots.arm(limit)
            seg_kw = cvode_kw
            if isinstance(roots, _PhaseBoundarySegmentRoot) and roots.solid:
                if atol_cap is None:
                    atol_cap = self._nondim_atol(_SUBSOLIDUS_ATOL, self._build_nondim_scales())
                seg_kw = {
                    **cvode_kw,
                    'rtol': min(cvode_kw['rtol'], _SUBSOLIDUS_RTOL),
                    'atol': np.minimum(cvode_kw['atol'], atol_cap),
                }
            log.append((t * t_ref, trigger, h * t_ref))
            logger.debug(
                'rate cap segment %d: t=%.6e yr trigger=%s max_step=%.3g yr',
                k,
                t * t_ref,
                trigger,
                h * t_ref,
            )
            if k == max_segments:
                logger.warning(
                    'rate cap: %d segments in one call; max_step %.3g yr for the rest',
                    max_segments,
                    h * t_ref,
                )
            res = self._solve_cvode(
                start_time=t,
                end_time=end_time,
                y0=y,
                max_step=h,
                keep_high_order=limit is not None and limit.raised,
                phi_cap_rootfn=cap if last else roots,
                tspan=tspan,
                keep_points_before_root=True,
                nodes=nodes,
                # a later segment's first node repeats the join point, except after a merge
                join=joined and not keep_first,
                **seg_kw,
            )
            joined, keep_first = True, False
            ts.append(np.asarray(res.t, dtype=float)[1:])
            ys.append(np.asarray(res.y, dtype=float)[:, 1:])
            nfev += int(res.nfev)
            nst += int(res.get('cvode_nst', 0))
            nfe += int(res.get('cvode_nfe', 0))
            if res.status != 0 or res.cvode_flag != 2:
                break
            t, y = float(res.t[-1]), np.asarray(res.y[:, -1], dtype=float)
            if res.get('lid_handover'):
                if lid_merge is None:
                    break
                y, trigger, keep_first = lid_merge(t, y), 'lid', True
                res.lid_handover = False
                continue
            if last:
                break
            trigger = roots.fired(t, y, res.get('cvode_roots'))
            if trigger == 'cap':
                break
            for key in ('cap_fired', 'cap_evals', 'cap_label', 'cap_value', 'cap_phi0'):
                res.pop(key, None)
            if eos_s_nd_bounds is not None:
                s_nd = y[: self._n_stag]
                if not np.all(np.isfinite(s_nd)) or np.any(
                    outside_limits(s_nd, *eos_s_nd_bounds)
                ):
                    break
            if trigger == 'stiff':
                inside = not roots.inside
        res.t = np.concatenate(ts)
        res.y = np.concatenate(ys, axis=1)
        # the lid merged at the call end: no later segment holds the merged state
        if keep_first:
            res.y[:, -1] = y
            nodes.add(t, y)
        if own_nodes:
            res.energy_trace = nodes.arrays()
        res.nfev, res.cvode_nst, res.cvode_nfe, res.segments = nfev, nst, nfe, log
        logger.info(
            'rate cap: %d segment(s), nst=%d, triggers %s',
            len(log),
            nst,
            {n: sum(1 for e in log if e[1] == n) for n in {e[1] for e in log}},
        )
        return res

    def _warn_once(self, key: str, message: str, level: int = logging.WARNING) -> None:
        """Log ``message`` at ``level`` the first time ``key`` is seen by this solver."""
        if key not in self._warned:
            self._warned.add(key)
            logger.log(level, message)

    def solve(self, _floor_discard: str | None = None, _start: object = _CALL_START) -> None:
        """Run the BDF time integration of one call (see ``_solve_call``).

        A call that the CMB ledger check refuses (``CMBLedgerMissError``) at an rtol of at
        least 10 times ``_LEDGER_REPEAT_RTOL`` is solved once more from its start at that rtol,
        and the run keeps the repeat when its check ran, did not skip the call, and
        ``_repeat_keeps`` passes it: ``cmb_ledger`` then holds the repeat's terms and
        ``'repeat_of'`` the refused ones, and the solution has ``cmb_ledger_repeat`` True.
        ``_call_steps`` counts the internal steps CVODE accepts across all segments of
        this call, including a run the ledger rejects, its repeat and nested floor
        calls. An interrupted segment contributes only if the step query succeeds.

        ``_cmb_ledger_repeats`` counts the repeats started and the failed ones (an interrupt is
        not a failed one). A floor-discard solve inside a call never repeats. The solver raises
        ``CMBLedgerMissError`` if the repeat fails the keep rule, stops early or raises
        ``CMBClosureError``, ``MLTDiffusivityError`` or ``AcceptedStateRangeError``. The
        ledger error has the repeat error as both ``__cause__`` and ``__context__``.
        The repeat error has the original refusal as its ``__context__``. Any other
        error propagates unchanged. After a failed repeat, the solver
        restores the solution held at the start of the call. It keeps the rtol, ``stop_early``,
        tolerances, ledger counts, lid state vector, active flag and last lid evaluation
        of the refused attempt. ``cmb_ledger`` holds the refused terms with the repeat's
        (or None) under ``'repeat'``.

        An accepted-state range error restores the solution, initial entropy profile
        and CMB ledger counts from the start of the call, with or without a surface lid.

        With the surface lid enabled, the hand-over time records the transfer to the mesh.
        If ``solve()`` raises, including on an interrupt or a failed repeat, the solver
        restores the solution, hand-over time (yr), reference temperature of the open part
        (K) and any supplied initial lid that it held at the start of the call.

        Raises
        ------
        AcceptedStateRangeError
            When an accepted state violates a strict table limit or the rheology invariant.
        ValueError
            When the JAX CVODE factory disagrees with the initialised onset law or CMB
            rule, or uses a prescribed CMB flux with energy_balance.
        CMBLedgerMissError
            When the call misses the ledger at an rtol below 10 times the repeat rtol, or its
            repeat is not kept.
        RuntimeError
            When a refused attempt changed the start state or the call exceeds the
            limit on lid folds.
        AragogStepBoundError
            When the CVODE steps of the call, summed over its segments and its repeat, go past
            ``solver.max_steps_per_call``; the solver holds the solution of the call start.
        MLTDiffusivityError
            Outside a ledger repeat, when a finite NumPy state fails the check on
            kappa_h or kappa_c, for example if either is negative or non-finite.
            If the check fails in the energy replay of a SciPy call, the solver restores
            the solution at the start of the call. If CVODE fails for another reason,
            the energy replay logs the error.
        """
        if _start is _CALL_START:  # one step count per call, over its repeats and reruns
            self._call_steps = 0
        self._stable_line_logged = False
        start = getattr(self, '_solution', None) if _start is _CALL_START else _start
        s0 = np.copy(getattr(self, '_S0', None))
        counts = dict(self._cmb_ledger_counts)
        handover = getattr(self, '_lid_handover_time', math.nan)
        lid_reference = getattr(self, '_lid_T_m0', None)
        lid_branch = getattr(self, '_lid_side', 0), getattr(self, '_lid_seed', 0.0)
        lid_init = getattr(self, '_lid_init', None)
        try:
            try:
                self._solve_call(_floor_discard, start)
            except CMBLedgerMissError as miss:
                rtol = float(self.parameters.solver.rtol)
                # no division: a zero or NaN rtol re-raises the miss
                repeat_min = _LEDGER_REPEAT_RTOL / _LEDGER_REPEAT_MAX_RHO
                if _floor_discard is not None or not rtol >= repeat_min:
                    raise
                self._repeat_call(miss, rtol, start, s0, counts)
            else:
                if self._solution is not None:
                    self._solution.cmb_ledger_repeat = False
            if _lid_slots(self) and _start is _CALL_START and not self.stop_early:
                for age, old, new in getattr(self._solution, 'lid_events', ()):
                    logger.info('Lid fold at %.12g yr, cover %.9g to %.9g', age, old, new)
        except BaseException as exc:
            if isinstance(exc, AcceptedStateRangeError):
                self._solution = start
                self._S0 = s0
                self._cmb_ledger_counts = counts
            if _lid_slots(self):
                self._solution = start
                self._lid_handover_time = handover
                self._lid_T_m0 = lid_reference
                self._lid_side, self._lid_seed = lid_branch
                self._lid_init = lid_init
            raise

    def _repeat_call(self, miss, rtol, start, s0, counts) -> None:
        """Solve a call that the CMB ledger refused once more at ``_LEDGER_REPEAT_RTOL``.

        ``miss`` is the refusal at ``rtol``; ``start`` and ``s0`` are the solution and the state
        vector at the call start, ``counts`` the ledger counts before the call. The call counts
        once in ``_cmb_ledger_counts``: as the repeat when it passes, else as the refusal.
        """
        if not np.array_equal(getattr(self, '_S0', None), s0) or self._solution is not start:
            raise RuntimeError(
                'CMB ledger repeat: the refused call changed its start state; no repeat'
            ) from miss
        refused = {**(self.cmb_ledger or {}), 'rtol': rtol}
        held = (
            dict(self._cmb_ledger_counts),
            (self.stop_early, self._call_tol, self._lid_call_tol),
            [getattr(self, name, None) for name in _LID_DIAGNOSTICS],
        )
        self._cmb_ledger_counts.update(counts)
        self._cmb_ledger_repeats['repeated'] += 1
        self.parameters.solver.rtol = _LEDGER_REPEAT_RTOL
        self.cmb_ledger = None  # the repeat's own terms, or None when its check does not run
        try:
            self._solve_call(None, start)
            if self.stop_early:
                raise _RepeatRefused(f'stopped: {getattr(self._solution, "message", "")}')
            ledger = self.cmb_ledger
            checked = ledger is not None and not ledger.get('excluded')
            r_rep, b_rep = (ledger['r'], ledger['bound']) if checked else (math.nan, math.nan)
            b_ref = refused.get('bound', math.nan)
            if not _repeat_keeps(b_ref, r_rep, b_rep):
                reason = 'its check did not run' if not checked else f'miss {r_rep:.6g}'
                raise _RepeatRefused(
                    f'the keep rule: {reason} against 10x the bounds {b_ref:.6g} and {b_rep:.6g}'
                )
        except BaseException as err:
            self._solution, self.cmb_ledger = start, {**refused, 'repeat': self.cmb_ledger}
            self._cmb_ledger_counts.update(held[0])
            self.stop_early, self._call_tol, self._lid_call_tol = held[1]
            for name, value in zip(_LID_DIAGNOSTICS, held[2]):
                setattr(self, name, value)
            if not isinstance(err, Exception) or isinstance(err, AragogStepBoundError):
                raise  # an interrupt or the step bound: the state is restored, not counted
            self._cmb_ledger_repeats['failed'] += 1
            outcome = f'failed ({err if isinstance(err, _RepeatRefused) else repr(err)})'
            self._log_repeat(refused, outcome)
            if not isinstance(err, _REPEAT_FAULTS):
                raise
            raise CMBLedgerMissError(
                f'{miss}; the repeat at rtol {_LEDGER_REPEAT_RTOL:g} {outcome}'
            ) from err
        finally:
            self.parameters.solver.rtol = rtol
        self.cmb_ledger = {**self.cmb_ledger, 'repeat_of': refused}
        self._solution.cmb_ledger_repeat = True
        self._log_repeat(refused, f'passed (miss {r_rep:.6g}, bound {b_rep:.6g})')

    def _log_repeat(self, refused: dict, outcome: str) -> None:
        """Log one line for a repeat of a refused call: the refused terms and the outcome."""
        logger.warning(
            'EntropySolver: CMB ledger miss %.6g above 10x the bound %.6g at rtol %.3g in the '
            'call to t = %.6e yr; the repeat at rtol %.3g %s; %d repeat(s), %d failed',
            refused.get('r', math.nan),
            refused.get('bound', math.nan),
            refused['rtol'],
            float(self.parameters.solver.end_time),
            _LEDGER_REPEAT_RTOL,
            outcome,
            self._cmb_ledger_repeats['repeated'],
            self._cmb_ledger_repeats['failed'],
        )

    def _solve_call(self, _floor_discard: str | None, last_accepted: object) -> None:
        """Run the BDF time integration of one call.

        A successful call stores the result of ``_compute_step_energy_integrals`` in
        ``energy_integrals``. A failed call stores NaN for each entry.
        With the rheology off, a call that leaves the EOS tables fails with status -1
        (see ``_eos_table_failure``), or raises ``AcceptedStateRangeError`` with
        ``strict_accepted_range`` on. ``_floor_discard`` (internal) refuses the call with that
        warning: a call whose floor root returns a state below the EOS table, or stops at the
        call start, is solved again this way, so it returns its start state; a lid trigger
        already passed at the call start still merges, so that state then holds the merged lid.
        ``last_accepted`` is the solution held at the call start, passed on to that solve.
        """
        wall_start = time.perf_counter()
        self._eos_domain_prepare()
        self.cmb_ledger = None
        s0 = getattr(self, '_S0', None)
        if _lid_slots(self) and s0 is not None and s0.size == self._n_core_state() + 2:
            # a lid set after the entropy reaches the start unchecked: check the state it holds
            self._check_lid_start(float(s0[self._n_stag - 1]), s0[-2:], s0[: self._n_stag])
            if self._lid_mush and s0[-2] == 0.0:
                self._warn_once(
                    'lid_start_handed_over',
                    'sub-grid lid: this state has no lid, because the lid was handed over to the '
                    'mesh before; the run goes on without one, and its surface heat flux can be '
                    'several times too low until the crust is thicker than the top cell',
                )
        if _lid_slots(self):  # the time belongs to the start: an earlier call may have merged
            self._lid_handover_time = getattr(self, '_lid_start_handover_time', float('nan'))
        self._lid_init = None
        self._sync_top_node()  # the EOS may have changed since the reset
        self._refresh_surface_temperature()
        bc_s = self.evaluator.boundary_conditions._settings
        check_lid_surface(
            self._outer_bc_kind,
            self._lid_mush,
            bc_s.surface_temperature,
            bc_s.lid_surface_flux_cap,
            bc_s.lid_surface_flux_slope,
            open_part_of(bc_s),
            bc_s.open_surface_range,
        )
        check_surface_temperature(bc_s.surface_temperature)
        self._lid_T_m0 = None
        given = self._S0
        try:
            if _lid_slots(self):  # the step limits and the integration read the fitted start
                self._S0 = self._prepare_lid_start(given)
            self._integrate_call(wall_start, _floor_discard, last_accepted)
        finally:
            self._S0 = given

    def _integrate_call(
        self, wall_start: float, _floor_discard: str | None, last_accepted: object
    ) -> None:
        """Integrate the call from ``_S0`` and store its solution and energy integrals; the
        arguments are those of :meth:`_solve_call`, with its wall-clock start [s]."""
        start_time = self.parameters.solver.start_time
        end_time = self.parameters.solver.end_time
        # Absolute tolerance floor (1e-8) matches SPIDER's atol=rtol.
        # Tight tolerance is necessary to resolve the crystallisation
        # front and prevent cumulative integration error during long
        # solidification runs.
        atol_base = max(self.parameters.solver.atol, 1.0e-8)
        if self.parameters.solver.atol < 1.0e-8:
            self._warn_once(
                'atol_floor',
                f'solver atol {self.parameters.solver.atol:.3e} is below the floor 1e-8; '
                'it is raised to 1e-8 before the scale factors of the call',
            )
        rtol = self.parameters.solver.rtol

        def hand_over(t, y):
            """Merge the lid of the state ``y`` into the top cell at time ``t`` [yr]."""
            y_new, resid = self._lid_merge(y)
            self._lid_handover_time = float(t)
            logger.info(
                'sub-grid lid handed over to the mesh at t=%.6e yr (merge residual %.2e)',
                t,
                resid,
            )
            return y_new

        # A trigger passed before the call: hand over now, so that every start value below
        # (tolerance, step limits, EOS floor) is that of the merged state.
        y_start = self._S0
        lid_hands_over = (
            self._n_lid
            and not self._lid_mush
            and (self._lid_handover_armed() or self._lid_rheo is None)
        )
        if lid_hands_over and self._lid_root_value(start_time, y_start) >= 0.0:
            y_start = hand_over(start_time, y_start)

        # Phase-aware atol: tight during crystallization, relaxed by 10 when fully solid
        # (sub-solidus rate-cap segments clamp it again, see _solve_cvode_segments).
        try:
            n_stag = self._n_stag
            if self._core_bc == 'gradient':
                # Gradient mode: reconstruct S to compute phi0
                n_basic = n_stag + 1
                dSdr0 = y_start[:n_basic]
                S_surf0 = float(y_start[n_basic])
                S0_block, _ = self._reconstruct_entropy(dSdr0, S_surf0)
            elif self._state_is_extended:
                S0_block = y_start[:n_stag]
            else:
                S0_block = y_start
            phi0 = float(
                np.asarray(self.entropy_eos.melt_fraction(self._P_stag_flat, S0_block)).mean()
            )
            phi0 = max(0.0, min(1.0, phi0))
        except Exception:
            phi0 = 1.0

        if phi0 > 0.01:
            atol_scale = 1.0
            max_step = 100.0  # years
        else:
            atol_scale = 10.0
            max_step = np.inf

        # Step-cap anchor of the root or event, None when no cap is armed (the floor arms the
        # root without it); set here for the paths without an EOS, such as const_properties.
        phi_cap_anchor = None
        floor, floor_refused = None, False
        rate_mode = False

        # Runs whenever the entropy EOS is loaded: the T and S caps stay armed in the deep solid,
        # where the phi cap is blind. A cell within the margin of a boundary or in the mushy band
        # tightens max_step: 1 yr for 'fixed', CVODE segments for 'rate'.
        if self.entropy_eos is not None:
            entropy_margin = _resolve_entropy_margin(
                getattr(self.parameters.energy, 'phase_boundary_entropy_margin', None)
            )
            # S0_block is staggered (length n_stag). For per-cell
            # phase-boundary check we use the staggered S directly
            # against the staggered-pressure phase boundaries.
            P_stag = self._P_stag_flat
            S_liq_stag = np.asarray(self.entropy_eos.liquidus_entropy(P_stag)).ravel()
            S_sol_stag = np.asarray(self.entropy_eos.solidus_entropy(P_stag)).ravel()
            S_arr_stag = np.asarray(S0_block).ravel()
            margin_to_liq = S_arr_stag - S_liq_stag  # > 0 means above liquidus
            margin_to_sol = S_arr_stag - S_sol_stag  # > 0 means above solidus
            near_liq = np.any(np.abs(margin_to_liq) < entropy_margin)
            near_sol = np.any(np.abs(margin_to_sol) < entropy_margin)
            in_mushy = np.any((margin_to_liq < 0.0) & (margin_to_sol > 0.0))
            # Keep the original CMB-only check too as a backstop
            P_cmb = float(self._P_basic_flat[0])
            S_liq = float(self.entropy_eos.liquidus_entropy(np.array([P_cmb])).item())
            S_sol = float(self.entropy_eos.solidus_entropy(np.array([P_cmb])).item())
            S0_block_cmb = float(S0_block[0])
            cap_set = getattr(self.parameters.energy, 'phase_boundary_cap', None)
            cap_mode = cap_set or 'rate'
            # Staggered cells plus the CMB cell at the CMB-pressure boundaries.
            rate_liq = np.append(S_liq_stag, S_liq)
            rate_sol = np.append(S_sol_stag, S_sol)
            w = float(self.state.phase_basic._matprop_smooth_width)  # as the evaluator uses
            rate_delta = max(3.0 * w * float(np.max(rate_liq - rate_sol)), _RATE_CAP_MIN_DELTA)
            use_cvode = (
                getattr(self.parameters.energy, 'solver_method', 'cvode') == 'cvode'
                and _CVODE_AVAILABLE
            )
            segment_margin = _segment_arming_margin(
                entropy_margin, rate_delta, cap_mode, self._core_bc, use_cvode
            )

            def clamps(margin):
                return _phase_boundary_max_step_clamp(
                    np.any(np.abs(margin_to_liq) < margin),
                    np.any(np.abs(margin_to_sol) < margin),
                    in_mushy,
                    cmb_margin_to_liq=S0_block_cmb - S_liq,
                    cmb_margin_to_sol=S0_block_cmb - S_sol,
                    entropy_margin=margin,
                )

            if clamps(entropy_margin) or (
                segment_margin > entropy_margin and clamps(segment_margin)
            ):
                rate_mode = cap_mode == 'rate' and self._core_bc != 'gradient'
                max_step = 1.0
                if cap_mode == 'rate' and not rate_mode:
                    self._warn_once(
                        'gradient',
                        'phase_boundary_cap="rate" is not used by the gradient core; '
                        'max_step 1 yr',
                        logging.WARNING if cap_set else logging.INFO,
                    )

            # Per-call step caps as a SUNDIALS root function. Build the
            # anchor metadata here (per-cell melt fraction, temperature and
            # entropy at solve entry); the rootfn instance is constructed
            # below once the nondim state_scale is known. CVODE returns at
            # the exact time the tightest active cap is reached, enforced by
            # the integrator's own trajectory rather than a start-time rate
            # estimate. The per-cell melt-fraction term catches a deep cell
            # crossing the two-phase window in one step (a negligible move in
            # the global mean but the source of the crystallisation-onset
            # core-temperature jump). The melt-fraction derivative saturates
            # once a cell is fully solid, so it cannot bound the temperature
            # drop on the solid adiabat just below the solidus; the optional
            # temperature and entropy caps bound |ΔT| and |ΔS| per cell
            # directly. All armed caps share one rootfn (g is the minimum
            # margin). Armed as soon as any cell is inside, near, or below the
            # two-phase window so the caps stay active through the solid
            # adiabat. The caps are skipped in gradient core_bc mode, where the
            # state vector holds entropy gradients rather than entropies and
            # the per-cell EOS lookups would be dimensionally meaningless.
            phi_step_cap = _resolve_step_cap(
                getattr(self.parameters.energy, 'phi_step_cap', None)
            )
            temp_step_cap = _resolve_step_cap(
                getattr(self.parameters.energy, 'temperature_step_cap', None)
            )
            entropy_step_cap = _resolve_step_cap(
                getattr(self.parameters.energy, 'entropy_step_cap', None)
            )
            any_cap = phi_step_cap > 0.0 or temp_step_cap > 0.0 or entropy_step_cap > 0.0
            below_solidus = bool(np.any(margin_to_sol < 0.0))
            gradient_mode = getattr(self, '_core_bc', None) == 'gradient'
            if gradient_mode and any_cap:
                logger.info('step caps are not supported in gradient core_bc mode; not armed')
            if (
                any_cap
                and not gradient_mode
                and (near_liq or near_sol or in_mushy or below_solidus)
            ):
                try:
                    phi_stag_init = np.asarray(
                        self.entropy_eos.melt_fraction(self._P_stag_flat, S_arr_stag)
                    ).ravel()
                    if self._n_lid:
                        phi0_global = _mantle_melt_fraction(
                            self._mass_flat / np.sum(self._mass_flat),
                            phi_stag_init,
                            float(y_start[-2]) / self._lid_full,
                        )
                    else:
                        phi0_global = float(np.average(phi_stag_init, weights=self._mass_flat))
                    T0_stag_init = None
                    if temp_step_cap > 0.0:
                        T0_stag_init = np.asarray(
                            self.entropy_eos.temperature(self._P_stag_flat, S_arr_stag)
                        ).ravel()
                    phi_cap_anchor = {
                        'cap_phi': phi_step_cap,
                        'phi0_global': phi0_global,
                        'phi0_cell': phi_stag_init,
                        'cap_T': temp_step_cap,
                        'T0_cell': T0_stag_init,
                        'cap_S': entropy_step_cap,
                        'S0_cell': S_arr_stag.copy(),
                    }
                    logger.debug(
                        'step caps armed (CVODE rootfn): phi=%.3g, T=%.3g K, S=%.3g '
                        'J/kg/K (global Φ0=%.4f)',
                        phi_step_cap,
                        temp_step_cap,
                        entropy_step_cap,
                        phi0_global,
                    )
                except Exception as exc:
                    logger.warning(
                        'step-cap rootfn anchor failed (%s); proceeding without cap',
                        exc,
                    )

            # EOS floor: a root ends the call at S_min + m, or S_min + m/2 for a start below
            # S_min + m; closer starts are decided by _floor_start_level.
            floor_margin = _resolve_step_cap(
                getattr(self.parameters.energy, 'eos_floor_margin', EOS_FLOOR_MARGIN_DEFAULT)
            )
            S_tab = float(self.entropy_eos.S_min)
            if floor_margin >= float(self.entropy_eos.S_max) - S_tab:
                raise ValueError(
                    f'eos_floor_margin {floor_margin!r} J/kg/K must be below the entropy '
                    f'span of the EOS tables, {float(self.entropy_eos.S_max) - S_tab!r}'
                )
            if _floor_discard is not None:
                floor_refused, end_time = True, start_time
                logger.warning(_floor_discard)
            elif floor_margin > 0.0 and not gradient_mode and end_time > start_time:
                floor_w = self._top_node_weights()
                level, refuse = _floor_start_level(
                    floor_w,
                    S_arr_stag,
                    lambda: np.ravel(self._dSdt_single(start_time, y_start))[: self._n_stag],
                    S_tab,
                    floor_margin,
                    end_time - start_time,
                )
                if level is not None:
                    floor = dict(
                        floor_weights=floor_w, floor_level=level, floor_margin=floor_margin
                    )
                elif refuse:
                    floor_refused, end_time = True, start_time
                    s_floor = _floor_entropy(floor_w, S_arr_stag)
                    band, half = 2.0e-6 * floor_margin, 0.5 * (s_floor + S_tab)
                    if s_floor <= S_tab:
                        why = 'at or below the table minimum'
                    elif s_floor <= S_tab + band and not S_tab < half < s_floor:
                        why = 'no level fits between it and the table minimum'
                    elif s_floor <= S_tab + band:
                        why = f'counts as at the table minimum (within {band:.2g} J/kg/K) and falls'
                    else:
                        why = (
                            f'at most {0.5 * floor_margin:.1f} J/kg/K above it, falls too fast'
                        )
                    logger.warning(
                        'EOS floor: entropy %.9g J/kg/K at the call start, %+.3e J/kg/K from the '
                        'table minimum %.9g J/kg/K, %s; the call does not advance',
                        s_floor,
                        s_floor - S_tab,
                        S_tab,
                        why,
                    )

        # External per-call atol scale factor (PROTEUS retry ladder
        # opts in by setting solver._atol_sf before solve()). Default
        # 1.0 leaves behaviour unchanged for callers that don't set it.
        atol_sf_external = float(getattr(self, '_atol_sf', 1.0))
        atol = atol_base * atol_scale * atol_sf_external
        self._lid_call_tol = (float(atol), float(rtol))
        self._call_tol = (atol, rtol)  # physical per-slot tolerances, for the core heat scale

        logger.info(
            'EntropySolver: integrating from %.2e to %.2e yr '
            '(Phi_init=%.3f, atol_scale=%.1fx, atol_sf=%.1fx, atol=%.2e, rtol=%.2e)',
            start_time,
            end_time,
            phi0,
            atol_scale,
            atol_sf_external,
            atol,
            rtol,
        )

        # ── Nondimensionalise state, time, and tolerances ──
        # All state components become O(1) after dividing by their
        # reference scales, so scalar atol works uniformly and the
        # BDF solver no longer needs to resolve 9+ significant digits
        # on an O(1000) state variable. The physics code in
        # _dSdt_single stays in physical units; only the solver
        # interface scales in and out.
        # NonDimScales is the single source of truth for nondim
        # scaling, consumed by both the scipy/CVODE wrapper here and
        # the JAX factory. ``__post_init__`` enforces the contract
        # ``rhs_scale = t_ref / state_scale``.
        scales = self._build_nondim_scales()
        _offset = scales.state_offset
        S_ref = self._S_ref
        t_ref = scales.t_ref
        n_s = self._n_stag
        _state_scale = scales.state_scale
        _rhs_scale = scales.rhs_scale

        S0_nd = (y_start - _offset) / _state_scale
        start_nd = start_time / t_ref
        end_nd = end_time / t_ref
        max_step_nd = max_step / t_ref if np.isfinite(max_step) else max_step

        # Per-component atol in nondim units. Each state component
        # has its own nondim scale (S_ref for entropy, dSdr_ref for
        # dSdr_cmb in energy_balance mode, dSdr_ref for all gradient
        # components in gradient mode). Dividing atol by _state_scale
        # element-wise gives the same physical tolerance on every
        # component, regardless of its nondim scale. A scalar
        # atol_nd = atol/S_ref would force ~10^8x tighter physical
        # tolerance on dSdr_cmb, choking the step size and
        # suppressing the entropy cooling rate enough to prevent
        # solidification.
        atol_nd = self._nondim_atol(atol, scales)

        def _rhs_nondim(t_nd, y_nd):
            """Nondim wrapper: scale state to physical, call physics, scale RHS back."""
            dydt_phys = self._dSdt_single(
                t_nd * t_ref,
                y_nd * _state_scale + _offset,
            )
            return dydt_phys * _rhs_scale

        logger.info(
            'Nondimensionalisation: S_ref=%.3f t_ref=%.3e yr '
            'atol_nd min/max=[%.2e, %.2e] S0_nd range [%.4f, %.4f]',
            S_ref,
            t_ref,
            float(np.min(atol_nd)),
            float(np.max(atol_nd)),
            S0_nd[:n_s].min(),
            S0_nd[:n_s].max(),
        )

        # BDF integration with phase-aware max_step constraint.
        jac_sparsity = self._build_jac_sparsity()

        # Hand-over root of the sub-grid lid (nondimensional): the stagnant-lid isotherm of the
        # 'lid' closure, or the solidus of the top cell without the solid rheology.
        lid_g = folds = None
        if self._n_lid and self._lid_mush and y_start[-2] and self._lid_open_part() is not None:
            lid_g = folds = LidEvents(self, scales)
            folds.start(start_nd, S0_nd)
        elif lid_hands_over:

            def lid_g(t_nd, y_nd):
                return self._lid_root_value(t_nd * t_ref, y_nd * _state_scale + _offset)

            def lid_merge_nd(t_nd, y_nd):
                y_new = hand_over(t_nd * t_ref, y_nd * _state_scale + _offset)
                return (y_new - _offset) / _state_scale

        # ── melt-fraction cap rootfn / event construction ──
        # Build the SUNDIALS rootfn (CVODE path) and the equivalent
        # solve_ivp event (scipy fallback) only when the cap is armed.
        # Both consume nondim ``y`` and rescale via ``_state_scale``
        # before reading the EOS. The phase-boundary max_step=1 yr
        # clamp set above is preserved; the cap is an ADDITIONAL
        # guardrail anchored at the per-cell and global melt fractions at
        # solve entry.
        events = None
        phi_cap_rootfn = None
        if phi_cap_anchor is not None or floor is not None:
            a = phi_cap_anchor or {}
            try:
                cap_kw = dict(
                    eos=self.entropy_eos,
                    P_stag=self._P_stag_flat,
                    cell_mass=self._mass_flat,
                    n_stag=self._n_stag,
                    phi0_global=a.get('phi0_global', 0.0),
                    cap=a.get('cap_phi', 0.0),
                    state_scale=_state_scale,
                    phi0_per_cell=a.get('phi0_cell'),
                    cap_temperature=a.get('cap_T', 0.0),
                    T0_per_cell=a.get('T0_cell'),
                    cap_entropy=a.get('cap_S', 0.0),
                    S0_per_cell=a.get('S0_cell'),
                    lid_full=self._lid_full if self._n_lid else math.inf,
                    **(floor or {}),
                )
                phi_cap_rootfn = _PhiCapRootFunction(**cap_kw)
                events = [_phi_cap_event_factory(**cap_kw)]
            except Exception as exc:
                logger.warning(
                    'step-cap rootfn instantiation failed (%s); integrating without cap',
                    exc,
                )
                phi_cap_rootfn = None
                events = None

        solver_method = getattr(self.parameters.energy, 'solver_method', 'cvode')
        if solver_method == 'cvode' and not _CVODE_AVAILABLE:
            logger.warning(
                'EntropySolver: sundials4py cannot be imported (%s); falling back to scipy Radau. '
                'Install sundials4py==7.9.0. Linux ARM64 has no PyPI wheel.',
                _CVODE_IMPORT_ERROR,
            )
        use_cvode = solver_method == 'cvode' and _CVODE_AVAILABLE
        self._cvode_step_powers_batch = self._cvode_lid_weights_batch = None
        stream = self._energy_stream(scales, floor) if use_cvode or folds is not None else None
        if use_cvode:
            # Build JAX-derived CVODE callbacks when the factory is registered
            # and use_jax_jacobian is active. Callbacks reuse cached functions.
            cvode_rhs_override = None
            cvode_jacfn = None
            use_jax_jac = (
                getattr(self.parameters.energy, 'use_jax_jacobian', False)
                and self._jax_cvode_factory is not None
            )
            if use_jax_jac:
                if self._core_bc == 'energy_balance' and self._inner_bc_kind == 2:
                    raise ValueError(
                        'JAX energy_balance does not support a prescribed CMB flux '
                        '(inner_boundary_condition = 2). Set use_jax_jacobian = false.'
                    )
                try:
                    # Pass the NonDimScales instance, which bundles
                    # the internal nondim contract.
                    cvode_rhs_override, cvode_jacfn = self._jax_cvode_factory(
                        scales,
                        self._core_bc,
                    )
                except LidFactoryMismatch as exc:
                    raise ValueError(f'JAX CVODE factory: {exc}') from exc
                except UnsupportedCoreBCError as exc:
                    logger.warning(
                        'EntropySolver: JAX CVODE factory failed (%s); '
                        'falling back to numpy RHS + FD Jacobian',
                        exc,
                    )
                    cvode_rhs_override = None
                    cvode_jacfn = None
                if cvode_rhs_override is not None:
                    self._check_jax_factory_rheology(
                        cvode_rhs_override, require_when_enabled=True
                    )
                    self._check_jax_factory_width(cvode_rhs_override)
                    if bool(self._n_lid) != bool(getattr(cvode_rhs_override, 'lid', False)):
                        raise ValueError(
                            'JAX CVODE factory: its right-hand side and the solver disagree '
                            'on the sub-grid lid; build it with lid_params='
                            'solver.jax_lid_params() when subgrid_lid is on, else lid_params=None'
                        )
                    self._cvode_step_powers_batch = getattr(
                        cvode_rhs_override, 'step_powers', None
                    )
                    self._cvode_lid_weights_batch = getattr(
                        cvode_rhs_override, 'lid_weights', None
                    )
                    logger.info(
                        'EntropySolver: option Z active '
                        '(JAX analytic Jacobian + JAX RHS via sundials4py)'
                    )

            if cvode_rhs_override is None:
                logger.info('EntropySolver: using CVODE (solver_method=cvode)')
            cvode_kw = dict(
                atol=atol_nd,
                rtol=rtol,
                rhs=_rhs_nondim,
                cvode_rhs_fn_override=cvode_rhs_override,
                cvode_jacfn=cvode_jacfn,
                phi_cap_rootfn=phi_cap_rootfn,
                temperature_scale=self._T_ref,
            )
            spans = end_time > start_time
            D = self.state._convective_threshold
            if spans and D > 0.0:
                self._warn_once(
                    'threshold',
                    f'convective_threshold {D:.1e} > 0: kappa_h jumps at dS/dr = 0, which can '
                    'stall CVODE at a node whose gradient stays near 0, also at rtol 1e-8; '
                    'see the heat transport docs',
                )
            if spans and rtol > _CVODE_TOL_LIMIT:
                atol_cfg = self.parameters.solver.atol
                loose = atol_cfg > _CVODE_TOL_LIMIT and self._core_bc == 'energy_balance'
                note = (
                    f'; the configured solver.atol {atol_cfg:.1e} adds to this' if loose else ''
                )
                w = self.state._mlt_switch_width
                risk = (
                    f' with mlt_switch_width {w:.1e}: no lock rate is measured above rtol 1e-8 for '
                    'this width (the counts in the solver tuning docs are for the hard switch)'
                    if w > 0.0
                    else ': with the hard switch (mlt_switch_width = 0) an rtol above 1e-8 can '
                    'lock CVODE at the convective switch (convective mask and kappa_h floor; in '
                    'test runs at convective_threshold = 0 with atol = rtol and the initial '
                    'entropy drawn per run: 12 of 1133 at 1e-6, 0 of 1026 at 1e-8, and 0 of 80 '
                    'at 1e-5 but about 12 times more RHS evaluations than at 1e-8; see the '
                    'solver tuning docs)'
                )
                self._warn_once(
                    'cvode_tol',
                    f'CVODE at solver.rtol {rtol:.1e}{risk}{note}. '
                    'Use 1e-8, the Aragog default, for rtol and atol',
                )
            bound = self.parameters.solver.max_steps_per_call
            if spans and self._max_steps >= bound:
                self._warn_once(
                    'max_steps_bound',
                    f'max_steps {self._max_steps} per output interval is at or above '
                    f'max_steps_per_call {bound}: one output interval can use the whole bound of '
                    'the call. At equal limits CVODE can stop before the call bound is exceeded',
                )
            self._call_bound = (bound, start_time, end_time, t_ref)
            if rate_mode:
                if spans and rtol > _RATE_CAP_RTOL_LIMIT:
                    self._warn_once(
                        'rtol',
                        f'phase_boundary_cap="rate" at rtol {rtol:.1e}: its accuracy is measured '
                        'at rtol 1e-8',
                    )

                def _rate_h(t_nd, y_nd, lowest=1.0):
                    """Rate cap of a state [t_ref], at least ``lowest`` [yr]."""
                    try:
                        y = np.asarray(y_nd, dtype=float) * _state_scale + _offset
                        S = y[:n_s]
                        dSdt = np.asarray(self._dSdt_single(t_nd * t_ref, y)).ravel()[:n_s]
                        h = _rate_phase_boundary_max_step(
                            np.append(S, S[0]),
                            np.append(dSdt, dSdt[0]),
                            rate_liq,
                            rate_sol,
                            np.append(self._mass_flat, 0.0),
                            rate_delta,
                            bounds=(0.0, 100.0),
                        )
                        if not h > 0.0:
                            raise ValueError('no finite rate')
                        h = max(h, lowest)
                    except _RHS_FAULTS:
                        raise
                    except Exception as exc:
                        failed = f'rate cap: dS/dt evaluation failed ({exc}); max_step '
                        if lowest:
                            logger.warning(failed + '1 yr')
                        else:  # read at every step of a raised limit
                            self._warn_once('rate_between', failed + 'not raised')
                        h = lowest
                    return h / t_ref

                def _rate_h_between(t_nd, y_nd):
                    """Rate cap without its lower bound; keeps the lid diagnostics of the solver."""
                    lid = {n: v for n, v in vars(self).items() if n in _LID_DIAGNOSTICS}
                    try:
                        return _rate_h(t_nd, y_nd, lowest=0.0)
                    finally:
                        vars(self).update(lid)

                def _rate_roots(y_nd, inside):
                    return _PhaseBoundarySegmentRoot(
                        rate_liq,
                        rate_sol,
                        y_nd,
                        rate_delta,
                        inside,
                        _state_scale,
                        n_s,
                        cap=phi_cap_rootfn,
                    )

                eos_seg = getattr(self, 'entropy_eos', None)
                eos_s_nd_bounds = None
                if (
                    self._rheology_enabled
                    and eos_seg is not None
                    and not getattr(self.parameters.phase_mixed, 'const_properties', False)
                    and self._core_bc != 'gradient'
                    and getattr(eos_seg, 'S_min', None) is not None
                    and getattr(eos_seg, 'S_max', None) is not None
                ):
                    s_scale = float(_state_scale[0])
                    eos_s_nd_bounds = (
                        float(eos_seg.S_min) / s_scale,
                        float(eos_seg.S_max) / s_scale,
                    )

                def _run(t0_nd, y0_nd):
                    """Advance through changes of the step limit up to the next lid event."""
                    return self._solve_cvode_segments(
                        nodes=stream.nodes,
                        start_time=t0_nd,
                        end_time=end_nd,
                        y0=y0_nd,
                        h_at=_rate_h,
                        roots_at=_rate_roots,
                        t_ref=t_ref,
                        h_min=1.0 / t_ref,
                        eos_s_nd_bounds=eos_s_nd_bounds,
                        lid_merge=lid_merge_nd if lid_hands_over else None,
                        rate_h=_rate_h_between,
                        lid_rootfn=lid_g,
                        **cvode_kw,
                    )
            else:

                def _run(t0_nd, y0_nd):
                    return self._solve_cvode(
                        start_time=t0_nd,
                        end_time=end_nd,
                        y0=y0_nd,
                        max_step=max_step_nd,
                        lid_rootfn=lid_g,
                        keep_points_before_root=lid_g is not None,
                        nodes=stream.nodes,
                        **cvode_kw,
                    )

            def refresh_branch():
                """Refresh the Jacobian and the heat integral after a change of cover."""
                if cvode_rhs_override is None:
                    return
                rhs, jac = self._jax_cvode_factory(scales, self._core_bc)
                cvode_kw.update(cvode_rhs_fn_override=rhs, cvode_jacfn=jac)
                self._cvode_step_powers_batch = getattr(rhs, 'step_powers', None)
                self._cvode_lid_weights_batch = getattr(rhs, 'lid_weights', None)
                if stream.quad.batch_fn is not None:
                    stream.quad.batch_fn = self._cvode_step_powers_batch

            with self._held_on_fault(last_accepted):
                if folds is not None:
                    self._solution = folds.advance(
                        _run, start_nd, S0_nd, end_nd, stream.nodes, refresh_branch
                    )
                else:
                    self._solution = _run(start_nd, S0_nd)
                    if self._solution.get('lid_handover'):

                        def _run_rest(t0_nd, y0_nd):
                            # too close to the end for a step: a zero-span solve keeps y0_nd
                            left = end_nd - t0_nd > 1e-12 * abs(end_nd)
                            return _run(t0_nd if left else end_nd, y0_nd)

                        self._solution = self._lid_handover(
                            self._solution, _run_rest, lid_merge_nd
                        )
            stream.nodes.close()
            if stream.nodes.n:  # the nodes went to the stream
                self._solution.pop('energy_trace', None)
            else:  # a zero-span call: the result points are the nodes
                stream = None
        else:
            shell = self._core_shell() is not None
            if shell and solver_method == 'radau':
                raise ValueError(
                    "a stratified core_module needs solver_method 'cvode' or 'bdf': Radau "
                    'takes minutes per call on the stiff mixing of the resolved shell'
                )
            method = 'BDF' if solver_method == 'bdf' or shell else 'Radau'
            logger.info('EntropySolver: using scipy %s', method)
            if rate_mode:
                self._warn_once(
                    'scipy',
                    'phase_boundary_cap="rate" needs CVODE; max_step 1 yr with scipy',
                    logging.WARNING if cap_set else logging.INFO,
                )
            all_events = events
            if lid_g is not None:
                lid_g.terminal, lid_g.direction = True, 1
                all_events = [*(events or []), lid_g]

            def _run(t0_nd, y0_nd):
                res = solve_ivp(
                    _rhs_nondim,
                    (t0_nd, end_nd),
                    y0_nd,
                    method=method,
                    vectorized=False,
                    dense_output=False,
                    atol=atol_nd,
                    rtol=rtol,
                    jac_sparsity=jac_sparsity,
                    max_step=max_step_nd,
                    events=all_events,
                )
                res.lid_handover = bool(
                    lid_g is not None and res.status == 1 and res.t_events[-1].size
                )
                if res.lid_handover:
                    res.status = 0
                if folds is not None:
                    for t, y in zip(res.t, res.y.T, strict=True):
                        stream.nodes.add(t, y)
                return res

            with self._held_on_fault(last_accepted):
                if folds is not None:
                    self._solution = folds.advance(_run, start_nd, S0_nd, end_nd, stream.nodes)
                else:
                    self._solution = _run(start_nd, S0_nd)
                    if self._solution.lid_handover:
                        self._solution = self._lid_handover(self._solution, _run, lid_merge_nd)

        # ── Restore physical units ──
        sol = self._solution
        if sol.t is not None:
            sol.t = np.asarray(sol.t, dtype=float) * t_ref
        if sol.y is not None:
            sol_y = np.asarray(sol.y, dtype=float)
            if sol_y.ndim == 2:
                sol.energy_change = sol_y * _state_scale[:, np.newaxis]
                sol.y = sol.energy_change + _offset[:, np.newaxis]
            else:
                sol.y = sol_y * _state_scale + _offset
        trace = sol.get('energy_trace')
        if trace is not None:
            # the integrated temperatures without their start offset, for the core heat change
            t_trace, sol.energy_change = self._physical_trace(trace, t_ref, _state_scale)
            sol.energy_trace = (t_trace, sol.energy_change + np.reshape(_offset, (-1, 1)))
        elif stream is not None and stream.nodes.keep:
            sol.energy_trace, sol.energy_change = stream.nodes.kept()
        # a handed-over lid (thickness 0) has energy 0, not the round-off of its offset
        if self._n_lid:
            for y in (sol.y, *(() if trace is None else sol.energy_trace[1:])):
                if y is not None:
                    y[-1] = np.where(y[-2] == 0.0, 0.0, y[-1])
        if floor_refused:
            sol.status = 1
            sol.message = 'EOS floor: the call does not advance'
        elif floor is not None and sol.status >= 0 and sol.t is not None and len(sol.t):
            t_end = float(np.asarray(sol.t)[-1])
            low = math.inf if stream is None else stream.floor.low
            for y in (sol.y, *(() if trace is None else sol.energy_trace[1:])):
                S = np.asarray(y, dtype=float)[:n_s]
                low = min(low, float(np.min(floor['floor_weights'] @ S)), float(S.min()))
            if low < S_tab:
                return self.solve(
                    _start=last_accepted,
                    _floor_discard=(
                        f'EOS floor: the call with level S_min {floor["floor_level"] - S_tab:+.3e} '
                        f'J/kg/K put the floor entropy at S_min {low - S_tab:+.3e} J/kg/K at '
                        f'{t_end - start_time:.6g} yr after the call start {start_time:.9g} yr '
                        f'(table minimum {S_tab:.9g} J/kg/K); the call is discarded and does not '
                        'advance'
                    ),
                )
            if t_end <= float(np.asarray(sol.t)[0]):  # the returned start, after the time scale
                return self.solve(
                    _start=last_accepted,
                    _floor_discard=(
                        f'EOS floor: the root of level S_min {floor["floor_level"] - S_tab:+.3e} '
                        f'J/kg/K fell at the call start t={start_time:.9g} yr; the call does not '
                        'advance'
                    ),
                )

        # Step-cap-fire log, in physical time (after the t_ref restoration
        # above) and naming whichever margin actually bound: read from
        # ``sol.cap_label`` on the CVODE path, from the event closure's
        # ``binding_cap`` on the scipy fallback path.
        cap_display_names = {
            'phi': 'ΔΦ_global',
            'temperature': 'ΔT',
            'entropy': 'ΔS',
            'eos_floor': 'EOS floor',
        }
        if getattr(sol, 'cap_fired', False) and sol.t is not None:
            t_root_phys = float(sol.t[-1])
            cap_label = getattr(sol, 'cap_label', None)
            if cap_label is None:
                # The terminating rootfn call raised, so which cap bound is
                # unknown; report that rather than guessing 'phi'.
                logger.info(
                    'step cap fired at t=%.3e yr after %d evals; '
                    'binding cap unknown (EOS lookup failed on the terminating call)',
                    t_root_phys,
                    int(getattr(sol, 'cap_evals', 0)),
                )
            else:
                cap_name = cap_display_names.get(cap_label, 'ΔΦ_global')
                if cap_label == 'phi':
                    logger.info(
                        '%s cap: CVODE rootfn fired at '
                        't=%.3e yr after %d evals; cap=%.3g, '
                        'Φ_global(start)=%.4f',
                        cap_name,
                        t_root_phys,
                        int(getattr(sol, 'cap_evals', 0)),
                        float(getattr(sol, 'cap_value', 0.0)),
                        float(getattr(sol, 'cap_phi0', 0.0)),
                    )
                else:
                    floor_fired = cap_label == 'eos_floor'
                    logger.log(
                        logging.WARNING if floor_fired else logging.INFO,
                        '%s cap: CVODE rootfn fired at t=%.3e yr after %d evals; %s',
                        cap_name,
                        t_root_phys,
                        int(getattr(sol, 'cap_evals', 0)),
                        f'level={sol.cap_value:.6g}'
                        if floor_fired
                        else f'cap={sol.cap_value:.3g}',
                    )
        elif (
            events  # the lid has its own event
            and getattr(sol, 't_events', None) is not None
            and len(sol.t_events) > 0
            and len(sol.t_events[0]) > 0
        ):
            t_event_phys = float(sol.t_events[0][0]) * t_ref
            event_label = getattr(events[0], 'binding_cap', None) if events else None
            if event_label is None:
                logger.info(
                    'step cap fired at t=%.3e yr (terminal=True); '
                    'binding cap unknown (EOS lookup failed on the terminating call)',
                    t_event_phys,
                )
            else:
                cap_name = cap_display_names.get(event_label, 'ΔΦ_global')
                logger.log(
                    logging.WARNING if event_label == 'eos_floor' else logging.INFO,
                    '%s cap: scipy event fired at t=%.3e yr (terminal=True)%s',
                    cap_name,
                    t_event_phys,
                    f'; level={floor["floor_level"]:.6g}' if event_label == 'eos_floor' else '',
                )

        # Diagnostic logging: internal BDF step statistics (in physical yr)
        if sol.t is not None and len(sol.t) > 1:
            dt_internal = np.diff(sol.t)
            cvode_nst = getattr(sol, 'cvode_nst', None)
            cvode_nfe = getattr(sol, 'cvode_nfe', None)
            if use_cvode and cvode_nst is not None:
                logger.info(
                    'EntropySolver: %d internal steps, %d RHS evals, '
                    'output grid dt_min=%.2e yr, dt_max=%.2e yr, dt_med=%.2e yr',
                    cvode_nst,
                    cvode_nfe,
                    dt_internal.min(),
                    dt_internal.max(),
                    np.median(dt_internal),
                )
            else:
                logger.info(
                    'EntropySolver: %d internal steps, %d RHS evals, '
                    'dt_min=%.2e yr, dt_max=%.2e yr, dt_med=%.2e yr',
                    len(sol.t),
                    sol.nfev,
                    dt_internal.min(),
                    dt_internal.max(),
                    np.median(dt_internal),
                )
            logger.info(
                'EntropySolver: phase-boundary cache hits=%d misses=%d',
                self.state._pb_cache_hits,
                self.state._pb_cache_misses,
            )
            self.state._pb_cache_hits = 0
            self.state._pb_cache_misses = 0

        guard = None if stream is None else stream.guard
        if not _status_failed(sol.status) and (bad := self._eos_table_failure(sol, guard)):
            t_bad, sol.message = bad
            keep = sol.t < t_bad
            keep[0] = True  # a failed call holds the states before the first one outside
            sol.t, sol.y = sol.t[keep], sol.y[:, keep]
            sol.pop('energy_trace', None)
            sol.pop('energy_change', None)
            sol.status, sol.success, sol.cvode_flag_name = -1, False, 'EOS_TABLE_GUARD'
            # the cut removed any hand-over of this call
            if self._n_lid and sol.y[-2, -1] != 0.0:
                self._lid_handover_time = self._lid_start_handover_time
        domain = None if stream is None else stream.domain
        if not _status_failed(sol.status) and (
            outside := self._eos_domain_failure(sol, domain)
        ):
            if self.parameters.solver.eos_domain_check == 'raise':
                self._solution = last_accepted  # back to the solution held at the call start
                raise EOSDomainError(outside)
            logger.warning(outside)
        self._log_solution_outcome(self.parameters.solver.end_time)
        sol.lid_cap_excess = math.nan  # the energy replay sets it from the trace
        sol.lid_weight_max = math.nan  # the energy replay sets it with a lid
        if self.stop_early:
            sol.energy_integrals = dict.fromkeys(_ZERO_ENERGY_INTEGRALS, math.nan)
            if self._n_lid:
                sol.lid_cover, sol.lid_remnant_heat = self._lid_of_failed_call(sol)
            for check, exc in () if stream is None else stored_errors(stream):
                logger.warning(  # a stored error is raised only for a call that CVODE ends
                    'EntropySolver: %s of the failed call (status %d) stored %s: %s',
                    check,
                    sol.status,
                    type(exc).__name__,
                    exc,
                )
            return
        budget = getattr(self, '_core_module_budget', None)
        if self._core_bc == 'core_module' and budget is not None:
            # every accepted step of the call, not only the output points
            if stream is None:
                from aragog.core.regime import refuse_unmodelled_regime

                trace_t, trace_y = sol.get('energy_trace') or (sol.t, sol.y)
                refuse_unmodelled_regime(budget, trace_y[self._n_stag + 1])
            elif stream.regime.error is not None:
                raise stream.regime.error
        t_solved = time.perf_counter()
        try:
            sol.energy_integrals = self._compute_step_energy_integrals(
                None if stream is None else stream.quad
            )
        except _RHS_FAULTS:
            self._solution = last_accepted  # back to the solution held at the call start
            raise
        logger.info(
            'EntropySolver: energy integrals in %.2f s (solve %.2f s)',
            time.perf_counter() - t_solved,
            t_solved - wall_start,
        )

    def _energy_stream(self, scales, floor) -> SimpleNamespace:
        """Consumers of the quadrature nodes of one CVODE solve and the node stream feeding
        them (``aragog.solver.energy_stream``)."""
        quad, guard, domain = EnergyQuadrature(self), TableGuard(self), self._eos_domain_check()
        consumers = [quad, guard, *(() if domain is None else (domain,))]
        floor_min = regime = None
        if floor is not None:
            floor_min = FloorMin(self, floor['floor_weights'])
            consumers.append(floor_min)
        budget = getattr(self, '_core_module_budget', None)
        if self._core_bc == 'core_module' and budget is not None:
            regime = RegimeCheck(self, budget)
            consumers.append(regime)
        nodes = SolveNodes(
            consumers,
            scales.t_ref,
            scales.state_scale,
            scales.state_offset,
            self._n_stag + 1,
            lid=bool(self._n_lid),
            keep=self.keep_energy_trace,
        )
        return SimpleNamespace(
            nodes=nodes, quad=quad, guard=guard, domain=domain, floor=floor_min, regime=regime
        )

    def _eos_table_failure(
        self, sol, guard: TableGuard | None = None
    ) -> tuple[float, str] | None:
        """Find the first cell or basic node outside the applicable EOS limits.

        The call's accepted and root-search states count.

        The global range applies to staggered cells with a round-off allowance. In strict
        mode, tables with masks also constrain solid and liquid states on both meshes at
        the local pressure. Under prescribed flux a live lid shields a cold top node at
        or below the lid base temperature unless the stress closure uses the node.
        Phase-boundary lookups have a separate check.
        Constant properties and calls without an advance skip the check.

        Parameters
        ----------
        sol : OptimizeResult
            Result of the call, with ``energy_trace`` when CVODE recorded its accepted steps.
        guard : TableGuard, optional
            The guard that saw the nodes of a streamed CVODE call; without it the guard runs
            on ``energy_trace`` (or the result points).

        Returns
        -------
        tuple of (float, str), or None
            Time [yr] and message of the first global violation in non-strict mode.
            None if all states pass or the guard does not apply.

        Raises
        ------
        AcceptedStateRangeError
            In strict mode, for a global violation or a local outer limit violation
            on either mesh. The global check allows _EOS_TABLE_TOL, the local one round-off.
        """
        eos = self.entropy_eos
        if (
            eos is None
            or (self._rheology_enabled and not self.parameters.solver.strict_accepted_range)
            or self.parameters.phase_mixed.const_properties
            or sol.t.size < 2
            or not sol.t[-1] > sol.t[0]
        ):
            return None
        if guard is None:
            guard = TableGuard(self)
            feed([guard], *(sol.get('energy_trace') or (sol.t, sol.y)))
        if guard.error is not None:
            raise guard.error
        return guard.bad

    def _eos_domain_prepare(self) -> None:
        """Check the domain settings and read the masks before a call integrates, so that a bad
        setting or mask file raises with the solver state unchanged."""
        cfg = self.parameters.solver
        check_eos_domain_mode(cfg.eos_domain_check)
        check_eos_domain_tolerance(cfg.eos_domain_tolerance_cells)
        if (
            cfg.eos_domain_check != 'off' or cfg.strict_accepted_range
        ) and not self.parameters.phase_mixed.const_properties:
            _eos_domain_of(self.entropy_eos)

    def _eos_domain_check(self) -> DomainCheck | None:
        """A fresh ``DomainCheck`` for one call; None when the check is off: with
        ``eos_domain_check = 'off'``, an EOS without mask files, or constant properties."""
        cfg = self.parameters.solver
        check_eos_domain_mode(cfg.eos_domain_check)
        if cfg.eos_domain_check == 'off' or self.parameters.phase_mixed.const_properties:
            return None
        domain = _eos_domain_of(self.entropy_eos)
        if domain is None:
            return None
        tol = check_eos_domain_tolerance(cfg.eos_domain_tolerance_cells)
        return DomainCheck(self, domain, tol)

    def _eos_domain_failure(self, sol, check: DomainCheck | None = None) -> str | None:
        """Judge the EOS lookup points of a call's accepted states against the valid table window.

        The points are those the EOS reads in the right-hand side: each staggered node at its
        phase lookups and each basic node at the mesh pressure and the entropy that
        ``EntropyState.basic_entropy`` gives it (the CMB node from the state's CMB gradient in
        energy_balance and core_module, the top node at the surface entropy with BC 5), with the
        phase-boundary lookups of the smoothing band; see ``TableDomain.lookup_distances``. The
        states are the quadrature nodes of the call (accepted steps and root-search points):
        those ``check`` saw in the node stream of a CVODE call, else those of the energy trace;
        without either only the output states ``sol.y`` count, with 1 info line per solver, and
        a state that leaves the window and returns between 2 output points is not seen.

        Parameters
        ----------
        sol : OptimizeResult
            Result of the call, with ``energy_trace`` when the call kept it.
        check : DomainCheck, optional
            The check that saw the nodes of a streamed CVODE call.

        Returns
        -------
        str or None
            A message on the worst point more than ``eos_domain_tolerance_cells`` outside, with
            the count of such points summed over the states; None when there is none or the
            check is off.
        """
        states = 'accepted'
        if check is None:
            check = self._eos_domain_check()
            if check is None:
                return None
            trace = sol.get('energy_trace')
            if trace is None:
                states = 'output'
                self._warn_once(
                    'eos_domain_output_states',
                    'EOS domain check: the calls keep no energy trace, so the check judges '
                    'their output states only',
                    logging.INFO,
                )
            feed([check], *(trace or (sol.t, sol.y)))
        worst, domain, eos, tol = check.worst, check.domain, self.entropy_eos, check.tol
        if worst is None:
            return None
        d_k, t, kind, k, r, P, S, melt, s_look = worst
        window = domain.melt if melt else domain.solid
        lo, hi = window.ends(P)
        T = domain.lookup_temperature(eos, P, s_look, melt)
        if not (math.isfinite(P) and math.isfinite(S)):
            how = 'not a finite point'
        elif math.isinf(d_k):
            how = 'no valid window at this pressure (a mask column with no valid node)'
        else:
            how = f'{d_k:.2f} cells outside'
        return (
            f'EOS domain check: {check.n_out} lookup points over the {check.n_states} {states} '
            f'states of the call more than {tol:g} table S cells outside the valid window; worst at '
            f't={t:.6e} yr: {kind} node {k} (r={r:.6e} m), P={P:.6e} Pa, S={S:.6f} J/kg/K, '
            f'read on the {"melt" if melt else "solid"} table at S={s_look:.6f} J/kg/K, window '
            f'[{lo:.6f}, {hi:.6f}] J/kg/K, ' + how + f', T={T:.6f} K'
        )

    def _log_solution_outcome(self, end_time: float) -> None:
        """Log the outcome of the last integration and set ``stop_early`` on a failure."""
        sol = self._solution
        self.stop_early = _status_failed(sol.status)
        if sol.status == 0:
            logger.info('EntropySolver: integration completed successfully.')
        elif sol.status == 1:
            # Terminal step-cap event (scipy fallback); the integration succeeded up to it.
            t_event = sol.t[-1]
            logger.info(
                'EntropySolver: step-cap event at t=%.2e yr (stopped %.1f yr before end_time).',
                t_event,
                end_time - t_event,
            )
        else:
            logger.error(
                'EntropySolver: integration failed (status=%d): %s', sol.status, sol.message
            )

    def _compute_step_energy_integrals(
        self, quad: EnergyQuadrature | None = None
    ) -> dict[str, float | None]:
        """Per-call energy contributions [J] of the last solve.

        The quadrature nodes are those of the CVODE path (the call start, every accepted step
        end, every output point and, on a fired root, the increasing root-search points below
        the root), which ``quad`` summed chunk by chunk during the solve, or else
        ``sol.energy_trace``, or the returned ``sol.t`` on the scipy path, whose points are the
        accepted steps. When a JAX CVODE factory provides
        ``step_powers``, per-node powers are evaluated with one cached JAX batch callable.
        On scipy, CVODE without the JAX factory, or boundary conditions without a JAX RHS
        (gradient, bower2018), ``_step_powers`` evaluates the powers at each node in a
        Python loop. The trapezoidal rule integrates them over physical time, so a transient
        between two outputs is resolved by the steps inside it. Sign convention: positive
        adds energy to the mantle. The lid heat-table range of the fluid entropy, and with
        solid rheology the EOS entropy-range invariant, are checked on every accepted step on
        both branches, while invariants that require a refreshed RHS state are checked on the
        final step on the JAX batch path and at every step on the NumPy loop. The lid thickness
        is checked against both stops on every accepted step on both branches, and
        ``sol.lid_cap_excess`` is set to its largest ``delta / cap - 1`` (NaN without a lid or
        without a replay).

        Returns
        -------
        dict[str, float | None]
            ``F_int``, ``F_cmb``, ``Q_radio``, ``Q_tidal``, ``Q_radio_cons``,
            ``Q_tidal_cons`` (the ``cons`` pair repeats the other one) and
            ``solver_residual`` are node integrals [J]; ``state_heat`` [J] is the heat
            content change from the start and end states alone; ``F_cmb_step_avg`` is
            ``F_cmb`` divided by ``A_cmb`` and the call duration [W/m^2]. Without an
            entropy EOS (except with the constant-property lid) or with fewer than 2 output
            points the integrals are zero and ``F_cmb_step_avg`` is None.
        """
        sol = self._solution
        check_rheo = self._rheology_enabled
        no_ledger = self.entropy_eos is None and not getattr(self, '_lid_const', False)
        if no_ledger or sol is None or sol.t.size < 2:
            if check_rheo and sol is not None and sol.t.size > 0 and sol.y.size > 0:
                y_last = sol.y[:, -1] if sol.y.ndim == 2 else sol.y
                t_last = float(sol.t[-1])
                self._check_rheology_eos_range(
                    self._stag_entropy(y_last),
                    step_idx=int(sol.t.size - 1),
                    time_yr=t_last,
                )
                counters = (self.state._pb_cache_hits, self.state._pb_cache_misses)
                try:
                    self._dSdt_single(t_last, y_last)
                finally:
                    self.state._pb_cache_hits, self.state._pb_cache_misses = counters
            if check_rheo and sol is not None:
                t_last_opt = float(sol.t[-1]) if sol.t.size > 0 else None
                self._check_rheology_invariants(
                    step_idx=max(int(sol.t.size - 1), 0), time_yr=t_last_opt
                )
            if _lid_slots(self) and not no_ledger and sol is not None and sol.t.size:
                self._check_lid_of_zero_call(sol)
            return dict(_ZERO_ENERGY_INTEGRALS)

        if quad is None:  # a stored trace: on the scipy path the accepted steps are sol.t
            t_pts, y_pts = sol.get('energy_trace') or (sol.t, sol.y)
            y_pts = np.atleast_2d(np.asarray(y_pts, dtype=float))
            change = None
            budget = getattr(self, '_core_module_budget', None)
            if getattr(self, '_core_bc', None) == 'core_module' and budget is not None:
                change = sol.get('energy_change')
                change = np.atleast_2d(change) if change is not None else None
                if change is None or change.shape != y_pts.shape:
                    self._warn_once(
                        'energy_change_fallback',
                        f'EntropySolver: the call has {"no" if change is None else "a mismatched"}'
                        ' energy_change; its core heat is booked from the states, to the float '
                        'spacing of the absolute temperatures',
                    )
                    change = y_pts
                change = change[self._n_stag + 1 :]
            quad = EnergyQuadrature(self)
            feed([quad], t_pts, y_pts, change)
        return quad.result(sol)

    def _check_lid_of_zero_call(self, sol) -> None:
        """Check the lid of the only state of a call of length 0 and book a cold remnant."""
        t, y = np.asarray(sol.t[-1:], dtype=float), np.asarray(sol.y, dtype=float)[:, -1:]
        self._dSdt_single(t[0], y[:, 0])
        ledger, outside = RemnantLedger(self), 0.0
        if self._lid_active:
            lo = min(self._lid_delta_lo, float(y[-2, 0]))
            outside = self._check_lid_step(lo, 0, float(t[0]))
        sol.lid_weight_max = self._lid_weight_now()
        ledger.add(t, y, np.array([outside]), [sol.lid_weight_max])
        ledger.report(sol, t[0], 0.0)

    def _check_cmb_ledger(
        self, t_pts=None, y_arr=None, p_cmb=None, q=0.0, d_top=None, ledger=None
    ) -> None:
        """Check the CMB closure of a call against the solver's own error bound.

        energy_balance and gradient: the core heat change ``r = C (T_end - T_start) + q``
        with ``C = c_core T_hat M_core`` and ``q`` the CMB heat of the call [J] must satisfy
        ``|r| <= B = rel int|E|dt + E_trap + C sqrt(N) nst max_k(s_k w_k)``. core_module: the CMB
        node must change by the core-top change ``d_top`` [K], with ``|r| <= B`` in K on the
        same terms plus the core-top weight. ``s`` is ``(dT/dS)_P`` of the node blend, ``w``
        the CVODE weight of the node entropy (the WRMS test bounds each of the ``N`` slots by
        ``sqrt(N)`` weights, and the node entropy is linear in its slots), ``nst`` the steps
        of the call, ``rel`` the largest ``|s_tab/s - 1|`` with ``s_tab`` the slope of the
        tabulated blend, and ``E_trap`` the trapezoid error of ``q`` (every-other-node
        estimate). A state with ``s_tab <= 1e-6 s`` (a padded, clamped or reversed table
        cell) leaves the call out of the check, with one warning. A miss warns once per call; a
        miss above 10 B raises ``CMBLedgerMissError``. ``self.cmb_ledger`` holds the call's
        terms (None when the call is not checked). B is a worst case for the error of the CMB
        node itself, not for the effect of the other states: at rtol 1e-8 a 2-yr core_module
        call (CVODE) with c_p/T in place of the slope misses by 0.0033 K against B = 1.2 K, for
        a core-top change of 0.032 K; a closure error shows only where its miss is large against
        B. B sums the error test of each step on the node only, so it does not bound how the
        errors of the other states change the CMB heat: at rtol 1e-8 an energy_balance call in
        the mush can miss by more than 10 B with the closure right, and pass from the same start
        at 1e-10.

        The solve passes the ``CMBLedger`` it filled while CVODE stepped as ``ledger``;
        without it the check runs on the nodes ``t_pts``, ``y_arr`` with ``p_cmb`` or ``d_top``.

        Raises
        ------
        CMBClosureError
            On a node slope that is not finite and positive.
        CMBLedgerMissError
            On a miss above 10 B.
        """
        if ledger is None:
            ledger = CMBLedger(self, core=d_top is not None)
            ledger.add(np.asarray(t_pts, dtype=float), np.atleast_2d(y_arr), p=p_cmb, d=d_top)
        ledger.finish(q)

    def _core_capacity(self, budget, y_arr) -> npt.NDArray:
        """C_eff [J/K] of the core at the node states ``y_arr`` (n_state, n_nodes).

        With a stratified core it follows the layer base of each state, and an inner core
        that reaches the shell base is refused (``_check_shell_base``).
        """
        import jax

        n = self._n_stag
        t_core = np.asarray(y_arr[n + 1], dtype=float)
        if budget.stratification:
            shell = budget.shell
            t_shell = np.asarray(y_arr[n + 2 : n + 2 + shell.n_cells], dtype=float).T
            base = _padded_call(jax.vmap(shell.layer_base), t_shell, t_core)

            def c_eff(t, upper):
                return budget.effective_capacity(t, gravitational_upper=upper)

            try:
                c_eff_vals = _padded_call(budget.capacity_upper_batch, t_core, base)
            except Exception:
                c_eff_vals = np.array([float(c_eff(*map(float, a))) for a in zip(t_core, base)])
            self._check_shell_base(budget, t_core, base)
            return c_eff_vals
        return _padded_call(budget.capacity_batch, t_core)

    def _core_heat_tolerance(self, d_core, c_eff_vals) -> float:
        """Error scale [J] of the core heat change of a call from the T_core error control.

        T_core is integrated as its change within the call, so each node allows ``atol + rtol
        |T - T_0|`` [K], from the changes ``d_core`` [K] of T_core along the call; the scale sums
        that times C_eff over the nodes after the start. It is a
        diagnostic, not a limit: CVODE controls a norm over all states, and the CMB heat it is
        compared with is a trapezoid. NaN without the tolerances of the call.
        """
        atol, rtol = getattr(self, '_call_tol', (float('nan'), float('nan')))
        tol_nodes = atol + rtol * np.abs(d_core[1:] - d_core[0])
        return float(np.sum(np.asarray(c_eff_vals)[1:] * tol_nodes))

    def _stag_entropy(self, y_col: npt.NDArray) -> npt.NDArray:
        """Staggered-node entropy of one solver state, in any state layout.

        The map is linear, so it also maps a state rate to the entropy rates.

        Parameters
        ----------
        y_col : ndarray
            One solver state (or state rate) in the layout of ``self._core_bc``.

        Returns
        -------
        ndarray, shape (n_stag,)
            Entropy [J/kg/K] (or its rate) at the staggered nodes.
        """
        if self._core_bc == 'gradient':
            n_basic = self._n_stag + 1
            S, _ = self._reconstruct_entropy(y_col[:n_basic], float(y_col[n_basic]))
            return np.asarray(S, dtype=float)
        return np.asarray(y_col[: self._n_stag], dtype=float)

    def _step_powers_batch(self, t_pts: npt.NDArray, y_pts: npt.NDArray) -> npt.NDArray:
        """Evaluate per-node powers for all quadrature nodes in chunked batches.

        Parameters
        ----------
        t_pts : ndarray, shape (n,)
            Times [yr] at quadrature nodes.
        y_pts : ndarray, shape (d, n)
            State vectors in physical units at quadrature nodes.

        Returns
        -------
        ndarray, shape (n, 7), or (n, 8) with a lid
            Per-node powers ``[-F_int A_int, F_cmb A_cmb, Q_radio, Q_tidal,
            Q_radio_cons, Q_tidal_cons, residual]`` at all nodes, then the miss [J/m^2] of
            the lid heat (``heat_fault``).
        """
        batch_fn = self._cvode_step_powers_batch
        if batch_fn is None:
            raise RuntimeError('No batch step powers callable available')
        from aragog.jax.solver import StepPowersAux

        r_basic = self._r_basic_flat
        A_int = 4.0 * np.pi * float(r_basic[-1]) ** 2
        A_cmb = 4.0 * np.pi * float(r_basic[0]) ** 2
        aux = StepPowersAux(A_int=A_int, A_cmb=A_cmb)
        return np.asarray(batch_fn(t_pts, y_pts, aux=aux))

    def _lid_weight_now(self) -> float:
        """Lid weight of the last RHS evaluation: 0 without a lid or with a handed-over one."""
        if not (self._n_lid and self._lid_active):
            return 0.0
        return float(self._lid_last.rates.w)

    def _lid_of_failed_call(self, sol) -> tuple[float, float]:
        """Cover of the lid at the last state that a failed call keeps, and the heat [J/m^2] of a
        cold remnant there. Each later fold changed the side of the cover once. Where that state
        has no surface, both are those of the call start."""
        t, held = float(sol.t[-1]), self._lid_side
        self._lid_side *= (-1) ** sum(age > t for age, *_ in getattr(sol, 'lid_events', ()))
        cover, remnant = self._lid_seed, getattr(self, '_lid_start_remnant', 0.0)
        try:
            self._dSdt_single(t, sol.y[:, -1])
            cover, remnant = self._lid_weight_now(), 0.0
            if self._lid_active:
                remnant = _balance.check_heat(self._lid_last, self._lid_hv)
        except (ValueError, RuntimeError):  # no surface, or a refused lid without a remnant
            pass
        finally:
            self._lid_side = held
        return cover, remnant

    def _lid_weights_of(self, t_pts: npt.NDArray, y_pts: npt.NDArray) -> npt.NDArray:
        """Lid weight at each quadrature node, from the JAX batch callable when the factory
        gives one weight in [0, 1] (to round-off) per node, else from the NumPy right-hand side
        at each node."""
        batch_fn = getattr(self, '_cvode_lid_weights_batch', None)
        if batch_fn is not None:
            try:
                w = np.asarray(batch_fn(t_pts, y_pts), dtype=float)
                if w.shape != np.shape(t_pts) or not np.all(np.abs(w - 0.5) <= 0.5 + 1e-9):
                    raise ValueError(f'not one weight in [0, 1] for each of {len(t_pts)} nodes')
                return w
            except Exception as exc:  # noqa: BLE001 - the NumPy loop below is the reference path
                self._warn_once(
                    'batch_lid_weights_failed',
                    f'EntropySolver: batch lid weights failed ({exc}); falling back to numpy loop',
                )
        weights = []
        for t, y in zip(t_pts, np.asarray(y_pts, dtype=float).T):
            self._dSdt_single(float(t), y)
            weights.append(self._lid_weight_now())
        return np.asarray(weights)

    def _step_powers(self, t_i: float, y_col: npt.NDArray) -> npt.NDArray:
        """Powers [W] at one solver state, for the per-call energy integrals.

        Evaluates the RHS at the state, which refreshes ``self.state``. This is the
        reference implementation and the sequential fallback path.

        Parameters
        ----------
        t_i : float
            Node time [yr].
        y_col : ndarray
            Node state in physical units, in the layout of ``self._core_bc``.

        Returns
        -------
        ndarray, shape (7,)
            ``[-F_int A_int, F_cmb A_cmb, Q_radio, Q_tidal, Q_radio_cons, Q_tidal_cons,
            solver residual]``: the boundary heat flows, the source powers (the ``cons`` pair
            repeats the other one) and the entropy-equation residual (LHS - RHS), which is
            machine-zero at every state; a non-zero value flags a flux-divergence assembly bug.
        """
        r_basic = self._r_basic_flat
        A_int = 4.0 * np.pi * float(r_basic[-1]) ** 2
        A_cmb = 4.0 * np.pi * float(r_basic[0]) ** 2

        # The RHS at this accepted state applies the BCs, so the boundary fluxes read below
        # are the ones the entropy ODE saw. In the gradient layout the reconstruction is
        # linear in (dS/dr, S_surf), so it maps their rates to the cell entropy rates.
        dSdt_full = np.asarray(self._dSdt_single(t_i, y_col)).ravel() / SECS_PER_YEAR
        dSdt_stag_i = self._stag_entropy(dSdt_full)

        p_int = -float(self.state._heat_flux[-1]) * A_int
        p_cmb = float(self.state._heat_flux[0]) * A_cmb

        mass = self._mass_flat
        Q_radio = float(np.dot(self.state.heating_radio, mass))
        Q_tidal = float(np.dot(self.state.heating_tidal, mass))

        cap_i = self.state.capacitance_staggered()
        T_phase_i = np.asarray(self.state.phase_staggered.temperature()).ravel()
        vol, lid_power = self._volume_flat, 0.0
        if self._n_lid and self._lid_active:
            # the fluid part of the top cell and the lid energy net of the fluid it takes
            lid = self._lid_last
            vol = np.r_[vol[:-1], lid.V_fluid]
            lid_power = self._lid_area * (lid.rates.dE - lid.H_f * lid.rates.ddelta)
        lhs_i = float(np.sum(cap_i * dSdt_stag_i * vol)) + lid_power
        # The RHS adds heating as ``H / max(T, 1)``; the weight keeps the identity at the floor.
        heat_mass = mass * (T_phase_i / np.maximum(T_phase_i, 1.0))
        source = self.state.heating_radio + self.state.heating_tidal
        rhs_i = p_int + p_cmb + float(np.dot(source, heat_mass))
        return np.array([p_int, p_cmb, Q_radio, Q_tidal, Q_radio, Q_tidal, lhs_i - rhs_i])

    def _check_shell_base(self, budget, t_core, layer_base) -> None:
        """Refuse an inner core that reaches the shell base, and warn once when the layer base
        comes within three cells of it, where the shell no longer holds the layer. The check
        sees the accepted states of a call, so a non-finite core temperature is refused."""
        bad = int(np.sum(~np.isfinite(t_core)))
        if bad:
            raise ValueError(f'core_module: non-finite core temperature at {bad} of the nodes')
        shell = budget.shell
        r_icb = float(np.max(_padded_call(budget.r_icb_batch, t_core)))
        if r_icb >= shell.r_base:
            raise ValueError(
                f'core_module: the inner core ({r_icb / 1e3:.0f} km) reaches the base of the '
                f'resolved shell ({shell.r_base / 1e3:.0f} km); lower layer_base_fraction'
            )
        near = shell.r_base + float(np.sum(np.diff(np.asarray(shell.r_faces))[:3]))
        if float(np.min(layer_base)) < near and not getattr(self, '_shell_base_warned', False):
            self._shell_base_warned = True
            logger.warning(
                'core_module: the stable layer reaches within three cells of the shell base '
                '(%.0f km); the shell no longer contains it. Lower layer_base_fraction. '
                'Warned once per solver.',
                shell.r_base / 1e3,
            )

    def _step_heat_content(self, S0_stag, Sf_stag, n_quad: int | None = None) -> float:
        """Entropy-transported heat content change over one solver call [J].

        Evaluates ``Sum_i m_i integral_{S0_i}^{Sf_i} T(P_i, S) dS`` with the
        cell masses ``m_i`` by trapezoidal quadrature over each staggered
        cell's entropy path, reading temperature directly from the EOS. This
        is the heat content the entropy ODE transports, so its cumulative sum
        is the state side of the coupler's conservation budget. It is
        evaluated from the start- and end-of-call states alone, independently
        of the integration trajectory, so a mismatch against the boundary-flux
        and source budget is a frame-consistency diagnostic rather than a
        restatement of the divergence telescoping. The quadrature reads the
        hard-masked table temperature, which differs slightly from the
        tanh-blended temperature in the capacitance; the machine-precision
        check is the entropy-ODE solver residual.

        Enthalpy is deliberately not used: the two-phase EOS specific enthalpy
        does not satisfy ``dh = T dS`` across the mushy zone, so an enthalpy
        difference carries a spurious flow-work term and cannot close at all.

        Parameters
        ----------
        S0_stag, Sf_stag : np.ndarray
            Staggered specific entropy at the start and end of the call
            [J/kg/K], length ``n_stag``.
        n_quad : int, optional
            Quadrature points along each cell's entropy path. Default 512 for
            ``core_module``, whose whole-planet closure needs the solidus kink
            resolved on fine meshes, and 16 for the other modes.

        Returns
        -------
        float
            Heat content change [J], negative when the mantle cools. With the
            constant-property lid the closed form ``rho cp (T(Sf) - T(S0))`` per
            volume; zero when no EOS is attached otherwise.
        """
        eos = self.entropy_eos
        const = eos is None and getattr(self, '_lid_const', False)
        if eos is None and not const:
            return 0.0
        P = np.asarray(self._P_stag_flat, dtype=float).ravel()
        mass = self._mass_flat
        S0 = np.asarray(S0_stag, dtype=float).ravel()
        Sf = np.asarray(Sf_stag, dtype=float).ravel()
        n = min(P.size, mass.size, S0.size, Sf.size)
        P, mass, S0, Sf = P[:n], mass[:n], S0[:n], Sf[:n]
        if const:
            return float(np.sum((self._lid_W(Sf) - self._lid_W(S0)) * self._volume_flat[:n]))
        dS = Sf - S0
        if n_quad is None:
            n_quad = 512 if getattr(self, '_core_bc', None) == 'core_module' else 16
        nq = int(max(2, n_quad))
        w = np.linspace(0.0, 1.0, nq)
        # One EOS call over every (point, cell) pair: the per-call overhead dominates.
        S_q = (S0 + w[:, None] * dS).ravel()
        P_q = np.broadcast_to(P, (nq, n)).ravel()
        integrand = np.asarray(eos.temperature(P_q, S_q)).reshape(nq, n)
        # Trapezoidal weights over the unit interval; integral over S is the
        # path integral over w in [0, 1] scaled by the cell entropy change.
        dw = 1.0 / (nq - 1)
        weights = np.full(nq, dw)
        weights[0] *= 0.5
        weights[-1] *= 0.5
        cell_int = (weights[:, None] * integrand).sum(axis=0) * dS
        return float(np.sum(cell_int * mass))

    def write_netcdf(
        self,
        path: str | Path,
        *,
        time: float | None = None,
        description: str | None = None,
    ) -> None:
        """Convenience wrapper: ``self.get_state().to_netcdf(path)``.

        Designed for the standalone solver script: build the solver,
        call ``solve()``, then dump the final state as a NetCDF4 file.

        Parameters
        ----------
        path : str or Path
            Destination NetCDF4 file (overwrites if it exists).
        time : float, optional
            Simulation time at which this snapshot was taken [yr].
            Defaults to ``SolverOutput.time`` if omitted.
        description : str, optional
            Free-form description string written as the dataset's
            ``description`` global attribute.

        See Also
        --------
        SolverOutput.to_netcdf : underlying writer with the full schema.
        """
        # Forward only when the caller supplied a description; otherwise
        # let ``to_netcdf``'s default take effect so the two entry points
        # stamp the same string into ``ds.description``.
        kwargs: dict[str, str] = {}
        if description is not None:
            kwargs['description'] = description
        self.get_state().to_netcdf(path, time=time, **kwargs)

    def _core_temperature_from_column(self, y_col: npt.NDArray) -> float:
        """Return the core-mantle-boundary temperature for one state column.

        Reproduces the scalar ``T_core`` mapping ``get_state`` applies to
        the final state, for an arbitrary column of the CVODE trajectory.
        Reading it per column lets the solver measure how far the core
        temperature moves within a single solve.

        Parameters
        ----------
        y_col : ndarray
            One column of ``sol.y``: the full ODE state vector at one time.

        Returns
        -------
        float
            Core-mantle-boundary temperature [K] (bottom staggered cell), or
            NaN when the raw bottom-node entropy read from ``y_col`` is
            itself non-finite, ahead of any EOS lookup that could mask it.

        Notes
        -----
        The EOS temperature lookup is pointwise, so this evaluates the table
        at the single bottom node rather than across all ``n_stag`` nodes,
        making the per-column cost O(1) for energy_balance and quasi_steady;
        bower2018 and core_module read the core temperature from the state,
        also at O(1). The gradient mode is the exception: it must reconstruct
        the staggered entropy from the basic-node state through
        ``_reconstruct_entropy`` before it can read the bottom cell, so its
        per-column cost stays O(n_stag). Sweeping the excursion measure over
        the full trajectory is therefore O(n_col) for the other four modes
        and O(n_col * n_stag) for gradient.
        """
        n_stag = self._n_stag
        core_bc = self._core_bc
        # bower2018 carries the core temperature as an explicit ODE state
        # at index n_stag, and core_module carries it at index n_stag + 1.
        if core_bc == 'bower2018':
            return float(y_col[n_stag])
        if core_bc == 'core_module':
            return float(y_col[n_stag + 1])
        # Only the bottom (CMB) staggered cell is needed, and it is index 0
        # in every mode. gradient reconstructs the staggered entropy from the
        # basic-node state first; energy_balance and quasi_steady already hold
        # the CMB entropy at y_col[0].
        if core_bc == 'gradient':
            n_basic = n_stag + 1
            # _reconstruct_entropy's backward recurrence never reads
            # dSdr_basic[0] (the CMB gradient) when building S_stag[0]: that
            # entry feeds only the discarded S_basic[0]. A non-finite
            # y_col[0] would therefore slip past a finiteness check on
            # S_bottom alone, so the whole reconstruction input is checked
            # up front instead.
            if not np.all(np.isfinite(y_col[: n_basic + 1])):
                return float('nan')
            S_stag, _ = self._reconstruct_entropy(y_col[:n_basic], float(y_col[n_basic]))
            S_bottom = float(np.asarray(S_stag).ravel()[0])
        else:
            S_bottom = float(np.asarray(y_col).ravel()[0])
        if not np.isfinite(S_bottom):
            # A real EntropyEOS phase blend masks a non-finite entropy to a
            # finite value (NaN -> 0.0 K, +-inf -> a clamped table value), so
            # the corrupted-solve signal is caught here, before the lookup.
            return float('nan')
        eos = self.entropy_eos
        if eos is not None:
            # Evaluate the EOS at the single bottom node. The table lookup
            # is pointwise, so this matches ``temperature(P_stag, S_stag)[0]``
            # while avoiding a full n_stag-node lookup per trajectory column.
            P_bottom = float(np.asarray(self._P_stag_flat).ravel()[0])
            T_bottom = np.asarray(
                eos.temperature(np.array([P_bottom]), np.array([S_bottom]))
            ).ravel()[0]
            return float(T_bottom)
        pm = self.parameters.phase_mixed
        return float(pm.const_T_ref * np.exp((S_bottom - pm.const_S_ref) / pm.const_Cp))

    def _core_temperature_excursion(self, sol) -> tuple[float, bool]:
        """Measure the largest core-temperature change within one solve.

        Walks the columns of the returned solution and returns the maximum
        absolute change of the core temperature from its solve-entry value.
        The columns are the solver's returned sample grid: on the CVODE path
        this is the ``cvode_output_points`` dense-output grid rather than
        CVODE's internal accepted-step sequence, and on the scipy path it is
        ``solve_ivp``'s own accepted-step output. It therefore catches a jump
        that persists to a sampled point, including the end-state jump a
        budget-exhausted solve returns; a transient jump that both starts and
        ends between two samples can be missed. When ``self._tcore_change_limit``
        is set, also returns whether the change exceeds the limit. A larger
        step budget lets CVODE keep integrating and accept a step across a
        phase boundary, so the returned core temperature can jump; the
        measure lets a caller reject such a solve.

        A non-finite core temperature (NaN or infinite) is itself a
        corrupted-solve signal: an ordered comparison against NaN is always
        False, so a plain running maximum would report such a solve as a
        zero change. This method flags any non-finite core temperature as
        exceeded, independent of whether a limit is set, and reports the
        change as infinite.

        Parameters
        ----------
        sol : object
            Solver result with a 2-D ``y`` array (state rows, time columns).

        Returns
        -------
        tcore_change_max : float
            Maximum absolute core-temperature change over the grid [K], or
            infinity when any sampled core temperature is non-finite.
        tcore_change_exceeded : bool
            ``True`` when a limit is set and the change exceeds it, or when
            any sampled core temperature is non-finite.
        """
        y = np.asarray(sol.y)
        if y.ndim != 2 or y.shape[1] == 0:
            return 0.0, False
        t0 = self._core_temperature_from_column(y[:, 0])
        if not np.isfinite(t0):
            return float('inf'), True
        tcore_change_max = 0.0
        for i in range(y.shape[1]):
            ti = self._core_temperature_from_column(y[:, i])
            if not np.isfinite(ti):
                return float('inf'), True
            change = abs(ti - t0)
            if change > tcore_change_max:
                tcore_change_max = change
        limit = self._tcore_change_limit
        exceeded = bool(limit is not None and tcore_change_max > limit)
        return float(tcore_change_max), exceeded

    def _check_surface_node(self) -> None:
        """Raise ``RuntimeError`` if the surface node of ``self.state`` lies above the top cell in
        entropy by more than the rounding of the linear row (4 ulp); a prescribed surface
        temperature (outer BC 5) sets the node and is not checked."""
        node = float(self.state._entropy_basic[-1])
        top = float(self.state._entropy_staggered[-1])
        if self._outer_bc_kind != 5 and node > top + 4 * np.spacing(abs(top)):
            raise RuntimeError(
                f'surface node {node!r} J/kg/K lies above the top cell {top!r} J/kg/K'
            )

    def get_state(self) -> SolverOutput:
        """Extract the solver state as a clean output dataclass.

        This is the primary API for callers to retrieve results. It
        avoids the need to access solver internals (evaluator, mesh,
        state, phase objects).

        Returns
        -------
        SolverOutput
            Dataclass containing all quantities needed by PROTEUS.
        """
        self._sync_top_node()
        sol = self._solution
        eos = self.entropy_eos
        mesh = self.evaluator.mesh

        n_stag = self._n_stag
        energy_balance = self._core_bc == 'energy_balance'
        bower = self._core_bc == 'bower2018'
        gradient_mode = self._core_bc == 'gradient'
        is_ext = energy_balance or bower or self._core_bc == 'core_module'

        # solve() stores the integrals; a result set without solve() gets them here, before
        # the final-state refresh below that the rest of get_state() reads.
        step_integrals = sol.get('energy_integrals') or self._compute_step_energy_integrals()

        # Slice the final state vector.
        if gradient_mode:
            n_basic = n_stag + 1
            dSdr_final = sol.y[:n_basic, -1]
            S_surf_final = float(sol.y[n_basic, -1])
            S_final, _ = self._reconstruct_entropy(dSdr_final, S_surf_final)
        elif is_ext or self._n_lid:
            S_final = sol.y[:n_stag, -1]
        else:
            S_final = sol.y[:, -1]

        P_stag = self._P_stag_flat
        r_basic = self._r_basic_flat
        r_stag = np.asarray(mesh.staggered.radii).ravel()
        vol = self._volume_flat

        if eos is not None:
            T_stag = np.asarray(eos.temperature(P_stag, S_final)).ravel()
            phi_stag = np.asarray(eos.melt_fraction(P_stag, S_final)).ravel()
        else:
            # const_properties: analytical T, phi=0 when rheology.enabled else 1
            pm = self.parameters.phase_mixed
            T_stag = pm.const_T_ref * np.exp((S_final - pm.const_S_ref) / pm.const_Cp)
            phi_stag = (
                np.zeros_like(S_final) if self._rheology_enabled else np.ones_like(S_final)
            )

        # Refresh the state at the final entropy through the RHS, so the boundary
        # fluxes are the ones the integrator applied; core_module zeroes the gradient
        # slot, so the CMB node is the bottom cell carried to the CMB pressure.
        y_diag = sol.y[:, -1].copy()
        if self._core_bc == 'core_module':
            y_diag[n_stag] = 0.0
        self._dSdt_single(sol.t[-1], y_diag)
        self._check_surface_node()
        lid_out = {}
        if self._n_lid:
            lid_out['lid_handover_time'] = getattr(self, '_lid_handover_time', float('nan'))
            lid_out['lid_weight_max'] = float(getattr(sol, 'lid_weight_max', float('nan')))
            for name in ('remnant_nodes', 'remnant_time', 'remnant_heat', 'lost', 'lost_heat'):
                lid_out[f'lid_{name}'] = getattr(sol, f'lid_{name}', 0)
        if self._n_lid and not self._lid_active:
            lid_out['lid_delta'] = lid_out['lid_E'] = 0.0
        elif self._n_lid:
            ev = self._lid_last
            lid_out.update(
                lid_delta=ev.delta,
                lid_E=ev.E,
                lid_T_mean=ev.surf.T_m,
                lid_T_surface=ev.surf.T_s,
                lid_T_base=ev.T_b,
                lid_weight=ev.rates.w,
                lid_delta_eff=_lid.effective_thickness(ev.delta, ev.surf.s),
                lid_conductance=self._lid_k
                * max(_lid.shape(ev.surf.s)[0], _lid.LID_SLOPE_MIN)
                / ev.delta,
                lid_F_base=ev.F_b,
                lid_stop_with_melt=(
                    sol.get('lid_stop_with_melt', False) or self._lid_stop_with_melt(ev)
                    if self._lid_supply is not None
                    else None
                ),
            )
        visc_stag = np.asarray(self.state.phase_staggered.viscosity()).ravel()
        visc_solid_stag = np.array(self.state.phase_staggered.eta_diff(), dtype=float).ravel()
        heat_flux = self.state.heat_flux.copy()
        heating = self.state.heating.copy()
        eddy_diff = self.state.eddy_diffusivity.copy()
        cap_stag = np.asarray(self.state.capacitance_staggered()).ravel()

        # Diagnostic snapshot from the post-integration state.update().
        jcond_b = self.state.jcond.copy()
        jconv_b = self.state.jconv.copy()
        jgrav_b = self.state.jgrav_heat.copy()
        jmix_b = self.state.jmix_heat.copy()
        dSdr_b = self.state.dSdr.copy()
        phi_basic_diag = self.state.phi_basic_diag.copy()
        T_basic_diag = self.state.T_basic_diag.copy()
        cp_basic_diag = self.state.cp_basic_diag.copy()
        rho_basic_diag = self.state.rho_basic_diag.copy()
        if self._core_bc == 'core_module':
            # Node 0 carries the applied closure: the boundary-layer law for a hot core under a
            # buoyant layer, else conduction across the half cell.
            jcond_b[0], jconv_b[0], jgrav_b[0], jmix_b[0] = heat_flux[0], 0.0, 0.0, 0.0
        n_mix, f_mix, f_jmix = stable_face_mixing(dSdr_b, jconv_b, jcond_b, jmix_b)
        if not self._stable_line_logged:  # once per solve, not per get_state()
            self._stable_line_logged = True
            logger.info(
                'Call %.6e -> %.6e yr: %d of %d interior stable faces mix above conduction '
                '(max |J_conv| %.4g W/m2, max |J_mix| %.4g W/m2); CMB face J_conv %.4g W/m2 at '
                'dS/dr %.4g; CMB energy into the core %.6g J',
                float(sol.t[0]),
                float(sol.t[-1]),
                n_mix,
                int(np.count_nonzero(dSdr_b[1:-1] > 0.0)),
                f_mix,
                f_jmix,
                float(jconv_b[0]),
                float(dSdr_b[0]),
                0.0 - step_integrals['F_cmb_down'],  # as a magnitude, never -0
            )
        # Phase-boundary quantities at the basic nodes, for consumers that compute melt drainage.
        ph = self.state.phase_basic
        porosity_b, rho_solid_b, rho_melt_b, g_b, visc_solid_b = (
            np.array(x, dtype=float).ravel()
            for x in (
                ph.porosity(),
                *ph.phase_boundary_densities(),
                ph.gravitational_acceleration(),
                ph.eta_diff(),
            )
        )
        _check_separation_sign(
            jgrav_b, rho_solid_b - rho_melt_b, ph._separation_viscosity, ph._separation_buoyancy
        )
        check_no_missing_phase(self.state.jgrav_heat, self.state._phi_sep_stag)
        self._check_separation_law(self.state._eta_eff_basic)
        self._check_rheology_invariants()

        mass_stag = self._mass_flat.copy()
        M_mantle = float(mass_stag.sum())
        # T_magma = top basic-node temperature at the outer boundary (SPIDER's
        # atmosphere/temperature_surface); with the mush base and a live lid, the blend
        # w T_b + (1 - w) max(T_node, T_b), the melt side of the crust that outgassing reads.
        T_basic_final = np.asarray(self.state.phase_basic.temperature()).ravel()
        T_magma = float(T_basic_final[-1])
        if self._n_lid and self._lid_active and self._lid_mush:
            # melt side of the crust for outgassing; lid_T_surface reports the crust surface
            T_melt = self._lid_last.T_b
            w_lid = self._lid_last.rates.w
            T_magma = w_lid * T_melt + (1.0 - w_lid) * max(T_magma, T_melt)
        # Core temperature: bottom staggered cell (T_stag[0]).
        # SPIDER reports T_core = interior_o.temp[-1], the last
        # staggered node in its surface-to-CMB ordering. Aragog
        # orders CMB-to-surface, so [0] = CMB cell. Reading T_stag[0]
        # rather than evaluating T at the CMB basic node avoids a
        # systematic ~10 K offset from the half-cell pressure
        # difference and matches SPIDER's definition.
        T_core = self._core_temperature_from_column(sol.y[:, -1])
        # Per-solve core-temperature excursion: the largest change of the
        # core temperature from its solve-entry value over the returned
        # grid, with a flag set when it exceeds the configured limit or
        # when any sampled core temperature is non-finite.
        tcore_change_max, tcore_change_exceeded = self._core_temperature_excursion(sol)
        # Mass-weighted, as a volume weight follows the large light cells at the surface, which
        # stay liquid longest: PROTEUS stops and updates the structure on this value.
        crust = float(sol.y[-2, -1]) / self._lid_full if self._n_lid else 0.0  # the solid lid
        if self._n_lid:
            Phi_global = _mantle_melt_fraction(mass_stag / M_mantle, phi_stag, crust)
        else:
            Phi_global = float(np.sum(phi_stag * mass_stag) / M_mantle)

        # Rheological front depth. ``phi_basic_stag_interp`` is the
        # staggered-phi interpolated to basic nodes -- distinct from the
        # EOS-evaluated ``phi_basic_diag`` captured for the diagnostic
        # output above, which is ``phase_basic.melt_fraction()``.
        phi_rheo = self.parameters.phase_mixed.rheological_transition_melt_fraction
        phi_basic_stag_interp = mesh.quantity_at_basic_nodes(phi_stag).ravel()
        # 0.99 / 0.01 bypass thresholds: short-circuit ``argmin`` when no
        # transition exists in the mantle (essentially-fully-liquid or
        # essentially-fully-solid). These mirror ``rheological_front`` in
        # ``output/diagnostics.py`` (now exposed as ``phi_high`` /
        # ``phi_low`` kwargs there). The ``argmin``-based search assumes
        # bottom-up crystallisation — a middle-out solidification mode
        # would need a redefined RF concept (multiple crossings).
        if Phi_global > 0.99:
            rf = float(r_basic[0])
        elif Phi_global < 0.01:
            rf = float(r_basic[-1])
        else:
            idx = np.argmin(np.abs(phi_basic_stag_interp - phi_rheo))
            rf = float(r_basic[idx])
        R_outer = float(r_basic[-1])
        RF_depth = 1.0 - rf / R_outer if R_outer > 0 else 0.0

        # Thermal energy (sensible, for comparison with SPIDER).
        # Uses the real heat capacity Cp(P, S) from the EntropyEOS
        # phase evaluator so that E_th tracks the EOS internal energy
        # consistently with the solver state, rather than a fixed
        # reference Cp.
        Cp_stag = np.asarray(self.state.phase_staggered.heat_capacity()).ravel()
        E_th = float(np.sum(mass_stag * Cp_stag * T_stag))

        # Effective heat capacity (mass-weighted mean Cp)
        Cp_eff = float(np.sum(mass_stag * Cp_stag)) / M_mantle

        # EOS-consistent mantle integrated enthalpy [J]. Falls back
        # to NaN when no entropy EOS is loaded (e.g. const_properties
        # path), signalling to PROTEUS that the conservation diagnostic
        # is not available for this run.
        if eos is not None:
            from aragog.output.diagnostics import total_enthalpy

            E_state = total_enthalpy(eos, P_stag, S_final, mass_stag)
        else:
            E_state = float('nan')

        # The mean CMB flux is positive out of the core. Only a successful call
        # without an integral uses the local flux. A failed call keeps NaN.
        F_cmb = step_integrals['F_cmb_step_avg']
        if F_cmb is None:
            F_cmb = float(heat_flux[0])

        # Mantle-integrated source powers [W] for the closed-mantle
        # energy balance dE/dt = -F_int*A_int + F_cmb*A_cmb + Q_radio +
        # Q_tidal. Each per-source heating array is in W/kg at staggered
        # nodes; mass-weighting recovers the total power.
        Q_radio_total = float(np.dot(self.state.heating_radio, mass_stag))
        Q_tidal_total = float(np.dot(self.state.heating_tidal, mass_stag))

        # Volumetric melt fraction (porosity-based)
        if eos is not None:
            rho_sol = np.asarray(
                eos._lookup_at_phase_boundary('density', P_stag, 'solid')
            ).ravel()
            rho_liq = np.asarray(
                eos._lookup_at_phase_boundary('density', P_stag, 'melt')
            ).ravel()
            rho_bulk = 1.0 / (
                phi_stag / np.where(rho_liq > 0, rho_liq, 1.0)
                + (1 - phi_stag) / np.where(rho_sol > 0, rho_sol, 1.0)
            )
            drho = rho_sol - rho_liq
            safe_drho = np.where(np.abs(drho) > 1e-10, drho, 1.0)
            porosity = np.clip((rho_sol - rho_bulk) / safe_drho, 0, 1)
            if self._n_lid:
                Phi_global_vol = _mantle_melt_fraction(vol / np.sum(vol), porosity, crust)
            else:
                Phi_global_vol = float(np.sum(porosity * vol) / np.sum(vol))
        else:
            Phi_global_vol = 0.0 if self._rheology_enabled else 1.0

        # Heating flux
        area_surf = 4 * np.pi * float(r_basic[-1]) ** 2
        F_heat_total = float(np.dot(heating, mass_stag)) / area_surf

        shell = self._core_shell()
        if shell is not None:
            y_end = np.asarray(sol.y[:, -1])
            t_shell_end = y_end[n_stag + 2 : n_stag + 2 + shell.n_cells]
            layer_base = float(shell.layer_base(t_shell_end, y_end[n_stag + 1]))
            t_top = float(shell.top_temperature(t_shell_end))
        return SolverOutput(
            S_final=S_final,
            T_stag=T_stag,
            phi_stag=phi_stag,
            rho_stag=self.state.cell_density.copy(),
            visc_stag=visc_stag,
            P_stag=P_stag,
            r_basic=r_basic,
            r_stag=r_stag,
            vol=vol.copy(),
            mass_stag=mass_stag,
            heat_flux=heat_flux,
            heating=heating,
            eddy_diff=eddy_diff,
            cap_stag=cap_stag,
            T_magma=T_magma,
            T_core=T_core,
            Phi_global=Phi_global,
            Phi_global_vol=Phi_global_vol,
            M_mantle=M_mantle,
            M_mantle_liquid=float(Phi_global * M_mantle),
            M_mantle_solid=float((1.0 - Phi_global) * M_mantle),
            RF_depth=RF_depth,
            E_th=E_th,
            E_state=E_state,
            E_state_cons=E_state,
            Cp_eff=Cp_eff,
            F_heat_total=F_heat_total,
            F_cmb=F_cmb,
            Q_radio_total=Q_radio_total,
            Q_tidal_total=Q_tidal_total,
            step_dE_F_int_J=step_integrals['F_int'],
            step_dE_F_cmb_J=step_integrals['F_cmb'],
            step_dE_F_cmb_down_J=step_integrals['F_cmb_down'],
            stable_mixing_faces=n_mix,
            stable_mixing_flux_max=f_mix,
            stable_mixing_jmix_max=f_jmix,
            step_dE_core_J=step_integrals['core'],
            step_core_tol_J=step_integrals['core_tol'],
            step_dE_Q_radio_J=step_integrals['Q_radio'],
            step_dE_Q_tidal_J=step_integrals['Q_tidal'],
            step_dE_Q_radio_cons_J=step_integrals['Q_radio_cons'],
            step_dE_Q_tidal_cons_J=step_integrals['Q_tidal_cons'],
            step_solver_residual_J=step_integrals['solver_residual'],
            step_dE_compression_J=float(getattr(self, '_last_compression_J', 0.0)),
            step_dE_state_heat_J=step_integrals['state_heat'],
            dt_actual=float(sol.t[-1] - sol.t[0]),
            time=float(sol.t[-1]),
            status=sol.status,
            cvode_flag=int(getattr(sol, 'cvode_flag', 0)),
            cvode_flag_name=str(getattr(sol, 'cvode_flag_name', 'N/A')),
            tcore_change_max=tcore_change_max,
            tcore_change_exceeded=tcore_change_exceeded,
            core_T_shell=None if shell is None else t_shell_end.copy(),
            core_layer_base=np.nan if shell is None else layer_base,
            core_T_top=np.nan if shell is None else t_top,
            **lid_out,
            jcond_b=jcond_b,
            jconv_b=jconv_b,
            jgrav_b=jgrav_b,
            jmix_b=jmix_b,
            dSdr_b=dSdr_b,
            phi_basic=phi_basic_diag,
            T_basic=T_basic_diag,
            cp_basic=cp_basic_diag,
            rho_basic=rho_basic_diag,
            porosity_b=porosity_b,
            rho_solid_b=rho_solid_b,
            rho_melt_b=rho_melt_b,
            g_b=g_b,
            visc_solid_stag=visc_solid_stag,
            visc_solid_b=visc_solid_b,
        )
