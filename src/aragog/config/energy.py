"""Energy source configuration."""

from __future__ import annotations

import logging
import math
import numbers

import attrs
import numpy as np
import numpy.typing as npt

from aragog.config.boundary import is_finite_real
from aragog.separation import SEPARATION_HEAT_DEFAULT, check_separation_heat

logger: logging.Logger = logging.getLogger('fwl.' + __name__)

# Minimum drive gradient and kappa_h floor band [J/kg/K/m]; single-sourced
# here for parser.py, jax/phase.py and solver/entropy_state.py.
CONVECTIVE_THRESHOLD_DEFAULT: float = 0.0


def check_separation_follows_temperature(value: bool) -> None:
    """Reject a non-Boolean choice of the temperature limit on the separation flux."""
    if not isinstance(value, bool):
        raise TypeError(f'separation_follows_temperature must be a bool, got {value!r}')


def check_convective_threshold(value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is a finite, non-negative scalar number."""
    if (
        isinstance(value, (bool, np.bool_))
        or np.ndim(value) != 0
        or not 0.0 <= value < float('inf')
    ):
        raise ValueError(f'convective_threshold must be finite and >= 0, got {value!r}')


# Width w [J/kg/K/m] of the mixing-length switch at dS/dr = 0; single-sourced here for
# parser.py, jax/phase.py and solver/entropy_state.py.
MLT_SWITCH_WIDTH_DEFAULT: float = 1.0e-8
# Smallest width above 0; a subnormal width overflows the drive x / w.
MLT_SWITCH_WIDTH_MIN: float = 1.0e-30
# Largest width, 500 times the steepest |dS/dr| (about 2) of the magma ocean runs we checked.
MLT_SWITCH_WIDTH_MAX: float = 1.0e3


def check_mlt_switch_width(value: float, convective_threshold: float = 0.0) -> None:
    """Raise ``ValueError`` unless ``value`` is 0 or a scalar in [1e-30, 1e3], and 0 when D > 0.

    A width above 0 replaces the switch at dS/dr = 0 that ``convective_threshold`` D shifts,
    so the 2 do not combine.
    """
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Real)
        or not (value == 0.0 or MLT_SWITCH_WIDTH_MIN <= value <= MLT_SWITCH_WIDTH_MAX)
    ):
        raise ValueError(
            f'mlt_switch_width must be 0 or in [{MLT_SWITCH_WIDTH_MIN:g}, '
            f'{MLT_SWITCH_WIDTH_MAX:g}], got {value!r}'
        )
    if value > 0.0 and convective_threshold > 0.0:
        raise ValueError(
            f'mlt_switch_width {value!r} > 0 needs convective_threshold 0, '
            f'got {convective_threshold!r}; set mlt_switch_width = 0 to use convective_threshold'
        )


# Margin of the EOS floor above the entropy table minimum [J/kg/K]; 0 leaves the floor off.
EOS_FLOOR_MARGIN_DEFAULT: float = 0.0


def check_eos_floor_margin(value: float | None) -> None:
    """Raise ``ValueError`` unless ``value`` is ``None`` or a real scalar with a finite float."""
    if value is None:
        return
    try:
        ok = not isinstance(value, bool) and isinstance(value, numbers.Real)
        ok = ok and math.isfinite(float(value))
    except OverflowError:
        ok = False
    if not ok:
        raise ValueError(f'eos_floor_margin must be None or a finite number, got {value!r}')


def check_surface_temperature_step_cap(value: float | None) -> None:
    """Raise ``ValueError`` unless ``value`` is ``None`` or a finite number above 0."""
    if value is not None and not (is_finite_real(value) and value > 0):
        raise ValueError(
            f'surface_temperature_step_cap must be None or a finite number > 0, got {value!r}'
        )


# Most equal melt intervals of the lowest cell that end a call; 0 turns the stops off.
CMB_TRANSITION_LEVELS_MAX: int = 200


def check_cmb_transition_levels(value: int) -> None:
    """Raise ``ValueError`` unless ``value`` is the integer 0 or an integer in [2, 200]."""
    ok = isinstance(value, numbers.Integral) and not isinstance(value, bool)
    if not (ok and (value == 0 or 2 <= value <= CMB_TRANSITION_LEVELS_MAX)):
        raise ValueError(
            f'cmb_transition_levels must be 0 or an integer from 2 to '
            f'{CMB_TRANSITION_LEVELS_MAX}, got {value!r}'
        )


# Default upper limit on the CVODE rate estimate while melt is present [yr].
PHASE_BOUNDARY_MAX_STEP_YR = 100.0


def check_phase_boundary_max_step_yr(value: float) -> None:
    """Require a real upper limit between 100 and 10000 yr, inclusive."""
    if not isinstance(value, numbers.Real) or not 100 <= value <= 10000:
        raise ValueError(
            f'phase_boundary_max_step_yr must be in [100, 10000] yr, got {value!r}'
        )


@attrs.define
class EnergyConfig:
    r"""Physics toggle flags, heating parameters, and solver knobs.

    Defaults are aligned with the PROTEUS production path
    (SUNDIALS CVODE + JAX analytic Jacobian + tanh phase smoothing
    and a phase-dependent eddy-diffusivity floor of 10 m^2/s).

    Parameters
    ----------
    conduction : bool
    convection : bool
    gravitational_separation : bool
    mixing : bool
        Add the mixing flux of Bower et al. (2018) Eq. 9 [W/m^2] to the convective flux. The
        convective flux -rho T kappa_h dS/dr, with S the entropy of melt plus crystals, already
        carries the latent heat of a mush. With both fluxes on, that heat counts 2 times, in full
        only for kappa_c = kappa_h. False for a model of a planet; True to compare with that
        paper or with a SPIDER run that adds the flux.
    radionuclides : bool
    tidal : bool
    eddy_diffusivity_chemical : float
        Factor on the mixing-length kappa_h, before the floor and before
        ``eddy_diffusivity_thermal``, that gives kappa_c; a negative value sets
        kappa_c to its magnitude on every node. With ``mlt_switch_width`` w > 0,
        the scaled kappa_c is multiplied by the onset weight ``r`` of that field.
    eddy_diffusivity_thermal : float
        Multiplier on the raw thermal eddy diffusivity $\kappa_h$
        before the floor is applied. The SPIDER convention also
        permits negative values, in which case the diffusivity is
        pinned to ``|eddy_diffusivity_thermal|``. Default 1.0
        passes the MLT-derived value through unchanged. With
        ``outer_boundary_condition = 5`` a negative, NaN or infinite
        value is refused.
    kappah_floor : float
        Phase-dependent eddy-diffusivity floor [m^2/s]. Clamps the
        eddy diffusivity from below by ``floor * f(phi)`` where
        ``f`` falls from 1 (liquid) to 0 (solid) across the
        rheological transition. Default 10.0 matches PROTEUS
        production; set 0.0 for textbook MLT.
    convective_threshold : float
        Entropy gradient D [J/kg/K/m]. The mixing-length drive acts only
        where dS/dr < 0 and uses max(|dS/dr|, D) there, so an unstable node
        gets at least the eddy diffusivity of a gradient D. The
        phase-modulated kappa_h floor applies wherever dS/dr < D, so a node
        with 0 <= dS/dr < D gets the floor alone. Default 0.0, the
        dS/dr < 0 switch with no minimum drive. D = 1e-6 gives one end state
        in 3 replayed coupled calls that end in one of 2 states under that
        switch, but with D > 0 kappa_h jumps at dS/dr = 0 from the floor to
        the mixing-length value at D (where that is above the floor), which
        can stall CVODE at a node whose gradient stays near 0.
    mlt_switch_width : float
        Width w [J/kg/K/m] of the onset of the mixing-length law at dS/dr = 0. With w > 0 and
        x = -dS/dr the drive is ``x^2 / (x + w)`` for x > 0 in place of ``max(x, 0)``, and the
        weight ``r = s^2 (3 - 2 s)``, ``s = clip(x / w, 0, 1)``, multiplies the kappa_h floor and
        a scaled kappa_c. On stable faces both scaled diffusivities vanish, except for
        kappa_h copied from node 1 at the CMB with inner boundary condition 2 or 3.
        Negative settings specify constant values before the thermal floor acts.
        Default 1e-8. Zero gives the hard switch. A positive width must lie in [1e-30, 1e3]
        and requires convective_threshold 0 at configuration and state initialisation.
    separation_heat : str
        Heat that 1 kg of melt carries as it moves against crystals. ``'phase'`` (default): the
        heat of the phase change at the melt fraction of the face
        (:func:`aragog.separation.heat_of_moving_melt`). ``'interval'``: the heat that melts the
        whole interval, which includes the warming of crystals and melt from solidus to
        liquidus; for a comparison with SPIDER or to repeat a run made with it.
    phase_smoothing : str
        Phase-boundary smoothing of J_grav (the mixing flux has none):
        ``'tanh'`` (SPIDER parity, production default) or
        ``'cubic_hermite'`` (parameter-free fallback for residual
        EOS-mismatch cases).
    separation_subcell : bool
        True takes the melt fractions at the faces of J_grav from the profile inside the cells: a
        slope in a mush, and the height of the freezing front in its cell
        (:func:`aragog.separation.face_melt_fractions`). Default False: the cell means.
    separation_follows_temperature : bool
        Limit the separation flux so that it moves heat only into the colder cell: the heat
        flux with ``separation_heat = 'phase'``, the mass flux with ``'interval'``.
        The limit uses cell temperatures [K] and melt fractions with either choice of
        ``separation_subcell``. False by default. Inactive without gravitational separation.
    solver_method : str
        ODE integrator: ``'cvode'`` (SUNDIALS via sundials4py,
        production default), ``'radau'`` (scipy implicit Runge-Kutta),
        or ``'bdf'`` (scipy BDF). When sundials4py is not installed
        the solver falls back to scipy Radau and emits a warning.
    use_jax_jacobian : bool
        When True and ``solver_method='cvode'``, the integrator uses
        a JAX-derived analytic Jacobian instead of
        CVODE's finite-difference Jacobian. Requires JAX and the
        ``aragog.jax`` module. Default True matches PROTEUS
        production; silently falls back to FD if no JAX factory was
        registered before ``solve()``.
    phi_step_cap : float or None
        Per-call mass-weighted ``|ΔΦ_global|`` cap (SUNDIALS root
        function). When positive and at least one staggered cell sits in
        or near the mushy band at ``solve()`` entry, CVODE returns
        at the exact time where the change first reaches this value.
        ``None`` (the default) disables the cap; any non-positive value
        disables it too. 0.05 is typical for production evolution of
        1 M_E PALEOS-2phase mantles.
    temperature_step_cap : float or None
        Per-call per-cell ``|ΔT|`` cap [K] (SUNDIALS root function),
        firing on the maximum single-cell temperature change since
        ``solve()`` entry. Bounds the core-temperature drop on the solid
        adiabat below the solidus, which the melt-fraction cap cannot see.
        ``None`` (the default) disables the cap.
    entropy_step_cap : float or None
        Per-call per-cell ``|ΔS|`` cap [J/kg/K] in the native solver
        variable; same role as the temperature cap without an EOS lookup
        in the root function. ``None`` (the default) disables the cap.
    surface_temperature_step_cap : float or None
        Per-call cap on the change of the surface temperature, the temperature of the top basic
        node [K], in every phase state: the call ends at the exact time where the surface has
        cooled or warmed by it. It bounds the error of a held flux and of the line
        ``surface_flux_slope`` over 1 call. Not on the 'gradient' core and not with
        ``subgrid_lid``. ``None`` (the default) disables the cap; a value that is not a finite
        number above 0 is refused.
    eos_floor_margin : float or None
        Margin m [J/kg/K] above the minimum entropy S_min of the EOS
        tables. A CVODE root (scipy: a terminal event) ends the call when
        the smaller of the top basic-node entropy, which sets the surface
        temperature, and the smallest cell entropy reaches S_min + m, or
        S_min + m/2 when the call starts below S_min + m; the call then
        returns a shorter step. A call that starts at or below S_min + m/2
        arms a level at half its distance to S_min, and does not advance
        (status 1) when that entropy falls fast enough to reach the level
        before the call ends; a caller that retries with a shorter span can
        then advance closer to S_min; there the top node counts as falling
        only when the top cell falls too. At or below S_min + 2e-6 m the call
        does not advance on any fall, the top node at its own rate, at every span,
        and a start at or below S_min, also of the extrapolated top node alone, or
        with no level between it and S_min, does not advance at all. A call
        whose stop lands below S_min through the root location error, which
        grows with the call time, is discarded as a refusal. A call with no
        span skips the floor. Default 0: the floor is off. A drain past S_min
        then meets the EOS table guard, the safety net of the solver: with
        the rheology off, a call with a cell entropy outside the
        global entropy range of the loaded tables, by more than 1e-3 J/kg/K,
        fails with status -1 after it ends and holds its states from before
        the first one outside (its start state for a start outside), so a
        caller can retry it with a shorter step, which does not help for a
        start outside; with the rheology on an invariant raises. The guard
        does not judge the extrapolated basic nodes, the padded rows of a
        pressure column or constant properties. A positive margin
        turns it on (100 is the tested value) and must stay below the
        entropy span of the tables; ``None`` (not in TOML) or a non-positive
        value disables it, and a bool, NaN, infinity or a value that is not
        a ``numbers.Real`` is refused.
    cmb_transition_levels : int
        Number n of equal melt intervals between the liquidus and the solidus of the lowest
        mantle cell. While that cell freezes, a call ends where its melt fraction
        ``(S - S_sol) / (S_liq - S_sol)``, at the pressure of the cell centre, reaches the next
        level k / n below the call start, k = n to 0
        (CVODE root; scipy: a terminal event). The call then has a shorter ``dt_actual`` and
        ``SolverOutput.cmb_melt_level`` holds the level. Melting ends no call. 0 (the default)
        or 2 to 200. Not used by the gradient core and by the JAX solver.
    phase_boundary_entropy_margin : float
        Proximity band [J/kg/K] within which a staggered cell counts as
        "near" a phase boundary, tightening the integrator ``max_step`` so
        CVODE resolves the stiff RHS across the solidus/liquidus (reduced
        to 1 yr under ``phase_boundary_cap = 'fixed'``, or adaptive
        segments under ``'rate'``; on CVODE a ``'rate'`` call also arms its
        segments within the stiff-zone half-width when that exceeds the
        margin, while the step caps keep the margin). This is a solver-accuracy control, not
        a physics threshold. Lowering it can under-resolve a real phase
        crossing and shift the converged state by more than the nominal
        tolerance, because CVODE's local error control can accept an
        over-large step across the near-discontinuous two-phase RHS.
        Default 200.0, a fraction of a typical silicate fusion entropy
        (S_liquidus - S_solidus), wide enough to arm the tighter stepping
        before a cell reaches the boundary yet narrow enough to leave
        the deep-solid thermal history on unrestricted steps. A non-finite
        or non-positive value falls back to the default.
    phase_boundary_cap : str or None
        How ``max_step`` is set while a cell is near or inside the two-phase
        band. ``None`` (default) means ``'rate'``. ``'fixed'`` uses 1 yr.
        ``'rate'`` uses event-driven CVODE segments with ``max_step`` set to
        0.1 of the shortest time to reach a phase boundary, clipped to
        [1, phase_boundary_max_step_yr] yr. With every cell at or below the solidus
        the upper clip is infinite. Segments that start sub-solidus use rtol <= 1e-9 and
        atol <= 1e-8 and end where a cell passes its solidus. Inside the stiff zone,
        or above the solidus and below the rate floor, the estimate uses the
        distance to the nearer boundary, at least 0.5 delta. The gradient core and
        the scipy integrators keep 1 yr, with one log line per solver (INFO when
        the mode is the default, WARNING when ``'rate'`` is set). An rtol above
        1e-7 logs one rate-cap warning per solver. The accuracy of ``'rate'``
        against ``'fixed'`` is tabulated in the energy-equation docs and computed
        by ``tools/verification/run_phase_boundary_cap_accuracy.py``.
    phase_boundary_max_step_yr : float
        Upper bound in years for the rate estimate and for increases between events.
        The default is 100 yr. Values from 100 to 10000 yr are valid.
    tidal_array : ndarray
        Tidal heating per unit mass [W/kg] at each layer.
    """

    conduction: bool
    convection: bool
    gravitational_separation: bool
    mixing: bool
    radionuclides: bool
    tidal: bool
    eddy_diffusivity_chemical: float = 1.0
    eddy_diffusivity_thermal: float = 1.0
    kappah_floor: float = 10.0
    convective_threshold: float = attrs.field(
        default=CONVECTIVE_THRESHOLD_DEFAULT,
        validator=lambda _inst, _attr, value: check_convective_threshold(value),
    )
    mlt_switch_width: float = attrs.field(
        default=MLT_SWITCH_WIDTH_DEFAULT,
        validator=lambda inst, _attr, value: check_mlt_switch_width(
            value, inst.convective_threshold
        ),
    )
    phase_smoothing: str = 'tanh'
    separation_subcell: bool = False
    solver_method: str = 'cvode'
    use_jax_jacobian: bool = True
    phi_step_cap: float | None = None
    temperature_step_cap: float | None = None
    entropy_step_cap: float | None = None
    surface_temperature_step_cap: float | None = attrs.field(
        default=None,
        validator=lambda _inst, _attr, value: check_surface_temperature_step_cap(value),
    )
    eos_floor_margin: float | None = attrs.field(
        default=EOS_FLOOR_MARGIN_DEFAULT,
        validator=lambda _inst, _attr, value: check_eos_floor_margin(value),
    )
    cmb_transition_levels: int = attrs.field(
        default=0,
        validator=lambda _inst, _attr, value: check_cmb_transition_levels(value),
    )
    phase_boundary_entropy_margin: float = 200.0
    phase_boundary_cap: str | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.in_(('fixed', 'rate'))),
    )
    tidal_array: npt.NDArray = attrs.Factory(lambda: np.array([0.0], dtype=float))
    phase_boundary_max_step_yr: float = attrs.field(
        default=PHASE_BOUNDARY_MAX_STEP_YR,
        validator=lambda _inst, _attr, value: check_phase_boundary_max_step_yr(value),
    )
    separation_heat: str = attrs.field(
        default=SEPARATION_HEAT_DEFAULT,
        validator=lambda _inst, _attr, value: check_separation_heat(value),
    )
    separation_follows_temperature: bool = attrs.field(
        default=False,
        validator=lambda _inst, _attr, value: check_separation_follows_temperature(value),
    )
