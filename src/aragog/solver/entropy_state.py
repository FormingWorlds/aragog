"""Entropy-based state for the Aragog interior dynamics solver.

Stores the thermodynamic state as S(r,t) and computes heat fluxes
(conduction, convection, gravitational separation, mixing) from the
entropy gradient dS/dr. Convection is driven where dS/dr < 0, with eddy
diffusivity from Abe (1993) viscous/inviscid MLT, and the kappa_h floor
applies up to the convective threshold D. No c_p spike at phase boundaries
(entropy is monotonic through the mushy zone).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import os

import numpy as np
import numpy.typing as npt

from aragog.config.energy import (
    CONVECTIVE_THRESHOLD_DEFAULT,
    MLT_SWITCH_WIDTH_DEFAULT,
    check_convective_threshold,
    check_mlt_switch_width,
)
from aragog.config.phases import (
    _compute_effective_viscosity_core,
    _compute_stagnant_lid_state_core,
    _viscous_mixing_length_factor_core,
)
from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from aragog.utilities import (
    FloatOrArray,
    mixing_melt_fraction,
    smooth_clip,
    tanh_weight,
    zero_anchored_weight,
)

if TYPE_CHECKING:
    from aragog.solver.evaluator import Evaluator

logger = logging.getLogger('fwl.' + __name__)

# Critical Reynolds number, Abe (1995) via Bower et al. (2018) section 2.1
RE_CRIT = 9.0 / 8.0


# ── Smooth-limiter helpers (RHS regularisation for implicit BDF) ─────
#
# SUNDIALS CVODE's higher-order BDF predictors use polynomial fits
# through past solution values, and its Newton iteration relies on a
# finite-difference Jacobian. Both break down where the RHS has
# kinks (|x|), step functions (x < 0), or flat tops (clip(x, 0, 1)):
# the predictor error estimate is dominated by the non-smoothness
# rather than by polynomial truncation, the order selector drops to
# 1, and Newton fails to converge because a tiny FD perturbation
# crosses the kink and flips the Jacobian sign.
#
# These helpers replace the non-smooth operations with C^1-continuous
# approximations based on `sqrt(x^2 + eps^2)`. The smoothing bandwidth
# eps is chosen small compared to the physically relevant scale so
# the regularisation only affects values in the immediate neighbourhood
# of the kink, leaving bulk physics unchanged. Both operations return
# the exact unsmoothed value to within ~eps^2 / (2 * |x|) for |x| >> eps.


def _smooth_abs_neg(x: npt.NDArray, eps: float = 1.0e-8) -> npt.NDArray:
    """Smooth approximation of ``max(-x, 0)``.

    Returns ``-x`` when ``x << -eps``, ``0`` when ``x >> eps``, and
    smoothly interpolates across the zero crossing. With the ``eps = 1e-30`` of
    the MLT drive it equals ``max(-x, 0)`` for ``|x| >> 1e-30`` (5e-31 at x = 0).
    """
    return 0.5 * (np.sqrt(x * x + eps * eps) - x)


PROBE_MAX_P = 8.0


def _probe_mode():
    """Probe law name from ARAGOG_PROBE_LAW ('' when unset)."""
    return os.environ.get('ARAGOG_PROBE_LAW', '')


def _probe_cmb_local():
    """PROBE: ARAGOG_PROBE_CMB=local takes the CMB kappa_h from face 0 itself, not node 1."""
    return os.environ.get('ARAGOG_PROBE_CMB', '') == 'local'


def _probe_stable_k():
    """PROBE: ARAGOG_PROBE_STABLE=s1 turns on the neighbour overshoot; K from ARAGOG_PROBE_STABLE_K."""
    if os.environ.get('ARAGOG_PROBE_STABLE', '') != 's1':
        return 0.0
    return float(os.environ.get('ARAGOG_PROBE_STABLE_K', '64'))


def _probe_ov_f():
    """PROBE: ARAGOG_PROBE_STABLE=ov turns on the diffusive overshoot; f from ARAGOG_PROBE_OV_F."""
    if os.environ.get('ARAGOG_PROBE_STABLE', '') != 'ov':
        return 0.0
    return float(os.environ.get('ARAGOG_PROBE_OV_F', '0.016'))


def _probe_ov(kh, dsdr, r, p, dpdr, f, xp):
    """PROBE (i'): max(kh_i, max_j kh_j exp(-2 |r_i - r_j| / (f H_p,j))) over faces j with dS/dr < 0, H_p = -P / (dP/dr)."""
    hp = xp.maximum(p / xp.maximum(-dpdr, 1.0e-300), 1.0)
    src = xp.where(dsdr < 0.0, kh, 0.0)
    wgt = xp.exp(-2.0 * xp.abs(r[:, None] - r[None, :]) / (f * hp[None, :]))
    out = xp.maximum(kh, xp.max(src[None, :] * wgt, axis=1))
    if os.environ.get('ARAGOG_PROBE_OV_CMB', '') == 'mask':  # no overshoot into the stable layer on the CMB
        out = xp.where(xp.cumprod(xp.where(dsdr >= 0.0, 1.0, 0.0)) > 0.5, kh, out)
    return out


def _probe_overshoot(kh, dsdr, k, xp):
    """PROBE s1: max(kh, kh_nb (1 - r(|dS/dr| / w'))) from each convecting neighbour face, w' = x_nb / k."""
    x = -dsdr
    z = xp.zeros(1, dtype=kh.dtype)
    ad = xp.sqrt(dsdr * dsdr + 1.0e-60)
    out = kh
    for kh_n, x_n in ((xp.concatenate([z, kh[:-1]]), xp.concatenate([z, x[:-1]])),
                      (xp.concatenate([kh[1:], z]), xp.concatenate([x[1:], z]))):
        wp = xp.where(x_n > 0.0, x_n, 0.0) / k
        s = xp.clip(ad / xp.maximum(wp, 1.0e-300), 0.0, 1.0)
        os_n = xp.where(wp > 0.0, kh_n * (1.0 - s * s * (3.0 - 2.0 * s)), 0.0)
        out = xp.maximum(out, os_n)
    return out


def _probe_max(a, b, xp):
    """PROBE: p-norm smooth max (a^p + b^p)^(1/p), p = 8, for modes c2/c3; hard max otherwise."""
    if _probe_mode() in ('c2', 'c3'):
        return (a**PROBE_MAX_P + b**PROBE_MAX_P + 1.0e-300) ** (1.0 / PROBE_MAX_P)
    return xp.maximum(a, b)


def _probe_floor_weight(dsdr, w, xp):
    """PROBE: smoothstep s^2 (3 - 2 s), s = clip(-dS/dr / w, 0, 1), for modes c2/c4."""
    s = xp.clip(-dsdr / w, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def apply_kappah_floor(
    eddy_diffusivity: npt.NDArray,
    kappah_floor: float,
    f_floor: npt.NDArray,
    floor_mask: npt.NDArray,
) -> npt.NDArray:
    """Floor the eddy diffusivity in cells below the convective threshold only.

    Lifts the eddy diffusivity to ``kappah_floor * f_floor`` so that
    mixing-length convection does not numerically freeze where the entropy
    gradient becomes small in mushy/liquid layers. The ``floor_mask``
    (``dS/dr < D``, D the convective threshold) confines the floor to
    those cells: a cell with a stable gradient above D, such as a
    just-frozen cell at the crystallisation front, must NOT receive a floored
    diffusivity, because the signed convective flux ``rho*T*kappa_h*(-dS/dr)``
    would then inject a sign-flipped flux that pins the cell sub-solidus.
    On ``0 <= dS/dr < D`` the floor flux is downward and at most ``rho*T*kappah_floor*D``.
    SPIDER carries no kappa_h floor, so floor = 0 in stratified layers is the
    SPIDER-consistent limit.
    Mirrors the JAX twin ``aragog.jax.phase.compute_mlt``.

    Parameters
    ----------
    eddy_diffusivity : numpy.ndarray
        Raw (pre-floor) eddy diffusivity [m^2 s^-1].
    kappah_floor : float
        Floor magnitude [m^2 s^-1]; the caller applies this only when it is
        strictly positive.
    f_floor : numpy.ndarray
        Melt-fraction ramp in [0, 1], from ``tanh_weight(phi, phi_rheo,
        phi_width)``, ~0 in solid layers and ~1 in mushy/liquid layers.
    floor_mask : numpy.ndarray
        Boolean mask, True where ``dS/dr < D`` (the floor applies), or with
        ``mlt_switch_width`` w > 0 the weight ``1 / (1 + exp((dS/dr) / w))`` in [0, 1].

    Returns
    -------
    numpy.ndarray
        Eddy diffusivity floored where ``dS/dr < D``; the other cells keep
        their raw value.
    """
    kh_floor = kappah_floor * f_floor * floor_mask
    return np.maximum(eddy_diffusivity, kh_floor)


def stable_face_mixing(
    dsdr: npt.NDArray, jconv: npt.NDArray, jcond: npt.NDArray, jmix: npt.NDArray
) -> tuple[int, float, float]:
    """Count the interior stable faces where mixing carries more heat than conduction.

    A face of 1..N-1 counts when ``dS/dr > 0`` and ``|J_conv| > |J_cond|``. The CMB face takes
    the eddy diffusivity of node 1 at every width and the surface boundary condition sets the
    gradient of the surface face, so neither counts. The phase-mixing flux ``J_mix`` takes the
    chemical eddy diffusivity, which follows the drive of the switch law and has no floor, so it
    is reported apart.

    Parameters
    ----------
    dsdr : array, shape (N+1,)
        Entropy gradient at the basic nodes [J kg^-1 K^-1 m^-1].
    jconv : array, shape (N+1,)
        Convective heat flux at the basic nodes [W m^-2].
    jcond : array, shape (N+1,)
        Conductive heat flux at the basic nodes [W m^-2].
    jmix : array, shape (N+1,)
        Phase-mixing heat flux at the basic nodes [W m^-2].

    Returns
    -------
    tuple of (int, float, float)
        The count, and the largest ``|J_conv|`` and ``|J_mix|`` over the stable interior faces
        [W m^-2] (0.0 without one).
    """
    g, fc, fk, fm = (np.ravel(a)[1:-1] for a in (dsdr, jconv, jcond, jmix))
    stable = g > 0.0
    count = int(np.count_nonzero(stable & (np.abs(fc) > np.abs(fk))))
    return count, *(float(np.max(np.abs(f[stable]), initial=0.0)) for f in (fc, fm))


class CMBEddyFluxError(RuntimeError):
    """The convective flux at the CMB basic node breaks the rule of its eddy diffusivity."""


def check_cmb_convective_flux(
    *,
    jconv_0: float,
    rho_t_0: float,
    dsdr_0: float,
    kh_mlt_1: float,
    kh_floor_0: float,
    threshold: float,
    rtol: float = 1.0e-12,
    smooth: bool = False,
) -> None:
    """Check the convective flux at the CMB basic node against the inputs of its rule.

    The CMB node takes ``kh[0] = max(kh_mlt_1, kh_floor_0)``, so its convective flux
    ``J = -rho T kh[0] dS/dr[0]`` must satisfy, with ``g = dS/dr[0]`` and ``D`` the
    convective threshold:

    (i) for ``g >= D``: ``|J| <= rho T kh_mlt_1 |g|`` (no floor of node 1 crosses a
        stable CMB);
    (ii) for ``g < D``: ``|J| >= rho T kh_floor_0 |g|`` (node 0 keeps its own floor);
    (iii) ``J g <= 0`` (no flux against its own gradient);
    (iv) ``J = -rho T max(kh_mlt_1, kh_floor_0) g`` (the rule itself).

    Without ``smooth``, ``kh_floor_0`` is already 0 where ``g >= D``. Parts (i) to (iii) name the failure; (iv)
    also catches a flux between the bounds of (i) and (ii). With ``smooth`` (a switch width
    w > 0) node 0 keeps a logistic share of its floor on a stable CMB, so for every ``g`` part
    (i) bounds ``|J|`` by ``rho T max(kh_mlt_1, kh_floor_0) |g|`` and part (ii) by
    ``rho T kh_floor_0 |g|`` from below.

    A state with a non-finite input is not checked.

    Parameters
    ----------
    jconv_0 : float
        Convective heat flux at the CMB node [W m^-2].
    rho_t_0 : float
        Density times temperature at the CMB node [kg K m^-3].
    dsdr_0 : float
        Entropy gradient at the CMB node [J kg^-1 K^-1 m^-1].
    kh_mlt_1 : float
        Mixing-length eddy diffusivity of node 1 before the floor [m^2 s^-1].
    kh_floor_0 : float
        Floor of node 0 under its own mask [m^2 s^-1].
    threshold : float
        Convective threshold ``D`` [J kg^-1 K^-1 m^-1].
    rtol : float, optional
        Relative tolerance of parts (i), (ii) and (iv).
    smooth : bool, optional
        True when the floor weight is the logistic of a switch width w > 0.

    Raises
    ------
    CMBEddyFluxError
        If a part of the invariant fails; the message names the part.
    """
    if not np.all(np.isfinite((jconv_0, rho_t_0, dsdr_0, kh_mlt_1, kh_floor_0))):
        return
    j, g = float(jconv_0), float(dsdr_0)
    cap = max(kh_mlt_1, kh_floor_0) if smooth else kh_mlt_1
    if j * g > 0.0:
        part = '(iii) failed, flux against its gradient'
    elif (smooth or g >= threshold) and abs(j) > rho_t_0 * cap * abs(g) * (1.0 + rtol):
        part = '(i) failed, flux above ' + (
            'max(kh_mlt[1], floor[0])' if smooth else 'kh_mlt[1]'
        )
    elif (smooth or g < threshold) and abs(j) < rho_t_0 * kh_floor_0 * abs(g) * (1.0 - rtol):
        part = '(ii) failed, flux below floor[0]'
    elif abs(j + rho_t_0 * max(kh_mlt_1, kh_floor_0) * g) > rtol * abs(j):
        part = '(iv) failed, flux differs from the rule'
    else:
        return
    raise CMBEddyFluxError(
        f'CMB invariant {part}: J={j:.6e} W/m2, dS/dr[0]={g:.6e}, '
        f'kh_mlt[1]={kh_mlt_1:.6e}, floor[0]={kh_floor_0:.6e}'
    )


class MLTDiffusivityError(RuntimeError):
    """A finite state gave a negative or non-finite mixing-length kappa_h or kappa_c."""


def check_mlt_diffusivities(dsdr, kappa_h, kappa_c, inputs=()) -> None:
    """Raise MLTDiffusivityError if a finite state gives a negative or non-finite kappa_h or kappa_c.

    Both diffusivities are non-negative for every finite dS/dr under both switch laws, so the
    fluxes they carry run down their gradients. A state with a non-finite dS/dr or a non-finite
    array in ``inputs`` (the material properties of the mixing-length law) is not checked: a
    trial state of a numeric Jacobian can overflow the temperature.
    """
    if not all(np.all(np.isfinite(a)) for a in (dsdr, *inputs)):
        return
    for name, k in (('kappa_h', kappa_h), ('kappa_c', kappa_c)):
        bad = ~(np.isfinite(k) & (k >= 0.0))
        if np.any(bad):
            i = int(np.flatnonzero(bad)[0])
            raise MLTDiffusivityError(
                f'mixing-length {name}[{i}] = {k[i]!r} at dS/dr = {dsdr[i]!r}'
            )


def _spider_get_smoothing(
    gphi: npt.NDArray,
    smooth_width: float = 1.0e-2,
) -> npt.NDArray:
    """Verbatim port of SPIDER's ``get_smoothing`` (``util.c:245-270``).

    Two-branch tanh smoother of the phase-boundary smoothing factor of the gravitational
    separation flux (SPIDER applies it to its mixing flux too). For ``gphi > 0.5``
    the curve ramps down toward zero near ``gphi = 1``; for
    ``gphi <= 0.5`` it ramps up toward one near ``gphi = 0``. The
    branches join continuously at ``gphi = 0.5`` (with a derivative
    kink that SUNDIALS CVODE's order selector handles fine; scipy
    BDF/Radau should tolerate it too because it's bounded).

    Parameters
    ----------
    gphi : array
        Un-truncated lever-rule fraction
        ``(S - S_sol) / (S_liq - S_sol)``. Values outside [0, 1]
        are allowed (pure-phase regimes); the smoothing goes to zero
        in both limits.
    smooth_width : float, optional
        tanh transition width in gphi units. SPIDER's default
        ``matprop_smooth_width`` is ``0.01``.

    Returns
    -------
    smth : array
        Smoothing factor, 1 across most of [0, 1], smoothly tapered
        to zero just outside.
    """
    if smooth_width == 0.0:
        # No smoothing — hard clip to [0, 1].
        out = np.ones_like(gphi)
        out[(gphi < 0.0) | (gphi > 1.0)] = 0.0
        return out
    # SPIDER's two-branch tanh (util.c:261-266). Use ``np.where`` so
    # we evaluate both branches and select per element, keeping the
    # result smooth in numpy terms (no Python conditionals in the
    # hot path).
    upper = 0.5 * (1.0 - np.tanh((gphi - 1.0) / smooth_width))
    lower = 0.5 * (1.0 + np.tanh(gphi / smooth_width))
    return np.where(gphi > 0.5, upper, lower)


class EntropyState:
    """Stores and updates the thermodynamic state using entropy.

    The key difference from State: the prognostic variable is S(r,t),
    not T(r,t). All properties are looked up from (P, S) via the
    EntropyPhaseEvaluator. Convective transport is driven by dS/dr
    (entropy gradient), not by the superadiabatic T gradient.

    Parameters
    ----------
    evaluator : Evaluator
        Contains mesh and boundary conditions.
    phase : EntropyPhaseEvaluator
        Entropy-based phase evaluator with (P,S) lookups.
    settings : dict
        Energy settings (conduction, convection, mixing, etc.)
    """

    def __init__(
        self,
        evaluator: Evaluator,
        phase_staggered: EntropyPhaseEvaluator,
        phase_basic: EntropyPhaseEvaluator,
        conduction: bool = True,
        convection: bool = True,
        gravitational_separation: bool = False,
        mixing: bool = False,
        radionuclides: bool = False,
        tidal: bool = False,
        tidal_array: list | None = None,
        eddy_diffusivity_thermal: float = 1.0,
        eddy_diffusivity_chemical: float = 1.0,
        kappah_floor: float = 0.0,
        bottom_up_grav_sep: bool = True,
        phase_smoothing: str = 'tanh',
        convective_threshold: float = CONVECTIVE_THRESHOLD_DEFAULT,
        mlt_switch_width: float = MLT_SWITCH_WIDTH_DEFAULT,
    ):
        self._evaluator = evaluator
        self.phase_staggered = phase_staggered
        self.phase_basic = phase_basic
        self._conduction = conduction
        self._convection = convection
        self._grav_sep = gravitational_separation
        self._mixing = mixing
        self._radionuclides = radionuclides
        self._tidal = tidal
        self._tidal_array = (
            tidal_array if tidal_array is not None and len(tidal_array) > 0 else [0.0]
        )
        self._eddy_diff_thermal = eddy_diffusivity_thermal
        self._eddy_diff_chem = eddy_diffusivity_chemical
        self._kappah_floor = kappah_floor
        self._surface_temperature_bc: tuple[float, float, float] | None = None
        check_convective_threshold(convective_threshold)
        self._convective_threshold = float(convective_threshold)
        check_mlt_switch_width(mlt_switch_width, self._convective_threshold)
        self._mlt_switch_width = float(mlt_switch_width)
        self._bottom_up_grav_sep = bool(bottom_up_grav_sep)
        # Jgrav smoothing (none on Jmix): 'tanh' (default) is SPIDER's get_smoothing of width
        # matprop_smooth_width; 'cubic_hermite' is 16 gphi^2 (1 - gphi)^2 (0.32 at gphi = 0.83).
        if phase_smoothing not in ('cubic_hermite', 'tanh'):
            raise ValueError(
                f"phase_smoothing must be 'cubic_hermite' or 'tanh', got {phase_smoothing!r}"
            )
        self._phase_smoothing = phase_smoothing

        mesh = evaluator.mesh
        n_basic = mesh.basic.radii.size
        n_staggered = mesh.staggered.radii.size

        # Cache flattened (1D) mesh arrays to avoid repeated
        # np.asarray(...).flatten() calls in the hot path.
        # The mesh stores (N,1) column vectors; we flatten once here.
        self._mixing_length = np.asarray(mesh.basic.mixing_length).ravel()
        self._mixing_length_sq = np.asarray(mesh.basic.mixing_length_squared).ravel()
        self._mixing_length_cu = np.asarray(mesh.basic.mixing_length_cubed).ravel()
        self._radii_basic = np.asarray(mesh.basic.radii).ravel()

        # Allocate state arrays (all 1D).
        self._entropy_staggered = np.zeros(n_staggered)
        self._entropy_basic = np.zeros(n_basic)
        self._dSdr = np.zeros(n_basic)
        self._dphidr = np.zeros(n_basic)
        self._eddy_diffusivity = np.zeros(n_basic)
        self._heat_flux = np.zeros(n_basic)
        self._mass_flux = np.zeros(n_basic)
        self._is_convective = np.zeros(n_basic, dtype=bool)
        self._last_viscous_velocity = np.zeros(n_basic)
        self._last_reynolds = np.zeros(n_basic)
        self._eta_eff_basic = np.zeros(n_basic)
        self._lid_state: dict | None = None
        self._time: float = 0.0

        # Per-component flux decomposition at basic nodes for diagnostic
        # output. These mirror the accumulations into ``_heat_flux`` below
        # so each term can be written to NetCDF independently.
        self._jcond = np.zeros(n_basic)
        self._jconv = np.zeros(n_basic)
        self._cmb_kh_inputs = (0.0, 0.0)
        self._jgrav_heat = np.zeros(n_basic)
        self._jmix_heat = np.zeros(n_basic)

        # Per-source heating decomposition at staggered nodes [W/kg].
        # Stashed alongside the cumulative ``_heating`` so the energy-
        # conservation diagnostic can sum each source over cell mass to
        # report total radiogenic / tidal power in W, without re-running
        # the heating assembly. Mirrors the per-component flux
        # decomposition above.
        self._heating_radio = np.zeros(n_staggered)
        self._heating_tidal = np.zeros(n_staggered)

        # Basic-node EOS state snapshots (populated in update()).
        self._phi_basic_diag = np.zeros(n_basic)
        self._T_basic_diag = np.zeros(n_basic)
        self._cp_basic_diag = np.zeros(n_basic)
        self._rho_basic_diag = np.zeros(n_basic)

        # Phase-boundary entropy cache at staggered nodes. P_stag is
        # fixed for the lifetime of the solve, so S_sol(P_stag) and
        # S_liq(P_stag) are constants. Caching them avoids ~230k
        # scipy interpolator calls per 10-yr PROTEUS step (two per
        # RHS eval) that otherwise dominate the BDF hot path.
        self._P_stag_cached_id: int = -1
        self._S_sol_stag: npt.NDArray = np.zeros(n_staggered)
        self._phi_mix_stag: npt.NDArray = np.zeros(n_staggered)  # cell fractions of Jmix
        self._S_liq_stag: npt.NDArray = np.zeros(n_staggered)
        self._dS_phase_stag: npt.NDArray = np.ones(n_staggered)
        self._pb_cache_hits: int = 0
        self._pb_cache_misses: int = 0

        # Mesh-fixed phase-boundary cache at basic nodes: S_sol, S_liq, dS_fus, dP/dr, T_fus.
        self._P_basic_cached_id: int = -1
        self._S_sol_basic: npt.NDArray = np.zeros(n_basic)
        self._S_liq_basic: npt.NDArray = np.zeros(n_basic)
        self._dS_phase_basic: npt.NDArray = np.ones(n_basic)
        self._dP_dr_basic: npt.NDArray = np.zeros(n_basic)
        self._T_fus_basic: npt.NDArray = np.zeros(n_basic)

        # One-shot flags: emit each transient-guard warning at most
        # once per EntropyState instance. Without throttling, a
        # non-standard EOS that triggers a floor produces one warning
        # per RHS call (1000s per coupling step) and floods the log.
        # The complementary load-time scan in
        # ``EntropySolver._check_eos_floors`` flags the same Cp condition
        # before any RHS call; these runtime guards exist to catch
        # transient floor activations from out-of-bounds (P, S) lookups
        # that the static load-time scan cannot anticipate.
        #
        # The kappa_h floor at the rheological transition
        # (``self._eddy_diffusivity = np.maximum(..., kh_floor)`` in
        # update()) is *intentional design*, not a transient guard, and
        # is deliberately silent: it fires by construction at every RHS
        # call inside the mushy band.
        self._cp_floor_warned: bool = False  # conduction Cp >= 100 J/kg/K
        self._cp_mlt_floor_warned: bool = False  # MLT Cp >= 1 J/kg/K
        self._dS_phase_stag_floor_warned: bool = False  # S_liq - S_sol >= 1 J/kg/K (staggered)
        self._dS_phase_basic_floor_warned: bool = False  # S_liq - S_sol >= 1 J/kg/K (basic)

    def _ensure_phase_boundary_cache(self) -> None:
        """Populate or refresh the cached S_sol/S_liq at staggered nodes.

        Cheap no-op when the underlying phase_staggered.pressure ndarray
        is the same object (by Python id) as the one seen on the last
        call, or when const_properties mode is active (no phase boundaries).
        """
        if getattr(self.phase_staggered, '_const_properties', False):
            return  # no phase boundaries in const_properties mode
        pressure_obj = self.phase_staggered.pressure
        if id(pressure_obj) == self._P_stag_cached_id:
            self._pb_cache_hits += 1
            return
        self._pb_cache_misses += 1
        P_stag = np.asarray(pressure_obj).ravel()
        eos = self.phase_staggered._eos
        self._S_sol_stag = np.asarray(eos.solidus_entropy(P_stag)).ravel()
        self._S_liq_stag = np.asarray(eos.liquidus_entropy(P_stag)).ravel()
        dS_raw_stag = self._S_liq_stag - self._S_sol_stag
        # ``below_floor`` is the negation of ``>= 1.0`` so it captures both
        # x < 1.0 AND NaN entries (a strict ``< 1.0`` test silently misses
        # NaN, which then propagates through ``np.maximum(NaN, 1.0) = NaN``
        # into the lever-rule denominator on the next RHS call). The same
        # mask drives both the warning count and the floor assignment.
        below_floor = ~(dS_raw_stag >= 1.0)
        if not self._dS_phase_stag_floor_warned and np.any(below_floor):
            logger.warning(
                'EntropyState phase-boundary cache (staggered): solidus-'
                'liquidus entropy gap fell below 1 J/kg/K (or is NaN) at '
                '%d node(s); lever-rule blending will be poorly conditioned '
                'at those points. Suppressing further per-RHS warnings — '
                'check the EOS solidus/liquidus tables.',
                int(np.sum(below_floor)),
            )
            self._dS_phase_stag_floor_warned = True
        self._dS_phase_stag = np.where(below_floor, 1.0, dS_raw_stag)
        self._P_stag_cached_id = id(pressure_obj)

    def _ensure_basic_phase_boundary_cache(self) -> None:
        """Populate or refresh the cached phase-boundary data at basic nodes.

        Caches S_sol, S_liq, their difference dS_fus, the mesh dP/dr and the
        phase-boundary temperature T_fus = L / dS_fus from the EOS latent heat L, all at basic
        nodes; L and dS_fus share the 1 J/kg/K floor, so T_fus is ½(T_sol + T_liq). These
        depend only on the mesh pressure profile, which is fixed for the lifetime of the
        solve, so the cache is a cheap no-op after the first call. The mixing flux reads
        dS_fus and T_fus; the adiabatic gradient reads dP/dr.
        """
        if getattr(self.phase_basic, '_const_properties', False):
            return  # no phase boundaries in const_properties mode
        pressure_obj = self.phase_basic.pressure
        if id(pressure_obj) == self._P_basic_cached_id:
            return
        P_basic = np.asarray(pressure_obj).ravel()
        eos = self.phase_basic._eos
        # Phase-boundary entropies at the basic nodes
        self._S_sol_basic = np.asarray(eos.solidus_entropy(P_basic)).ravel()
        self._S_liq_basic = np.asarray(eos.liquidus_entropy(P_basic)).ravel()
        dS_raw_basic = self._S_liq_basic - self._S_sol_basic
        # NaN-safe trigger mask; see the staggered populator for rationale.
        below_floor = ~(dS_raw_basic >= 1.0)
        if not self._dS_phase_basic_floor_warned and np.any(below_floor):
            logger.warning(
                'EntropyState phase-boundary cache (basic): solidus-'
                'liquidus entropy gap fell below 1 J/kg/K (or is NaN) at '
                '%d node(s); lever-rule blending will be poorly conditioned '
                'at those points. Suppressing further per-RHS warnings — '
                'check the EOS solidus/liquidus tables.',
                int(np.sum(below_floor)),
            )
            self._dS_phase_basic_floor_warned = True
        self._dS_phase_basic = np.where(below_floor, 1.0, dS_raw_basic)
        # Mesh pressure gradient at basic nodes (P decreases outward,
        # so dP/dr < 0 in the mantle).
        r_basic = np.asarray(self._evaluator.mesh.basic.radii).ravel()
        self._dP_dr_basic = np.gradient(P_basic, r_basic)
        self._probe_P = np.asarray(P_basic, dtype=float).ravel()
        # Phase-boundary mean temperature T_fus. Computed from
        # L = T_fus * ΔS_phase via L/ΔS_phase, where L is the
        # EOS's latent_heat(P) returning T_fus * (S_liq - S_sol).
        L_basic = np.asarray(eos.latent_heat(P_basic)).ravel()
        self._T_fus_basic = L_basic / self._dS_phase_basic
        self._P_basic_cached_id = id(pressure_obj)

    def _maybe_warn_cp_floor(
        self,
        Cp: np.ndarray,
        *,
        floor: float,
        site: str,
        consequence: str,
        flag_name: str,
    ) -> np.ndarray:
        """Apply a Cp >= ``floor`` clamp and warn once per instance if it
        triggers anywhere on the input.

        ``site`` and ``consequence`` build the user-facing warning text;
        ``flag_name`` names the throttle attribute on ``self`` so the
        same throttling logic services both the conduction and MLT Cp
        guards. NaN entries count as below-floor (a strict ``Cp < floor``
        test silently misses NaN, which then propagates through
        ``np.maximum(NaN, floor) = NaN``).

        Parameters
        ----------
        Cp
            Heat-capacity values at basic nodes [J/kg/K].
        floor
            Lower clamp value (also the warning threshold).
        site
            Short label for the call site, e.g. ``'conduction'`` or
            ``'MLT'``. Inserted into the warning text.
        consequence
            Short clause naming the downstream quantity that gets biased
            when the floor activates.
        flag_name
            The ``self.<flag_name>`` boolean used to throttle the
            warning to one fire per ``EntropyState`` instance.

        Returns
        -------
        Cp_safe
            ``Cp`` with all sub-floor and NaN entries replaced by
            ``floor``.
        """
        below_floor = ~(Cp >= floor)
        if not getattr(self, flag_name) and np.any(below_floor):
            logger.warning(
                'EntropyState %s: Cp dropped below the %g J/kg/K guard '
                '(or is NaN) at %d node(s); %s. Suppressing further '
                'per-RHS warnings — check the EOS Cp tables and the '
                'load-time _check_eos_floors output.',
                site,
                floor,
                int(np.sum(below_floor)),
                consequence,
            )
            setattr(self, flag_name, True)
        return np.where(below_floor, floor, Cp)

    def set_surface_temperature(
        self, entropy: float, temperature: float, half_cell: float
    ) -> None:
        """Prescribe the surface temperature (outer boundary condition 5).

        Each update then sets the surface basic node to ``entropy`` and its gradient so that the
        conductive face flux is ``k (T_stag[-1] - T_node) / half_cell``, with ``T_node`` the
        temperature of the node at ``entropy``.

        Parameters
        ----------
        entropy : float
            Entropy where ``T(P_s, S)`` is the prescribed temperature [J/kg/K].
        temperature : float
            Prescribed surface temperature [K].
        half_cell : float
            Distance of the surface face from the top cell, ``delta_mesh[-1] / dxidr[-1] / 2``
            [m].
        """
        self._surface_temperature_bc = (float(entropy), float(temperature), float(half_cell))

    def basic_entropy(
        self,
        entropy: npt.NDArray,
        dSdr_cmb: float | None = None,
        entropy_basic: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """Entropy at the basic nodes that ``update`` gives the basic phase evaluator.

        The mesh transform of the staggered ``entropy`` (or a copy of ``entropy_basic``); with
        ``dSdr_cmb`` the CMB node is the bottom cell carried to the CMB by that gradient, and
        with a set surface temperature (BC 5) the top node holds its entropy.

        Parameters
        ----------
        entropy : ndarray
            Entropy at the staggered nodes [J/kg/K].
        dSdr_cmb : float, optional
            Entropy gradient at the CMB [J/kg/K/m] (energy_balance and core_module).
        entropy_basic : ndarray, optional
            Entropy at the basic nodes (gradient mode), used in place of the transform.

        Returns
        -------
        ndarray
            Entropy at the basic nodes [J/kg/K].
        """
        mesh = self._evaluator.mesh
        S = np.asarray(entropy).ravel()
        if entropy_basic is None:
            basic = getattr(mesh, 'entropy_at_basic_nodes', mesh.quantity_at_basic_nodes)
            entropy_basic = basic(S)
        S_b = np.array(entropy_basic, dtype=float).ravel()
        if dSdr_cmb is not None:
            r_basic = np.asarray(mesh.basic.radii).ravel()
            dr_offset = r_basic[0] - 0.5 * (r_basic[0] + r_basic[1])
            S_b[0] = float(S[0]) + float(dSdr_cmb) * dr_offset
        if self._surface_temperature_bc is not None:
            S_b[-1] = self._surface_temperature_bc[0]
        return S_b

    def update(
        self,
        entropy: npt.NDArray,
        time: FloatOrArray,
        dSdr_cmb: float | None = None,
        dSdr: npt.NDArray | None = None,
        entropy_basic: npt.NDArray | None = None,
    ) -> None:
        """Update the state from the entropy profile.

        Parameters
        ----------
        entropy : array
            Entropy at staggered nodes [J/kg/K].
        time : float
            Current time [yr].
        dSdr_cmb : float, optional
            energy_balance and core_module modes: override the CMB
            boundary gradient with the value from the extended state
            vector.
        dSdr : array, optional
            Gradient-mode: provide dS/dr at all basic nodes directly,
            bypassing the FD transform. Shape (N+1,).
        entropy_basic : array, optional
            Gradient-mode: provide S at all basic nodes directly,
            bypassing the quantity transform. Shape (N+1,).
        """
        mesh = self._evaluator.mesh

        S = np.asarray(entropy).ravel()
        self._entropy_staggered = S
        t_arr = np.asarray(time, dtype=float)
        self._time = float(t_arr.flat[0]) if t_arr.size > 0 else 0.0
        self._entropy_basic = self.basic_entropy(S, dSdr_cmb, entropy_basic)
        if dSdr is not None:
            self._dSdr = np.asarray(dSdr).ravel()
        else:
            # Entropy gradient at basic nodes (uniform dxi spacing).
            #
            # Replaces Aragog's ``mesh.d_dr_at_basic_nodes(S)`` which
            # used a dense transform matrix with a 3-point second-order
            # boundary extrapolation scaled by dxi/dr. That stencil
            # overshoots catastrophically at the CMB when the
            # crystallisation front creates a kink in the staggered S
            # profile: the extrapolated dS/dr[0] reached 10^7x the
            # physically correct value, producing a 2.6e10 W/m^2 Jtot
            # spike at the CMB basic node that drained the bottom
            # staggered cell's entropy to the solidus in one coupling
            # step.
            #
            # SPIDER computes dSdxi as a simple centered difference in
            # UNIFORM xi-space between adjacent staggered cells
            # (ic.c:443-446), then applies the chain rule dS/dr =
            # dSdxi * dxi/dr. At boundaries SPIDER copies the nearest
            # interior value (ic.c:450: ``arr_dSdxi_b[CMB] =
            # arr_dSdxi_b[CMB-1]``). The uniform-xi spacing makes the
            # denominator constant, bounding the gradient to the actual
            # inter-cell entropy difference regardless of the spatial
            # mesh non-uniformity.
            xi_s = np.asarray(mesh.staggered.mass_radii).ravel()
            dxi_s = xi_s[1:] - xi_s[:-1]
            n_basic = mesh.basic.radii.size
            dSdxi = np.zeros(n_basic)
            dSdxi[1:-1] = (S[1:] - S[:-1]) / dxi_s
            # Boundary values: SPIDER evolves dSdxi at the CMB and
            # surface as state variables via the core energy balance
            # ODE (bc.c:76, set_cmb_entropy_gradient_update). At the
            # CMB, this drives dSdxi toward ~0 (core acts as a thermal
            # reservoir in quasi-equilibrium): on a representative
            # Earth-mantle solidification trajectory SPIDER's
            # dSdxi[CMB] is roughly seven orders of magnitude smaller
            # than the first interior node. In Aragog's quasi_steady
            # mode (no core energy balance ODE), we approximate this
            # by setting the boundary gradients to zero, which is the
            # steady-state limit of SPIDER's evolved boundary gradient.
            # SPIDER bc.c convention: boundary gradients copy from the
            # adjacent interior node. In energy_balance mode, the CMB
            # gradient is overridden later by the state-vector value.
            dSdxi[0] = dSdxi[1]  # CMB: copy from first interior
            dSdxi[-1] = dSdxi[-2]  # surface: copy from last interior
            dxidr = np.asarray(mesh.dxidr).ravel()
            self._dSdr = dSdxi * dxidr

        # energy_balance and core_module: the CMB gradient is the state-vector value
        if dSdr_cmb is not None:
            self._dSdr[0] = float(dSdr_cmb)

        # Update phase evaluators with current (P, S)
        self.phase_staggered.set_entropy(S)
        self.phase_staggered.update()
        self.phase_basic.set_entropy(self._entropy_basic)
        self.phase_basic.update()
        if self._surface_temperature_bc is not None:
            self._match_surface_gradient()

        self._ensure_phase_boundary_cache()

        # ── MLT from entropy gradient ────────────────────────────────
        # w = 0: the drive acts only where dS/dr < 0, at least D (convective_threshold) there,
        # and the floor applies while dS/dr < D. w > 0: softplus drive and logistic floor weight.
        self._is_convective = self._dSdr < 0.0
        w = self._mlt_switch_width
        if w > 0.0 and _probe_mode() in ('c1', 'c2', 'c3', 'c4'):
            xpos = np.maximum(-self._dSdr, 0.0)
            conv_drive = xpos * xpos / (xpos + w)  # PROBE: one-sided C1, zero for dS/dr >= 0
            if _probe_mode() in ('c2', 'c4'):
                floor_mask = _probe_floor_weight(self._dSdr, w, np)
            else:
                floor_mask = (self._dSdr < self._convective_threshold).astype(float)
            kc_weight = 1.0
        elif w > 0.0:
            conv_drive = w * np.logaddexp(0.0, -self._dSdr / w)
            floor_mask = np.exp(-np.logaddexp(0.0, self._dSdr / w))  # logistic
            kc_weight = floor_mask.copy()  # kappa_c weight 1 / (1 + exp(u)), u = (dS/dr) / w
        else:
            floor_mask = self._dSdr < self._convective_threshold
            kc_weight = 1.0
            conv_drive = np.maximum(
                _smooth_abs_neg(self._dSdr, eps=1.0e-30),
                self._convective_threshold * self._is_convective,
            )
        if self._surface_temperature_bc is not None:
            floor_mask[-1] = False  # no floor at a surface held at its temperature

        # Buoyancy |superadiabatic| = alpha * T * max(-dS/dr, 0) / Cp, at least alpha*T*D/Cp
        # on unstable nodes.
        alpha = np.asarray(self.phase_basic.thermal_expansivity()).ravel()
        T = np.asarray(self.phase_basic.temperature()).ravel()
        Cp = np.asarray(self.phase_basic.heat_capacity()).ravel()
        g = np.asarray(self.phase_basic.gravitational_acceleration()).ravel()

        Cp_safe_mlt = self._maybe_warn_cp_floor(
            Cp,
            floor=1.0,
            site='MLT',
            consequence=(
                'eddy-diffusivity velocity prefactor is biased upward at those points'
            ),
            flag_name='_cp_mlt_floor_warned',
        )
        effective_superadiabatic = alpha * T * conv_drive / Cp_safe_mlt
        velocity_prefactor = np.abs(g) * effective_superadiabatic

        # Viscous velocity (Re <= Re_crit). No boolean masking needed: with w = 0
        # velocity_prefactor is 0 on stable cells via conv_drive.
        mixing_length = self._mixing_length
        mixing_length_cubed = self._mixing_length_cu
        mixing_length_squared = self._mixing_length_sq
        nu = np.asarray(self.phase_basic.kinematic_viscosity()).ravel()
        rheo = getattr(self.phase_basic, '_rheology', None)
        rheo_enabled = rheo is not None and rheo.enabled

        def q_factor(theta):
            """Viscous mixing-length factor (l_v / l)^4 [-] at the basic nodes."""
            return np.asarray(
                _viscous_mixing_length_factor_core(
                    radii=self._radii_basic,
                    r_in=float(self._radii_basic[0]),
                    r_out=float(self._radii_basic[-1]),
                    mixing_length=mixing_length,
                    bottom_slope=rheo.mlt_bottom_slope,
                    theta=theta,
                    s_top_inf=rheo.s_top_inf,
                    c_theta=rheo.c_theta,
                    xp=np,
                )
            ).ravel()

        q_mlt_1 = q_factor(None) if rheo_enabled else 1.0

        # Inviscid velocity (Re > Re_crit). Add a tiny eps^2 inside the
        # sqrt to avoid the sqrt-kink at velocity_sq = 0; the value is
        # negligibly different from sqrt(max(x, 0)) for any physical
        # inviscid_velocity_sq.
        inviscid_velocity_sq = velocity_prefactor * mixing_length_squared / 16.0
        inviscid_velocity = np.sqrt(inviscid_velocity_sq + 1.0e-20)

        # Smooth blend between regimes (tanh transition at Re_crit).
        # blend_width = 0.01 * RE_CRIT: at Re ≪ RE_CRIT (solid regime,
        # Re ~ 1e-26), tanh saturates to -1 within machine precision so
        # the inviscid contribution is exactly zero. The blend width
        # must stay well below RE_CRIT (5x narrower than 0.2 * RE_CRIT
        # is sufficient): a wider blend leaks inviscid_weight ~ 5e-5
        # at Re=0; multiplied by inviscid_velocity ~ 1 m/s and mixing
        # length ~ 7e5 m that yields k_h ~ 20 m^2/s in solid layers
        # (vs SPIDER's hard if-else giving k_h ~ 1e-7), which makes
        # max(k_h_raw, kappah_floor) sit on the raw value rather than
        # the phase-modulated floor and creates a metastable
        # equilibrium for dSdr_cmb and a phi=0 oscillation.
        # 1% of RE_CRIT. This is a numerics-tunable (NOT a smoothing-width
        # config knob and NOT the matprop_smooth_width above): a wider
        # blend leaks a non-zero inviscid_weight into solid layers and
        # creates the metastable equilibrium described in the comment
        # block above. Not exposed via config because the safe range is
        # narrow.
        blend_width = 0.01 * RE_CRIT

        def mlt(nu_, q_mlt):
            """Viscous velocity, Reynolds number, and thermal and chemical eddy diffusivities."""
            q_025 = q_mlt**0.25
            u_visc = velocity_prefactor * mixing_length_cubed * q_mlt**0.75 / (18.0 * nu_)
            re = u_visc * mixing_length * q_025 / nu_
            w_inv = 0.5 * (1.0 + np.tanh((re - RE_CRIT) / max(blend_width, 1e-30)))
            kh_raw = (
                (1.0 - w_inv) * (u_visc * q_025) + w_inv * inviscid_velocity
            ) * mixing_length

            # eddy_diffusivity_thermal scaling (SPIDER convention: positive = scale
            # factor, negative = fixed constant)
            if self._eddy_diff_thermal > 0:
                eddy = self._eddy_diff_thermal * kh_raw
            else:
                eddy = np.full_like(kh_raw, -self._eddy_diff_thermal)

            # Chemical eddy diffusivity from raw kh (before floor and thermal scaling), as SPIDER;
            # at w > 0 it takes the logistic weight, so stable faces outside the band carry none.
            if self._eddy_diff_chem > 0:
                kappac = self._eddy_diff_chem * kh_raw * kc_weight
            else:
                kappac = np.full_like(kh_raw, -self._eddy_diff_chem) * kc_weight

            if _probe_stable_k() > 0.0:
                eddy = _probe_overshoot(eddy, self._dSdr, _probe_stable_k(), np)
            if _probe_ov_f() > 0.0:
                self._ensure_basic_phase_boundary_cache()
                eddy = _probe_ov(eddy, self._dSdr, self._radii_basic, self._probe_P, self._dP_dr_basic, _probe_ov_f(), np)
            kh_mlt_1 = float(eddy[0 if _probe_cmb_local() else 1]) if len(eddy) >= 2 else 0.0
            kh_floor_0 = 0.0
            # Melt-fraction-modulated kappa_h floor on cells with dS/dr < D only (see
            # apply_kappah_floor for why cells with dS/dr >= D keep their raw value).
            # Mirrored in the JAX twin jax/phase.py.
            if self._kappah_floor > 0.0:
                phi_basic = np.asarray(self.phase_basic.melt_fraction()).flatten()
                phi_rheo = float(getattr(self.phase_basic, '_phi_rheo', 0.4))
                phi_width = float(getattr(self.phase_basic, '_phi_width', 0.15))
                if rheo_enabled:
                    f_floor = zero_anchored_weight(tanh_weight, phi_basic, phi_rheo, phi_width)
                else:
                    f_floor = tanh_weight(phi_basic, phi_rheo, phi_width)
                eddy = _probe_max(eddy, self._kappah_floor * f_floor * floor_mask, np)
                kh_floor_0 = float(self._kappah_floor * f_floor[0] * floor_mask[0])

            # CMB basic node: the mixing-length value of node 1 (SPIDER energy.c 220-223),
            # or the floor of node 0 under its own mask, whichever is larger.
            if len(eddy) >= 2:
                eddy[0] = _probe_max(kh_mlt_1, kh_floor_0, np)
            self._cmb_kh_inputs = (kh_mlt_1, kh_floor_0)
            return u_visc, re, eddy, kappac

        viscous_velocity, reynolds, self._eddy_diffusivity, self._kappac = mlt(nu, q_mlt_1)

        self._last_viscous_velocity = viscous_velocity
        self._last_reynolds = reynolds

        # ── Compute fluxes ───────────────────────────────────────────
        rho = np.asarray(self.phase_basic.density()).ravel()
        k = np.asarray(self.phase_basic.thermal_conductivity()).ravel()

        self._heat_flux = np.zeros_like(self._entropy_basic)
        self._mass_flux = np.zeros_like(self._entropy_basic)
        # Reset per-component diagnostic buffers for this update() pass.
        self._jcond = np.zeros_like(self._entropy_basic)
        self._jconv = np.zeros_like(self._entropy_basic)
        self._jgrav_heat = np.zeros_like(self._entropy_basic)
        self._jmix_heat = np.zeros_like(self._entropy_basic)

        # Ensure mesh dP/dr is populated (needed by conduction and mixing).
        # The cache is computed lazily from the mesh pressure profile and
        # only needs refreshing when the mesh changes.
        if self._conduction or self._mixing:
            self._ensure_basic_phase_boundary_cache()

        if self._conduction:
            # Conductive heat flux:
            #   F_cond = -k * [(T/Cp) * dS/dr + dT/dr|_adiabat]
            #
            # The total temperature gradient decomposes into a
            # superadiabatic part (proportional to the entropy gradient)
            # and an adiabatic part. The adiabatic gradient is computed
            # from the EOS table (dTdPs) rather than the thermodynamic
            # identity (-g*alpha*T/Cp), ensuring consistency with the
            # EOS property lookups at phase boundaries.
            #
            # Cp_safe clamps Cp from below at 100 J/kg/K to guard the
            # T/Cp factor against pathological EOS lookups. Production
            # MgSiO3 EOS stays well above this floor (typical Cp ~ 1000+
            # J/kg/K, latent-blend Cp_eff in mushy zone goes higher
            # still). If the floor activates, the superadiabatic term is
            # silently inflated relative to the true T/Cp. Static checks
            # on the loaded EOS table happen at load time in
            # ``EntropySolver._check_eos_floors``; this runtime guard
            # catches transient floor activations from out-of-bounds
            # (P, S) queries the static scan cannot anticipate. The
            # warning is throttled to one fire per EntropyState instance
            # to avoid log spam over thousands of RHS calls per step.
            Cp_safe = self._maybe_warn_cp_floor(
                Cp,
                floor=100.0,
                site='conduction',
                consequence=('F_cond superadiabatic term is biased upward at those points'),
                flag_name='_cp_floor_warned',
            )
            superadiabatic = (T / Cp_safe) * self._dSdr
            # Adiabatic gradient from EOS table: dT/dr|_ad = dTdPs * dPdr
            # where dPdr comes from the mesh pressure profile
            # (Adams-Williamson), not from -rho_material*g. Using the
            # mesh dPdr is essential because structural density differs
            # from EOS material density.
            dTdPs = np.asarray(self.phase_basic.dTdPs()).ravel()
            dTdrs_ad = dTdPs * self._dP_dr_basic
            self._jcond = -k * (superadiabatic + dTdrs_ad)
            self._heat_flux += self._jcond

        if self._convection:
            # F_conv = rho * T * kappa_h * (-dS/dr)
            # Positive when dS/dr < 0, negative on stable nodes with the floor (0 <= dS/dr < D)
            self._jconv = rho * T * self._eddy_diffusivity * (-self._dSdr)
            self._heat_flux += self._jconv

        if rheo_enabled:
            eta_diff_b = np.asarray(self.phase_basic.eta_diff()).ravel()
            phi_b_rheo = np.asarray(self.phase_basic.melt_fraction()).ravel()
            if rheo.stress_closure_mode == 'local':
                self._lid_state = None
                tau_y_b = np.asarray(self.phase_basic.tau_y()).ravel()
                eta_eff_b = _compute_effective_viscosity_core(
                    eta_diff=eta_diff_b,
                    stress_closure_mode='local',
                    unyielded_velocity=viscous_velocity,
                    mixing_length=q_mlt_1**0.25 * mixing_length,
                    tau_y=tau_y_b,
                    xp=np,
                )
            else:
                T_sol_b = self.phase_basic.solidus_temperature()
                T_sol_b_arr = np.asarray(T_sol_b).ravel() if T_sol_b is not None else None
                mu_mix_pass1 = np.asarray(self.phase_basic.viscosity()).ravel()
                kappa_th_b = k / (rho * np.maximum(Cp, 100.0))
                p_b_pos = np.maximum(np.asarray(self.phase_basic.pressure).ravel(), 0.0)
                lid_state = _compute_stagnant_lid_state_core(
                    radii=self._radii_basic,
                    temperature=T,
                    pressure=p_b_pos,
                    convective_flux=self._jconv,
                    total_flux=self._jcond + self._jconv,
                    solidus_temperature=T_sol_b_arr,
                    melt_fraction=phi_b_rheo,
                    params=rheo,
                    viscosity_solid=self.phase_basic._visc_solid,
                    phi_rheo=self.phase_basic._phi_rheo,
                    phi_width=self.phase_basic._phi_width,
                    unyielded_velocity=viscous_velocity,
                    viscosity_mixture=mu_mix_pass1,
                    density=rho,
                    gravity=np.abs(g),
                    thermal_expansivity=alpha,
                    thermal_diffusivity=kappa_th_b,
                    xp=np,
                )
                self._lid_state = lid_state
                eta_eff_b = _compute_effective_viscosity_core(
                    eta_diff=eta_diff_b,
                    tau_d=lid_state['tau_d_lid'],
                    tau_y_lid=lid_state['tau_y_lid'],
                    stress_closure_mode='lid',
                    w_lid=lid_state['w_lid'],
                    eta_i=lid_state['eta_i'],
                    xp=np,
                )
            self._eta_eff_basic = np.asarray(eta_eff_b).ravel()
            mu_pass2 = np.asarray(
                self.phase_basic.blend_viscosity_with_solid(self._eta_eff_basic)
            ).ravel()
            self.phase_basic._viscosity_val = mu_pass2
            self.phase_basic._rheology_viscosity_dirty = False
            viscous_velocity, reynolds, self._eddy_diffusivity, self._kappac = mlt(
                mu_pass2 / rho,
                q_factor(None if rheo.stress_closure_mode == 'local' else lid_state['theta']),
            )
            self._last_viscous_velocity = viscous_velocity
            self._last_reynolds = reynolds
            if self._convection:
                self._jconv = rho * T * self._eddy_diffusivity * (-self._dSdr)
            self._heat_flux = self._jcond + self._jconv
        else:
            self._lid_state = None

        check_mlt_diffusivities(
            self._dSdr, self._eddy_diffusivity, self._kappac, (alpha, T, Cp, g, nu)
        )
        if self._convection and self._jconv.size >= 2 and _probe_mode() not in ('c2', 'c3'):
            kh_mlt_1, kh_floor_0 = self._cmb_kh_inputs
            check_cmb_convective_flux(
                jconv_0=self._jconv[0],
                rho_t_0=rho[0] * T[0],
                dsdr_0=self._dSdr[0],
                kh_mlt_1=kh_mlt_1,
                kh_floor_0=kh_floor_0,
                threshold=self._convective_threshold,
                smooth=self._mlt_switch_width > 0.0,
            )

        if self._grav_sep:
            phi_b = np.asarray(self.phase_basic.melt_fraction()).ravel()
            v_rel = np.asarray(self.phase_basic.relative_velocity()).ravel()
            jgrav = rho * phi_b * (1.0 - phi_b) * v_rel

            # SPIDER JGRAV_BOTTOM_UP (energy.c:523-533): the weight of the unclipped gphi of the cell
            # below each face stops Jgrav where that cell is pure melt or solid (no CMB drain).
            if self._bottom_up_grav_sep:
                gphi_stag = (self._entropy_staggered - self._S_sol_stag) / self._dS_phase_stag

                if self._phase_smoothing == 'tanh':
                    # Width from matprop_smooth_width of the evaluator (0.01 when 0), so one
                    # setting drives both the property blend and the Jgrav smoothing.
                    smw = (
                        float(getattr(self.phase_basic, '_matprop_smooth_width', 0.0)) or 1.0e-2
                    )
                    smth_stag = _spider_get_smoothing(gphi_stag, smooth_width=smw)
                else:
                    gphi_clip = smooth_clip(gphi_stag)
                    smth_stag = 16.0 * gphi_clip**2 * (1.0 - gphi_clip) ** 2

                # Bottom-up: basic node i (interface between staggered
                # i-1 and i) sees the smoothing of staggered i-1 (the
                # cell BELOW).
                smth_basic = np.ones_like(jgrav)
                smth_basic[1:-1] = smth_stag[:-1]
                jgrav = jgrav * smth_basic

            self._mass_flux += jgrav

        # Zero mass fluxes at boundaries (SPIDER convention: no mass
        # transfer across CMB or surface, energy.c lines 282-285, 423-426)
        self._mass_flux[0] = 0.0
        self._mass_flux[-1] = 0.0
        self._jgrav_heat = self._mass_flux * np.asarray(self.phase_basic.latent_heat()).ravel()
        self._heat_flux += self._jgrav_heat

        if self._mixing:
            # Bower et al. (2018) Eq. 9 with T_fus: Jmix = -kappa_c rho T_fus dS_fus dphi/dr, with
            # dphi/dr from the cell fractions on the dS/dr stencil: continuous in S.
            self._ensure_basic_phase_boundary_cache()
            # Cell melt fraction from the cached phase boundaries rather than
            # phase_staggered.melt_fraction(), whose round-off noise unsettles the Jacobian.
            self._phi_mix_stag = mixing_melt_fraction(
                (self._entropy_staggered - self._S_sol_stag) / self._dS_phase_stag
            )
            xi_s = np.asarray(mesh.staggered.mass_radii).ravel()
            dphidr = np.zeros_like(self._dSdr)
            dphidr[1:-1] = np.diff(self._phi_mix_stag) / np.diff(xi_s)
            dphidr *= np.asarray(mesh.dxidr).ravel()
            jmix = -self._kappac * rho * self._T_fus_basic * self._dS_phase_basic * dphidr
            # Zero at the actual boundaries (no mass transfer across
            # CMB or surface)
            jmix[0] = 0.0
            jmix[-1] = 0.0
            self._jmix_heat = jmix
            self._heat_flux += self._jmix_heat

        # Snapshot basic-node EOS quantities for diagnostics. rho, T,
        # Cp are already evaluated above for the flux/MLT terms.
        self._rho_basic_diag = rho
        self._T_basic_diag = T
        self._cp_basic_diag = Cp
        self._phi_basic_diag = np.asarray(self.phase_basic.melt_fraction()).ravel()

        # ── Internal heating (power per unit mass [W/kg]) ────────────
        # Sources: radiogenic + tidal only. The volumetric work done by
        # phase segregation against the pressure gradient is already
        # implicit in the divergence of the Δh-weighted mass-flux
        # contributions to ``_heat_flux``: by definition Δh = Δu + P·Δv,
        # and on a hydrostatic column ∂Δh/∂r ⊃ Δv·∂P/∂r = −ρg·Δv, so
        # −∂/∂r(j·Δh) ⊃ +ρ·g·Δv·j already carries the volumetric-work
        # quantity. Adding an explicit Φ_vol source on top would
        # double-count. The Bower 2018 entropy form has no such source
        # either.
        n_stag = len(self._entropy_staggered)
        self._heating = np.zeros(n_stag)
        self._heating_radio = np.zeros(n_stag)
        self._heating_tidal = np.zeros(n_stag)

        if self._radionuclides:
            radio = 0.0
            for r in self._evaluator.radionuclides:
                radio += r.get_heating(time)
            self._heating += radio
            self._heating_radio[:] = radio

        if self._tidal:
            if len(self._tidal_array) == 1:
                tidal_term = np.full(n_stag, self._tidal_array[0])
            elif len(self._tidal_array) == n_stag:
                tidal_term = np.array(self._tidal_array)
            else:
                tidal_term = np.zeros(n_stag)
            self._heating += tidal_term
            self._heating_tidal[:] = tidal_term

    # ── Properties ───────────────────────────────────────────────────

    @property
    def heating(self) -> npt.NDArray:
        """Total internal heating [W/kg] at staggered nodes."""
        return self._heating

    @property
    def heating_radio(self) -> npt.NDArray:
        """Radiogenic heating contribution [W/kg] at staggered nodes."""
        return self._heating_radio

    @property
    def heating_tidal(self) -> npt.NDArray:
        """Tidal heating contribution [W/kg] at staggered nodes."""
        return self._heating_tidal

    @property
    def entropy_staggered(self) -> npt.NDArray:
        return self._entropy_staggered

    @property
    def entropy_basic(self) -> npt.NDArray:
        return self._entropy_basic

    @property
    def heat_flux(self) -> npt.NDArray:
        return self._heat_flux

    @property
    def eddy_diffusivity(self) -> npt.NDArray:
        return self._eddy_diffusivity

    @property
    def is_convective(self) -> npt.NDArray:
        """Mask of the basic nodes with dS/dr < 0. With a switch width w > 0 the mixing-length
        flux also acts where the mask is False, so it is the sign of dS/dr, not the set of nodes
        that convect."""
        return self._is_convective

    @property
    def dSdr(self) -> npt.NDArray:
        return self._dSdr

    # Per-component diagnostics on the basic-node heat-flux
    # accumulation. Each property mirrors one term so callers can
    # decompose F_total = jcond + jconv + jgrav + jmix without re-
    # running the flux assembly.
    @property
    def jcond(self) -> npt.NDArray:
        return self._jcond

    @property
    def jconv(self) -> npt.NDArray:
        return self._jconv

    @property
    def cmb_eddy_diffusivity_inputs(self) -> tuple[float, float]:
        """``(kh_mlt[1], floor[0])`` of the last update, the inputs of the CMB node rule."""
        return self._cmb_kh_inputs

    @property
    def jgrav_heat(self) -> npt.NDArray:
        return self._jgrav_heat

    @property
    def jmix_heat(self) -> npt.NDArray:
        return self._jmix_heat

    @property
    def phi_basic_diag(self) -> npt.NDArray:
        return self._phi_basic_diag

    @property
    def T_basic_diag(self) -> npt.NDArray:
        return self._T_basic_diag

    @property
    def cp_basic_diag(self) -> npt.NDArray:
        return self._cp_basic_diag

    @property
    def rho_basic_diag(self) -> npt.NDArray:
        return self._rho_basic_diag

    @property
    def eta_eff_basic(self) -> npt.NDArray:
        """Solid effective viscosity at basic nodes [Pa s]."""
        return self._eta_eff_basic

    @property
    def lid_state(self) -> dict | None:
        """Stagnant-lid diagnostic state dictionary from the last update, or ``None``."""
        return self._lid_state

    def capacitance_staggered(self) -> npt.NDArray:
        """Capacitance for entropy equation: rho * T [kg K / m^3].

        The entropy equation is: rho * T * dS/dt = -div(F) + sources.
        Compare T-formulation: rho * Cp * dT/dt = -div(F) + sources.
        """
        return self.phase_staggered.capacitance()

    # ── Compatibility with BoundaryConditions (expects State interface) ──

    @property
    def temperature_basic(self) -> npt.NDArray:
        """Temperature at basic nodes (derived from S via EOS)."""
        return self.phase_basic.temperature()

    def _match_surface_gradient(self) -> None:
        """Set dS/dr at the surface node from the half-cell temperature gradient (BC 5)."""
        _, t_surf, half_cell = self._surface_temperature_bc
        self._ensure_basic_phase_boundary_cache()  # fills _dP_dr_basic
        pb = self.phase_basic
        t_top_cell = float(np.ravel(self.phase_staggered.temperature())[-1])
        cp = max(100.0, float(np.ravel(pb.heat_capacity())[-1]))  # the Cp_safe floor
        t_node = float(np.ravel(pb.temperature())[-1])
        if not abs(t_node - t_surf) <= 1e-6 * t_surf:
            raise RuntimeError(f'surface node at {t_node} K, prescribed {t_surf} K (BC 5)')
        dtdr = (t_node - t_top_cell) / half_cell
        dtdr_ad = float(np.ravel(pb.dTdPs())[-1]) * float(self._dP_dr_basic[-1])
        self._dSdr[-1] = cp / t_node * (dtdr - dtdr_ad)

    @property
    def top_temperature(self) -> npt.NDArray:
        """Temperature at the outermost basic node [K]."""
        T_basic = self.phase_basic.temperature()
        return T_basic[-1:]  # keep as array for BC compatibility

    @property
    def bottom_temperature(self) -> npt.NDArray:
        """Temperature at the innermost basic node [K]."""
        T_basic = self.phase_basic.temperature()
        return T_basic[:1]

    def dTdr(self) -> npt.NDArray:
        """Temperature gradient at basic nodes (from T profile, for BCs)."""
        T_stag = self.phase_staggered.temperature()
        return self._evaluator.mesh.d_dr_at_basic_nodes(T_stag)
