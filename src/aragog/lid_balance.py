"""Surface temperature shared by the open melt, the conductive lid and the atmosphere."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq

from aragog.surface_lid import LID_EXIST_WIDTH, LID_WEIGHT_FLOOR

_N = 2.0 / (np.log(10.0) * LID_EXIST_WIDTH)
_EPS = 64.0 * np.finfo(float).eps
# Largest relative miss of the stored heat by the lid profile of an accepted state.
HEAT_RTOL = 1.0e-6
# Largest cover of a cold remnant whose heat lies outside the family of profiles (heat_fault).
REMNANT_COVER = 1.0e-3


class LidFluxError(RuntimeError):
    """An accepted state violates the surface heat balance."""


class SurfaceLaw(NamedTuple):
    """Data for one evaluation of the surface.

    Parameters
    ----------
    flux, slope : float
        Atmosphere flux [W/m²] and derivative [W/m²/K] at the reference temperature.
    skin : float
        Conductance of the open skin [W/m²/K].
    offset, excess : float
        Base minus reference and melt minus base temperatures [K].
    basal : float
        Supply from the fluid [W/m²].
    floor : float
        Fraction still subject to the steady crust criterion [0, 1].
    onset : float
        Conductivity divided by onset thickness [W/m²/K].
    """

    flux: float
    slope: float
    skin: float
    offset: float
    excess: float
    basal: float
    floor: float
    onset: float


class Balance(NamedTuple):
    """Drop [K], cover, lid flux per lid area, open and net flux per total area [W/m²],
    sum of the absolute terms of the net flux [W/m²],
    signed distance from loss of the selected root, and branch (-1 low or +1 high cover).
    """

    drop: float
    w: float
    lid: float
    open: float
    net: float
    size: float
    margin: float
    side: int


def _extrema(a, b, c, e, xp):
    """Return the ends of the stable parts, low and high, in the steady crust fraction h.

    Notes
    -----
    For x = T_b - T_s = N/D, N = c - e(1-h), D = a + b(1-h), the basal supply
    is proportional to x ((1-h)/h)^(1/n). A cover is stable where it falls with h, that is where
    P = N D - n h(1-h) (ea + bc) = A h^2 + B h + C is above 0. P(1) = ac.

    For c > e, P(0) > 0 and the stable parts end at both roots of P, which need A > 0. For c <= e
    an open surface cannot cool below the base, so h = 0 is stable. P(0) <= 0 then leaves 1 root
    in (0, 1) for either sign of A, the end of the high part. It reaches 1 at c = 0.
    """
    factor = _N * (e * a + b * c)
    A = factor - e * b
    B = e * (a + b) - (c - e) * b - factor
    C = (c - e) * (a + b)
    disc = B * B - 4 * A * C
    root = xp.sqrt(xp.where(disc > 0.0, disc, 0.0))
    # Each root in the form without a difference of 2 nearly equal terms.
    q = xp.where(B < 0.0, root - B, -(root + B))
    q = xp.where(q == 0.0, 1.0, q)
    lo = 2.0 * C / q
    hi = xp.where(B < 0.0, 0.5 * q / xp.where(A == 0.0, 1.0, A), lo)
    two = (c > e) & (A > 0.0) & (B < 0.0) & (disc > _EPS * B * B) & (hi > lo) & (hi < 1.0)
    one = (c <= e) & (b + e > 0.0)
    hi = xp.where(c > 0.0, xp.clip(hi, 0.0, 1.0), 1.0)
    return xp.where(two, lo, 0.0), xp.where(two | one, hi, 1.0), two | one


def _hill(x, basal, onset, xp):
    """Steady crust fraction at drop x [K], with the cuts of flux_weight."""
    r = xp.where(x > 0.0, x, 1.0) * onset / xp.where(basal > 0.0, basal, 1.0)
    # The low-cover tail determines the Stefan rate even for h near zero.
    z = _N * xp.log(r)
    small = xp.exp(-xp.abs(z))
    h = xp.where(z >= 0.0, 1.0, small) / (1.0 + small)
    return xp.where(
        x <= 0.0, 0.0, xp.where(basal <= 0.0, 1.0, xp.where(h > LID_WEIGHT_FLOOR, h, 0.0))
    )


def _root(residual, lo, hi, xp):
    """Root on a stable interval or the limiting endpoint during a trial past the fold."""
    if xp is np:
        if residual(lo) >= -_EPS:
            return lo
        if residual(hi) <= _EPS:
            return hi
        return brentq(residual, lo, hi, xtol=1.0e-24, rtol=1.0e-15)
    import jax

    def bisect(_, bounds):
        """Keep the half with the stable zero."""
        left, right = bounds
        mid = 0.5 * (left + right)
        lower = residual(mid) < 0.0
        return xp.where(lower, mid, left), xp.where(lower, right, mid)

    left, right = jax.lax.fori_loop(0, 80, bisect, (lo, hi))
    root = jax.lax.stop_gradient(0.5 * (left + right))
    r, grad = jax.value_and_grad(residual)(root)
    # Implicit derivative on the stable branch. At the fold use the limiting endpoint.
    h = root - (r - jax.lax.stop_gradient(r)) / jax.lax.stop_gradient(
        xp.where(grad > 0.0, grad, 1.0)
    )
    return xp.where(residual(lo) >= -_EPS, lo, xp.where(residual(hi) <= _EPS, hi, h))


def _branch(law, gl, side, seed, xp):
    """Bracket the stable part of the inverse supply law and measure its signed margin."""
    g = law.floor
    a, b = law.slope + gl, g * (law.skin - gl)
    c, e = law.flux + law.slope * law.offset, g * law.skin * law.excess

    def residual(h):
        """Excess steady crust fraction at the drop required by the heat balance."""
        x = (c - e * (1.0 - h)) / (a + b * (1.0 - h))
        return h - _hill(x, law.basal, law.onset, xp)

    lower, upper, pair = _extrema(a, b, c, e, xp)
    left = xp.where(c <= e, 1.0, residual(lower))
    right = -residual(upper)
    h0 = (seed - 1.0 + g) / xp.where(g > 0.0, g, 1.0)
    r0 = residual(xp.clip(h0, 0.0, 1.0))
    between = (h0 > lower) & (h0 < upper)
    ambiguous = (side == 0) & pair & between & (xp.abs(r0) <= _EPS)
    if xp is np and ambiguous:
        raise ValueError('The initial lid cover is on an unstable surface equilibrium')
    # A cold start follows the imbalance on its side of the repelling root.
    high = (left < 0.0) | ((right >= 0.0) & ((h0 >= upper) | (between & (r0 < 0.0))))
    high = xp.where(side == 0, high, side > 0)
    lo = xp.where(pair & high, upper, 0.0)
    hi = xp.where(pair & ~high, lower, 1.0)
    h = _root(residual, lo, hi, xp)
    margin = xp.where(pair, xp.where(high, right, left), 1.0)
    high = xp.where(pair, high, h > 0.5)
    return xp.where(ambiguous, xp.nan, h), margin, xp.where(high, 1, -1)


def balance(law: SurfaceLaw, gl: float, side: int = 0, seed: float = 0.0, xp=np) -> Balance:
    """Solve the surface balance for a prescribed lid conductance.

    Parameters
    ----------
    law : SurfaceLaw
        Current temperatures, atmosphere tangent and supply.
    gl : float
        Positive lid conductance [W/m²/K], at most the conductance of the skin.
    side : int
        Stable branch held through a solver segment. Zero selects from the initial cover.
    seed : float
        Initial covered fraction [0, 1].
    xp : module
        NumPy or jax.numpy.

    Returns
    -------
    Balance
        The open flux vanishes at full cover. A negative margin indicates a trial beyond
        the end of the stable branch. The fluxes there use its limiting area.
    """
    if xp is np and not (
        np.all(np.isfinite((*law, gl, seed)))
        and 0.0 < gl <= law.skin
        and law.slope >= 0.0
        and law.excess >= 0.0
        and law.onset > 0.0
        and 0.0 <= law.floor <= 1.0
        and 0.0 <= seed <= 1.0
        and side in (-1, 0, 1)
    ):
        raise ValueError('Invalid data for the surface heat balance')
    h, margin, branch = _branch(law, gl, side, seed, xp)
    w = (1.0 - law.floor) + law.floor * h
    return at_cover(law, gl, w, margin, branch)


def at_cover(law: SurfaceLaw, gl: float, w: float, margin=1.0, branch=0) -> Balance:
    """Return the common surface temperature drop and fluxes at fixed cover.

    Parameters
    ----------
    law : SurfaceLaw
        Temperatures, supply and atmosphere tangent at this state.
    gl : float
        Lid conductance [W/m²/K].
    w : float
        Fraction of the surface under the lid.
    margin, branch
        Signed margin and branch from the cover equation, if available.
    """
    skin = (1.0 - w) * law.skin
    d = law.slope + w * gl + skin
    c = law.flux + law.slope * law.offset
    drop = (c - skin * law.excess) / d
    op = skin * ((law.slope + w * gl) * law.excess + c) / d
    net = law.flux + law.slope * (law.offset - drop)
    size = abs(law.flux) + law.slope * (abs(law.offset) + abs(drop))
    return Balance(drop, w, gl * drop, op, net, size, margin, branch)


def branch_rank(margin, clipped, w, seed):
    """Order of the two branches at a call start; the lower number is taken.

    A stable cover comes first, then a profile that holds the stored heat (``clipped`` 0), then
    the cover nearest to the saved one. Covers are in [0, 1], so no criterion undoes one before.
    """
    return 4.0 * (margin <= 0.0) + 2.0 * (clipped != 0) + abs(w - seed)


def profile_surface(law, delta, energy, base, k, hv, side, seed):
    """Lid profile and surface that hold the stored heat, on the branch nearest to the seed.

    Parameters
    ----------
    law, delta, energy, base, k, hv
        As for held_surface.
    side : int
        Branch held through a solver segment (-1 low, +1 high cover). Zero solves both and takes
        the one that comes first in :func:`branch_rank`.
    seed : float
        Saved cover [0, 1].

    Returns
    -------
    tuple
        LidSurface and Balance. Without a profile for the heat on the stable branch, the shape is
        at its bound and :func:`check_heat` refuses the accepted state.
    """
    if side != 0:
        return held_surface(law, delta, energy, base, k, hv, side)

    def rank(pair):
        """Rank of a surface and its balance."""
        surf, out = pair
        return branch_rank(out.margin, surf.clipped, out.w, seed)

    return min((held_surface(law, delta, energy, base, k, hv, i) for i in (-1, 1)), key=rank)


def held_surface(law, delta, energy, base, k, hv, side):
    """Solve the heat constraint and the surface balance on one branch of the cover.

    Parameters
    ----------
    law, side
        As for balance, with the side -1 or +1, so that the heat is continuous in the shape.
    delta, energy, base, k : float
        Lid thickness [m], heat per area [J/m²], base temperature [K] and
        conductivity [W/m/K].
    hv : LidEnthalpy
        Heat and density of the lid material.

    Returns
    -------
    tuple
        LidSurface and Balance. The minimum drop applies only to the profile.
        Subtract the same excess flux on both faces to preserve its heat rate.
    """
    from aragog import surface_lid as lid

    d = max(delta, lid.LID_DELTA_FLOOR)
    q = energy / d

    def solve(s):
        """Apply the area balance at a trial shape."""
        gl = k * max(lid.shape(s)[0], lid.LID_SLOPE_MIN) / d
        return balance(law, min(gl, law.skin), side)

    def heat(s):
        """Heat per volume [J/m³] of a trial profile."""
        drop = max(lid.LID_DT_MIN, solve(s).drop)
        return hv.profile_heat(s, base - drop, base)

    s, clipped = lid._shape_of_energy(
        q, lambda s: hv.profile_heat(s, base - lid.LID_DT_MIN, base)
    )
    result = solve(s)
    if result.drop > lid.LID_DT_MIN:
        s, clipped = lid._shape_of_energy(q, heat)
        result = solve(s)
    drop = max(lid.LID_DT_MIN, result.drop)
    f0, f1, m = lid.shape(s)
    basal = result.lid + k * drop * (f1 - f0) / d
    surf = lid.LidSurface(
        base - result.drop,
        result.lid,
        basal,
        s,
        clipped,
        base - (1.0 - m) * drop,
        T_profile=base - drop,
    )
    return surf, result


def flux_error(w, top, fluid, basal, enthalpy, rate, loss, covered, op, flux, size, xp=np):
    """Flag a failed surface sum or heat flux through a covered cell.

    All fluxes are per total area [W/m²]. Enthalpy is the difference across
    the front [J/m³] and rate is its speed [m/s]. The absolute terms set the
    round-off scale; size [W/m²] is their sum in the loss, whose slope terms can
    cancel. The full-cover test also permits one part per million of
    the imposed flux for cancellation in the Stefan balance.
    """
    scale = size + xp.abs(covered) + xp.abs(op) + xp.abs(top)
    surface = xp.abs(top - loss) <= _EPS * scale
    stefan = enthalpy * rate
    tol = 1.0e-6 * xp.abs(flux) + _EPS * (xp.abs(fluid) + xp.abs(basal) + xp.abs(stefan))
    closed = (op == 0.0) & (xp.abs(fluid - (basal - stefan)) <= tol)
    terms = xp.stack(
        (w, top, fluid, basal, enthalpy, rate, loss, covered, op, flux, stefan, scale, tol)
    )
    finite = xp.all(xp.isfinite(terms))
    area = xp.abs(top - (covered + op)) <= _EPS * scale
    return xp.logical_not(
        finite & (w >= 0.0) & (w <= 1.0) & surface & area & ((w != 1.0) | closed)
    )


def heat_fault(profile, stored, clipped, w, xp=np):
    """Relative miss of the stored heat: 0 for a lid that holds it, positive or not a number
    where the lid is refused, negative for an admitted remnant.

    Both heats are per volume [J/m³]. A cold remnant below open melt has no profile of the family
    (``clipped``). It passes up to the cover ``REMNANT_COVER``: with 200 W/m²/K through the open
    surface and 0.113 W/m²/K through the remnant, its area then has 6e-7 of the conductance of the
    surface, and its heat stays in the lid energy.
    """
    miss = xp.abs(profile - stored) / xp.abs(stored)
    remnant = (clipped != 0) & (w <= REMNANT_COVER)
    return xp.where(miss <= HEAT_RTOL, 0.0, xp.where(remnant, -miss, miss))


def check_heat(ev, hv):
    """Reject an accepted state whose lid profile does not hold the stored heat.

    Parameters
    ----------
    ev : object
        Lid evaluation with the thickness [m], the heat [J/m²], the profile and the surface.
    hv : LidEnthalpy
        Heat of the lid material.

    Returns
    -------
    float
        Heat outside the profile of an admitted remnant [J/m²], 0 for every other lid.

    Raises
    ------
    RuntimeError
        When :func:`heat_fault` refuses the state.
    """
    if ev.surface is None:
        return 0.0
    from aragog.surface_lid import LID_DELTA_FLOOR

    profile = hv.profile_heat(ev.surf.s, ev.surf.profile_top, ev.T_b)
    stored = ev.E / max(ev.delta, LID_DELTA_FLOOR)
    fault = heat_fault(profile, stored, ev.surf.clipped, ev.surface.w)
    if not fault <= 0.0:
        raise RuntimeError(
            f'The lid profile misses the stored heat {ev.E:.9g} J/m² by {fault:.2g} of it: '
            f'thickness {ev.delta:.9g} m, base {ev.T_b:.9g} K, cover {ev.surface.w:.9g}, '
            f'shape {ev.surf.s:.9g}'
        )
    return -float(fault) * abs(ev.E)


def check_flux(ev, flux):
    """Reject a nonphysical surface or an inconsistent flux on an accepted state."""
    r, b = ev.rates, ev.surface
    if b is None:
        return
    if not (ev.surf.T_s > 0.0 and np.all(np.isfinite(b))):
        raise RuntimeError('No physical equilibrium of the lid surface')
    if flux_error(
        r.w,
        r.F_top,
        r.F_fluid,
        ev.surf.q_b,
        ev.H_f - ev.H_b,
        r.ddelta,
        b.net,
        r.w * ev.surf.F_s,
        b.open,
        flux,
        b.size,
    ):
        raise RuntimeError(
            f'Lid heat balance failed at cover {r.w:.9g}, '
            f'top {r.F_top:.9g}, atmosphere {b.net:.9g}, open {b.open:.9g}, '
            f'fluid {r.F_fluid:.9g}, basal {ev.surf.q_b:.9g} W/m²'
        )
