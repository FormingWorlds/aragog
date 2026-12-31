"""JAX functions of the sub-grid surface lid (see ``aragog.surface_lid`` for the model).

All functions are JIT-compilable and differentiable.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from aragog.lid_balance import SurfaceLaw, balance, flux_error, heat_fault
from aragog.lid_supply import LidSupply, base_heat_supply, lid_growth_rate
from aragog.surface_lid import (
    _GL16,
    _S_SERIES,
    LID_CAP_FRAC,
    LID_CAP_WIDTH,
    LID_DELTA_FLOOR,
    LID_DH_MIN,
    LID_DT_MIN,
    LID_EXIST_WIDTH,
    LID_FLOOR_GAP,
    LID_FLOOR_WIDTH,
    LID_SHAPE_MAX,
    LID_SHAPE_MIN,
    LID_SLOPE_MIN,
    LID_T_S_MIN,
    LID_TAU_HIDDEN,
    LID_WEIGHT_FLOOR,
    PROFILE_PANELS,
    solid_weight,
)

jax.config.update('jax_enable_x64', True)

DAWSON_H: float = 0.25
DAWSON_WINDOW: float = 8.0
DAWSON_TERMS: int = math.ceil(DAWSON_WINDOW / DAWSON_H) + 1


# Search of the lid shape: residual relative to the stored heat, fewest and most Illinois steps.
_ROOT_RTOL = 1.0e-12
_ROOT_STEPS = (10, 64)


def dawson(x: jax.Array) -> jax.Array:
    """Dawson's integral F(x) = exp(-x^2) int_0^x exp(t^2) dt.

    Rybicki's sampling sum (Press et al. 2007, Numerical Recipes, 3rd ed., section 6.9),
    F(x) = lim_{h->0} pi^(-1/2) sum_{n odd} exp(-(x - n h)^2) / n, with the terms of n and -n
    paired as exp(-(x - n h)^2) (1 - exp(-4 n h x)) / n so that it has no cancellation near 0
    and no overflow at large x. With h = 0.25 and the terms with |x - n h| <= 8, the relative
    error against ``scipy.special.dawsn`` is below 1e-13 for |x| <= 75.

    Parameters
    ----------
    x : jax.Array
        Argument [-], any real value.

    Returns
    -------
    jax.Array
        F(x), odd in x, of the shape of ``x``.
    """
    x = jnp.asarray(x, dtype=float)
    sgn = jnp.where(x < 0.0, -1.0, 1.0)
    a = (sgn * x)[..., None]
    n_lo = jnp.maximum(1.0, 2.0 * jnp.floor((a - DAWSON_WINDOW) / (2.0 * DAWSON_H)) + 1.0)
    n = n_lo + 2.0 * jnp.arange(DAWSON_TERMS)
    terms = jnp.exp(-((a - n * DAWSON_H) ** 2)) * -jnp.expm1(-4.0 * DAWSON_H * n * a) / n
    return sgn * terms.sum(-1) / math.sqrt(math.pi)


def shape(s: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Slopes at the top and the base, and the mean, of the similarity profile f_s.

    The JAX form of :func:`aragog.surface_lid.shape`: ``(f'(0), f'(1), m)`` for the shape
    parameter ``s`` [-], with the series below ``|s| = 1e-6`` and Dawson's integral for
    ``s < 0``. Each branch is evaluated on a safe argument, so the gradient has no NaN.
    """
    s = jnp.asarray(s, dtype=float)
    series = (1.0 + s / 3.0, 1.0 - 2.0 * s / 3.0, 0.5 + s / 12.0)
    sp = jnp.where(s >= _S_SERIES, s, 1.0)
    mu = jnp.sqrt(sp)
    g = mu * math.sqrt(math.pi) * jax.scipy.special.erf(mu)
    grow = (2.0 * sp / g, 2.0 * sp * jnp.exp(-sp) / g, 1.0 + jnp.expm1(-sp) / g)
    sn = jnp.where(s <= -_S_SERIES, s, -1.0)
    nu = jnp.sqrt(-sn)
    dw = dawson(nu)
    thin = (nu * jnp.exp(sn) / dw, nu / dw, 1.0 + jnp.expm1(sn) / (2.0 * nu * dw))
    branch = jnp.where(s >= _S_SERIES, 1, jnp.where(s <= -_S_SERIES, 2, 0))
    return tuple(
        jnp.select([branch == 1, branch == 2], [a, b], c) for a, b, c in zip(grow, thin, series)
    )


def grey_flux(T_s: jax.Array, emissivity: jax.Array, T_eq: jax.Array) -> jax.Array:
    """Grey-body flux [W/m^2] of a surface at ``T_s`` [K] against ``T_eq`` [K]."""
    from scipy.constants import Stefan_Boltzmann

    return emissivity * Stefan_Boltzmann * (jnp.maximum(T_s, 0.0) ** 4 - T_eq**4)


def profile(s, x):
    """The similarity profile f_s(x), as :func:`aragog.surface_lid.profile`."""
    s, x = jnp.asarray(s, dtype=float), jnp.asarray(x, dtype=float)
    sp = jnp.where(s >= _S_SERIES, s, 1.0)
    mu = jnp.sqrt(sp)
    grow = jax.scipy.special.erf(mu * x) / jax.scipy.special.erf(mu)
    sn = jnp.where(s <= -_S_SERIES, s, -1.0)
    nu = jnp.sqrt(-sn)
    thin = jnp.exp(sn * (1.0 - x * x)) * dawson(nu * x) / dawson(nu)
    series = x + s * x * (1.0 - x * x) / 3.0
    return jnp.where(s >= _S_SERIES, grow, jnp.where(s <= -_S_SERIES, thin, series))


def profile_nodes(s):
    """Quadrature nodes and weights on [0, 1], as :func:`aragog.surface_lid.profile_nodes`."""
    g, w = (jnp.asarray(v) for v in _GL16)
    s = jnp.asarray(s, dtype=float)
    c_grow = jnp.minimum(0.5, 6.0 / jnp.sqrt(jnp.where(s > 0.0, s, 1.0)))
    c_thin = 1.0 - jnp.minimum(0.5, -15.0 / jnp.where(s < 0.0, s, -1.0))
    c = jnp.where(s > 0.0, c_grow, jnp.where(s < 0.0, c_thin, 0.5))
    u = jnp.linspace(0.0, 1.0, PROFILE_PANELS + 1)
    edges = jnp.concatenate([c * u, c + (1.0 - c) * u[1:]])
    half = 0.5 * jnp.diff(edges)[:, None]
    return (edges[:-1, None] + half * (g + 1.0)).ravel(), (half * w).ravel()


class Enthalpy(NamedTuple):
    """Heat content per volume H(T) as cubic pieces on the first ``n`` knots ``T`` (coefficients
    ``c``, highest power first) with linear continuation, and the density on the same knots.
    Knots past ``n`` are padding (``T = inf``), so tables of different knot counts share a shape."""

    T: jax.Array
    c: jax.Array
    slopes: jax.Array
    rho: jax.Array
    n: jax.Array


def enthalpy(hv, size: int | None = None) -> Enthalpy:
    """The JAX form of a :class:`aragog.surface_lid.LidEnthalpy`, padded to ``size`` knots.

    Raises
    ------
    ValueError
        When ``size`` is smaller than the knot count of the table.
    """
    import numpy as np
    from scipy.interpolate import PchipInterpolator

    kind, *v = hv.data
    if kind == 'linear':
        rho, cp, T_b, h_b = v
        T = np.array([T_b - 1.0e4, T_b + 1.0e4])
        H0 = rho * (h_b + cp * (T[0] - T_b))
        c, slopes, rho = np.array([[0.0], [0.0], [rho * cp], [H0]]), [rho * cp] * 2, [rho] * 2
    else:
        T, H, rho = v
        spline = PchipInterpolator(T, H)
        d = spline.derivative()
        c, slopes = spline.c, [float(d(T[0])), float(d(T[-1]))]
    n = len(T)
    pad = n if size is None else int(size)
    if pad < n:
        raise ValueError(f'pad size {pad} is below the {n} knots of the lid enthalpy table')
    T = np.concatenate([np.asarray(T, dtype=float), np.full(pad - n, np.inf)])
    c = np.concatenate([np.asarray(c, dtype=float), np.zeros((4, pad - n))], axis=1)
    rho = np.concatenate([np.asarray(rho, dtype=float), np.full(pad - n, rho[-1])])
    arrays = (jnp.asarray(a, dtype=jnp.float64) for a in (T, c, slopes, rho))
    return Enthalpy(*arrays, jnp.asarray(n, dtype=jnp.int32))


def enthalpy_H(e: Enthalpy, T):
    """H(T) [J/m^3] of a JAX enthalpy table, linear outside its knots."""
    T = jnp.asarray(T, dtype=float)
    T_end = e.T[e.n - 1]
    i = jnp.clip(jnp.searchsorted(e.T, T, side='right') - 1, 0, e.n - 2)
    dx = jnp.clip(T, e.T[0], T_end) - e.T[i]
    inside = ((e.c[0, i] * dx + e.c[1, i]) * dx + e.c[2, i]) * dx + e.c[3, i]
    H_lo, H_hi = e.c[3, 0], _H_end(e)
    below = H_lo + e.slopes[0] * (T - e.T[0])
    above = H_hi + e.slopes[1] * (T - T_end)
    return jnp.where(T < e.T[0], below, jnp.where(T > T_end, above, inside))


def _H_end(e: Enthalpy):
    k = e.n - 2
    dx = e.T[e.n - 1] - e.T[k]
    return ((e.c[0, k] * dx + e.c[1, k]) * dx + e.c[2, k]) * dx + e.c[3, k]


def profile_heat(e: Enthalpy, s, T_s, T_b):
    """Mean heat content [J/m^3] of a lid profile, as ``LidEnthalpy.profile_heat``."""
    x, w = profile_nodes(s)
    return jnp.dot(w, enthalpy_H(e, T_s + (T_b - T_s) * profile(s, x)))


def profile_density(e: Enthalpy, s, T_s, T_b):
    """Mean density [kg/m^3] of a lid profile, as ``LidEnthalpy.profile_density``."""
    x, w = profile_nodes(s)
    return jnp.dot(w, jnp.interp(T_s + (T_b - T_s) * profile(s, x), e.T, e.rho))


def _implicit_root(root, residual):
    """``root`` in value, with the implicit derivative of ``residual(root) = 0`` in the
    parameters that ``residual`` closes over."""
    root = jax.lax.stop_gradient(root)
    slope = jax.lax.stop_gradient(jax.grad(residual)(root))
    return root - (residual(root) - jax.lax.stop_gradient(residual(root))) / slope


def grey_surface_temperature(f0, d, T_b, k, emissivity, T_eq):
    """Surface temperature [K] of the grey-body balance, as
    :func:`aragog.surface_lid.grey_surface_temperature` (40 Newton steps from ``T_b``)."""
    from scipy.constants import Stefan_Boltzmann

    c = k * f0 / d

    def g(T):
        return grey_flux(T, emissivity, T_eq) - c * (T_b - T)

    def step(_, T):
        return T - g(T) / (4.0 * emissivity * Stefan_Boltzmann * T**3 + c)

    T = jax.lax.fori_loop(0, 40, step, jax.lax.stop_gradient(T_b))
    T = jnp.maximum(_implicit_root(T, g), T_eq)
    return jnp.where(T_b <= T_eq, T_b, T)


def _bracket_root(f, lo, hi, f_lo, f_hi, scale):
    """Root of an increasing ``f`` with ``f_lo < 0 < f_hi`` at ``[lo, hi]``: 12 bisection steps,
    then Illinois steps (regula falsi that halves the value of an end kept twice in a row), at
    least 10 and until ``|f| <= _ROOT_RTOL |scale|``, the bracket closes or 64 are done.
    The loop carries no derivative; :func:`_implicit_root` adds it at the root."""
    lo, hi, f_lo, f_hi, scale = map(jax.lax.stop_gradient, (lo, hi, f_lo, f_hi, scale))
    tol = _ROOT_RTOL * jnp.abs(scale)

    def bisect(_, c):
        lo, hi, f_lo, f_hi = c
        mid = 0.5 * (lo + hi)
        f_mid = jax.lax.stop_gradient(f(mid))
        below = f_mid < 0.0
        return (
            jnp.where(below, mid, lo),
            jnp.where(below, hi, mid),
            jnp.where(below, f_mid, f_lo),
            jnp.where(below, f_hi, f_mid),
        )

    def illinois(c):
        lo, hi, f_lo, f_hi, kept, *_, n = c
        den = f_hi - f_lo
        x = (lo * f_hi - hi * f_lo) / jnp.where(den > 0.0, den, 1.0)
        x = jnp.where(den > 0.0, jnp.clip(x, lo, hi), 0.5 * (lo + hi))
        f_x = jax.lax.stop_gradient(f(x))
        below = f_x < 0.0
        f_lo = jnp.where(below, f_x, jnp.where(kept == -1, 0.5 * f_lo, f_lo))
        f_hi = jnp.where(below, jnp.where(kept == 1, 0.5 * f_hi, f_hi), f_x)
        lo, hi = jnp.where(below, x, lo), jnp.where(below, hi, x)
        return lo, hi, f_lo, f_hi, jnp.where(below, 1, -1), x, f_x, n + 1

    def unsolved(c):
        lo, hi, *_, f_x, n = c
        width = 4.0 * jnp.finfo(float).eps * jnp.maximum(jnp.abs(lo), jnp.abs(hi))
        far = (jnp.abs(f_x) > tol) & (n < _ROOT_STEPS[1])
        return ((n < _ROOT_STEPS[0]) | far) & (hi - lo > width)

    lo, hi, f_lo, f_hi = jax.lax.fori_loop(0, 12, bisect, (lo, hi, f_lo, f_hi))
    start = (lo, hi, f_lo, f_hi, 0, 0.5 * (lo + hi), jnp.full_like(f_lo, jnp.inf), 0)
    *_, x, _, _ = jax.lax.while_loop(unsolved, illinois, start)
    return x


def surface_state(
    delta,
    E,
    T_b,
    k,
    emissivity,
    T_eq,
    delta_floor,
    e: Enthalpy,
    flux=0.0,
    F_atm=0.0,
    held=0.0,
    T_held=0.0,
    capped=0.0,
    cap=0.0,
    slope=0.0,
):
    """Grey-body surface of a lid with energy ``E`` [J/m^2], as
    :func:`aragog.surface_lid.surface_state`.

    With ``flux`` above 0.5 the surface carries the prescribed ``F_atm``, as
    :func:`aragog.surface_lid.flux_surface_state`; with ``held`` above 0.5 as well, the surface
    is at ``T_held``, at most ``T_b``, as :func:`aragog.surface_lid.fixed_surface_state`.
    With ``capped`` above 0.5 too, the surface carries at most ``cap``: where the held surface
    gives a flux above ``cap``, the lid takes the state of the flux ``cap + slope (T_s - T_held)``,
    as the NumPy rule (a second root, solved only in that case). A prescribed flux and a cap
    bound ``F_s``; the part above, which the least drop of the profile conducts, leaves ``q_b`` too.
    The root in ``s`` of ``Q(s) = E / delta`` comes from :func:`_bracket_root` over the shape
    bounds and carries the implicit derivative; at a clipped bound ``s`` is constant.

    Returns
    -------
    tuple of jax.Array
        ``(T_s, F_s, q_b, s, clipped, T_m)`` in the units and meaning of ``LidSurface``.
    """
    d = jnp.hypot(delta, delta_floor)
    q = E / jnp.maximum(delta, delta_floor)

    def T_s_flux(F, s):
        f0 = shape(s)[0]
        T_s = T_b - jnp.maximum(F, 0.0) * d / (k * jnp.maximum(f0, 1.0e-30))
        return jnp.minimum(jnp.maximum(T_s, LID_T_S_MIN), T_b - LID_DT_MIN)

    def T_s_of(s):
        return jnp.where(
            flux > 0.5,
            jnp.where(held > 0.5, jnp.minimum(T_held, T_b - LID_DT_MIN), T_s_flux(F_atm, s)),
            grey_surface_temperature(shape(s)[0], d, T_b, k, emissivity, T_eq),
        )

    def solve(T_of, F_max_of):
        def residual(s):
            return profile_heat(e, s, T_of(s), T_b) - q

        lo, hi = jnp.asarray(LID_SHAPE_MIN), jnp.asarray(LID_SHAPE_MAX)
        r_min, r_max = (jax.lax.stop_gradient(residual(v)) for v in (lo, hi))
        root = _bracket_root(residual, lo, hi, r_min, r_max, q)
        s_in = _implicit_root(root, residual)
        clipped = jnp.where(r_min >= 0.0, -1, jnp.where(r_max <= 0.0, 1, 0))
        s = jnp.select([clipped == -1, clipped == 1], [LID_SHAPE_MIN, LID_SHAPE_MAX], s_in)
        f0, f1, m = shape(s)
        T_s = T_of(s)
        dT = T_b - T_s
        F_s = k * dT * f0 / d
        excess = jnp.maximum(F_s - F_max_of(T_s), 0.0)
        return T_s, F_s - excess, k * dT * f1 / d - excess, s, clipped, T_s + m * dT

    def T_s_capped(s):
        G = k * jnp.maximum(shape(s)[0], 1.0e-30) / d
        robin = T_held + (G * (T_b - T_held) - cap) / (G + slope)
        robin = jnp.minimum(jnp.maximum(robin, LID_T_S_MIN), T_b - LID_DT_MIN)
        return jnp.where(slope > 0.0, robin, T_s_flux(cap, s))

    out = solve(T_s_of, lambda T_s: jnp.where((flux > 0.5) & (held <= 0.5), F_atm, jnp.inf))
    over = (flux > 0.5) & (held > 0.5) & (capped > 0.5) & (out[1] > cap)
    return jax.lax.cond(
        over, lambda: solve(T_s_capped, lambda T_s: cap + slope * (T_s - T_held)), lambda: out
    )


def convective_base_flux(dT, k, rho, cp, alpha, g, eta, ra_crit):
    """Boundary-layer flux [W/m^2], as :func:`aragog.surface_lid.convective_base_flux`."""
    pos = dT > 0.0
    dT_safe = jnp.where(pos, dT, 1.0)
    kappa = k / (rho * cp)
    q = k * dT_safe ** (4.0 / 3.0) * (alpha * rho * g / (ra_crit * kappa * eta)) ** (1.0 / 3.0)
    return jnp.where(pos, q, 0.0)


def stefan_rate(q_b, F_b, rho, dh, delta, h_top, delta_lo):
    """Base growth rate [m/s] and stop factor, as :func:`aragog.surface_lid.stefan_rate`."""
    r = (q_b - F_b) / (rho * jnp.maximum(dh, LID_DH_MIN))
    grow = jnp.clip((LID_CAP_FRAC - delta / h_top) / LID_CAP_WIDTH, 0.0, 1.0)
    melt = jnp.clip((delta - delta_lo) / delta_lo, -1.0, 1.0)
    f = jnp.where(r > 0.0, grow, jnp.where(r < 0.0, melt, 1.0))
    return r * f, f


def existence_weight(F_b, T_b, k, emissivity, T_eq, delta_on):
    """Weight [0, 1] of the lid, as :func:`aragog.surface_lid.existence_weight`."""
    from scipy.constants import Stefan_Boltzmann

    F_rad = grey_flux(T_b, emissivity, T_eq)
    inside = (F_b > 0.0) & (F_rad > 0.0) & (F_b < F_rad)
    F = jnp.where(inside, F_b, 0.5 * jnp.maximum(F_rad, 1.0))
    T_s = (F / (emissivity * Stefan_Boltzmann) + T_eq**4) ** 0.25
    d_eq = jnp.maximum(k * (T_b - T_s) / F, 1e-300)
    w = 0.5 * (1.0 + jnp.tanh(jnp.log10(d_eq / delta_on) / LID_EXIST_WIDTH))
    w = jnp.where(w > LID_WEIGHT_FLOOR, w, 0.0)
    return jnp.where(F_b <= 0.0, 1.0, jnp.where(inside, w, 0.0))


def lid_rates(
    *,
    delta,
    E_lid,
    surf,
    F_b,
    F_grid,
    w,
    rho,
    H_f,
    T_b,
    H_b,
    e,
    h_top,
    delta_lo,
    heating,
    F_open_total=None,
    front=1.0,
    dh_melt=0.0,
    supply=None,
):
    """Lid rates and the fluid flux, as :func:`aragog.surface_lid.lid_rates`; ``surf`` is the
    tuple of :func:`surface_state`. With ``F_open_total`` [W/m^2] the surface loses
    ``w F_s + F_open_total``, else ``w F_s + (1 - w) F_grid``.

    Returns
    -------
    tuple of jax.Array
        ``(ddelta, dE, F_top, F_fluid, w, stop, H_lid)`` as ``LidRates``.
    """
    T_s, F_s, q_b, s = surf[0], surf[1], surf[2], surf[3]
    dh = (H_f - H_b) / rho
    if supply is None:
        dh = jnp.where(F_b > q_b, jnp.maximum(dh, dh_melt), dh)
        r, stop = stefan_rate(q_b, F_b, rho, dh, delta, h_top, delta_lo)
        r = r * front
    else:
        melt, heat, retention, counterflow = supply
        _, stop = stefan_rate(q_b, F_b, rho, dh, delta, h_top, delta_lo)
        r, F_base, stop = lid_growth_rate(
            q_b,
            F_b,
            melt,
            rho,
            dh,
            heat,
            dh_melt,
            retention,
            counterflow,
            front=front,
            stop=stop,
            xp=jnp,
        )
    E_ph = delta_lo * profile_heat(e, 0.0, T_s, T_b)
    relax = (1.0 - w) / LID_TAU_HIDDEN
    ddelta = w * r - relax * (delta - delta_lo)
    H_lid = heating * delta * profile_density(e, s, T_s, T_b)
    dE = w * (q_b - F_s + H_b * r) - relax * (E_lid - E_ph) + H_lid
    F_open = (1.0 - w) * F_grid if F_open_total is None else F_open_total
    F_top = w * F_s + F_open
    F_fluid = F_top + dE - H_lid - H_f * ddelta
    if supply is not None:
        F_fluid = w * F_base + F_open + relax * (H_f * (delta - delta_lo) - (E_lid - E_ph))
    return ddelta, dE, F_top, F_fluid, w, stop, H_lid


class LidParams(NamedTuple):
    """Sub-grid lid data of one solver for the JAX right-hand side (SI units).

    ``e`` is the heat content per volume of the solid in temperature and ``hs`` the same in
    entropy, both at the top-cell pressure ``P``. ``dh_melt`` [J/kg] is the melt-back heat of
    the mush base, ``k_crust`` the conductivity of the crust below the lid (0 without conduction)
    and ``S_sol_cells`` the solidus entropy of each cell. ``convection`` is the 0/1 flag of
    ``energy.convection``; ``rheo``, ``closure_lid`` and ``fixed`` are 0/1 flags of the solid
    rheology, its 'lid' stress closure and its 'fixed' lid-base mode.
    """

    e: Enthalpy
    hs: Enthalpy
    P: float
    S_sol: float
    T_sol: float
    k: float
    emissivity: float
    T_eq: float
    delta_on: float
    delta_lo: float
    h_top: float
    area: float
    area_below: float
    held: float
    T_held: float
    capped: float
    cap: float
    slope: float
    volume_top: float
    rho: float
    ra_crit: float
    convection: float
    rheo: float
    closure_lid: float
    mush: float
    dh_melt: float
    k_crust: float
    S_sol_cells: jax.Array
    flux: float
    phi_k: Enthalpy
    fixed: float
    T_fixed: float
    contrast: float
    H_arr: float
    phi_rheo: float
    phi_width: float
    open_on: float = 0.0
    open_L: float = 0.0
    open_Fp: float = 0.0
    open_G: float = 0.0
    open_Gl: float = 0.0
    open_T_m0: float = 0.0
    side: int = -1
    supply: LidSupply | None = None


def floor_weight(S_f, S_sol):
    """The floor weight of :func:`aragog.surface_lid.floor_weight`."""
    x = jnp.clip((S_f - S_sol - LID_FLOOR_GAP) / LID_FLOOR_WIDTH, 0.0, 1.0)
    return jnp.minimum(x * x * x * (x * (6.0 * x - 15.0) + 10.0), 1.0)


def mush_base_flux(lp: LidParams, S_f, delta, F_in, q_conv):
    """The flux of :func:`aragog.surface_lid.mush_base_flux` from the table of ``Phi``."""
    F_k = enthalpy_H(lp.phi_k, S_f) / (0.5 * jnp.maximum(lp.h_top - delta, 1.0e-3))
    F_lo = F_in * lp.area_below / lp.area
    return F_lo + floor_weight(S_f, lp.S_sol) * (F_k + q_conv - F_lo)


def flux_weight(F_b, T_b, T_s, k, emissivity, T_eq, delta_on):
    """Weight [0, 1] of the lid, as :func:`aragog.surface_lid.flux_weight`."""
    F = jnp.where(F_b > 0.0, F_b, 1.0)
    d_eq = jnp.maximum(k * (T_b - T_s) / F, 1e-300)
    w = 0.5 * (1.0 + jnp.tanh(jnp.log10(d_eq / delta_on) / LID_EXIST_WIDTH))
    w = jnp.where(w > LID_WEIGHT_FLOOR, w, 0.0)
    return jnp.where(T_s >= T_b, 0.0, jnp.where(F_b <= 0.0, 1.0, w))


def lid_base(lp: LidParams, eos, S_f, T_f, phi_f, T_lid_iso):
    """Lid-base entropy, temperature and density, as the NumPy ``_lid_base_state``.

    With the mush base it is the smaller of the solidus and the fluid entropy ``S_f``. Else it is
    the solidus above the rheological transition and below it the rheological lid-base
    temperature on the EOS, capped at the solidus and at ``S_f``, blended in entropy.
    """
    from aragog.rheology import R_GAS
    from aragog.rheology_lid import _melt_ramp

    w_phi = _melt_ramp(phi_f, lp.phi_rheo, lp.phi_width, jnp)
    arrhenius = T_f - lp.contrast * R_GAS * T_f**2 / lp.H_arr
    T_rh = jnp.where(
        lp.closure_lid > 0.5, T_lid_iso, jnp.where(lp.fixed > 0.5, lp.T_fixed, arrhenius)
    )
    T_rh = jnp.maximum(T_rh, 1.0)
    capped = T_rh >= lp.T_sol
    S_rh = eos.entropy_at_temperature(lp.P, jnp.where(capped, lp.T_sol - 1.0, T_rh))
    S_rh = jnp.minimum(jnp.minimum(jnp.where(capped, lp.S_sol, S_rh), lp.S_sol), S_f)
    S_b = jnp.where(
        (lp.rheo > 0.5) & (w_phi < 1.0), w_phi * lp.S_sol + (1.0 - w_phi) * S_rh, lp.S_sol
    )
    S_b = jnp.where(lp.mush > 0.5, jnp.minimum(lp.S_sol, S_f), S_b)
    return dict(
        S_b=S_b,
        T_b=jnp.minimum(T_f, lp.T_sol) if lp.supply is not None else eos.temperature(lp.P, S_b),
        rho=lp.rho,
    )


def _balance_surface(lp, law, delta, energy, base):
    """Profile, cover, open flux and net flux with its size, on the branch ``lp.side`` that the
    solver holds, with implicit derivatives of both roots."""
    d = jnp.maximum(delta, LID_DELTA_FLOOR)
    q = energy / d

    def solve(s):
        """Heat balance at fixed trial shape."""
        gl = lp.k * jnp.maximum(shape(s)[0], LID_SLOPE_MIN) / d
        return balance(law, jnp.minimum(gl, law.skin), lp.side, jnp)

    def heat(s):
        """Heat per volume [J/m³] subject to the atmosphere tangent."""
        drop = jnp.maximum(LID_DT_MIN, solve(s).drop)
        return profile_heat(lp.e, s, base - drop, base) - q

    def invert(residual):
        """Find the shape within the admissible bounds."""
        lo, hi = jnp.asarray(LID_SHAPE_MIN), jnp.asarray(LID_SHAPE_MAX)
        rmin, rmax = residual(lo), residual(hi)
        root = _bracket_root(residual, lo, hi, rmin, rmax, q)
        val = _implicit_root(root, residual)
        flag = jnp.where(rmin >= 0.0, -1, jnp.where(rmax <= 0.0, 1, 0))
        return jnp.where(flag < 0, lo, jnp.where(flag > 0, hi, val)), flag

    initial = invert(lambda s: profile_heat(lp.e, s, base - LID_DT_MIN, base) - q)
    s, clipped = jax.lax.cond(
        solve(initial[0]).drop > LID_DT_MIN, lambda: invert(heat), lambda: initial
    )
    result = solve(s)
    drop = jnp.maximum(LID_DT_MIN, result.drop)
    f0, f1, m = shape(s)
    basal = result.lid + lp.k * drop * (f1 - f0) / d
    surf = (base - result.drop, result.lid, basal, s, clipped, base - (1.0 - m) * drop)
    return surf, result.w, result.open, result.size, result.net


def lid_top(
    lp: LidParams,
    eos,
    y_lid,
    S_f,
    top: dict,
    F_in,
    F_grid,
    T_lid_iso,
    heating,
    T_node=None,
    *,
    check=False,
):
    """The lid at the top cell of one RHS evaluation, as the NumPy ``_lid_evaluate``.

    ``top`` holds the top-cell temperature, density, heat capacity, conductivity, expansivity,
    gravity, viscosity and melt fraction. ``F_in`` is the flux into the top cell from below and
    ``F_grid`` the surface flux of the mesh [W/m^2]. With the surface tangent and a reference
    temperature, the melt and the lid share a surface in thermal equilibrium. With
    ``check=True`` the ledger also carries the fault of the local heat sum: ``heat_fault`` of the
    stored heat, infinite for a failed flux sum.

    Returns
    -------
    tuple
        ``(F_top, F_fluid, V_fluid, ddelta, dE, ledger, w)``: the surface loss and the fluid flux
        [W/m^2], the fluid volume of the top cell [m^3], the lid rates [m/s, W/m^2], the
        ledger terms ``(H_f, m_lid)``: the fluid heat content per volume [J/m^3] and the lid
        mass per area [kg/m^2], and the lid weight.
    """
    delta, E = y_lid[0], y_lid[1]
    base = lid_base(lp, eos, S_f, top['T'], top['phi'], T_lid_iso)
    H_f = enthalpy_H(lp.hs, S_f)
    q_conv = lp.convection * convective_base_flux(
        top['T'] - base['T_b'],
        top['k'],
        top['rho'],
        top['cp'],
        top['alpha'],
        jnp.abs(top['g']),
        top['eta'],
        lp.ra_crit,
    )
    mush = lp.mush > 0.5
    supply = None
    if lp.supply is None:
        F_b = jnp.where(
            mush,
            mush_base_flux(lp, S_f, delta, F_in, q_conv),
            jnp.maximum(jnp.maximum(q_conv, F_in), 0.0),
        )
        g = jnp.where(mush, floor_weight(S_f, lp.S_sol), 1.0)
    else:
        g = 1.0
        F_b, supply = base_heat_supply(
            lp.supply,
            S_f,
            q_conv,
            top['k'],
            top['rho'],
            top['cp'],
            top['alpha'],
            jnp.abs(top['g']),
            top['eta'],
            jnp,
        )
    shared = lp.open_on > 0.5

    def common():
        """Surface under the atmosphere tangent."""
        node = base['T_b'] if T_node is None else T_node
        law = SurfaceLaw(
            F_grid,
            lp.open_Fp,
            lp.open_G,
            base['T_b'] - lp.T_held,
            jnp.maximum(node - base['T_b'], 0.0),
            F_b,
            g,
            lp.k / lp.delta_on,
        )
        return _balance_surface(lp, law, delta, E, base['T_b'])

    def prescribed():
        """Surface with no common temperature constraint."""
        surf = surface_state(
            delta,
            E,
            base['T_b'],
            lp.k,
            lp.emissivity,
            lp.T_eq,
            LID_DELTA_FLOOR,
            lp.e,
            lp.flux,
            F_grid,
            lp.held,
            lp.T_held,
            lp.capped,
            lp.cap,
            lp.slope,
        )
        w = jnp.where(
            lp.flux > 0.5,
            flux_weight(
                F_b,
                base['T_b'],
                jnp.where(
                    lp.held > 0.5, lp.T_held, jnp.where(F_grid > 0.0, surf[0], base['T_b'])
                ),
                lp.k,
                lp.emissivity,
                lp.T_eq,
                lp.delta_on,
            ),
            existence_weight(F_b, base['T_b'], lp.k, lp.emissivity, lp.T_eq, lp.delta_on),
        )
        w = jnp.where(mush, 1.0 - g * (1.0 - w), w)
        op = (1.0 - w) * F_grid
        net = w * surf[1] + op
        return surf, w, op, abs(net), net

    surf, w, op, size, net = jax.lax.cond(shared, common, prescribed)
    profile_top = jnp.where(shared, jnp.minimum(surf[0], base['T_b'] - LID_DT_MIN), surf[0])
    H_b = enthalpy_H(lp.hs, base['S_b'])
    ddelta, dE, F_top, F_fluid, *_ = lid_rates(
        delta=delta,
        E_lid=E,
        surf=(profile_top, *surf[1:]),
        F_b=F_b,
        F_grid=F_grid,
        w=w,
        rho=base['rho'],
        H_f=H_f,
        T_b=base['T_b'],
        H_b=H_b,
        e=lp.e,
        h_top=lp.h_top,
        delta_lo=lp.delta_lo,
        heating=heating,
        F_open_total=op,
        front=jnp.where(mush, 1.0 - solid_weight(S_f - lp.S_sol, jnp), 1.0),
        dh_melt=lp.dh_melt,
        supply=supply,
    )
    m_lid = delta * profile_density(lp.e, surf[3], profile_top, base['T_b'])
    ledger = (H_f, m_lid)
    if check:
        bad = flux_error(
            w,
            F_top,
            F_fluid,
            surf[2],
            H_f - H_b,
            ddelta,
            net,
            w * surf[1],
            op,
            F_grid,
            size,
            jnp,
        )
        in_profile = profile_heat(lp.e, surf[3], profile_top, base['T_b'])
        d = jnp.maximum(delta, LID_DELTA_FLOOR)
        fault = d * heat_fault(in_profile, E / d, surf[4], w, jnp)
        fault = jnp.where(bad | ~(surf[0] > 0.0), jnp.inf, fault)
        fault = jnp.where(shared, fault, 0.0)
        if lp.supply is not None:
            valid = (base['T_b'] > 0) & (base['T_b'] <= top['T']) & jnp.isfinite(F_fluid)
            fault = jnp.where(valid, fault, 1.0)
        ledger = (*ledger, fault)
    return F_top, F_fluid, lp.volume_top - lp.area * delta, ddelta, dE, ledger, w
