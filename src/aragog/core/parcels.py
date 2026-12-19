"""Retained solid on a radial mesh and independent freezing of the residual liquid."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from aragog.core.alloy import DEPRESSING, ELEMENTS, eutectic, node_pressures
from aragog.core.inventory import advance, contact_fraction


def _cut(contact, mass, old, target):
    """Invert the solid mass [kg] at fixed composition for the contact temperature [K]."""
    high = np.maximum(contact[:-1], contact[1:])
    span = np.abs(np.diff(contact))

    # A previous cut can stay pinned as the liquid composition changes.
    def retained(t):
        """Solid mass [kg] in each shell with linear contact temperature in mass."""
        return np.maximum(old, mass * np.clip((high - t) / span, 0, 1))

    t = brentq(lambda x: retained(x).sum() - target, contact.min(), contact.max())
    return t, retained(t)


def _geometry(r, mass, solid, contact):
    """Central radius [m], disconnected liquid and a solid lid on the liquid."""
    liquid = np.flatnonzero(solid < mass)
    if not liquid.size:
        return r[-1], False, False
    i = liquid[0]
    fraction = solid[i] / mass[i] if contact[i] > contact[i + 1] else 0
    return (
        r[i] + fraction * (r[i + 1] - r[i]),
        bool(np.any(np.diff(liquid) > 1)),
        bool(solid[-1] > 0 and contact[-1] > contact[-2]),
    )


def _local(b, pressure, g, remaining, c, d, end, start):
    """Temperature [K], liquid mass [kg] and latent heat [J] up to local contact."""
    f = np.exp(np.linspace(np.zeros_like(end), np.log(end), 65))
    fractions = c[:, None, None] * f[None, :, :] ** (d[:, None, None] - 1)

    @jax.jit
    def liquidus(w, p):
        """Projected liquidus [K] at each parcel composition."""
        return b.melting_curve.t_melt(p, dict(zip(ELEMENTS, w)))

    # Without a depressing element the limit as H + N approaches unity is pure iron.
    curve_input = fractions if c[: len(DEPRESSING)].any() else np.zeros_like(fractions)
    temp = np.asarray(liquidus(jnp.asarray(curve_input), pressure)) / g
    # A parcel that reaches its limit on entry waits at its local liquidus.
    temp = np.minimum(temp, start)
    if not np.all(np.isfinite(temp) & (temp > 0)) or np.any(np.diff(temp, axis=0) > 1e-7):
        raise ValueError('non-monotone local liquidus during enrichment')
    liquid = f * remaining
    latent = b.latent_heat or (temp * g * b.ds_fusion)
    heat = np.cumsum(
        -np.diff(liquid, axis=0) * (b.latent_heat or (latent[1:] + latent[:-1]) / 2), axis=0
    )
    return temp, liquid, np.vstack((np.zeros_like(remaining), heat)), fractions


def _complete(path, b, pressure, g, r, residual, c, d, end, frozen):
    """Sum regular heat and store the separate isothermal jumps in J."""
    t0, s0, radius, h0, w0 = path.rows[-1]
    active = residual > 0
    liquid0 = residual[active]
    temp, liquid, heat, fractions = _local(
        b, pressure[active], g[active], liquid0, c, d, end[active], t0
    )
    beta = np.array([b.expansivity[k] for k in ELEMENTS])
    path.dense |= bool(np.any(beta @ fractions[:, -1] > 0.2))
    trapped = frozen[:, active] + c[:, None] * liquid0 - fractions[:, -1] * liquid[-1]
    final = trapped + fractions[:, -1] * liquid[-1]
    if not np.all(
        np.abs(final.sum(axis=1) + frozen[:, ~active].sum(axis=1) - path.initial)
        <= 1e-10 * path.total
    ):
        raise ValueError('final inventory does not close')
    jump = liquid[-1] * (b.latent_heat or temp[-1] * g[active] * b.ds_fusion)
    levels, group = np.unique(temp[-1], return_inverse=True)
    path.jump_temp = levels
    path.jump_heat = np.r_[0, np.cumsum(np.bincount(group, weights=jump))]
    path.jump_mass = np.r_[0, np.cumsum(np.bincount(group, weights=liquid[-1]))]
    path.jump_radius = np.minimum.accumulate(
        np.array([np.min(r[:-1][active][group == i]) for i in range(len(levels))])
    )
    path.jump_radius = np.r_[r[-1], np.maximum(path.jump_radius, radius)]
    grid = np.union1d(levels, np.linspace(levels[0], t0, 1025))
    growth, latent = np.zeros_like(grid), np.zeros_like(grid)
    for ts, ml, q in zip(temp[::-1].T, liquid[::-1].T, heat[::-1].T):
        growth += np.interp(grid, ts, ml[-1] - ml)
        latent += np.interp(grid, ts, q)
    path.rows.extend(
        (t, s0 + ds, radius, h0 + dh, w0)
        for t, ds, dh in zip(grid[-2::-1], growth[-2::-1], latent[-2::-1])
    )


def build(path, b, reference, n=2048):
    """Follow increasing solid mass to the first limit in the remaining liquid."""
    p, curve = b.profiles, b.melting_curve
    r = np.union1d(
        np.linspace(0, p.r_cmb, n + 1), b._radii_at(node_pressures(curve.composition))
    )
    mid = (r[:-1] + r[1:]) / 2
    mass = np.diff(np.asarray(p.enclosed_mass(r)))
    g = np.asarray(p.adiabat(r, 1.0))
    pressure, pm = p.pressure(r), p.pressure(mid)
    psi = np.asarray(p.potential(mid))
    bulk, d, beta = [
        np.array([values[k] for k in ELEMENTS])
        for values in (curve.composition, b.partition, b.expansivity)
    ]
    weights = np.array(
        [1 / np.asarray(eutectic(k, pm)[1]) for k in DEPRESSING]
        + [np.full_like(mid, a) for a in (0, 1, 1)]
    )
    end = np.maximum(
        contact_fraction(bulk, d, weights), contact_fraction(bulk, d, np.ones_like(d))
    )
    if reference:
        end[:] = b.outer_floor
    path.total = mass.sum()
    path.initial = path.total * bulk
    path.projected = bool(np.any(bulk @ weights > 1))
    path.outside = bool(curve.status(pm)['extrapolated'].any())
    path.band = path.lid = path.dense = False

    @jax.jit
    def liquidus(w, pres):
        """Contact curve [K] of the common liquid at each radial node."""
        return curve.t_melt(pres, dict(zip(ELEMENTS, w))) / g

    solid, frozen = np.zeros_like(mass), np.zeros((len(d), len(mass)))
    t = float(np.max(liquidus(bulk, pressure)))
    path.rows = [(t, 0.0, 0.0, 0.0, 0.0)]
    f = 1.0
    # A pressure shell ceases to constrain the liquid once it is all solid.
    for target in np.cos(np.linspace(0, np.pi / 2, 2 * n + 1)[1:]) ** 2:
        limit = end[solid < mass].max()
        if f <= limit:
            break
        f = max(target, limit)
        c = bulk * f ** (d - 1)
        curve_input = c if bulk[: len(DEPRESSING)].any() else bulk
        contact = np.asarray(liquidus(curve_input, pressure))
        t, new = _cut(contact, mass, solid, path.total * (1 - f))
        growth = new - solid
        frozen, work = advance(mass, solid, frozen, growth, bulk, d, beta, psi)
        radius, band, lid = _geometry(r, mass, new, contact)
        path.band |= band
        path.lid |= lid
        path.dense |= bool(beta @ c > 0.2)
        last, _, _, heat, gravity = path.rows[-1]
        latent = b.latent_heat or ((last + t) / 2 * (g[:-1] + g[1:]) / 2 * b.ds_fusion)
        path.rows.append((t, new.sum(), radius, heat + np.sum(latent * growth), gravity + work))
        solid = new
    path.isolation = t
    path.fraction = f
    path.frozen = frozen
    path.residual = mass - solid
    _complete(
        path,
        b,
        pm,
        (g[:-1] + g[1:]) / 2,
        r,
        path.residual,
        bulk * f ** (d - 1),
        d,
        np.minimum(1, end / f),
        frozen,
    )
    rows = np.array(path.rows).T
    del path.rows
    return rows
