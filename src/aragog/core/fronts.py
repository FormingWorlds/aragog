"""Radial phase intervals for retained solid of fixed composition.

The local contact temperature is the melting point divided by the unit adiabat.
On each monotone piece, one cut at the current CMB temperature gives both the
solid interval and its sensitivity. A double root has two neighbouring pieces.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline

from aragog.core._pytree import register_pytree
from aragog.core.alloy import AlloyLiquidus, node_pressures


def _table(budget):
    """Split the contact curve [K] at pressure joins and stationary radii [m]."""
    p, curve = budget.profiles, budget.melting_curve
    joins = np.array([0.0, p.r_cmb])
    if isinstance(curve, AlloyLiquidus):
        joins = np.union1d(joins, budget._radii_at(node_pressures(curve.composition)))
        joins = np.union1d(joins, budget._eutectic_radii())
    grids = [
        np.linspace(a, b, max(4, int(np.ceil(8192 * (b - a) / p.r_cmb))) + 1)
        for a, b in zip(joins[:-1], joins[1:])
    ]
    r = np.concatenate([g[:-1] for g in grids] + [joins[-1:]])
    melt = curve.t_melt(p.pressure(r))
    contact = np.asarray(melt / p.adiabat(r, 1.0))
    if not np.all(np.isfinite(contact) & (contact > 0)):
        raise ValueError('retained freezing needs finite positive contact temperatures')
    heat = budget.latent_heat if budget.latent_heat is not None else melt * budget.ds_fusion
    weight = np.asarray(4 * np.pi * r**2 * p.density(r) * heat)
    for a, b in zip(joins[:-1], joins[1:]):
        sl = slice(r.searchsorted(a), r.searchsorted(b) + 1)
        shape = CubicSpline(r[sl], contact[sl])
        turns = shape.derivative().roots(extrapolate=False)
        # A symmetric centre has zero slope. Ignore a root at the centre to roundoff.
        turns = turns[(turns > a + 1e-8 * p.r_cmb) & (turns < b - 1e-8 * p.r_cmb)]
        grid = np.union1d(r[sl], turns)
        shape = CubicSpline(grid, shape(grid))
        energy = CubicSpline(grid, CubicSpline(r[sl], weight[sl])(grid)).antiderivative()
        yield grid, shape, energy


@register_pytree
class RetainedFronts:
    """Monotone pieces of the contact curve and cumulative latent energy [J]."""

    def __init__(self, budget):
        grids, curves, integrals = zip(*_table(budget))
        self.radius = jnp.asarray(np.concatenate([g[:-1] for g in grids] + [grids[-1][-1:]]))
        self.coeff = jnp.asarray(np.hstack([c.c for c in curves]))
        self.contact = jnp.append(self.coeff[-1], curves[-1](grids[-1][-1]))
        offset = 0.0
        for grid, integral in zip(grids, integrals):
            integral.c[-1] += offset
            offset = integral(grid[-1])
        self.energy = jnp.asarray(np.hstack([s.c for s in integrals]))
        self.integral = jnp.append(self.energy[-1], offset)
        limits = np.cumsum([0] + [g.size - 1 for g in grids])
        t = np.asarray(self.contact)
        if np.any(np.diff(t) == 0):
            raise ValueError('retained freezing requires isolated radial contacts')
        turns = np.flatnonzero(np.diff(np.sign(np.diff(t)))) + 1
        self.edges = jnp.asarray(np.r_[0, turns, len(t) - 1], dtype=jnp.int32)
        self.events = np.unique(t[np.union1d(limits, self.edges)])

    def cut(self, t, delta=0.0):
        """Return the cut cell, offset [m] and absolute radial sensitivity [m/K]."""
        left, right = self.edges[:-1], self.edges[1:]
        start, end = self.contact[left], self.contact[right]
        rising = end > start
        active = (delta > jnp.minimum(start, end) - t) & (delta < jnp.maximum(start, end) - t)

        def bracket(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) // 2
            lower = (self.contact[mid] - t < delta) == rising
            return jnp.where(lower, mid, lo), jnp.where(lower, hi, mid)

        i, _ = jax.lax.fori_loop(0, self.radius.size.bit_length(), bracket, (left, right))
        at_left = jnp.where(rising, delta <= start - t, delta >= start - t)
        i = jnp.where(active, i, jnp.where(at_left, left, right - 1))
        a, b, c, d = self.coeff[:, i]
        width = self.radius[i + 1] - self.radius[i]
        target = (t - d) + delta

        def bisect(_, bounds):
            lo, hi = bounds
            mid = (lo + hi) / 2
            lower = (((a * mid + b) * mid + c) * mid < target) == rising
            return jnp.where(lower, mid, lo), jnp.where(lower, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 40, bisect, (jnp.zeros_like(width), width))
        x = (lo + hi) / 2
        # The Newton correction gives the implicit derivative after bisection.
        slope = jnp.where(active, (3 * a * x + 2 * b) * x + c, 1.0)
        x = x + (target - ((a * x + b) * x + c) * x) / slope
        x = jnp.where(active, x, jnp.where(at_left, 0.0, width))
        slope = jnp.where(active, (3 * a * x + 2 * b) * x + c, 1.0)
        return i, x, jnp.where(active, 1 / jnp.abs(slope), 0.0)

    def intervals(self, t):
        """Inner and outer radii [m] of the solid part of each monotone piece."""
        i, x, _ = self.cut(t)
        cut = self.radius[i] + x
        left, right = self.edges[:-1], self.edges[1:]
        rising = self.contact[right] > self.contact[left]
        return jnp.where(rising, cut, self.radius[left]), jnp.where(
            rising, self.radius[right], cut
        )

    def central_radius(self, t):
        """First liquid radius [m], or the core radius for complete freezing."""
        lo, hi = self.intervals(t)
        start, end = self.radius[self.edges[:-1]], self.radius[self.edges[1:]]
        return jnp.min(jnp.where(lo > start, start, jnp.where(hi < end, hi, self.radius[-1])))

    @jax.jit
    def capacity(self, t):
        """Sum of latent heat per metre times front speed per kelvin [J/K]."""
        i, x, speed = self.cut(t)
        a, b, c, d, _ = self.energy[:, i]
        return jnp.sum((((4 * a * x + 3 * b) * x + 2 * c) * x + d) * speed)

    @jax.jit
    def released(self, t, delta=0.0):
        """Latent energy [J] integrated over all frozen intervals."""
        i, x, _ = self.cut(t, delta)
        a, b, c, d, e = self.energy[:, i]
        at_cut = (((a * x + b) * x + c) * x + d) * x + e
        left, right = self.edges[:-1], self.edges[1:]
        rising = self.contact[right] > self.contact[left]
        at_cut = jnp.where(
            x == 0,
            self.integral[i],
            jnp.where(x == self.radius[i + 1] - self.radius[i], self.integral[i + 1], at_cut),
        )
        return jnp.sum(
            jnp.where(rising, self.integral[right] - at_cut, at_cut - self.integral[left])
        )
