"""Cumulative mass and heat along a reversible path of retained crystals."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq

from aragog.core._pytree import register_pytree
from aragog.core.alloy import AlloyLiquidus
from aragog.core.budget import OUTER_SUM_MAX
from aragog.core.fronts import RetainedFronts


def _iron(budget, fronts):
    """Rescale each iron contact [K] by the depression of the residual liquid.

    All radii have the same fractional depression. Their order of freezing
    therefore stays fixed even though the temperature of each contact changes.
    """
    p = budget.profiles
    curve = budget.melting_curve
    x = curve.light_element_fraction
    bulk = budget.c_light or x
    dep = curve.depression * x
    if not 0 < bulk < OUTER_SUM_MAX or (x and budget.c_light and x != budget.c_light):
        raise ValueError('specify one bulk fraction for the rejected solute')
    r = np.asarray(fronts.radius)
    mass = float(p.enclosed_mass(p.r_cmb))
    moment = CubicSpline(
        r, np.asarray(4 * np.pi * r**2 * p.density(r) * p.potential(r))
    ).antiderivative()
    # Resolve both ends of a band where its width scales as the square root of cooling.
    u = np.sin(np.linspace(0, np.pi / 2, 8193)) ** 2
    grid = np.unique(
        np.concatenate([a + (b - a) * u for a, b in zip(fronts.events[:-1], fronts.events[1:])])
    )[::-1]
    floor = max(bulk / OUTER_SUM_MAX, dep)

    @jax.jit
    def residual(t):
        """Liquid mass fraction above the limit for complete rejection."""
        a, b = fronts.intervals(t)
        return 1 - jnp.sum(p.enclosed_mass(b) - p.enclosed_mass(a)) / mass - floor

    contact = brentq(residual, grid[-1], grid[0])
    grid = np.union1d(grid, contact)[::-1]
    lo, hi = jax.jit(jax.vmap(fronts.intervals))(grid)
    dm = np.asarray(p.enclosed_mass(hi) - p.enclosed_mass(lo))
    solid = dm.sum(axis=1)
    central = np.asarray(jax.jit(jax.vmap(fronts.central_radius))(grid))
    limit = np.flatnonzero(grid == contact)[0]
    remaining = 1 - solid / mass
    remaining[limit:] = floor
    inventory = (mass - solid[: limit + 1]) * bulk / remaining[: limit + 1]
    if not np.all(np.abs(inventory - mass * bulk) <= 1e-10 * mass):
        raise ValueError('iron solute inventory does not close')
    ratio = (1 - dep / remaining) / (1 - dep)
    t = grid * ratio
    heat = np.asarray(jax.vmap(fronts.released)(grid))
    if budget.latent_heat is None:
        heat = np.r_[0, np.cumsum(np.diff(heat) * (ratio[1:] + ratio[:-1]) / 2)]
    # Only the liquid above the trapping limit exchanges solute.
    j = np.sum(moment(hi) - moment(lo), axis=1)
    work = budget.alpha_c * bulk * ((moment(r[-1]) - j) / remaining - moment(r[-1]))
    work[limit:] = work[limit]
    return t, solid, central, heat, work


@register_pytree
class EnrichedFronts:
    """Mass [kg], central radius [m] and heat [J] as functions of CMB temperature [K]."""

    def __init__(self, budget, *, reference=False):
        """Use complete rejection for the equal-molar-mass iron reference."""
        self.jump_temp = None
        if isinstance(budget.melting_curve, AlloyLiquidus):
            from aragog.core.parcels import build

            self._table(budget, *build(self, budget, reference))
            return
        if not reference:
            raise ValueError('no terminal law for an unidentified solute')
        self.bulk = budget.c_light or budget.melting_curve.light_element_fraction
        fixed = RetainedFronts(budget)
        t, solid, radius, heat, work = _iron(budget, fixed)
        # At zero melting temperature the remaining reference liquid freezes together.
        keep = np.r_[np.diff(t) < 0, True]
        self._table(budget, t[keep], solid[keep], radius[keep], heat[keep], work[keep])

    def _table(self, budget, t, solid, radius, heat, work):
        """Check the signed heat and store its interpolation coefficients in SI units."""
        sec = float(budget.secular_capacity())
        if not np.all(np.diff(heat + work) - sec * np.diff(t) > 0):
            raise ValueError('released heat must increase with cooling')
        data = np.column_stack((solid, radius, heat, work))[::-1]
        spline = PchipInterpolator(t[::-1], data)
        # Capacity is quadratic on each interval. Check both ends and any interior extremum.
        a, b, c, _ = spline.c[:, :, 2:].sum(axis=2)
        width = np.diff(spline.x)
        vertex = np.divide(-b, 3 * a, out=np.zeros_like(b), where=a != 0)
        x = np.stack((np.zeros_like(width), width, np.clip(vertex, 0, width)))
        if not np.all(sec > (3 * a * x + 2 * b) * x + c):
            raise ValueError('core heat capacity must stay positive between table entries')
        self.temp = jnp.asarray(spline.x)
        self.coeff = jnp.asarray(spline.c)
        self.events = np.array([t[-1], t[0]])
        if self.jump_temp is not None:
            self.events = np.unique(np.r_[self.events, self.isolation, self.jump_temp])
            # Warm edge of each plateau in order of increasing temperature.
            q = spline(self.jump_temp)
            self.edge_heat = q[:, 2] + q[:, 3]
            warm = sec * self.jump_temp - self.edge_heat + self.jump_heat[1:]
            if not np.all(np.diff(warm) > np.diff(self.jump_heat)[1:]):
                raise ValueError('overlapping eutectic enthalpy intervals')

    def jump_index(self, t):
        """Number of parcels with a plateau temperature at or below t [K]."""
        return jnp.searchsorted(self.jump_temp, t, side='right')

    def work(self, t):
        """Cumulative gravitational work released [J]."""
        return self._value(t, 3)

    def invert(self, start, target, sec):
        """Invert heat [J] between isothermal intervals on a single smooth branch.

        Return temperature [K], loss within the active plateau [J] and the
        signed energy [J] below the resolution of the temperature. All changes
        are relative to the warm edge if the start lies on a plateau.
        """
        grid, coeff = np.asarray(self.temp), np.asarray(self.coeff)

        def regular(t):
            """Latent and gravitational heat [J] without the isothermal jumps."""
            x = np.clip(t, grid[0], grid[-1])
            k = min(len(grid) - 2, np.searchsorted(grid, x, side='right') - 1)
            a, b, c, d = coeff[:, k, 2:].sum(axis=1)
            dx = x - grid[k]
            return ((a * dx + b) * dx + c) * dx + d

        current = np.searchsorted(self.jump_temp, start, side='right')
        q0 = regular(start)
        q = self.jump_heat - self.jump_heat[current]
        warm = sec * (self.jump_temp - start) + (q0 - self.edge_heat) + q[1:]
        warm[self.jump_temp == start] = 0.0
        i = np.searchsorted(warm, target)
        widths = np.diff(self.jump_heat)
        if i < len(warm) and warm[i] - target <= widths[i]:
            return float(self.jump_temp[i]), float(warm[i] - target), 0.0

        def residual(t):
            return sec * (t - start) + (q0 - regular(t)) + q[i] - target

        lo = self.jump_temp[i - 1] if i else grid[0]
        hi = self.jump_temp[i] if i < len(warm) else grid[-1]
        if i == 0:
            t = lo - residual(lo) / sec
        elif i == len(warm) and residual(hi) <= 0:
            t = hi - residual(hi) / sec
        elif residual(lo) >= 0:
            t = lo
        elif residual(hi) <= 0:
            t = hi
        else:
            t = brentq(residual, lo, hi, xtol=np.finfo(float).tiny)
        loss = widths[i] if i < len(warm) and t == hi else 0.0
        return float(t), float(loss), -float(residual(t))

    def _value(self, t, column, derivative=False):
        """Evaluate a column or its derivative with respect to cooling [1/K]."""
        x = jnp.clip(t, self.temp[0], self.temp[-1])
        i = jnp.clip(jnp.searchsorted(self.temp, x, side='right') - 1, 0, len(self.temp) - 2)
        dx = x - self.temp[i]
        a, b, c, d = self.coeff[:, i, column]
        if derivative:
            return jnp.where(
                (t > self.temp[0]) & (t < self.temp[-1]), -((3 * a * dx + 2 * b) * dx + c), 0
            )
        return ((a * dx + b) * dx + c) * dx + d

    def solid_mass(self, t):
        """Return the total frozen mass [kg]."""
        mass = self._value(t, 0)
        if self.jump_temp is not None:
            mass += self.jump_mass[-1] - jnp.asarray(self.jump_mass)[self.jump_index(t)]
        return mass

    def central_radius(self, t):
        """Return the radius of the connected central solid [m]."""
        radius = self._value(t, 1)
        if self.jump_temp is not None:
            radius = jnp.where(
                t <= self.isolation, jnp.asarray(self.jump_radius)[self.jump_index(t)], radius
            )
        return radius

    def capacity(self, t):
        """Return the latent heat per kelvin of cooling [J/K]."""
        return self._value(t, 2, True)

    def gravity(self, t):
        """Return the signed gravitational heat per kelvin of cooling [J/K]."""
        return self._value(t, 3, True)

    def released(self, t, delta=0.0):
        """Return latent and gravitational heat [J] since first contact."""
        x = t + delta
        heat = self._value(x, 2) + self.work(x)
        if self.jump_temp is not None:
            heat += self.jump_heat[-1] - jnp.asarray(self.jump_heat)[self.jump_index(x)]
        return heat
