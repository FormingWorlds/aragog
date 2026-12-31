"""Falling iron crystals in a core with sulfur (``freezing = 'fall'``).

The core is a stack of shells from the centre with fixed masses ``dm_i``. The liquid of a shell
freezes iron when its sulfur mass fraction ``x`` is below the freezing composition ``F_i``, the
composition at which the Fe-S liquidus at the shell pressure equals the adiabatic temperature
of the shell. The crystals take no sulfur. Solid iron collects at the centre as the inner core
of mass ``m_ic``, so shell ``i`` holds the solid ``chi_i = clip(m_ic - Q_i, 0, dm_i)`` (``Q_i``
the mass below the shell) and the liquid ``dm_i - chi_i``.

At each knot of the core-mantle boundary temperature, :func:`advance` takes the shells to the
fixed point of 4 rules, applied in passes until no rule acts:

1. Front step. The lowest live shell on the inner core (a zone there acts as liquid) and the
   run of liquid shells above it mix; while their composition is below the freezing
   composition of that shell, the inner core takes the iron that brings it there. A shell that
   freezes whole hands its sulfur to the liquid above for the same mass of iron.
2. Sweep from the top. Liquid below its freezing composition ``F`` crystallises, the iron
   falls, and the light element stays in the mixed layer. Where ``F`` rises outward the shell is
   a zone: it holds its ``F`` and sheds the excess iron. Where it falls outward the layer reaches
   from the cold shell down to the shell with the highest ``F`` before ``F`` falls downward (the
   peak; of 2 shells with the same ``F``, the deeper one), and up to the first shell that holds
   more sulfur than the ``F`` of the peak. It ends at the ``F`` of the peak, which the peak holds
   as a zone. A cold zone whose ``F`` falls outward is the base of a layer with the liquid above
   it. Shed iron falls through zones, melts in the nearest liquid below, or joins the inner
   core. A liquid shell or a zone mixes with the liquid shell or zone directly below it when
   that one holds more sulfur, and the upper shell is then liquid. After each change the rules
   apply again, so a peak that becomes solid gives way to a new peak: a layer whose peak is the
   lowest live shell goes to the front step, which takes the shells one by one.
3. Mixing. Each run of liquid shells takes one composition. A mixing step that changes a
   composition counts as an action, so the shells are checked for cold liquid after it.
4. Volume rule. Liquid above the room of a shell rises to the next shell with liquid: a run of
   liquid shells takes it as a whole and mixes it, a zone takes it alone.

At the end of a knot no liquid shell or zone is below its freezing composition or holds more
sulfur than the liquid shell or zone directly above it.

The rules freeze a shell at the freezing composition of its centre, so their inner core grows in
steps of 1 shell. The inner core and the heat that a run uses have the surface where the liquid
on it is on its liquidus, between the shell centres (:meth:`SnowPath._surface`): they are smooth
in the core temperature. The state of the shells stays that of the rules.

The heat that the shells release between knots is ``L dm_ic + beta d(sum_i psi_i s_i)``, with
``s_i`` the sulfur mass of shell ``i``, ``psi_i`` its gravitational potential and ``beta`` the
compositional expansivity of sulfur: the latent heat of the inner-core growth plus the
gravitational energy of the sulfur that rises.

A core that warms above the lowest temperature it reached, ``t_min``, keeps its layers of sulfur
and its solid iron until iron melts at the surface of the inner core (:class:`MeltCurve`). The
melt is pure iron, denser than the liquid with sulfur above it: it stays below that liquid and no
shell changes its sulfur, so the melting takes ``L dm_ic`` and no gravitational energy. Above
``t_min`` the core is a function of its temperature, and freezes again on the same curve. The
model leaves out the slow dissolution of solid iron below its melting point and any mixing of the
layers.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from contextlib import suppress
from copy import copy
from dataclasses import dataclass
from operator import sub

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import PchipInterpolator

from aragog.core._pytree import register_pytree
from aragog.core.alloy import AlloyLiquidus, eutectic
from aragog.core.melting import IronMeltingCurve
from aragog.core.regime import LIN_FACTOR_MIN

SOLID, LIQUID, ZONE = 0, 1, 2
logger = logging.getLogger('fwl.' + __name__)

N_SHELLS = 800
STEP = 0.125  # K between knots of T_cmb
LOOKAHEAD = 50.0  # K below the lowest core temperature that a call's table reaches
TOL = 1e-13  # composition tolerance of the rules
GRAD_TOL = 1e-15  # an outward change of F above -GRAD_TOL counts as rising
ZONE_OPEN = 1e-6  # a zone more than this above F mixes again
MELT_ORDER = 5.0  # K that iron inside the inner core can be above its melting point
HEAT_MISS = 1e-3  # share of the heat flows of a call that its core heat can miss
_MIX_TOL = 1e-15  # smallest composition change that counts as a mixing action
END_TOL = TOL + 2.0 * _MIX_TOL  # the last mix moves each shell by _MIX_TOL (2 in a pair)
_BISECT = 64
_SOLVE_AFTER, _STILL = 200, 100  # passes before the direct solve, passes with the same kinds
_MAX_PASSES = 100_000
MAX_ROOTS = 100  # crystal events in 1 call
_LIQUIDUS = AlloyLiquidus({'S': 0.0})


class EutecticError(ValueError):
    """Core liquid at its eutectic composition, where FeS crystallises with the iron."""


class SulfurBudgetError(ValueError):
    """The core holds too little sulfur for any state of the shells at a knot."""


class ShellStateError(ValueError):
    """The rules reach no end state at a knot, or one that fails a check.

    Each retry of the call meets the same knot, so this is not a ``RuntimeError``, which a caller
    such as PROTEUS takes for a failed solve and skips.
    """


class DensityFactorError(ValueError):
    """Core liquid past the bound ``1 - beta x >= LIN_FACTOR_MIN`` of the core alloy density law."""


class MeltOrderError(ValueError):
    """A warm core whose iron melts inside the inner core, not at its surface.

    The bound ``MELT_ORDER`` of 5 K separates 2 groups of cores. On cores between a small core
    and that of the Earth, the melting temperature on the adiabat rises outward by 0.1 to 0.9 K
    near the centre: such a layer is thin and the order in which it melts does not matter. On a
    small core with a large thermal expansivity it rises by tens of K up to the core-mantle
    boundary, so its inner core would melt from the centre. The solid mass at a temperature is
    right in both cases, only its place is not, and 5 K above its melting point iron holds
    ``c_p 5 K / L``, under 1 % of its latent heat.
    """


class CoreHeatError(ValueError):
    """A call whose core heat is not the heat that flowed into the core.

    The error test of the integrator sees the core temperature and not the released heat, so a
    step across a pulse of heat can lose it with no message. ``HEAT_MISS`` is the last guard.
    """


_STOPS = (EutecticError, SulfurBudgetError, DensityFactorError)


@jax.jit
def _invert_sulfur(pressure, temperature, w_eutectic):
    """Sulfur mass fraction in (0, w_eutectic) where the Fe-S liquidus equals ``temperature``,
    by bisection (the liquidus falls with sulfur)."""
    t_liq = jax.vmap(lambda w, p: _LIQUIDUS.t_melt(p, {'S': w}))

    def halve(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        hot = t_liq(mid, pressure) > temperature
        return jnp.where(hot, mid, lo), jnp.where(hot, hi, mid)

    lo, hi = jax.lax.fori_loop(
        0, _BISECT, halve, (jnp.zeros_like(temperature), jnp.asarray(w_eutectic))
    )
    return 0.5 * (lo + hi)


@jax.jit
def _front_mass(t_cmb, sulfur, total, low, high, shells):
    """Inner-core mass [kg] in ``(low, high)`` whose surface is on the liquidus of the liquid
    above it, ``T_liq(P, x) = tau t_cmb`` with ``x = sulfur / (total - mass)``, by bisection;
    ``low`` where the liquid is above its liquidus everywhere.

    ``shells`` holds the mass inside each face [kg] and the cube of its radius [m^3], and per
    shell centre the radius squared [m^2], the pressure [Pa] and ``tau``: both are even in the
    radius, so they are taken linear in its square, also past the first and the last centre.
    """
    faces, cube, square, pressure, ratio = shells

    def halve(_, bounds):
        low, high = bounds
        mass = 0.5 * (low + high)
        r2 = jnp.interp(mass, faces, cube) ** (2.0 / 3.0)
        p, tau = (
            jnp.interp(r2, square, v, left='extrapolate', right='extrapolate')
            for v in (pressure, ratio)
        )
        cold = _LIQUIDUS.t_melt(p, {'S': sulfur / (total - mass)}) > tau * t_cmb
        return jnp.where(cold, mass, low), jnp.where(cold, high, mass)

    return jax.lax.fori_loop(0, _BISECT, halve, (low, high))[0]  # low itself without a root


def freezing_composition(liquidus, pressure, temperature):
    """Sulfur mass fraction at which the Fe-S liquidus equals ``temperature`` [K].

    Parameters
    ----------
    liquidus : AlloyLiquidus
        The liquidus to invert; its own composition is not used.
    pressure, temperature : array_like
        Pressure [Pa] and temperature [K] of each point.

    Returns
    -------
    w : numpy.ndarray
        The freezing composition: 0 at and above the melting point of pure iron, the eutectic
        composition at and below the eutectic temperature.
    past : numpy.ndarray of bool
        True below the eutectic temperature, where liquid iron and FeS crystallise together.

    Raises
    ------
    TypeError
        When ``liquidus`` is not an :class:`AlloyLiquidus`.
    ValueError
        When a pressure or temperature is not finite.
    """
    if not isinstance(liquidus, AlloyLiquidus):
        raise TypeError(f'the freezing composition needs an AlloyLiquidus, got {liquidus!r}')
    p = np.atleast_1d(np.asarray(pressure, dtype=float))
    t = np.broadcast_to(np.asarray(temperature, dtype=float), p.shape)
    if not np.all(np.isfinite(p) & np.isfinite(t)):
        raise ValueError('the freezing composition needs a finite pressure and temperature')
    t_fe = np.asarray(IronMeltingCurve.t_melt_pure(p))
    t_e, w_e = (np.asarray(v, dtype=float) for v in eutectic('S', p))
    w = np.asarray(_invert_sulfur(p, t, w_e))
    w = np.where(t >= t_fe, 0.0, np.where(t <= t_e, w_e, w))
    return w, t < t_e


class Column:
    """Shell state of the core.

    Parameters
    ----------
    mass : array_like
        Shell masses from the centre [kg], positive and finite.
    potential : array_like
        Gravitational potential of each shell [J/kg].
    x0 : float
        Sulfur mass fraction of the liquid at the start, in [0, 1).

    Attributes
    ----------
    m, s : numpy.ndarray
        Liquid mass and its sulfur mass per shell [kg].
    kind : numpy.ndarray
        ``SOLID``, ``LIQUID`` or ``ZONE`` per shell.
    m_ic : float
        Inner-core mass [kg].
    """

    def __init__(self, mass, potential, x0):
        mass = np.array(mass, dtype=float)
        psi = np.array(potential, dtype=float)
        if mass.ndim != 1 or mass.size == 0 or not np.all(np.isfinite(mass) & (mass > 0.0)):
            raise ValueError('shell masses must be a non-empty array of positive finite values')
        if psi.shape != mass.shape or not np.all(np.isfinite(psi)):
            raise ValueError(f'the potential needs {mass.size} finite values, got {psi.shape}')
        x0 = float(x0)
        if not 0.0 <= x0 < 1.0:
            raise ValueError(f'the sulfur mass fraction must lie in [0, 1), got {x0}')
        self.mass, self.psi = mass, psi
        self.below = np.concatenate(([0.0], np.cumsum(mass)[:-1]))
        self.m = mass.copy()
        self.s = x0 * mass
        self.kind = np.full(mass.size, LIQUID)
        self.m_ic = 0.0

    def copy(self) -> Column:
        """An independent copy of the state."""
        new = object.__new__(Column)
        new.mass, new.psi, new.below = self.mass, self.psi, self.below
        new.m, new.s, new.kind, new.m_ic = (
            self.m.copy(),
            self.s.copy(),
            self.kind.copy(),
            self.m_ic,
        )
        return new

    def solid(self) -> np.ndarray:
        """Inner-core mass in each shell [kg]."""
        return np.clip(self.m_ic - self.below, 0.0, self.mass)

    def moment(self) -> float:
        """``sum_i psi_i s_i`` [J], the potential energy of the sulfur."""
        return math.fsum(self.psi * self.s)


def _sum(values: np.ndarray) -> float:
    """``math.fsum`` of an array, 5 times faster on a list than on numpy scalars."""
    return math.fsum(values.tolist())


def _lowest_live(col: Column) -> int:
    live = np.flatnonzero(col.kind != SOLID)
    return int(live[0]) if live.size else col.mass.size


def _liquid_run(col: Column, i: int) -> tuple[int, int]:
    """First and last shell of the run of liquid shells that holds the liquid shell ``i``."""
    ends = np.flatnonzero(col.kind != LIQUID)
    k = int(np.searchsorted(ends, i))
    lo = int(ends[k - 1]) + 1 if k else 0
    return lo, int(ends[k]) - 1 if k < ends.size else col.mass.size - 1


def _pool(col: Column, i: int) -> slice:
    """The nearest run of liquid below shell ``i``, where iron shed at ``i`` melts; empty without
    one."""
    liquid = np.flatnonzero(col.kind[:i] == LIQUID)
    if not liquid.size:
        return slice(0, 0)
    lo, hi = _liquid_run(col, int(liquid[-1]))
    return slice(lo, hi + 1)


def _rain(col: Column, pool: slice, iron: float) -> None:
    """Shed iron melts in the liquid run ``pool`` (:func:`_pool`), or joins the inner core."""
    liquid = col.m[pool]
    total = np.add.reduce(liquid)
    if total > 0.0:
        liquid += iron * liquid / total
    else:
        col.m_ic += iron


def _front(col: Column, f: np.ndarray) -> tuple[bool, bool]:
    """Front step (rule 1). Returns whether it acted and whether a front stopped inside a shell."""
    acted = False
    while True:
        lo = _lowest_live(col)
        if lo == col.mass.size:
            return acted, False
        if col.kind[lo] == ZONE:  # the shell on the inner core is the front shell
            col.kind[lo], acted = LIQUID, True
        if f[lo] <= 0.0:
            return acted, False
        _, hi = _liquid_run(col, lo)
        run = slice(lo, hi + 1)
        m_run, s_run = _sum(col.m[run]), _sum(col.s[run])
        if m_run <= 0.0 or not s_run < (f[lo] - TOL) * m_run:
            return acted, False
        need = m_run - s_run / f[lo]
        if need >= col.m[lo] and hi > lo:
            above = slice(lo + 1, hi + 1)
            col.s[above] += col.s[lo] * col.m[above] / col.m[above].sum()
            col.m_ic += col.m[lo]
            col.m[lo] = col.s[lo] = 0.0
            col.kind[lo] = SOLID
            acted = True
            continue
        need = min(need, m_run)
        col.m[run] -= need * col.m[run] / m_run
        col.m_ic += need
        return True, True


def _strip(col: Column, f: np.ndarray, i: int) -> bool:
    """Mixed-layer crystallisation (rule 2) from the cold shell ``i``. Returns whether it acted.

    A cold liquid shell walks down its liquid run to the peak, the deepest shell before ``F``
    falls downward, and the layer reaches from the peak to the top of the run; a peak above the
    base of the run becomes a zone. A cold zone is the base of a layer with the run of liquid
    above it, which mixes with it first. The layer sheds the iron that brings it to the highest
    ``F`` of the walk, and the iron rains below the base of the layer. A cold layer whose peak is
    the lowest live shell is left to the front step (rule 1), so that a peak that freezes gives
    way to the next one.
    """
    n = col.mass.size
    if col.kind[i] == ZONE:
        hi = i
        while hi + 1 < n and col.kind[hi + 1] == LIQUID:
            hi += 1
        lo = base = i
        target = f[i]
        for j in range(i + 1, hi + 1):
            if f[j] < target - TOL:
                break
            target = max(target, f[j])
    else:
        lo, hi = _liquid_run(col, i)
        target, base = f[i], i
        for j in range(i - 1, lo - 1, -1):
            if f[j] < target - TOL:
                break
            target, base = max(target, f[j]), j
    top = i  # the layer ends below the first shell that holds more sulfur than the target
    while top < hi and not col.s[top + 1] > (target + TOL) * col.m[top + 1]:
        top += 1
    hi = top
    run = slice(base, hi + 1)
    m_run, s_run = _sum(col.m[run]), _sum(col.s[run])
    if col.kind[i] == LIQUID and base == _lowest_live(col) and s_run < (f[base] - TOL) * m_run:
        return True  # the front step acts on this run at the start of the next pass
    mixed = col.kind[i] == ZONE and _mix_run(col, i, hi)
    if target <= 0.0 or m_run <= 0.0 or not s_run < (target - TOL) * m_run:
        return mixed
    iron = m_run - s_run / target
    col.m[run] -= iron * col.m[run] / m_run
    if base > lo:
        col.kind[base] = ZONE
    _rain(col, _pool(col, base), iron)
    return True


def _sweep(col: Column, f: np.ndarray) -> bool:
    """Sweep from the top (rule 2). Returns whether it acted.

    The loop reads lists, which are 10 times faster than numpy scalars. They are read again after
    each change below the shell; iron that melts in ``pool`` counts once, at the top of the pool.
    """
    n, freeze = col.mass.size, f.tolist()
    acted, unmixed = False, True
    base = _lowest_live(col)  # no rule of the sweep makes a shell solid
    pool = m = s = kinds = None  # None where the shells changed
    for i in range(n - 1, -1, -1):
        if m is None or (pool is not None and i <= pool.stop):
            m, s, kinds, pool = col.m.tolist(), col.s.tolist(), col.kind.tolist(), None
        kind = kinds[i]
        if kind == SOLID or m[i] <= 0.0:
            continue
        if kind == LIQUID and (unmixed or i + 1 == n or kinds[i + 1] != LIQUID):
            acted |= _mix_run(col, *_liquid_run(col, i))  # each run mixes before its cold test
            unmixed, s = False, col.s.tolist()
        x, x_freeze = s[i] / m[i], freeze[i]
        below = kinds[i - 1] if i > 0 else SOLID
        richer = below != SOLID and m[i - 1] > 0.0 and s[i - 1] / m[i - 1] > x + TOL
        if richer and below == ZONE:  # the shell mixes with the richer zone below it
            m_t, s_t = m[i - 1] + m[i], s[i - 1] + s[i]
            col.s[i - 1] = m[i - 1] * (s_t / m_t)
            col.s[i] = s_t - col.s[i - 1]
        elif not (richer and kind == ZONE):  # else the zone opens to the richer liquid below it
            if x_freeze > 0.0 and not (kind == ZONE and x > x_freeze + ZONE_OPEN):
                if not x < x_freeze - TOL or i == base:
                    continue  # the front step acts on the shell on the inner core
                if i + 1 < n:
                    grad = freeze[i + 1] - x_freeze
                else:
                    grad = x_freeze - freeze[i - 1] if i > 0 else 0.0
                if grad >= -GRAD_TOL:
                    iron = m[i] * (1.0 - x / x_freeze)
                    col.m[i] -= iron
                    col.kind[i] = kinds[i] = ZONE
                    pool = pool or _pool(col, i)
                    _rain(col, pool, iron)
                    acted = unmixed = True
                else:
                    stripped, m = _strip(col, f, i), None
                    acted, unmixed = acted or stripped, unmixed or stripped
                continue
            if kind != ZONE:
                continue
        col.kind[i] = LIQUID
        acted = unmixed = True
        m = None
    return acted


def _mix_run(col: Column, lo: int, hi: int) -> bool:
    """Mix the shells ``lo`` to ``hi`` to one composition. Returns whether a shell's sulfur
    moved by more than ``_MIX_TOL`` of its liquid."""
    run = slice(lo, hi + 1)
    m_run = _sum(col.m[run])
    if hi == lo or m_run <= 0.0:
        return False
    new = col.m[run] * (_sum(col.s[run]) / m_run)
    moved = bool(np.any(np.abs(new - col.s[run]) > _MIX_TOL * col.m[run]))
    col.s[run] = new
    return moved


def _mix(col: Column) -> bool:
    """Mixing (rule 3): each run of liquid shells takes one composition. Returns whether a
    shell's sulfur moved by more than ``_MIX_TOL`` of its liquid."""
    ends = np.flatnonzero(np.diff(col.kind == LIQUID, prepend=False, append=False))
    acted = False
    for lo, stop in zip(ends[::2], ends[1::2]):
        acted |= _mix_run(col, lo, stop - 1)
    return acted


def _displace(col: Column) -> bool:
    """Volume rule (rule 4). Returns whether a shell became solid.

    Each unit passes up the sum of its per-shell excess of liquid over room, so the rule keeps
    the liquid mass to the round-off of that excess; the round-off of the inner-core sums
    closes at the start of each knot in :func:`advance`. A live shell short of its room by more
    than its share of the deficit plus 4 ulp of the core mass makes every live shell take the
    same fraction of its room, as a surplus spreads over the live shells; each shell keeps its
    sulfur. A deficit above 1e-12 of the core mass stops. Above about 5000 shells, 4 ulp of the
    core mass exceeds the fill check of :func:`_check`, which can then stop a run on round-off.
    """
    n = col.mass.size
    space = col.mass - col.solid()
    room, full = space.tolist(), (space <= 1e-12 * col.mass).tolist()
    m, s, kind = col.m.tolist(), col.s.tolist(), col.kind.tolist()
    parcel_m = parcel_s = 0.0
    acted = False
    i = 0
    while i < n:
        if kind[i] == SOLID or full[i]:
            if kind[i] != SOLID:
                parcel_m, parcel_s = parcel_m + m[i], parcel_s + s[i]
                m[i] = s[i] = 0.0
                kind[i] = SOLID
                acted = True
            i += 1
            continue
        end = i + 1
        if kind[i] == LIQUID:
            while end < n and kind[end] == LIQUID and not full[end]:
                end += 1
        unit = room[i:end]
        m_unit = math.fsum(m[i:end]) + parcel_m
        s_unit = math.fsum(s[i:end]) + parcel_s
        excess = math.fsum([*map(sub, m[i:end], unit), parcel_m])  # no core-size sum
        x_unit = s_unit / m_unit if m_unit > 0.0 else 0.0
        if excess < 0.0:
            fill = m_unit / math.fsum(unit)
            unit = [v * fill for v in unit]
        m[i:end], s[i:end] = unit, [v * x_unit for v in unit]
        parcel_m = max(excess, 0.0)
        parcel_s = parcel_m * x_unit
        i = end
    col.m[:], col.s[:], col.kind[:] = m, s, kind
    live = col.kind != SOLID
    total = col.mass.sum()
    if parcel_m > 0.0:
        if parcel_m > 1e-12 * total:
            raise ShellStateError(f'{parcel_m:.6e} kg of liquid has no room in the core')
        share = col.m[live] / col.m[live].sum()
        col.m[live] += parcel_m * share
        col.s[live] += parcel_s * share
    gap = space[live] - col.m[live]
    short, r_live = _sum(gap), _sum(space[live])
    share = short / r_live if r_live > 0.0 else 0.0
    if np.any(gap > space[live] * share + 4.0 * np.spacing(total)):
        if short > 1e-12 * total:
            raise ShellStateError(f'{short:.6e} kg of room has no liquid in the core')
        col.m[live] = space[live] * (1.0 - short / r_live)
    return acted


def _finite(col: Column) -> None:
    """Stop on an infinity or a NaN in the liquid, the sulfur, the inner core or the potential."""
    if not all(np.all(np.isfinite(v)) for v in (col.m, col.s, col.m_ic, col.psi)):
        raise ShellStateError('a shell or the inner core holds a value that is not finite')


def _check(col: Column, s0: float, m0: float, f: np.ndarray, ic0: float) -> None:
    """The invariants of every knot: each shell holds its mass, no liquid lies inside the inner
    core, iron and sulfur close, and no liquid shell or zone is below its freezing composition
    or holds more sulfur than the next one above it (to ``END_TOL``). Where the inner core grew
    from ``ic0`` [kg], the liquid on it holds at most the ``F`` that stopped the front: its own
    inside a shell, the larger ``F`` of the 2 shells at a shell edge (to 1e-12)."""
    _finite(col)
    chi = col.solid()
    live = col.kind != SOLID
    fill = np.abs(col.m + chi - col.mass)[live]
    if fill.size and fill.max() > 1e-12 * col.mass.max():
        raise ShellStateError(f'a shell misses its mass by {fill.max():.3e} kg')
    if np.any(col.m[~live] != 0.0) or np.any(col.s[~live] != 0.0):
        raise ShellStateError('liquid lies inside the inner core')
    if (
        np.any(col.m < -1e-12 * col.mass)
        or np.any(col.s < 0.0)
        or np.any(col.s > col.m + 1e-300)
    ):
        raise ShellStateError('a shell holds a negative mass or more sulfur than liquid')
    sulfur = math.fsum(col.s)
    if abs(sulfur - s0) > 1e-12 * max(s0, 1e-300):
        raise ShellStateError(f'sulfur does not close: {sulfur:.17e} against {s0:.17e} kg')
    if abs(math.fsum(col.m) + col.m_ic - m0) > 1e-13 * m0:
        raise ShellStateError('mass does not close')
    held = live & (col.m > 0.0)
    x = col.s[held] / col.m[held]
    if np.any(x < f[held] - END_TOL):
        raise ShellStateError('a shell ends the knot below its freezing composition')
    if np.any(x[:-1] - x[1:] > END_TOL):
        raise ShellStateError('a shell ends the knot with more sulfur than the shell above it')
    lo = _lowest_live(col)
    if lo < col.mass.size and col.kind[lo] == ZONE:
        raise ShellStateError('the shell on the inner core ends the knot as a zone')
    if col.m_ic > ic0 + 1e-15 * m0 and lo < col.mass.size:
        inside = lo == 0 or chi[lo] > 1e-9 * col.mass[lo]  # above shell-edge round-off
        if col.s[lo] > ((f[lo] if inside else max(f[lo], f[lo - 1])) + 1e-12) * col.m[lo]:
            raise ShellStateError(
                'the front liquid holds more sulfur than the F that stopped it'
            )


def _pass(col: Column, f: np.ndarray) -> bool:
    """One pass of the 4 rules; returns whether a rule acted, a mixing step that changes a
    composition included."""
    acted, inside = _front(col, f)
    swept = _sweep(col, f)
    mixed = _mix(col)
    if inside or swept:
        acted |= _displace(col)
    return acted or swept or mixed


def _solve_zones(col: Column, f: np.ndarray) -> Column | None:
    """The fixed point of the present zones and liquid runs in 1 step, or None.

    The passes trade iron and sulfur between the inner core, the zones and the runs of liquid, and
    approach the fixed point slowly where the kinds of the shells no longer change. There each
    shell fills its room, each zone is on its freezing composition, and a run is at least as rich
    as the zone directly below it and as the ``F`` of each of its shells. A run takes the sulfur
    that this needs from the next run below, from the top of the core downward. The run on the
    inner core has none below: where it is poorer than the ``F`` of its lowest shell, the inner
    core takes the iron that brings it there, inside that shell. The state is returned only when
    1 more pass changes nothing.
    """
    out = col.copy()
    room = out.mass - out.solid()
    if abs(math.fsum(out.m) - math.fsum(room[out.kind != SOLID])) > 1e-12 * out.mass.sum():
        return None
    front, top, need = _lowest_live(out), out.mass.size, 0.0
    ends = np.flatnonzero(np.diff(out.kind == LIQUID, prepend=False, append=False))
    for lo, stop in zip(ends[-2::-2], ends[::-2]):
        run, zones = slice(lo, stop), slice(stop, top)
        held = f[zones] * room[zones]
        s_run = _sum(out.s[lo:top]) - _sum(held) - need
        limit = f[lo] if lo == front else max(f[lo - 1], f[run].max())
        need = max(limit * _sum(room[run]) - s_run, 0.0)
        if lo == front and limit > 0.0:
            grown = need / limit
            if grown >= room[lo]:
                return None
            room[lo] -= grown
            out.m_ic += grown
        elif lo != front:
            s_run += need
        r_run = _sum(room[run])
        x = max(s_run, 0.0) / r_run
        if s_run < -TOL * r_run or np.any(x < f[run] - TOL):
            return None
        out.s[zones], out.s[run], top = held, room[run] * x, lo
    if top != front:
        return None
    out.m[front:] = room[front:]
    return out if not _pass(out.copy(), f) else None


def _sulfur_budget(col: Column, f: np.ndarray) -> None:
    """Stop when the core holds too little sulfur for any state at the knot.

    With the lowest live shell (liquid, or a zone, which acts as liquid) at ``F = 0`` (above the
    melting point of iron) the inner core cannot grow, so every live shell must fill its room,
    hold at least its ``F`` and no more sulfur than the shell above it: the core needs
    ``sum_i room_i max_{j <= i} F_j``. The rules act only on differences above ``TOL``, and the
    tolerance of a shell adds to those of the shells below it, so the stop needs a deficit above
    ``TOL sum_k (k + 1) room_k``, with ``k = 0`` at the lowest live shell.
    """
    lo = _lowest_live(col)
    if lo == col.mass.size or f[lo] != 0.0:
        return
    room = (col.mass - col.solid())[lo:]
    need = math.fsum(room * np.maximum.accumulate(f[lo:]))
    held = math.fsum(col.s)
    if need - held > TOL * math.fsum(room * np.arange(1, room.size + 1)):
        raise SulfurBudgetError(
            f'the core holds {held:.6e} kg of sulfur and needs {need:.6e} kg: the lowest liquid '
            f'(shell {lo}) is at or above the melting point of iron, so the inner core cannot '
            'grow, and every shell must hold its freezing composition and no more sulfur than '
            'the shell above it; the shell model has no state at this knot'
        )


def advance(col: Column, x_on) -> None:
    """Move the column in place to the fixed point of the 4 rules at one knot.

    Parameters
    ----------
    col : Column
        The shell state, changed in place.
    x_on : array_like
        Freezing composition of each shell at the knot.

    Raises
    ------
    ValueError
        When ``x_on`` does not hold 1 finite value in [0, 1) per shell.
    SulfurBudgetError
        When the core holds too little sulfur for any state (:func:`_sulfur_budget`).
    ShellStateError
        When the rules reach no end state, or an invariant fails.
    """
    f = np.asarray(x_on, dtype=float)
    if f.shape != col.mass.shape:
        raise ValueError(
            f'the freezing composition has {f.size} values for {col.mass.size} shells'
        )
    if not np.all(np.isfinite(f) & (f >= 0.0) & (f < 1.0)):
        raise ValueError('the freezing composition must be finite and in [0, 1)')
    _finite(col)
    if col.m_ic > 0.0:  # the round-off of earlier knots goes into the inner core
        col.m_ic = max(math.fsum(col.mass) - math.fsum(col.m), 0.0)
    s0, m0, ic0 = math.fsum(col.s), math.fsum(col.m) + col.m_ic, col.m_ic
    _sulfur_budget(col, f)
    kinds, changed = col.kind.copy(), 0
    for n in range(1, _MAX_PASSES + 1):
        if not _pass(col, f):
            break
        if (col.kind != kinds).any():
            kinds, changed = col.kind.copy(), n
        if n % _SOLVE_AFTER or n - changed < _STILL:
            continue
        if (fixed := _solve_zones(col, f)) is not None:
            col.m, col.s, col.kind, col.m_ic = fixed.m, fixed.s, fixed.kind, fixed.m_ic
            break
    else:
        raise ShellStateError(f'the shell rules reach no end state in {_MAX_PASSES} passes')
    _check(col, s0, m0, f, ic0)


class SnowShells:
    """Shells of equal width on a core profile, with what the rules need per shell.

    Attributes
    ----------
    faces : numpy.ndarray
        Shell boundaries [m], from 0 to the CMB radius.
    mass, pressure, potential : numpy.ndarray
        Mass [kg], and pressure [Pa] and gravitational potential [J/kg] at the shell centre.
    ratio : numpy.ndarray
        Adiabatic temperature of the shell centre over T_cmb.
    x_eutectic, t_eutectic, t_iron : numpy.ndarray
        Eutectic composition and temperature [K], and the melting point of pure iron [K].
    """

    def __init__(self, faces, mass, pressure, potential, ratio):
        self.faces = np.asarray(faces, dtype=float)
        self.mass = np.asarray(mass, dtype=float)
        self.pressure = np.asarray(pressure, dtype=float)
        self.potential = np.asarray(potential, dtype=float)
        self.ratio = np.asarray(ratio, dtype=float)
        t_e, w_e = eutectic('S', self.pressure)
        self.t_eutectic, self.x_eutectic = np.asarray(t_e), np.asarray(w_e)
        self.t_iron = np.asarray(IronMeltingCurve.t_melt_pure(self.pressure))

    @classmethod
    def from_profiles(cls, profiles, liquidus, n_shells: int = N_SHELLS) -> SnowShells:
        """Shells of equal width on ``profiles`` (a profile with ``r_cmb``, ``enclosed_mass``,
        ``pressure``, ``potential`` and an adiabat that scales with T_cmb).

        Raises
        ------
        ValueError
            When ``liquidus`` holds an element other than sulfur, the shell count is below 2,
            or the adiabat does not scale with T_cmb.
        """
        if not isinstance(liquidus, AlloyLiquidus):
            raise ValueError(f'falling crystals need the alloy liquidus, got {liquidus!r}')
        others = sorted(el for el, w in liquidus.composition.items() if el != 'S' and w > 0.0)
        if others:
            raise ValueError(f'falling crystals model only S, the liquidus holds {others}')
        if int(n_shells) != n_shells or n_shells < 2:
            raise ValueError(
                f'the shell count must be an integer of at least 2, got {n_shells}'
            )
        n = int(n_shells)
        faces = np.linspace(0.0, float(profiles.r_cmb), n + 1)
        faces[-1] = float(profiles.r_cmb)
        rc = 0.5 * (faces[1:] + faces[:-1])
        mass = np.diff(np.asarray(profiles.enclosed_mass(jnp.asarray(faces)), dtype=float))
        ratio = np.asarray(profiles.adiabat(jnp.asarray(rc), 1.0), dtype=float)
        hot = np.asarray(profiles.adiabat(jnp.asarray(rc), 5000.0), dtype=float)
        if not np.allclose(hot, 5000.0 * ratio, rtol=1e-12, atol=0.0):
            raise ValueError('falling crystals need an adiabat that scales with T_cmb')
        return cls(
            faces,
            mass,
            np.asarray(profiles.pressure(jnp.asarray(rc)), dtype=float),
            np.asarray(profiles.potential(jnp.asarray(rc)), dtype=float),
            ratio,
        )

    def temperature(self, t_cmb: float) -> np.ndarray:
        """Adiabatic temperature [K] of each shell centre at ``t_cmb``."""
        return self.ratio * float(t_cmb)

    def x_freeze(self, t_cmb: float) -> np.ndarray:
        """Freezing composition of each shell at ``t_cmb``."""
        t = self.temperature(t_cmb)
        w = np.asarray(_invert_sulfur(self.pressure, t, self.x_eutectic))
        return np.where(
            t >= self.t_iron, 0.0, np.where(t <= self.t_eutectic, self.x_eutectic, w)
        )

    def first_crystals(self, x0: float) -> float:
        """T_cmb [K] at which the first shell reaches its liquidus at the bulk composition."""
        t_liq = np.asarray(_LIQUIDUS.t_melt(self.pressure, {'S': float(x0)}), dtype=float)
        return float(np.max(t_liq / self.ratio))

    def radius_of(self, m: float) -> float:
        """Radius [m] that encloses the mass ``m`` [kg], with mass linear in r**3 in a shell."""
        q = np.concatenate(([0.0], np.cumsum(self.mass)))
        k = min(int(np.searchsorted(q, m, side='right')) - 1, self.mass.size - 1)
        k = max(k, 0)
        lo, hi = self.faces[k] ** 3, self.faces[k + 1] ** 3
        return float((lo + (m - q[k]) / self.mass[k] * (hi - lo)) ** (1.0 / 3.0))


def _positive(name: str, value, zero_ok: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a number, got {value!r}')
    value = float(value)
    if not math.isfinite(value) or value < 0.0 or (value == 0.0 and not zero_ok):
        raise ValueError(
            f'{name} must be finite and {"non-negative" if zero_ok else "positive"}, got {value}'
        )
    return value


def _first_past(past: Callable, lo: float, hi: float) -> float:
    """First float in ``(lo, hi]`` where ``past`` holds, by bisection; ``past(lo)`` is false."""
    while lo < (mid := 0.5 * (lo + hi)) < hi:
        lo, hi = (lo, mid) if past(mid) else (mid, hi)
    return hi


def _hermite(s, h, y0, y1, d0, d1, slope: bool):
    """Cubic Hermite value, or its slope, at the fraction ``s`` of an interval of width ``h``."""
    if slope:
        return (
            6.0 * s * (s - 1.0) * (y0 - y1) / h
            + (3.0 * s - 1.0) * (s - 1.0) * d0
            + (s * (3.0 * s - 2.0) * d1)
        )
    return (
        (1.0 + 2.0 * s) * (1.0 - s) ** 2 * y0
        + s * s * (3.0 - 2.0 * s) * y1
        + h * s * (1.0 - s) * ((1.0 - s) * d0 - s * d1)
    )


@register_pytree
class MeltCurve:
    """Mass of the iron that stays solid in a warming core, against the core temperature.

    Solid iron at radius ``r`` melts at the core temperature ``T*(r) = T_Fe(P(r)) / tau(r)``,
    with ``T_Fe`` the melting point of pure iron and ``tau`` the adiabatic temperature over
    T_cmb, so the solid mass at ``T`` is the mass with ``T* > T``. Where ``T*`` falls outward
    this is the mass inside the radius with ``T* = T``: an inner core melts from its surface, and
    the curve of a whole solid core serves every inner core. Where ``T*`` rises outward an inner
    core melts from its centre while iron outside it would still be solid, so it has its own
    curve (:meth:`within`).

    Parameters
    ----------
    shells : SnowShells
        The shells of the core. The curve takes ``T*`` at their centres, with the mass inside
        them linear in ``r**3`` as in :meth:`SnowShells.radius_of`, and continues it to the
        centre (``T*`` is even in ``r``) and to the CMB.

    Attributes
    ----------
    t, m, d : numpy.ndarray
        Core temperature [K], rising, the solid mass [kg] and its monotone cubic Hermite slope
        [kg/K].
    inside, star, coldest : numpy.ndarray
        Mass [kg] inside each node from the centre to the CMB, ``T*`` [K] at the node, and the
        lowest ``T*`` inside it.
    """

    def __init__(self, shells: SnowShells) -> None:
        cube = shells.faces**3
        centre = (0.5 * (shells.faces[1:] + shells.faces[:-1])) ** 3
        below = np.concatenate(([0.0], np.cumsum(shells.mass)))
        inside = below[:-1] + shells.mass * (centre - cube[:-1]) / np.diff(cube)
        star = shells.t_iron / shells.ratio
        star = np.r_[star[0] + (star[0] - star[1]) / 8.0, star, 1.5 * star[-1] - 0.5 * star[-2]]
        self.star, self.coldest = star, np.minimum.accumulate(star)
        self._fill(np.r_[0.0, inside, below[-1]], star)

    def _fill(self, inside, star) -> None:
        """Set the curve of the iron between nodes with the mass ``inside`` and ``T* = star``.
        Nodes past the last iron keep the length of the arrays and hold none."""
        self.inside, self.t = inside, np.unique(star)
        coldest = star[: int(np.searchsorted(inside, inside[-1])) + 1].min()
        low, high = np.minimum(star[1:], star[:-1]), np.maximum(star[1:], star[:-1])
        width = np.maximum(high - low, np.finfo(float).tiny)
        solid = np.clip((high - self.t[:, None]) / width, 0.0, 1.0)
        # the mass of a whole inner core is exact: temperature() looks for the last node with it
        self.m = np.where(self.t <= coldest, inside[-1], solid @ np.diff(inside))
        self.d = PchipInterpolator(self.t, self.m)(self.t, 1)

    def within(self, held: float) -> MeltCurve:
        """The curve of an inner core of ``held`` [kg]: this one where ``T*`` at its surface is
        the lowest inside it and the highest outside it."""
        if held <= 0.0:
            return self
        k = int(np.searchsorted(self.inside, held))  # inside[k - 1] < held <= inside[k]
        surface = float(np.interp(held, self.inside, self.star))
        if self.star[k:].max() <= surface <= self.coldest[k - 1]:
            return self
        curve, star = copy(self), self.star.copy()
        star[k] = surface
        curve._fill(np.minimum(self.inside, held), star)
        return curve

    def mass(self, t, slope: bool = False):
        """Solid mass [kg] at the core temperature ``t`` [K], or its slope [kg/K]: 0 above the
        curve, the whole core below it."""
        k = jnp.clip(jnp.searchsorted(self.t, t, side='right') - 1, 0, self.t.shape[0] - 2)
        h = self.t[k + 1] - self.t[k]
        s = jnp.clip((t - self.t[k]) / h, 0.0, 1.0)
        value = _hermite(s, h, self.m[k], self.m[k + 1], self.d[k], self.d[k + 1], slope)
        return jnp.where((t >= self.t[0]) & (t < self.t[-1]), value, 0.0) if slope else value

    def temperature(self, mass: float) -> float:
        """Core temperature [K] at which an inner core of ``mass`` [kg] starts to melt."""
        k = int(np.searchsorted(-self.m, -min(mass, self.m[0]), side='right'))
        k = min(k, self.m.size - 1)  # m[k - 1] >= mass > m[k], or the last interval for no iron
        if mass >= self.m[0]:
            return float(self.t[k - 1])
        curve = PchipInterpolator(self.t, self.m)
        return _first_past(lambda t: curve(t) < mass, float(self.t[k - 1]), float(self.t[k]))

    def excess(self, t: float, mass: float) -> float:
        """Core temperature ``t`` less the lowest ``T*`` [K] inside an inner core of ``mass``
        [kg]: above 0 its iron would melt inside it, not at its surface."""
        return t - float(self.coldest[int(np.searchsorted(self.inside, mass)) - 1])


class SnowPath:
    """The shell state down a fixed grid of knots that starts at the first crystals.

    Knot ``k`` lies at ``t_first - k * step``, so the knots do not depend on where calls of the
    solver start or end. The arrays hold 1 value per knot, from knot 0 at ``t_first``.

    Parameters
    ----------
    shells : SnowShells
        The shells of the core.
    x0 : float
        Bulk sulfur mass fraction, below the eutectic composition of every shell.
    latent_heat : float
        Latent heat of iron [J/kg], positive.
    beta : float
        Compositional expansivity of sulfur, non-negative.
    step : float
        Knot spacing [K], positive.

    Attributes
    ----------
    knots, inner_core, moment, released : numpy.ndarray
        T_cmb [K], inner-core mass [kg], ``sum_i psi_i s_i`` [J] and the heat released since
        knot 0 [J] at each knot, with the surface of the inner core of :meth:`_surface`.
    melt : MeltCurve
        Where the inner core melts when the core warms.
    """

    def __init__(self, shells: SnowShells, x0, *, latent_heat, beta, step=STEP):
        self.step = _positive('step', step)
        self.latent_heat = _positive('latent_heat', latent_heat)
        self.beta = _positive('beta', beta, zero_ok=True)
        x0 = _positive('the sulfur mass fraction', x0, zero_ok=True)
        if x0 >= float(np.min(shells.x_eutectic)):
            raise ValueError(
                f'the sulfur mass fraction {x0} is past the eutectic composition of a shell '
                f'({float(np.min(shells.x_eutectic)):.4f})'
            )
        if (factor := 1.0 - self.beta * x0) < LIN_FACTOR_MIN:
            raise ValueError(
                f'the density factor 1 - beta x0 is {float(factor)!r}, below {LIN_FACTOR_MIN}, the '
                'bound of the core alloy density law'
            )
        self.shells, self.x0, self._stop = shells, x0, None
        self.t_first, self.melt = shells.first_crystals(x0), MeltCurve(shells)
        self._col = Column(shells.mass, shells.potential, x0)
        self._knots, self._inner, self._moment = [self.t_first], [0.0], [self._col.moment()]
        centre = 0.5 * (shells.faces[1:] + shells.faces[:-1])
        faces = np.r_[0.0, np.cumsum(shells.mass)]
        self._grid = (faces, shells.faces**3, centre**2, shells.pressure, shells.ratio)

    @property
    def knots(self) -> np.ndarray:
        return np.asarray(self._knots)

    @property
    def inner_core(self) -> np.ndarray:
        return np.asarray(self._inner)

    @property
    def moment(self) -> np.ndarray:
        return np.asarray(self._moment)

    @property
    def released(self) -> np.ndarray:
        return self.latent_heat * (self.inner_core - self._inner[0]) + self.beta * (
            self.moment - self._moment[0]
        )

    def extend(self, t_low: float, on_knot: Callable | None = None) -> None:
        """Add the knots down to ``t_low`` [K]; ``on_knot(k, t, column)`` sees each new one, with
        the shells of the rules.

        Raises
        ------
        EutecticError, SulfurBudgetError, DensityFactorError
            When a liquid shell reaches its eutectic composition, when the core holds too little
            sulfur for any state, or when a liquid shell passes the density bound. The path
            keeps the knots before it and raises the same stop at every later call past it.
        """
        k = len(self._knots)
        while (t := self.t_first - k * self.step) >= t_low:
            if self._stop is not None:
                raise type(self._stop)(*self._stop.args)
            col = self._col.copy()
            f = self.shells.x_freeze(t)
            try:
                advance(col, f)
                mass, moment, x = self._surface(t, col, f)
                live = (col.kind != SOLID) & (col.m > 0.0)
                past = live & (x >= self.shells.x_eutectic - TOL)
                if past.any():
                    raise EutecticError(
                        f'core liquid reaches the eutectic in shell {int(np.argmax(past))} at '
                        f'T_cmb = {t:.3f} K; FeS crystallisation is not modelled'
                    )
                if (factor := 1.0 - self.beta * float(x.max())) < LIN_FACTOR_MIN:
                    raise DensityFactorError(
                        f'core liquid reaches the density factor 1 - beta x = {float(factor)!r} in '
                        f'shell {int(np.argmax(x))} at T_cmb = {t:.3f} K, below '
                        f'{LIN_FACTOR_MIN}, the bound of the core alloy density law'
                    )
            except _STOPS as stop:
                self._stop = stop
                raise
            self._col = col
            self._knots.append(t)
            self._inner.append(mass)
            self._moment.append(moment)
            if on_knot is not None:
                on_knot(k, t, col)
            k += 1

    def _surface(self, t: float, col: Column, f: np.ndarray) -> tuple:
        """Inner-core mass [kg] and ``sum_i psi_i s_i`` [J] at the knot ``t`` [K], with the
        surface of the inner core between the shell centres, and the largest sulfur mass fraction
        of the liquid in each shell, with the surface of the rules and with this one.

        With the freezing composition ``f`` of the shell centres, the inner core of the rules,
        ``col.m_ic``, grows in steps of 1 shell and its heat comes in pulses, which a solver
        step can miss. Here the surface lies where the liquid run on it, with its own sulfur,
        is on its liquidus (:func:`_front_mass`), as in Labrosse (2015, Eqs. 12 to 14,
        https://doi.org/10.1016/j.pepi.2015.02.002). Both agree when the surface is at a shell
        centre, so they differ by at most half a shell width. The inner core does not shrink on
        the path. Where ``f`` rises outward at the front, the liquid above holds zones that set the
        inner core by their sulfur, with no steps, and the value of the rules stays.
        """
        front, mass = _lowest_live(col), col.m_ic
        x = np.divide(col.s, col.m, out=np.zeros_like(col.m), where=col.m > 0.0)
        if front == f.size:
            return mass, col.moment(), x
        end = _liquid_run(col, front)[1] + 1
        run = slice(max(front - 1, 0), end)
        sulfur, total = math.fsum(col.s[run]), math.fsum(col.m[run]) + col.m_ic
        if front + 1 == f.size or f[front + 1] <= f[front]:
            low, high = self.melt.inside[front], max(self.melt.inside[front + 1], mass)
            mass = float(_front_mass(t, sulfur, total, low, high, self._grid))
        mass = max(mass, self._inner[-1])
        liquid = (col.mass - np.clip(mass - col.below, 0.0, col.mass))[run]
        s, x_run = col.s.copy(), sulfur / math.fsum(liquid)
        s[run] = liquid * x_run
        x[front:end] = np.maximum(x[front:end], x_run)
        return mass, math.fsum(col.psi * s), x

    def _interp(self, values, t: float) -> float:
        t = float(t)
        if t >= self.t_first:
            return float(values[0])
        # the slope of the last interval depends on where the path ends
        if len(self._knots) < 3 or t < self._knots[-2]:
            raise ValueError(
                f'T_cmb = {t} K lies below the knot before the last '
                f'({self._knots[max(len(self._knots) - 2, 0)]} K)'
            )
        return float(PchipInterpolator(self.knots[::-1], np.asarray(values)[::-1])(t))

    def released_at(self, t: float) -> float:
        """Heat released [J] from the first crystals down to ``t`` [K]: the inner core and the
        moment are monotone cubic Hermite between knots, so melting that inner core takes back
        its latent heat."""
        return self.latent_heat * self._interp(self.inner_core - self._inner[0], t) + (
            self.beta * self._interp(self.moment - self._moment[0], t)
        )

    def inner_core_at(self, t: float) -> float:
        """Inner-core mass [kg] at ``t`` [K], interpolated as :meth:`released_at`."""
        return self._interp(self.inner_core, t)

    def held(self, t_min: float) -> tuple[float, float, float]:
        """The inner core of a core whose lowest temperature is ``t_min`` [K].

        Returns
        -------
        mass, t_melt, shift : float
            Its mass [kg] at ``t_min``, the core temperature [K] at which it starts to melt, and
            the shift [K] of the melting curve that keeps this at or above ``t_min``. The shift
            is 0 but for a trace of sulfur, where the inner core freezes and melts on 1 curve
            that the path and ``melt`` interpolate apart between the shell centres.
        """
        mass = self.inner_core_at(t_min)
        t_melt = self.melt.within(mass).temperature(mass)
        return mass, max(t_melt, float(t_min)), max(float(t_min) - t_melt, 0.0)

    def solid(self, t: float, t_min: float) -> float:
        """Inner-core mass [kg] at ``t`` [K] after a lowest temperature ``t_min`` [K].

        Raises
        ------
        MeltOrderError
            When iron inside the inner core is more than ``MELT_ORDER`` above its melting point.
        """
        mass, _, shift = self.held(t_min)
        if t <= t_min:
            return mass
        solid = min(mass, float(self.melt.within(mass).mass(t - shift)))
        if solid > 0.0 and (excess := self.melt.excess(t, solid)) > MELT_ORDER:
            raise MeltOrderError(
                f'the core warmed to T_cmb = {t:.3f} K, where its inner core of {solid:.6e} kg '
                f'melts inside: iron there is {excess:.1f} K above its melting point, which '
                'rises outward along the adiabat; only an inner core that melts from its '
                'surface is modelled'
            )
        return solid

    def table(self, t_end: float, t_min: float, t_min0: float) -> SnowTable:
        """The released heat for the core rate down to ``t_end`` [K], below the lowest core
        temperature ``t_min`` [K] (``t_min0`` at the call start).

        The table holds the knots down to 1 knot past the first knot at or below ``t_end``,
        which it ends on: the path grows to there. Its length follows ``t_end`` alone, so a
        path that reaches further changes no value of it. A stop of the path (see
        :meth:`extend`) before that knot ends the table on the knot before the last valid one;
        the stop is raised when ``t_min`` reaches that end, or at once with fewer than 3 valid
        knots.
        """
        k_end = max(math.ceil((self.t_first - float(t_end)) / self.step), 1)
        n = k_end + 2
        try:
            self.extend(self.t_first - (n - 1) * self.step)
        except _STOPS:
            n = len(self._knots)
            if n < 3 or float(t_min) <= self.t_first - (n - 2) * self.step:
                raise
        u = np.arange(n) * self.step
        r = self.released[:n]
        d = self.latent_heat * PchipInterpolator(u, self.inner_core[:n])(u, 1)
        d += self.beta * PchipInterpolator(u, self.moment[:n])(u, 1)  # as released_at
        size = max(4, 1 << (n - 1).bit_length())
        pad = np.zeros(size - n)
        path = (self.t_first, self.step, n, np.r_[r, pad], np.r_[d, pad])
        now, start = self.held(t_min), self.held(t_min0)
        return SnowTable(*path, t_min, t_min0, self.melt, self.latent_heat, now, start)


@register_pytree
class SnowTable:
    """Heat released by the shells, for the core rate in a compiled program.

    ``r`` [J] is the heat released on the path since the first crystals and ``d`` [J/K] its
    slope in ``u = t_first - T`` at the knots ``u_k = k step``, the sum of the monotone cubic
    Hermite slopes of the latent and the gravitational heat, both
    padded with zeros to a power of 2; ``n`` knots are valid and the table ends at ``t_end``, the
    knot before the last. Cooling below ``t_min`` [K], the lowest core temperature reached,
    releases the path heat; ``t_min0`` is that temperature at the call start. Above ``t_min`` the
    inner core of mass ``held`` [kg] melts from ``t_melt`` [K] along ``melt``, the
    :class:`MeltCurve` within it, with the latent heat ``latent`` [J/kg]; ``held``, ``t_melt``
    and ``shift`` are those of :meth:`SnowPath.held`, and with a 0 those of the call start.
    """

    def __init__(self, t_first, step, n, r, d, t_min, t_min0, melt, latent, now, start) -> None:
        self.t_first, self.step, self.n = float(t_first), float(step), float(n)
        self.r, self.d = np.asarray(r, dtype=float), np.asarray(d, dtype=float)
        self.t_min, self.t_min0 = float(t_min), float(t_min0)
        self.latent = float(latent)
        self.held, self.t_melt, self.shift = map(float, now)
        self.held0, _, self.shift0 = map(float, start)
        self.melt, self.melt0 = melt.within(self.held), melt.within(self.held0)

    @property
    def t_end(self) -> float:
        """Core temperature [K] where the table ends."""
        return self.t_first - (self.n - 2.0) * self.step

    @property
    def t_last(self) -> float:
        """Core temperature [K] of the last knot, 1 knot past the end; the table holds no value
        below it."""
        return self.t_first - (self.n - 1.0) * self.step

    def _path(self, t, slope: bool):
        h = self.step
        x = jnp.clip(self.t_first - t, 0.0, (self.n - 1.0) * h) / h  # no extrapolation
        k = jnp.clip(jnp.floor(x), 0.0, self.n - 2.0).astype(jnp.int32)
        return _hermite(x - k, h, self.r[k], self.r[k + 1], self.d[k], self.d[k + 1], slope)

    def released(self, t):
        """Heat released [J] on the path from the first crystals down to ``t`` [K]."""
        return self._path(t, slope=False)

    def heat(self, t, start: bool = False):
        """Heat [J] the shells have released in a core at ``t`` [K]: ``R_path(t)`` below the
        lowest temperature and ``R_path(t_min) - L [held - m_ic(t)]`` above it, at the end of the
        call or, with ``start``, at its start."""
        t_min, held, shift, melt = (
            (self.t_min0, self.held0, self.shift0, self.melt0)
            if start
            else (self.t_min, self.held, self.shift, self.melt)
        )
        melted = jnp.maximum(held - melt.mass(t - shift), 0.0)
        path = self.released(jnp.minimum(t, t_min))
        return path - self.latent * jnp.where(t > t_min, melted, 0.0)

    def capacity(self, t):
        """Capacity [J/K] the shells add at ``t`` [K], minus the slope of :meth:`heat`: the path
        below ``t_min``, 0 above it, and the latent heat of the inner core while it melts."""
        x = t - self.shift
        melts = -self.latent * self.melt.mass(x, slope=True)
        above = jnp.where(self.melt.mass(x) < self.held, melts, 0.0)
        return jnp.where(t < self.t_min, self._path(t, slope=True), above)


@dataclass(frozen=True)
class Mark:
    """Core state of the shells: the core temperature [K] a call starts or ends at, the lowest
    temperature reached [K] (at most the first crystals) and the inner-core mass [kg] at the
    core temperature."""

    t_core: float
    t_min: float
    inner_core: float


class CoreSnow:
    """The shell state of a solver core with falling crystals, from call to call.

    ``entry`` is the state at the last start (``set_initial_entropy``), from which every call
    starts; ``result`` is the end of the last call, or ``entry`` when it failed. A start takes
    ``result`` only when its core temperature equals the end of that call bit for bit, so a call
    that the caller rejects counts 0 times, unless it ends at its start temperature. ``roots``
    names the roots of the last call. ``save`` and ``restore`` take the state across a restart:
    a core above its first crystals that is not restored starts without crystals.
    """

    def __init__(self, path: SnowPath) -> None:
        self.path = path
        self.entry: Mark | None = None
        self.result: Mark | None = None
        self.roots: list[str] = []
        self.t_min = self._first = path.t_first  # _first: the lowest temperature at start 1
        self._warned = False

    def _mark(self, t_core: float, t_min: float) -> Mark:
        t_min = min(t_min, self.path.t_first)
        inner = self.path.solid(t_core, t_min) if t_min < self.path.t_first else 0.0
        return Mark(float(t_core), float(t_min), float(inner))

    @property
    def has_crystals(self) -> bool:
        """True when crystals grew before the last start or in the last call; their sulfur
        layers stay when the iron melts."""
        marks = [m.t_min for m in (self.entry, self.result) if m is not None]
        return min([self._first, *marks]) < self.path.t_first

    def _history(self, t_min: float) -> dict[str, float]:
        """``t_min`` [K] with what identifies its path: the first crystals [K], the inner-core
        mass [kg], the released heat [J], the latent heat [J/kg] and the expansivity."""
        path = self.path
        with suppress(*_STOPS):  # a t_min past the last valid knot is refused below
            path.extend(t_min - 2.0 * path.step)
        return {
            't_min': float(t_min),
            't_first': path.t_first,
            'inner_core': path.inner_core_at(t_min),
            'released': path.released_at(t_min),
            'latent_heat': path.latent_heat,
            'beta': path.beta,
        }

    def save(self) -> dict[str, float]:
        """The state at the end of the last call, as numbers for :meth:`restore`."""
        return self._history(self._first if self.result is None else self.result.t_min)

    def restore(self, saved: dict[str, float]) -> None:
        """Take the state that :meth:`save` gave before a restart, before the first start.

        The shells follow from the lowest temperature on the same core, so the path is built
        again to it and must give the saved inner core and heat, to 1e-8 of the heat of a whole
        molten core.

        Raises
        ------
        ValueError
            After a first start, without a saved state, for a saved value that is no positive
            finite number (``inner_core``, ``released`` and ``beta`` can be 0), and for a state that
            belongs to another core: another composition, profile, latent heat or shell count.
        """
        if self.entry is not None:
            raise ValueError(
                'core_module: a saved state must be restored before the first start'
            )
        keys = {'t_min', 't_first', 'inner_core', 'released', 'latent_heat', 'beta'}
        if not isinstance(saved, dict) or set(saved) != keys:
            raise ValueError(
                f'core_module: a resumed core with falling crystals needs its saved state, got '
                f'{saved!r}; without it the core would start with no crystals'
            )
        value = {
            k: _positive(k, v, zero_ok=k in ('inner_core', 'released', 'beta'))
            for k, v in saved.items()
        }
        first, whole = self.path.t_first, float(self.path.shells.mass.sum())
        if value['t_min'] > value['t_first']:
            raise ValueError(f'core_module: the saved t_min lies above t_first in {value}')
        near = {'t_first': 1e-6, 'inner_core': 1e-8 * whole}
        near['released'] = near['inner_core'] * self.path.latent_heat
        own = {'t_first': first}
        if abs(value['t_first'] - first) <= near['t_first']:
            own = self._history(min(value['t_min'], first))
        off = [k for k, v in own.items() if abs(v - value[k]) > near.get(k, near['t_first'])]
        if off:
            raise ValueError(
                f'core_module: the saved state belongs to another core: {off} differ between the '
                f'saved {value} and {own}'
            )
        self._first = own['t_min']

    def start(self, t0: float) -> None:
        """Set the state a call starts from, at core temperature ``t0`` [K].

        Raises
        ------
        ValueError
            For a start that is not finite, a first start below the first crystals, a start that
            matches neither the end nor the start of a call that grew crystals, and a start below
            the lowest temperature reached, which would skip the heat of the crystals between.
        """
        t0, first = float(t0), self.path.t_first
        if not math.isfinite(t0):
            raise ValueError(f'core_module: the start T_core must be finite, got {t0} K')
        e, r = self.entry, self.result
        if e is None:
            if t0 < self._first:
                raise ValueError(
                    f'core_module: the core starts at {t0:.3f} K, below its first crystals or its '
                    f'restored lowest temperature ({self._first:.3f} K), with no shell history to '
                    'start from'
                )
            e = self.entry = self.result = r = self._mark(t0, self._first)
        base = e
        if r is not None and r.t_min != e.t_min:
            if t0 == r.t_core:
                base = r
            elif t0 != e.t_core:
                raise ValueError(
                    f'core_module: the start T_core {t0!r} K is neither the end of the last call '
                    f'({r.t_core!r} K) nor its start ({e.t_core!r} K), and that call grew '
                    'crystals; start from the end of the call or from its start'
                )
        if t0 < base.t_min:
            raise ValueError(
                f'core_module: the core starts at {t0:.3f} K, below the lowest temperature it '
                f'reached ({base.t_min:.3f} K); that would skip the heat of the crystals between'
            )
        if base.t_min < e.t_min:
            self._warned = False  # a new excursion
        if base.t_min < first and t0 > base.t_min and not self._warned:
            self._warned = True
            logger.warning(
                'core_module: the core starts %.1f K above the lowest temperature it reached '
                '(%.1f K) with falling crystals present; its inner core melts from %.1f K, and '
                'the model does not mix the melt or the layers of sulfur',
                t0 - base.t_min,
                base.t_min,
                self.path.held(base.t_min)[1],
            )
        self.entry = self._mark(t0, base.t_min)
        self.result = r if base is r else self.entry

    def begin_call(self, t0: float) -> None:
        """Start a call at ``t0`` [K] from ``entry``.

        Raises
        ------
        ValueError
            For a start below the lowest temperature of ``entry``.
        """
        if float(t0) < self.entry.t_min:
            raise ValueError(
                f'core_module: the call starts at {float(t0):.3f} K, below the lowest '
                f'temperature the core reached ({self.entry.t_min:.3f} K)'
            )
        self.t_min, self.roots, self.result = self.entry.t_min, [], self.entry

    def table(self) -> SnowTable:
        """The table of the call down to ``LOOKAHEAD`` below its lowest temperature."""
        return self.path.table(self.t_min - LOOKAHEAD, self.t_min, self.entry.t_min)

    def root(self, name: str, t_core: float) -> None:
        """Record the root ``name`` of the call at core temperature ``t_core`` [K]; more than
        ``MAX_ROOTS`` stop, as each starts a solve inside the last one."""
        if len(self.roots) >= MAX_ROOTS:
            raise ShellStateError(
                f'more than {MAX_ROOTS} crystal events in 1 call at {t_core} K'
            )
        self.t_min = min(self.t_min, float(t_core))
        self.roots.append(name)

    def end_call(self, t_core: float) -> None:
        """Write the end of a call that returned, at core temperature ``t_core`` [K]."""
        self.result = self._mark(t_core, min(self.t_min, float(t_core)))


class SnowRoots:
    """CVODE root components of a falling-crystal core, in the order of ``names``: the end of
    the table, the core reaching its lowest temperature from above, the turn of a core that
    cools below it, the core passing the temperature at which its inner core starts to melt, and
    a crossing of either temperature inside 1 step. A segment that starts cooling at its lowest
    temperature arms the turn, any other the crossing; an unarmed component is 1.

    Parameters
    ----------
    snow : CoreSnow
        The shell state; its ``t_min`` is read at each evaluation.
    temperature : callable
        ``temperature(y) -> T_core`` [K] of a solver state.
    rate : callable
        ``rate(t, y)``, the rate of T_core in any unit; its sign is used.
    table : callable
        ``table() -> SnowTable``, the table of the call.

    Attributes
    ----------
    dense : callable or None
        ``dense(t)``, the solver state at ``t`` inside the last accepted step (None before the
        first step). CVODE sees a root by the signs at the ends of a step, so without it a core
        that passes a limit and returns inside 1 step passes unseen.
    """

    names = ('table_end', 'cross', 'turn', 'melt', 'inside')
    n_roots = len(names)

    def __init__(self, snow, temperature, rate, table) -> None:
        self.snow, self.temperature, self.rate, self.table = snow, temperature, rate, table
        self.turn, self.above, self.dense = False, False, None
        self.seen, self.inside = (0.0, 0.0), None

    def guard(self, rhs):
        """``rhs`` that returns 1, the recoverable failure of CVODE, for a state below the last
        knot of the table, so that CVODE retries a shorter step and no step uses heat from
        outside the table."""

        def guarded(t, y, ydot):
            if self.temperature(y) < self.table().t_last:
                return 1
            return rhs(t, y, ydot)

        return guarded

    def check(self, states) -> None:
        """Stop when a returned state (a column of ``states``) lies below the last knot or has
        no finite temperature."""
        temp = np.array([self.temperature(y) for y in np.asarray(states).T], dtype=float)
        bad = ~((temp >= self.table().t_last) & (temp < math.inf))
        if bad.any():
            raise RuntimeError(
                f'core_module: a returned state at T_core = {temp[bad][0]:.6f} K is not at or '
                f'above the last knot of the falling-crystal table ({self.table().t_last:.6f} K)'
            )

    def arm(self, t, y) -> None:
        """Arm the components of a segment that starts at ``(t, y)``."""
        temp, t_melt = self.temperature(y), self.table().t_melt
        self.turn = temp <= self.snow.t_min and float(self.rate(t, y)) < 0.0
        self.above = temp > t_melt or (temp == t_melt and float(self.rate(t, y)) >= 0.0)
        self.seen, self.inside = (float(t), temp), None

    def _crossing(self, t1: float, temp1: float) -> tuple[float, str] | None:
        """Time and name of a crossing in the step that ends at ``(t1, temp1)`` with no sign
        change for CVODE: the core passes a limit and returns, or leaves its lowest temperature
        upward and ends below it."""
        t0, temp0 = self.seen
        if self.turn or self.dense is None or (mid := self.dense(0.5 * (t0 + t1))) is None:
            return None

        def temp(t):
            return self.temperature(self.dense(t))

        # extreme of the parabola through 3 points of the step, which CVODE takes at order <= 2
        slope = 4.0 * self.temperature(mid) - 3.0 * temp0 - temp1
        curve = 2.0 * (temp0 + temp1 - 2.0 * self.temperature(mid))
        s = -0.5 * slope / curve if curve != 0.0 else 0.0
        t_top = t0 + min(max(s, 0.0), 1.0) * (t1 - t0)
        t_min, t_melt = self.snow.t_min, self.table().t_melt
        limits = [('cross', lambda x: x < t_min, temp0 <= t_min and temp1 < t_min)]
        if self.table().held > 0.0:
            above = self.above
            limits.append(('melt', lambda x: x != t_melt and (x > t_melt) != above, False))
        found = []
        for name, past, starts_at in limits:
            if starts_at:  # up from the limit, then through it
                lo, hi = (t_top if not past(temp(t_top)) else t0), t1
            elif not past(temp1) and past(temp(t_top)):
                lo, hi = t0, t_top
            else:
                continue
            found.append((_first_past(lambda t: past(temp(t)), lo, hi), name))
        return min(found, default=None)

    def components(self, t, y):
        temp, table = self.temperature(y), self.table()
        if t > self.seen[0] and self.inside is None:
            self.inside = self._crossing(float(t), temp)
            self.seen = (float(t), temp)
        return np.array(
            [
                temp - table.t_end,
                1.0 if self.turn else temp - self.snow.t_min,
                float(self.rate(t, y)) if self.turn else 1.0,
                temp - table.t_melt if table.held > 0.0 else 1.0,
                1.0 if self.inside is None else self.inside[0] - t,
            ]
        )

    def evaluate(self, t, y, g, userdata=None):
        g[:] = self.components(t, y)
        return 0

    def fired(self, t, y) -> str | None:
        """Name of the armed component that left its side of 0 at a root ``(t, y)``, or None.

        CVODE returns a root on the far side of its sign change, so the sign decides.
        """
        temp, table = self.temperature(y), self.table()
        if temp <= table.t_end:
            return 'table_end'
        if not self.turn and temp <= self.snow.t_min:
            return 'cross'
        if self.turn and float(self.rate(t, y)) >= 0.0:
            return 'turn'
        if table.held > 0.0 and (temp <= table.t_melt if self.above else temp >= table.t_melt):
            return 'melt'
        if self.inside is not None and t >= self.inside[0]:
            return self.inside[1]
        return None
