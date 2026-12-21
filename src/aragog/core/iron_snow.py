"""Falling iron crystals in a core with sulfur (``freezing = 'fall'``).

The core is a stack of shells from the centre with fixed masses ``dm_i``. The liquid of a shell
freezes iron when its sulfur mass fraction ``x`` is below the freezing composition ``F_i``, the
composition at which the Fe-S liquidus at the shell pressure equals the adiabatic temperature
of the shell. The crystals take no sulfur. Solid iron collects at the centre as the inner core
of mass ``m_ic``, so shell ``i`` holds the solid ``chi_i = clip(m_ic - Q_i, 0, dm_i)`` (``Q_i``
the mass below the shell) and the liquid ``dm_i - chi_i``.

At each knot of the core-mantle boundary temperature, :func:`advance` takes the shells to the
fixed point of 4 rules, applied in passes until no rule acts:

1. Front step. The lowest liquid shell on the inner core and the run of liquid shells above it
   mix; while their composition is below the freezing composition of that shell, the inner core
   takes the iron that brings it there. A shell that freezes whole hands its sulfur to the
   liquid above for the same mass of iron.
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

The heat that the shells release between knots is ``L dm_ic + beta d(sum_i psi_i s_i)``, with
``s_i`` the sulfur mass of shell ``i``, ``psi_i`` its gravitational potential and ``beta`` the
compositional expansivity of sulfur: the latent heat of the inner-core growth plus the
gravitational energy of the sulfur that rises.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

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
_MIX_TOL = 1e-15  # smallest composition change that counts as a mixing action
END_TOL = TOL + 2.0 * _MIX_TOL  # the last mixing step of a knot moves x by up to _MIX_TOL
_BISECT = 64
_SOLVE_AFTER = 200  # passes before the direct solve
_MAX_PASSES = 100_000
_LIQUIDUS = AlloyLiquidus({'S': 0.0})


class EutecticError(ValueError):
    """Core liquid at its eutectic composition, where FeS crystallises with the iron."""


class SulfurBudgetError(RuntimeError):
    """The core holds too little sulfur for any state of the shells at a knot."""


class DensityFactorError(ValueError):
    """Core liquid past the bound ``1 - beta x >= LIN_FACTOR_MIN`` of the core alloy density law."""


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
    """
    if not isinstance(liquidus, AlloyLiquidus):
        raise TypeError(f'the freezing composition needs an AlloyLiquidus, got {liquidus!r}')
    p = np.atleast_1d(np.asarray(pressure, dtype=float))
    t = np.broadcast_to(np.asarray(temperature, dtype=float), p.shape)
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


def _lowest_live(col: Column) -> int:
    live = np.flatnonzero(col.kind != SOLID)
    return int(live[0]) if live.size else col.mass.size


def _liquid_run(col: Column, i: int) -> tuple[int, int]:
    """First and last shell of the run of liquid shells that holds shell ``i``."""
    lo = hi = i
    while lo > 0 and col.kind[lo - 1] == LIQUID:
        lo -= 1
    while hi + 1 < col.mass.size and col.kind[hi + 1] == LIQUID:
        hi += 1
    return lo, hi


def _rain(col: Column, i: int, iron: float) -> None:
    """Iron shed above shell ``i`` melts in the nearest liquid below it, or joins the inner core."""
    j = i - 1
    while j >= 0 and col.kind[j] != LIQUID:
        j -= 1
    if j >= 0:
        lo, hi = _liquid_run(col, j)
        run = slice(lo, hi + 1)
        total = col.m[run].sum()
        if total > 0.0:
            col.m[run] += iron * col.m[run] / total
            return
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
        m_run, s_run = math.fsum(col.m[run]), math.fsum(col.s[run])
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
    m_run, s_run = math.fsum(col.m[run]), math.fsum(col.s[run])
    if col.kind[i] == LIQUID and base == _lowest_live(col) and s_run < (f[base] - TOL) * m_run:
        return True  # the front step acts on this run at the start of the next pass
    mixed = False
    if col.kind[i] == ZONE and hi > i and m_run > 0.0:
        new = col.m[run] * (s_run / m_run)
        mixed = bool(np.any(np.abs(new - col.s[run]) > _MIX_TOL * col.m[run]))
        col.s[run] = new
    if target <= 0.0 or m_run <= 0.0 or not s_run < (target - TOL) * m_run:
        return mixed
    iron = m_run - s_run / target
    col.m[run] -= iron * col.m[run] / m_run
    if base > lo:
        col.kind[base] = ZONE
    _rain(col, base, iron)
    return True


def _sweep(col: Column, f: np.ndarray) -> bool:
    """Sweep from the top (rule 2). Returns whether it acted."""
    n = col.mass.size
    acted, dirty = False, True
    base = _lowest_live(col)  # no rule of the sweep makes a shell solid
    for i in range(n - 1, -1, -1):
        kind = col.kind[i]
        if kind == SOLID or col.m[i] <= 0.0:
            continue
        if kind == LIQUID and (dirty or i + 1 == n or col.kind[i + 1] != LIQUID):
            acted |= _mix_run(col, *_liquid_run(col, i))  # each run mixes before its cold test
            dirty = False
        x = col.s[i] / col.m[i]
        below = col.kind[i - 1] if i > 0 else SOLID
        if below != SOLID and col.m[i - 1] > 0.0 and col.s[i - 1] / col.m[i - 1] > x + TOL:
            if below == ZONE:  # the shell mixes with the richer zone below it
                m_t, s_t = col.m[i - 1] + col.m[i], col.s[i - 1] + col.s[i]
                col.s[i - 1] = col.m[i - 1] * (s_t / m_t)
                col.s[i] = s_t - col.s[i - 1]
                col.kind[i] = LIQUID
                acted = dirty = True
                continue
            if kind == ZONE:  # the zone opens and mixes with the richer liquid below it
                col.kind[i] = LIQUID
                acted = dirty = True
                continue
        if f[i] <= 0.0 or (kind == ZONE and x > f[i] + ZONE_OPEN):
            if kind == ZONE:
                col.kind[i] = LIQUID
                acted = dirty = True
            continue
        if (
            not x < f[i] - TOL or i == base
        ):  # the front step acts on the shell on the inner core
            continue
        grad = f[i + 1] - f[i] if i + 1 < n else (f[i] - f[i - 1] if i > 0 else 0.0)
        if grad >= -GRAD_TOL:
            iron = col.m[i] * (1.0 - x / f[i])
            col.m[i] -= iron
            col.kind[i] = ZONE
            _rain(col, i, iron)
            acted = dirty = True
        elif _strip(col, f, i):
            acted = dirty = True
    return acted


def _mix_run(col: Column, lo: int, hi: int) -> bool:
    """Mix the liquid shells ``lo`` to ``hi`` to one composition. Returns whether a shell's
    sulfur moved by more than ``_MIX_TOL`` of its liquid."""
    run = slice(lo, hi + 1)
    m_run = math.fsum(col.m[run])
    if hi == lo or m_run <= 0.0:
        return False
    new = col.m[run] * (math.fsum(col.s[run]) / m_run)
    moved = bool(np.any(np.abs(new - col.s[run]) > _MIX_TOL * col.m[run]))
    col.s[run] = new
    return moved


def _mix(col: Column) -> None:
    """Mixing (rule 3): each run of liquid shells takes one composition."""
    i, n = 0, col.mass.size
    while i < n:
        if col.kind[i] != LIQUID:
            i += 1
            continue
        _, hi = _liquid_run(col, i)
        _mix_run(col, i, hi)
        i = hi + 1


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
    room = col.mass - col.solid()
    full = room <= 1e-12 * col.mass
    parcel_m = parcel_s = 0.0
    acted = False
    i = 0
    while i < n:
        if col.kind[i] == SOLID or full[i]:
            if col.kind[i] != SOLID:
                parcel_m, parcel_s = parcel_m + col.m[i], parcel_s + col.s[i]
                col.m[i] = col.s[i] = 0.0
                col.kind[i] = SOLID
                acted = True
            i += 1
            continue
        hi = i
        if col.kind[i] == LIQUID:
            while hi + 1 < n and col.kind[hi + 1] == LIQUID and not full[hi + 1]:
                hi += 1
        unit = slice(i, hi + 1)
        m_unit = math.fsum(col.m[unit]) + parcel_m
        s_unit = math.fsum(col.s[unit]) + parcel_s
        excess = math.fsum([*(col.m[unit] - room[unit]), parcel_m])  # no core-size sum
        x_unit = s_unit / m_unit if m_unit > 0.0 else 0.0
        if excess >= 0.0:
            col.m[unit] = room[unit]
        else:
            col.m[unit] = room[unit] * (m_unit / math.fsum(room[unit]))
        col.s[unit] = col.m[unit] * x_unit
        parcel_m = max(excess, 0.0)
        parcel_s = parcel_m * x_unit
        i = hi + 1
    if parcel_m > 0.0:
        total = col.mass.sum()
        if parcel_m > 1e-12 * total:
            raise RuntimeError(f'{parcel_m:.6e} kg of liquid has no room in the core')
        live = col.kind != SOLID
        share = col.m[live] / col.m[live].sum()
        col.m[live] += parcel_m * share
        col.s[live] += parcel_s * share
    live = col.kind != SOLID
    gap = room[live] - col.m[live]
    short, r_live = math.fsum(gap), math.fsum(room[live])
    share = short / r_live if r_live > 0.0 else 0.0
    if np.any(gap > room[live] * share + 4.0 * np.spacing(col.mass.sum())):
        if short > 1e-12 * col.mass.sum():
            raise RuntimeError(f'{short:.6e} kg of room has no liquid in the core')
        col.m[live] = room[live] * (1.0 - short / r_live)
    return acted


def _finite(col: Column) -> None:
    """Stop on an infinity or a NaN in the liquid, the sulfur, the inner core or the potential."""
    if not all(np.all(np.isfinite(v)) for v in (col.m, col.s, col.m_ic, col.psi)):
        raise RuntimeError('a shell or the inner core holds a value that is not finite')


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
        raise RuntimeError(f'a shell misses its mass by {fill.max():.3e} kg')
    if np.any(col.m[~live] != 0.0) or np.any(col.s[~live] != 0.0):
        raise RuntimeError('liquid lies inside the inner core')
    if (
        np.any(col.m < -1e-12 * col.mass)
        or np.any(col.s < 0.0)
        or np.any(col.s > col.m + 1e-300)
    ):
        raise RuntimeError('a shell holds a negative mass or more sulfur than liquid')
    if abs(math.fsum(col.s) - s0) > 1e-12 * max(s0, 1e-300):
        raise RuntimeError(
            f'sulfur does not close: {math.fsum(col.s):.17e} against {s0:.17e} kg'
        )
    if abs(math.fsum(col.m) + col.m_ic - m0) > 1e-13 * m0:
        raise RuntimeError('mass does not close')
    held = (col.kind != SOLID) & (col.m > 0.0)
    x = col.s[held] / col.m[held]
    if np.any(x < f[held] - END_TOL):
        raise RuntimeError('a shell ends the knot below its freezing composition')
    if np.any(x[:-1] - x[1:] > END_TOL):
        raise RuntimeError('a shell ends the knot with more sulfur than the shell above it')
    lo = _lowest_live(col)
    if lo < col.mass.size and col.kind[lo] == ZONE:
        raise RuntimeError('the shell on the inner core ends the knot as a zone')
    if col.m_ic > ic0 + 1e-15 * m0 and lo < col.mass.size:
        inside = lo == 0 or chi[lo] > 1e-9 * col.mass[lo]  # above shell-edge round-off
        if col.s[lo] > ((f[lo] if inside else max(f[lo], f[lo - 1])) + 1e-12) * col.m[lo]:
            raise RuntimeError('the front liquid holds more sulfur than the F that stopped it')


def _pass(col: Column, f: np.ndarray) -> bool:
    """One pass of the 4 rules; returns whether a rule acted, a mixing step that changes a
    composition included."""
    acted, inside = _front(col, f)
    swept = _sweep(col, f)
    s = col.s.copy()
    _mix(col)
    mixed = bool(np.any(np.abs(col.s - s) > _MIX_TOL * col.m))
    if inside or swept:
        acted |= _displace(col)
    return acted or swept or mixed


def _solve_zones(col: Column, f: np.ndarray) -> Column | None:
    """The fixed point of zones over runs of liquid in 1 step, or None.

    Zones over liquid hotter than its freezing composition shed iron that melts in the liquid,
    and the volume rule lifts liquid back into them, so the passes approach the fixed point only
    as 1 / n. At the fixed point each block of zones fills its room on its freezing composition
    and the liquid run directly below it takes the rest of the sulfur. The state is returned
    only when 1 more pass changes nothing; a block that needs more sulfur than it and the liquid
    run below it hold gives None, and the passes go on.
    """
    out = col.copy()
    room = out.mass - out.solid()
    n, i, changed = out.mass.size, 0, False
    while i < n:
        if out.kind[i] != LIQUID:
            i += 1
            continue
        lo, hi = _liquid_run(out, i)
        z = hi + 1
        while z < n and out.kind[z] == ZONE:
            z += 1
        if z > hi + 1:
            run, zones = slice(lo, hi + 1), slice(hi + 1, z)
            m_run = math.fsum(out.m[run]) + math.fsum(out.m[zones]) - math.fsum(room[zones])
            if abs(m_run - math.fsum(room[run])) > 1e-12 * out.mass.sum():
                return None
            s_run = math.fsum(out.s[run]) + math.fsum(out.s[zones])
            s_run -= math.fsum(f[zones] * room[zones])
            if s_run < -TOL * m_run:
                return None
            x_run = max(s_run, 0.0) / math.fsum(room[run])
            if np.any(x_run < f[run] - TOL):
                return None
            out.m[zones], out.s[zones] = room[zones], f[zones] * room[zones]
            out.m[run], out.s[run] = room[run], room[run] * x_run
            changed = True
        i = z
    return out if changed and not _pass(out.copy(), f) else None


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
            f'(shell {lo}) is above the melting point of iron, so the inner core cannot grow, '
            'and every shell must hold its freezing composition and no more sulfur than the '
            'shell above it; the shell model has no state at this knot'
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
    RuntimeError
        When the core holds too little sulfur for any state (:func:`_sulfur_budget`), the rules
        reach no end state, or an invariant fails.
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
    for n in range(1, _MAX_PASSES + 1):
        if not _pass(col, f):
            break
        if n % _SOLVE_AFTER == 0 and (fixed := _solve_zones(col, f)) is not None:
            col.m, col.s, col.kind, col.m_ic = fixed.m, fixed.s, fixed.kind, fixed.m_ic
            break
    else:
        raise RuntimeError(f'the shell rules reach no end state in {_MAX_PASSES} passes')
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
        knot 0 [J] at each knot.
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
        self.t_first = shells.first_crystals(x0)
        self._col = Column(shells.mass, shells.potential, x0)
        self._knots, self._inner, self._moment = [self.t_first], [0.0], [self._col.moment()]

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
        """Add the knots down to ``t_low`` [K]; ``on_knot(k, t, column)`` sees each new one.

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
            try:
                advance(col, self.shells.x_freeze(t))
                x = np.divide(col.s, col.m, out=np.zeros_like(col.m), where=col.m > 0.0)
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
            self._inner.append(col.m_ic)
            self._moment.append(col.moment())
            if on_knot is not None:
                on_knot(k, t, col)
            k += 1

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
        """Heat released [J] from the first crystals down to ``t`` [K], monotone cubic Hermite
        between knots."""
        return self._interp(self.released, t)

    def inner_core_at(self, t: float) -> float:
        """Inner-core mass [kg] at ``t`` [K], interpolated as :meth:`released_at`."""
        return self._interp(self.inner_core, t)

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
        d = PchipInterpolator(u, r)(u, 1)
        size = max(4, 1 << (n - 1).bit_length())
        pad = np.zeros(size - n)
        return SnowTable(
            self.t_first, self.step, n, np.r_[r, pad], np.r_[d, pad], t_min, t_min0
        )


@register_pytree
class SnowTable:
    """Heat released by the path on its knots, for the core rate in a compiled program.

    ``r`` [J] is the heat released since the first crystals and ``d`` [J/K] its monotone cubic
    Hermite slope in ``u = t_first - T`` at the knots ``u_k = k step``, both padded with zeros
    to a power of 2; ``n`` knots are valid and the table ends at ``t_end``, the knot before the
    last. Cooling below ``t_min`` [K], the lowest core temperature reached, releases the path
    heat; ``t_min0`` is that temperature at the call start.
    """

    def __init__(self, t_first, step, n, r, d, t_min, t_min0) -> None:
        self.t_first, self.step, self.n = float(t_first), float(step), float(n)
        self.r, self.d = np.asarray(r, dtype=float), np.asarray(d, dtype=float)
        self.t_min, self.t_min0 = float(t_min), float(t_min0)

    @property
    def t_end(self) -> float:
        """Core temperature [K] where the table ends."""
        return self.t_first - (self.n - 2.0) * self.step

    @property
    def t_last(self) -> float:
        """Core temperature [K] of the last knot, 1 knot past the end; the table holds no value
        below it."""
        return self.t_first - (self.n - 1.0) * self.step

    def _hermite(self, t, slope: bool):
        h = self.step
        x = jnp.clip(self.t_first - t, 0.0, (self.n - 1.0) * h) / h  # no extrapolation
        k = jnp.clip(jnp.floor(x), 0.0, self.n - 2.0).astype(jnp.int32)
        s = x - k
        r0, r1, d0, d1 = self.r[k], self.r[k + 1], self.d[k], self.d[k + 1]
        if slope:
            return (
                6.0 * s * (s - 1.0) * (r0 - r1) / h
                + (3.0 * s - 1.0) * (s - 1.0) * d0
                + (s * (3.0 * s - 2.0) * d1)
            )
        return (
            (1.0 + 2.0 * s) * (1.0 - s) ** 2 * r0
            + s * s * (3.0 - 2.0 * s) * r1
            + h * s * (1.0 - s) * ((1.0 - s) * d0 - s * d1)
        )

    def released(self, t):
        """Heat released [J] from the first crystals down to ``t`` [K]."""
        return self._hermite(t, slope=False)

    def capacity(self, t):
        """Capacity [J/K] the released heat adds at ``t`` [K]: its slope below ``t_min``."""
        return jnp.where(t < self.t_min, self._hermite(t, slope=True), 0.0)


@dataclass(frozen=True)
class Mark:
    """Core state of the shells: the core temperature [K] a call starts or ends at, the lowest
    temperature reached [K] (at most the first crystals) and the inner-core mass [kg]."""

    t_core: float
    t_min: float
    inner_core: float


class CoreSnow:
    """The shell state of a solver core with falling crystals, from call to call.

    ``entry`` is the state at the last start (``set_initial_entropy``), from which every call
    starts; ``result`` is the end of the last call that returned. A start takes ``result`` only
    when its core temperature equals the end of that call bit for bit, so a call that the caller
    rejects counts 0 times. ``roots`` names the roots of the last call.
    """

    def __init__(self, path: SnowPath) -> None:
        self.path = path
        self.entry: Mark | None = None
        self.result: Mark | None = None
        self.roots: list[str] = []
        self.t_min = path.t_first
        self._warned = False

    def _mark(self, t_core: float, t_min: float) -> Mark:
        t_min = min(t_min, self.path.t_first)
        inner = self.path.inner_core_at(t_min) if t_min < self.path.t_first else 0.0
        return Mark(float(t_core), float(t_min), float(inner))

    def start(self, t0: float) -> None:
        """Set the state a call starts from, at core temperature ``t0`` [K].

        Raises
        ------
        ValueError
            For a first start below the first crystals, a start that matches neither the end
            nor the start of a call that grew crystals, and a start below the lowest temperature
            reached, which would skip the heat of the crystals between them.
        """
        t0, first = float(t0), self.path.t_first
        e, r = self.entry, self.result
        if e is None:
            if t0 < first:
                raise ValueError(
                    f'core_module: the core starts at {t0:.3f} K, below its first crystals '
                    f'({first:.3f} K), with no shell history to start from'
                )
            self.entry = self.result = self._mark(t0, first)
            return
        base = e
        if r is not None and r.t_min != e.t_min:
            if t0 == r.t_core and t0 != e.t_core:
                base = r
            elif not (t0 == e.t_core and t0 != r.t_core):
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
                '(%.1f K) with falling crystals present; the model does not melt the crystals or '
                'mix the zones, so they stay as they are until the core cools below it',
                t0 - base.t_min,
                base.t_min,
            )
        self.entry = Mark(t0, base.t_min, base.inner_core)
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
        self.t_min, self.roots = self.entry.t_min, []

    def table(self) -> SnowTable:
        """The table of the call down to ``LOOKAHEAD`` below its lowest temperature."""
        return self.path.table(self.t_min - LOOKAHEAD, self.t_min, self.entry.t_min)

    def root(self, name: str, t_core: float) -> None:
        """Record the root ``name`` of the call at core temperature ``t_core`` [K]."""
        self.t_min = min(self.t_min, float(t_core))
        self.roots.append(name)

    def end_call(self, t_core: float) -> None:
        """Write the end of a call that returned, at core temperature ``t_core`` [K]."""
        self.result = self._mark(t_core, min(self.t_min, float(t_core)))


class SnowRoots:
    """CVODE root components of a falling-crystal core, in this order: the end of the table,
    the core reaching its lowest temperature from above, and the turn of a core that cools
    below it. A segment that starts cooling at its lowest temperature arms the turn, any other
    the crossing; an unarmed component is 1.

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
    """

    names = ('table_end', 'cross', 'turn')
    n_roots = 3

    def __init__(self, snow, temperature, rate, table) -> None:
        self.snow, self.temperature, self.rate, self.table = snow, temperature, rate, table
        self.turn, self.rate0 = False, 1.0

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
        bad = ~(temp >= self.table().t_last)
        if bad.any():
            raise RuntimeError(
                f'core_module: a returned state at T_core = {temp[bad][0]:.6f} K is not at or '
                f'above the last knot of the falling-crystal table ({self.table().t_last:.6f} K)'
            )

    def arm(self, t, y) -> None:
        """Arm the components of a segment that starts at ``(t, y)``."""
        self.turn = False
        if self.temperature(y) <= self.snow.t_min:
            self.rate0 = float(self.rate(t, y))
            self.turn = self.rate0 < 0.0

    def components(self, t, y):
        temp = self.temperature(y)
        return np.array(
            [
                temp - self.table().t_end,
                1.0 if self.turn else temp - self.snow.t_min,
                float(self.rate(t, y)) if self.turn else 1.0,
            ]
        )

    def evaluate(self, t, y, g, userdata=None):
        g[:] = self.components(t, y)
        return 0

    def fired(self, t, y) -> str | None:
        """Name of the armed component that left its side of 0 at a root ``(t, y)``, or None.

        CVODE returns a root on the far side of its sign change, so the sign decides.
        """
        temp = self.temperature(y)
        if temp <= self.table().t_end:
            return 'table_end'
        if not self.turn and temp <= self.snow.t_min:
            return 'cross'
        if self.turn and float(self.rate(t, y)) >= 0.0:
            return 'turn'
        return None
