"""JAX-based entropy EOS layer for PALEOS P-S tables.

Drop-in replacement for aragog.eos.entropy.EntropyEOS using JAX arrays
and jax.scipy.interpolate.RegularGridInterpolator. All methods are
JIT-compilable and differentiable via jax.grad.

Table loading uses the existing numpy loader (disk I/O is not JIT-compiled).
The loaded grids are converted to JAX arrays and stored as equinox Module
fields so the entire EOS object is a valid JAX pytree.

Dependencies: jax, equinox (both already in PROTEUS ecosystem via atmodeller).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from aragog.config.phases import MUSH_BUOYANCY_DEFAULT, check_mush_buoyancy
from aragog.eos.mush import (
    MIN_MUSH_CP,
    MIN_MUSH_DENSITY,
    MIN_MUSH_DS,
    MIN_MUSH_DT,
    local_buoyancy,
)
from aragog.eos.table_cache import read_cached_table

# Enable float64 (atmodeller does the same in its __init__.py)
jax.config.update('jax_enable_x64', True)

logger = logging.getLogger('fwl.' + __name__)

# ---------------------------------------------------------------------------
# SPIDER-parity combined phase state (mirrors numpy EntropyPhaseEvaluator
# ._update_eos: single-pass evaluation, all properties derived from one
# shared (S_sol, S_liq, gphi, smth, T_sol, T_liq, rho_sol, rho_liq) cache).
# ---------------------------------------------------------------------------


class PhaseState(NamedTuple):
    """Material properties at (P, S) following SPIDER eos_composite.c convention.

    All scalar properties (T, rho, Cp, alpha, dTdPs, k) result from a
    smth-blend between two-phase ``mixed`` values (analytical formulas at
    the phase boundaries) and ``single`` table values (looked up at the
    actual P and at S_sol or S_liq when mushy). This matches numpy
    ``EntropyPhaseEvaluator._update_eos`` step-for-step.
    """

    temperature: jax.Array  # [K]
    density: jax.Array  # [kg/m^3]
    heat_capacity: jax.Array  # [J/kg/K]
    thermal_expansivity: jax.Array  # [1/K]
    dTdPs: jax.Array  # [K/Pa]
    thermal_conductivity: jax.Array  # [W/m/K]
    melt_fraction: jax.Array  # phi, clipped to [0, 1]
    gphi: jax.Array  # untruncated melt fraction
    smth: jax.Array  # mixed-vs-single blend factor
    latent_heat: jax.Array  # [J/kg]
    solidus_temperature: jax.Array | None = None  # [K]
    temperature_slope: jax.Array | None = None  # (dT/dS)_P of the blend [K^2 kg/J]
    flow_heat_capacity: jax.Array | None = None  # [J/kg/K]


def _tanh_weight_jax(x: jax.Array, threshold: float, width: float) -> jax.Array:
    """0.5 * (1 + tanh((x - threshold) / width)). Mirrors aragog.utilities.tanh_weight."""
    return 0.5 * (1.0 + jnp.tanh((x - threshold) / width))


# ---------------------------------------------------------------------------
# Table loading (numpy, not JIT-compiled)
# ---------------------------------------------------------------------------


def _load_spider_ps_table(filepath: Path) -> dict:
    """Load a SPIDER-format P-S property table from disk.

    Parameters
    ----------
    filepath : Path
        Path to the .dat file.

    Returns
    -------
    dict
        Keys: 'P' (1D float64), 'S' (1D float64), 'values' (2D float64,
        shape (n_P, n_S)), 'n_P', 'n_S'.
    """
    with open(filepath) as f:
        header = f.readline().strip()
        parts = header.split()
        n_header = int(parts[1])
        n_P = int(parts[2])
        n_S = int(parts[3])
        for _ in range(n_header - 1):
            line = f.readline()
        scales_line = line.strip().lstrip('#').strip()
        scales = scales_line.split()
        P_scale = float(scales[0])
        S_scale = float(scales[1])
        Q_scale = float(scales[2])

    data = read_cached_table(filepath, skiprows=n_header)
    P_all = data[:, 0] * P_scale
    S_all = data[:, 1] * S_scale
    Q_all = data[:, 2] * Q_scale

    P_unique = np.unique(P_all)
    S_unique = np.unique(S_all)

    if len(P_unique) != n_P or len(S_unique) != n_S:
        logger.warning(
            'Table %s: expected %d x %d grid, got %d x %d unique values',
            filepath.name,
            n_P,
            n_S,
            len(P_unique),
            len(S_unique),
        )

    # SPIDER writes S varying slowest, P varying fastest.
    # Reshape to (n_S, n_P) then transpose to (n_P, n_S).
    values = Q_all.reshape(n_S, n_P).T

    return {
        'P': P_unique,
        'S': S_unique,
        'values': values,
        'n_P': len(P_unique),
        'n_S': len(S_unique),
    }


def _load_spider_phase_boundary(filepath: Path) -> dict:
    """Load a SPIDER-format phase boundary file (solidus or liquidus in P-S).

    Returns
    -------
    dict
        Keys: 'P' (1D float64), 'S' (1D float64).
    """
    with open(filepath) as f:
        header = f.readline().strip()
        parts = header.split()
        n_header = int(parts[1])
        for _ in range(n_header - 1):
            line = f.readline()
        scales_line = line.strip().lstrip('#').strip()
        scales = scales_line.split()
        P_scale = float(scales[0])
        S_scale = float(scales[1])

    data = read_cached_table(filepath, skiprows=n_header)
    P = data[:, 0] * P_scale
    S = data[:, 1] * S_scale

    return {'P': P, 'S': S}


# ---------------------------------------------------------------------------
# JAX interpolator helpers
# ---------------------------------------------------------------------------


def _bilinear_interp(
    P_grid: jax.Array,
    S_grid: jax.Array,
    values: jax.Array,
    P_query: jax.Array,
    S_query: jax.Array,
) -> jax.Array:
    """Bilinear interpolation on a regular (P, S) grid.

    Pure JAX implementation with no external interpolator objects.
    Clamps queries to the grid domain. Equivalent to scipy/jax
    RegularGridInterpolator with method='linear'.

    Parameters
    ----------
    P_grid : (n_P,) sorted ascending
    S_grid : (n_S,) sorted ascending
    values : (n_P, n_S) property values
    P_query, S_query : (N,) query points

    Returns
    -------
    (N,) interpolated values
    """
    # Clamp to grid domain
    P_c = jnp.clip(P_query, P_grid[0], P_grid[-1])
    S_c = jnp.clip(S_query, S_grid[0], S_grid[-1])

    # Find grid indices: searchsorted gives the index of the right edge.
    # Clamp to [0, n-2] so i and i+1 are both valid indices.
    #
    # stop_gradient on indices: they are discrete (non-differentiable)
    # and keeping them in the trace graph makes implicit solver JIT
    # compilation intractable. This gives the EXACT analytic Jacobian
    # of the bilinear interpolation WITHIN each grid cell, with
    # gradients flowing through tp, ts (smooth) and through the
    # constant cell-corner values v00, v10, v01, v11 (treated as
    # constant w.r.t. the query). At cell boundaries the bilinear
    # function is C^0 but its Jacobian is naturally discontinuous;
    # CVODE absorbs that as a stiff-region step-rejection event.
    # See test_jax_eos_jacobian_within_cell.py for the parity test.
    ip = jax.lax.stop_gradient(
        jnp.clip(jnp.searchsorted(P_grid, P_c, side='right') - 1, 0, len(P_grid) - 2)
    )
    js = jax.lax.stop_gradient(
        jnp.clip(jnp.searchsorted(S_grid, S_c, side='right') - 1, 0, len(S_grid) - 2)
    )

    # Fractional position within the cell
    P0 = P_grid[ip]
    P1 = P_grid[ip + 1]
    S0 = S_grid[js]
    S1 = S_grid[js + 1]

    tp = (P_c - P0) / jnp.maximum(P1 - P0, 1e-30)
    ts = (S_c - S0) / jnp.maximum(S1 - S0, 1e-30)

    # Four corner values
    v00 = values[ip, js]
    v10 = values[ip + 1, js]
    v01 = values[ip, js + 1]
    v11 = values[ip + 1, js + 1]

    # Bilinear blend
    return v00 * (1 - tp) * (1 - ts) + v10 * tp * (1 - ts) + v01 * (1 - tp) * ts + v11 * tp * ts


@jax.custom_jvp
def _melt_fraction_of(gphi: jax.Array, in_band: jax.Array) -> jax.Array:
    """``clip(gphi, 0, 1)`` with slope 1 where ``in_band`` holds and slope 0 elsewhere.

    ``in_band``, of the shape of ``gphi``, decides whether the solidus (``gphi`` 0) and the
    liquidus (1) take the slope of the mixture or of the pure phase; ``jnp.clip`` alone has
    slope 1/2 at both.
    """
    return jnp.clip(gphi, 0.0, 1.0)


@_melt_fraction_of.defjvp
def _melt_fraction_slope(primals, tangents):
    return _melt_fraction_of(*primals), jnp.where(primals[1], tangents[0], 0.0)


class StaticArray:
    """A NumPy array held as a static pytree field: a compile-time constant compared by value.

    The array is a read-only copy, so an in-place change raises instead of leaving a program
    that computes with the old values. The hash covers the bytes, dtype and shape and is taken
    once; equality is identity first, then the full content.
    """

    __slots__ = ('value', '_hash')

    def __init__(self, a) -> None:
        a = np.asarray(a)
        if np.iscomplexobj(a) or not np.all(np.isfinite(a)):
            raise ValueError('a static grid must hold finite real values')
        a = np.ascontiguousarray(a, dtype=float)
        # backed by immutable bytes, so the write flag cannot be set back
        value = np.frombuffer(a.tobytes(), dtype=float).reshape(a.shape)
        object.__setattr__(self, 'value', value)
        object.__setattr__(self, '_hash', hash((value.tobytes(), value.dtype.str, value.shape)))

    def __setattr__(self, name, value) -> None:
        raise AttributeError('a StaticArray cannot change after it is built')

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return (StaticArray, (np.array(self.value),))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        return (
            isinstance(other, StaticArray)
            and self._hash == other._hash
            and self.value.shape == other.value.shape
            and np.array_equal(self.value, other.value)
        )


class _Table2D(eqx.Module):
    """A single 2D (P, S) property table as a JAX pytree.

    Stores the raw grid arrays and values. Interpolation is done
    with a pure JAX bilinear function (no scipy/jax
    RegularGridInterpolator object, which causes pytree issues
    with diffrax).
    """

    _P_grid: StaticArray = eqx.field(static=True)
    _S_grid: StaticArray = eqx.field(static=True)
    _values: jax.Array
    P_min: float
    P_max: float
    S_min: float
    S_max: float

    def __init__(self, P: np.ndarray, S: np.ndarray, values: np.ndarray):
        self._P_grid = StaticArray(P)
        self._S_grid = StaticArray(S)
        self._values = jnp.asarray(values)
        self.P_min = float(P[0])
        self.P_max = float(P[-1])
        self.S_min = float(S[0])
        self.S_max = float(S[-1])

    def __call__(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Query the table at (P, S), clamping to the table domain."""
        return _bilinear_interp(
            jnp.asarray(self._P_grid.value),
            jnp.asarray(self._S_grid.value),
            self._values,
            P,
            S,
        )


class _PhaseBoundary1D(eqx.Module):
    """A 1D phase boundary curve S(P) as a JAX-compatible pytree.

    Uses jnp.interp (linear, with end-value clamping), as the numpy
    ``_load_spider_phase_boundary`` interp path.
    """

    _P: StaticArray = eqx.field(static=True)
    _S: jax.Array

    def __init__(self, P: np.ndarray, S: np.ndarray):
        self._P = StaticArray(P)
        self._S = jnp.asarray(S)

    def __call__(self, P: jax.Array) -> jax.Array:
        """Evaluate S_boundary(P) with linear interpolation and clamping."""
        return jnp.interp(P, jnp.asarray(self._P.value), self._S)


# ---------------------------------------------------------------------------
# Main EOS class
# ---------------------------------------------------------------------------


class EntropyEOS_JAX(eqx.Module):
    """JAX-based entropy EOS from PALEOS P-S tables.

    Drop-in replacement for ``aragog.eos.entropy.EntropyEOS`` with all
    lookups JIT-compilable and differentiable. Constructed from the same
    SPIDER-format table files.

    Parameters
    ----------
    eos_dir : Path or str
        Directory containing the SPIDER-format P-S table files.

    Notes
    -----
    A non-finite input entropy (NaN, +inf or -inf) propagates as NaN
    through every entropy-derived output of ``compute_phase_state`` and
    the property methods below, keyed on the input entropy via
    ``jnp.isfinite(S)``, instead of raising or clamping to a finite
    value. ``latent_heat`` takes only pressure and stays finite. This
    keeps the lookups pure and safe under ``jax.jit`` and ``jax.vmap``,
    where a Python raise is not possible. A finite entropy outside the
    table domain still clamps to the table edge; only non-finite entropy
    becomes NaN.

    The numpy reference EOS handles non-finite entropy at two different
    entry points. The direct property lookups in ``aragog.eos.entropy``
    (``EntropyEOS.temperature`` and the others) never raise: a NaN
    entropy returns NaN and +-inf or a finite out-of-domain entropy
    clamps to the table edge, each with a log warning
    (``strict_range`` defaults to False). The phase evaluator
    ``EntropyPhaseEvaluator._update_eos`` in ``aragog.eos.entropy_phase``
    has an eager NaN backstop that raises ``RuntimeError`` when a lookup
    yields NaN, so a NaN entropy raises there while +-inf and finite
    out-of-domain entropy clamp to the edge. The JAX path uses NaN as the
    single sentinel across both, because it cannot raise under a
    transform.
    """

    # Property tables (4 properties x 2 phases = 8 tables)
    _temperature_solid: _Table2D
    _temperature_melt: _Table2D
    _density_solid: _Table2D
    _density_melt: _Table2D
    _heat_capacity_solid: _Table2D
    _heat_capacity_melt: _Table2D
    _dTdPs_solid: _Table2D
    _dTdPs_melt: _Table2D

    # Phase boundaries
    _solidus: _PhaseBoundary1D
    _liquidus: _PhaseBoundary1D

    # Domain bounds (for external use)
    P_min: float
    P_max: float
    S_min: float
    S_max: float

    def __init__(self, eos_dir: Path | str):
        eos_dir = Path(eos_dir)
        if not eos_dir.is_dir():
            raise FileNotFoundError(f'EOS directory not found: {eos_dir}')

        logger.info('Loading JAX entropy EOS from %s', eos_dir)

        # Load tables from disk (numpy) and convert to JAX interpolators
        def _make_table(name: str, phase: str) -> _Table2D:
            if name == 'dTdPs':
                fname = f'adiabat_temp_grad_{phase}.dat'
            else:
                fname = f'{name}_{phase}.dat'
            t = _load_spider_ps_table(eos_dir / fname)
            return _Table2D(t['P'], t['S'], t['values'])

        self._temperature_solid = _make_table('temperature', 'solid')
        self._temperature_melt = _make_table('temperature', 'melt')
        self._density_solid = _make_table('density', 'solid')
        self._density_melt = _make_table('density', 'melt')
        self._heat_capacity_solid = _make_table('heat_capacity', 'solid')
        self._heat_capacity_melt = _make_table('heat_capacity', 'melt')
        self._dTdPs_solid = _make_table('dTdPs', 'solid')
        self._dTdPs_melt = _make_table('dTdPs', 'melt')

        # Phase boundaries
        sol = _load_spider_phase_boundary(eos_dir / 'solidus_P-S.dat')
        liq = _load_spider_phase_boundary(eos_dir / 'liquidus_P-S.dat')
        self._solidus = _PhaseBoundary1D(sol['P'], sol['S'])
        self._liquidus = _PhaseBoundary1D(liq['P'], liq['S'])

        # Domain bounds. P uses the temperature tables only (grid shape
        # reference for callers). S is the union across every loaded
        # table, so a value outside [S_min, S_max] is guaranteed to be
        # clamped by at least one table lookup below.
        self.P_min = min(self._temperature_solid.P_min, self._temperature_melt.P_min)
        self.P_max = max(self._temperature_solid.P_max, self._temperature_melt.P_max)
        self.S_min = min(
            self._temperature_solid.S_min,
            self._temperature_melt.S_min,
            self._density_solid.S_min,
            self._density_melt.S_min,
            self._heat_capacity_solid.S_min,
            self._heat_capacity_melt.S_min,
            self._dTdPs_solid.S_min,
            self._dTdPs_melt.S_min,
        )
        self.S_max = max(
            self._temperature_solid.S_max,
            self._temperature_melt.S_max,
            self._density_solid.S_max,
            self._density_melt.S_max,
            self._heat_capacity_solid.S_max,
            self._heat_capacity_melt.S_max,
            self._dTdPs_solid.S_max,
            self._dTdPs_melt.S_max,
        )

        logger.info(
            'JAX EOS loaded: P=[%.2e, %.2e] Pa, S=[%.0f, %.0f] J/kg/K',
            self.P_min,
            self.P_max,
            self.S_min,
            self.S_max,
        )

    # ------------------------------------------------------------------
    # Phase boundaries
    # ------------------------------------------------------------------

    def solidus_entropy(self, P: jax.Array) -> jax.Array:
        """Solidus entropy S_sol(P) [J/kg/K]."""
        return self._solidus(P)

    def liquidus_entropy(self, P: jax.Array) -> jax.Array:
        """Liquidus entropy S_liq(P) [J/kg/K]."""
        return self._liquidus(P)

    def melt_fraction(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Melt fraction phi from position between solidus and liquidus.

        phi = 0 for S <= S_sol, phi = 1 for S >= S_liq, linear between.
        """
        S_sol = self.solidus_entropy(P)
        S_liq = self.liquidus_entropy(P)
        dS = jnp.maximum(S_liq - S_sol, 1e-10)
        gphi = (S - S_sol) / dS
        phi = _melt_fraction_of(gphi, (gphi > 0.0) & (gphi < 1.0))
        return jnp.where(jnp.isfinite(S), phi, jnp.nan)

    # ------------------------------------------------------------------
    # Internal lookup helpers
    # ------------------------------------------------------------------

    def _get_tables(self, prop_name: str) -> tuple[_Table2D, _Table2D]:
        """Return (solid_table, melt_table) for a property name."""
        solid = getattr(self, f'_{prop_name}_solid')
        melt = getattr(self, f'_{prop_name}_melt')
        return solid, melt

    def _lookup_phase_weighted(
        self,
        prop_name: str | tuple[str, ...],
        P: jax.Array,
        S: jax.Array,
        per_phase=None,
        melt_weight=None,
    ) -> jax.Array:
        """Look up a property with phase weighting, matching numpy EntropyEOS.

        Mirrors ``aragog.eos.entropy.EntropyEOS._lookup_phase_weighted``:

        - Mushy zone (0 < phi < 1): evaluate the solid table at the
          solidus entropy S_sol(P) and the melt table at the liquidus
          entropy S_liq(P) (Lever Rule / phase-boundary end-members),
          then blend by phi.
        - Pure phase (phi = 0 or phi = 1): evaluate the active table at
          the actual S (clamped by the table itself).

        Evaluating both tables at the actual (P, S) inside the mushy
        band would produce values that are not on either phase
        boundary, diverging from the numpy EntropyEOS reference.
        With ``per_phase``, ``prop_name`` is a tuple of table names and
        each phase's value is ``per_phase`` of those tables at that
        phase's entropy, taken before the blend. ``melt_weight`` replaces phi as
        the melt weight of the blend; it is 0 and 1 where phi is.
        """
        phi = self.melt_fraction(P, S)

        S_sol = self.solidus_entropy(P)
        S_liq = self.liquidus_entropy(P)

        mushy = (phi > 0) & (phi < 1)
        S_for_solid = jnp.where(mushy, S_sol, S)
        S_for_melt = jnp.where(mushy, S_liq, S)

        names = (prop_name,) if per_phase is None else prop_name
        tables = [self._get_tables(name) for name in names]
        combine = per_phase or (lambda value: value)
        val_solid = combine(*(solid(P, S_for_solid) for solid, _ in tables))
        val_melt = combine(*(melt(P, S_for_melt) for _, melt in tables))

        w = phi if melt_weight is None else melt_weight
        result = jnp.where(w > 0, w * val_melt, 0.0) + jnp.where(
            w < 1, (1.0 - w) * val_solid, 0.0
        )
        # A non-finite S (NaN or +-inf) would otherwise be masked to a
        # finite value by phi's clip and the tables' own edge-clamping;
        # propagate it as NaN instead of letting it pass as a valid result.
        return jnp.where(jnp.isfinite(S), result, jnp.nan)

    def _lookup_at_phase_boundary(
        self,
        prop_name: str,
        P: jax.Array,
        phase: str,
    ) -> jax.Array:
        """Look up a property at the solidus or liquidus for the given phase.

        Evaluates the solid table at S_solidus(P) or the melt table at
        S_liquidus(P), matching SPIDER's end-member approach.
        """
        solid_table, melt_table = self._get_tables(prop_name)
        if phase == 'solid':
            table = solid_table
            S_boundary = self.solidus_entropy(P)
        else:
            table = melt_table
            S_boundary = self.liquidus_entropy(P)
        return table(P, S_boundary)

    # ------------------------------------------------------------------
    # Public property lookups
    # ------------------------------------------------------------------

    def temperature(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Temperature T(P, S) [K]."""
        return self._lookup_phase_weighted('temperature', P, S)

    def entropy_at_temperature(self, P: jax.Array, T: jax.Array) -> jax.Array:
        """Entropy [J/kg/K] at scalar pressure ``P`` where ``temperature(P, S) = T``.

        A fixed 60-step bisection over the tables' entropy range (its edge where ``T`` lies
        beyond the range), plus a term that is zero in value and carries the implicit
        derivatives ``dS/dT = 1 / (dT/dS)`` and ``dS/dP = -(dT/dP) / (dT/dS)``, which are zero
        where ``dT/dS`` is below ``1e-12 |T|``; NaN for a NaN ``P`` or ``T``.
        """
        solid, melt = self._get_tables('temperature')
        span = (jnp.minimum(solid.S_min, melt.S_min), jnp.maximum(solid.S_max, melt.S_max))
        t_fixed = jax.lax.stop_gradient(T)
        p_fixed = jax.lax.stop_gradient(P)

        def body(_, bracket):
            lo, hi = bracket
            mid = 0.5 * (lo + hi)
            below = self.temperature(p_fixed, mid) < t_fixed
            return jnp.where(below, mid, lo), jnp.where(below, hi, mid)

        lo, hi = jax.lax.fori_loop(0, 60, body, (jnp.asarray(span[0]), jnp.asarray(span[1])))
        s_root = jax.lax.stop_gradient(0.5 * (lo + hi))
        slope = jax.lax.stop_gradient(jax.grad(self.temperature, argnums=1)(p_fixed, s_root))
        # inside a flat band of the tables the slope is rounding, below 1e-16 |T|
        slope = jnp.where(slope > 1e-12 * jnp.abs(t_fixed), slope, jnp.inf)
        inside = (self.temperature(p_fixed, span[0]) < t_fixed) & (
            t_fixed < self.temperature(p_fixed, span[1])
        )
        zero = (T - t_fixed) - (self.temperature(P, s_root) - self.temperature(p_fixed, s_root))
        s = jnp.where(inside, s_root + zero / slope, s_root)
        return jnp.where(jnp.isnan(P + T), jnp.nan, s)

    def density(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Density rho(P, S) [kg/m^3], matching numpy EntropyEOS.density.

        - Mushy zone (0 < phi < 1): harmonic mean of end-member
          densities evaluated at phase-boundary entropies (Lever Rule,
          SPIDER ``eos_composite.c:236-237``).
        - Pure phase (phi = 0 or phi = 1): evaluate the active single-
          phase table at the actual S (clamped by the table itself).
          SPIDER ``combine_matprop(smth=0, mixed, single)`` selects the
          single-phase branch in this regime. Using the harmonic-mean
          form unconditionally biases the fully-molten density
          relative to the numpy EntropyEOS.
        """
        phi = self.melt_fraction(P, S)
        mushy = (phi > 0) & (phi < 1)

        solid_table, melt_table = self._get_tables('density')

        # Mushy zone: harmonic mean at phase boundaries
        rho_sol_boundary = self._lookup_at_phase_boundary('density', P, 'solid')
        rho_liq_boundary = self._lookup_at_phase_boundary('density', P, 'melt')
        inv_rho_mushy = phi / jnp.maximum(rho_liq_boundary, 1.0) + (1.0 - phi) / jnp.maximum(
            rho_sol_boundary, 1.0
        )
        rho_mushy = 1.0 / jnp.maximum(inv_rho_mushy, 1e-30)

        # Single-phase: evaluate at actual S (clamped by the table). Pick
        # the melt table for phi >= 0.5, solid otherwise (matches numpy).
        # NOTE: this 0.5 is a binary table-selector for the non-mushy
        # fallback only — outside the mushy band phi is essentially 0 or
        # 1 by construction. It is NOT the rheological critical melt
        # fraction (RCMF). The RCMF lives in
        # ``EntropyPhaseEvaluator._phi_rheo`` / ``PhaseParams.phi_rheo``
        # and drives the viscosity tanh blend separately.
        rho_solid_single = solid_table(P, S)
        rho_melt_single = melt_table(P, S)
        rho_single = jnp.where(phi >= 0.5, rho_melt_single, rho_solid_single)

        # A non-finite S is otherwise masked to a finite value by the
        # table's edge-clamping; propagate it as NaN instead.
        return jnp.where(jnp.isfinite(S), jnp.where(mushy, rho_mushy, rho_single), jnp.nan)

    def heat_capacity(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Specific heat capacity Cp(P, S) [J/kg/K]."""
        return self._lookup_phase_weighted('heat_capacity', P, S)

    def dTdPs(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Adiabatic temperature gradient dT/dP|_S (P, S) [K/Pa]."""
        return self._lookup_phase_weighted('dTdPs', P, S)

    def latent_heat(self, P: jax.Array) -> jax.Array:
        """Latent heat L(P) = T_fus x (S_liq - S_sol) [J/kg]."""
        S_sol = self.solidus_entropy(P)
        S_liq = self.liquidus_entropy(P)
        T_sol = self._lookup_at_phase_boundary('temperature', P, 'solid')
        T_liq = self._lookup_at_phase_boundary('temperature', P, 'melt')
        T_fus = 0.5 * (T_sol + T_liq)
        return T_fus * jnp.maximum(S_liq - S_sol, 1.0)

    def material_expansivity(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Thermal expansivity [1/K] of the phases, without the phase-change term.

        The volume-weighted blend ``rho sum_i x_i alpha_i / rho_i`` of each phase's
        ``rho cp |dT/dP|_S / T`` at its own entropy, with ``x_i`` the Lever-rule mass fractions
        and ``rho`` the harmonic mixture density of ``density``.
        """
        phi = self.melt_fraction(P, S)
        melt = phi / self._lookup_at_phase_boundary('density', P, 'melt')
        volume = melt / (
            melt + (1.0 - phi) / self._lookup_at_phase_boundary('density', P, 'solid')
        )
        return self._lookup_phase_weighted(
            ('density', 'heat_capacity', 'dTdPs', 'temperature'),
            P,
            S,
            per_phase=lambda rho, cp, dTdPs, T: rho * cp * jnp.abs(dTdPs) / jnp.maximum(T, 1.0),
            melt_weight=volume,
        )

    def thermal_expansivity(self, P: jax.Array, S: jax.Array) -> jax.Array:
        """Thermal expansivity alpha(P, S) [1/K].

        Derived: alpha = rho * Cp * |dTdPs| / T.
        """
        T = self.temperature(P, S)
        rho = self.density(P, S)
        Cp = self.heat_capacity(P, S)
        dTdPs_val = self.dTdPs(P, S)
        return rho * Cp * jnp.abs(dTdPs_val) / jnp.maximum(T, 1.0)

    # ------------------------------------------------------------------
    # SPIDER-parity combined evaluation
    # ------------------------------------------------------------------

    def compute_phase_state(
        self,
        P: jax.Array,
        S: jax.Array,
        k_solid: float,
        k_liquid: float,
        matprop_smooth_width: float = 0.0,
        mush_buoyancy: str = MUSH_BUOYANCY_DEFAULT,
    ) -> PhaseState:
        """Single-pass SPIDER-parity phase evaluation (cp_blend='latent').

        Bit-for-bit mirror of numpy ``EntropyPhaseEvaluator._update_eos``
        with ``cp_blend='latent'``. All properties share the same
        intermediates, and each is the smth-blend
        ``smth * mixed + (1 - smth) * single`` matching SPIDER
        ``combine_matprop`` (eos_composite.c:278-285).

        Parameters
        ----------
        P, S : jax.Array
            Pressure [Pa] and entropy [J/kg/K], same shape.
        k_solid, k_liquid : float
            Single-phase thermal conductivities [W/m/K].
        matprop_smooth_width : float, default 0.0
            SPIDER's ``-matprop_smooth_width``. ``0.0`` reproduces the
            sharp ``smth=1`` inside [0,1] convention; ``0.01`` is the
            production setting.
        mush_buoyancy : str
            ``'mean'`` uses the mean melting temperature. ``'local'`` takes the fractional
            volume derivative for flow and the adiabat before the phase blend.

        Returns
        -------
        PhaseState
            All blended properties and shared intermediates.
        """
        check_mush_buoyancy(mush_buoyancy)
        # ── Step 1: phase boundaries (computed ONCE) ────────────────
        S_sol = self.solidus_entropy(P)
        S_liq = self.liquidus_entropy(P)
        dS_phase = jnp.maximum(S_liq - S_sol, MIN_MUSH_DS)
        gphi = (S - S_sol) / dS_phase

        # smth: SPIDER util.c:get_smoothing; the width is static, so tracing takes the branch.
        # in_band: where the slope is that of the mixture; zero width has weight 1 on both bounds.
        if matprop_smooth_width > 0:
            in_band = (gphi > 0.0) & (gphi < 1.0)
            smth = jnp.where(
                gphi > 0.5,
                1.0 - _tanh_weight_jax(gphi, 1.0, matprop_smooth_width),
                _tanh_weight_jax(gphi, 0.0, matprop_smooth_width),
            )
            sech2 = (
                1.0
                - jnp.tanh(jnp.where(gphi > 0.5, gphi - 1.0, gphi) / matprop_smooth_width) ** 2
            )
            dsmth_dg = jnp.where(gphi > 0.5, -0.5, 0.5) * sech2 / matprop_smooth_width
        else:
            in_band = (gphi >= 0.0) & (gphi <= 1.0)
            smth = jnp.where(in_band, 1.0, 0.0)
            dsmth_dg = jnp.zeros_like(gphi)
        phi_arr = _melt_fraction_of(gphi, in_band)

        # ── Step 2: phase-boundary table evaluations (ONCE each) ────
        T_sol = self._lookup_at_phase_boundary('temperature', P, 'solid')
        T_liq = self._lookup_at_phase_boundary('temperature', P, 'melt')
        rho_sol = self._lookup_at_phase_boundary('density', P, 'solid')
        rho_liq = self._lookup_at_phase_boundary('density', P, 'melt')

        # ── Step 3: intermediate two-phase ('mixed') properties ─────
        dT_phase = jnp.maximum(T_liq - T_sol, MIN_MUSH_DT)
        T_avg = T_sol + 0.5 * dT_phase

        # T: linear blend
        T_mixed = phi_arr * T_liq + (1.0 - phi_arr) * T_sol

        # rho: harmonic mean
        inv_rho_mixed = phi_arr / jnp.maximum(rho_liq, MIN_MUSH_DENSITY) + (
            1.0 - phi_arr
        ) / jnp.maximum(rho_sol, MIN_MUSH_DENSITY)
        rho_mixed = 1.0 / jnp.maximum(inv_rho_mixed, 1e-30)

        # alpha and Cp: latent-heat-augmented (SPIDER eos_composite.c:227-246).
        # The 100 J/kg/K floor on Cp_mixed is a defensive guard against
        # division-by-near-zero when the latent budget collapses
        # (dT_phase very large, or S_liq -> S_sol, or T_avg small near
        # the eutectic). MgSiO3 production runs are always well above
        # this floor; a triggering EOS is the signal that the upstream
        # property tables need clipping, not Aragog's runtime.
        alpha_mixed = (rho_sol - rho_liq) / dT_phase / jnp.maximum(rho_mixed, MIN_MUSH_DENSITY)
        Cp_mixed = jnp.maximum((S_liq - S_sol) / dT_phase * T_avg, MIN_MUSH_CP)

        cp_flow = Cp_mixed
        if mush_buoyancy == 'local':
            alpha_mixed, cp_flow = local_buoyancy(
                alpha_mixed,
                T_mixed,
                rho_mixed,
                rho_sol,
                rho_liq,
                S_liq - S_sol,
                T_liq - T_sol,
                weight=smth,
                xp=jnp,
            )

        # dTdPs: analytical from intermediates
        dTdPs_mixed = (
            alpha_mixed
            * T_mixed
            / (jnp.maximum(rho_mixed, MIN_MUSH_DENSITY) * jnp.maximum(cp_flow, MIN_MUSH_CP))
        )

        # cond: linear blend
        cond_mixed = phi_arr * k_liquid + (1.0 - phi_arr) * k_solid

        # ── Step 4: single-phase table evaluations (SPIDER 269-276) ──
        # Evaluate at S_sol/S_liq when mushy, at actual S otherwise.
        mushy = (phi_arr > 0) & (phi_arr < 1)
        S_for_solid = jnp.where(mushy, S_sol, S)
        S_for_melt = jnp.where(mushy, S_liq, S)

        # The ``gphi > 0.5`` switches below pick which pure-phase table to
        # evaluate when the cell is *outside* the mushy mask. This 0.5 is
        # a binary discriminator (gphi outside [0,1] is by definition
        # super-liquidus or sub-solidus), not the rheological critical
        # melt fraction; see ``PhaseParams.phi_rheo`` for the RCMF.
        def _table_lookup_blend(prop_name: str) -> jax.Array:
            solid_tbl, melt_tbl = self._get_tables(prop_name)
            v_sol = solid_tbl(P, S_for_solid)
            v_mel = melt_tbl(P, S_for_melt)
            return jnp.where(gphi > 0.5, v_mel, v_sol)

        T_single = _table_lookup_blend('temperature')
        rho_single = _table_lookup_blend('density')
        Cp_single = _table_lookup_blend('heat_capacity')
        dTdPs_single = _table_lookup_blend('dTdPs')
        # alpha from the thermodynamic identity, as the NumPy evaluator; thermal_exp is not read
        alpha_single = dTdPs_single * rho_single * Cp_single / jnp.maximum(T_single, 1.0)
        cond_single = jnp.where(gphi > 0.5, k_liquid, k_solid)

        # ── Step 5: combine_matprop blend (SPIDER 278-285) ──────────
        def _blend(mixed, single):
            return smth * mixed + (1.0 - smth) * single

        temperature = _blend(T_mixed, T_single)
        # (dT/dS)_P of that blend, with the pure-phase slope T/Cp in the single-phase term
        temperature_slope = (
            smth * jnp.where(in_band, (T_liq - T_sol) / dS_phase, 0.0)
            + (1.0 - smth) * jnp.where(mushy, 0.0, T_single / Cp_single)
            + (T_mixed - T_single) * dsmth_dg / dS_phase
        )
        density = _blend(rho_mixed, rho_single)
        heat_capacity = _blend(Cp_mixed, Cp_single)
        flow_heat_capacity = (
            _blend(cp_flow, Cp_single) if mush_buoyancy == 'local' else heat_capacity
        )
        alpha_raw = _blend(alpha_mixed, alpha_single)
        dTdPs_val = _blend(dTdPs_mixed, dTdPs_single)
        thermal_conductivity = _blend(cond_mixed, cond_single)

        # Guard: clamp negative alpha (matches numpy line 309)
        eps_a = 1.0e-8
        thermal_expansivity = 0.5 * (
            alpha_raw + jnp.sqrt(alpha_raw * alpha_raw + eps_a * eps_a)
        )

        latent_heat = self.latent_heat(P)

        # A non-finite input entropy is otherwise masked to a finite value
        # by phi's clip and the tables' own edge-clamping. Propagate it as
        # NaN on every S-derived output instead. latent_heat takes only P,
        # so it stays finite.
        finite_S = jnp.isfinite(S)
        return PhaseState(
            temperature=jnp.where(finite_S, temperature, jnp.nan),
            density=jnp.where(finite_S, density, jnp.nan),
            heat_capacity=jnp.where(finite_S, heat_capacity, jnp.nan),
            flow_heat_capacity=jnp.where(finite_S, flow_heat_capacity, jnp.nan),
            thermal_expansivity=jnp.where(finite_S, thermal_expansivity, jnp.nan),
            dTdPs=jnp.where(finite_S, dTdPs_val, jnp.nan),
            thermal_conductivity=jnp.where(finite_S, thermal_conductivity, jnp.nan),
            melt_fraction=jnp.where(finite_S, phi_arr, jnp.nan),
            gphi=jnp.where(finite_S, gphi, jnp.nan),
            smth=jnp.where(finite_S, smth, jnp.nan),
            latent_heat=latent_heat,
            solidus_temperature=T_sol,
            temperature_slope=jnp.where(finite_S, temperature_slope, jnp.nan),
        )
