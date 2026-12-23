"""Entropy derivative of the JAX EOS and of the core-module rate at the solidus and the liquidus.

A property has a kink at a phase boundary: its slope jumps from that of the two-phase mixture to
that of the pure phase. The value there is the pure-phase one, so the JAX derivative must be the
one-sided derivative of the pure phase.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')

from aragog.eos.entropy_phase import EntropyPhaseEvaluator  # noqa: E402
from tests.conftest import (  # noqa: E402
    EOS_DIR,
    entropy_eos_copy,
    entropy_eos_jax,
    needs_eos,
)

LOOKUPS = ('temperature', 'density', 'heat_capacity', 'dTdPs', 'material_expansivity')
STATE = ('temperature', 'density', 'heat_capacity', 'dTdPs', 'thermal_expansivity')
STATE += ('thermal_conductivity', 'melt_fraction', 'smth')


def _sides(f, S, h):
    """Left and right difference of ``f`` at ``S`` with the step ``h``."""
    return (f(S) - f(S - h)) / h, (f(S + h) - f(S)) / h


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.parametrize('pressure', [8.0e9, 1.4e11])
@pytest.mark.parametrize('edge', ['solidus', 'liquidus'])
def test_property_slopes_at_a_phase_boundary_are_those_of_the_pure_phase(edge, pressure):
    """d/dS of each lookup and of each blended property (width 0.01) equals its difference on the
    pure side to 1e-3 of the larger side. The mixture side differs from it by more than 10 times
    that for the temperature, so the average of both sides fails too."""
    eos, P = entropy_eos_jax(), jnp.asarray(pressure)
    S_sol, S_liq = (
        float(np.squeeze(f(P))) for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    S, h = (S_sol if edge == 'solidus' else S_liq), 1e-6 * (S_liq - S_sol)

    def values(s):
        state = eos.compute_phase_state(P, s, 4.0, 2.0, 0.01)
        out = [getattr(eos, name)(P, s) for name in LOOKUPS]
        return jnp.ravel(jnp.stack([*out, *(getattr(state, name) for name in STATE)]))

    left, right = (np.asarray(side) for side in _sides(jax.jit(values), S, h))
    pure, mixed = (left, right) if edge == 'solidus' else (right, left)
    size = np.maximum(np.abs(left), np.abs(right))
    assert np.all(np.abs(pure - mixed)[[0, len(LOOKUPS)]] > 1e-2 * size[[0, len(LOOKUPS)]])
    error = np.abs(np.asarray(jax.jacfwd(values)(S)) - pure)
    names = [*LOOKUPS, *(f'{name} of the phase state' for name in STATE)]
    wrong = [n for n, e, s in zip(names, error, size) if e > 1e-3 * s]
    assert not wrong


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.parametrize('edge', ['solidus', 'liquidus'])
def test_core_module_rate_slope_at_a_phase_boundary_is_that_of_the_pure_phase(edge):
    """With the bottom cell on a phase boundary at the CMB pressure, the derivative of the core
    cooling rate and of the cell's entropy rate in the cell entropy is that of the pure side."""
    from aragog.jax.solver import dSdt_core_module
    from tests.test_cmb_law_by_phase import _bottom_state, _phase_args, _phase_solver

    solver = _phase_solver()
    args = _phase_args(solver)[:10] + (0.0,)  # the eq. 16 law, without the law by phase
    eos, P, n = args[0], args[2].P_basic[0], solver._n_stag
    S_sol, S_liq = (
        float(np.squeeze(f(P))) for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    S, h = (S_sol if edge == 'solidus' else S_liq), 1e-6 * (S_liq - S_sol)
    y = jnp.asarray(_bottom_state(solver, 0.0 if edge == 'solidus' else 1.0))

    def rates(s):
        return dSdt_core_module(0.0, y.at[0].set(s), args)[jnp.asarray([0, n + 1])]

    left, right = (np.asarray(side) for side in _sides(jax.jit(rates), S, h))
    pure, mixed = (left, right) if edge == 'solidus' else (right, left)
    assert abs(pure[1] - mixed[1]) > 0.5 * max(abs(pure[1]), abs(mixed[1]))
    np.testing.assert_allclose(np.asarray(jax.jacfwd(rates)(S)), pure, rtol=1e-3)


def _table_cell(eos, name, side, P, S):
    """Value and entropy slope of the bilinear interpolant at (P, S), from the raw table nodes.

    At a node or beyond the last one the slope is that of the cell on the pure side; the tables
    have constant values beyond their range, so the slope is 0 there.
    """
    table = eos._tables[f'{name}_{side}']
    Pg, Sg, V = (np.asarray(table[k], dtype=float) for k in ('P', 'S', 'values'))
    i = int(np.clip(np.searchsorted(Pg, P, side='right') - 1, 0, Pg.size - 2))
    j = int(np.searchsorted(Sg, S, side='left' if side == 'solid' else 'right')) - 1
    u = (P - Pg[i]) / (Pg[i + 1] - Pg[i])
    if not 0 <= j < Sg.size - 1:
        return float((1 - u) * V[i, -1 if j > 0 else 0] + u * V[i + 1, -1 if j > 0 else 0]), 0.0
    row = (1 - u) * V[i, j : j + 2] + u * V[i + 1, j : j + 2]
    slope = (row[1] - row[0]) / (Sg[j + 1] - Sg[j])
    return float(row[0] + slope * (S - Sg[j])), float(slope)


def _temperature_slopes(P, S, width=0.01):
    """``temperature_slope`` and the melt fraction at the entropies ``S`` in NumPy and JAX."""
    ev = EntropyPhaseEvaluator(entropy_eos_copy(EOS_DIR), 10.0, matprop_smooth_width=width)
    ev.set_pressure(np.full(np.shape(S), P))
    ev.set_entropy(np.asarray(S, dtype=float))
    ev.update()
    state = entropy_eos_jax().compute_phase_state(
        jnp.full(np.shape(S), P), jnp.asarray(S), 4.0, 2.0, width
    )
    return (
        (np.asarray(ev.temperature_slope()), np.asarray(ev.melt_fraction())),
        (np.asarray(state.temperature_slope), np.asarray(state.melt_fraction)),
    )


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('pressure', [8.0e9, 1.4e11])
@pytest.mark.parametrize('edge', ['solidus', 'liquidus'])
def test_temperature_slope_on_a_phase_boundary_is_that_of_the_pure_phase_table(edge, pressure):
    """The value that divides the core cooling rate: exactly on a boundary the blend weight is 1/2
    (SPIDER util.c, get_smoothing), so the slope is ``T/(2 c_p)`` of the raw pure-phase table to
    1e-9 relative in both codes, the limit from the pure side. The mixture side and the sum of
    both sides miss it by more than 1 %."""
    eos, side = entropy_eos_copy(EOS_DIR), 'solid' if edge == 'solidus' else 'melt'
    S_sol, S_liq = (
        float(np.ravel(f(np.atleast_1d(pressure)))[0])
        for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    S = S_sol if edge == 'solidus' else S_liq
    T, cp = (
        _table_cell(eos, n, side, pressure, S)[0] for n in ('temperature', 'heat_capacity')
    )
    T_sol, T_liq = (
        _table_cell(eos, 'temperature', *at)[0]
        for at in (('solid', pressure, S_sol), ('melt', pressure, S_liq))
    )
    pure, mixture = 0.5 * T / cp, 0.5 * (T_liq - T_sol) / (S_liq - S_sol)
    assert min(abs(mixture - pure), abs(mixture)) > 1e-2 * pure
    for slope, phi in _temperature_slopes(pressure, np.array([S])):
        assert phi[0] == (0.0 if edge == 'solidus' else 1.0)
        np.testing.assert_allclose(slope, pure, rtol=1e-9)
