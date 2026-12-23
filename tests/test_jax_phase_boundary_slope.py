"""Entropy derivative of the JAX EOS and of the core-module rate at the solidus and the liquidus.

A property has a kink at a phase boundary: its slope jumps from that of the two-phase mixture to
that of the pure phase. The value there is the pure-phase one, so the JAX derivative must be the
one-sided derivative of the pure phase.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')

from aragog.eos.entropy_phase import EntropyPhaseEvaluator  # noqa: E402
from tests.conftest import (  # noqa: E402
    EOS_DIR,
    assert_figure_legend_below,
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


PRESSURES = (3.0e9, 8.0e9, 1.4e11)  # [Pa]; at 3 GPa no pure-phase slope is 0
EDGES = {'solidus': 0.0, 'liquidus': 1.0}  # melt fraction on the boundary


def _table_cell(eos, name, side, P, S):
    """Value and entropy slope at (P, S) of the bilinear interpolant, from the raw table nodes.

    Beyond the entropy range the evaluators hold the edge value, so the slope is 0 there.
    """
    table = eos._tables[f'{name}_{side}']
    Pg, Sg, V = (np.asarray(table[k], dtype=float) for k in ('P', 'S', 'values'))
    i, j = (
        int(np.clip(np.searchsorted(grid, x, side='right') - 1, 0, grid.size - 2))
        for grid, x in ((Pg, P), (Sg, S))
    )
    u = (P - Pg[i]) / (Pg[i + 1] - Pg[i])
    low, high = (1 - u) * V[i, j : j + 2] + u * V[i + 1, j : j + 2]
    slope = (high - low) / (Sg[j + 1] - Sg[j])
    value = low + slope * (np.clip(S, Sg[0], Sg[-1]) - Sg[j])
    return float(value), float(slope if Sg[0] < S < Sg[-1] else 0.0)


def _boundary(eos, edge, P):
    """Entropy of the boundary, width of the melting interval [J/kg/K] and the pure phase."""
    S_sol, S_liq = (
        float(np.ravel(f(np.atleast_1d(P)))[0])
        for f in (eos.solidus_entropy, eos.liquidus_entropy)
    )
    return (
        (S_sol, S_liq - S_sol, 'solid') if edge == 'solidus' else (S_liq, S_liq - S_sol, 'melt')
    )


def _mixture_slope(eos, name, edge, P):
    """d/dS of the two-phase value at the boundary: the lever rule, harmonic for the density."""
    (S_sol, D, _), (S_liq, _, _) = (_boundary(eos, e, P) for e in ('solidus', 'liquidus'))
    solid, melt = (
        _table_cell(eos, name, 'solid', P, S_sol)[0],
        _table_cell(eos, name, 'melt', P, S_liq)[0],
    )
    if name == 'density':
        return -((solid if edge == 'solidus' else melt) ** 2) * (1 / melt - 1 / solid) / D
    return (melt - solid) / D


def _curve(x, y, fmt, color, label, **kwargs):
    """One curve of a panel: the offset from the boundary as a fraction of the melting interval,
    times 1000, against the slope."""
    return 1e3 * np.asarray(x), y, fmt, dict(color=color, label=label, **kwargs)


def _save_figure(validation_plot, panels, name):
    """Slope against the offset, one panel per boundary: ``panels`` maps the title to its curves."""

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, len(panels), figsize=(7.2, 3.6), layout='constrained')
        for ax, (title, curves) in zip(axes, panels.items()):
            for x, y, fmt, kwargs in curves:
                ax.plot(x, y, fmt, **kwargs)
            ax.set(title=title, xlabel=r'$1000\,(S - S_b)/\Delta S$')
            ax.margins(y=0.12)
            ax.locator_params(nbins=4)
            low, high = ax.get_ylim()
            ax.set_yticks([t for t in ax.get_yticks() if low <= t <= high])
        axes[0].set_ylabel(r'$(\partial T/\partial S)_P$ [K$^2$ kg J$^{-1}$]')
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc='outside lower center',
            ncol=4,
            fontsize='small',
        )
        return fig

    validation_plot(figure, name)
    assert_figure_legend_below(figure())


def _jax_slope(eos_jax, name, P, S):
    """``jax.grad`` in S of the lookup ``name`` at the entropies ``S``."""
    lookup = getattr(eos_jax, name)
    return np.asarray(jax.vmap(jax.grad(lambda s: jnp.squeeze(lookup(P, s))))(jnp.asarray(S)))


def _lookup_curves(eos, eos_jax, edge, P):
    """The table and mixture slopes of T and the JAX derivative within 0.5 % of a boundary."""
    S, D, side = _boundary(eos, edge, P)
    pure = np.linspace(0.0, -5e-3 if side == 'solid' else 5e-3, 6)
    table = [_table_cell(eos, 'temperature', side, P, S + g * D)[1] for g in pure]
    mixture = np.full(pure.size, _mixture_slope(eos, 'temperature', edge, P))
    x = np.concatenate([pure, -pure[1:]])
    return (
        _curve(-pure, mixture, '--', 'C0', 'mixture side', lw=2),
        _curve(pure, table, '-', 'C1', 'pure-phase table', lw=2),
        _curve(
            x, _jax_slope(eos_jax, 'temperature', P, S + x * D), 'o', 'C3', 'JAX', mfc='none'
        ),
    )


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_jax_lookup_slopes_on_a_phase_boundary_are_those_of_the_raw_table(validation_plot):
    """Exactly on the solidus and the liquidus, at 3, 8 and 140 GPa, ``jax.grad`` in S of the
    temperature, density, heat capacity and (dT/dP)_S lookups is the slope of the bilinear cell of
    the pure-phase table, computed in NumPy from the raw nodes, to 1e-9 of the larger side. The
    mixture side and the mean of both sides miss it by more than 0.1 %."""
    eos, eos_jax = entropy_eos_copy(EOS_DIR), entropy_eos_jax()
    for edge, P, name in itertools.product(EDGES, PRESSURES, LOOKUPS[:4]):
        S, _, side = _boundary(eos, edge, P)
        assert float(np.squeeze(eos_jax.melt_fraction(jnp.asarray(P), S))) == EDGES[edge]
        pure = _table_cell(eos, name, side, P, S)[1]
        mixture = _mixture_slope(eos, name, edge, P)
        size = max(abs(pure), abs(mixture))
        case = f'{name} at the {edge}, {P:g} Pa'
        assert abs(_jax_slope(eos_jax, name, P, [S])[0] - pure) <= 1e-9 * size, case
        assert 0.5 * abs(mixture - pure) > 1e-3 * size, case
    panels = {
        f'{edge}, {P / 1e9:g} GPa': _lookup_curves(eos, eos_jax, edge, P)
        for edge, P in (('solidus', 3e9), ('liquidus', 8e9))
    }
    _save_figure(validation_plot, panels, 'jax_phase_boundary_slope')


def _blend_slopes(eos, P, S):
    """``temperature_slope`` and the melt fraction at the entropies ``S``, in NumPy and in JAX."""
    P, S = np.full(np.shape(S), P), np.asarray(S, dtype=float)
    ev = EntropyPhaseEvaluator(eos, 10.0, matprop_smooth_width=0.01)
    ev.set_pressure(P)
    ev.set_entropy(S)
    ev.update()
    state = entropy_eos_jax().compute_phase_state(P, S, 4.0, 2.0, 0.01)
    return (
        (ev.temperature_slope(), ev.melt_fraction()),
        (np.asarray(state.temperature_slope), np.asarray(state.melt_fraction)),
    )


def _blend_curves(eos, edge, P):
    """The slope of the blended T within 4 % of a boundary in both codes, and the table value."""
    S, D, side = _boundary(eos, edge, P)
    x = np.linspace(-0.04, 0.04, 41)
    (numpy_slope, _), (jax_slope, _) = _blend_slopes(eos, P, S + x * D)
    mush = x > 0 if side == 'solid' else x < 0
    T, cp = (_table_cell(eos, n, side, P, S)[0] for n in ('temperature', 'heat_capacity'))
    return (
        _curve(x[mush], numpy_slope[mush], '-', 'C0', 'mixture side', lw=2),
        _curve(x[~mush], numpy_slope[~mush], '-', 'C1', 'pure side', lw=2),
        _curve(x[::5], jax_slope[::5], 'o', 'C3', 'JAX', mfc='none', ms=4),
        _curve([0.0], [0.5 * T / cp], 'x', 'C2', 'raw table', ms=9, mew=2),
    )


@needs_eos
@pytest.mark.smoke
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_temperature_slope_on_a_phase_boundary_is_that_of_the_pure_phase_table(validation_plot):
    """The slope that converts the core rate to that of the CMB node: on a boundary the weight is 1/2
    (SPIDER util.c, get_smoothing), so it is ``T/(2 c_p)`` of the raw pure-phase table to 1e-9
    relative in both codes, the limit from the pure side. The mixture side and the sum of both
    sides miss it by more than 1 %."""
    eos = entropy_eos_copy(EOS_DIR)
    for edge, P in itertools.product(EDGES, PRESSURES):
        S, _, side = _boundary(eos, edge, P)
        T, cp = (_table_cell(eos, n, side, P, S)[0] for n in ('temperature', 'heat_capacity'))
        pure, mixture = 0.5 * T / cp, 0.5 * _mixture_slope(eos, 'temperature', edge, P)
        assert min(abs(mixture - pure), abs(mixture)) > 1e-2 * pure
        for slope, phi in _blend_slopes(eos, P, [S]):
            assert phi[0] == EDGES[edge]
            np.testing.assert_allclose(slope, pure, rtol=1e-9)
    panels = {f'{edge}, 8 GPa': _blend_curves(eos, edge, 8e9) for edge in EDGES}
    _save_figure(validation_plot, panels, 'phase_boundary_temperature_slope')
