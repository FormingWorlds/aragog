"""The CMB law by phase takes the melt weight of the two-stage viscosity blend.

``ra_crit_cmb = 'phase'`` blends ``ln Ra_crit = s ln 450 + (1 - s) ln Ra_crit,16`` with the
liquid weight ``s = 1 - w_solid`` of the bottom cell's own state at the CMB pressure, where
``w_solid`` is the solid weight of the log-viscosity blend: a tanh of scale
``rheological_transition_width`` at ``rheological_transition_melt_fraction``, combined with
the single-phase step through the ``matprop_smooth_width`` weight of the phase blend.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
pytest.importorskip('equinox')
jax.config.update('jax_enable_x64', True)

from aragog.core import RA_CRIT_PHASE, RA_CRIT_UPPER_LAYER, check_liquid_band  # noqa: E402
from tests.conftest import entropy_eos_copy, needs_eos  # noqa: E402

pytestmark = [pytest.mark.timeout(300)]

# Melt coordinate g = (S - S_sol)/(S_liq - S_sol) of the bottom cell: below the solidus, at
# it, across the transition, at the liquidus and above it.
G_POINTS = [-0.2, -0.02, 0.0, 0.2, 0.4, 0.6, 0.95, 1.0, 1.05, 1.2]


def _expected_weight(g, pm, threshold):
    """Liquid weight from the closed form of the two-stage blend (SPIDER get_smoothing)."""
    phi = min(max(g, 0.0), 1.0)
    smw = float(pm.matprop_smooth_width)
    if g > 0.5:
        smth = 1.0 - 0.5 * (1.0 + np.tanh((g - 1.0) / smw))
    else:
        smth = 0.5 * (1.0 + np.tanh(g / smw))
    w = 0.5 * (
        1.0
        + np.tanh(
            (phi - pm.rheological_transition_melt_fraction) / pm.rheological_transition_width
        )
    )
    return smth * w + (1.0 - smth) * (1.0 if phi > threshold else 0.0)


def _solver():
    from tests.test_jax_dsdt_core_module import _build_numpy_solver

    solver = _build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    solver._core_module_ra_crit_cmb = RA_CRIT_PHASE
    return solver


def _state(solver, g):
    """Extended state with the bottom cell at melt coordinate ``g`` at the CMB pressure and a
    core 600 K above it (the boundary-layer branch)."""
    eos, n = solver.entropy_eos, solver._n_stag
    P = float(solver._P_basic_flat[0])
    s_sol, s_liq = float(eos.solidus_entropy(P)), float(eos.liquidus_entropy(P))
    y = np.asarray(solver._S0, dtype=float).copy()
    y[0] = s_sol + g * (s_liq - s_sol)
    y[n + 1] = eos.temperature_scalar(P, y[0]) + 600.0
    return y


def _laws(solver, y):
    """CMB flux under 'phase', 450 and eq. 16 at the state ``y``."""
    n, out = solver._n_stag, {}
    for law in (RA_CRIT_UPPER_LAYER, None, RA_CRIT_PHASE):
        solver._core_module_ra_crit_cmb = law
        out[law] = solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])
    solver._core_module_ra_crit_cmb = RA_CRIT_PHASE
    return out


def _threshold(solver):
    return float(solver.parameters.phase_solid.rheology.visc_single_threshold)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('g', G_POINTS)
def test_the_numpy_cmb_weight_is_the_melt_weight_of_the_viscosity_blend(g):
    """The phase flux is ``F_450^s F_16^(1-s)`` with ``s`` the closed form of the two-stage
    viscosity melt weight, and ``s`` equals ``1 - visc_solid_weight`` of the bottom cell."""
    solver = _solver()
    pm = solver.parameters.phase_mixed
    s = _expected_weight(g, pm, _threshold(solver))
    f = _laws(solver, _state(solver, g))  # the 'phase' flux runs last, so _bl_phase holds it
    assert f[None] != pytest.approx(f[RA_CRIT_UPPER_LAYER], rel=1e-3)
    assert f[RA_CRIT_PHASE] == pytest.approx(
        f[RA_CRIT_UPPER_LAYER] ** s * f[None] ** (1.0 - s), rel=1e-12
    )
    assert 1.0 - float(solver._bl_phase.visc_solid_weight()[0]) == pytest.approx(s, abs=1e-14)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize(('g', 'law'), [(-0.2, None), (1.2, RA_CRIT_UPPER_LAYER)])
def test_a_solid_or_a_molten_bottom_cell_takes_the_pure_law(g, law):
    """Below the solidus the flux is the eq. 16 flux and above the liquidus the 450 flux."""
    solver = _solver()
    f = _laws(solver, _state(solver, g))
    assert f[RA_CRIT_PHASE] == pytest.approx(f[law], rel=1e-12)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('g', G_POINTS)
def test_the_jax_rhs_takes_the_same_weight(g):
    """The JAX CMB flux under 'phase' is ``F_450^s F_16^(1-s)`` with the same ``s``."""
    from aragog.jax.solver import _dSdt_core_module_parts
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    solver = _solver()
    s = _expected_weight(g, solver.parameters.phase_mixed, _threshold(solver))
    y = _state(solver, g)
    f = _laws(solver, y)
    solver._core_module_ra_crit_cmb = None
    args = _build_jax_pieces(solver)[:8] + (float('nan'), float('nan'), 1.0)
    solver._core_module_ra_crit_cmb = RA_CRIT_PHASE
    f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
    assert f_jax == pytest.approx(f[RA_CRIT_UPPER_LAYER] ** s * f[None] ** (1.0 - s), rel=1e-10)


@pytest.mark.unit
@pytest.mark.parametrize(('loc', 'wid'), [(0.1, 0.2), (0.9, 0.2), (0.15, 0.2), (0.4, 0.45)])
def test_a_band_of_one_width_each_side_that_leaves_zero_to_one_is_refused(loc, wid):
    """The band check spans ``loc -+ width``, where the tanh of the viscosity blend is 0.12
    and 0.88."""
    with pytest.raises(ValueError, match='centre -\\+ width'):
        check_liquid_band(loc, wid)


@pytest.mark.unit
@pytest.mark.parametrize(('loc', 'wid'), [(0.2, 0.2), (0.8, 0.2), (0.4, 0.2), (0.5, 0.5)])
def test_a_band_of_one_width_each_side_inside_zero_to_one_is_accepted(loc, wid):
    check_liquid_band(loc, wid)


@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@needs_eos
def test_the_cmb_law_follows_the_viscosity_melt_weight_across_the_mush(validation_plot):
    """The weight that the solver's CMB flux implies, ``ln(F/F_16) / ln(F_450/F_16)``, equals the
    melt weight of the two-stage viscosity blend from 0.1 below the solidus to 0.1 above the
    liquidus, to 1e-9 absolute, and rises from 0 to 1."""
    from tests.conftest import assert_legend_clear, opaque_legend

    solver = _solver()
    pm, t = solver.parameters.phase_mixed, _threshold(solver)
    grid = np.linspace(-0.1, 1.1, 25)
    implied, expected = [], []
    for g in grid:
        f = _laws(solver, _state(solver, g))
        implied.append(
            np.log(f[RA_CRIT_PHASE] / f[None]) / np.log(f[RA_CRIT_UPPER_LAYER] / f[None])
        )
        expected.append(_expected_weight(g, pm, t))
    implied, expected = np.array(implied), np.array(expected)
    miss = np.abs(implied - expected).max()
    assert miss < 1e-9
    assert implied[0] < 1e-6 and implied[-1] > 1.0 - 1e-6
    assert np.all(np.diff(expected) >= 0.0)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        line = np.linspace(-0.1, 1.1, 61)
        weight = [_expected_weight(g, pm, t) for g in line]
        ax.plot(line, weight, lw=3, alpha=0.4, color='C0', label='viscosity')
        ax.plot(grid, implied, '.', ms=5, color='C1', label='CMB law')
        for edge in (0.0, 1.0):
            ax.axvline(edge, ls=':', lw=1, color='C7')
        ax.set(
            xlabel='Melt coordinate of the bottom cell',
            ylabel='Melt weight',
        )
        size = ax.xaxis.label.get_fontsize()
        ax.yaxis.label.set_fontsize(size)
        ax.tick_params(labelsize=size)
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=size)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_cmb_law_by_phase')
