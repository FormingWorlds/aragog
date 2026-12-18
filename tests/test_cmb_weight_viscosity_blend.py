"""The CMB law by phase takes the melt weight of the two-stage viscosity blend.

``ra_crit_cmb = 'phase'`` blends ``ln Ra_crit = s ln 450 + (1 - s) ln Ra_crit,16`` with the
liquid weight ``s = 1 - w_solid`` of the bottom cell's own state at the CMB pressure, where
``w_solid`` is the solid weight of the log-viscosity blend: a tanh of scale
``rheological_transition_width`` at ``rheological_transition_melt_fraction``, combined with
the single-phase step through the ``matprop_smooth_width`` weight of the phase blend.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
pytest.importorskip('equinox')
jax.config.update('jax_enable_x64', True)

from aragog.core import RA_CRIT_PHASE, RA_CRIT_UPPER_LAYER  # noqa: E402
from tests.conftest import entropy_eos_copy, needs_eos  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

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


def _solver(rheology=None, **phase_mixed):
    """The driven core_module solver set up under 'phase', rebuilt with a solid rheology or
    other ``phase_mixed`` fields when given, so setup runs the checks of the law."""
    from dataclasses import replace

    from aragog import EntropySolver
    from tests.test_entropy_solver_core_module_smoke import (
        CORE_MODULE_PARAMS,
        _build,
        _driven_s_profile,
    )

    eos = entropy_eos_copy(identity_alpha=True)
    params = {**CORE_MODULE_PARAMS, 'ra_crit_cmb': RA_CRIT_PHASE}
    solver = _build('core_module', eos, params, s_init='driven')
    if rheology is not None or phase_mixed:
        p = solver.parameters
        ps = p.phase_solid if rheology is None else replace(p.phase_solid, rheology=rheology)
        p = replace(p, phase_solid=ps, phase_mixed=replace(p.phase_mixed, **phase_mixed))
        solver = EntropySolver(p, entropy_eos=eos)
        solver.initialize()
        solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    assert solver._core_module_ra_crit_cmb == RA_CRIT_PHASE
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


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@needs_eos
def test_the_weight_of_the_viscosity_changes_the_cmb_flux_of_stored_states_by_the_law_alone(
    validation_plot,
):
    """At the stored states of a 1 Earth-mass coupled run (inputs of the CMB flux written by
    ``tools/verification/make_cmb_law_stored_states.py``), the melt weight of the viscosity is its
    closed form to 1e-12, the tanh band weight of the base code gives the flux the run stored,
    and, as regression pins of the tool's output, the melt weight equals the solver's weight and gives its flux, to 1e-12.
    At the same state the flux changes by
    ``(F_450/F_16)^(s_new - s_old)`` alone, which is 1 to 1e-6 where the bottom cell is liquid
    (melt coordinate g of 1.05 and above). No stored state reaches the solidus."""
    import csv
    import json
    from pathlib import Path

    from aragog.core import cmb_boundary_layer_flux
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator
    from tests.conftest import assert_legend_clear, opaque_legend

    base = Path(__file__).parent / 'validation' / 'data' / 'cmb_law_stored_states'
    prov = json.loads(base.with_name(base.name + '_provenance.json').read_text())
    rows = list(csv.DictReader(base.with_suffix('.csv').open()))
    d = {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}
    loc, wid = (
        prov['rheological_transition_melt_fraction'],
        prov['rheological_transition_width'],
    )
    eos, n = entropy_eos_copy(), len(rows)
    P = np.full(n, 1e11)  # the weight takes only phi and g, so any pressure of the tables
    ev = EntropyPhaseEvaluator(
        eos, np.full(n, 10.0), loc, wid, matprop_smooth_width=prov['matprop_smooth_width']
    )
    ev.set_pressure(P)
    s_sol, s_liq = eos.solidus_entropy(P), eos.liquidus_entropy(P)
    ev.set_entropy(s_sol + d['g'] * (s_liq - s_sol))
    ev.update()
    s_new = 1.0 - ev.visc_solid_weight()
    s_old = 0.5 * (1.0 + np.tanh((d['phi_b'] - loc) / (0.5 * wid / np.arctanh(0.9))))
    g, smw, phi = d['g'], prov['matprop_smooth_width'], np.clip(d['g'], 0.0, 1.0)
    m = np.where(
        g > 0.5, 0.5 * (1.0 - np.tanh((g - 1.0) / smw)), 0.5 * (1.0 + np.tanh(g / smw))
    )
    w = 0.5 * (1.0 + np.tanh((phi - loc) / wid))
    closed = m * w + (1.0 - m) * (phi > prov['visc_single_threshold'])
    names = tuple(
        'conductivity density heat_capacity expansivity viscosity gravity dr_half '
        'shell_thickness shell_contrast interior_viscosity'.split()
    )

    def flux(ra_crit=None, weight=None):
        return np.array(
            [
                float(
                    cmb_boundary_layer_flux(
                        d['t_core'][i],
                        d['t_mantle'][i],
                        **{k: d[k][i] for k in names},
                        ra_crit=ra_crit,
                        liquid_weight=None if weight is None else weight[i],
                    )
                )
                for i in range(n)
            ]
        )

    np.testing.assert_allclose(s_new, closed, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(d['phi_b'], phi)
    f_new, f_old = flux(weight=s_new), flux(weight=s_old)
    # f_run is the flux the run stored, so it ties the inputs to the run; the 2 solver columns
    # are regression pins of the tool, which wrote them with the same functions.
    np.testing.assert_allclose(s_new, d['s_new_solver'], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(f_new, d['f_new_solver'], rtol=1e-12)
    np.testing.assert_allclose(f_old, d['f_run'], rtol=1e-12)
    ratio = f_new / f_old
    law = (flux(RA_CRIT_UPPER_LAYER) / flux()) ** (s_new - s_old)
    np.testing.assert_allclose(ratio, law, rtol=1e-12)
    liquid = d['g'] >= 1.05
    assert liquid.sum() == 6
    assert np.abs(ratio[liquid] - 1.0).max() < 1e-6
    assert (ratio.min(), ratio.max()) == pytest.approx((0.776, 1.020), abs=5e-4)

    def figure():
        import matplotlib.pyplot as plt

        o = np.argsort(d['g'])
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ax.axvspan(
            loc - wid, loc + wid, alpha=0.15, color='C2', label='transition centre $\\pm$ width'
        )
        ax.axhline(1.0, lw=0.8, alpha=0.5, color='C7')
        ax.plot(d['phi_b'][o], ratio[o], color='C0')
        ax.set(
            xlabel='Melt fraction of the bottom cell',
            ylabel='CMB heat flux ratio',
            xlim=(0.0, 1.0),
            xticks=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            xticklabels=('0', '0.2', '0.4', '0.6', '0.8', '1'),
        )
        size = ax.xaxis.label.get_fontsize()
        ax.yaxis.label.set_fontsize(size)
        ax.tick_params(labelsize=size)
        opaque_legend(ax, loc='lower center', bbox_to_anchor=(0.5, 1.02), fontsize=size)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_cmb_law_stored_states')


@needs_eos
def test_a_weight_that_is_not_finite_stops_the_numpy_cmb_flux(monkeypatch):
    """A defensive check: on the NumPy path a weight that is not finite stops the flux instead
    of taking eq. 16 (NaN is the off value of the law inside a JAX trace)."""
    solver = _solver()
    n, y = solver._n_stag, _state(solver, 0.4)
    monkeypatch.setattr(
        type(solver._bl_phase), 'visc_solid_weight', lambda self: np.array([np.nan, np.nan])
    )
    with pytest.raises(ValueError, match='not finite'):
        solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])


@needs_eos
@pytest.mark.parametrize('bad', [math.nan, math.inf])
def test_a_weight_that_is_not_finite_gives_a_nan_jax_cmb_flux(monkeypatch, bad):
    """On the JAX path a weight that is not finite under the law gives a NaN CMB flux instead
    of the eq. 16 flux; with the law off the same state keeps the flux of a finite weight.
    The law flag is traced under jit, as in the CVODE right-hand side."""
    import jax

    import aragog.jax.solver as js
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    solver = _solver()
    y = jnp.asarray(_state(solver, 0.4))
    solver._core_module_ra_crit_cmb = None
    pieces = _build_jax_pieces(solver)[:8] + (float('nan'), float('nan'))

    def cmb_flux(law):
        f = jax.jit(
            lambda yy, pl: js._dSdt_core_module_parts(0.0, yy, pieces + (pl,)).heat_flux
        )
        return float(f(y, jnp.float64(law))[0])

    off_finite = cmb_flux(0.0)
    real = js.evaluate_phase

    def nan_weight(*a, **k):
        out = real(*a, **k)
        w = out.visc_solid_weight
        return out if w is None else out._replace(visc_solid_weight=jnp.full_like(w, bad))

    monkeypatch.setattr(js, 'evaluate_phase', nan_weight)
    on, off = cmb_flux(1.0), cmb_flux(0.0)
    assert math.isnan(on)
    assert off_finite > 0.0 and off == off_finite


@pytest.mark.physics_invariant
@needs_eos
def test_the_law_off_keeps_a_fixed_ra_crit_under_jit():
    """With the law off, a fixed ra_crit of 1000 traced under jit, as the CVODE right-hand side
    passes it, gives the NumPy flux of 1000, not the flux of 450 or of eq. 16."""
    import jax

    import aragog.jax.solver as js
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    solver = _solver()
    y = _state(solver, 0.4)
    f, n = _laws(solver, y), solver._n_stag
    solver._core_module_ra_crit_cmb = 1000.0
    f_fixed = solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])
    for other in (f[RA_CRIT_UPPER_LAYER], f[None]):
        assert f_fixed != pytest.approx(other, rel=1e-3)
    solver._core_module_ra_crit_cmb = None
    head = _build_jax_pieces(solver)[:8]
    rhs = jax.jit(
        lambda yy, ra, law: js._dSdt_core_module_parts(0.0, yy, (*head, ra, math.nan, law))
    )
    off = rhs(jnp.asarray(y), jnp.float64(1000.0), jnp.float64(0.0)).heat_flux[0]
    assert float(off) == pytest.approx(f_fixed, rel=1e-10)


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('g', [0.1, 0.25, 0.35, 0.45, 0.7])
def test_both_paths_follow_the_smoothing_width_and_the_single_phase_threshold(g, monkeypatch):
    """With a smoothing width of 0.3 the single-phase step reaches into the mush, so the
    weight between the thresholds 0.3 and 0.5 tells them apart; NumPy and JAX take both."""
    from aragog.jax.solver import _dSdt_core_module_parts
    from aragog.rheology import SolidRheologyParams
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    solver = _solver()
    pm = solver.parameters.phase_mixed
    object.__setattr__(pm, 'matprop_smooth_width', 0.3)
    for ev in (solver._bl_phase, solver.state.phase_staggered, solver.state.phase_basic):
        ev._matprop_smooth_width = 0.3
    monkeypatch.setattr(SolidRheologyParams, 'visc_single_threshold', property(lambda s: 0.3))
    s = _expected_weight(g, pm, 0.3)
    if 0.3 < g <= 0.5:  # between the thresholds the weights differ by 1 - smth
        assert s - _expected_weight(g, pm, 0.5) > 1e-2
    y = _state(solver, g)
    f = _laws(solver, y)
    assert f[RA_CRIT_PHASE] == pytest.approx(
        f[RA_CRIT_UPPER_LAYER] ** s * f[None] ** (1.0 - s), rel=1e-12
    )
    solver._core_module_ra_crit_cmb = None
    args = _build_jax_pieces(solver)[:8] + (float('nan'), float('nan'), 1.0)
    f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
    assert f_jax == pytest.approx(f[RA_CRIT_PHASE], rel=1e-10)


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('g', [0.25, 0.35, 0.45, 0.6])
def test_both_paths_take_the_threshold_of_an_enabled_solid_rheology(g):
    """With the solid rheology on and phi_visc_single 0.3 (no patch) at a smoothing width of 0.3,
    NumPy and JAX both take the single-phase step at 0.3, which the weight at 0.5 misses."""
    from aragog.jax.solver import _dSdt_core_module_parts
    from aragog.rheology import SolidRheologyParams
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    rheology = SolidRheologyParams(enabled=True, phi_visc_single=0.3)
    solver = _solver(rheology=rheology, matprop_smooth_width=0.3)
    pm = solver.parameters.phase_mixed
    s = _expected_weight(g, pm, 0.3)
    if 0.3 < g <= 0.5:
        assert s - _expected_weight(g, pm, 0.5) > 1e-2
    y = _state(solver, g)
    f = _laws(solver, y)
    assert f[RA_CRIT_PHASE] == pytest.approx(
        f[RA_CRIT_UPPER_LAYER] ** s * f[None] ** (1.0 - s), rel=1e-12
    )
    solver._core_module_ra_crit_cmb = None
    args = _build_jax_pieces(solver)[:8] + (float('nan'), float('nan'), 1.0)
    f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
    assert f_jax == pytest.approx(f[RA_CRIT_PHASE], rel=1e-10)


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize(('loc', 'width'), [(0.4, 0.15), (0.5, 0.1)])
@pytest.mark.parametrize('g', G_POINTS)
def test_the_cmb_weight_is_the_weight_the_bottom_cell_viscosity_takes(g, loc, width):
    """The weight that the CMB flux implies, ln(F/F_16)/ln(F_450/F_16), equals the weight that
    the viscosity of the same cell implies between its solid and liquid values."""
    solver = _solver(
        rheological_transition_melt_fraction=loc, rheological_transition_width=width
    )
    f = _laws(solver, _state(solver, g))  # the 'phase' flux runs last, so _bl_phase holds it
    log_eta = np.log10(float(solver._bl_phase.viscosity()[0]))
    log_s = np.log10(float(solver.parameters.phase_solid.viscosity))
    log_l = np.log10(float(solver.parameters.phase_liquid.viscosity))
    s_eta = (log_eta - log_s) / (log_l - log_s)
    s_flux = np.log(f[RA_CRIT_PHASE] / f[None]) / np.log(f[RA_CRIT_UPPER_LAYER] / f[None])
    assert s_flux == pytest.approx(s_eta, abs=1e-9)


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize(('loc', 'g'), [(-0.3, 0.05), (1.3, 0.95)])
def test_a_centre_outside_zero_to_one_is_taken_without_and_refused_with_the_solid_rheology(
    loc, g
):
    """Under 'phase' a transition centre outside [0, 1] is valid with the solid rheology off
    (NumPy and JAX take the closed-form weight, far from that of a centre clipped to [0, 1])
    and refused at setup with the solid rheology on."""
    from aragog.jax.solver import _dSdt_core_module_parts
    from aragog.rheology import SolidRheologyParams
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    solver = _solver(rheological_transition_melt_fraction=loc)
    pm = solver.parameters.phase_mixed
    s = _expected_weight(g, pm, _threshold(solver))
    clipped = SimpleNamespace(
        **{**vars(pm), 'rheological_transition_melt_fraction': 0.5 + 0.5 * np.sign(loc)}
    )
    assert abs(s - _expected_weight(g, clipped, _threshold(solver))) > 0.3
    y = _state(solver, g)
    f = _laws(solver, y)
    assert f[RA_CRIT_PHASE] == pytest.approx(
        f[RA_CRIT_UPPER_LAYER] ** s * f[None] ** (1.0 - s), rel=1e-12
    )
    solver._core_module_ra_crit_cmb = None
    args = _build_jax_pieces(solver)[:8] + (float('nan'), float('nan'), 1.0)
    f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
    assert f_jax == pytest.approx(f[RA_CRIT_PHASE], rel=1e-10)
    with pytest.raises(ValueError, match=r'must lie in \[0, 1\]'):
        _solver(
            rheology=SolidRheologyParams(enabled=True), rheological_transition_melt_fraction=loc
        )
