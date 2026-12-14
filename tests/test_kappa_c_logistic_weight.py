"""The logistic weight of the chemical eddy diffusivity kappa_c at a switch width w > 0.

With w > 0, kappa_c = eddy_diffusivity_chemical x kh_raw x f(u), f(u) = 1 / (1 + exp(u)), u = (dS/dr) / w,
where kh_raw is the mixing-length diffusivity before the thermal factor and the floor; a negative
eddy_diffusivity_chemical (constant mode) gives kappa_c = |eddy_diffusivity_chemical| x f(u).

Module under test: ``aragog.jax.phase.compute_mlt`` and ``aragog.solver.entropy_state``.
Physics context: ../docs/Explanations/mixing_length.md.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import expit

from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
from aragog.jax.phase import PhaseParams, compute_mlt
from tests.conftest import assert_legend_clear, needs_eos, opaque_legend
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

W = MLT_SWITCH_WIDTH_DEFAULT
U = np.array([-40.0, -10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0, 6.8, 10.0, 13.9, 20.0, 35.0])


def _jax(u, edc, edt=1.0):
    """kappa_h and kappa_c of compute_mlt on faces at u = (dS/dr) / w, floor 0, rheology off."""
    n = u.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, 0.6)), jnp.full(n, 1e-6)
    )
    p = PhaseParams(
        kappah_floor=0.0, mlt_switch_width=W, eddy_diff_thermal=edt, eddy_diff_chemical=edc
    )
    kh, kc = compute_mlt(jnp.asarray(u * W), ph, _mesh(n, ml=1e5), p)
    return np.asarray(kh), np.asarray(kc)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edc', [1.0, 0.3])
def test_jax_kappa_c_is_kappa_h_times_the_logistic_weight(edc):
    """kappa_c / (eddy_diffusivity_chemical x kh_raw) = 1 / (1 + e^u) to 1e-12 on every face but
    the CMB node (it takes the kappa_h of node 1); kh_raw = kappa_h at a thermal factor of 1."""
    kh, kc = _jax(U, edc)
    np.testing.assert_allclose(kc[1:] / (edc * kh[1:]), expit(-U[1:]), rtol=1e-12)


@pytest.mark.physics_invariant
def test_jax_constant_mode_kappa_c_takes_the_logistic_weight():
    """A negative eddy_diffusivity_chemical gives kappa_c = |value| x 1 / (1 + e^u) on every face."""
    _, kc = _jax(U, -5.0)
    np.testing.assert_allclose(kc, 5.0 * expit(-U), rtol=1e-12, atol=0.0)


def _numpy_state(u, edc):
    """NumPy state on the 40-node constant-property mesh, floor 0, faces 1..u.size at u, the rest
    at dS/dr = -1e-3; returns u on those faces, kappa_h and kappa_c there."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=40)
    p.energy.kappah_floor = 0.0
    p.energy.eddy_diffusivity_thermal = 1.0
    p.energy.eddy_diffusivity_chemical = edc
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    rs = np.asarray(s._r_stag_flat)
    g = np.concatenate([u * W, np.full(rs.size - 1 - u.size, -1.0e-3)])
    s._dSdt_single(0.0, 3000.0 + np.concatenate([[0.0], np.cumsum(g * np.diff(rs))]))
    faces = slice(1, 1 + u.size)
    st = s.state
    return (
        np.ravel(st._dSdr)[faces] / W,
        np.ravel(st._eddy_diffusivity)[faces],
        np.ravel(st._kappac)[faces],
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edc', [1.0, 0.3])
def test_numpy_kappa_c_is_kappa_h_times_the_logistic_weight(edc):
    """The same ratio on the NumPy state, with u taken from the state's own dS/dr."""
    u, kh, kc = _numpy_state(U, edc)
    np.testing.assert_allclose(u, U, rtol=1e-3)
    np.testing.assert_allclose(kc / (edc * kh), expit(-u), rtol=1e-12)


@pytest.mark.physics_invariant
def test_numpy_constant_mode_kappa_c_takes_the_logistic_weight():
    """A negative eddy_diffusivity_chemical gives kappa_c = |value| x 1 / (1 + e^u) on the NumPy state."""
    u, _, kc = _numpy_state(U, -5.0)
    np.testing.assert_allclose(kc, 5.0 * expit(-u), rtol=1e-12, atol=0.0)


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.timeout(600)
def test_the_mixing_flux_of_a_mush_takes_the_logistic_weight(validation_plot):
    """On a mush profile (real EOS tables) with face gradients u w, u from -10 to 40, the mixing
    flux equals 1 / (1 + e^u) x kh_raw x the flux at a fixed kappa_c of 1 m2/s (w = 0) to 1e-12 on
    every face, and is 0 where that flux is 0; the median ratio to kh_raw x that flux is 0.881 at
    u = -2 and 0.5 at u = 0."""
    from tests.test_jax_dsdt_core_module import _build_numpy_solver, entropy_eos_copy

    s = _build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    st, n = s.state, s._n_stag
    st._mixing, st._kappah_floor, st._eddy_diff_thermal = True, 0.0, 1.0
    y = np.asarray(s._S0, dtype=float).copy()
    s.dSdt(0.0, y)
    s_mid = float(np.mean(np.ravel(st._S_sol_stag) + 0.5 * np.ravel(st._dS_phase_stag)))
    dr = np.diff(np.asarray(s.evaluator.mesh.staggered.radii).ravel())

    def run(yy, w, edc):
        st._mlt_switch_width, st._eddy_diff_chem = w, edc
        s.dSdt(0.0, yy)
        return [np.ravel(a)[1:-1].copy() for a in (st.jmix_heat, st._eddy_diffusivity, st.dSdr)]

    u_all = np.arange(-10.0, 40.01, 0.5)
    med = {k: [] for k in ('hard', 'A', 'B')}
    n_faces = 0
    for u in u_all:
        yy = y.copy()
        yy[:n] = s_mid + np.concatenate([[0.0], np.cumsum(u * W * dr)])
        j_b, kh_raw, g = run(yy, W, 1.0)
        j_unit = run(yy, 0.0, -1.0)[0]
        j_hard = run(yy, 0.0, 1.0)[0]
        j_a = kh_raw * j_unit  # kappa_c without the weight
        ref = expit(-g / W) * j_a
        on = ref != 0.0
        np.testing.assert_allclose(j_b[on], ref[on], rtol=1e-12, atol=0.0)
        assert np.all(j_b[~on] == 0.0)
        n_faces += int(on.sum())
        for k, j in (('hard', j_hard), ('A', j_a), ('B', j_b)):
            med[k].append(float(np.median(j)))
        if u in (-2.0, 0.0):
            ratio = np.median(j_b[on] / j_a[on])
            assert ratio == pytest.approx(0.881 if u < 0 else 0.5, abs=2e-3)
    assert n_faces > 500

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        labels = {
            'hard': 'hard switch',
            'A': 'no weight',
            'B': 'logistic weight',
        }
        for k, ls in (('hard', ':'), ('A', '--'), ('B', '-')):
            j = np.abs(med[k])[::2]  # every 2nd point keeps the SVG small
            ax.semilogy(u_all[::2], np.where(j > 0, j, np.nan), ls, lw=1.8, label=labels[k])
        ax.set_xlabel('u = (dS/dr) / w')
        ax.set_ylabel('|J_mix| (W/m2)')
        ax.set_xlim(-10, 40)
        ax.set_ylim(1e-6, 1e11)
        ax.yaxis.set_major_locator(plt.LogLocator(numticks=7))
        ax.yaxis.set_minor_locator(plt.NullLocator())
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'mixing_flux_switch_weight')
