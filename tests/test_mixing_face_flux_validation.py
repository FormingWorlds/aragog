"""Validation of the mixing heat flux on the real EOS tables: continuity at a melting front,
second-order accuracy inside a mush, no flux between pure-melt cells, and the logistic weight of
the mixing-length switch on the flux.

The mixing flux is Bower et al. (2018) Eq. 9 with T_fus, Jmix = -kappa_c rho T_fus dS_fus dphi/dr,
with dphi/dr from the cell melt fractions. Each case compares it with the bracket form
dS/dr - [phi dS_liq/dP + (1 - phi) dS_sol/dP] dP/dr times the tanh smoothing of the face,
evaluated in the test on the same state.

Module under test: ``aragog.solver.entropy_state`` (mixing block). Physics context:
../docs/Explanations/two_phase_flow.md, ../docs/Validation/mixing_flux.md.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
from aragog.utilities import MIX_CLIP_EPS
from tests.conftest import assert_legend_clear, needs_eos, opaque_legend
from tests.test_mixing_face_flux_smoke import _profile, _solver
from tests.test_mixing_production_front import _bracket_jmix

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(60)]


def _front_sweep(g_cell):
    """Fluxes at the face between a mush (gphi 0.5) and the cell above it, while that cell
    takes each gphi of ``g_cell``; the cells above it stay at gphi 2. Also returns rho at the
    face and U = kappa_c rho L (dxi/dr) / dxi there, with L from the EOS latent heat."""
    s = _solver()
    n = s._n_stag
    k = n // 2
    new, old, rho, unit = [], [], [], []
    for gk in g_cell:
        g = np.where(np.arange(n) < k, 0.5, 2.0)
        g[k] = gk
        s.dSdt(0.0, _profile(s, g))
        st = s.state
        mesh = st._evaluator.mesh
        xi = np.ravel(mesh.staggered.mass_radii)
        p = np.ravel(np.asarray(st.phase_basic.pressure, dtype=float))
        latent = float(np.ravel(st.phase_basic._eos.latent_heat(p))[k])
        rho.append(float(np.ravel(st._rho_basic_diag)[k]))
        unit.append(
            st._kappac[k] * rho[-1] * latent * np.ravel(mesh.dxidr)[k] / (xi[k] - xi[k - 1])
        )
        new.append(float(np.asarray(st._jmix_heat)[k]))
        old.append(float(_bracket_jmix(st)[k]))
    return np.array(new), np.array(old), np.array(rho), np.array(unit)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_front_face_flux_has_no_step_while_the_cell_above_melts_out(validation_plot):
    """While the cell above a mush cools from gphi 2 into the mush (gphi 0.8), the mixing flux at
    the face below it is J = -U (phi_k - phi_d) with U = kappa_c rho L (dxi/dr) / dxi. Since
    |phi'| <= 1, each step obeys |dJ| <= U dg + |J| |d rho| / rho; while that cell is melt
    (gphi >= 1.02) phi_k is exactly 1 and only rho moves J. The tanh weight of the bracket form
    turns the same face from 0 to about -9e5 W/m^2 while the cell is still melt, with steps
    above that bound."""
    g_cell = np.linspace(2.0, 0.8, 601)
    new, old, rho, unit = _front_sweep(g_cell)
    melt = g_cell[1:] >= 1.02
    dg = np.abs(np.diff(g_cell))
    rho_term = np.abs(new[:-1]) * np.abs(np.diff(rho)) / rho[:-1]
    bound = unit[1:] * dg + rho_term + 1e-9 * np.abs(new[1:])
    step_new, step_old = np.abs(np.diff(new)), np.abs(np.diff(old))
    assert np.all(step_new <= bound), (step_new / bound).max()
    assert np.all(step_new[melt] <= rho_term[melt] + 1e-9 * np.abs(new[1:][melt]))
    assert (step_old[melt] / bound[melt]).max() > 10.0
    assert old[0] == 0.0 and old.min() < -8.0e5
    assert np.all((new / unit > -0.501) & (new / unit < -0.299)), (new / unit).min()

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.plot(g_cell[::3], new[::3] / 1e5, '-', color='C0', lw=2.5, label='cell fractions')
        ax.plot(g_cell[::3], old[::3] / 1e5, '--', color='C1', label='bracket form')
        ax.axvline(1.0, color=plt.rcParams['text.color'], lw=0.8, alpha=0.5)
        ax.invert_xaxis()
        ax.set_xlabel(r'$g$ of the cell above the mush')
        ax.set_ylabel(r'$J_\mathrm{mix}$ [$10^5$ W/m$^2$]')
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'mixing_front_face_crossing')


def _dphi_dg(g):
    """Derivative of the 2 sqrt smooth-max steps of the cell melt fraction inside the mush
    (no cubic join acts on 0 < g < 1), derived by hand."""
    e2 = MIX_CLIP_EPS**2
    lo = 0.5 * (g + np.sqrt(g * g + e2))
    dlo = 0.5 * (1.0 + g / np.sqrt(g * g + e2))
    return 0.5 * dlo * (1.0 + (1.0 - lo) / np.sqrt((1.0 - lo) ** 2 + e2))


def _mush_errors(n_nodes):
    """Largest error, relative to the largest exact value, of the mixing flux inside a mush
    with gphi = 0.5 + 0.25 sin(pi x), x the fractional radius: for the cell-fraction form, for
    a gradient shifted by one cell, and for the bracket form. The exact flux is
    -kappa_c rho T_fus dS_fus phi'(g) g'(r) at each interior face, with phi the smooth clip of
    g, so the clip leaves no error floor."""
    s = _solver(n_nodes=n_nodes)
    mesh = s.state._evaluator.mesh
    rs = np.asarray(mesh.staggered.radii).ravel()
    rb = np.asarray(mesh.basic.radii).ravel()
    a, span = rb[0], rb[-1] - rb[0]
    s.dSdt(0.0, _profile(s, 0.5 + 0.25 * np.sin(np.pi * (rs - a) / span)))
    st = s.state
    coef = -st._kappac * np.asarray(st._rho_basic_diag) * st._T_fus_basic * st._dS_phase_basic
    g = 0.5 + 0.25 * np.sin(np.pi * (rb - a) / span)
    exact = (coef * _dphi_dg(g) * 0.25 * np.pi / span * np.cos(np.pi * (rb - a) / span))[1:-1]
    xi = np.asarray(mesh.staggered.mass_radii).ravel()
    phi = np.asarray(st._phi_mix_stag)
    shifted = (
        coef[1:-2] * (phi[2:] - phi[1:-1]) / (xi[2:] - xi[1:-1]) * np.ravel(mesh.dxidr)[1:-2]
    )
    scale = np.abs(exact).max()
    return (
        np.abs(np.asarray(st._jmix_heat)[1:-1] - exact).max() / scale,
        np.abs(shifted - exact[:-1]).max() / scale,
        np.abs(_bracket_jmix(st)[1:-1] - exact).max() / scale,
    )


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_mush_flux_converges_at_second_order_to_the_exact_gradient(validation_plot):
    """Inside a mush the cell-fraction flux converges to the exact -kappa_c rho T_fus dS_fus
    phi'(g) g'(r)
    at second order: on the mesh uniform in mass coordinate the centred difference gives an
    error ratio near 4 per halving of the cell size, here between 3.8 and 4.5 from 20 to 160
    nodes. A gradient shifted by one cell converges at first order (ratio near 2, between 1.8
    and 2.3), so the test tells the 2 orders apart."""
    n = np.array([20, 40, 80, 160])
    err = np.array([_mush_errors(k) for k in n])
    ratios = err[:-1] / err[1:]
    assert np.all((ratios[:, 0] > 3.8) & (ratios[:, 0] < 4.5)), ratios[:, 0]
    assert np.all((ratios[:, 1] > 1.8) & (ratios[:, 1] < 2.3)), ratios[:, 1]
    assert np.all(err[:, 2] > 10 * err[:, 0])

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.loglog(n, err[:, 0], 'o-', color='C0', lw=2.5, label='cell fractions')
        ax.loglog(n, err[:, 1], 's--', color='C2', label='shifted gradient')
        ax.loglog(n, err[:, 2], '^:', color='C1', label='bracket form')
        ax.loglog(n, err[0, 0] * (n[0] / n) ** 2, '-', color='C0', lw=0.8, alpha=0.5)
        ax.loglog(n, err[0, 1] * (n[0] / n), '-', color='C2', lw=0.8, alpha=0.5)
        ax.set_xticks(n, [str(k) for k in n])
        ax.minorticks_off()
        ax.set_xlabel('number of nodes')
        ax.set_ylabel(r'relative error of $J_\mathrm{mix}$')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'mixing_mush_order')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_pure_melt_faces_carry_no_mixing_flux_down_to_the_cut(validation_plot):
    """In a melt column with gphi from 1.5 at the base to 1.005 at the top, every face between 2
    cells at gphi 1.02 or more has a mixing flux of exactly 0; the bracket form with its tanh
    tail gives above 1 W/m^2 on some of the same faces. Only the faces next to cells below 1.02
    carry a flux."""
    s = _solver(n_nodes=40)
    n = s._n_stag
    g = np.linspace(1.5, 1.005, n)
    s.dSdt(0.0, _profile(s, g))
    new = np.asarray(s.state._jmix_heat)
    old = _bracket_jmix(s.state)
    melt = np.zeros(n + 1, bool)
    melt[1:-1] = (g[:-1] >= 1.02) & (g[1:] >= 1.02)
    assert melt.sum() > n // 2
    assert np.all(new[melt] == 0.0)
    assert np.abs(old[melt]).max() > 1.0
    assert np.any(new[~melt][1:-1] != 0.0)
    g_face = np.full(n + 1, np.nan)
    g_face[1:-1] = 0.5 * (g[:-1] + g[1:])

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.semilogy(g_face, np.abs(old) + 1e-3, '--', color='C1', label='bracket form')
        ax.semilogy(g_face, np.abs(new) + 1e-3, 'o-', color='C0', ms=3, label='cell fractions')
        ax.axvline(1.02, color=plt.rcParams['text.color'], lw=0.8, alpha=0.5)
        ax.set_xlabel(r'$g$ at the face (mean of the 2 cells)')
        ax.set_ylabel(r'$|J_\mathrm{mix}| + 10^{-3}$ [W/m$^2$]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'mixing_pure_melt')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.timeout(600)
def test_the_mixing_flux_of_a_mush_takes_the_logistic_weight(validation_plot):
    """On a mush profile (real EOS tables) with face gradients u w, u from -10 to 40, the mixing
    flux equals 1 / (1 + e^u) x kh_raw x the flux at a fixed kappa_c of 1 m2/s (w = 0) to 1e-12 on
    every face, and is 0 where that flux is 0; the median ratio to kh_raw x that flux is 0.881 at
    u = -2 and 0.5 at u = 0."""
    from tests.test_jax_dsdt_core_module import _build_numpy_solver, entropy_eos_copy

    W = MLT_SWITCH_WIDTH_DEFAULT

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
        labels = {'hard': 'hard switch', 'A': 'no weight', 'B': 'logistic weight'}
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
