"""The one-sided onset law of the mixing-length switch at dS/dr = 0 (``energy.mlt_switch_width``).

With w > 0 and x = -dS/dr the drive of the law is d = x^2 / (x + w) for x > 0 and 0 for x <= 0,
the kappa_h floor and kappa_c carry the weight r = s^2 (3 - 2 s), s = clip(x / w, 0, 1), and the
CMB node takes its diffusivity from the gradient at the CMB face itself.

Module under test: ``aragog.jax.phase.compute_mlt`` and ``aragog.solver.entropy_state``.
Physics context: ../docs/Explanations/mixing_length.md.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from aragog.jax.phase import RE_CRIT, PhaseParams, compute_mlt
from aragog.utilities import tanh_weight
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

W = 1.0e-8
G, ALPHA, T, CP = 9.81, 3.0e-5, 4000.0, 1000.0  # the fields of _mesh and _phase
INVISCID, VISCOUS = (1e5, 1e-6), (1e5, 1e12)
X_LIN = np.linspace(-3 * W, 10 * W, 1301)
X_LOG = np.concatenate([-np.logspace(-3, 6, 200)[::-1], [0.0], np.logspace(-3, 6, 200)]) * W


def _drive(x, w=W):
    return np.where(x > 0.0, np.maximum(x, 0.0) ** 2 / (np.maximum(x, 0.0) + w), 0.0)


def _ramp(x, w=W):
    s = np.clip(x / w, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def _kh_mlt(d, ml, nu):
    """kappa of the mixing-length law at the drive d (rheology off, eddy factors 1)."""
    pre = G * ALPHA * T * d / CP
    v_inv = np.sqrt(pre * ml**2 / 16.0 * (d > 0) + 1e-20)
    v_visc = pre * ml**3 / (18.0 * nu)
    w_inv = 0.5 * (1.0 + np.tanh((v_visc * ml / nu - RE_CRIT) / (0.01 * RE_CRIT)))
    return ((1.0 - w_inv) * v_visc + w_inv * v_inv) * ml


def _closed_form(x, ml, nu, floor=0.0, phi=1.0):
    """kappa_h and kappa_c of the onset law (floor weight and kappa_c weight r(x))."""
    raw = _kh_mlt(_drive(x), ml, nu) * (x > 0)
    f = float(tanh_weight(jnp.asarray(phi), 0.4, 0.15))
    return np.maximum(raw, floor * f * _ramp(x)), raw * _ramp(x)


def _jax_kappa(x, ml, nu, floor=0.0, phi=1.0, w=W, **kw):
    n = x.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, phi)), jnp.full(n, nu)
    )
    p = PhaseParams(kappah_floor=floor, phi_rheo=0.4, phi_width=0.15, mlt_switch_width=w, **kw)
    kh, kc = compute_mlt(jnp.asarray(-x), ph, _mesh(n, ml=ml), p)
    return np.asarray(kh), np.asarray(kc)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('regime', [INVISCID, VISCOUS], ids=['inviscid', 'viscous'])
def test_the_onset_law_matches_its_closed_form(regime):
    """compute_mlt equals the closed form to 1e-12 on x in [-3 w, 10 w] and on |x| from 1e-3 w to
    1e6 w, with and without the floor; node 0 included, since its face gradient is x[0]."""
    ml, nu = regime
    for x in (X_LIN, X_LOG):
        for floor in (0.0, 10.0):
            kh, kc = _jax_kappa(x, ml, nu, floor)
            kh_ref, kc_ref = _closed_form(x, ml, nu, floor)
            np.testing.assert_allclose(kh, kh_ref, rtol=1e-12, atol=1e-280)
            np.testing.assert_allclose(kc, kc_ref, rtol=1e-12, atol=1e-280)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('regime', [INVISCID, VISCOUS], ids=['inviscid', 'viscous'])
def test_a_stable_face_carries_no_convective_flux(regime):
    """kappa_h and kappa_c are exactly 0 for x in {0, -1e-12, -1e-6, -1}, with the floor on."""
    ml, nu = regime
    x = np.array([0.0, -1e-12, -1e-6, -1.0])
    kh, kc = _jax_kappa(x, ml, nu, floor=10.0)
    assert np.all(kh == 0.0) and np.all(kc == 0.0), (kh, kc)


@pytest.mark.physics_invariant
def test_the_convective_flux_is_c1_at_the_onset():
    """J = kappa_h x on the inviscid branch: the slope J(h) / h = kappa_h(h) at 0+ falls by 10 per
    decade of h (within 5 %) for h = 1e-10, 1e-11, 1e-12 J/kg/K/m; at 0- it is 0."""
    ml, nu = INVISCID
    h = np.array([1e-10, 1e-11, 1e-12])
    kh, _ = _jax_kappa(np.concatenate([h, -h]), ml, nu)
    slope = kh[:3]
    np.testing.assert_allclose(slope[:-1] / slope[1:], 10.0, rtol=0.05)
    assert np.all(kh[3:] == 0.0)


@pytest.mark.physics_invariant
def test_kappa_c_rises_as_the_cube_of_the_gradient():
    """With the weight r(x), kappa_c ~ x^3 near 0 on the inviscid branch: kc(2x) / kc(x) = 8."""
    ml, nu = INVISCID
    x = np.array([1e-6, 2e-6]) * W
    _, kc = _jax_kappa(x, ml, nu)
    assert kc[1] / kc[0] == pytest.approx(8.0, rel=1e-3)


def test_the_ramp_reaches_the_full_floor_at_one_width():
    """r(0) = 0, r(w) = 1: kappa_h is floor f(phi) at x = w and beyond while the floor dominates."""
    ml, nu = 1.0, 1.0e12  # kh_mlt far below the floor
    x = np.array([0.0, 0.5 * W, W, 3 * W])
    kh, _ = _jax_kappa(x, ml, nu, floor=10.0)
    f = float(tanh_weight(jnp.asarray(1.0), 0.4, 0.15))
    np.testing.assert_allclose(kh, 10.0 * f * np.array([0.0, 0.5, 1.0, 1.0]), rtol=1e-12)


@pytest.mark.parametrize('value', [-5.0, -1e-3])
def test_a_negative_eddy_setting_is_a_constant_on_every_face(value):
    """A negative eddy_diff_thermal or _chemical gives -value on every face, stable ones included."""
    ml, nu = INVISCID
    x = np.array([-1.0, -W, 0.0, W, 1.0])
    kh, kc = _jax_kappa(x, ml, nu, eddy_diff_thermal=value, eddy_diff_chemical=value)
    np.testing.assert_array_equal(kh, np.full(x.size, -value))
    np.testing.assert_array_equal(kc, np.full(x.size, -value))


@pytest.mark.physics_invariant
def test_the_cmb_node_takes_its_own_face_gradient():
    """Rule L: a stable CMB face under an unstable face 1 has kappa_h = 0 at node 0, and an
    unstable CMB face has the law value of its own gradient, not that of node 1."""
    ml, nu = INVISCID
    kh, _ = _jax_kappa(np.array([-1e-6, 1e-6, 1e-6]), ml, nu, floor=10.0)
    assert kh[0] == 0.0 and kh[1] > 0.0
    x = np.array([2e-6, 1e-6, 1e-6])
    kh, _ = _jax_kappa(x, ml, nu)
    assert kh[0] == pytest.approx(_closed_form(x, ml, nu)[0][0], rel=1e-12)
    assert kh[0] != pytest.approx(kh[1], rel=1e-3)


def _const_solver(grad, w=W):
    """NumPy solver on the 40-node constant-property mesh with the face gradients grad(n)."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=40)
    p.energy.mlt_switch_width = w
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    rs = np.asarray(s._r_stag_flat)
    return s, 3000.0 + np.concatenate([[0.0], np.cumsum(grad(rs.size - 1) * np.diff(rs))])


@pytest.mark.physics_invariant
def test_the_numpy_state_carries_the_onset_law():
    """On the NumPy state, the faces with 0 <= dS/dr <= 3 w have kappa_h and kappa_c exactly 0, and
    the faces with -3 w <= dS/dr < 0 have 0 < kappa_c <= kappa_h."""
    u = np.linspace(-3.0, 3.0, 13)
    faces = slice(1, 1 + u.size)
    s, y = _const_solver(lambda n: np.concatenate([u * W, np.full(n - u.size, -1.0e-3)]))
    s._dSdt_single(0.0, y)
    g = np.ravel(s.state._dSdr)[faces]
    kh = np.ravel(s.state._eddy_diffusivity)[faces]
    kc = np.ravel(s.state._kappac)[faces]
    stable = g >= 0.0
    assert stable.sum() >= 6
    assert np.all(kh[stable] == 0.0) and np.all(kc[stable] == 0.0)
    assert np.all(kc[~stable] > 0.0) and np.all(kc[~stable] <= kh[~stable])


def _nearest_solver(inner_bc, core_bc):
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=20)
    p.mesh.mixing_length_profile = 'nearest_boundary'
    p.boundary_conditions.inner_boundary_condition = inner_bc
    p.boundary_conditions.core_bc = core_bc
    return EntropySolver(p, entropy_eos=None)


@pytest.mark.parametrize('core_bc', ['energy_balance', 'gradient'])
def test_the_local_cmb_rule_refuses_a_nearest_boundary_mixing_length(core_bc):
    """With mixing_length_profile = 'nearest_boundary' the mixing length at the CMB is 0, so the
    CMB face carries no mixing-length flux; where that face sets F_cmb the build names the 3
    settings."""
    match = rf'nearest_boundary.*inner_boundary_condition = 1.*{core_bc}'
    with pytest.raises(ValueError, match=match):
        _nearest_solver(1, core_bc).initialize()


@pytest.mark.parametrize('inner_bc, core_bc', [(1, 'quasi_steady'), (2, 'energy_balance')])
def test_a_nearest_boundary_mixing_length_builds_where_the_cmb_face_sets_no_flux(
    inner_bc, core_bc
):
    """The refusal acts only where the CMB face sets F_cmb."""
    s = _nearest_solver(inner_bc, core_bc)
    s.initialize()
    assert np.ravel(s.state._mixing_length)[0] == 0.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_onset_law_against_the_hard_switch(validation_plot):
    """V1: on the inviscid branch kappa_h = a d^(1/2), so kappa_h / kappa_h(w = 0) = (x / (x + w))^(1/2)
    and on the viscous branch x / (x + w); both differ from 1 by at most w / x. J_conv and its
    slope are 0 at x = 0 under the onset law, against J_conv ~ x^(3/2) of the hard switch."""
    x = np.concatenate([np.linspace(-3 * W, 10 * W, 261), np.logspace(0, 6, 61) * W])
    ratios = {}
    for name, (ml, nu), p in (('inviscid', INVISCID, 0.5), ('viscous', VISCOUS, 1.0)):
        kh, _ = _jax_kappa(x, ml, nu)
        kh0, _ = _jax_kappa(x, ml, nu, w=0.0)
        up = x > 0.0
        expect = (x[up] / (x[up] + W)) ** p
        np.testing.assert_allclose(kh[up] / kh0[up], expect, rtol=1e-12)
        assert np.all(np.abs(kh[up] / kh0[up] - 1.0) <= W / x[up])
        assert np.all(kh[~up] == 0.0) and np.all(kh0[~up] == 0.0)
        ratios[name] = (x[261:], 1.0 - kh[261:] / kh0[261:])  # the log points, x >= w
    ml, nu = INVISCID
    a = ml * np.sqrt(G * ALPHA * T / CP * ml**2 / 16.0)
    band = slice(0, 261)
    u = x[band] / W
    k = {
        lab: _jax_kappa(x[band], ml, nu, w=w_)[0] / (a * np.sqrt(W))
        for lab, w_ in (('hard', 0.0), ('onset', W))
    }

    def law():
        import matplotlib.pyplot as plt

        from tests.conftest import assert_legend_clear, opaque_legend

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.4))
        for lab, style in (('hard switch', '--'), ('onset law', '-')):
            kk = k['hard' if lab == 'hard switch' else 'onset']
            ax1.plot(u[::2], kk[::2], style, label=lab)
            ax2.plot(u[::2], (kk * u)[::2], style, label=lab)
        ax1.set(xlabel=r'$x/w$', ylabel=r'$\kappa_h/(a w^{1/2})$', xlim=(-3, 10))
        ax2.set(xlabel=r'$x/w$', ylabel=r'$J/(\rho T a w^{3/2})$', xlim=(-3, 10))
        opaque_legend(ax2, loc='upper left')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    def tail():
        import matplotlib.pyplot as plt

        from tests.conftest import assert_legend_clear, opaque_legend

        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        for name, (xx, rel) in ratios.items():
            ax.loglog(xx[::2] / W, rel[::2], label=name)
        xx = ratios['viscous'][0][::2] / W
        ax.loglog(xx, 1.0 / xx, ':', label=r'$w/x$')
        ax.set(xlabel=r'$x/w$', ylabel=r'$1 - \kappa_h/\kappa_{h,0}$')
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(law, 'mlt_onset_law')
    validation_plot(tail, 'mlt_onset_law_tail')
