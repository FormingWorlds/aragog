"""Mixing heat flux at the faces of the real EOS tables: Bower et al. (2018) Eq. 9 with the
melt-fraction gradient taken from the cell melt fractions.

Module under test: ``aragog.solver.entropy_state`` (mixing block) and ``aragog.jax.phase``
(``compute_fluxes``). Physics context: ../docs/Explanations/two_phase_flow.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from aragog.utilities import MIX_TAIL_END, MIX_TAIL_START, mixing_melt_fraction
from tests.conftest import EOS_DIR, entropy_eos_copy, needs_eos
from tests.test_entropy_bc5_jax_parity_smoke import _bc5_solver, _jax_rhs
from tests.test_entropy_solver_core_module_smoke import _build

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(60)]

KAPPA_C = 1.0  # fixed chemical eddy diffusivity [m^2/s] (eddy_diffusivity_chemical = -1)
# kappa_c is fixed on every node only at w = 0; at w > 0 it takes the logistic weight of the switch


def _solver(mixing=True, n_nodes=20):
    """A table solver with mixing on and a fixed chemical eddy diffusivity."""
    s = _build('quasi_steady', entropy_eos_copy(EOS_DIR), n_nodes=n_nodes)
    s.parameters.energy.mixing = mixing
    s.parameters.energy.eddy_diffusivity_chemical = -KAPPA_C
    s.parameters.energy.mlt_switch_width = 0.0
    s.initialize()
    return s


def _profile(s, g):
    """Cell entropies at the lever-rule fractions g of the solver's own phase boundaries."""
    eos = s.state.phase_staggered._eos
    p = np.asarray(s.state.phase_staggered.pressure, dtype=float).ravel()
    s_sol = np.asarray(eos.solidus_entropy(p)).ravel()
    s_liq = np.asarray(eos.liquidus_entropy(p)).ravel()
    return s_sol + np.asarray(g) * (s_liq - s_sol)


@pytest.mark.physics_invariant
def test_pure_melt_cells_exchange_no_mixing_flux():
    """Cells all at least 0.03 above the liquidus in gphi, with a nonzero entropy gradient
    at every face, give a mixing flux of exactly 0 at every face, and the right-hand side
    equals that of the same state with mixing off, bit for bit."""
    on, off = _solver(True), _solver(False)
    y = _profile(on, np.linspace(1.6, 1.03, on._n_stag))
    assert np.all(np.diff(y) != 0.0)
    f_on = np.asarray(on.dSdt(0.0, y)).ravel()
    jmix = np.asarray(on.state._jmix_heat).ravel()
    assert np.all(jmix == 0.0), jmix
    np.testing.assert_array_equal(f_on, np.asarray(off.dSdt(0.0, y)).ravel())


def _solid_profile(s):
    """Cell entropies at least 0.03 below the solidus in gphi, falling upward by 5 J/kg/K per
    cell."""
    n = s._n_stag
    return _profile(s, np.full(n, -0.03)).min() - 5.0 * np.arange(n)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('kappa_c_setting', [-KAPPA_C, 1.0])
def test_pure_solid_cells_exchange_no_mixing_flux(kappa_c_setting):
    """Cells all at least 0.03 below the solidus in gphi, with entropy falling upward by 5
    J/kg/K per cell (so the mixing-length kappa_c is not 0), give a mixing flux of exactly 0 at
    every face, with a fixed and with the mixing-length kappa_c, and the right-hand side equals
    that of the same state with mixing off, bit for bit."""
    on, off = _solver(True), _solver(False)
    for s in (on, off):
        s.parameters.energy.eddy_diffusivity_chemical = kappa_c_setting
        s.initialize()
    s_sol, y = _profile(on, np.zeros(on._n_stag)), _solid_profile(on)
    g = (y - s_sol) / (_profile(on, np.ones(on._n_stag)) - s_sol)
    assert np.all(g <= -0.03) and np.all(g > -1.0)
    f_on = np.asarray(on.dSdt(0.0, y)).ravel()
    assert np.all(np.asarray(on.state._kappac)[1:-1] > 0.0)
    jmix = np.asarray(on.state._jmix_heat).ravel()
    assert np.all(jmix == 0.0), jmix
    np.testing.assert_array_equal(f_on, np.asarray(off.dSdt(0.0, y)).ravel())


@pytest.mark.physics_invariant
def test_the_face_above_a_mush_carries_eq9_with_the_cell_fractions():
    """A liquid layer (gphi = 2) over a mush (gphi = 0.5): only the face between them carries
    a mixing flux (the liquid faces exactly 0, the mush faces 0 to the round-off of gphi).
    There Jmix = -kappa_c rho L (1 - phi_d) / dr, with the configured kappa_c, L from the EOS
    latent heat at the face pressure, phi_d the cell fraction below and dr the solver's own face
    spacing. A face fraction of the liquid side (gphi 1.25 at the face) would give no flux."""
    s = _solver()
    n = s._n_stag
    k = n // 2  # basic node between staggered k - 1 (mush) and k (liquid)
    g = np.where(np.arange(n) < k, 0.5, 2.0)
    s.dSdt(0.0, _profile(s, g))
    st = s.state
    jmix = np.asarray(st._jmix_heat).ravel()
    mesh = st._evaluator.mesh
    xi = np.asarray(mesh.staggered.mass_radii).ravel()
    dxidr = np.asarray(mesh.dxidr).ravel()
    rho = np.asarray(st._rho_basic_diag).ravel()
    p_basic = np.asarray(st.phase_basic.pressure, dtype=float).ravel()
    latent = float(np.asarray(st.phase_basic._eos.latent_heat(p_basic)).ravel()[k])
    expect = (
        -KAPPA_C
        * rho[k]
        * latent
        * (1.0 - mixing_melt_fraction(0.5))
        / (xi[k] - xi[k - 1])
        * dxidr[k]
    )
    assert expect < -1.0e3
    # The node temperature differs from T_fus = L / dS_fus here, so T in place of T_fus fails.
    assert (
        abs(np.asarray(st._T_basic_diag).ravel()[k] * st._dS_phase_basic[k] / latent - 1.0)
        > 1e-3
    )
    assert jmix[k] == pytest.approx(expect, rel=1e-12)
    assert np.all(jmix[k + 1 :] == 0.0), jmix[k + 1 :]
    assert np.all(np.abs(jmix[:k]) < 1e-12 * abs(expect)), jmix[:k]


@pytest.mark.physics_invariant
def test_the_jax_mixing_flux_is_zero_in_pure_melt_and_matches_numpy_in_a_mush():
    """On the JAX path a pure-melt and a pure-solid profile give the same right-hand side with
    mixing on and off, bit for bit; on profiles that cross the liquidus and the solidus, with a
    cell inside each cubic join, the 2 paths agree."""
    s = _bc5_solver('quasi_steady', t_surf=1445.0)
    s.parameters.energy.eddy_diffusivity_chemical = -KAPPA_C
    s.parameters.energy.mlt_switch_width = 0.0
    for y in (_profile(s, np.linspace(1.6, 1.03, s._n_stag)), _solid_profile(s)):
        s.parameters.energy.mixing = True
        s.initialize()
        f_on = _jax_rhs(s, y)
        s.parameters.energy.mixing = False
        s.initialize()
        np.testing.assert_array_equal(f_on, _jax_rhs(s, y))
    s.parameters.energy.mixing = True
    s.initialize()
    g_all = [
        np.linspace(lo, hi, s._n_stag)
        for lo, hi in ((0.3, 1.5), (-0.035, 0.045), (0.975, 1.055))
    ]
    assert any(np.any((g > -MIX_TAIL_END) & (g < -MIX_TAIL_START)) for g in g_all)
    assert any(np.any((g > 1.0 + MIX_TAIL_START) & (g < 1.0 + MIX_TAIL_END)) for g in g_all)
    for g in g_all:
        y = _profile(s, g)
        f_np = np.asarray(s.dSdt(0.0, y)).ravel()
        assert np.any(np.asarray(s.state._jmix_heat) != 0.0)
        np.testing.assert_allclose(_jax_rhs(s, y), f_np, rtol=1e-10)


def _parity_solver(cells=(0.0, 0.0), rheology=False, eddy_chem=-KAPPA_C, **energy):
    """The BC 5 table solver with mixing on, the given end cells, solid rheology, chemical
    eddy diffusivity and other energy settings."""
    from aragog.rheology import SolidRheologyParams

    s = _bc5_solver('quasi_steady', t_surf=1445.0, cells=cells)
    e = s.parameters.energy
    e.mixing, e.eddy_diffusivity_chemical = True, eddy_chem
    e.mlt_switch_width = 0.0 if eddy_chem < 0 else e.mlt_switch_width
    for key, value in energy.items():
        setattr(e, key, value)
    s.parameters.phase_solid.rheology = SolidRheologyParams(enabled=rheology)
    s.initialize()
    return s


@pytest.mark.physics_invariant
def test_the_jax_mixing_flux_matches_numpy_on_a_refined_cmb_cell():
    """With a 3000 m CMB cell under cells some 100 times thicker, the face spacing of the dphi/dr
    stencil differs from face to face; across the liquidus, the solidus and the mush the JAX
    and numpy right-hand sides agree, with a mixing flux at more than one face."""
    s = _parity_solver(cells=(3000.0, 'uniform'))
    dr = np.diff(np.ravel(s.state._evaluator.mesh.basic.radii))
    assert dr[0] == pytest.approx(3000.0, rel=1e-6) and dr.max() > 100.0 * dr[0]
    for lo, hi in ((0.3, 1.5), (-0.035, 0.045), (0.975, 1.055), (1.2, -0.2)):
        y = _profile(s, np.linspace(lo, hi, s._n_stag))
        f_np = np.asarray(s.dSdt(0.0, y)).ravel()
        assert np.count_nonzero(np.asarray(s.state._jmix_heat)) > 1
        np.testing.assert_allclose(_jax_rhs(s, y), f_np, rtol=1e-10)


@pytest.mark.physics_invariant
def test_solid_rheology_reaches_the_mixing_flux_through_the_mixing_length_kappa_c():
    """With solid rheology on and the mixing-length kappa_c, the viscosity of the solid changes
    kappa_c and so the mixing flux of a mush by more than 10 % against rheology off, and the
    JAX and numpy right-hand sides agree with rheology on."""
    on, off = _parity_solver(rheology=True, eddy_chem=1.0), _parity_solver(eddy_chem=1.0)
    for lo, hi in ((0.6, 0.2), (0.3, -0.1)):
        y = _profile(on, np.linspace(lo, hi, on._n_stag))
        f_on = np.asarray(on.dSdt(0.0, y)).ravel()
        j_on = np.asarray(on.state._jmix_heat).copy()
        off.dSdt(0.0, y)
        j_off = np.asarray(off.state._jmix_heat)
        assert np.abs(j_on - j_off).max() > 0.1 * np.abs(j_off).max() > 0.0
        np.testing.assert_allclose(_jax_rhs(on, y), f_on, rtol=1e-10)


@pytest.mark.physics_invariant
def test_the_phase_smoothing_does_not_act_on_the_mixing_flux():
    """On a profile across the liquidus the mixing flux is the same, bit for bit, with the tanh
    and the cubic Hermite phase smoothing, while the smoothed separation flux differs; with
    separation off the JAX path agrees with numpy under both."""
    jmix, jgrav = [], []
    for mode in ('tanh', 'cubic_hermite'):
        s = _parity_solver(phase_smoothing=mode, gravitational_separation=True)
        y = _profile(s, np.linspace(0.3, 1.5, s._n_stag))
        s.dSdt(0.0, y)
        jmix.append(np.asarray(s.state._jmix_heat).copy())
        jgrav.append(np.asarray(s.state._jgrav_heat).copy())
        s = _parity_solver(phase_smoothing=mode, gravitational_separation=False)
        f_np = np.asarray(s.dSdt(0.0, y)).ravel()
        assert np.all(np.asarray(s.state._jgrav_heat) == 0.0)
        np.testing.assert_allclose(_jax_rhs(s, y), f_np, rtol=1e-10)
    assert np.any(jmix[0] != 0.0) and np.any(jgrav[0] != jgrav[1])
    np.testing.assert_array_equal(jmix[0], jmix[1])


def test_the_cubic_hermite_separation_weight_clips_gphi_with_a_width_of_1e_3():
    """Under the cubic Hermite smoothing the bottom-up weight of the separation flux at each
    face is 16 c^2 (1 - c)^2, with c the smooth clip of width 1e-3 of gphi in the cell below."""
    y, heat = None, []
    for gate in (True, False):
        s = _parity_solver(
            phase_smoothing='cubic_hermite',
            gravitational_separation=True,
            bottom_up_grav_sep=gate,
        )
        y = _profile(s, np.linspace(-0.2, 1.2, s._n_stag)) if y is None else y
        s.dSdt(0.0, y)
        heat.append(np.asarray(s.state._jgrav_heat).copy())
    st = s.state
    g = ((st._entropy_staggered - st._S_sol_stag) / st._dS_phase_stag).ravel()[:-1]
    lo = 0.5 * (g + np.sqrt(g * g + 1e-6))
    c = 0.5 * (lo + 1.0 - np.sqrt((1.0 - lo) ** 2 + 1e-6))
    weight = 16.0 * c**2 * (1.0 - c) ** 2
    raw, on = heat[1][1:-1], heat[0][1:-1]
    m = raw != 0.0
    assert m.sum() >= 4 and np.any(np.abs(g[m]) < 0.05), (g, raw)
    np.testing.assert_allclose(on[m], raw[m] * weight[m], rtol=1e-12, atol=0.0)


@pytest.mark.physics_invariant
def test_the_jax_jacobian_through_both_joins_matches_a_finite_difference_of_numpy():
    """With cells in both cubic joins, in the mush and in pure melt and solid, jax.jacrev of the
    right-hand side equals a central difference of the numpy one, with mixing on and off. With
    kappa_c = 1e5 m^2/s the mixing part (on minus off) of each column that carries it, the 2
    join cells included, matches its finite difference to 1e-5 of the column."""
    jax = pytest.importorskip('jax')
    from tests.test_entropy_bc5_jax_parity_smoke import _jax_rhs_and_args

    g = np.array([-0.03, -0.015, 0.2, 0.5, 0.8, 1.005, 1.015, 1.03, 1.3])
    jac, fds = [], []
    for mixing in (True, False):
        s = _parity_solver(mixing=mixing, eddy_chem=-1.0e5)
        y = _profile(s, g)
        fn, args = _jax_rhs_and_args(s)
        jac.append(np.asarray(jax.jacrev(lambda v: fn(0.0, v, args))(jax.numpy.asarray(y))))
        fd = np.empty_like(jac[-1])
        for i in range(y.size):
            h = 1e-6 * abs(y[i])
            up, dn = y.copy(), y.copy()
            up[i], dn[i] = y[i] + h, y[i] - h
            fd[:, i] = (np.ravel(s.dSdt(0.0, up)) - np.ravel(s.dSdt(0.0, dn))) / (2 * h)
        np.testing.assert_allclose(jac[-1], fd, rtol=0, atol=1e-6 * np.abs(fd).max())
        fds.append(fd)
    mix, mix_fd = jac[0] - jac[1], fds[0] - fds[1]
    scale = np.abs(mix_fd).max(axis=0)
    cols = np.flatnonzero(scale > 1e-4 * scale.max())
    joins = np.flatnonzero((np.abs(g + 0.015) < 0.005) | (np.abs(g - 1.015) < 0.005))
    assert joins.size == 2 and set(joins) <= set(cols), (joins, cols)
    for c in cols:
        np.testing.assert_allclose(mix[:, c], mix_fd[:, c], rtol=0, atol=1e-5 * scale[c])


@pytest.mark.physics_invariant
def test_the_jax_mixing_flux_is_zero_at_both_ends_and_off_when_mixing_is_off():
    """On a JAX mush profile the mixing flux is zero at the CMB and the surface face and nonzero
    inside; with mixing off the heat flux is the mixing-on flux less the mixing flux."""
    jnp = pytest.importorskip('jax.numpy')
    eqx = pytest.importorskip('equinox')
    from aragog.jax.phase import compute_fluxes
    from tests.test_entropy_bc5_jax_parity_smoke import _jax_rhs_and_args

    s = _parity_solver()
    eos, params, mesh = _jax_rhs_and_args(s)[1][:3]
    y = jnp.asarray(_profile(s, np.linspace(0.2, 0.8, s._n_stag)))
    out = [
        compute_fluxes(y, 0.0, eos, eqx.tree_at(lambda p: p.mixing, params, m), mesh, 0.0 * y)
        for m in (True, False)
    ]
    jmix = np.asarray(out[0].jmix_heat)
    assert jmix[0] == 0.0 and jmix[-1] == 0.0
    assert np.all(jmix[1:-1] < 0.0), jmix
    hf_on, hf_off = (np.asarray(o.heat_flux) for o in out)
    np.testing.assert_allclose(hf_on - hf_off, jmix, rtol=0.0, atol=1e-13 * np.abs(hf_on).max())
