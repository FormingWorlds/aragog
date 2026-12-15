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

from aragog.jax.phase import PhaseParams, compute_mlt
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

W = 1.0e-8  # opt-in width of the smooth switch
U = np.array([-40.0, -10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 5.0, 6.8, 10.0, 13.9, 20.0, 35.0])


def _mlt(g, edc, edt=1.0, surface_floor=True):
    """kappa_h and kappa_c of compute_mlt at face gradients g, floor 0, rheology off."""
    n = g.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, 0.6)), jnp.full(n, 1e-6)
    )
    p = PhaseParams(
        kappah_floor=0.0, mlt_switch_width=W, eddy_diff_thermal=edt, eddy_diff_chemical=edc
    )
    return compute_mlt(g, ph, _mesh(n, ml=1e5), p, surface_floor=surface_floor)


def _jax(u, edc, edt=1.0, surface_floor=True):
    """kappa_h and kappa_c as arrays on faces at u = (dS/dr) / w."""
    return tuple(np.asarray(a) for a in _mlt(jnp.asarray(u * W), edc, edt, surface_floor))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edt', [1.0, 2.0, -4.0])
@pytest.mark.parametrize('edc', [1.0, 0.3])
def test_jax_kappa_c_is_kappa_h_times_the_logistic_weight(edc, edt):
    """kappa_c / (eddy_diffusivity_chemical x kh_raw) = 1 / (1 + e^u) to 1e-12 on every face but
    the CMB node (it takes the kappa_h of node 1), for any eddy_diffusivity_thermal: kh_raw is
    kappa_h at a thermal factor of 1, so the thermal factor does not reach kappa_c."""
    kh_raw, _ = _jax(U, edc)
    _, kc = _jax(U, edc, edt)
    np.testing.assert_allclose(kc[1:] / (edc * kh_raw[1:]), expit(-U[1:]), rtol=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_floor', [True, False])
def test_jax_constant_mode_kappa_c_takes_the_logistic_weight(surface_floor):
    """A negative eddy_diffusivity_chemical gives kappa_c = |value| x 1 / (1 + e^u) on every face,
    the surface node (here at u = 0, weight 0.5) included when the surface is held at its
    temperature (no floor there)."""
    u = np.append(U, 0.0)
    _, kc = _jax(u, -5.0, surface_floor=surface_floor)
    np.testing.assert_allclose(kc, 5.0 * expit(-u), rtol=1e-12, atol=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edc', [1.0, -5.0])
def test_jax_kappa_c_derivative_in_the_band_matches_a_finite_difference(edc):
    """The diagonal of jax.jacrev of kappa_c in dS/dr (reverse mode, as the CVODE Jacobian) equals
    a central difference with a step of 1e-3 w, for u from -5 to 5, to 1e-6 of its largest value;
    kappa_c of a face does not depend on another face."""
    import jax

    def kc(g):
        return _mlt(g, edc)[1]

    g, h = jnp.asarray(np.linspace(-5.0, 5.0, 11) * W), 1e-3 * W
    jac = np.asarray(jax.jacrev(kc)(g))
    fd = (np.asarray(kc(g + h)) - np.asarray(kc(g - h))) / (2.0 * h)
    scale = np.max(np.abs(fd))
    np.testing.assert_allclose(np.diag(jac), fd, rtol=0.0, atol=1e-6 * scale)
    assert scale > 0.0 and np.all(jac[~np.eye(11, dtype=bool)] == 0.0)


def _numpy_state(u, edc, edt=1.0, surface=False):
    """NumPy state on the 40-node constant-property mesh, floor 0, faces 1..u.size at u, the rest
    at dS/dr = -1e-3; returns u, kappa_h and kappa_c on all faces from 1 (the surface node is the
    last; with ``surface`` its temperature is held)."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=40)
    p.energy.kappah_floor = 0.0
    p.energy.eddy_diffusivity_thermal = edt
    p.energy.eddy_diffusivity_chemical = edc
    p.energy.mlt_switch_width = W
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    rs = np.asarray(s._r_stag_flat)
    g = np.concatenate([u * W, np.full(rs.size - 1 - u.size, -1.0e-3)])
    y = 3000.0 + np.concatenate([[0.0], np.cumsum(g * np.diff(rs))])
    s._dSdt_single(0.0, y)
    st = s.state
    if surface:
        s_b, t_b = np.ravel(st._entropy_basic)[-1], np.ravel(st.phase_basic.temperature())[-1]
        st.set_surface_temperature(float(s_b), float(t_b), 1.0)
        s._dSdt_single(0.0, y)
    return (
        np.ravel(st._dSdr)[1:] / W,
        np.ravel(st._eddy_diffusivity)[1:],
        np.ravel(st._kappac)[1:],
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edt', [1.0, 2.0, -4.0])
@pytest.mark.parametrize('edc', [1.0, 0.3])
def test_numpy_kappa_c_is_kappa_h_times_the_logistic_weight(edc, edt):
    """The same ratio on the NumPy state, with u taken from the state's own dS/dr and kh_raw from
    the same state at a thermal factor of 1."""
    u, kh_raw, _ = _numpy_state(U, edc)
    u2, _, kc = _numpy_state(U, edc, edt)
    m = slice(0, U.size)
    np.testing.assert_allclose(u[m], U, rtol=1e-3)
    np.testing.assert_array_equal(u2, u)
    np.testing.assert_allclose(kc[m] / (edc * kh_raw[m]), expit(-u[m]), rtol=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface', [False, True])
def test_numpy_constant_mode_kappa_c_takes_the_logistic_weight(surface):
    """A negative eddy_diffusivity_chemical gives kappa_c = |value| x 1 / (1 + e^u) on the NumPy
    state, the surface node included when its temperature is held (the floor rule there does not
    act on kappa_c)."""
    u, _, kc = _numpy_state(U, -5.0, surface=surface)
    np.testing.assert_allclose(kc, 5.0 * expit(-u), rtol=1e-12, atol=0.0)
    assert kc[-1] > 1.0


@pytest.mark.physics_invariant
def test_default_phase_params_take_the_kappa_c_weight():
    """PhaseParams without a width give kappa_c = eddy_diffusivity_chemical x kh_raw x f(u) at w = 1e-8."""
    g = jnp.asarray(U * W)
    n = g.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, 0.6)), jnp.full(n, 1e-6)
    )
    p = PhaseParams(kappah_floor=0.0, eddy_diff_thermal=1.0, eddy_diff_chemical=0.3)
    kh_raw, kc = (np.asarray(a) for a in compute_mlt(g, ph, _mesh(n, ml=1e5), p))
    np.testing.assert_allclose(kc[1:] / (0.3 * kh_raw[1:]), expit(-U[1:]), rtol=1e-12)
