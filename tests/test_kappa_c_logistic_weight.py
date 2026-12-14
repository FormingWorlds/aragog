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
