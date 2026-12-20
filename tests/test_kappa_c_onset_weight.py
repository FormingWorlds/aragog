"""The onset weight of the chemical eddy diffusivity kappa_c at a switch width w > 0.

With w > 0, kappa_c = eddy_diffusivity_chemical x kh_raw x r(u), r = s^2 (3 - 2 s), s = clip(-u, 0, 1),
u = (dS/dr) / w, where kh_raw is the mixing-length diffusivity before the thermal factor and the
floor; a negative eddy_diffusivity_chemical (constant mode) gives |eddy_diffusivity_chemical| on
every face.

Module under test: ``aragog.jax.phase.compute_mlt`` and ``aragog.solver.entropy_state``.
Physics context: ../docs/Explanations/mixing_length.md.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from aragog.jax.phase import PhaseParams, compute_mlt
from aragog.utilities import onset_ramp
from tests.conftest import needs_eos
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

W = 1.0e-8  # width of the smooth switch, the default
U = np.array([-40.0, -10.0, -2.0, -1.0, -0.7, -0.5, -0.2, -0.05, 0.0, 0.5, 2.0, 10.0, 35.0])
UNSTABLE = U < 0.0


def _weight(u):
    return onset_ramp(u * W, W)


def _mlt(g, edc, edt=1.0, surface_floor=True):
    """kappa_h and kappa_c of compute_mlt at face gradients g, floor 0, rheology off."""
    n = g.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, 0.6)), jnp.full(n, 1e-6)
    )
    p = PhaseParams(kappah_floor=0.0, eddy_diff_thermal=edt, eddy_diff_chemical=edc)
    return compute_mlt(g, ph, _mesh(n, ml=1e5), p, surface_floor=surface_floor)


def _jax(u, edc, edt=1.0, surface_floor=True):
    """kappa_h and kappa_c as arrays on faces at u = (dS/dr) / w."""
    return tuple(np.asarray(a) for a in _mlt(jnp.asarray(u * W), edc, edt, surface_floor))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edt', [1.0, 2.0, -4.0])
@pytest.mark.parametrize('edc', [1.0, 0.3])
def test_jax_kappa_c_is_kappa_h_times_the_onset_weight(edc, edt):
    """kappa_c / (eddy_diffusivity_chemical x kh_raw) = r(u) to 1e-12 on every unstable face, the
    CMB node included, for any eddy_diffusivity_thermal: kh_raw is kappa_h at a thermal factor of
    1, so the thermal factor does not reach kappa_c. A face with u >= 0 has kappa_c = 0."""
    kh_raw, _ = _jax(U, edc)
    _, kc = _jax(U, edc, edt)
    m = UNSTABLE
    np.testing.assert_allclose(kc[m] / (edc * kh_raw[m]), _weight(U[m]), rtol=1e-12)
    assert np.all(kc[~m] == 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface_floor', [True, False])
def test_jax_constant_mode_kappa_c_takes_no_weight(surface_floor):
    """A negative eddy_diffusivity_chemical gives kappa_c = |value| on every face, stable faces and
    the surface node (here at u = 0) included, also when the surface is held at its temperature."""
    u = np.append(U, 0.0)
    _, kc = _jax(u, -5.0, surface_floor=surface_floor)
    np.testing.assert_array_equal(kc, np.full(u.size, 5.0))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('edc', [1.0, -5.0])
def test_jax_kappa_c_derivative_in_the_band_matches_a_finite_difference(edc):
    """The diagonal of jax.jacrev of kappa_c in dS/dr (reverse mode, as the CVODE Jacobian) equals
    a central difference with a step of 1e-3 w at u = -5.25 to 4.75 (off the kinks of r'' at u = 0
    and -1; u = -0.25 lies in the ramp), to 1e-6 of its largest value; kappa_c of a face does not
    depend on another face. The constant mode has a zero Jacobian."""
    import jax

    def kc(g):
        return _mlt(g, edc)[1]

    g, h = jnp.asarray(np.linspace(-5.25, 4.75, 11) * W), 1e-3 * W
    jac = np.asarray(jax.jacrev(kc)(g))
    fd = (np.asarray(kc(g + h)) - np.asarray(kc(g - h))) / (2.0 * h)
    scale = np.max(np.abs(fd))
    np.testing.assert_allclose(np.diag(jac), fd, rtol=0.0, atol=1e-6 * scale)
    assert np.all(jac[~np.eye(11, dtype=bool)] == 0.0)
    assert (scale > 0.0) == (edc > 0.0) and np.all(np.diag(jac)[6:] == 0.0)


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
def test_numpy_kappa_c_is_kappa_h_times_the_onset_weight(edc, edt):
    """The same ratio on the NumPy state, with u taken from the state's own dS/dr and kh_raw from
    the same state at a thermal factor of 1."""
    u, kh_raw, _ = _numpy_state(U, edc)
    u2, _, kc = _numpy_state(U, edc, edt)
    m = slice(0, U.size)
    np.testing.assert_allclose(u[m], U, rtol=1e-3)
    np.testing.assert_array_equal(u2, u)
    unstable = u[m] < 0.0
    ratio = kc[m][unstable] / (edc * kh_raw[m][unstable])
    np.testing.assert_allclose(ratio, _weight(u[m][unstable]), rtol=1e-12)
    assert np.all(kc[m][~unstable] == 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('surface', [False, True])
def test_numpy_constant_mode_kappa_c_takes_no_weight(surface):
    """A negative eddy_diffusivity_chemical gives kappa_c = |value| on every face of the NumPy
    state, the surface node included when its temperature is held."""
    _, _, kc = _numpy_state(U, -5.0, surface=surface)
    np.testing.assert_array_equal(kc, np.full(kc.size, 5.0))


def _held_state(length):
    """Hold the surface of a direct state at its own temperature with length in metres."""
    from tests.test_cmb_eddy_diffusivity import _state, _update

    state, mesh = _state(kappah_floor=0.0, mixing_length=length)
    _update(state, mesh, [], 0.7)
    entropy = float(np.ravel(state._entropy_basic)[-1])
    temperature = float(np.ravel(state.phase_basic.temperature())[-1])
    state.set_surface_temperature(entropy, temperature, 50000.0)
    _update(state, mesh, [], 0.7)
    assert state._dSdr[-1] < 0
    return state, mesh


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@needs_eos
def test_surface_chemical_weight_is_independent_of_the_thermal_floor(validation_plot):
    """Compare EntropyState and compute_mlt against the cubic onset law at a held surface."""
    from tests.test_cmb_eddy_diffusivity import _mlt_inputs, _update

    state, mesh = _held_state(1.0e5)
    x = -state._dSdr[-1]
    u = np.linspace(0.05, 1.25, 25)
    numpy, jax = [], []
    for value in u:
        width = x / value
        state._mlt_switch_width = width
        _update(state, mesh, [], 0.7)
        props, geometry = _mlt_inputs(state)
        params = PhaseParams(mlt_switch_width=width, kappah_floor=0.0)
        kh, kc = compute_mlt(
            jnp.asarray(state._dSdr), props, geometry, params, surface_floor=False
        )
        np.testing.assert_allclose(state.eddy_diffusivity[-1], kh[-1], rtol=1.0e-12)
        assert kh[-1] > 0
        numpy.append(state._kappac[-1] / kh[-1])
        jax.append(kc[-1] / kh[-1])
    t = np.minimum(u, 1.0)
    expected = t * t * (3.0 - 2.0 * t)
    np.testing.assert_allclose(jax, expected, rtol=1.0e-12)
    np.testing.assert_allclose(numpy, expected, rtol=1.0e-12)
    validation_plot(lambda: _plot_weight(u, expected, numpy, jax), 'surface_chemical_weight')


def _plot_weight(u, expected, numpy, jax):
    """Plot the two weights against the imposed ratio of gradient to width."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(u, expected, label='Cubic law')
    ax.plot(u, numpy, 'o', fillstyle='none', label='NumPy')
    ax.plot(u, jax, '+', label='JAX')
    ax.set(xlabel='−(dS/dr) / w', ylabel='Chemical weight')
    legend = fig.legend(loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.canvas.draw()
    assert legend.get_window_extent().y1 < ax.get_tightbbox(fig.canvas.get_renderer()).y0
    return fig


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'length,width,chemical', [(0.0, W, 1.0), (1.0e5, 0.0, 1.0), (1.0e5, W, -5.0)]
)
@needs_eos
def test_held_surface_limits(length, width, chemical):
    """The surface has no thermal floor, and a negative factor sets a constant diffusivity."""
    from tests.test_cmb_eddy_diffusivity import _update

    state, mesh = _held_state(length)
    state._mlt_switch_width = width
    state._eddy_diff_chem = chemical
    state._kappah_floor = 1.0e6
    _update(state, mesh, [], 0.7)
    raw = state.eddy_diffusivity[-1]
    assert raw < 1.0e6
    assert state._kappac[-1] == pytest.approx(-chemical if chemical < 0 else raw)
    if not length:
        assert raw == 0.0


@needs_eos
@pytest.mark.physics_invariant
def test_stable_held_surface_has_no_scaled_diffusion():
    """A stable surface has no chemical mixing even with a finite mixing length."""
    from tests.test_cmb_eddy_diffusivity import _update

    state, mesh = _held_state(1.0e5)
    entropy, temperature, _ = state._surface_temperature_bc
    state.set_surface_temperature(entropy, temperature, 100.0)
    state._mlt_switch_width = W
    _update(state, mesh, [], 0.1)
    assert state._dSdr[-1] > 0
    assert state._kappac[-1] == 0.0


@needs_eos
@pytest.mark.physics_invariant
def test_held_surface_excludes_an_active_floor_but_keeps_half_weight():
    """A thermal floor above the raw value must leave chemical mixing unchanged."""
    from tests.test_cmb_eddy_diffusivity import _mlt_inputs, _update

    state, mesh = _held_state(1.0e5)
    width = -2.0 * state._dSdr[-1]
    state._mlt_switch_width = width
    state._kappah_floor = 1.0e6
    _update(state, mesh, [], 0.7)
    props, geometry = _mlt_inputs(state)
    params = PhaseParams(mlt_switch_width=width, kappah_floor=state._kappah_floor)
    args = jnp.asarray(state._dSdr), props, geometry, params
    floored, _ = compute_mlt(*args)
    raw, chemical = compute_mlt(*args, surface_floor=False)
    assert floored[-1] > raw[-1] > 0
    np.testing.assert_allclose(state.eddy_diffusivity[-1], raw[-1], rtol=1e-12)
    np.testing.assert_allclose([chemical[-1], state._kappac[-1]], raw[-1] / 2, rtol=1e-12)
