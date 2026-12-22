"""Entropy gradients at the two boundary faces in aragog.jax.phase and EntropyState."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from aragog.jax.phase import (
    MeshArrays,
    PhaseParams,
    compute_fluxes,
    entropy_at_basic_nodes,
    evaluate_phase,
)
from aragog.jax.solver import dSdt_energy_balance
from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import entropy_eos_jax, needs_eos
from tests.test_cmb_closure_ledger import _jax_args, _profile, _solver
from tests.test_cmb_eddy_diffusivity import _eos
from tests.test_entropy_solver_integration import _build_parameters

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(180)]


def _assert_end_metrics_differ(mesh):
    """Require d(xi)/dr at each end face to differ from the one next to it."""
    metric = np.ravel(mesh.dxidr)
    assert np.all(abs(metric[[0, -1]] / metric[[1, -2]] - 1) > 1e-4)


def _face_phase(solver, entropy):
    """The JAX mesh, phase parameters and phase at the basic nodes, from the entropy alone."""
    mesh = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
    params = PhaseParams.from_parameters(solver.parameters)
    face = entropy_at_basic_nodes(mesh, jnp.asarray(entropy))
    return mesh, params, evaluate_phase(entropy_eos_jax(), params, mesh.P_basic, face)


def _conductive_gradient(solver, entropy):
    """Recover dS/dr [J/(kg K m)] from the conductive flux before the boundary flux is set."""
    mesh, params, phase = _face_phase(solver, entropy)
    y = jnp.asarray(entropy)
    out = compute_fluxes(y, 0.0, entropy_eos_jax(), params, mesh, jnp.zeros_like(y))
    assert np.min(phase.heat_capacity) > 100.0
    dtdr = -out.heat_flux / phase.thermal_conductivity
    return np.asarray(
        (dtdr - phase.dTdPs * mesh.dP_dr_basic) * phase.heat_capacity / phase.temperature
    )


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('inner', [1, 3])
@pytest.mark.parametrize('mass', [False, True])
def test_face_gradient_matches_the_chain_rule(inner, mass, request):
    """Check both solvers against the chain rule in model.md, with Fourier flux (Bower et al. 2018, Eq. 11)."""
    p = _build_parameters(
        n_nodes=11,
        inner_boundary_condition=inner,
        inner_boundary_value=4000.0 if inner == 3 else 0.0,
    )
    p.mesh.mass_coordinates = mass
    p.energy.convection = False
    s = EntropySolver(p, entropy_eos=_eos())
    s.initialize()
    entropy = _profile(s, _eos(), 0.9).mean() - 20.0 * np.arange(s._n_stag)
    if inner == 1:
        # Distinguish each boundary difference from the next one inwards.
        entropy[0] += 5.0
        entropy[-1] -= 10.0
    s.set_initial_entropy(entropy)
    s._dSdt_single(0.0, entropy)
    mesh = s.evaluator.mesh
    slope = np.diff(entropy) / np.diff(np.ravel(mesh.staggered.mass_radii))
    expected = np.pad(slope, 1, mode='edge') * np.ravel(mesh.dxidr)
    numpy = np.ravel(s.state._dSdr)
    jax = _conductive_gradient(s, entropy)
    if mass:
        _assert_end_metrics_differ(mesh)
    np.testing.assert_allclose(numpy, expected, rtol=1e-12, atol=0)
    np.testing.assert_allclose(jax, expected, rtol=1e-12, atol=0)
    if inner == 3:
        _check_core_flux(s, entropy, expected[0])
    if mass and inner == 3:
        validation_plot = request.getfixturevalue('validation_plot')
        validation_plot(lambda: _plot(expected, numpy, jax), 'entropy_end_faces')


def _check_core_flux(solver, entropy, gradient):
    """Compare the core flux [W/m^2] of the solver with Fourier's law, for two temperatures.

    The reference takes the phase at the core face from the entropy alone, so a core temperature
    set from ``inner_boundary_value`` changes the flux and not the reference.
    """
    mesh, _, phase = _face_phase(solver, entropy)
    slope = phase.dTdPs * mesh.dP_dr_basic + phase.temperature / phase.heat_capacity * gradient
    fourier = float(-(phase.thermal_conductivity * slope)[0])
    assert abs(fourier) > 1e-4
    for value in (4000.0, 3000.0):
        solver.parameters.boundary_conditions.inner_boundary_value = value
        solver.initialize()
        solver._dSdt_single(0.0, entropy)
        flux = np.ravel(solver.state.heat_flux)[0]
        np.testing.assert_allclose(flux, fourier, rtol=1e-10, atol=0)


def _plot(expected, numpy, jax):
    """Compare the gradient magnitudes on the 11 faces."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.semilogy(-expected, label='Chain rule')
    ax.plot(-numpy, 'o', fillstyle='none', label='NumPy')
    ax.plot(-jax, '+', label='JAX')
    ax.set(xlabel='Face index from the core', ylabel='−dS/dr [J/(kg K m)]')
    legend = fig.legend(loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.canvas.draw()
    assert legend.get_window_extent().y1 < ax.get_tightbbox(fig.canvas.get_renderer()).y0
    return fig


@pytest.mark.physics_invariant
@pytest.mark.parametrize('outer', [1, 4])
def test_prescribed_core_gradient_and_surface_flux_ignore_end_slopes(outer):
    """With a core slope in the state and a surface flux law, the rates agree bit for bit."""
    solver = _solver(0.9)
    args = list(_jax_args(solver))
    args[3] = dataclasses.replace(args[3], outer_bc_type=outer, outer_bc_value=300.0)
    state = jnp.asarray(solver._S0)
    rates = dSdt_energy_balance(0.0, state, tuple(args))
    assert np.all(np.isfinite(rates))
    _assert_end_metrics_differ(solver.evaluator.mesh)
    args[2] = dataclasses.replace(args[2], end_gradient_factors=None)
    adjacent = dSdt_energy_balance(0.0, state, tuple(args))
    assert np.asarray(rates).tobytes() == np.asarray(adjacent).tobytes()
