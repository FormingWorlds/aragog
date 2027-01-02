"""Buoyancy in the entropy solver and in compiled fluxes on a common mesh."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile
from tests.test_separation_subcell import _front_solver

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(120)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('follow', [False, True])
def test_compiled_mush_law(follow):
    """Switch laws in one process and refuse an incompatible compiled right-hand side."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    solver, _ = _front_solver(separation_follows_temperature=follow)
    mesh = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
    eos = entropy_eos_jax()
    entropy = _profile(solver, np.linspace(0.9, 0.1, solver._n_stag))

    @jax.jit
    def flux(params, y):
        """Return the eddy diffusivity [m^2/s] and the separation heat flux [W/m²]."""
        result = compute_fluxes(y, 0.0, eos, params, mesh, np.zeros_like(entropy))
        return result.eddy_diffusivity, result.jgrav_heat

    previous = None
    results = []
    for mode in ('mean', 'local', 'mean'):
        solver.parameters.phase_mixed.mush_buoyancy = mode
        solver.initialize()
        solver.dSdt(0.0, entropy)
        params = PhaseParams.from_parameters(solver.parameters)
        assert params.mush_buoyancy == mode
        assert params.separation_follows_temperature is follow
        solver._check_jax_factory_width(params, require_melt_viscosity=True)
        if previous is not None:
            with pytest.raises(ValueError, match='mush_buoyancy'):
                solver._check_jax_factory_width(SimpleNamespace(phase_params=previous))
        legacy = SimpleNamespace(separation_follows_temperature=follow)
        if mode == 'local':
            with pytest.raises(ValueError, match='mush_buoyancy'):
                solver._check_jax_factory_width(legacy, require_melt_viscosity=True)
        else:
            solver._check_jax_factory_width(legacy, require_melt_viscosity=True)
        previous = params
        eddy, heat = flux(params, entropy)
        np.testing.assert_allclose(eddy, solver.state.eddy_diffusivity, rtol=1e-10, atol=0)
        np.testing.assert_allclose(heat, solver.state.jgrav_heat, rtol=1e-10, atol=0)
        phase = solver.state.phase_basic
        results.append((np.asarray(eddy), np.asarray(heat), phase.heat_capacity().copy()))
    mean, local, repeat = results
    assert np.max(abs(mean[0] - local[0])) > 0.01 * np.max(mean[0])
    for first, last in zip(mean, repeat, strict=True):
        assert first.tobytes() == last.tobytes()
    for first, second in zip(mean[1:], local[1:], strict=True):
        assert first.tobytes() == second.tobytes()


@pytest.mark.physics_invariant
def test_cvode_program_follows_buoyancy():
    """Compare two compiled laws, then check that a repeat of mean gives identical arrays."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams
    from tests.test_cvode_jax_programs import _evaluate

    eos = entropy_eos_jax()
    results = [
        _evaluate('quasi_steady', eos, params)
        for params in (
            PhaseParams(),
            PhaseParams(mush_buoyancy='local'),
            PhaseParams(mush_buoyancy='mean'),
        )
    ]
    for mean, local, repeat in zip(*results, strict=True):
        assert np.isfinite(local).all()
        assert mean.tobytes() == repeat.tobytes()
        assert not np.allclose(local, mean, rtol=1e-4, atol=0)


@pytest.mark.physics_invariant
def test_flow_and_conduction_read_different_heat_capacities():
    """Compare flow and conduction with the two heat capacities exchanged one at a time."""
    jax = pytest.importorskip('jax')
    jnp = jax.numpy
    from aragog.jax.phase import (
        MeshArrays,
        PhaseParams,
        compute_fluxes,
        compute_mlt,
        evaluate_phase,
    )

    solver, _ = _front_solver()
    solver.parameters.phase_mixed.mush_buoyancy = 'local'
    solver.initialize()
    profile = _profile(solver, np.linspace(0.9, 0.1, solver._n_stag))
    solver.dSdt(0.0, profile)
    state = solver.state
    mesh = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
    params = PhaseParams.from_parameters(solver.parameters)
    phase = evaluate_phase(
        entropy_eos_jax(), params, mesh.P_basic, jnp.asarray(state.entropy_basic).ravel()
    )
    gradient = jnp.asarray(state.dSdr)
    reference = PhaseParams.from_parameters(solver.parameters, mush_buoyancy='mean')
    prescribed = phase._replace(heat_capacity=phase.flow_heat_capacity)
    expected, _ = compute_mlt(gradient, prescribed, mesh, reference)
    wrong, _ = compute_mlt(gradient, phase, mesh, reference)
    assert not np.allclose(expected, wrong, rtol=0.01, atol=0)
    np.testing.assert_allclose(state.eddy_diffusivity, expected, rtol=1e-10, atol=0)
    np.testing.assert_allclose(
        compute_mlt(gradient, phase, mesh, params)[0], expected, rtol=1e-10, atol=0
    )
    adiabatic = phase.dTdPs * mesh.dP_dr_basic
    conductive = -phase.thermal_conductivity * (
        adiabatic + phase.temperature / phase.heat_capacity * gradient
    )
    np.testing.assert_allclose(state.jcond, conductive, rtol=1e-10, atol=1e-14)
    wrong = -phase.thermal_conductivity * (
        adiabatic + phase.temperature / phase.flow_heat_capacity * gradient
    )

    conduction = PhaseParams.from_parameters(
        solver.parameters, convection=False, grav_sep=False, mixing=False, conduction=True
    )

    eos = entropy_eos_jax()

    @jax.jit
    def heat(entropy):
        """Return the conductive heat flux [W/m²] at the faces."""
        return compute_fluxes(
            entropy, 0.0, eos, conduction, mesh, jnp.zeros_like(entropy)
        ).heat_flux

    # The boundary conditions supply their own gradients on the two outer faces.
    assert not np.allclose(conductive[1:-1], wrong[1:-1], rtol=0.01, atol=0)
    np.testing.assert_allclose(
        heat(profile)[1:-1],
        conductive[1:-1],
        rtol=1e-10,
        atol=1e-14,
    )
    with pytest.raises(ValueError, match='flow_heat_capacity'):
        compute_mlt(gradient, phase._replace(flow_heat_capacity=None), mesh, params)


@pytest.mark.physics_invariant
def test_adiabat_at_fixed_surface_temperature():
    """Use the local volume derivative in the surface adiabat at fixed temperature."""
    jnp = pytest.importorskip('jax.numpy')
    from aragog.jax.phase import (
        MeshArrays,
        PhaseParams,
        _matched_surface_gradient,
        evaluate_phase,
    )
    from tests.test_entropy_bc5_jax_parity_smoke import _bc5_solver

    solver = _bc5_solver('quasi_steady', t_surf=1500.0, smooth=0.01)
    solver.parameters.phase_mixed.mush_buoyancy = 'local'
    solver.initialize()
    solver.dSdt(0.0, np.asarray(solver._S0))
    _, target, half = solver.surface_temperature_bc
    state = solver.state
    mesh = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
    params = PhaseParams.from_parameters(solver.parameters)
    phase = evaluate_phase(
        entropy_eos_jax(), params, mesh.P_basic, jnp.asarray(state.entropy_basic).ravel()
    )
    top = float(np.ravel(state.phase_staggered.temperature())[-1])

    def surface(values):
        """Read the value on the surface face."""
        return float(values[-1])

    assert 0.01 < surface(phase.melt_fraction) < 0.99
    cp = surface(phase.heat_capacity)
    temperature = surface(phase.temperature)
    assert temperature == pytest.approx(target, rel=1e-6)
    dtdr = (temperature - top) / half
    expected = cp / temperature * (dtdr - surface(phase.dTdPs * mesh.dP_dr_basic))
    assert state.dSdr[-1] == pytest.approx(expected, rel=1e-9, abs=1e-14)
    actual = _matched_surface_gradient(
        jnp.zeros_like(phase.temperature), half, top, phase, mesh
    )
    assert surface(actual) == pytest.approx(expected, rel=1e-9, abs=1e-14)
    assert cp != pytest.approx(surface(phase.flow_heat_capacity), rel=1e-3)
