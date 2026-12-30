"""Separation heat in the entropy solver and its compiled flux function."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile
from tests.test_separation_subcell import _front_solver

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(120)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('subcell', [False, True])
def test_solver_columns(subcell):
    """Stop adverse heat transfer with either choice of melt fractions at a face."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    solver, _ = _front_solver(separation_subcell=subcell)
    mesh = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
    eos = entropy_eos_jax()
    y = _profile(solver, np.random.default_rng(42).uniform(0.18, 0.82, solver._n_stag))

    @jax.jit
    def flux(params):
        """Return the fluxes on a common entropy profile."""
        return compute_fluxes(y, 0.0, eos, params, mesh, np.zeros_like(y))

    results = []
    for enabled in (False, True, False):
        solver.parameters.energy.separation_follows_temperature = enabled
        solver.initialize()
        solver.dSdt(0.0, y)
        state = solver.state
        temp = np.ravel(state.phase_staggered.temperature())
        mass = state._mass_flux.copy()
        latent = np.ravel(state.phase_basic.latent_heat())
        params = PhaseParams.from_parameters(solver.parameters)
        assert params.separation_follows_temperature is enabled
        solver._check_jax_factory_width(params)
        compiled = flux(params)
        np.testing.assert_allclose(compiled.mass_flux, mass, rtol=1e-10, atol=0.0)
        np.testing.assert_array_equal(state.jgrav_heat, mass * latent)
        assert mass[0] == mass[-1] == 0.0 and np.any(mass)
        adverse = mass[1:-1] * np.diff(1 / temp) < 0
        assert bool(adverse.any()) is not enabled
        results.append((mass, np.asarray(compiled.heat_flux), params))
    raw, limited, repeat = results
    assert raw[0].tobytes() == repeat[0].tobytes()
    assert raw[1].tobytes() == repeat[1].tobytes()
    assert np.all(abs(limited[0]) <= abs(raw[0]))
    melt = np.ravel(solver.state.phase_staggered.melt_fraction())
    mean = (melt[:-1] + melt[1:]) / 2
    phase = solver.state.phase_staggered
    pressure = np.ravel(phase.pressure)
    solid, liquid = (
        phase._eos._lookup_at_phase_boundary('temperature', pressure, boundary)
        for boundary in ('solid', 'melt')
    )
    reference = abs(np.diff(solid) * (1 - mean) + np.diff(liquid) * mean)
    raw_mass = raw[0][1:-1]
    drive = -np.sign(raw_mass) * np.diff(temp)
    assert np.all(reference > 0)
    expected = raw_mass * np.clip(drive / reference, 0, 1)
    np.testing.assert_allclose(limited[0][1:-1], expected, rtol=1e-12, atol=0)

    np.testing.assert_allclose(
        limited[1] - raw[1],
        (limited[0] - raw[0]) * latent,
        rtol=1e-10,
        atol=16 * np.finfo(float).eps * max(abs(raw[1])),
    )
    with pytest.raises(ValueError, match='separation_follows_temperature'):
        solver._check_jax_factory_width(limited[2])


def test_factory_before_construction():
    """Allow a plain factory and check the law on the actual right-hand side."""
    from types import SimpleNamespace

    from aragog.jax.phase import PhaseParams

    solver, _ = _front_solver(separation_follows_temperature=True)
    params = PhaseParams.from_parameters(solver.parameters)

    def factory(scales, core_bc_mode):
        """Declare the selected phase parameters on the right-hand side."""
        return SimpleNamespace(phase_params=params), None

    solver.set_jax_cvode_factory(factory)
    assert solver._jax_cvode_factory is factory
    rhs, _ = factory(None, None)
    solver._check_jax_factory_width(rhs, require_melt_viscosity=True)
    rhs.separation_follows_temperature = False
    with pytest.raises(ValueError, match='separation_follows_temperature'):
        solver._check_jax_factory_width(rhs, require_melt_viscosity=True)
    del rhs.separation_follows_temperature
    with pytest.raises(ValueError, match='separation_follows_temperature'):
        solver._check_jax_factory_width(SimpleNamespace(), require_melt_viscosity=True)
    rhs.phase_params = SimpleNamespace(separation_follows_temperature=False)
    with pytest.raises(ValueError, match='separation_follows_temperature'):
        solver.set_jax_cvode_factory(rhs)


def test_reversal_warning_once(monkeypatch, caplog):
    """Report a reversed density contrast once across successive integrations."""
    import logging

    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    densities = EntropyPhaseEvaluator.phase_boundary_densities

    def dense_melt(phase):
        """Give the liquid the greater density on every face."""
        solid, liquid = densities(phase)
        return np.minimum(solid, liquid), np.maximum(solid, liquid)

    monkeypatch.setattr(EntropyPhaseEvaluator, 'phase_boundary_densities', dense_melt)
    with caplog.at_level(logging.WARNING):
        solver, _ = _front_solver(separation_follows_temperature=True)
        assert caplog.text.count('At half melt') == 1
        solver.reset()
    assert caplog.text.count('At half melt') == 1


@pytest.mark.physics_invariant
def test_energy_rate():
    """Compare the cell power with the divergence of separation heat in a short solve."""
    from aragog.solver.entropy_solver import SECS_PER_YEAR
    from tests.conftest import EOS_DIR, entropy_eos_copy
    from tests.test_entropy_solver_core_module_smoke import _build

    s = _build('energy_balance', entropy_eos_copy(EOS_DIR), n_nodes=12, end_time=1e-4)
    energy = s.parameters.energy
    energy.conduction = energy.convection = False
    energy.gravitational_separation = energy.separation_follows_temperature = True
    s.initialize()
    entropy = _profile(s, np.linspace(0.38, 0.66, s._n_stag))
    s.set_initial_entropy(entropy)
    rates = s.dSdt(0.0, s._S0)[: s._n_stag]
    temp = np.ravel(s.state.phase_staggered.temperature())
    storage = s._mass_flat * temp * rates / SECS_PER_YEAR
    power = s.state.jgrav_heat * s._area_flat
    assert power[0] == power[-1] == 0 and np.any(power)
    assert np.any(np.abs(np.diff(power)) > 1e-10 * abs(power).max())
    storage[0] -= s.state.heat_flux[0] * s._area_flat[0]
    storage[-1] += s.state.heat_flux[-1] * s._area_flat[-1]
    scale = abs(power).max()
    np.testing.assert_allclose(storage, -np.diff(power), rtol=0, atol=1e-10 * scale)
    assert abs(storage.sum()) <= 1e-10 * scale
    s.solve()
    result = s.get_state()
    heat = result.jgrav_b.ravel()
    assert np.any(result.S_final != entropy)
    assert heat[0] == heat[-1] == 0 and np.any(heat)
    temp = np.ravel(s.state.phase_staggered.temperature())
    assert np.all(heat[1:-1] * np.diff(1 / temp) >= 0)


@pytest.mark.physics_invariant
def test_temperature_at_a_freezing_front():
    """The cell temperatures can halt a flux permitted by the melt fractions at a front."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s, entropy = _front_solver()
    s.dSdt(0.0, entropy)
    assert s.state._mass_flux[10] > 0
    s.parameters.energy.separation_follows_temperature = True
    s.initialize()

    def mass_flux(y):
        """Return the NumPy mass flux in kg/m²/s for cell entropies in J/kg/K."""
        s.dSdt(0.0, y)
        return s.state._mass_flux.copy()

    flux = mass_flux(entropy)
    temp = np.ravel(s.state.phase_staggered.temperature())
    assert temp[9] < temp[10] and flux[10] == 0 and np.any(flux)
    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    params = PhaseParams.from_parameters(s.parameters)
    eos = entropy_eos_jax()

    def compiled(y):
        """Return the JAX mass flux on the same mesh in kg/m²/s."""
        return compute_fluxes(y, 0.0, eos, params, mesh, np.zeros_like(entropy)).mass_flux

    slopes = np.asarray(jax.jit(jax.jacrev(compiled))(entropy))
    assert np.any(slopes) and np.all(slopes[10] == 0)
    steps = 1e-3 * np.eye(entropy.size)
    central = [(mass_flux(entropy + d) - mass_flux(entropy - d)) / 2e-3 for d in steps]
    np.testing.assert_allclose(slopes, np.transpose(central), atol=1e-4 * abs(slopes).max())


@pytest.mark.physics_invariant
def test_invalid_separation_update(monkeypatch):
    """Refuse excess mass and a reversed heat flux before either enters the energy budget."""
    from aragog.solver import entropy_state

    solver, entropy = _front_solver(separation_follows_temperature=True)
    state = solver.state
    assert np.any(state._mass_flux)
    with monkeypatch.context() as patch:
        patch.setattr(entropy_state, 'temperature_limited_flux', lambda raw, *args: 2 * raw)
        with pytest.raises(ValueError, match='Invalid separation mass flux'):
            solver.dSdt(0.0, entropy)
    flux = state._separation_flux
    monkeypatch.setattr(state, '_separation_flux', lambda eta: -flux(eta))
    with pytest.raises(ValueError, match='hotter cell'):
        solver.dSdt(0.0, entropy)
