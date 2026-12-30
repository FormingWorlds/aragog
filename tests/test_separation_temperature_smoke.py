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
