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
        """Return the eddy diffusivity [m^2/s] and the mass flux [kg/m^2/s]."""
        result = compute_fluxes(y, 0.0, eos, params, mesh, np.zeros_like(entropy))
        return result.eddy_diffusivity, result.mass_flux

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
        eddy, mass = flux(params, entropy)
        np.testing.assert_allclose(eddy, solver.state.eddy_diffusivity, rtol=1e-10, atol=0)
        np.testing.assert_allclose(mass, solver.state._mass_flux, rtol=1e-10, atol=0)
        phase = solver.state.phase_basic
        results.append((np.asarray(eddy), np.asarray(mass), phase.heat_capacity().copy()))
    mean, local, repeat = results
    assert np.max(abs(mean[0] - local[0])) > 0.01 * np.max(mean[0])
    for first, last in zip(mean, repeat, strict=True):
        assert first.tobytes() == last.tobytes()
    for first, second in zip(mean[1:], local[1:], strict=True):
        assert first.tobytes() == second.tobytes()


@pytest.mark.physics_invariant
def test_cvode_program_follows_buoyancy():
    """Compare two compiled laws, then repeat mean with the cached right-hand side."""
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
