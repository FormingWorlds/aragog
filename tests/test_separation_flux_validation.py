"""Validation of the separation flux on the real EOS tables: a cell exports only a phase that it
holds, on the numpy and on the JAX path.

Module under test: the separation flux of ``aragog.solver.entropy_state`` and
``aragog.jax.phase``. Physics context:
../docs/Explanations/two_phase_flow.md, ../docs/Validation/separation_flux.md.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from tests.conftest import entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _parity_solver, _profile

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(60)]

G_CELLS = (-1.0, -0.1, 0.0, 1e-9, 0.05, 0.3, 0.6, 0.8, 0.95, 1.0 - 1e-9, 1.0, 1.1, 2.0)


def _separation_solver(**energy):
    """The BC 5 table solver with separation on, mixing off and the drag of the mixture."""
    s = _parity_solver(gravitational_separation=True, mixing=False, **energy)
    s.parameters.phase_mixed.separation_viscosity = 'mixture'
    s.initialize()
    return s


def _mass_flux(s, g):
    """Separation mass flux [kg/m^2/s] at the interior faces for the cell positions ``g``."""
    s.dSdt(0.0, _profile(s, g))
    return np.asarray(s.state._mass_flux).ravel()[1:-1].copy()


def _missing_phase(j, below, above):
    """Faces whose flux ``j`` takes melt or crystals out of a cell that holds none: positive
    ``j`` takes melt from the cell below and crystals from the cell above, negative the reverse."""
    return ((j > 0) & ((below <= 0) | (above >= 1))) | ((j < 0) & ((above <= 0) | (below >= 1)))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_no_cell_exports_a_phase_that_it_does_not_hold():
    """Every pair of cell positions g from -1 (solid) to 2 (melt), in both orders, at every face
    pressure of an Earth-size column: the numpy flux is exactly 0 at a face where the phase that
    would leave a cell is missing there, some faces carry a flux, and the JAX flux equals the
    numpy one to 1e-12 of its largest value."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s = _separation_solver()
    n = s._n_stag
    pairs = [
        np.where(np.arange(n) % 2 == 0, a, b) for a, b in itertools.product(G_CELLS, repeat=2)
    ]
    flux = np.array([_mass_flux(s, g) for g in pairs])
    below, above = np.array(pairs)[:, :-1], np.array(pairs)[:, 1:]
    bad = _missing_phase(flux, below, above)
    assert not bad.any(), (bad.sum(), below[bad][:3], above[bad][:3], flux[bad][:3])
    assert flux.max() > 1e-6

    eos, params = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters)
    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    entropies = jax.numpy.asarray(np.array([_profile(s, g) for g in pairs]))
    zero = jax.numpy.zeros(n)
    on_jax = jax.jit(
        jax.vmap(lambda y: compute_fluxes(y, 0.0, eos, params, mesh, zero).mass_flux)
    )(entropies)
    np.testing.assert_allclose(
        np.asarray(on_jax)[:, 1:-1], flux, rtol=0, atol=1e-12 * np.abs(flux).max()
    )
