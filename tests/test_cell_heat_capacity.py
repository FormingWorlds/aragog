"""Mass weighting of the specific heat at zero duration."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.solver.entropy_solver import EntropySolver
from tests.test_entropy_solver_mantle_mass_closure import _build_mismatched_density_parameters

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture
def uniform_solver():
    """Solve with constant specific heat on cells that are heavier than the analytic structure."""
    params = _build_mismatched_density_parameters(end_time=0.0)
    solver = EntropySolver(params, entropy_eos=None)
    solver.initialize()
    solver.set_initial_entropy(3050.0)
    solver.solve()
    return solver


@pytest.mark.physics_invariant
def test_cell_mass_normalisation_at_zero_duration(uniform_solver):
    """The mean of a uniform specific heat equals the cell value for any positive mass."""
    out = uniform_solver.get_state()
    assert out.status == 0
    mesh = uniform_solver.evaluator.mesh
    structure = mesh.eos.get_cell_mass(mesh.basic.radii[[0, -1]]).item()
    cells = np.sum(out.mass_stag)
    assert cells > 1.2 * structure
    assert out.M_mantle == pytest.approx(cells, rel=1e-12)
    assert out.Cp_eff == pytest.approx(1000.0, rel=1e-12)
