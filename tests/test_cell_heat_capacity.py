"""Specific heat at zero duration, with and without the denominator floor."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.solver.entropy_solver import EntropySolver
from tests.test_entropy_solver_mantle_mass_closure import _build_mismatched_density_parameters

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('below_floor', [False, True])
def test_cell_mass_normalisation_at_zero_duration(below_floor):
    """The denominator is the sum of cell masses in kg, with a minimum of 1 kg."""
    params = _build_mismatched_density_parameters(end_time=0.0)
    if below_floor:
        # A centimetre-scale shell tests the numerical floor only.
        params.mesh.mass_coordinates = False
        params.mesh.inner_radius = 0.015
        params.mesh.outer_radius = 0.03
    solver = EntropySolver(params, entropy_eos=None)
    solver.initialize()
    solver.set_initial_entropy(3050.0)
    solver.solve()
    out = solver.get_state()
    assert out.status == 0
    mass = np.sum(out.mass_stag)
    if below_floor:
        assert 0 < mass < 1
        assert out.Cp_eff == pytest.approx(1000.0 * mass, rel=1e-12)
    else:
        assert mass > 1.001 * out.M_mantle
        assert out.Cp_eff == pytest.approx(1000.0, rel=1e-12)
