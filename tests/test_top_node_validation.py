"""Validation of the surface temperature above a stable layer, against closed cases."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import Julian_year

from aragog.solver.entropy_solver import EntropySolver

from .conftest import EOS_DIR, entropy_eos_copy, needs_eos
from .test_phi_step_cap_armed_smoke import _build_mushy_parameters

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300)]

S_0 = 3300.0  # entropy of the column at the start [J/kg/K]; mush at the surface pressure
RATE = 5.0e-3  # fall of the entropy below the top cell [J/kg/K/yr]


def _cooled_below(eos, years):
    """A CVODE call in which the top cell exchanges no heat and every cell below it loses heat at
    ``RATE``: no surface flux, no conduction, and no convection through the stable top face."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=24, end_time=years)
    p.boundary_conditions.outer_boundary_condition = 4
    p.boundary_conditions.outer_boundary_value = 0.0
    p.energy.conduction, p.energy.phi_step_cap, p.energy.tidal = False, 0.0, True
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    sink = -RATE / Julian_year * np.ravel(eos.temperature(s._P_stag_flat, np.full(23, S_0)))
    sink[-1] = 0.0
    p.energy.tidal_array = sink  # [W/kg]
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(np.full(23, S_0))
    s.solve()
    return s, s.get_state()


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_surface_keeps_its_temperature_while_the_cell_below_cools():
    """At fixed pressure dT = (T / c_p) dS, so a top cell of constant entropy has a constant
    surface temperature, whatever happens below it. The extrapolation of the top 2 cells to the
    surface warms it by D T / c_p with D the half step, 0.85 K after 2000 yr."""
    eos = entropy_eos_copy(EOS_DIR)
    for years in (500.0, 1000.0, 1500.0, 2000.0):
        s, out = _cooled_below(eos, years)
        mesh, S = s.evaluator.mesh, np.asarray(out.S_final)
        P = float(np.ravel(mesh.basic_pressure)[-1])
        T_0, c_p = (float(np.ravel(f(P, S_0))[0]) for f in (eos.temperature, eos.heat_capacity))
        D = 0.5 * mesh.top_ratio * (S[-1] - S[-2])
        assert S[-1] == pytest.approx(S_0, abs=1e-6)
        assert S[-2] == pytest.approx(S_0 - RATE * years, rel=1e-2 * RATE * years / S_0)
        assert out.T_magma == pytest.approx(T_0, abs=1e-3)
        # The extrapolated surface misses the target by D T / c_p.
        warm = float(np.ravel(eos.temperature(P, S[-1] + D))[0]) - T_0
        assert warm == pytest.approx(D * T_0 / c_p, rel=0.01) and warm > 100 * 1e-3
