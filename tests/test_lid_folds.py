"""Loss of a stable lid cover with a prescribed change of basal supply."""

from __future__ import annotations

import numpy as np
import pytest

from aragog import surface_lid as lid
from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

F, G = 1.95, 200.0
DURATION = 1.0e-8


def _ramp(monkeypatch, method, supply, depth=0.08):
    """Prescribe the basal flux in units of F, as a function of elapsed time fraction.

    Use a short interval [yr] to keep the layer close to the initial linear profile.
    The actual rates advance the entropy, thickness and heat.
    """
    s = _solver(
        entropy_eos_copy(EOS_DIR),
        outer=4,
        F_atm=F,
        thin=True,
        end=DURATION,
        lid_delta_on=0.02,
        surface_temperature=1400.0,
        open_skin_conductance=G,
        open_lid_flux=0.0,
        open_lid_conductance=0.0,
        open_surface_slope=0.5,
    )
    s.parameters.energy.solver_method = method
    s.parameters.energy.phase_boundary_cap = 'off'
    base = s._lid_T_sol
    s.parameters.boundary_conditions.surface_temperature = base - F / G
    s.set_initial_lid(depth, depth * s._lid_hv.profile_heat(0.0, base - 1.0, base))
    s.set_initial_entropy(s._lid_S_sol + 6.3)
    rhs = s._dSdt_single
    fraction = 0.0

    def timed(t, y):
        """Set the time of the external supply before each evaluation."""
        nonlocal fraction
        fraction = t / DURATION
        return rhs(t, y)

    monkeypatch.setattr(lid, 'mush_base_flux', lambda *args: F * supply(fraction))
    monkeypatch.setattr(s, '_dSdt_single', timed)
    return s


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize('method', ['cvode', 'radau'])
@pytest.mark.parametrize('side,ratio', [(-1, 1.374925289), (1, 2.463779591)])
def test_fold_keeps_the_thermal_state_and_both_flux_samples(monkeypatch, method, side, ratio):
    """An 80 mm layer reaches an extremum of the inverse supply law in either direction."""
    s = _ramp(monkeypatch, method, lambda u: 2 + side * (2 * u - 1))
    s.solve()
    sol = s.solution
    assert sol.status == 0
    assert sol.t[-1] == pytest.approx(DURATION, rel=1e-10, abs=0)
    (event,) = sol.lid_events
    t, before, after = event
    assert 2 + side * (2 * t / DURATION - 1) == pytest.approx(ratio, abs=2e-4)
    assert side * (before - after) > 0.8
    times, states = sol.energy_trace
    i, j = np.flatnonzero(times == t)
    assert j == i + 1
    np.testing.assert_array_equal(states[:, i], states[:, j])
    loss = -sol.energy_integrals['F_int'] / (s._lid_area * DURATION * SECS_PER_YEAR)
    assert 1.935 < loss < 1.951
    assert abs(sol.energy_integrals['solver_residual']) < 1.0e-6 * abs(
        sol.energy_integrals['F_int']
    )


@needs_eos
@pytest.mark.physics_invariant
def test_previous_cover_selects_the_stable_surface_when_the_solver_restarts(monkeypatch):
    """At the same supply and heat, a saved closed lid follows the high-cover equilibrium."""
    s = _ramp(monkeypatch, 'radau', lambda u: 2)
    y = s._S0.copy()
    s.set_initial_lid(*y[-2:], cover=1.0)
    s.solve()
    assert s.solution.lid_events == ()
    assert s.get_state().lid_weight > 0.99
    s.set_initial_lid(*y[-2:], cover=0.0)
    s.set_initial_entropy(y[:-2])
    s.solve()
    assert s.solution.lid_events == ()
    assert s.get_state().lid_weight < 0.01
