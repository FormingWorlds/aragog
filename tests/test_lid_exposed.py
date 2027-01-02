"""Top cell with zero entry cover and a shift in the base temperature."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


def _exposed(flux, skin):
    """Set up an exposed cell with heat loss [W/m²] and skin conductance [W/m²/K].

    Use the quasi-steady core so the top cell directly precedes the lid states.
    The entropy excess of 12.35 J/kg/K keeps the cell above the solidus at entry.
    """
    solver = _solver(
        entropy_eos_copy(EOS_DIR),
        n_nodes=65,
        outer=4,
        F_atm=flux,
        lid_delta_on=0.02,
        surface_temperature=1400.0,
        kappah_floor=127.0,
        open_lid_flux=0.0,
        open_lid_conductance=0.0,
        open_skin_conductance=skin,
        open_surface_slope=0.0,
    )
    base = solver._lid_T_sol
    bc = solver.evaluator.boundary_conditions._settings
    bc.surface_temperature = base - flux / skin
    y = np.full(solver._n_stag + 2, solver._lid_S_sol + 12.35)
    depth = 0.01
    y[-2:] = depth, depth * solver._lid_hv.profile_heat(0.0, base - 1.0, base)
    solver._set_lid_open_reference(y)
    solver._dSdt_single(0.0, y)
    return solver, y


def _advance(solver, y, duration, jump):
    """Integrate the top entropy, lid thickness and heat over the interval [yr].

    The lower cells retain their initial entropy. Change only the base temperature
    [K] and retain the reference from the atmosphere. Integrate the surface flux
    with the state, and sample the accepted nodes separately.
    """
    base = solver._lid_base_state

    def shifted(*args):
        """Apply the same offset to the base at each trial."""
        state = base(*args)
        return dict(state, T_b=state['T_b'] + jump)

    def column(t, state):
        """Return the three rates and the contribution to the mean surface flux [W/m²]."""
        y[-3:] = state[0], state[1], state[2] * 1.0e6
        ds = solver._dSdt_single(t, y)
        return ds[-3], ds[-2], ds[-1] / 1.0e6, solver._lid_last.rates.F_top / duration

    solver._lid_base_state = shifted
    try:
        sol = solve_ivp(
            column,
            (0.0, duration),
            [y[-3], y[-2], y[-1] / 1e6, 0.0],
            method='BDF',
            max_step=duration / 64,
            rtol=1e-7,
            atol=(1e-7, 1e-9, 1e-9, 1e-10),
        )
        assert sol.success and sol.t[-1] == duration
        samples = []
        for t, state in zip(sol.t, sol.y.T, strict=True):
            column(t, state)
            ev = solver._lid_last
            samples.append((t, ev.rates.F_top, ev.rates.w, ev.T_b, ev.surf.T_s))
        return sol.y[:, -1], np.asarray(samples)
    finally:
        solver._lid_base_state = base


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('jump', [0.0, 0.03, 0.1])
def test_bare_melt_follows_the_base_during_a_flux_step(jump):
    """A constant loss through exposed melt sets the drop to flux divided by conductance."""
    flux, skin = 2.2, 200.0
    solver, y = _exposed(flux, skin)
    assert solver._lid_last.rates.w == 0.0
    base = solver._lid_last.T_b
    end, samples = _advance(solver, y, 18400.0, jump)
    assert samples[0, 3] - base == pytest.approx(jump, abs=1e-9)
    assert end[-1] == pytest.approx(flux, rel=0.02)
    assert np.max(abs(samples[:, 1] / flux - 1)) < 1e-6
    assert end[0] > solver._lid_S_sol and samples[-1, 2] < 0.5
    assert samples[0, 3] - samples[0, 4] == pytest.approx(flux / skin, abs=1e-9)
    if jump:
        held_loss = flux + skin * jump
        assert held_loss != pytest.approx(flux, rel=0.02)
