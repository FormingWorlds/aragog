"""Heat from open melt and from the lid at a common surface temperature."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from aragog import surface_lid as sl
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

F, G, P = 1.95, 200.0, 0.5
CASES = [(1e-7, 0.03), (1e-6, 0.04), (1e-4, 0.05), (0.01, 0.06), (0.5, 0.03)]


@pytest.fixture(scope='module')
def column():
    """Entropy tables and solidus [K] of the upper cell."""
    eos = entropy_eos_copy(EOS_DIR)
    s = _solver(eos, outer=4, F_atm=F, thin=True, lid_delta_on=0.02, surface_temperature=1400.0)
    return eos, s._lid_T_sol


def _column(column, w, d):
    """Set a linear profile and a balanced interface at initial cover w and depth d [m]."""
    eos, base = column
    gl = 4.0 / d
    drop = F / (w * gl + (1 - w) * G)
    s = _solver(
        eos,
        outer=4,
        F_atm=F,
        thin=True,
        lid_delta_on=0.02,
        surface_temperature=base - drop,
        lid_surface_flux_cap=gl * drop,
        lid_surface_flux_slope=P,
        open_lid_flux=gl * drop,
        open_skin_conductance=G,
        open_surface_slope=P,
        open_lid_conductance=gl,
    )
    y = np.full(s._n_stag + 2, s._lid_S_sol + 1.0)
    y[-2:] = d, d * s._lid_hv.profile_heat(0.0, base - 1.0, base)
    s._set_lid_open_reference(y)
    return s, y


def _at_cover(column, w, d):
    """Choose the entropy from the basal supply and the prescribed initial temperature."""
    s, y = _column(column, w, d)
    base = column[1]

    def mismatch(gap):
        """Excess cover at the prescribed temperature, apart from the surface solve."""
        y[:-2] = s._lid_S_sol + gap
        s._dSdt_single(0.0, y)
        h = sl.flux_weight(s._lid_last.F_b, base, s._lid_held_surface(), 4.0, 1.0, 255.0, 0.02)
        return (1 - w) - sl.floor_weight(y[-3], s._lid_S_sol) * (1 - h)

    gap = brentq(mismatch, 1.0, 6.3, xtol=1.0e-13)
    assert abs(mismatch(gap)) < 1e-12
    assert abs(s._lid_last.rates.w - w) < 2.0e-10
    return s, y


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('weight,depth', CASES)
def test_closed_lid_carries_no_open_flux(column, weight, depth):
    """The melt loses only basal heat less the enthalpy of the moving front at full cover."""
    s, y = _at_cover(column, weight, depth)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.rates.w == 1.0
    assert ev.F_b == pytest.approx(
        s.state._heat_flux[-2] * s._area_flat[-2] / s._lid_area, abs=1e-12
    )
    basal = ev.surf.q_b - (ev.H_f - ev.H_b) * ev.rates.ddelta
    assert abs(ev.rates.F_fluid - basal) <= 1.0e-6 * F
    assert ev.rates.F_top == ev.surf.F_s


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_open_skin_carries_the_flux_after_full_cover(column):
    """Melt exposed within the step carries the flux through its own skin."""
    s, y = _column(column, 1.0, 0.04)
    s._dSdt_single(0.0, y)
    assert s._lid_last.rates.w == 1.0
    y[:-2] = s._lid_S_sol + 6.3
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.rates.w < 1.0e-5
    T_m = max(ev.T_b, float(np.ravel(s.state.phase_basic.temperature())[-1]))
    want = (1 - ev.rates.w) * G * (T_m - ev.surf.T_s)
    assert want > F * 0.9
    assert abs(ev.rates.F_top - ev.rates.w * ev.surf.F_s - want) <= 1.0e-6 * F


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_base_shift_uses_one_temperature_for_both_fluxes_and_the_weight(column, monkeypatch):
    """A 0.05 K rise of the base leaves the atmosphere tangent at its measured temperature."""
    s, y = _at_cover(column, 1e-6, 0.04)
    original = s._lid_base_state

    def move(*args):
        """Change only the temperature of the base."""
        state = original(*args)
        return dict(state, T_b=state['T_b'] + 0.05)

    monkeypatch.setattr(s, '_lid_base_state', move)
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.T_b == column[1] + 0.05
    g = sl.floor_weight(y[-3], s._lid_S_sol)

    def cover(ts):
        """Evaluate the two weight factors against the same base."""
        return 1.0 - g * (1.0 - sl.flux_weight(ev.F_b, ev.T_b, ts, 4.0, 1.0, 255.0, 0.02))

    assert cover(s._lid_held_surface()) > 0.1
    assert abs(ev.rates.w - cover(ev.surf.T_s)) < 1.0e-10
    assert ev.rates.w < 2.0e-6
    assert abs(ev.rates.F_top - F - P * (ev.surf.T_s - s._lid_held_surface())) < 1e-10


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('weight,depth', CASES)
def test_jax_uses_the_same_closed_surface(column, weight, depth):
    """The JAX column loses no energy through exposed melt after closure."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl
    from tests.conftest import entropy_eos_jax

    s, y = _at_cover(column, weight, depth)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    ph = s.state.phase_staggered

    def top(field):
        """Value in the cell or node at the top."""
        return float(np.ravel(field)[-1])

    props = dict(
        T=top(ph.temperature()),
        rho=top(ph.density()),
        cp=top(ph.heat_capacity()),
        k=top(ph.thermal_conductivity()),
        alpha=top(ph.thermal_expansivity()),
        g=top(ph.gravitational_acceleration()),
        eta=top(ph.viscosity()),
        phi=top(ph.melt_fraction()),
    )
    args = (
        s.jax_lid_params(),
        entropy_eos_jax(EOS_DIR),
        y[-2:],
        float(y[-3]),
        props,
        float(s.state._heat_flux[-2]),
        F,
        ev.T_b,
        top(s.state.heating),
        top(s.state.phase_basic.temperature()),
    )
    loss, fluid, _, speed, heat, _, cover = jax.jit(jl.lid_top)(*args)
    assert float(cover) == 1.0
    expected = ev.surf.q_b - (ev.H_f - ev.H_b) * float(speed)
    assert abs(float(fluid) - expected) <= 1.0e-6 * F
    np.testing.assert_allclose(
        [loss, fluid, speed, heat],
        [ev.rates.F_top, ev.rates.F_fluid, ev.rates.ddelta, ev.rates.dE],
        rtol=1.0e-7,
        atol=1.0e-10,
    )
