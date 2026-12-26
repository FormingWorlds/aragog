"""The surface flux with a slope and its step cap on the SPIDER tables: a mushy mantle over a core,
and a mantle with a sub-grid lid."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import EOS_DIR, entropy_eos_copy, needs_cvode, needs_eos
from tests.surface_flux_cases import YEAR, counted
from tests.test_cmb_closure_ledger import _jax_args, _solver
from tests.test_lid_mush_base import _solver as lid_solver

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(300)]

FLUX = 1.0e5  # [W/m^2], below the heat that the unstable mush brings to the surface


def surface(solver, y):
    """Temperature [K] of the surface node of the state ``y``."""
    solver._dSdt_single(0.0, np.asarray(y, dtype=float))
    return solver.state.top_temperature.item()


@pytest.fixture(scope='module')
def calls():
    """1 call from the same mush on both right-hand sides: FLUX with the slope 4 F / T of a
    black body, asked for 1000 yr, with a cap of 20 K on the surface."""
    from dataclasses import replace

    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    done, built, used = {}, [], ([], [])  # each call, the JAX right-hand side, its evaluations
    for path in ('numpy', 'jax'):
        s = _solver(0.8, solver_method='cvode', use_jax_jacobian=path == 'jax', end_time=1000.0)
        bc = s.parameters.boundary_conditions
        T_0 = surface(s, s._S0)
        bc.outer_boundary_condition = s._outer_bc_kind = 4
        bc.outer_boundary_value, bc.surface_flux_slope = FLUX, 4.0 * FLUX / T_0
        bc.surface_flux_reference_temperature = T_0
        s.parameters.energy.surface_temperature_step_cap = 20.0
        if path == 'jax':
            args = _jax_args(s)
            boundary = replace(
                args[3],
                surface_flux_slope=bc.surface_flux_slope,
                surface_flux_reference_temperature=bc.surface_flux_reference_temperature,
            )

            inputs = (*args[:3], boundary, args[4])

            def factory(scales, mode, inputs=inputs):
                rhs, jac, _ = build_jax_rhs_and_jacobian(*inputs, scales, mode)
                built.append((scales, rhs))
                return counted(rhs, used[0]), counted(jac, used[1])

            s.set_jax_cvode_factory(factory)
        phi = np.ravel(s.entropy_eos.melt_fraction(s._P_stag_flat, s._S0[: s._n_stag]))
        assert np.all((phi > 0.0) & (phi < 1.0))
        s.keep_energy_trace = True  # every node of the heat integral
        s.solve()
        assert [bool(calls) for calls in used] == [path == 'jax'] * 2
        done[path] = s, s.get_state(), T_0
    done['rhs'] = built[0]
    return done


@needs_cvode
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', ['numpy', 'jax'])
def test_the_law_and_the_cap_act_in_a_mushy_mantle_over_a_core(calls, path):
    """Convection in the mush warms the surface. The call ends after 20 K, the flux of the end
    state lies on the line, and the heat integral is the sum of the line over all steps."""
    s, out, T_0 = calls[path]
    assert out.status in (0, 1) and 0.0 < out.dt_actual < 1000.0
    t, y = s.solution.energy_trace
    T = np.array([surface(s, state) for state in y.T])
    assert T[-1] - T_0 == pytest.approx(20.0, abs=0.01)
    slope = 4.0 * FLUX / T_0
    assert np.ravel(out.heat_flux)[-1] == pytest.approx(FLUX + 20.0 * slope, rel=1e-6)
    line = FLUX + slope * (T - T_0)
    area = 4.0 * np.pi * float(s._r_basic_flat[-1]) ** 2
    mean = np.trapezoid(line, t) / out.dt_actual
    assert 0.5 * (line[0] + line[-1]) != pytest.approx(mean, rel=1e-5)  # the ends miss by 2e-4
    booked = -out.step_dE_F_int_J / (area * out.dt_actual * YEAR)
    assert booked == pytest.approx(mean, rel=1e-9)
    assert booked > FLUX + 5.0 * slope  # a held flux books FLUX


@needs_cvode
def test_both_right_hand_sides_give_the_same_mushy_call(calls):
    """The call ends at the same time and in the same state with either right-hand side."""
    (a, out_a, _), (b, out_b, _) = calls['numpy'], calls['jax']
    assert out_a.dt_actual == pytest.approx(out_b.dt_actual, rel=1e-4)
    np.testing.assert_allclose(a.solution.y[:, -1], b.solution.y[:, -1], rtol=1e-6, atol=1e-6)


@needs_cvode
@pytest.mark.physics_invariant
def test_the_jax_rate_of_the_top_cell_holds_the_line(calls):
    """20 K above the reference temperature the JAX rate of the top cell equals the NumPy rate with
    the slope, and differs from the rate under the held flux by the heat of the slope."""
    s, _, T_0 = calls['numpy']
    scales, rhs = calls['rhs']
    y, rate = s.solution.y[:, -1], np.empty(s.solution.y.shape[0])
    assert rhs(0.0, y / scales.state_scale, rate) == 0
    top = s._n_stag - 1
    law, jax_law = s._dSdt_single(0.0, y)[top], (rate / scales.rhs_scale)[top]
    bc = s.parameters.boundary_conditions
    slope, bc.surface_flux_slope = bc.surface_flux_slope, 0.0
    held = s._dSdt_single(0.0, y)[top]
    bc.surface_flux_slope = slope
    area = 4.0 * np.pi * float(s._r_basic_flat[-1]) ** 2
    heat = slope * (surface(s, y) - T_0) * area * YEAR  # [J/yr]
    T_top = s.entropy_eos.temperature(s._P_stag_flat, y[: top + 1])[top]
    # the slope is 6e-10 of the rate of the convecting mush
    assert held - law == pytest.approx(heat / (s._mass_flat[top] * T_top), rel=1e-5)
    assert held - jax_law == pytest.approx(heat / (s._mass_flat[top] * T_top), rel=1e-5)


def test_a_call_refuses_the_law_and_the_cap_under_a_lid():
    """Under the lid the top node of the mesh is not the surface. The caller can set both fields
    after the solver is built, so the call itself refuses them."""
    s = lid_solver(entropy_eos_copy(EOS_DIR, identity_alpha=True), outer=4, F_atm=1.0e4)
    bc, energy = s.parameters.boundary_conditions, s.parameters.energy
    s.set_initial_lid(100.0, 1.0e8)
    before = s.solution
    bc.surface_flux_slope, bc.surface_flux_reference_temperature = 1.0, 2000.0
    with pytest.raises(ValueError, match='surface_flux_slope needs .* subgrid_lid = false'):
        s.solve()
    bc.surface_flux_slope = bc.surface_flux_reference_temperature = None
    energy.surface_temperature_step_cap = 30.0
    with pytest.raises(ValueError, match='surface_temperature_step_cap needs .*subgrid_lid'):
        s.solve()
    assert s.solution is before
