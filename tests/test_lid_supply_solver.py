"""Heat, growth and the Jacobian of a lid supplied by the top cell."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.parser import SolidRheologyParams
from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300), needs_eos]


def _column(enabled=True, floor=0.0, separation=True, share=1.0, drag='melt'):
    """Build a column with a mush base and a prescribed atmosphere flux."""
    params = _build(
        core_bc='quasi_steady',
        outer_bc=4,
        outer_bc_value=20.0,
        inner_bc=2,
        n_nodes=10,
        end_time=1.0,
    )
    bc = params.boundary_conditions
    bc.subgrid_lid = bc.lid_mush_base = True
    if enabled is not None:
        bc.lid_base_supply = enabled
        bc.lid_crystal_retention = share
    bc.normalize()
    params.energy.kappah_floor = floor
    params.energy.gravitational_separation = separation
    params.phase_mixed.separation_viscosity = drag
    params.energy.convection = True
    params.phase_solid.rheology = SolidRheologyParams(
        enabled=True, stress_closure_mode='local', lid_base_mode='fixed'
    )
    solver = EntropySolver(params, entropy_eos=entropy_eos_copy(EOS_DIR))
    solver.initialize()
    solver.set_initial_entropy(3050.0)
    return solver


def test_supply_requires_separation():
    """Only the supply law can operate with a zero floor."""
    with pytest.raises(ValueError, match='gravitational_separation'):
        _column(separation=False)
    with pytest.raises(ValueError, match='kappah_floor'):
        _column(enabled=False)
    assert _column()._lid_supply is not None


@pytest.mark.physics_invariant
def test_default_and_disabled_rates_are_bit_equal():
    """An explicit false leaves the default heat and entropy rates unchanged."""
    from tests.test_lid_mush_base import _mush_states

    a, b = _column(None, 10.0), _column(False, 10.0, share=0.0)
    assert a._lid_supply is b._lid_supply is None
    for y in _mush_states(a):
        left = a._dSdt_single(0.0, y)
        right = b._dSdt_single(0.0, y)
        assert np.isfinite(left).all()
        assert np.asarray(left).tobytes() == np.asarray(right).tobytes()


@pytest.mark.physics_invariant
def test_viscous_scale_at_constant_pressure():
    """A central difference includes the melt and temperature parts of viscosity."""
    from copy import copy

    from scipy.optimize import brentq

    from aragog.lid_supply import viscous_temperature

    s = _column()
    ph = copy(s.state.phase_staggered)
    ph.set_pressure(np.array([s._lid_P]))

    def state(entropy):
        """Return the temperature in K and log viscosity in Pa s."""
        ph.set_entropy(np.array([entropy]))
        ph.update()
        return float(ph.temperature().item()), np.log(ph.viscosity().item())

    table = s._lid_supply
    for x in (0.12, 0.32, 0.45):
        entropy = s._lid_S_sol + x * (s._lid_S_liq - s._lid_S_sol)
        t, _ = state(entropy)

        def log_eta(target):
            """Evaluate the phase viscosity at a specified temperature in K."""
            root = brentq(lambda v: state(v)[0] - target, s._lid_S_sol, s._lid_S_liq)
            return state(root)[1]

        ref = 0.002 / (log_eta(t - 0.001) - log_eta(t + 0.001))
        slope = np.interp(entropy, table.entropy, table.slope)
        assert ref > 0.0
        assert viscous_temperature(slope) == pytest.approx(ref, rel=1.0e-4)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('share', [0.0, 1.0])
def test_column_rates_and_jacobian(share):
    """Compare both live paths and their derivatives away from changes of branch."""
    jax = pytest.importorskip('jax')
    from tests.test_subgrid_lid_jax_rhs import (
        _evaluate,
        _factory_rhs,
        _physical,
        lid_top_against_numpy,
    )

    s = _column(share=share)
    rhs, jac, info = _factory_rhs(s, s.jax_lid_params())
    assert info['lid']
    scales = s._build_nondim_scales()
    y = s._S0.copy()
    top = s._n_stag - 1
    y[:top] = np.linspace(3050.0, 3000.0, top)
    y[top] = s._lid_S_sol + 0.13731 * (s._lid_S_liq - s._lid_S_sol)
    y[-2:] = (30.0, 30.0 * float(s._lid_hv.profile_heat(0.0, 950.0, s._lid_T_sol)))
    got, want = lid_top_against_numpy(s, y)
    np.testing.assert_allclose(got, want, rtol=1.0e-10, atol=1.0e-14)
    physical = _physical(rhs, scales)
    expected = s._dSdt_single(0.0, y)
    np.testing.assert_allclose(physical(y)[-2:], expected[-2:], rtol=1.0e-10, atol=1.0e-14)
    assert s._lid_last.T_b <= s.state.phase_staggered.temperature().ravel()[-1]
    assert jax.config.x64_enabled
    _, matrix = _evaluate(rhs, jac, y, scales)
    for index, step in ((top, 1.0e-4), (-2, 1.0e-4), (-1, abs(y[-1]) * 1.0e-5)):
        perturb = np.zeros_like(y)
        perturb[index] = step
        plus = s._dSdt_single(0.0, y + perturb).copy()
        minus = s._dSdt_single(0.0, y - perturb).copy()
        fd = (plus - minus) / (2 * step)
        measured = matrix[:, index] / scales.rhs_scale / scales.state_scale[index]
        np.testing.assert_allclose(measured[-2:], fd[-2:], rtol=1.0e-6, atol=1.0e-14)


@pytest.mark.physics_invariant
def test_stop_flag_needs_melt_and_growth():
    """Only the cap on growth of a lid above a partially molten cell sets the flag."""
    from aragog.lid_supply import growth_limited_with_melt

    assert growth_limited_with_melt(0.8, 1.0, 0.04, 0.0)
    assert not growth_limited_with_melt(0.8, 1.0, 0.0, 0.0)
    assert not growth_limited_with_melt(0.7, 1.0, 0.04, 1.0)
    assert not growth_limited_with_melt(0.8, 1.0, 0.04, 1.0)
    assert not growth_limited_with_melt(0.01, 1.0, 0.04, 0.0)


def test_supply_rejects_mixture_drag():
    """A fixed supply curve needs melt viscosity as the drag law."""
    with pytest.raises(ValueError, match='lid_base_supply.*separation_viscosity'):
        _column(drag='mixture')
    assert _column(enabled=False, floor=10.0, drag='mixture')._lid_supply is None
