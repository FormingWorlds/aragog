"""A pure-iron core that a hot mantle melts, in the entropy solver with CVODE.

The mantle gets no heat from the surface and a high conductivity (4000 W/m/K), so the hot
mantle base heats the core and the last 0.01 K of its inner core melts within 2000 yr.
"""

from __future__ import annotations

import importlib.util
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from tests.conftest import entropy_eos_copy, needs_eos

pytestmark = [
    pytest.mark.integration,
    pytest.mark.timeout(300),
    needs_eos,
    pytest.mark.skipif(importlib.util.find_spec('sundials4py') is None, reason='needs CVODE'),
]

DS = 170.0  # entropy of fusion [J/kg/K]
IRON = {
    'rho_cen': 12500.0,
    'length_scale': 7200e3,
    'alpha': 1.35e-5,
    'c_p': 840.0,
    'melting_curve': 'quadratic',
    't_m0': 1.0,
    't_m1': 2.55e-12,
    't_m2': 0.0,
    'ds_fusion': DS,
    'icn_width': 10.0,
    'q_radio': 0.0,
}


@pytest.fixture(scope='module')
def eos():
    from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR

    return entropy_eos_copy(EOS_DIR)


def _solver(eos, core, years, rtol):
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_bc_dispatch_smoke import _build

    p = _build(
        core_bc='core_module', outer_bc=4, inner_bc=1, outer_bc_value=0.0, end_time=years
    )
    p.energy.solver_method = 'cvode'
    p.solver.rtol = p.solver.atol = rtol
    p.phase_liquid.thermal_conductivity = p.phase_solid.thermal_conductivity = 4e3
    p.boundary_conditions.core_module_params = core
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    return s


MELT_STATE = Path(__file__).with_name('reference') / 'core_melt.npz'
MELT_SHA256 = 'c6b3727658c7b23cac4caa8b485b6320452799777115fb2db93e829235de3b3b'
# About three times the relative flux errors of full reference solves
# (4.5e-4, 3.2e-5, 2.9e-5). The restart uses the same limit as the full solve.
MISS = {1e-6: 1.4e-3, 1e-7: 9.7e-5, 1e-8: 8.8e-5}


def _initial_solver(eos, rtol):
    """Set up 2000 yr of core heating with 0.01 K left to melt."""
    probe = _solver(eos, IRON, 1.0, rtol)
    p_cmb = probe._P_basic_flat[:1].astype(float)
    entropy = np.full(probe._n_stag, float(eos.liquidus_entropy(p_cmb)[0]) + 300.0)
    t_base = float(np.asarray(eos.temperature(p_cmb, entropy[:1])).item())
    # a melting curve that puts the end of the melting 300 K below the mantle base
    core = {**IRON, 't_m0': (t_base - 300.0) / probe._core_module_budget.t_onset}
    s = _solver(eos, core, 2000.0, rtol)
    b = s._core_module_budget
    t0 = b.t_onset - 0.01
    s.set_initial_core_temperature(t0)
    s.set_initial_entropy(entropy)
    return s, t0


def _restart(s):
    """Restore the last part of the melt and return the two prior heat integrals in J."""
    from aragog.solver.entropy_solver import EXTRA_STATE_SLOTS

    assert sha256(MELT_STATE.read_bytes()).hexdigest() == MELT_SHA256, (
        'Unexpected core_melt.npz checksum. See tests/reference/build_core_melt.py.'
    )
    with np.load(MELT_STATE) as state:
        y = state['y']
        slots = EXTRA_STATE_SLOTS['core_module']
        layout = 'Core melt state layout must be [mantle entropies, dSdr_cmb, T_core].'
        assert slots == ('dSdr_cmb', 'T_core'), layout
        assert y.shape == s._S0.shape == (s._n_stag + 2,), layout
        assert state['rtol'] == s.parameters.solver.rtol == s.parameters.solver.atol
        heat, flux = state['energy']
        assert heat > 0 > flux and abs(flux / heat + 1.0) <= MISS[1e-8]
        s.parameters.solver.start_time = float(state['time'])
        s.set_initial_core_temperature(y[-1])
        s.set_initial_dSdr_cmb(y[-2])
        s.set_initial_entropy(y[:-2])
        assert np.array_equal(s._S0, y), 'Core melt state differs after restore.'
        assert s._core_module_budget.r_icb(y[-1]) > 0
        return heat, flux


@pytest.mark.physics_invariant
@pytest.mark.parametrize('rtol', sorted(MISS))
def test_an_inner_core_melts_out_in_the_solver(eos, rtol):
    """Check core heat uptake against the boundary flux, heat content and latent heat.

    The 1e-6 and 1e-7 cases cover all 2000 yr, including the first 584.885 yr.
    At 1e-8 the solver starts from the stored state at that time, before the
    last solid iron melts. Check the flux and latent heat from that point
    separately, since the stored heat can dilute an error in the full budget.
    """
    s, t0 = _initial_solver(eos, rtol)
    b = s._core_module_budget
    prior_heat, prior_flux = _restart(s) if rtol == 1e-8 else (0.0, 0.0)
    start = s.parameters.solver.start_time
    s.solve()
    out = s.get_state()
    t_core = np.asarray(s._solution.y)[s._n_stag + 1]
    t1, r0 = float(t_core[-1]), float(b.r_icb(t0))
    assert r0 > 40e3 and t1 > b.t_onset and float(b.r_icb(t1)) == 0.0
    if rtol == 1e-8:
        assert s._solution.t[0] == pytest.approx(start, rel=1e-14)
        assert abs(out.step_dE_F_cmb_J / out.step_dE_core_J + 1.0) <= MISS[rtol]
    taken = prior_heat + out.step_dE_core_J
    assert abs((prior_flux + out.step_dE_F_cmb_J) / taken + 1.0) <= MISS[rtol]
    assert taken == pytest.approx(b.heat_content(t1) - b.heat_content(t0), rel=1e-9)

    def iron(r):  # latent heat per radius [J/m]
        t_m = float(b.melting_curve.t_melt(b.profiles.pressure(r)))
        return 4.0 * np.pi * r**2 * float(b.profiles.density(r)) * t_m * DS

    latent, _ = quad(iron, 0.0, r0, epsrel=1e-10)
    secular = float(b.secular_capacity()) * (t1 - t0)
    assert taken - secular == pytest.approx(latent, rel=1e-6)
    assert latent / taken > 50.0 * MISS[rtol]  # over the full 2000 yr
    if rtol == 1e-8:
        # Only a small fraction of the latent heat remains at the restart.
        restart = float(t_core[0])
        live_latent, _ = quad(iron, 0.0, float(b.r_icb(restart)), epsrel=1e-10)
        live_secular = float(b.secular_capacity()) * (t1 - restart)
        assert out.step_dE_core_J - live_secular == pytest.approx(live_latent, rel=1e-6)
