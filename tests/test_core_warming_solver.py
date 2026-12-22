"""A pure-iron core that a hot mantle melts, in the entropy solver with CVODE.

The mantle gets no heat from the surface and a high conductivity (4000 W/m/K), so the hot
mantle base heats the core and the last 0.01 K of its inner core melts within 2000 yr.
"""

from __future__ import annotations

import importlib.util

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


# 3 times the relative CMB heat miss measured at each solver tolerance (4.5e-4, 3.2e-5 and
# 2.9e-5). Without the latent heat the miss is 0.09.
MISS = {1e-6: 1.4e-3, 1e-7: 9.7e-5, 1e-8: 8.8e-5}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('rtol', sorted(MISS))
def test_an_inner_core_melts_out_in_the_solver(eos, rtol):
    """The inner core is gone at the end; the heat the core takes is the heat that crosses the
    CMB (``MISS``) and the difference of its heat content (1e-9), and its excess over the
    secular heat is the latent heat of the melted iron, ``T_m dS`` per kg (1e-6)."""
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
    s.solve()
    out = s.get_state()
    t_core = np.asarray(s._solution.y)[s._n_stag + 1]
    t1, r0 = float(t_core[-1]), float(b.r_icb(t0))
    assert r0 > 40e3 and t1 > b.t_onset and float(b.r_icb(t1)) == 0.0
    taken = out.step_dE_core_J
    assert abs(out.step_dE_F_cmb_J / taken + 1.0) <= MISS[rtol]
    assert taken == pytest.approx(b.heat_content(t1) - b.heat_content(t0), rel=1e-9)

    def iron(r):  # latent heat per radius [J/m]
        t_m = float(b.melting_curve.t_melt(b.profiles.pressure(r)))
        return 4.0 * np.pi * r**2 * float(b.profiles.density(r)) * t_m * DS

    latent, _ = quad(iron, 0.0, r0, epsrel=1e-10)
    secular = float(b.secular_capacity()) * (t1 - t0)
    assert taken - secular == pytest.approx(latent, rel=1e-6)
    assert latent / taken > 50.0 * MISS[rtol]  # so a run without latent heat fails
