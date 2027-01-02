"""Melt levels of the lowest cell in calls whose surface flux follows the surface temperature.

A mantle of 9 cells over a core of the ``core_module`` cools with the flux ``F + s (T - T_ref)`` of
outer boundary 4, as a coupled run with an atmosphere sets it. A call can then end at a melt level,
at the largest change of the surface temperature, or at its end time, and the rest of a cut call
goes on with the flux of the same line.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import Julian_year, sigma

from aragog.solver.entropy_solver import CMBLedgerMissError

from .conftest import entropy_eos_copy, needs_cvode, needs_eos
from .test_cmb_transition_levels_solve import _hot_lowest_cell
from .test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300), needs_eos, needs_cvode]

LEVELS = 32
EMISSIVITY = 0.1  # of the grey surface that gives each call its flux and slope [1]


@pytest.fixture(scope='module')
def shared_eos():
    """The entropy tables, read once for this file."""
    return entropy_eos_copy()


class Mantle:
    """A cooling mantle that is called as a coupled model calls it.

    Parameters
    ----------
    eos : EntropyEOS
        Tables.
    melt : float
        Melt fraction of the lowest cell at time 0, linear in entropy; every cell has its entropy.
    levels : int
        ``energy.cmb_transition_levels``.
    core : float
        Core temperature above that of the mantle at the core-mantle boundary at time 0 [K].
    **energy
        Other fields of the energy parameters.
    """

    def __init__(self, eos, melt, levels=LEVELS, core=200.0, **energy):
        s = _build('core_module', eos, CORE_MODULE_PARAMS, solver_method='cvode')
        fields = dict(
            cmb_transition_levels=levels,
            phase_boundary_cap='rate',
            gravitational_separation=True,
            **energy,
        )
        for name, value in fields.items():
            setattr(s.parameters.energy, name, value)
        self.bc, self.solver, self.time = s.parameters.boundary_conditions, s, 0.0
        self.bc.outer_boundary_condition, self.bc.outer_boundary_value = 4, 0.0
        s.initialize()
        P = s._P_stag_flat[:1]
        S_sol, S_liq = (float(f(P)[0]) for f in (eos.solidus_entropy, eos.liquidus_entropy))
        self.S_sol, self.span = S_sol, S_liq - S_sol
        S = np.full(s._n_stag, S_sol + melt * self.span)
        T_base = float(np.ravel(eos.temperature(s._P_basic_flat[:1], S[:1]))[0])
        s.set_initial_core_temperature(T_base + core)
        s.set_initial_entropy(S)
        self.state = np.array(s._S0)

    def surface(self):
        """Temperature of the surface node [K]."""
        self.solver._dSdt_single(0.0, self.state)
        return self.solver.state.top_temperature.item()

    def melt(self):
        """Melt fraction of the lowest cell, linear in entropy [1]."""
        return (self.state[0] - self.S_sol) / self.span

    def set_law(self):
        """Take the flux and the slope of a grey surface at the present surface temperature."""
        T = self.surface()
        flux = EMISSIVITY * sigma * T**4  # [W/m^2]
        self.bc.outer_boundary_value, self.bc.surface_flux_slope = flux, 4.0 * flux / T
        self.bc.surface_flux_reference_temperature = T

    def call(self, end):
        """One call from the present state to the time ``end`` [yr]; returns its output."""
        s, times = self.solver, self.solver.parameters.solver
        times.start_time, times.end_time = self.time, end
        s.solve()
        out = s.get_state()
        assert out.status == 0 and not out.failed and out.time > self.time
        self.time, self.state = out.time, np.array(s.solution.y[:, -1])
        s.set_initial_dSdr_cmb(s.get_current_dSdr_cmb())
        s.set_initial_core_temperature(out.T_core)
        s.set_initial_entropy(out.S_final)
        return out


@pytest.fixture(scope='module')
def fall_to_the_level(shared_eos):
    """Change of the surface temperature [K] while the lowest cell falls from 0.80 to 25/32."""
    mantle = Mantle(shared_eos, 0.80)
    mantle.set_law()
    T_0 = mantle.surface()
    assert mantle.call(200.0).cmb_melt_level == 25 / LEVELS
    return abs(mantle.surface() - T_0)


@pytest.mark.parametrize(('share', 'label'), [(2.0, 'cmb_level'), (0.5, 'surface')])
def test_the_first_of_the_level_and_the_surface_limit_ends_the_call(
    shared_eos, fall_to_the_level, share, label
):
    """With a limit on the surface temperature of twice its change down to the level, the call ends
    at the level; with half of this change it ends at the limit and names no level."""
    limit = share * fall_to_the_level
    mantle = Mantle(shared_eos, 0.80, surface_temperature_step_cap=limit)
    mantle.set_law()
    T_0 = mantle.surface()
    out = mantle.call(200.0)
    assert mantle.solver.solution.cap_label == label and 0.0 < out.time < 199.0
    change = abs(mantle.surface() - T_0)
    if label == 'cmb_level':
        assert out.cmb_melt_level == 25 / LEVELS
        assert mantle.melt() == pytest.approx(25 / LEVELS, abs=1e-6)
    else:
        assert np.isnan(out.cmb_melt_level) and 25 / LEVELS < mantle.melt() < 0.80
        assert change == pytest.approx(limit, abs=0.01)


def test_a_surface_limit_judges_no_call_that_a_level_ended_in_no_time(shared_eos):
    """At 300 Myr the lowest cell falls to the level in no time that the clock resolves. The level
    is then passed before the limit on the surface temperature judges the call, so the call ends
    as it does without levels: the check of the core heat refuses it."""
    s = _hot_lowest_cell(shared_eos, 3.0e8, 0.78136, 0.70, LEVELS, None)
    s.parameters.energy.surface_temperature_step_cap = 500.0
    s.parameters.solver.end_time = 3.0e8 + 1.0e-3
    with pytest.raises(CMBLedgerMissError):
        s.solve()
    assert s.solution is None


@pytest.mark.physics_invariant
def test_a_call_cut_at_levels_loses_the_heat_of_the_uncut_call(shared_eos):
    """A call cut at each level and continued on the same line loses the heat of the uncut call
    through the surface and takes its heat from the core, to 1e-5, and ends in its state, in each
    cell to 1e-5 of the melting interval of the lowest cell."""
    end = {}
    for levels in (LEVELS, 0):
        mantle = Mantle(shared_eos, 0.80, levels)
        mantle.set_law()
        heat, met = np.zeros(2), []
        while mantle.time < 40.0 - 1e-6:
            out = mantle.call(40.0)
            heat += out.step_dE_F_int_J, out.step_dE_F_cmb_J
            met.append(out.cmb_melt_level)
        end[levels] = SimpleNamespace(heat=heat, met=met[:-1], mantle=mantle)
    cut, whole = end[LEVELS], end[0]
    assert whole.met == [] and cut.met[:2] == [25 / LEVELS, 24 / LEVELS]
    np.testing.assert_allclose(cut.heat, whole.heat, rtol=1e-5)
    limit = 1e-5 * whole.mantle.span  # [J/kg/K]
    np.testing.assert_allclose(cut.mantle.state, whole.mantle.state, rtol=0.0, atol=limit)
    # the surface warms by 45 K, so a flux held at its first value loses less, by more than 1 %
    s = whole.mantle.solver
    area = 4.0 * np.pi * float(s._r_basic_flat[-1]) ** 2
    held = -whole.mantle.bc.outer_boundary_value * area * 40.0 * Julian_year
    assert 0.0 < held / whole.heat[0] < 0.99


@pytest.mark.physics_invariant
def test_the_core_heats_the_freezing_cell_on_every_level_row(shared_eos):
    """Under a core that is hotter than the mantle, the flux out of the core is above 0 in the mean
    and at the end of each call that ends at a level. The mean fluxes times the call lengths add up
    to the core heat of a run with short steps and no levels, to 2 %. Each call takes the line of
    the grey surface at its start."""
    runs = {}
    for levels, step in ((LEVELS, 160.0), (0, 40.0)):
        mantle = Mantle(shared_eos, 0.85, levels, surface_temperature_step_cap=100.0)
        rows = []
        while mantle.time < 160.0 - 1e-6:
            start = mantle.time
            mantle.set_law()
            out = mantle.call(160.0 if levels else start + step)
            at_end = float(np.ravel(out.heat_flux)[0])
            rows.append(
                (out.time - start, out.cmb_melt_level, out.F_cmb, at_end, out.step_dE_F_cmb_J)
            )
        runs[levels] = np.array(rows).T
    years, level, flux, at_end, _ = runs[LEVELS]
    np.testing.assert_array_equal(level[:-1] * LEVELS, np.arange(27, 27 - level.size + 1, -1))
    assert level.size > 6 and np.all(flux > 0.0) and np.all(at_end > 0.0)
    area = 4.0 * np.pi * float(mantle.solver._r_basic_flat[0]) ** 2
    heat = area * Julian_year * np.sum(flux * years)
    assert heat == pytest.approx(runs[0][-1].sum(), rel=0.02)
    # the last flux is more than 1.3 times the mean, so the last value for all calls misses the limit
    assert flux[-1] * years.sum() > 1.3 * np.sum(flux * years)
