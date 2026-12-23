"""Validation of a closed mush column that separates and convects, on PALEOS tables.

Module under test: ``aragog.solver.entropy_state`` (convection and separation blocks). Physics
context: ../docs/Explanations/mush_heat_flux.md, ../docs/Validation/mush_heat_flux.md.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.conftest import opaque_legend
from tests.test_mush_heat_flux_validation import (
    S_START,
    _checked,
    _column,
    _flat,
    _flux,
    _melting_interval,
    tables,  # noqa: F401  (fixture)
)
from tests.test_separation_flux_validation import _missing_phase

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(180)]

CELLS, STARTS = 20, 5


def _separating_column(folder, mixing):
    """Closed column of the mush tests with separation and a rheological transition at a melt
    fraction of 0.4, so that crystals and melt move past each other in a stiff mush."""
    s = _column(folder, mixing, CELLS)
    p = s.parameters
    p.energy.gravitational_separation = True
    p.phase_mixed.rheological_transition_melt_fraction = 0.4
    p.phase_mixed.rheological_transition_width = 0.15
    s.initialize()
    return s


def _heat_error(s, mass, start, change) -> float:
    """Sum over the column of the heat [J] that each cell takes up, relative to the sum of the
    absolute values. The integral of m T dS takes 60 parts of 5 points, so that the kink of T(S)
    at a phase boundary stays in 1 part."""
    x, w = np.polynomial.legendre.leggauss(5)
    mean_temperature = np.zeros(CELLS)
    for part in range(60):
        for q, weight in zip(x, w):
            _flux(s, start + (part + (q + 1) / 2) / 60 * change)
            mean_temperature += weight / 120 * _flat(s.state.phase_staggered.temperature())
    heat = mass * mean_temperature * change
    return abs(heat.sum()) / np.abs(heat).sum()


def _separate(s, years, seed=0) -> dict:
    """``years`` of a column whose cells keep their mass and pressure, from a uniform entropy
    that ``seed`` > 0 changes by up to 1 part in 1e12 per cell."""
    noise = np.random.default_rng(seed).uniform(-1.0e-12, 1.0e-12, CELLS) if seed else 0.0
    start = S_START * (1.0 + noise * np.ones(CELLS))
    phase, mesh = s.state.phase_staggered, s.state._evaluator.mesh.basic
    _flux(s, start)
    mass = _flat(phase.density()) * _flat(mesh.volume)
    pressure = _flat(phase.pressure)
    solidus, melting = _melting_interval(s, pressure)

    def rate(_, y):
        heat = -np.diff(_flux(s, y) * _flat(mesh.area))
        return heat / (mass * _flat(phase.temperature())) * SECS_PER_YEAR

    t = np.r_[0.0, np.logspace(-4, np.log10(years), 60)]
    sol = solve_ivp(rate, (0, years), start, method='Radau', rtol=1e-8, atol=1e-7, t_eval=t)
    assert sol.status == 0
    position = (sol.y.T - solidus) / melting
    missing = 0
    for y, g in zip(sol.y.T, position):
        _flux(s, y)
        missing += _missing_phase(_flat(s.state._mass_flux)[1:-1], g[:-1], g[1:]).sum()
    return {
        'time': t,
        'pressure': pressure,
        'position': position,
        'temperature': _flat(phase.temperature()),
        'entropy': mass @ (sol.y - start[:, None]) / mass.sum(),
        'missing': missing,
        'heat_error': _heat_error(s, mass, start, sol.y[:, -1] - start),
    }


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_closed_separating_mush_keeps_its_heat_and_its_result(tables, validation_plot):  # noqa: F811
    """10 kyr of melt that rises through a convecting mush from 5 to 142 GPa, closed at both
    ends, from 5 starts that differ by up to 1 part in 1e12 per cell.

    No cell exports a phase that it does not hold, the heat of all cells sums to 0 to 1e-8 of the
    heat that they exchange, the entropy of the column never falls, and the 5 temperature
    profiles agree to 0.01 K. The melt collects at the top, where the melt fraction rises from
    below 0.5 to above 0.99. The melt is lighter than the crystals at each pressure, so both fluxes
    carry heat from hot to cold and the entropy must rise. With the mixing flux on, it falls for a
    part of the first 100 yr."""
    s = _separating_column(tables, mixing=False)
    runs = [_separate(s, 1.0e4, seed) for seed in range(STARTS)]
    for run in runs:
        assert run['missing'] == 0
        assert run['heat_error'] < 1.0e-8
        assert np.diff(run['entropy']).min() > 0.0
        assert run['entropy'][-1] > 1.0
        assert run['position'][0].max() < 0.5 < 0.99 < run['position'][-1].max()
    assert np.ptp([run['temperature'] for run in runs], axis=0).max() < 0.01

    two = _separate(_separating_column(tables, mixing=True), 100.0)
    assert two['missing'] == 0 and two['heat_error'] < 1.0e-8
    assert np.diff(two['entropy']).min() < -0.01

    def figure():
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.6))
        one = runs[0]
        for k, style, label in ((0, '--', 'start'), (-1, '-', 'after 10 kyr')):
            left.plot(one['position'][k], one['pressure'] / 1e9, style, label=label)
        left.invert_yaxis()
        left.set_xlabel('melt fraction')
        left.set_ylabel('pressure (GPa)')
        right.plot(one['time'][1:], one['entropy'][1:], '-', label='convection')
        right.plot(two['time'][1:], two['entropy'][1:], ':', label='convection + mixing flux')
        right.set_xscale('log')
        right.set_yscale('symlog', linthresh=1e-3)
        right.set_xlabel('time (yr)')
        right.set_ylabel('entropy change (J/kg/K)')
        for ax in (left, right):
            opaque_legend(ax, loc='lower center', bbox_to_anchor=(0.5, 1.02))
        return _checked(fig)

    validation_plot(figure, 'mush_separation_closed_column')
