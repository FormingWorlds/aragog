"""Validation of the mixing flux of ``energy.mixing = true`` against Fig. 2 of Bower et al. (2018).

Their simplified model (Eqs. 25 and 26) is a mush in steady state at 1e6 W/m2 with convection
(Eq. 3) and mixing (Eq. 9), constant density, temperature and mixing length, and a liquidus that
turns over near 80 GPa. The code of Aragog solves the same case on tables with these constants.

Module under test: ``aragog.solver.entropy_state`` (convection and mixing blocks). Physics
context: ../docs/Explanations/two_phase_flow.md, ../docs/Validation/mixing_flux.md.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from tests.conftest import entropy_eos_copy, opaque_legend, write_ps_table
from tests.test_entropy_solver_core_module_smoke import _build
from tests.test_mush_heat_flux_validation import _checked, _flat, _flux, _march

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

FIGURE = Path(__file__).parent / 'validation' / 'data' / 'bower2018_fig2.csv'
# Scalings of Table 1 of the paper (m, K, kg/m3) and the gravity of its Table 2 (m/s2)
R0, T0, RHO0, GRAVITY = 6.371e6, 4034.0, 4613.0, 10.0
MELTING_ENTROPY = 3000.0  # J/kg/K, free: with a parallel solidus it leaves Eq. 25c unchanged


def _read(route: str, panel: str) -> tuple[np.ndarray, np.ndarray]:
    """Pressure [GPa] and value of one of the 2 reads of a panel of the figure."""
    with FIGURE.open() as f:
        rows = [r for r in csv.DictReader(f) if (r['read'], r['panel']) == (route, panel)]
    return tuple(np.array([float(r[k]) for r in rows]) for k in ('P_GPa', 'value'))


def _paper_tables(folder: Path) -> Path:
    """Write tables with the constants of the simplified model and the liquidus of Fig. 2d.

    The solidus is parallel to the liquidus, so d(phi)/dr is (dS/dr - dS_liq/dr) / dS_melt at every
    melt fraction, as in Eq. 25c. In a mush alpha T / c_p is the density jump over rho dS_melt;
    alpha g T / c_p = T0 / R0 is the scaling that gives the factor 1/64 of Eq. 26a."""
    pressure = np.linspace(0.0, 1.37e11, 549)
    liquidus = PchipInterpolator(*_read('vector', 'd'))(pressure / 1e9)
    liquidus += (
        0.6 * MELTING_ENTROPY - liquidus[-1]
    )  # S = 0 is a melt fraction of 0.4 at the base
    head = f'5 {pressure.size}\n\n\n\n1 1'
    for name, s in (('liquidus', liquidus), ('solidus', liquidus - MELTING_ENTROPY)):
        np.savetxt(folder / f'{name}_P-S.dat', np.c_[pressure, s], header=head, fmt='%.17g')
    half_jump = 0.5 * T0 / (GRAVITY * R0) * MELTING_ENTROPY
    corners = np.array([0.0, 1.4e11]), np.array([-4000.0, 4000.0])
    for phase, side in (('solid', 1.0), ('melt', -1.0)):
        values = {
            'temperature': T0 - 0.5 * side,
            'density': RHO0 * (1.0 + side * half_jump),
            'heat_capacity': 1200.0,
            'adiabat_temp_grad': 1.0e-9,
        }
        for name, value in values.items():
            write_ps_table(folder / f'{name}_{phase}.dat', *corners, np.full((2, 2), value))
    return folder


def _paper_gradient(folder: Path, mixing: bool) -> tuple[np.ndarray, np.ndarray]:
    """Pressure [GPa] and log10(-dS/dr) [J/kg/K/m] at the inner faces of 40 cells at 1e6 W/m2.

    Entropy counts from the base of the column, where dS/dr is near 1e-17 J/kg/K/m, so the
    differences between the cells keep their digits."""
    s = _build('quasi_steady', entropy_eos_copy(folder), n_nodes=41)
    p = s.parameters
    p.mesh.outer_radius, p.mesh.inner_radius = R0, 3.57e6
    p.mesh.surface_density, p.mesh.gravitational_acceleration = 4079.0, GRAVITY
    p.mesh.adams_williamson_beta = 1.112e-7
    p.mesh.mixing_length_profile = 'constant'
    p.mesh.mixing_length_constant_fraction = 0.25 * R0 / (R0 - p.mesh.inner_radius)
    ends = p.boundary_conditions
    ends.outer_boundary_condition, ends.outer_boundary_value = 4, 0.0
    ends.inner_boundary_condition, ends.inner_boundary_value = 2, 0.0
    p.energy.conduction, p.energy.mixing = False, mixing
    p.energy.kappah_floor = p.energy.mlt_switch_width = 0.0
    p.phase_mixed.rheological_transition_melt_fraction = 0.02
    p.phase_mixed.rheological_transition_width = 0.01
    s.initialize()
    y = np.zeros(40)
    _march(s, y, np.full(41, 1.0e6), 0)
    _flux(s, y)
    np.testing.assert_allclose(_flat(s.state._mixing_length), R0 / 4.0)
    pressure = _flat(s.state.phase_basic.pressure)[1:-1] / 1e9
    return pressure, np.log10(-_flat(s.state._dSdr)[1:-1])


def test_the_two_reads_of_the_figure_agree():
    """The vector and the raster read of each panel agree within the stated error: 0.15 dex for
    the gradient and 15 J/kg/K for the liquidus."""
    for panel, error in (('b', 0.15), ('d', 15.0)):
        p, value = _read('raster', panel)
        assert p.size >= 25
        assert np.abs(value - np.interp(p, *_read('vector', panel))).max() < error


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_mixing_flux_gives_the_gradient_of_bower_2018(tmp_path, validation_plot):
    """With the mixing flux on, the entropy gradient of Aragog is that of Fig. 2b of Bower et al.
    (2018) to 0.05 dex at 3 to 70 GPa, where the liquidus rises upward less than the entropy can
    follow, and to 0.2 dex at 95 to 125 GPa, where the slope of the liquidus is small and its read
    limits the comparison. Without the mixing flux it is off by more than 3 dex in both ranges."""
    folder = _paper_tables(tmp_path)
    both, alone = (_paper_gradient(folder, mixing) for mixing in (True, False))
    for low, high, limit in ((3.0, 70.0, 0.05), (95.0, 125.0, 0.2)):
        for (p, value), wrong in ((both, False), (alone, True)):
            inside = (p > low) & (p < high)
            assert inside.sum() >= 9
            miss = np.abs(value - np.interp(p, *_read('vector', 'b')))[inside]
            assert miss.min() > 3.0 if wrong else miss.max() < limit

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.6, 3.9))
        shown = (
            (_read('raster', 'b'), 'o', 'Bower et al. (2018)'),
            (both, '-', 'with mixing flux'),
        )
        for (p, value), style, label in (*shown, (alone, '--', 'convection')):
            ax.semilogy(p, 10.0**value, style, ms=5, label=label)
        ax.set_xlabel('pressure [GPa]')
        ax.set_ylabel(r'$-\partial S/\partial r$ [J kg$^{-1}$ K$^{-1}$ m$^{-1}$]')
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.01, 1.0))
        return _checked(fig)

    validation_plot(figure, 'mixing_bower2018_fig2')
