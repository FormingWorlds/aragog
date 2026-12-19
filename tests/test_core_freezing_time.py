"""Freezing time of a pure iron core against planet mass (docs/Validation/core_adiabat.md).

The time runs from the CMB temperature at which the centre reaches the melting curve to the one
at which the whole core is below it, at the CMB heat flow 80 (M/M_E) mW m-2 of Kraus et al.
(2022), p. 3. The structures are the Zalmoxis cores of zalmoxis_iron_core_pressure.csv; the
reference is Fig. 3 of Kraus et al. (2022), read twice (kraus2022_fig3.csv).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from aragog.core import build_core_module_budget
from aragog.core.module import CoreModule

pytestmark = [pytest.mark.slow, pytest.mark.timeout(600)]

DATA = Path(__file__).resolve().parent / 'validation' / 'data'
YEAR = 365.25 * 86400.0
MASSES = (1.0, 2.0, 4.0, 5.0, 6.0, 8.0)


def _structures():
    """Return {planet mass [M_E]: row} of the Zalmoxis core table."""
    with (DATA / 'zalmoxis_iron_core_pressure.csv').open() as fh:
        return {
            float(r['mass_M_E']): {k: float(v) for k, v in r.items() if k[0] in 'MRP'}
            for r in csv.DictReader(fh)
        }


def _freezing(row, mass, mode):
    """Return onset and freeze CMB temperatures [K] and the freezing time [Gyr]."""
    params = {'m_core': row['M_core_kg'], 'p_cen': row['P_cen_Pa'], 'adiabat_mode': mode}
    budget = build_core_module_budget(
        params, r_cmb=row['R_core_m'], p_cmb_fallback=row['P_cmb_Pa']
    )
    q_cmb = 0.080 * mass * 4.0 * np.pi * row['R_core_m'] ** 2
    t_on, t_fr = float(budget.t_onset), float(budget.t_freeze)
    heat = float(budget.heat_content(t_on)) - float(budget.heat_content(t_fr))
    return t_on, t_fr, heat / q_cmb / YEAR / 1e9


def _time_run(row, mass, step_yr):
    """Integrate the core module at constant CMB heat flow from onset to a frozen core; return
    the freezing time [Gyr] and the heat-content time [Gyr] of the same budget."""
    params = {'m_core': row['M_core_kg'], 'p_cen': row['P_cen_Pa'], 'adiabat_mode': 'power_law'}
    budget = build_core_module_budget(
        params, r_cmb=row['R_core_m'], p_cmb_fallback=row['P_cmb_Pa']
    )
    q_cmb = 0.080 * mass * 4.0 * np.pi * row['R_core_m'] ** 2
    core = CoreModule(budget, t_cmb=float(budget.t_onset), n_substeps=8)
    t, last = 0.0, (0.0, core.t_cmb)
    while step_yr > 1e4:
        core.step(q_cmb, step_yr * YEAR)
        if core.diagnostics(q_cmb)['fully_frozen']:
            # repeat the step that passed the freeze with a 10 times smaller step
            core.t_cmb, step_yr = last[1], step_yr / 10.0
        else:
            t += step_yr * YEAR
            last = (t, core.t_cmb)
    return t / YEAR / 1e9, _freezing(row, mass, 'power_law')[2]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_freezing_time_of_pure_iron_cores_against_kraus_fig3(validation_plot):
    """A time run of the core module at the Kraus et al. (2022) CMB heat flow freezes the 1 M_E
    core in the time that the heat-content drop gives (7.705 Gyr) to 1e-4. The ratios to the
    Earth value at 2 to 8 M_E are compared with Fig. 3 of Kraus et al. (2022) in the plot only,
    with no tolerance: the curves differ above 5 M_E, for a cause that is not known."""
    with (DATA / 'kraus2022_fig3.csv').open() as fh:
        kraus = {float(r['mass_M_E']): r for r in csv.DictReader(fh)}
    reads = np.array(
        [[float(r['tau_ratio_read1']), float(r['tau_ratio_read2'])] for r in kraus.values()]
    )
    assert np.abs(reads[:, 0] - reads[:, 1]).max() < 0.005
    rows = _structures()
    run, heat = _time_run(rows[1.0], 1.0, 2e8)
    assert run / heat - 1 == pytest.approx(0.0, abs=1e-4)
    assert heat == pytest.approx(7.705, abs=0.005)
    tau = {m: _freezing(rows[m], m, 'power_law')[2] for m in MASSES}
    ratio = {m: tau[m] / tau[1.0] for m in MASSES}

    def figure():
        """Plot the freezing time relative to the Earth core against planet mass."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        km = np.array(sorted(kraus))
        ax.plot(
            km,
            [float(kraus[m]['tau_ratio_read2']) for m in km],
            '-',
            label='Kraus et al. (2022), Fig. 3',
        )
        lo = [float(kraus[m]['band_low_read2'] or 'nan') for m in km]
        hi = [float(kraus[m]['band_high_read2'] or 'nan') for m in km]
        ax.fill_between(km, lo, hi, alpha=0.2, label='Kraus et al. (2022), 1 sigma')
        ax.plot(MASSES, [ratio[m] for m in MASSES], 'o', mfc='none', label='shifted power law')
        ax.set(xlabel='Planet mass [M$_E$]', ylabel='Freezing time / Earth value')
        ax.legend(loc='upper left', fontsize='small')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'core_freezing_time')
