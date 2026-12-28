"""Validation of the mantle pressure under a growing or shrinking atmosphere: the temperature of
rock that is pressed at constant entropy follows the adiabat of Solomatov (2015), Eq. 1."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import assert_figure_legend_below
from tests.test_cell_mass_structure import write_structure
from tests.test_gas_pressure import (
    ALPHA,
    CP,
    P_REF,
    RHO,
    next_row,
    set_surface_pressure,
    solver_of,
    temperature,
    write_constant_tables,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

T_START = 3000.0  # [K]
KBAR = 1.0e8  # [Pa]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_gas_warms_and_cools_the_rock_along_its_adiabat(tmp_path, validation_plot):
    """Rock at 3,000 K with constant expansivity, density and heat capacity warms by 1.5004 K for
    1 kbar more gas and by 15.038 K for 10 kbar, and cools by 14.963 K for 10 kbar less:
    dT/dP = alpha T / (rho c_p) at constant entropy (Solomatov 2015, Eq. 1,
    doi:10.1016/B978-0-444-53802-4.00155-X). The limit is 1e-3 of the change, and the rock comes
    back to 3,000 K within 1e-6 K. The linear law (15.000 K), a held temperature and the work of
    the pressure taken as heat (dP/(rho c_p) more, 18.2 K for 1 kbar) lie outside."""
    from aragog.eos.entropy import EntropyEOS

    p_ref = 12.0 * KBAR + P_REF
    path = set_surface_pressure(write_structure(tmp_path / 'structure.dat'), p_ref)
    s = solver_of(path, EntropyEOS(write_constant_tables(tmp_path)), p_ref)
    # the entropy of 3,000 K in each cell, by the table that the solver reads
    at_3000 = 3000.0 + CP * np.log(T_START / 3000.0) - ALPHA / RHO * s._P_stag_flat
    s.set_initial_entropy(at_3000)
    s._solution.y = s._S0[:, None]
    start = temperature(s)
    np.testing.assert_allclose(start, T_START, rtol=1e-3)

    law = lambda dP: start * np.expm1(ALPHA * dP / (RHO * CP))  # noqa: E731
    changes, measured = np.array([1.0, 10.0, -10.0, 0.0]) * KBAR, []
    for dP in changes:
        next_row(s, p_ref + dP)
        measured.append(temperature(s) - start)
        np.testing.assert_allclose(measured[-1], law(dP), rtol=1e-3, atol=1e-6)
    linear, work = ALPHA * start * 10.0 * KBAR / (RHO * CP), KBAR / (RHO * CP)
    assert np.all(np.abs(linear / law(10.0 * KBAR) - 1.0) > 2e-3)
    assert law(KBAR)[0] + work == pytest.approx(18.2, abs=0.05)
    np.testing.assert_allclose(
        [law(d).mean() for d in changes[:3]], [1.5004, 15.038, -14.963], rtol=1e-3
    )

    dP = np.linspace(-10.0, 10.0, 101)
    x, dT = changes / KBAR, np.array([m.mean() for m in measured])

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(
            2, 1, figsize=(6.4, 5.4), sharex=True, height_ratios=(3, 2)
        )
        exact = T_START * np.expm1(ALPHA * dP * KBAR / (RHO * CP))
        slope = T_START * ALPHA * KBAR / (RHO * CP)
        for ax, base, marks in ((top, 0.0 * dP, dT), (low, slope * dP, dT - slope * x)):
            ax.plot(dP, exact - base, color='C0', label='adiabat')
            ax.plot(dP, slope * dP - base, '--', color='C1', label='linear law')
            ax.plot(x, marks, 'o', color='C2', label='solver')
        top.set_ylabel('change of T [K]')
        low.set(xlabel='change of the surface pressure [kbar]', ylabel='minus linear law [K]')
        fig.legend(*top.get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
        return fig

    assert_figure_legend_below(figure())
    validation_plot(figure, 'gas_pressure_adiabat')
