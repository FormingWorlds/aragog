"""Validation of the mantle pressure under a growing or shrinking atmosphere: the temperature of
rock that is pressed at constant entropy follows the adiabat of Solomatov (2015), Eq. 1."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import Julian_year

from tests.conftest import assert_figure_legend_below
from tests.test_cell_mass_structure import R_SURF, write_structure
from tests.test_gas_pressure import (
    ALPHA,
    CP,
    P_REF,
    RHO,
    next_row,
    parameters,
    start,
    temperature,
    write_constant_tables,
    write_solve,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

T_START = 3000.0  # [K]
KBAR = 1.0e8  # [Pa]


def insulated_mantle(folder, pressure, flux=0.0):
    """A mantle at 3000 K without a flux at its base or inside, solved under ``pressure`` [Pa];
    its surface loses ``flux`` [W/m^2]."""
    from aragog.eos.entropy import EntropyEOS

    bare = write_structure(folder / 'bare.dat')
    p = parameters(write_solve(folder / 'structure.dat', bare, pressure), pressure)
    p.energy.conduction = p.energy.convection = False
    p.boundary_conditions.outer_boundary_condition = 4  # a prescribed flux
    p.boundary_conditions.outer_boundary_value = flux
    s = start(p, EntropyEOS(write_constant_tables(folder)))
    entropy = np.full(s._n_stag, 3000.0)
    for _ in range(6):  # each step leaves less than 1e-3 of the error
        entropy = entropy + CP * np.log(T_START / temperature(s))
        s.set_initial_entropy(entropy)
    s._solution.y = s._S0[:, None]
    return s


@pytest.mark.physics_invariant
def test_the_heat_that_leaves_is_counted_apart_from_the_pressure(tmp_path):
    """A mantle that loses 1,000 W/m^2 for 100 yr while the gas grows by 1 kbar: the budget holds
    the heat F A t and the work holds dP/rho; neither holds a part of the other."""
    p_ref, flux = 12.0 * KBAR + P_REF, 1.0e3
    s = insulated_mantle(tmp_path, p_ref, flux)
    s.parameters.solver.end_time = 100.0
    next_row(s, p_ref + KBAR)
    s.solve()
    result = s.get_state()
    lost = flux * 4.0 * np.pi * R_SURF**2 * 100.0 * Julian_year  # [J]
    assert result.step_dE_F_int_J == pytest.approx(-lost, rel=1e-6)
    assert result.step_dE_state_heat_J == pytest.approx(-lost, rel=1e-4)
    work = KBAR / RHO * np.sum(result.mass_stag)
    assert result.step_dE_compression_J == pytest.approx(work, rel=1e-3)
    assert 5e-3 < lost / work < 0.1  # above the tolerance of the work


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_gas_warms_and_cools_the_rock_along_its_adiabat(tmp_path, validation_plot):
    """Rock at 3,000 K with a constant heat capacity and thermal expansion warms by 1.5004 K for
    1 kbar more gas and by 15.038 K for 10 kbar, and cools by 14.963 K for 10 kbar less:
    dT/dP = alpha T / (rho c_p) at constant entropy (Solomatov 2015, Eq. 1,
    doi:10.1016/B978-0-444-53802-4.00155-X). Each cell of an insulated mantle keeps to this within
    1e-3 of the change after a solve of 100 yr, and comes back to 3,000 K within 1e-6 K. Each heat
    of the budget stays 0 while the pressure adds the enthalpy dP/rho within 1e-3. The linear law (15.000 K),
    a held temperature and this enthalpy taken as heat (18.2 K for 1 kbar) lie outside."""
    p_ref = 12.0 * KBAR + P_REF
    s = insulated_mantle(tmp_path, p_ref)
    s.parameters.solver.end_time = 100.0
    entropy = s._S0.copy()
    np.testing.assert_allclose(temperature(s), T_START, rtol=0.0, atol=1e-6)

    law = lambda dP: T_START * np.expm1(ALPHA * dP / (RHO * CP))  # noqa: E731
    changes, measured, last = np.array([1.0, 10.0, -10.0, 0.0]) * KBAR, [], 0.0
    for dP in changes:
        next_row(s, p_ref + dP)
        s.solve()
        result = s.get_state()
        mass = np.sum(result.mass_stag)
        assert result.status == 0 and result.dt_actual == pytest.approx(100.0)
        np.testing.assert_allclose(result.S_final, entropy, rtol=1e-12)
        added = result.step_dE_compression_J / mass
        assert added == pytest.approx((dP - last) / RHO, rel=1e-3)
        for term in ('state_heat', 'F_int', 'F_cmb', 'Q_radio', 'Q_tidal'):
            heat = getattr(result, f'step_dE_{term}_J') / mass
            assert abs(heat) < 1e-9 * abs(added), term
        change = np.ravel(s.state.phase_staggered.temperature()) - T_START
        np.testing.assert_allclose(result.T_stag - T_START, change, rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(change, law(dP), rtol=1e-3, atol=1e-6)
        measured.append(change)
        last = dP
    np.testing.assert_allclose(law(changes[:3]), [1.5004, 15.038, -14.963], rtol=5e-5)
    linear = ALPHA * T_START * 10.0 * KBAR / (RHO * CP)
    assert abs(linear / law(10.0 * KBAR) - 1.0) > 2e-3
    spurious_warming = KBAR / (RHO * CP)  # [K]
    assert law(KBAR) + spurious_warming == pytest.approx(18.2, abs=0.05)

    grid_kbar = np.linspace(-10.0, 10.0, 101)
    slope = T_START * ALPHA * KBAR / (RHO * CP)  # [K/kbar]
    x, dT = changes / KBAR, np.mean(measured, axis=1)

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(
            2, 1, figsize=(6.4, 5.4), sharex=True, height_ratios=(3, 2)
        )
        tangent = slope * grid_kbar
        for ax, base, marks in ((top, 0.0 * grid_kbar, dT), (low, tangent, dT - slope * x)):
            ax.plot(grid_kbar, law(grid_kbar * KBAR) - base, color='C0', label='adiabat')
            ax.plot(grid_kbar, tangent - base, '--', color='C1', label='linear law')
            ax.plot(x, marks, 'o', color='C2', label='solver')
        top.set_ylabel('change of T [K]')
        low.set(xlabel='change of the surface pressure [kbar]', ylabel='difference [K]')
        fig.legend(*top.get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
        fig.tight_layout(rect=(0.0, 0.07, 1.0, 1.0))
        return fig

    assert_figure_legend_below(figure())
    validation_plot(figure, 'gas_pressure_adiabat')
