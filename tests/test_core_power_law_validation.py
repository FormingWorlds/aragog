"""Validation of the power-law core adiabat against liquid iron data (docs/Validation/core_adiabat.md).

The local exponent follows from the radial temperature and pressure gradients. The
references are the liquid iron model of Li et al. (2022), Eqs. 1-4 and Table 1, evaluated by
tools/verification/li2022_liquid_iron.py (tests/validation/data/li2022_liquid_iron.csv), and the
Grueneisen parameter of Kraus et al. (2022), p. 3 and Fig. S29.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from aragog.core import GaussianCoreProfiles

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

DATA = Path(__file__).resolve().parent / 'validation' / 'data'
N = 0.37
SHIFT_GPA = 21.0
C_P = 840.0
EARTH_CORE = dict(
    m_core=1.941e24, p_cen=367.6e9, r_cmb=3438.7e3, p_cmb=133.3e9, alpha=1.35e-5, c_p=C_P
)


def _li_rows(kind):
    """Read the liquid iron reference states with pressure in GPa."""
    with (DATA / 'li2022_liquid_iron.csv').open() as fh:
        return [
            {k: (v if k in ('kind', 'case') else float(v)) for k, v in row.items()}
            for row in csv.DictReader(fh)
            if row['kind'] == kind
        ]


def _code_exponent(p_gpa):
    """Measure d ln T / d ln P at a CMB with the requested pressure in GPa."""
    p = GaussianCoreProfiles(
        rho_cen=12500.0,
        length_scale=7200e3,
        r_cmb=3480e3,
        p_cmb=p_gpa * 1e9,
        alpha=1.35e-5,
        c_p=C_P,
        adiabat_mode='power_law',
    )
    r = p.r_cmb
    radii = r - np.array([0.0, 10.0, 20.0])
    weights = np.array([3.0, -4.0, 1.0])
    slope = (weights @ np.log(p.adiabat(radii, 1.0))) / (weights @ np.log(p.pressure(radii)))
    exponent = float(-p.p_cmb * p.dlnt_dr(r) / (p.density(r) * p.gravity(r)))
    assert slope == pytest.approx(exponent, rel=1e-7)
    return exponent


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_local_exponent_fit_to_liquid_iron():
    """Fit the local logarithmic slope on the liquid isentropes and the melting curve."""
    from scipy.optimize import curve_fit

    from aragog.core.melting import IronMeltingCurve
    from tools.verification.li2022_liquid_iron import props, volume

    rows = _li_rows('isentrope')
    assert len(rows) == 36
    states = [(r['P_GPa'], r['gamma'] * r['P_GPa'] / r['KS_GPa']) for r in rows]
    melt = IronMeltingCurve()
    for pressure in (15, 20, 30, 40, 50, 70, 100):
        temperature = float(melt.t_melt(pressure * 1e9))
        iron = props(volume(pressure, temperature), temperature)
        assert float(iron['P']) == pytest.approx(pressure, rel=1e-12)
        states.append((pressure, float(iron['gamma'] * pressure / iron['KS'])))
    p, target = np.array(states).T

    def model(pressure, exponent, shift):
        """Return the trial slope at pressure and shift in GPa."""
        return exponent * pressure / (pressure + shift)

    fit, _ = curve_fit(model, p, target, p0=(0.3, 10.0))
    np.testing.assert_allclose(fit, [0.370403, 20.6615], rtol=3e-6)
    assert max(abs(model(p, *fit) - target)) == pytest.approx(0.00882, abs=5e-6)
    error = abs(np.array([_code_exponent(x) for x in p]) - target)
    assert max(error) == pytest.approx(0.00928, abs=5e-6)
    assert p[error.argmax()] == pytest.approx(1997, abs=1)
    assert max(abs(0.35 - target)) > 0.1


def _finish_plot(fig, ax):
    """Keep the legend and axis labels clear of every plotted point."""
    legend = ax.legend(
        fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False
    )
    fig.tight_layout()
    fig.canvas.draw()
    for artist in (legend, ax.xaxis.label, ax.yaxis.label):
        box = artist.get_window_extent()
        for line in ax.lines:
            points = line.get_transform().transform(line.get_xydata())
            assert not any(box.contains(x, y) for x, y in points)
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_implied_gamma_is_within_005_of_li_at_the_kraus_states(validation_plot):
    """Compare gamma with Li et al. (2022) at the Kraus et al. (2022) Hugoniot states.

    Evaluate the local exponent at each pressure. The experimental offset from
    1.51(5) is separate from the 0.05 tolerance on the liquid iron model.
    """
    rows = [r for r in _li_rows('state') if 280.0 <= r['P_GPa'] <= 320.0]
    assert len(rows) == 9
    law = np.array([_code_exponent(r['P_GPa']) * r['KS_GPa'] / r['P_GPa'] for r in rows])
    li = np.array([r['gamma'] for r in rows])
    assert np.all(np.abs(law - li) <= 0.05), law - li
    gap = 1.51 - li
    assert 0.10 < gap.min() and gap.max() < 0.18, gap
    wrong = np.array([0.205 * r['KS_GPa'] / r['P_GPa'] for r in rows])
    assert np.all(li - wrong > 0.5)

    def figure():
        """Plot the reference values and the power law at the same states."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        rho = np.array([r['rho'] for r in rows]) / 1e3
        ax.plot(rho, li, 'o', mfc='none', label='Li et al. (2022), gamma')
        ax.plot(rho, law, 'x', label='shifted power law')
        ax.axhspan(1.46, 1.56, alpha=0.2, label='Kraus et al. (2022): 1.51(5)')
        ax.set(xlabel='density [g/cm$^3$]', ylabel='Grueneisen parameter')
        return _finish_plot(fig, ax)

    validation_plot(figure, 'core_power_law_gamma')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_implied_alpha_meets_li_at_100_gpa_and_1_tpa(validation_plot):
    """The expansion coefficient of the law, n rho c_p / P with c_p 840 J/kg/K and the Li
    density, lies within 25 % of the Li alpha at 100 GPa (4000 and 5000 K) and within 10 % at
    1 TPa (11000 K). Discrimination: the constant 1.35e-5 of the default mode is 44 % below Li at
    100 GPa and 2.6 times Li at 1 TPa, outside both."""
    rows = {r['case']: r for r in _li_rows('state')}
    for case, tol in (('100GPa_4000K', 0.25), ('100GPa_5000K', 0.25), ('1000GPa_11000K', 0.10)):
        r = rows[case]
        law = _code_exponent(r['P_GPa']) * r['rho'] * C_P / (r['P_GPa'] * 1e9)
        assert abs(law / r['alpha'] - 1.0) <= tol, (case, law, r['alpha'])
        assert abs(1.35e-5 / r['alpha'] - 1.0) > tol, case

    def figure():
        """Plot the reference values and the power law at the same states."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        iso = _li_rows('isentrope')
        for case in ('earth', 'gc23_2me_liquid', 'gc23_5me_liquid'):
            seg = [r for r in iso if r['case'] == case]
            p = np.array([r['P_GPa'] for r in seg])
            ax.plot(
                p,
                [r['alpha'] for r in seg],
                color='C0',
                label='Li et al. (2022)' if case == 'earth' else None,
            )
            law = [
                _code_exponent(r['P_GPa']) * r['rho'] * C_P / (r['P_GPa'] * 1e9) for r in seg
            ]
            ax.plot(
                p,
                law,
                '--',
                color='C1',
                label='shifted power law, c_p 840' if case == 'earth' else None,
            )
        for case in ('100GPa_4000K', '100GPa_5000K', '1000GPa_11000K'):
            r = rows[case]
            ax.plot(r['P_GPa'], r['alpha'], 'o', color='C0', mfc='none')
        ax.axhline(1.35e-5, color='C2', ls=':', label='constant alpha 1.35e-5')
        ax.set(xscale='log', yscale='log', xlabel='P [GPa]', ylabel='alpha [1/K]')
        return _finish_plot(fig, ax)

    validation_plot(figure, 'core_power_law_alpha')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_cmb_heat_flow_of_the_law_against_li_and_constant_alpha():
    """Compare CMB conduction at 4000 K with constant alpha and the Li Earth state."""
    from aragog.core import CoreEnergyBudget, IronMeltingCurve
    from aragog.core.entropy import CoreEntropyBudget

    q = {}
    for mode in ('exact', 'power_law'):
        prof = GaussianCoreProfiles.from_structure(**EARTH_CORE, adiabat_mode=mode)
        budget = CoreEnergyBudget(prof, IronMeltingCurve(), ds_fusion=172.8, icn_width=10.0)
        q[mode] = float(CoreEntropyBudget(budget, k_core=130.0).adiabatic_heat_flow(4000.0))
    rc = prof.r_cmb
    n_exact = 1.35e-5 * prof.p_cmb / (float(prof.density(rc)) * C_P)
    earth = _li_rows('isentrope')[0]
    assert earth['case'] == 'earth' and earth['P_GPa'] == pytest.approx(136.0)
    n_li = earth['gamma'] * earth['P_GPa'] / earth['KS_GPa']
    q_li = q['exact'] * n_li / n_exact
    n_cmb = N * prof.p_cmb / (prof.p_cmb + SHIFT_GPA * 1e9)
    assert q['power_law'] / q['exact'] == pytest.approx(n_cmb / n_exact, rel=1e-9)
    assert q_li / q['exact'] - 1.0 == pytest.approx(0.57, abs=0.01)
    assert abs(q['power_law'] / q_li - 1) < 0.03
    assert abs(q['exact'] / q_li - 1.0) > 0.25


def _pressure_interval(p_outer, p_inner):
    """Span the specified pressures in Pa with a Gaussian density of fixed shape.

    At fixed radius and length scale the hydrostatic pressure increment
    scales with the square of the central density.
    """
    kwargs = dict(
        length_scale=7200e3,
        r_cmb=3480e3,
        p_cmb=p_outer,
        alpha=1.35e-5,
        c_p=C_P,
        adiabat_mode='power_law',
    )
    trial = GaussianCoreProfiles(rho_cen=12500.0, **kwargs)
    scale = np.sqrt((p_inner - p_outer) / (float(trial.pressure(0.0)) - p_outer))
    prof = GaussianCoreProfiles(rho_cen=12500.0 * scale, **kwargs)
    assert float(prof.pressure(0.0)) == pytest.approx(p_inner, rel=1e-12)
    ratio = ((p_inner + SHIFT_GPA * 1e9) / (p_outer + SHIFT_GPA * 1e9)) ** N
    assert float(prof.adiabat(0.0, 1.0)) == pytest.approx(ratio, rel=1e-12)
    assert abs((p_inner / p_outer) ** 0.35 - ratio) > 1e-6
    return prof


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_liquid_iron_centre_temperatures(validation_plot):
    """Compare liquid cores with González-Cataldo and Militzer (2023), Table I."""
    with (DATA / 'gonzalezcataldo2023_table1.csv').open() as fh:
        rows = [r for r in csv.DictReader(fh) if r['core_state'] == 'liquid']
    assert [float(r['mass_M_E']) for r in rows] == [2.0, 5.0]
    centres = []
    for row in rows:
        centres.append((float(row['P_central_GPa']), float(row['T_center_K'])))
        prof = _pressure_interval(
            float(row['P_CMB_GPa']) * 1e9, float(row['P_central_GPa']) * 1e9
        )
        anchor = float(row['T_CMB_K'])
        centre = float(row['T_center_K'])
        assert float(prof.adiabat(0.0, anchor)) == pytest.approx(centre, rel=0.05)
        assert abs(anchor / centre - 1) > 0.05

    def figure():
        """Compare three isentropes and the two liquid centre temperatures."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        iso = _li_rows('isentrope')
        for case in ('earth', 'gc23_2me_liquid', 'gc23_5me_liquid'):
            seg = [r for r in iso if r['case'] == case]
            p = np.array([r['P_GPa'] for r in seg])
            prof = _pressure_interval(p[0] * 1e9, p[-1] * 1e9)
            radius = np.linspace(prof.r_cmb, 0.0, 100)
            ax.plot(
                np.asarray(prof.pressure(radius)) / 1e9,
                prof.adiabat(radius, seg[0]['T_K']),
                color='C0',
                label='Shifted power law' if case == 'earth' else None,
            )
            ax.plot(
                p,
                [r['T_K'] for r in seg],
                'o',
                mfc='none',
                color='C1',
                label='Li et al. (2022)' if case == 'earth' else None,
            )
        ax.plot(
            *zip(*centres, strict=True),
            'x',
            color='C2',
            label='González-Cataldo & Militzer (2023)',
        )
        ax.set(xlabel='Pressure [GPa]', ylabel='Temperature [K]')
        return _finish_plot(fig, ax)

    validation_plot(figure, 'core_power_law_temperature')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('case', ['earth', 'gc23_2me_liquid', 'gc23_5me_liquid'])
def test_liquid_iron_isentropes(case):
    """Compare the temperature ratio with Li et al. (2022), Eqs. 1 to 4 and Table 1."""
    rows = [r for r in _li_rows('isentrope') if r['case'] == case]
    assert len(rows) == 12
    first, last = rows[0], rows[-1]
    prof = _pressure_interval(first['P_GPa'] * 1e9, last['P_GPa'] * 1e9)
    ratio = last['T_K'] / first['T_K']
    assert float(prof.adiabat(0.0, 1.0)) == pytest.approx(ratio, rel=0.03)
    assert abs((last['P_GPa'] / first['P_GPa']) ** 0.2 / ratio - 1) > 0.03


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_pure_iron_melting_slope_exceeds_the_local_adiabat(validation_plot):
    """Compare log slopes on the same pressure intervals, including the melting curve blend."""
    from aragog.core.melting import IronMeltingCurve

    prof = _pressure_interval(5e9, 2500e9)
    r = np.linspace(prof.r_cmb, 0.0, 16385)
    p = np.asarray(prof.pressure(r))
    assert np.all(np.diff(p) > 0) and np.count_nonzero((p > 95.5e9) & (p < 101.5e9)) > 10
    melt = np.asarray(IronMeltingCurve().t_melt(p))
    theta = np.asarray(prof.adiabat(r, 1.0))
    slope = np.diff(np.log(melt)) / np.diff(np.log(p))
    adiabat = np.diff(np.log(theta)) / np.diff(np.log(p))
    assert np.all(adiabat < slope)
    assert slope.min() < 0.35 < slope.max()

    def figure():
        """Show the slope separation, including the melting curve blend."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        step = slice(None, None, 12)
        pressure = p[:-1][step] / 1e9
        ax.plot(pressure, slope[step], label='Iron melting curve')
        ax.plot(pressure, adiabat[step], label='Core adiabat')
        ax.axhline(0.35, ls=':', color='C2', label='Constant exponent')
        ax.set(xscale='log', xlabel='Pressure [GPa]', ylabel='Logarithmic temperature slope')
        return _finish_plot(fig, ax)

    validation_plot(figure, 'core_power_law_slope')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_pure_iron_freezes_from_the_centre_on_zalmoxis_structures():
    """The CMB temperature at first freezing decreases outward on each pure iron profile.

    A second maximum at the CMB would allow a separate solid layer there.
    The structures supply pressure and mass constraints, not a phase diagram.
    """
    from aragog.core.melting import IronMeltingCurve

    with (DATA / 'zalmoxis_iron_core_pressure.csv').open() as fh:
        rows = list(csv.DictReader(fh))
    assert [float(r['mass_M_E']) for r in rows] == [0.5, 1, 2, 3, 4, 5, 6, 8, 10]
    assert all(row['converged'] == 'True' for row in rows)
    assert sum(row['wall_stop'] == 'True' for row in rows) == 5
    for row in rows:
        prof = GaussianCoreProfiles.from_structure(
            m_core=float(row['M_core_kg']),
            p_cen=float(row['P_cen_Pa']),
            r_cmb=float(row['R_core_m']),
            p_cmb=float(row['P_cmb_Pa']),
            alpha=1.35e-5,
            c_p=C_P,
            adiabat_mode='power_law',
        )
        r = np.linspace(0.0, prof.r_cmb, 2049)
        p = np.asarray(prof.pressure(r))
        melt = np.asarray(IronMeltingCurve().t_melt(p))
        onset = melt / np.asarray(prof.adiabat(r, 1.0))
        assert np.all(np.diff(p) < 0) and np.all(onset > 0)
        assert np.all(np.diff(onset) < 0), row['mass_M_E']
        if float(row['mass_M_E']) == 0.5:
            unshifted = melt / (p / prof.p_cmb) ** 0.35
            assert unshifted[-1] > unshifted[-2] and unshifted[0] > unshifted[-1]
