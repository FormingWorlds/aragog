"""Validation of the power-law core adiabat against liquid iron data (docs/Validation/core_adiabat.md).

The code's exponent d ln T / d ln P comes from its own adiabat and pressure on a fitted core. The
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
N = 0.35
C_P = 840.0
EARTH_CORE = dict(
    m_core=1.941e24, p_cen=367.6e9, r_cmb=3438.7e3, p_cmb=133.3e9, alpha=1.35e-5, c_p=C_P
)


def _li_rows(kind):
    with (DATA / 'li2022_liquid_iron.csv').open() as fh:
        return [
            {k: (v if k in ('kind', 'case') else float(v)) for k, v in row.items()}
            for row in csv.DictReader(fh)
            if row['kind'] == kind
        ]


def _code_exponent(prof):
    """d ln T / d ln P of the code's adiabat, by a centred difference at 3 radii; one value."""
    r = np.array([0.25, 0.5, 0.75]) * prof.r_cmb
    h = 50.0
    t = [np.log(np.asarray(prof.adiabat(r + s, 1.0))) for s in (h, -h)]
    p = [np.log(np.asarray(prof.pressure(r + s))) for s in (h, -h)]
    n = (t[0] - t[1]) / (p[0] - p[1])
    assert np.ptp(n) < 1e-6, n
    return float(n[0])


@pytest.fixture(scope='module')
def code_n():
    """The exponent that the power-law core gives, and that of the constant-alpha core at the CMB."""
    power = GaussianCoreProfiles.from_structure(
        **EARTH_CORE, adiabat_mode='power_law', adiabat_exponent=N
    )
    return _code_exponent(power)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_implied_gamma_is_within_005_of_li_at_the_kraus_states(code_n, validation_plot):
    """At the 9 states of the Kraus et al. (2022) gamma value (280-320 GPa, 6000-8000 K, p. 3),
    the gamma of the law, n K_S / P with the K_S of Li et al. (2022), lies within 0.05 of the Li
    gamma (Tim's tolerance). Both lie 0.11 to 0.17 below the measured 1.51; that gap is stated,
    not tested. Discrimination: the exponent of the constant-alpha core at an Earth CMB, 0.205,
    gives a gamma more than 0.5 below Li."""
    assert code_n == pytest.approx(N, rel=1e-6)
    rows = [r for r in _li_rows('state') if 280.0 <= r['P_GPa'] <= 320.0]
    assert len(rows) == 9
    law = np.array([code_n * r['KS_GPa'] / r['P_GPa'] for r in rows])
    li = np.array([r['gamma'] for r in rows])
    assert np.all(np.abs(law - li) <= 0.05), law - li
    gap = 1.51 - li
    assert 0.10 < gap.min() and gap.max() < 0.18, gap
    wrong = np.array([0.205 * r['KS_GPa'] / r['P_GPa'] for r in rows])
    assert np.all(li - wrong > 0.5)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        rho = np.array([r['rho'] for r in rows]) / 1e3
        ax.plot(rho, li, 'o', mfc='none', label='Li et al. (2022), gamma')
        ax.plot(rho, law, 'x', label='power law n = 0.35: n K_S / P')
        ax.axhspan(1.46, 1.56, alpha=0.2, label='Kraus et al. (2022): 1.51(5)')
        ax.set(xlabel='density [g/cm$^3$]', ylabel='Grueneisen parameter')
        ax.legend(
            fontsize=8, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False
        )
        return fig

    validation_plot(figure, 'core_power_law_gamma')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_implied_alpha_meets_li_at_100_gpa_and_1_tpa(code_n, validation_plot):
    """The expansion coefficient of the law, n rho c_p / P with c_p 840 J/kg/K and the Li
    density, lies within 25 % of the Li alpha at 100 GPa (4000 and 5000 K) and within 10 % at
    1 TPa (11000 K). Discrimination: the constant 1.35e-5 of the default mode is 44 % below Li at
    100 GPa and 2.6 times Li at 1 TPa, outside both."""
    rows = {r['case']: r for r in _li_rows('state')}
    for case, tol in (('100GPa_4000K', 0.25), ('100GPa_5000K', 0.25), ('1000GPa_11000K', 0.10)):
        r = rows[case]
        law = code_n * r['rho'] * C_P / (r['P_GPa'] * 1e9)
        assert abs(law / r['alpha'] - 1.0) <= tol, (case, law, r['alpha'])
        assert abs(1.35e-5 / r['alpha'] - 1.0) > tol, case

    def figure():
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
            law = [code_n * r['rho'] * C_P / (r['P_GPa'] * 1e9) for r in seg]
            ax.plot(
                p,
                law,
                '--',
                color='C1',
                label='power law n = 0.35, c_p 840' if case == 'earth' else None,
            )
        for case in ('100GPa_4000K', '100GPa_5000K', '1000GPa_11000K'):
            r = rows[case]
            ax.plot(r['P_GPa'], r['alpha'], 'o', color='C0', mfc='none')
        ax.axhline(1.35e-5, color='0.5', ls=':', label='constant alpha 1.35e-5')
        ax.set(xscale='log', yscale='log', xlabel='P [GPa]', ylabel='alpha [1/K]')
        ax.legend(fontsize=8)
        return fig

    validation_plot(figure, 'core_power_law_alpha')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_cmb_heat_flow_of_the_law_against_li_and_constant_alpha():
    """The adiabatic heat flow at the CMB of an Earth-size core (T_cmb 4000 K, k 130 W/m/K).
    The law gives 71 % more than the constant alpha of the default mode; the exponent of Li et
    al. (2022) at 136 GPa and 4000 K, gamma P / K_S = 0.322, gives 57 % more. So the law
    overstates the Li value by 8.7 %, inside the 25 % of the 100 GPa alpha check. Discrimination:
    the constant-alpha flow is 36 % below the Li value, outside 25 %."""
    from aragog.core import CoreEnergyBudget, IronMeltingCurve
    from aragog.core.entropy import CoreEntropyBudget

    q = {}
    for mode in ('exact', 'power_law'):
        extra = {'adiabat_exponent': N} if mode == 'power_law' else {}
        prof = GaussianCoreProfiles.from_structure(**EARTH_CORE, adiabat_mode=mode, **extra)
        budget = CoreEnergyBudget(prof, IronMeltingCurve(), ds_fusion=172.8, icn_width=10.0)
        q[mode] = float(CoreEntropyBudget(budget, k_core=130.0).adiabatic_heat_flow(4000.0))
    rc = prof.r_cmb
    n_exact = 1.35e-5 * prof.p_cmb / (float(prof.density(rc)) * C_P)
    earth = _li_rows('isentrope')[0]
    assert earth['case'] == 'earth' and earth['P_GPa'] == pytest.approx(136.0)
    n_li = earth['gamma'] * earth['P_GPa'] / earth['KS_GPa']
    q_li = q['exact'] * n_li / n_exact
    assert q['power_law'] / q['exact'] == pytest.approx(N / n_exact, rel=1e-9)
    assert q['power_law'] / q['exact'] - 1.0 == pytest.approx(0.71, abs=0.01)
    assert q_li / q['exact'] - 1.0 == pytest.approx(0.57, abs=0.01)
    assert q['power_law'] / q_li - 1.0 == pytest.approx(0.087, abs=0.002)
    assert abs(q['exact'] / q_li - 1.0) > 0.25
