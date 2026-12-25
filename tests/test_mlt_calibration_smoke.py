"""Smoke-tier verification tests for stagnant-lid internal-heating scaling and benchmark generators."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import EOS_DIR, needs_eos
from tools.verification._ssc_helpers import (
    korenaga_ti_fixed_point as _korenaga_ti_fixed_point,
)
from tools.verification._ssc_helpers import (
    ols_fit as _ols,
)

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(180)]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_stagnant_lid_scaling_exponents(validation_plot, tmp_path) -> None:
    """Compare 12-case internal-heating stagnant-lid scaling exponents against theory.

    Across the 12-case planar internal-heating sweep (design Ra_i in [1e6, 1e9] at
    theta = 15 and design theta in [10, 25] at Ra_i = 1e7) at (s_top_inf, c_theta) =
    (0.25, 0.25), the least-squares fit of Nu = a * theta**(-alpha) * Ra_i**beta on
    design parameters gives beta = 0.2819 +/- 0.0134 and alpha = 1.0366 +/- 0.0971
    (a = 0.6415, R^2 = 0.9849; 1-D sweep slopes beta_sweep = 0.2783 +/- 0.0172 and
    alpha_sweep = 1.0104 +/- 0.0590), and the fit on realized steady-state parameters
    (Ra_i_realized_kor, theta_realized_kor) gives beta = 0.1128 +/- 0.0286 and
    alpha = -0.0786 +/- 0.4398 (a = 0.6940, R^2 = 0.7750). Both fits fall below the
    Solomatov & Moresi (2000) internal-heating acceptance window beta in [0.294, 0.350]
    and alpha in [1.294, 1.350]:
    1. Two low-vigor cases sit at the discrete N = 100 staggered-grid pure-conduction
       floor Nu = 2.2472 (analytic Korenaga planar floor 1 + sqrt(6)/2 = 2.2247, peak Nu = 2.0):
       case_01 (design Ra_i = 1e6, realized Ra_i = 244.3, theta = 15, Nu = 2.2500) and
       case_12 (design Ra_i = 1e7, realized Ra_i = 227.9, theta = 25, Nu = 2.2509).
    2. Even on the 7-case convecting subset (Nu_est >= 2.8, a diagnostic outside
       the window test), where design-parameter beta = 0.3112 +/- 0.0026 enters
       [0.294, 0.350], the Frank-Kamenetskii exponent is alpha = 1.1698 +/- 0.0285
       (1-D sweep 1.1553 +/- 0.0117 on 3 points, 1 degree of freedom), below
       [1.294, 1.350] because s_top(theta) = 0.25 + 0.75 * exp(-0.25 * theta) converges
       to the constant asymptote s_top_inf = 0.25 for theta >= 15.

    This test pins the 12-case and 7-case design and realized-state fit parameters,
    uncertainties, discrete conduction floor, per-case Nu values, and live EntropySolver
    steady-state RHS evaluations and residual bounds (|dS/dt| <= 1e-9 J/(kg K yr)) across
    five snapshots (case_01, case_03, case_06, case_07, case_12).
    """
    import json
    from pathlib import Path

    from aragog.parser import Parameters
    from aragog.solver.entropy_solver import EntropySolver

    ref_path = Path(__file__).parent / 'reference' / 'ssc_scaling_exponents_benchmarks.json'
    data = json.loads(ref_path.read_text(encoding='utf-8'))
    win = data['metadata']['acceptance_window']
    rel_pin = float(win['round_off_spread_rel_tol'])
    assert rel_pin == pytest.approx(1.0e-7, rel=1.0e-12)
    assert float(win['beta_min']) == pytest.approx(0.294, rel=1.0e-12)
    assert float(win['beta_max']) == pytest.approx(0.350, rel=1.0e-12)
    assert float(win['alpha_min']) == pytest.approx(1.294, rel=1.0e-12)
    assert float(win['alpha_max']) == pytest.approx(1.350, rel=1.0e-12)

    cal = data['metadata']['rheology_calibration']
    assert bool(cal['enabled']) is True
    assert float(cal['s_top_inf']) == pytest.approx(0.25, rel=1.0e-12)
    assert float(cal['c_theta']) == pytest.approx(0.25, rel=1.0e-12)

    fp = data['metadata']['fixed_parameters']
    steady_rhs_bound = float(fp['steady_residual_bound_J_kg_K_yr'])
    assert steady_rhs_bound == pytest.approx(1.0e-9, rel=1.0e-12)

    # Discrete N = 100 staggered-grid pure-conduction floor T(z)/dTH = z*(1 - z/2)
    z_stag_99 = ((np.arange(99, dtype=float) + 0.5) / 99.0)[::-1]
    t_cond_norm = z_stag_99 * (1.0 - 0.5 * z_stag_99)
    ti_cond_norm = _korenaga_ti_fixed_point(t_cond_norm, z_stag_99, 0.0, 1.0, tol_k=1.0e-12)
    nu_cond_floor_planar_n100 = 1.0 / ti_cond_norm
    assert float(fp['conduction_floor_Nu_korenaga_analytic_planar']) == pytest.approx(
        1.0 + 0.5 * np.sqrt(6.0), rel=1.0e-12
    )
    assert nu_cond_floor_planar_n100 == pytest.approx(2.227638239622486, rel=1.0e-11)
    assert nu_cond_floor_planar_n100 == pytest.approx(
        float(fp['conduction_floor_Nu_korenaga_planar_N100']), rel=1.0e-11
    )
    assert float(fp['conduction_floor_Nu_korenaga_spherical_N100']) == pytest.approx(
        2.24715117664871, rel=1.0e-11
    )

    # 1. Verify all 12 steady-state cases and the 2 conduction-floor cases
    cases = data['cases_results']
    assert len(cases) == 12
    by_id = {c['case_id']: c for c in cases}
    assert float(by_id['case_01']['Ra_i']) == pytest.approx(1.0e6, rel=1.0e-12)
    assert float(by_id['case_01']['Ra_i_realized_kor']) == pytest.approx(
        244.3006036264776, rel=rel_pin
    )
    assert float(by_id['case_01']['theta']) == pytest.approx(15.0, rel=1.0e-12)
    assert float(by_id['case_01']['Nu_korenaga']) == pytest.approx(
        2.249967600484156, rel=rel_pin
    )
    assert float(by_id['case_12']['Ra_i']) == pytest.approx(1.0e7, rel=1.0e-12)
    assert float(by_id['case_12']['Ra_i_realized_kor']) == pytest.approx(
        227.89185635269803, rel=rel_pin
    )
    assert float(by_id['case_12']['theta']) == pytest.approx(25.0, rel=1.0e-12)
    assert float(by_id['case_12']['Nu_korenaga']) == pytest.approx(
        2.250878852218327, rel=rel_pin
    )

    ra_all = np.array([float(c['Ra_i']) for c in cases])
    theta_all = np.array([float(c['theta']) for c in cases])
    ra_real_all = np.array([float(c['Ra_i_realized_kor']) for c in cases])
    theta_real_all = np.array([float(c['theta_realized_kor']) for c in cases])
    nu_all = np.array([float(c['Nu_korenaga']) for c in cases])
    nu_est_all = np.array([float(c['Nu_est']) for c in cases])
    sweeps_all = [c['sweep'] for c in cases]

    # 2. Recompute and verify the primary 12-case design-parameter and realized-state OLS fits
    fit12_live = _ols([-np.log(theta_all), np.log(ra_all)], np.log(nu_all))
    p12 = data['primary_fit_all_12_nu_korenaga']['multilinear']
    assert fit12_live['beta'] == pytest.approx(0.28186158894667873, rel=rel_pin)
    assert fit12_live['std_err_beta'] == pytest.approx(0.013351344682618043, rel=rel_pin)
    assert fit12_live['alpha'] == pytest.approx(1.036646498963267, rel=rel_pin)
    assert fit12_live['std_err_alpha'] == pytest.approx(0.09713099174093931, rel=rel_pin)
    assert fit12_live['a'] == pytest.approx(0.6415261595787715, rel=rel_pin)
    assert fit12_live['ln_a'] == pytest.approx(-0.443905316991281, rel=rel_pin)
    assert fit12_live['std_err_ln_a'] == pytest.approx(0.3570927371661273, rel=rel_pin)
    assert fit12_live['r_squared'] == pytest.approx(0.9848798928484331, rel=rel_pin)
    for k in (
        'a',
        'ln_a',
        'alpha',
        'beta',
        'std_err_ln_a',
        'std_err_alpha',
        'std_err_beta',
        'r_squared',
    ):
        assert fit12_live[k] == pytest.approx(float(p12[k]), rel=rel_pin)

    fit12_real_live = _ols([-np.log(theta_real_all), np.log(ra_real_all)], np.log(nu_all))
    p12_real = data['realized_state_fits']['all_12_nu_korenaga_on_realized_kor']['multilinear']
    assert fit12_real_live['beta'] == pytest.approx(0.11279752704437786, rel=rel_pin)
    assert fit12_real_live['std_err_beta'] == pytest.approx(0.028554752447007014, rel=rel_pin)
    assert fit12_real_live['alpha'] == pytest.approx(-0.07856503123648716, rel=rel_pin)
    assert fit12_real_live['std_err_alpha'] == pytest.approx(0.43978146759351855, rel=rel_pin)
    assert fit12_real_live['a'] == pytest.approx(0.6939563046339903, rel=rel_pin)
    assert fit12_real_live['r_squared'] == pytest.approx(0.7750471518801997, rel=rel_pin)
    for k in (
        'a',
        'ln_a',
        'alpha',
        'beta',
        'std_err_ln_a',
        'std_err_alpha',
        'std_err_beta',
        'r_squared',
    ):
        assert fit12_real_live[k] == pytest.approx(float(p12_real[k]), rel=rel_pin)

    mask_ra_12 = np.array([s == 'Ra_i' for s in sweeps_all])
    mask_th_12 = np.array([s == 'theta' for s in sweeps_all])
    b_sw12 = _ols([np.log10(ra_all[mask_ra_12])], np.log10(nu_all[mask_ra_12]))
    a_sw12 = _ols([-np.log10(theta_all[mask_th_12])], np.log10(nu_all[mask_th_12]))
    assert b_sw12['slope'] == pytest.approx(0.2783343830278419, rel=rel_pin)
    assert b_sw12['std_err_slope'] == pytest.approx(0.017210482794706376, rel=rel_pin)
    assert a_sw12['slope'] == pytest.approx(1.0103893204049352, rel=rel_pin)
    assert a_sw12['std_err_slope'] == pytest.approx(0.05904753866967937, rel=rel_pin)

    # 3. Recompute and verify the 7-case convecting diagnostic subset (Nu_est >= 2.8)
    mask_conv7 = nu_est_all >= 2.8
    assert int(np.sum(mask_conv7)) == 7
    fit7_live = _ols(
        [-np.log(theta_all[mask_conv7]), np.log(ra_all[mask_conv7])],
        np.log(nu_all[mask_conv7]),
    )
    p7 = data['diagnostic_fits']['convecting_7_cases_nu_korenaga']['multilinear']
    assert fit7_live['beta'] == pytest.approx(0.3112307187764146, rel=rel_pin)
    assert fit7_live['std_err_beta'] == pytest.approx(0.002610547194991246, rel=rel_pin)
    assert fit7_live['alpha'] == pytest.approx(1.1698459658993094, rel=rel_pin)
    assert fit7_live['std_err_alpha'] == pytest.approx(0.028510828252598687, rel=rel_pin)
    assert fit7_live['a'] == pytest.approx(0.5414354264977795, rel=rel_pin)
    assert fit7_live['r_squared'] == pytest.approx(0.9997187397332614, rel=rel_pin)
    for k in ('a', 'alpha', 'beta', 'std_err_alpha', 'std_err_beta', 'r_squared'):
        assert fit7_live[k] == pytest.approx(float(p7[k]), rel=rel_pin)

    b_sw7 = _ols(
        [np.log10(ra_all[mask_ra_12 & mask_conv7])],
        np.log10(nu_all[mask_ra_12 & mask_conv7]),
    )
    a_sw7 = _ols(
        [-np.log10(theta_all[mask_th_12 & mask_conv7])],
        np.log10(nu_all[mask_th_12 & mask_conv7]),
    )
    assert b_sw7['slope'] == pytest.approx(0.3129646100882825, rel=rel_pin)
    assert b_sw7['std_err_slope'] == pytest.approx(0.0037143638400270315, rel=rel_pin)
    assert a_sw7['slope'] == pytest.approx(1.1553316795458288, rel=rel_pin)
    assert a_sw7['std_err_slope'] == pytest.approx(0.011652301638525297, rel=rel_pin)

    # 4. Live EntropySolver steady-state RHS and residual bound across all 5 snapshots
    spec_by_id = {c['case_id']: c for c in data['cases_spec']}
    snaps = data['steady_state_snapshots']

    def _build_case_solver(cid: str, s_top_inf_val: float = 0.25) -> EntropySolver:
        cs = spec_by_id[cid]
        log10_visc = float(np.log10(float(cs['eta_i_Pa_s'])))
        toml_text = f"""[boundary_conditions]
outer_boundary_condition = 5
outer_boundary_value = {fp['T_surf_K']}
inner_boundary_condition = 2
inner_boundary_value = 0.0
emissivity = 1.0
equilibrium_temperature = {fp['T_surf_K']}
core_heat_capacity = 880.0
core_bc = "quasi_steady"

[energy]
conduction = true
convection = true
gravitational_separation = false
mixing = false
radionuclides = true
tidal = false
solver_method = "cvode"
use_jax_jacobian = false
kappah_floor = 0.0
mlt_switch_width = 0.0

[initial_condition]
initial_condition = 1
surface_temperature = {fp['T_i_nominal_K']}
basal_temperature = {fp['T_i_nominal_K']}

[mesh]
outer_radius = {fp['R_out_m']}
inner_radius = {fp['R_in_m']}
number_of_nodes = {fp['number_of_nodes']}
mixing_length_profile = "nearest_boundary"
core_density = {fp['rho_kg_m3']}
eos_method = 1
surface_density = {fp['rho_kg_m3']}
gravitational_acceleration = {fp['g_m_s2']}
adiabatic_bulk_modulus = 260000000000.0
adams_williamson_beta = 0.0
surface_pressure = 0.0
mass_coordinates = false
cmb_cell_thickness = 0.0
surface_cell_thickness = 0.0

[phase_liquid]
density = {fp['rho_kg_m3']}
viscosity = 100.0
heat_capacity = {fp['cp_J_kg_K']}
melt_fraction = 1.0
thermal_conductivity = {fp['k_W_m_K']}
thermal_expansivity = {fp['alpha_1_K']}

[phase_solid]
density = {fp['rho_kg_m3']}
viscosity = {cs['eta_i_Pa_s']}
heat_capacity = {fp['cp_J_kg_K']}
melt_fraction = 0.0
thermal_conductivity = {fp['k_W_m_K']}
thermal_expansivity = {fp['alpha_1_K']}

[phase_solid.rheology]
enabled = true
s_top_inf = {s_top_inf_val}
c_theta = 0.25
mlt_bottom_slope = 1.0
activation_energy = {cs['E_activation_J_per_mol']}
activation_volume = 0.0
arrhenius_t_ref = {fp['T_i_nominal_K']}
yield_stress_c = 1.0e30
yield_stress_mu = 0.0
yield_stress_max = 1.0e30
viscosity_max_log10 = 40.0

[phase_mixed]
latent_heat_of_fusion = 400000.0
rheological_transition_melt_fraction = 0.4
rheological_transition_width = 0.15
solidus = "solidus.dat"
liquidus = "liquidus.dat"
phase = "mixed"
phase_transition_width = 0.01
grain_size = 0.001
matprop_smooth_width = 0.01
const_properties = true
const_rho = {fp['rho_kg_m3']}
const_Cp = {fp['cp_J_kg_K']}
const_alpha = {fp['alpha_1_K']}
const_cond = {fp['k_W_m_K']}
const_log10visc = {log10_visc}
const_T_ref = {fp['T_i_nominal_K']}
const_S_ref = 3000.0

[solver]
start_time = 0.0
end_time = 4.0e10
atol = 1.0e-6
rtol = 1.0e-6
tsurf_poststep_change = 30.0
cvode_output_points = 65

[radionuclide_heating]
name = "const"
t0_years = 0.0
abundance = 1.0
concentration = 1000000.0
heat_production = {cs['H_W_per_kg']}
half_life_years = 1.0e30
"""
        cfg_file = tmp_path / f'{cid}_{s_top_inf_val:.3f}.toml'
        cfg_file.write_text(toml_text, encoding='utf-8')
        p_case = Parameters.from_file(cfg_file)
        sol = EntropySolver(p_case, entropy_eos=None)
        sol.initialize()
        return sol

    # Steady residuals at or below 1e-15 are round-off: macOS and Linux differ by up to 1.6e-17
    # (case_06, residual 3.1e-16); case_01 (7.2e-12) still fails if zeroed or scaled by 1.01.
    rhs_atol = 1.0e-15
    for cid in ('case_01', 'case_03', 'case_06', 'case_07', 'case_12'):
        snap = snaps[cid]
        sol = _build_case_solver(cid, s_top_inf_val=0.25)
        s_vec = np.asarray(snap['S_final'], dtype=float)
        rhs_live = np.asarray(sol._dSdt_single(float(snap['t_end_yr']), s_vec), dtype=float)
        np.testing.assert_allclose(
            rhs_live, np.asarray(snap['rhs_final'], dtype=float), rtol=rel_pin, atol=rhs_atol
        )
        max_abs_rhs = float(np.max(np.abs(rhs_live)))
        assert max_abs_rhs <= steady_rhs_bound
        assert max_abs_rhs == pytest.approx(
            float(snap['max_abs_rhs_J_kg_K_yr']), rel=1.0e-4, abs=rhs_atol
        )
        t_stag_live = float(fp['T_i_nominal_K']) * np.exp(
            (s_vec - 3000.0) / float(fp['cp_J_kg_K'])
        )
        np.testing.assert_allclose(
            t_stag_live, np.asarray(snap['T_stag_final'], dtype=float), rtol=rel_pin, atol=0.0
        )
        r_b = np.asarray(sol.evaluator.mesh.basic.radii, dtype=float).ravel()
        r_s = np.asarray(sol.evaluator.mesh.staggered.radii, dtype=float).ravel()
        d_m = float(fp['D_m'])
        dr_surf_half = 0.5 * float(r_b[-1] - r_b[-2])
        f_top_halfcell = (
            float(fp['k_W_m_K'])
            * (float(t_stag_live[-1]) - float(snap['T_surf_K']))
            / dr_surf_half
        )
        assert f_top_halfcell == pytest.approx(float(snap['F_top_W_m2']), rel=rel_pin)
        ti_kor_live = _korenaga_ti_fixed_point(
            t_stag_live, (r_b[-1] - r_s) / d_m, float(snap['T_surf_K']), float(snap['dTH_K'])
        )
        nu_kor_live = float(snap['dTH_K']) / (ti_kor_live - float(snap['T_surf_K']))
        assert ti_kor_live == pytest.approx(float(snap['T_i_korenaga_K']), rel=rel_pin)
        assert nu_kor_live == pytest.approx(float(snap['Nu_korenaga']), rel=rel_pin)
        assert float(np.max(sol.state._jconv)) == pytest.approx(
            float(snap['jconv_max_W_m2']), rel=rel_pin
        )

    assert float(snaps['case_01']['jconv_max_W_m2']) == pytest.approx(
        0.006272877371770735, rel=rel_pin
    )
    assert float(snaps['case_03']['jconv_max_W_m2']) == pytest.approx(
        0.8228812859671824, rel=rel_pin
    )
    assert float(snaps['case_06']['jconv_max_W_m2']) == pytest.approx(
        7.067637272788733, rel=rel_pin
    )
    assert float(snaps['case_07']['jconv_max_W_m2']) == pytest.approx(
        1.9542045489456001, rel=rel_pin
    )
    assert float(snaps['case_12']['jconv_max_W_m2']) == pytest.approx(
        0.012250231462371627, rel=rel_pin
    )

    # 5. Canaries: asserting pre-run acceptance bounds or perturbing inputs fails
    with pytest.raises(AssertionError):
        assert float(win['beta_min']) <= fit12_live['beta'] <= float(win['beta_max'])
    with pytest.raises(AssertionError):
        assert float(win['alpha_min']) <= fit12_live['alpha'] <= float(win['alpha_max'])
    with pytest.raises(AssertionError):
        assert float(win['beta_min']) <= fit12_real_live['beta'] <= float(win['beta_max'])
    with pytest.raises(AssertionError):
        assert float(win['alpha_min']) <= fit7_live['alpha'] <= float(win['alpha_max'])

    nu_perturbed = nu_all.copy()
    nu_perturbed[0] *= 1.01
    fit_perturbed = _ols([-np.log(theta_all), np.log(ra_all)], np.log(nu_perturbed))
    with pytest.raises(AssertionError):
        assert fit_perturbed['beta'] == pytest.approx(fit12_live['beta'], rel=rel_pin)

    sol_c03_pert = _build_case_solver('case_03', s_top_inf_val=0.26)
    s_c03 = np.asarray(snaps['case_03']['S_final'], dtype=float)
    rhs_c03_pert = np.asarray(
        sol_c03_pert._dSdt_single(float(snaps['case_03']['t_end_yr']), s_c03), dtype=float
    )
    with pytest.raises(AssertionError):
        assert float(np.max(sol_c03_pert.state._jconv)) == pytest.approx(
            float(snaps['case_03']['jconv_max_W_m2']), rel=rel_pin
        )
    with pytest.raises(AssertionError):
        assert float(np.max(np.abs(rhs_c03_pert))) <= steady_rhs_bound
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            rhs_c03_pert,
            np.asarray(snaps['case_03']['rhs_final'], dtype=float),
            rtol=rel_pin,
            atol=rhs_atol,
        )

    def figure():
        import matplotlib.pyplot as plt

        ra_sw = [c for c in cases if c['sweep'] == 'Ra_i']
        th_sw = [c for c in cases if c['sweep'] == 'theta']

        x_ra = np.array([np.log10(float(c['Ra_i'])) for c in ra_sw])
        y_ra = np.array(
            [
                np.log10(float(c['Nu_korenaga']) * (float(c['theta']) ** (4.0 / 3.0)))
                for c in ra_sw
            ]
        )
        x_th = np.array([np.log10(float(c['theta'])) for c in th_sw])
        y_th = np.array(
            [
                np.log10(float(c['Nu_korenaga']) * (float(c['Ra_i']) ** (-1.0 / 3.0)))
                for c in th_sw
            ]
        )

        x_ra_grid = np.array([5.85, 9.15])
        y_ra_fit12 = (
            np.log10(fit12_live['a'])
            + (4.0 / 3.0 - fit12_live['alpha']) * np.log10(15.0)
            + fit12_live['beta'] * x_ra_grid
        )
        y_ra_fit7 = (
            np.log10(fit7_live['a'])
            + (4.0 / 3.0 - fit7_live['alpha']) * np.log10(15.0)
            + fit7_live['beta'] * x_ra_grid
        )
        y_ra_th = np.log10(0.53) + (1.0 / 3.0) * x_ra_grid

        x_th_grid = np.array([0.97, 1.43])
        y_th_fit12 = (
            np.log10(fit12_live['a'])
            + (fit12_live['beta'] - 1.0 / 3.0) * 7.0
            - fit12_live['alpha'] * x_th_grid
        )
        y_th_fit7 = (
            np.log10(fit7_live['a'])
            + (fit7_live['beta'] - 1.0 / 3.0) * 7.0
            - fit7_live['alpha'] * x_th_grid
        )
        y_th_th = np.log10(0.53) - (4.0 / 3.0) * x_th_grid

        plt.rcParams.update(
            {
                'axes.labelsize': 9,
                'xtick.labelsize': 8,
                'ytick.labelsize': 8,
                'legend.fontsize': 6.5,
                'legend.title_fontsize': 6.5,
                'axes.grid': False,
            }
        )
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6))
        cyc = plt.rcParams['axes.prop_cycle'].by_key()['color']

        ax1.plot(x_ra, y_ra, 'o', color=cyc[0], markersize=4.5, label='1D cases')
        ax1.plot(x_ra_grid, y_ra_fit12, '-', color=cyc[1], label='12-case fit')
        ax1.plot(x_ra_grid, y_ra_fit7, '-.', color=cyc[4], label='7-case subset*')
        ax1.plot(x_ra_grid, y_ra_th, '--', color=cyc[2], label='SM00 theory')
        ax1.set(
            xlabel='(a) log10(Ra_i)',
            ylabel='log10(Nu theta^(4/3))',
            xlim=(5.8, 9.2),
            ylim=(1.8, 3.0),
            xticks=[6, 7, 8, 9],
            yticks=[2.0, 2.5, 3.0],
        )
        ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2)

        ax2.plot(x_th, y_th, 'o', color=cyc[0], markersize=4.5, label='1D cases')
        ax2.plot(x_th_grid, y_th_fit12, '-', color=cyc[1], label='12-case fit')
        ax2.plot(x_th_grid, y_th_fit7, '-.', color=cyc[4], label='7-case subset*')
        ax2.plot(x_th_grid, y_th_th, '--', color=cyc[2], label='SM00 theory')
        ax2.set(
            xlabel='(b) log10(theta)',
            ylabel='log10(Nu Ra_i^(-1/3))',
            xlim=(0.96, 1.44),
            ylim=(-2.25, -1.45),
            xticks=[1.0, 1.2, 1.4],
            yticks=[-2.2, -1.8, -1.5],
        )
        ax2.legend(
            loc='upper center',
            bbox_to_anchor=(0.5, -0.24),
            ncol=2,
            title='* diagnostic, outside the window test',
        )

        fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.38, wspace=0.34)
        return fig

    validation_plot(figure, 'ssc_stagnant_lid_scalings')


# The 25 Myr integration can take most of the smoke test timeout under coverage.
@pytest.mark.timeout(600)
def test_benchmark_generators_check_mode_passes_on_committed_jsons() -> None:
    """Run --check on the three SSC benchmark generators that need no entropy tables."""
    from tools.verification import (
        evaluate_mlt_top_slope_calibration as mlt_cal_mod,
    )
    from tools.verification import (
        generate_ssc_0d_reference_benchmarks as ref0d_mod,
    )
    from tools.verification import (
        generate_ssc_scaling_exponents_benchmarks as scaling_mod,
    )

    assert mlt_cal_mod.main(['--check']) == 0
    assert ref0d_mod.main(['--check']) == 0
    assert scaling_mod.main(['--check']) == 0


@needs_eos
@pytest.mark.timeout(430)
def test_solver_wiring_check_mode_passes_with_the_stored_cell_mass(mass_from_tables) -> None:
    """Run --check on the solver-wiring generator with the cell mass that its file holds."""
    from tools.verification import (
        generate_ssc_solver_wiring_benchmarks as wiring_mod,
    )

    assert wiring_mod.main(['--check', '--eos-dir', str(EOS_DIR)]) == 0
