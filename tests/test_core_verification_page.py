"""The core verification page: every tagged number matches the values file, every test it
names exists, and items 4, 5, 6, 9, 10, 11 and 13 of the script reproduce their recorded values."""

from __future__ import annotations

import json
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from tests.conftest import needs_eos

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'docs' / 'Validation' / 'core.md'
VALUES = json.loads(
    (ROOT / 'docs' / 'figures' / 'vv' / 'core_verification_values.json').read_text()
)
ROUNDING = {
    'jvp_vs_fd_max_rel',
    'secular_max_rel',
    'secular_entropy_max_rel',
    'conduction_sink_rel',
    't_cmb_max_abs_diff_before_onset',
}
FLOWS = ('8TW', '12TW', '-2TW', '0TW')
# Values set by the integration: a rounding-level residual, a closure error, the spread between
# two tolerances, or a count of BDF stalls (items 9 and 13)
RUN_SPREAD = {f'identity_{t}' for t in FLOWS} | {
    'erosion_identity',
    'tcen_max_rtol_noise_K',
    'bdf_restarts',
    'core_vs_cmb_rel',
    'reconstructed_cmb_max_rel',
}
# Item 13 differences the page states as present (the unconverged run at rtol 1e-8): at least
# half the value
AT_LEAST_HALF = {'tcen_max_abs_diff_K_rtol1e-8', 'onset_max_abs_diff_myr_rtol1e-8'}
# Item 13 T_cen changes under the mixing constants, of the size of the integration noise: held
# between 0 and 1 K (0.30 K at most under a 1-ulp start temperature)
MIXING_TCEN = {'mixing_tcen_max_K', 'mixing_tcen_min_K'}
# Differences of two solutions that the integration moves by more than 1e-4 of themselves: held to
# 2 to 3 times their largest change under a tighter tolerance, a 1-ulp start or a platform change
BANDS = {
    # item 10, LSODA at rtol 1e-10: these two T_cmb differences move by up to 1.0e-6 K
    **dict.fromkeys(('t_cmb_abs_diff_at_onset', 't_cmb_diff_max_after_onset_K'), 3e-6),
    # item 13: T_cen moves by 0.25 K at -2 TW, 0.024 K or less in the others (Linux 8 TW 0.072 K)
    **{f'tcen_max_abs_diff_K_{t}': 0.6 if t == '-2TW' else 0.2 for t in FLOWS},
    # item 13: the end inner-core radius moves by up to 8.3e-5 of itself
    **dict.fromkeys([f'ricb_end_rel_diff_{t}' for t in FLOWS], 2e-4),
    # item 13, empirical band, twice the spread of the late layer depth (2.2e-3) over the builds of
    # stable_layer_spread.json at one aragog commit and the values file of another commit
    'depth_late_max_rel': 4.4e-3,
    # item 13, the mixing-constant depth change, the eroding end depth and the unconverged run:
    # twice their spread over the process runs of stable_layer_spread.json and this file's value
    'mixing_depth_max_rel': 1.4e-2,
    'erosion_depth_km_end_aragog': 1.5,
    'tcen_max_abs_diff_K_rtol1e-8': 23.0,
    'onset_max_abs_diff_myr_rtol1e-8': 70.0,
}
TAG = re.compile(r'(-?[\d.]+(?:e[-+]?\d+)?)\s?%?<!--k:(\d+)\.([^:>]+)(?::(-?[\d.]+))?-->')


@pytest.mark.unit
def test_page_numbers_match_the_values():
    """A tagged number equals its value times the optional factor to the last digit shown."""
    text = PAGE.read_text()
    tags = TAG.findall(text)
    assert len(tags) == text.count('<!--k:') > 100
    for shown, item, key, factor in tags:
        value = VALUES[item][key] * float(factor or 1)
        half_digit = 0.5 * 10.0 ** Decimal(shown).as_tuple().exponent
        assert abs(float(shown) - value) <= half_digit * (1 + 1e-9), (item, key, shown, value)


@pytest.mark.unit
def test_tests_named_on_the_page_exist():
    """`tests/x.py::name` and the `::name` shorthand after it point at real test functions."""
    path = None
    for file, name in re.findall(r'`(tests/\w+\.py)?(?:::(\w+))?`', PAGE.read_text()):
        path = ROOT / file if file else path
        if file or name:
            assert path.exists(), path
            assert not name or f'def {name}(' in path.read_text(), (path.name, name)


@pytest.mark.unit
def test_the_spread_runs_start_from_the_stored_stable_layer_run():
    """The base run of stable_layer_spread.json, from which section 13 takes its changes, holds
    the item 13 values of the values file."""
    spread = ROOT / 'tools' / 'verification' / 'data' / 'stable_layer_spread.json'
    base = json.loads(spread.read_text())['runs']['base']
    assert base and base.keys() <= VALUES['13'].keys(), base.keys() - VALUES['13'].keys()
    assert base == {k: VALUES['13'][k] for k in base}


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The verification script with its figures sent to a temporary folder."""
    sys.path.insert(0, str(ROOT / 'tools' / 'verification'))
    import run_core_verification as script

    monkeypatch.setattr(script, 'OUT', tmp_path)
    monkeypatch.setattr(script, 'VALUES', {})
    yield script
    sys.path.remove(str(ROOT / 'tools' / 'verification'))


@pytest.mark.unit
def test_the_values_file_is_the_dump_of_its_values(monkeypatch):
    """The values file is the text of ``dump_values`` of its items: one top-level item per
    line and no indented line. The writer module imports no JAX, so this unit test runs
    without the ``jax`` extra."""
    monkeypatch.syspath_prepend(str(ROOT / 'tools' / 'verification'))
    from _values_io import dump_values

    text = (ROOT / 'docs' / 'figures' / 'vv' / 'core_verification_values.json').read_text()
    assert dump_values(VALUES) == text
    lines = text.splitlines()
    assert len(lines) == len(VALUES) + 2
    assert not [ln for ln in lines if ln[:1].isspace()]


def _holds(key, value, want):
    """A value in ROUNDING or RUN_SPREAD may not double, one in MIXING_TCEN lies between 0 and
    1 K, one in AT_LEAST_HALF is at least half its value, one in BANDS within its band, every
    other number holds to 1e-4 except the default core heat residual (5e-4)."""
    if key == 'core_vs_cmb_rel_rtol1e-8':
        return value == pytest.approx(want, rel=5e-4, abs=0.0)
    if key in MIXING_TCEN:
        return 0 < value < 1.0
    if key in ROUNDING or key in RUN_SPREAD:
        return abs(value) <= 2.0 * abs(want) + 1e-15
    if key in AT_LEAST_HALF and value < 0.5 * want:
        return False
    if key in BANDS:
        return abs(value - want) <= BANDS[key]
    return value == pytest.approx(want, rel=1e-4, abs=1e-12)


@pytest.mark.unit
def test_the_bands_hold_the_recorded_runs_and_bound_both_sides():
    """Every process run and library build run of item 13 in stable_layer_spread.json holds;
    the bands of the 4 keys of the process runs and of the late layer depth of the build runs are
    twice their spread over those runs and the values file (rounded up); _holds
    applies every band on both sides (for the 2 unconverged differences the lower side through
    the half floor); those 2 fail below half their value, while the mixing-constant depth change,
    which the page states as not resolved, is held by its band alone; and the page gives the
    largest values of these runs."""
    spread = json.loads((ROOT / 'tools/verification/data/stable_layer_spread.json').read_text())
    runs, file13 = spread['process_runs']['runs'], VALUES['13']
    assert len(runs) == 10
    tcen, onset, mix = (
        'tcen_max_abs_diff_K_rtol1e-8',
        'onset_max_abs_diff_myr_rtol1e-8',
        'mixing_depth_max_rel',
    )
    builds = spread['builds']['runs']
    assert len(builds) == 4 and builds.keys() == spread['builds']['versions'].keys()
    for key, group in [(k, runs) for k in (tcen, onset, mix, 'erosion_depth_km_end_aragog')] + [
        ('depth_late_max_rel', builds)
    ]:
        vals = [run[key] for run in group.values()] + [file13[key]]
        assert 2.0 <= BANDS[key] / (max(vals) - min(vals)) < 2.1, key
        for name, run in group.items():
            assert _holds(key, run[key], file13[key]), (name, key, run[key])
    for key, band in BANDS.items():
        want = next((item[key] for item in VALUES.values() if key in item), None)
        assert want is not None, key
        assert not _holds(key, want + 1.01 * band, want), key
        assert not _holds(key, want - 1.01 * band, want), key
    for key in (tcen, onset):
        assert _holds(key, 0.51 * file13[key], file13[key]), key
        assert not _holds(key, 0.0, file13[key]), key
        assert not _holds(key, 0.49 * file13[key], file13[key]), key
    assert _holds(mix, 0.49 * file13[mix], file13[mix]) and _holds(mix, 0.0, file13[mix])
    top = {key: max(run[key] for run in runs.values()) for key in (tcen, onset, mix)}
    page = PAGE.read_text()
    assert f'reach {top[tcen]:.0f} K and {top[onset]:.0f} Myr' in page
    assert f'reaches {100 * top[mix]:.1f} %' in page
    late = [100 * run['depth_late_max_rel'] for run in builds.values()]
    assert f'{len(builds)} runs of one aragog version with different libraries' in page
    assert f'give {min(late):.2f} % to {max(late):.2f} %, against ' in page
    assert f'{100 * file13["depth_late_max_rel"]:.2f} % for the values file' in page
    assert f'within {100 * BANDS["depth_late_max_rel"]:.2f} percentage points of' in page
    same = ('macos_conda_openblas', 'macos_pypi_accelerate_a')
    assert len({spread['builds']['versions'][k].split(' (')[0] for k in same}) == 1
    pair = [100 * builds[k]['depth_late_max_rel'] for k in same]
    assert f'which give {pair[0]:.2f} % and {pair[1]:.2f} %' in page
    late_file = f'{100 * file13["depth_late_max_rel"]:.2f}<!--k:13.depth_late_max_rel:100-->'
    assert f'{late_file} % in the run of the values file' in page


def _reproduces(script, item):
    """Run one item and compare every value it records with the values file."""
    script.ITEMS[item]()
    got, want = script.VALUES[str(item)], VALUES[str(item)]
    assert got.keys() == want.keys()
    bad = [(k, v, want[k]) for k, v in got.items() if not _holds(k, v, want[k])]
    assert not bad, bad
    return got


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_the_cmb_flux_law_of_section_3_reproduces(script):
    """A hot core takes the boundary-layer flux over either base (below conduction over the
    solid one), a cold core conducts across the half cell, and the slope is 4/3."""
    got = _reproduces(script, 3)
    assert abs(got['convective_slope'] - 4.0 / 3.0) < 1e-9
    assert got['q_solid_100K'] < 0.1 * 100.0 * got['conduction_slope']
    assert got['cold_core_flux_equals_conduction'] < 1e-8


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_inner_core_radius_grows_as_the_square_root_of_undercooling(script):
    got = _reproduces(script, 4)
    assert abs(got['sqrt_slope'] - 0.5) < 1e-3 and got['jvp_vs_fd_max_rel'] < 1e-5


@pytest.mark.slow
@pytest.mark.reference_pinned
def test_the_earth_budget_meets_nimmo_tables_4_and_5(script):
    """Every energy and entropy term of Nimmo (2015, Table 4) and the cooling rate hold to 2 %
    at both heat flows; four quantities are documented exceptions, held at their measured
    values: the growth rate (aragog's C_r against the printed one), the inner-core age (Table 4
    divides the drop by the present cooling rate), W_s and W_tot (the chapter's own Table 4
    capacity times its 60 K drop is 4 % below its Table 5 W_s)."""
    got = _reproduces(script, 5)
    for flow in ('15.2TW', '12TW'):
        for term in ('Qs', 'QL', 'Qg', 'Qk', 'Es', 'EL', 'Eg', 'Ek', 'cooling'):
            assert abs(got[f'{term}_ratio_{flow}'] - 1.0) < 0.02, (term, flow)
        assert got[f'growth_ratio_{flow}'] == pytest.approx(1.024, abs=1e-3)
    assert got['age_ratio_15.2TW'] == pytest.approx(0.786, abs=1e-3)
    assert got['age_ratio_12TW'] == pytest.approx(0.783, abs=1e-3)
    assert got['Ws_ratio'] == pytest.approx(0.947, abs=1e-3)
    assert got['Wtot_ratio'] == pytest.approx(0.967, abs=1e-3)
    assert abs(got['WL_ratio'] - 1.0) < 0.02 and abs(got['Wg_ratio'] - 1.0) < 0.02
    assert got['Ws_from_table4_1e28J'] / 11.6 == pytest.approx(0.957, abs=1e-3)


@pytest.mark.slow
@pytest.mark.reference_pinned
def test_budget_terms_match_the_thermal_history_table(script):
    got = _reproduces(script, 6)
    inputs = script._thermal_history()[0]['inputs']  # sections 5 and 7 use the same core
    assert {k: inputs[k] for k in script.NIMMO} == script.NIMMO
    assert max(got[f'{k}_max_rel'] for k in ('secular', 'latent', 'latent_entropy')) < 1e-3
    assert got['gravitational_enrichment_corrected_max_rel'] < 1e-3


@needs_eos
@pytest.mark.slow
@pytest.mark.physics_invariant
def test_a_cvode_solve_across_the_onset_closes_its_heat(script):
    got = _reproduces(script, 9)
    assert 0 < got['core_vs_cmb_rel'] < 1e-6
    assert 0 <= got['core_vs_cmb_rel_rtol1e-8'] < 1e-6


@pytest.mark.slow
@pytest.mark.reference_pinned
def test_core_history_matches_the_thermal_history_table(script):
    got = _reproduces(script, 10)
    assert got['t_cmb_max_abs_diff'] < 0.2 and got['onset_myr_aragog'] == got['onset_myr_leeds']
    assert got['t_cen_max_abs_diff'] < 1.0 and got['r_icb_end_rel_diff'] < 0.01


@pytest.mark.slow
@pytest.mark.physics_invariant
def test_coupled_tables_reproduce_the_page(script):
    got = _reproduces(script, 11)
    assert got['wrong_sign_rows_energy_balance'] == got['rows_energy_balance']
    for case, bound in (('1me', 1e-6), ('1me_rtol1e-10', 1e-6), ('3me', 5e-6), ('5me', 5e-6)):
        assert got[f'closure_max_after_1kyr_{case}'] < bound
        assert got[f'closure_end_{case}'] < bound
        assert got[f'closure_first_call_{case}'] < 3e-4  # 1.5e-4 at 1 Earth mass
    for case in ('core_module', '3me', '5me', 'wb_1me'):
        assert got[f'wrong_sign_rows_{case}'] == 0 < got[f'rows_{case}']
        assert got[f'zero_flux_rows_{case}'] <= 1
    for mass in ('1me', '3me', '5me'):  # no inner core in any run
        assert got[f't_cmb_end_K_{mass}'] > max(
            got[f't_onset_K_{mass}'], got[f't_freeze_K_{mass}']
        )
    assert got['t_freeze_K_1me'] < got['t_onset_K_1me']  # bottom-up at 1 Earth mass
    assert (
        got['t_freeze_K_3me'] > got['t_onset_K_3me']
        and got['t_freeze_K_5me'] > got['t_onset_K_5me']
    )
    # E1, bounds set before the runs: 5 % on times and fluxes, 10 K on temperatures
    assert got['e1_bounded_max_d_160_320'] < 0.05 and got['e1_bounded_max_d_80_rtol'] < 1e-3
    assert got['e1_T_core_bf_d_160_320'] < 10.0 and got['e1_T_core_end_d_160_320'] < 10.0
    assert got['e1_T_core_bf_d_80_rtol'] < 0.01
    for pair in ('40_80', '80_160', '160_320'):  # a half-cell conduction flux would double
        assert got[f'e1_late_max_d_{pair}'] < 0.1


@pytest.mark.slow
@pytest.mark.reference_pinned
def test_the_stable_layer_meets_the_thermal_history_bounds(script):
    """Layers under fixed CMB flows stay within the bounds against thermal_history: T_cmb 5 K,
    T_cen 10 K, theta-0.1 depth within a factor 1.5, the inner core within 2 % at the end with
    its onset within 5 %. Under the eroding flow the centre temperature, once the shell has mixed,
    stays within 0.05 K of aragog without a layer, the stored heat drains in the time the shell
    takes to mix, and the layer re-forms to a depth within a factor 1.5. The heat rates of core
    and shell equal the CMB flow at every sample."""
    got = _reproduces(script, 13)
    # both mixing constants reach the shell
    assert got['mixing_tcen_min_K'] > 0 and got['mixing_depth_max_rel'] > 0
    for t in FLOWS:
        assert got[f'identity_{t}'] < 1e-12
        assert got[f'tcmb_max_abs_diff_K_{t}'] < 5.0
        assert got[f'tcen_max_abs_diff_K_{t}'] < 10.0
        assert 1 / 1.5 < got[f'layer_ratio_min_{t}'] <= got[f'layer_ratio_max_{t}'] < 1.5
        assert got[f'ricb_end_rel_diff_{t}'] < 0.02
        assert got[f'onset_myr_aragog_{t}'] == pytest.approx(
            got[f'onset_myr_leeds_{t}'], rel=0.05
        )
    assert got['tcmb_max_diff_sign_max'] < 0  # aragog colder at the largest difference
    assert got['erosion_identity'] < 1e-12
    assert got['erosion_tcen_self_max_K'] < 0.05
    eroding = got['erosion_removed_myr_aragog'] - got['erosion_start_myr']
    assert got['erosion_drain_myr'] == pytest.approx(eroding, rel=0.05)
    reformed = got['erosion_depth_km_end_aragog'] / got['erosion_depth_km_end_leeds']
    assert 1 / 1.5 < reformed < 1.5
