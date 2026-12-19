"""Failure contract of the regime sweep in ``tools/verification/core_regime_sweep.py``.

A failure that the sweep could report as a clean case is counted as a crash instead, the
frozen-mass rates cover the whole freezing range, and the ledger reference converges.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

import tests.test_core_regime_harness as harness
from aragog.core import CoreEnergyBudget, build_core_module_budget

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    'core_regime_sweep', _ROOT / 'tools' / 'verification' / 'core_regime_sweep.py'
)
sweep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sweep)
CASE = {c['id']: c for c in harness.CASES}


def _refuse_below(t_limit, message):
    def guard(budget, t):
        if t < t_limit:
            raise ValueError(message)

    return guard


def test_unnamed_refusal_is_a_crash(monkeypatch):
    """A refusal whose text the harness does not name is a crash, not a pin of kind 'other'."""
    monkeypatch.setattr(
        harness, 'refuse_unmodelled_regime', _refuse_below(4500.0, 'core_module: a new bound')
    )
    rec = sweep.run(CASE['fe_a200'], 50)
    assert rec['refusal'] is None
    assert 'a new bound' in (rec['crash'] or '')


def test_unnamed_refusal_inside_the_bisection_is_a_crash(monkeypatch):
    """An unnamed refusal at a scan state is a crash, also when the bisection towards the state
    before it ends on a named one."""
    temps = harness._scan(harness._budget(CASE['fe_a200']))
    hot, cold = float(temps[1]), float(temps[2])

    def guard(budget, t):
        if t < 0.5 * (hot + cold):
            raise ValueError('core_module: ' + ('a new bound' if t <= cold else 'crystallizes'))

    monkeypatch.setattr(harness, 'refuse_unmodelled_regime', guard)
    assert 'a new bound' in (sweep.run(CASE['fe_a200'], 50)['crash'] or '')


def test_refusal_kind_is_the_one_at_the_stop(monkeypatch):
    """The pinned refusal kind is the one of the bisected stop, not of the scan state below it."""
    temps = harness._scan(harness._budget(CASE['fe_a200']))
    hot, cold = float(temps[1]), float(temps[2])

    def guard(budget, t):
        if t < 0.5 * (hot + cold):
            raise ValueError(
                'core_module: ' + ('crystallizes' if t <= cold else 'outer core holds')
            )

    monkeypatch.setattr(harness, 'refuse_unmodelled_regime', guard)
    assert sweep.run(CASE['fe_a200'], 50)['refusal'] == 'outer_core'


def test_refusal_at_the_first_state_has_no_ledger(monkeypatch):
    """A case refused at its first state reports its stop and no ledger, and does not crash."""
    monkeypatch.setattr(
        harness, 'refuse_unmodelled_regime', _refuse_below(1.0e5, 'core_module: crystallizes')
    )
    rec = sweep.run(CASE['fe_a200'], 50)
    assert rec['crash'] is None
    assert rec['stop'] == pytest.approx(
        float(harness._scan(harness._budget(CASE['fe_a200']))[0])
    )
    assert rec['ledger_max'] is None


def test_one_accepted_state_has_no_ledger(monkeypatch):
    """A case that accepts only the first state of its scan reports no ledger and does not crash."""
    temps = harness._scan(harness._budget(CASE['fe_a200']))
    limit = 0.5 * float(temps[0] + temps[1])
    monkeypatch.setattr(
        harness, 'refuse_unmodelled_regime', _refuse_below(limit, 'core_module: crystallizes')
    )
    rec = sweep.run(CASE['fe_a200'], 50)
    assert rec['crash'] is None
    assert float(temps[1]) < rec['stop'] < float(temps[0])
    assert rec['ledger_max'] is None


def test_non_finite_span_is_a_crash(monkeypatch):
    """A NaN from one ``heat_change`` call over a long span is a crash, not a zero error."""
    change = CoreEnergyBudget.heat_change

    def nan_span(self, t, dt):
        return np.nan if abs(dt) > 100.0 else change(self, t, dt)

    monkeypatch.setattr(CoreEnergyBudget, 'heat_change', nan_span)
    rec = sweep.run(CASE['fe_a200'], 50)
    assert rec['stop'] is not None
    assert 'non-finite' in (rec['crash'] or '')
    assert rec['span_max'] is None
    json.dumps(rec, allow_nan=False)


def test_all_liquid_scan_has_no_first_solid(monkeypatch):
    """A scan with no solid state reports no first solid."""
    build = harness._budget

    def liquid(case):
        budget = build(case)
        budget.regime_batch = lambda temps: np.zeros(np.size(temps), dtype=int)
        return budget

    monkeypatch.setattr(harness, '_budget', liquid)
    rec = sweep.run(CASE['fe_a200'], 50)
    assert rec['path'] == ['fully_liquid']
    assert rec['first_solid'] is None


def test_zero_radial_cells_is_refused(monkeypatch, tmp_path):
    """``--n-radial 0`` is refused before any case runs."""
    empty = tmp_path / 'cases.json'
    empty.write_text(json.dumps({'setup': harness.SETUP, 'cases': []}))
    monkeypatch.setattr(sweep, 'CASE_FILE', empty)
    with pytest.raises(SystemExit):
        sweep.main(['--n-radial', '0'])


def test_write_pins_writes_the_pins_of_a_case(monkeypatch, tmp_path, capsys):
    """``--write-pins`` writes the pins of the sweep into the case file, one case per line, and
    writes nothing when a case crashes."""
    case = CASE['quadratic_depression_ignored_a135']
    pins = tmp_path / 'cases.json'
    blank = {**case, 'path': [], 'first_solid': None, 'stop': None, 'refusal': None}
    pins.write_text(json.dumps({'setup': harness.SETUP, 'cases': [blank]}))
    monkeypatch.setattr(sweep, 'CASE_FILE', pins)
    sweep.main(['--write-pins', '--n-radial', '50'])
    assert 'cases 1  stops 0  crashes 0' in capsys.readouterr().out
    assert pins.read_text().splitlines()[2] == json.dumps(case, separators=(', ', ': '))
    monkeypatch.setattr(
        harness, 'refuse_unmodelled_regime', _refuse_below(1.0e5, 'core_module: a new bound')
    )
    with pytest.raises(SystemExit, match='pins not written'):
        sweep.main(['--write-pins', '--n-radial', '50'])
    assert json.loads(pins.read_text())['cases'] == [case]


def test_write_pins_refuses_a_ledger_failure(monkeypatch, tmp_path, capsys):
    """``--write-pins`` writes nothing when a case fails its ledger check: every ``heat_change``
    off by 1 % gives a ledger and a one-span difference of 0.01, above ``LEDGER_TOL``."""
    case = CASE['quadratic_depression_ignored_a135']
    pins = tmp_path / 'cases.json'
    blank = {**case, 'path': [], 'first_solid': None, 'stop': None, 'refusal': None}
    pins.write_text(json.dumps({'setup': harness.SETUP, 'cases': [blank]}))
    before = pins.read_text()
    monkeypatch.setattr(sweep, 'CASE_FILE', pins)
    change = CoreEnergyBudget.heat_change
    monkeypatch.setattr(
        CoreEnergyBudget, 'heat_change', lambda self, t, d: 1.01 * change(self, t, d)
    )
    with pytest.raises(SystemExit, match='pins not written'):
        sweep.main(['--write-pins', '--n-radial', '50'])
    assert 'crashes 0  ledger above 1e-06: 1' in capsys.readouterr().out
    assert pins.read_text() == before


def test_frozen_rate_covers_the_whole_freezing_range():
    """The largest frozen mass per kelvin of a bottom-up core matches the budget's own largest
    dM_s/dT_cmb from onset to complete freezing, its latent capacity (capacity less secular
    capacity, pure iron) over T_m(r_icb) ds_fusion, to 1 %; this core reaches it more than
    400 K below the first solid."""
    budget = harness._budget(CASE['zalmoxis_0.5me_a1e-05'])
    out = sweep._frozen(budget, 4000)
    temps = np.linspace(float(budget.t_onset) - 0.5, float(budget.t_freeze) + 0.5, 4001)
    t_icb = np.asarray(budget.profiles.adiabat(np.asarray(budget.r_icb_batch(temps)), temps))
    latent = np.asarray(budget.capacity_batch(temps)) - float(budget.secular_capacity())
    rate = latent / (t_icb * budget.ds_fusion)
    assert out['max_dMs_dT_1K'] == pytest.approx(np.max(rate), rel=1e-2)
    assert temps[np.argmax(rate)] < out['t_first_radial'] - 400.0
    assert out['frozen_end'] == pytest.approx(1.0, abs=1e-9)


def test_frozen_handles_a_short_freezing_range():
    """A core that freezes completely less than 100 K below its first solid is no crash and
    reports a frozen fraction of 1 at 100 K."""
    case = {**CASE['zalmoxis_0.5me_a2e-05'], 'alpha': 2.6e-5}
    g, t_m, _, _ = harness._radial(harness._budget(case), 2000)
    assert np.ptp(t_m / g) < 90.0
    rec = sweep.run(case, 2000)
    assert rec['crash'] is None
    assert rec['frozen']['frozen_fraction_100K'] == pytest.approx(1.0, abs=1e-12)


def test_frozen_checks_the_grid_on_a_short_range():
    """A pure iron core that freezes within 20 K keeps the radial check of its latent capacity."""
    setup = harness.SETUP['gaussian_core']
    budget = build_core_module_budget(
        dict(CASE['fe_a135']['params']), r_cmb=3.5e5, p_cmb_fallback=setup['p_cmb']
    )
    g, t_m, _, _ = harness._radial(budget, 2000)
    assert np.ptp(t_m / g) < 20.0
    out = sweep._frozen(budget, 2000)
    assert out['grid_check'] is not None
    assert abs(out['grid_check']) < 1e-3


def test_pin_check_sees_every_refusal_message(monkeypatch):
    """The pin check fails on an unnamed refusal at a scan state, also when the bisection towards
    the state before it ends on the pinned refusal."""
    budget = harness._budget(CASE['fe_a200'])
    first = next(t for t in harness._scan(budget) if harness._refusal(budget, t) is not None)
    real = harness.refuse_unmodelled_regime

    def guard(b, t):
        if t == first:
            raise ValueError('core_module: a new bound')
        real(b, t)

    monkeypatch.setattr(harness, 'refuse_unmodelled_regime', guard)
    with pytest.raises(AssertionError, match='a new bound'):
        harness.test_regime_path_and_first_refusal(CASE['fe_a200'])


def test_ledger_quadrature_converges_on_an_alloy():
    """The ledger reference converges on an enriched alloy, split at the kinks of the budget, and
    one ``heat_change`` call over the span agrees with it."""
    budget = harness._budget(CASE['enriched_o10_si40_h02_a135'])
    try:
        span = sweep._ledger(budget, float(harness._scan(budget)[0]), 3234.38, 0.0)[1]
    except IntegrationWarning as err:
        raise AssertionError(f'ledger quadrature does not converge: {err}') from err
    assert span < sweep.LEDGER_TOL


def test_unconverged_ledger_quadrature_raises(monkeypatch):
    """Without the kinks of the budget the same quadrature does not converge, and the warning
    is raised, so that the sweep counts a crash."""
    monkeypatch.setattr(CoreEnergyBudget, '_kinks', np.empty(0))
    budget = harness._budget(CASE['enriched_o10_si40_h02_a135'])
    with pytest.raises(IntegrationWarning):
        sweep._ledger(budget, float(harness._scan(budget)[0]), 3234.38, 0.0)
