"""Failure contract of the regime sweep in ``tools/verification/core_regime_sweep.py``.

A failure that the sweep could report as a clean case is counted as a crash instead, a ledger
failure writes no pins, and the ledger reference converges.
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

import tests.test_core_regime_harness as harness
from aragog.core import CoreEnergyBudget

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
    rec = sweep.run(CASE['fe_a200'])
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
    assert 'a new bound' in (sweep.run(CASE['fe_a200'])['crash'] or '')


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
    assert sweep.run(CASE['fe_a200'])['refusal'] == 'outer_core'


def test_refusal_at_the_first_state_has_no_ledger(monkeypatch):
    """A case refused at its first state reports its stop and no ledger, and does not crash."""
    monkeypatch.setattr(
        harness, 'refuse_unmodelled_regime', _refuse_below(1.0e5, 'core_module: crystallizes')
    )
    rec = sweep.run(CASE['fe_a200'])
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
    rec = sweep.run(CASE['fe_a200'])
    assert rec['crash'] is None
    assert float(temps[1]) < rec['stop'] < float(temps[0])
    assert rec['ledger_max'] is None


def test_non_finite_span_is_a_crash(monkeypatch):
    """A NaN from one ``heat_change`` call over a long span is a crash, not a zero error."""
    change = CoreEnergyBudget.heat_change

    def nan_span(self, t, dt):
        return np.nan if abs(dt) > 100.0 else change(self, t, dt)

    monkeypatch.setattr(CoreEnergyBudget, 'heat_change', nan_span)
    rec = sweep.run(CASE['fe_a200'])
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
    rec = sweep.run(CASE['fe_a200'])
    assert rec['path'] == ['fully_liquid']
    assert rec['first_solid'] is None


def test_write_pins_writes_the_pins_of_a_case(monkeypatch, tmp_path, capsys):
    """``--write-pins`` writes the pins of the sweep into the case file, one case per line, and
    writes nothing when a case crashes."""
    case = CASE['quadratic_depression_ignored_a135']
    pins = tmp_path / 'cases.json'
    blank = {**case, 'path': [], 'first_solid': None, 'stop': None, 'refusal': None}
    pins.write_text(json.dumps({'setup': harness.SETUP, 'cases': [blank]}))
    monkeypatch.setattr(sweep, 'CASE_FILE', pins)
    sweep.main(['--write-pins'])
    assert 'cases 1  stops 0  crashes 0' in capsys.readouterr().out
    assert pins.read_text().splitlines()[2] == json.dumps(case, separators=(', ', ': '))
    monkeypatch.setattr(
        harness, 'refuse_unmodelled_regime', _refuse_below(1.0e5, 'core_module: a new bound')
    )
    with pytest.raises(SystemExit, match='pins not written'):
        sweep.main(['--write-pins'])
    assert json.loads(pins.read_text())['cases'] == [case]


def _blank_pins(monkeypatch, tmp_path):
    """Case file with one case and empty pins, set as the sweep's case file; its text."""
    case = CASE['quadratic_depression_ignored_a135']
    pins = tmp_path / 'cases.json'
    blank = {**case, 'path': [], 'first_solid': None, 'stop': None, 'refusal': None}
    pins.write_text(json.dumps({'setup': harness.SETUP, 'cases': [blank]}))
    monkeypatch.setattr(sweep, 'CASE_FILE', pins)
    return pins, pins.read_text()


def test_write_pins_refuses_a_ledger_failure(monkeypatch, tmp_path, capsys):
    """``--write-pins`` writes nothing when a case fails its ledger check: every ``heat_change``
    off by 1 % gives a ledger and a one-span difference of 0.01, above ``LEDGER_TOL``."""
    pins, before = _blank_pins(monkeypatch, tmp_path)
    change = CoreEnergyBudget.heat_change
    monkeypatch.setattr(
        CoreEnergyBudget, 'heat_change', lambda self, t, d: 1.01 * change(self, t, d)
    )
    with pytest.raises(SystemExit, match='pins not written'):
        sweep.main(['--write-pins'])
    assert 'crashes 0  ledger above 1e-06: 1' in capsys.readouterr().out
    assert pins.read_text() == before


@pytest.mark.parametrize('worst', [(2e-6, 0.0), (0.0, 2e-6)], ids=['ledger', 'span'])
def test_write_pins_refuses_either_ledger_count(monkeypatch, tmp_path, worst):
    """The ledger or the one-span difference alone above ``LEDGER_TOL`` stops ``--write-pins``."""
    pins, before = _blank_pins(monkeypatch, tmp_path)
    monkeypatch.setattr(sweep, '_ledger', lambda budget, top, t, booked: (*worst, booked))
    with pytest.raises(SystemExit, match='pins not written'):
        sweep.main(['--write-pins'])
    assert pins.read_text() == before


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
    span = sweep._ledger(budget, float(harness._scan(budget)[0]), 3234.38, 0.0)[1]
    assert span < sweep.LEDGER_TOL


def test_unconverged_ledger_quadrature_is_a_crash(monkeypatch):
    """A quadrature warning in the ledger is raised, and the sweep counts the case as a crash."""

    def quad(*args, **kwargs):
        warnings.warn(
            'the maximum number of subdivisions has been achieved', IntegrationWarning
        )
        return 0.0, 0.0

    monkeypatch.setattr(sweep, 'quad', quad)
    assert (sweep.run(CASE['fe_a135'])['crash'] or '').startswith('IntegrationWarning')
