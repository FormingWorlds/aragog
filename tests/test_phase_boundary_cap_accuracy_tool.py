"""``tools/verification/run_phase_boundary_cap_accuracy.py``: the 1 yr reference of the accuracy table."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location(
    'run_phase_boundary_cap_accuracy',
    Path(__file__).resolve().parents[1]
    / 'tools'
    / 'verification'
    / 'run_phase_boundary_cap_accuracy.py',
)
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)


def test_one_year_steps_replace_every_max_step():
    """Each CVODE solve runs at max_step = 1 yr / t_ref, whatever the caller passes."""
    seen = []
    s = types.SimpleNamespace(
        _solve_cvode=lambda *a, **kw: seen.append(kw['max_step']),
        _build_nondim_scales=lambda: types.SimpleNamespace(t_ref=0.25),
    )
    v1._one_year_steps(s)
    for h in (31557.6, np.inf, 0.1):
        s._solve_cvode(0.0, 1.0, max_step=h)
    assert seen == [4.0, 4.0, 4.0]


@pytest.fixture
def fake_main(monkeypatch):
    """Run ``main`` with the given ``run_case`` and no EOS table."""
    monkeypatch.setenv('ARAGOG_TEST_EOS_DIR', 'E')
    monkeypatch.setattr(v1, 'EntropyEOS', lambda _eos_dir: None)
    return lambda run_case: monkeypatch.setattr(v1, 'run_case', run_case)


def test_main_runs_only_the_reference_at_one_year(fake_main):
    """The 'fixed' 1e-10 reference forces max_step 1 yr; the three compared runs do not."""
    calls = []

    def run_case(eos, case, mode, tol, one_year=False, start=0):
        calls.append((mode, tol, one_year))
        return np.zeros(2), 1, 1

    fake_main(run_case)
    assert v1.main(['A']) == 0
    assert calls == [
        ('fixed', 1e-10, True),
        ('fixed', 1e-8, False),
        ('rate', 1e-8, False),
        ('rate', 1e-10, False),
    ]


@pytest.mark.parametrize(
    'scale, check, code', [(2.0, False, 0), (2.0, True, 1), (0.5, True, 0)]
)
def test_main_check_exits_1_only_when_rate_exceeds_the_bound(
    fake_main, capsys, scale, check, code
):
    """With --check, a 'rate' run at 1e-8 above the bound names its case and returns 1."""

    def run_case(eos, case, mode, tol, one_year=False, start=0):
        T = np.full(2, v1.RATE_BOUND_K * scale if (mode, tol) == ('rate', 1e-8) else 0.0)
        return T, 1, 1

    fake_main(run_case)
    assert v1.main(['A', 'B'], check=check) == code
    assert ('case(s) A, B' in capsys.readouterr().out) == bool(code)


def test_main_starts_reports_the_largest_error_and_checks_it(fake_main, capsys):
    """With 3 starts, each 'rate' run gets starts 0 to 2, and one bad start fails the check."""
    seen = []

    def run_case(eos, case, mode, tol, one_year=False, start=0):
        seen.append((mode, tol, start))
        error = v1.RATE_BOUND_K * (0.25, 2.0, 0.5)[start]
        return np.full(2, error if (mode, tol) == ('rate', 1e-8) else 0.0), start, 10 + start

    fake_main(run_case)
    assert v1.main(['A'], check=True, starts=3) == 1
    assert [k for mode, tol, k in seen if (mode, tol) == ('rate', 1e-8)] == [0, 1, 2]
    assert [k for mode, _, k in seen if mode == 'fixed'] == [0, 0]
    row = [c.strip() for c in capsys.readouterr().out.splitlines()[2].strip('|').split('|')]
    assert row[2] == '0 / 0'
    assert [float(c.split()[0]) for c in row[4:7]] == pytest.approx([4e-4, 0.0, 5e-5])
    assert row[7] == '10'


@pytest.mark.parametrize('value', [np.nan, np.inf])
@pytest.mark.parametrize(
    'run',
    [
        ('fixed', 1e-10, 0),
        ('fixed', 1e-8, 0),
        ('rate', 1e-8, 0),
        ('rate', 1e-8, 2),
        ('rate', 1e-10, 1),
    ],
)
def test_main_check_fails_on_a_temperature_that_is_not_finite(fake_main, capsys, run, value):
    """One cell without a finite temperature, in the reference or in any start, fails the check."""

    def run_case(eos, case, mode, tol, one_year=False, start=0):
        return np.array([1.0, value if (mode, tol, start) == run else 1.0]), 1, 1

    fake_main(run_case)
    assert v1.main(['A'], check=True, starts=3) == 1
    assert 'case(s) A' in capsys.readouterr().out
    assert v1.main(['A'], starts=3) == 0


def test_cli_passes_each_option_to_main(monkeypatch):
    """The options reach ``main``; without a case name all cases run once at their own width."""
    seen = []
    monkeypatch.setattr(v1, 'main', lambda *args: seen.append(args) or 3)
    assert v1.cli(['--check', '--width=0', '--starts=6', 'B', 'A']) == 3
    assert v1.cli([]) == 3
    assert seen == [(['B', 'A'], True, 0.0, 6), (list('ABCD'), False, None, 1)]


@pytest.mark.parametrize(
    'argv',
    [
        ['--starts=0'],
        ['--starts=-1'],
        ['--starts'],
        ['--starts=1.5'],
        ['--width'],
        ['--chek'],
        ['E'],
    ],
    ids=' '.join,
)
def test_cli_refuses_a_wrong_option_before_any_run(monkeypatch, capsys, argv):
    """A start count below 1, an option without its value and an unknown name end with status 2."""
    monkeypatch.setattr(v1, 'main', lambda *args: pytest.fail('a run started'))
    with pytest.raises(SystemExit) as stop:
        v1.cli(argv)
    assert stop.value.code == 2
    assert argv[0].split('=')[0] in capsys.readouterr().err
