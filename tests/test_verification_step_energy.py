"""Verification tools must distinguish a failed call from a small energy error."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from aragog.solver import EntropySolver
from tests.conftest import EOS_DIR, needs_eos
from tools.verification import run_mesh_refinement_case as case
from tools.verification import run_mesh_refinement_study as study
from tools.verification import run_surface_lid_v5_rows as lid

pytestmark = pytest.mark.timeout(60)


@pytest.mark.unit
def test_failed_call_has_no_lid_guard(monkeypatch):
    """Stop before a failed solve contributes to the guard history."""
    rec = dict(calls=[], handover_t=None)
    cls = lid._solver_class(False, 'default', rec)
    solver = cls.__new__(cls)
    solver._solution = SimpleNamespace(
        status=-1, t=[0, 1], energy_integrals=dict.fromkeys((*lid.POWERS, 'state_heat'), np.nan)
    )
    monkeypatch.setattr(EntropySolver, 'solve', lambda self: None)
    with pytest.raises(RuntimeError, match='failed'):
        solver.solve()
    assert not rec['calls']


@pytest.mark.unit
@pytest.mark.parametrize('guard', [np.nan, np.inf, -np.inf])
def test_lid_maximum_rejects_a_nonfinite_second_guard(tmp_path, guard):
    """A finite first call can hide a later NaN in max()."""
    row = dict(
        commit='abc',
        dirty=False,
        n_nodes=10,
        s_top_inf=0,
        c_theta=1,
        table='K',
        row=1,
        lid=False,
        closure='default',
        result=dict(Nu=1, Ti=1, exceeds_1=0),
        handover_t=None,
        floor_steps=0,
        checked_steps=2,
        calls=[dict(guard=0.01), dict(guard=guard)],
    )
    path = tmp_path / 'row'
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit, match='guard'):
        lid.collect(tmp_path / 'out', [path])
    row['calls'][1]['guard'] = 0.02
    path.write_text(json.dumps(row))
    lid.collect(tmp_path / 'out', [path])
    assert json.loads((tmp_path / 'out').read_text())['K:1:off:default']['guard_max'] == 0.02


@pytest.mark.unit
@pytest.mark.parametrize('failed, count', [(True, 3), (False, 2)])
def test_core_onset_refuses_bad_first_call_before_record(monkeypatch, failed, count):
    """Check the first tolerance even when the second solve can succeed."""
    monkeypatch.syspath_prepend(str(Path(case.__file__).parent))
    import run_core_verification as core

    solver = Mock(_n_stag=2)
    solver._core_module_budget.t_onset = 4000.0
    solver._solution.t = np.arange(count)
    solver.get_state.return_value = SimpleNamespace(
        failed=failed, status=-1 if failed else 0, step_dE_core_J=np.nan, step_dE_F_cmb_J=-1.0
    )
    monkeypatch.setattr(core, '_solver_helpers', lambda: ({}, Mock(return_value=solver), dict))
    monkeypatch.setattr(
        core, 'record', Mock(side_effect=lambda *args: pytest.fail('recorded invalid ratio'))
    )
    with pytest.raises(RuntimeError, match='failed' if failed else 'output times'):
        core.item9_cvode_onset(output_points=2)
    core.record.assert_not_called()


@pytest.mark.smoke
@needs_eos
def test_failed_part_has_null_energy_in_both_mesh_files(tmp_path, monkeypatch):
    """Stop CVODE after one step and read both files with a strict JSON parser."""

    def reject(token):
        """Reject the non-standard constants that Python accepts by default."""
        pytest.fail(token)

    pytest.importorskip('scikits_odes_sundials')
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    logger = logging.getLogger('fwl.aragog.solver.entropy_solver')
    monkeypatch.setattr(logger, 'handlers', logger.handlers.copy())
    monkeypatch.setattr(logger, 'level', logger.level)
    monkeypatch.setitem(case.RUN, 'max_steps', 1)
    run = tmp_path / 'run'
    args = [str(run), '--eos-dir', str(EOS_DIR), '--numpy', '--nodes', '12']
    assert case.main(args) == 3
    (part,) = json.loads((run / 'za.json').read_text(), parse_constant=reject)
    assert part['status'] == -1 and part['F_top_mean_step_integral'] is None
    assert part['energy_integrals']['F_cmb'] is None
    assert all(v is None for v in part['energy_integrals'].values())
    path = tmp_path / 'study.json'
    study.main([str(tmp_path), str(path), 'run'])
    result = json.loads(path.read_text(), parse_constant=reject)['run']
    assert result['status'] == [-1]
    assert result['F_int_J'] == result['F_cmb_J'] == result['F_top_mean_W_m2'] == [None]


@pytest.mark.unit
def test_study_refuses_nonfinite_diagnostics(tmp_path, monkeypatch):
    """Only missing energies have an explicit null representation."""
    monkeypatch.setattr(study, 'run_values', lambda *args: dict(commit='abc', Phi=[np.nan]))
    with pytest.raises(ValueError, match='JSON'):
        study.main([str(tmp_path), str(tmp_path / 'study.json'), 'run'])
