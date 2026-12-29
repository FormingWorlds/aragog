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
@pytest.mark.parametrize(
    'second',
    [
        {'guard': np.nan},
        {'guard': np.inf},
        {'guard': -0.01},
        {'guard': 0.02, 'lid': {'miss_rel': np.nan}},
    ],
)
def test_lid_maximum_rejects_an_invalid_second_call(tmp_path, second):
    """A finite first call can hide a later NaN in either maximum."""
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
        calls=[dict(guard=0.01, lid=dict(miss_rel=-0.001)), second],
    )
    path = tmp_path / 'row'
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit, match='guard'):
        lid.collect(tmp_path / 'out', [path])
    row['calls'][1] = dict(guard=0.02)
    path.write_text(json.dumps(row))
    lid.collect(tmp_path / 'out', [path])
    assert json.loads((tmp_path / 'out').read_text())['K:1:off:default']['guard_max'] == 0.02


@pytest.mark.unit
@pytest.mark.parametrize(
    'status,times,heat,cmb,error',
    [
        (-1, [0, 4, 16], 1, -1, 'failed'),
        (0, [0, 16], 1, -1, 'output times'),
        (1, [0, 1, 2], 1, -1, 'output times'),
        (0, [0, 4, 2], 1, -1, 'output times'),
        (0, [0, np.nan, 16], 1, -1, 'output times'),
        (0, [0, 4, 16], np.nan, -1, 'energy'),
        (0, [0, 4, 16], 1, np.inf, 'energy'),
        (0, [0, 4, 16], 1, 0, 'energy'),
    ],
)
def test_core_onset_refuses_bad_first_call_before_record(
    monkeypatch, status, times, heat, cmb, error
):
    """Refuse the first call before the figure can use its ratio."""
    monkeypatch.syspath_prepend(str(Path(case.__file__).parent))
    import run_core_verification as core

    solver = Mock(_n_stag=2)
    solver._core_module_budget.t_onset = 4000.0
    solver._solution.t = np.array(times)
    solver.get_state.return_value = SimpleNamespace(
        failed=status < 0, status=status, step_dE_core_J=heat, step_dE_F_cmb_J=cmb
    )
    monkeypatch.setattr(core, '_solver_helpers', lambda: ({}, Mock(return_value=solver), dict))
    monkeypatch.setattr(
        core, 'record', Mock(side_effect=lambda *args: pytest.fail('recorded invalid ratio'))
    )
    with pytest.raises(RuntimeError, match=error):
        core.item9_cvode_onset(output_points=2)
    solver.set_cvode_newton_options.assert_called_once_with(
        nonlin_conv_coef=0.1, lsetup_frequency=1, jac_eval_frequency=1
    )
    core.record.assert_not_called()


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize('failed', [True, False])
def test_mesh_files_allow_missing_energy_only_on_failure(tmp_path, monkeypatch, failed):
    """Stop CVODE after one step or inject a bad integral into a successful call."""

    def reject(token):
        """Reject the non-standard constants that Python accepts by default."""
        pytest.fail(token)

    pytest.importorskip('sundials4py')
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    logger = logging.getLogger('fwl.aragog.solver.entropy_solver')
    monkeypatch.setattr(logger, 'handlers', logger.handlers.copy())
    monkeypatch.setattr(logger, 'level', logger.level)
    run = tmp_path / 'run'
    args = [str(run), '--eos-dir', str(EOS_DIR), '--numpy', '--nodes', '12']
    if not failed:
        solve = EntropySolver.solve

        def corrupt(self):
            """Leave the status intact and corrupt one required integral."""
            solve(self)
            assert self.solution.status == 0
            self.solution.energy_integrals['F_int'] = np.inf

        monkeypatch.setattr(EntropySolver, 'solve', corrupt)
        with pytest.raises(ValueError, match='JSON'):
            case.main([*args, '--samples', '0.001'])
        return
    monkeypatch.setitem(case.RUN, 'max_steps', 1)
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


@pytest.mark.unit
def test_onset_requests_a_fresh_jacobian_before_each_solve(monkeypatch):
    """Stop at the second solve and check the Newton setting at both tolerances."""
    monkeypatch.syspath_prepend(str(Path(case.__file__).parent))
    import run_core_verification as core

    calls = []

    def build(*args, **kwargs):
        """Record the options in force when each solver starts."""
        solver = Mock(_n_stag=2)
        solver._core_module_budget.t_onset = 4000.0
        solver._solution.t = [0.0, 8.0, 16.0]
        solver.get_state.return_value = SimpleNamespace(
            failed=False, step_dE_core_J=-2.0, step_dE_F_cmb_J=2.0
        )

        def solve():
            """Check the order before any output can reach the figure."""
            solver.set_cvode_newton_options.assert_called_once_with(
                nonlin_conv_coef=0.1, lsetup_frequency=1, jac_eval_frequency=1
            )
            calls.append(solver.parameters.solver.rtol)
            if len(calls) == 2:
                raise StopIteration

        solver.solve.side_effect = solve
        return solver

    monkeypatch.setattr(core, '_solver_helpers', lambda: ({}, build, dict))
    monkeypatch.setattr(core, 'record', Mock())
    with pytest.raises(StopIteration):
        core.item9_cvode_onset(output_points=2)
    assert calls == [1e-8, 1e-10]
    core.record.assert_called_once_with(9, 'core_vs_cmb_rel_rtol1e-8', 0.0)
