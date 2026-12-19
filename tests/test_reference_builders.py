"""The stored CVODE call ``reference/cvode_call_3099.npz`` and the guards of its builder and of the
case_06 builder.

Module under test: ``tests/reference/build_cvode_call_3099.py`` (``cut_eos``, ``windows``,
``decode``, ``load_fixture``, ``commit``) and ``tests/reference/build_ssc_case_06_law.py``
(``main``, ``commit``).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import aragog
from tests.reference import build_cvode_call_3099 as b3099
from tests.reference import build_ssc_case_06_law as b06

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
SHA = 'a' * 40


@pytest.fixture(scope='module')
def fix():
    """The stored call, decoded."""
    return b3099.load_fixture(Path(__file__).parent / 'reference' / 'cvode_call_3099.npz')


def test_the_stored_reference_is_finite_and_its_tubes_hold_the_bound(fix):
    """Radau end state finite for every cell and the CMB gradient; one tube per cell and one scalar
    tube for the node, each >= 1e-3 J/kg/K, the node tube below the Radau node change of the
    whole call; times that span the stored call; one mask per table, of its shape."""
    m, n = fix['meta'], fix['meta']['n']
    assert fix['yr'].shape == fix['y0'].shape == (n + 1,)
    assert np.all(np.isfinite(fix['yr'])) and np.all(np.isfinite(fix['y0']))
    assert fix['tube'].shape == (n,) and np.all(np.isfinite(fix['tube']))
    assert np.all(fix['tube'] >= b3099.BOUND)
    assert np.shape(fix['tube_node']) == ()
    assert b3099.BOUND <= fix['tube_node'] < abs(m['radau_dS_cmb_node'])
    assert fix['tspan'][0] == m['t0'] and fix['tspan'][-1] == m['t1']
    for k in b3099.TABLES:
        assert fix['kept'][k].shape == np.shape(getattr(fix['consts'][1], k)._values)


def test_a_reference_with_an_infinite_cell_tube_fails_the_check(fix):
    """An infinite tube would take its cell out of the ratio to the Radau reference."""
    tube = fix['tube'].copy()
    tube[18] = np.inf
    with pytest.raises(AssertionError):
        test_the_stored_reference_is_finite_and_its_tubes_hold_the_bound(dict(fix, tube=tube))


def test_a_cut_of_the_stored_tables_gives_the_stored_tables_and_masks(fix):
    """``cut_eos`` with the windows of the call, on the stored tables, keeps the same entries with
    the same values: the stored padding is the nearest kept value of each row, and the stored
    masks mark the kept entries."""
    eos = fix['consts'][1]
    small, kept = b3099.cut_eos(
        eos, *b3099.windows(fix['data'], eos, fix['y0'], fix['sc'], fix['meta']['off'])
    )
    for k in b3099.TABLES:
        np.testing.assert_array_equal(kept[k], fix['kept'][k])
        np.testing.assert_array_equal(getattr(small, k)._values, getattr(eos, k)._values)
        assert 0 < kept[k].sum() < kept[k].size


def test_cutting_the_tables_at_their_last_pressure_keeps_that_row(fix):
    """``cut_eos`` with the deepest pressure of the tables keeps every row instead of reading past
    the last one."""
    eos = fix['consts'][1]
    win = b3099.windows(fix['data'], eos, fix['y0'], fix['sc'], fix['meta']['off'])[1]
    small, masks = b3099.cut_eos(eos, eos._temperature_melt.P_max, win)
    for name in b3099.TABLES:
        assert getattr(small, name).P_max == getattr(eos, name).P_max
        assert masks[name].shape == np.shape(getattr(small, name)._values)


@pytest.mark.parametrize(
    'spec', [{'t': 'bogus'}, {'t': 'objx', 'cls': 'builtins.dict', 'f': {}}]
)
def test_the_decoder_refuses_an_unknown_tag(spec):
    """A tag the encoder does not write is refused, not read as a class description."""
    with pytest.raises(ValueError, match='unknown tag'):
        b3099.decode(spec, {})


def _git(seen, status='', head=SHA):
    """A ``subprocess.run`` for the builders: records each command, gives ``status`` to ``git
    status`` and ``head`` to ``git rev-parse``."""

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, status if 'status' in cmd else head + '\n', ''
        )

    return run


@pytest.mark.parametrize('module', [b3099, b06], ids=['3099', 'case_06'])
def test_a_builder_records_the_commit_of_a_clean_tree_with_its_inputs(monkeypatch, module):
    """A clean tree gives HEAD, and the change check covers src, the builder itself and, for
    case_06, tools and the case list."""
    seen = []
    monkeypatch.setattr(module.subprocess, 'run', _git(seen))
    assert module.commit() == SHA
    paths = next(c for c in seen if 'status' in c)
    assert '--untracked-files=all' in paths
    paths = paths[paths.index('--') + 1 :]
    want = {'src', str(Path(module.__file__).resolve().relative_to(module.ROOT))}
    if module is b06:
        want |= {'tools', 'tests/reference/ssc_scaling_exponents_benchmarks.json'}
    assert set(paths) == want


@pytest.mark.parametrize('module', [b3099, b06], ids=['3099', 'case_06'])
@pytest.mark.parametrize(
    'status, head, where',
    [
        (' M src/aragog/solver/entropy_solver.py\n', SHA, None),
        (' M tools/verification/_ssc_helpers.py\n', SHA, None),
        ('', 'not a sha', None),
        ('', SHA, '/elsewhere/aragog/__init__.py'),
    ],
    ids=['src', 'tools', 'head', 'other-aragog'],
)
def test_a_builder_refuses_a_source_tree_it_cannot_name(
    monkeypatch, module, status, head, where
):
    """A change in the checked paths, a HEAD that is not a commit hash, or an aragog imported from
    another tree gives no commit."""
    monkeypatch.setattr(module.subprocess, 'run', _git([], status, head))
    if where:
        monkeypatch.setattr(aragog, '__file__', where)
    with pytest.raises(RuntimeError, match='no clean commit'):
        module.commit()


@pytest.fixture
def case06(tmp_path, monkeypatch):
    """Run the case_06 builder on a given status, max |dS/dt| and F_bal, with the stored law state
    as the solve; return the run and its destination, which holds 'kept' before the run."""
    snap = json.loads((Path(b06.__file__).parent / 'ssc_case_06_onset_law.json').read_text())
    for k in ('mlt_switch_width', 'git_commit', 'generator'):
        snap.pop(k)
    monkeypatch.setattr(b06, 'commit', lambda: SHA)
    dst = tmp_path / 'case_06.json'
    dst.write_text('kept', encoding='utf-8')

    def run(status=0, rhs=0.0, bal=1.0):
        result = {'status': status, 'F_bal': bal}, dict(snap, max_abs_rhs_J_kg_K_yr=rhs)
        monkeypatch.setattr(b06, 'run_single_steady_case', lambda spec: result)
        b06.main(str(dst))
        return snap

    return run, dst


BAL_TOL = 2.621e-5  # MAX_RHS max(T) / (H yr) of the stored state


@pytest.mark.parametrize(
    'status, rhs, bal',
    [
        (-1, 0.0, 1.0),
        (1, 0.0, 1.0),
        (0, 1.0e-9, 1.0),
        (0, 2.0e-9, 1.0),
        (0, float('nan'), 1.0),
        (0, -2.0e-9, 1.0),
        (0, -float('inf'), 1.0),
        (0, 0.0, 0.5),
        (0, 0.0, 1.0 + 1.01 * BAL_TOL),
        (0, 0.0, float('nan')),
    ],
    ids=str,
)
def test_the_case_06_builder_refuses_a_state_that_is_not_steady(case06, status, rhs, bal):
    """A status other than 0, a max |dS/dt| not in [0, 1e-9) J/kg/K/yr, or a surface flux off the
    heat production by more than the residual allows is refused, and the destination keeps its
    content."""
    run, dst = case06
    with pytest.raises(RuntimeError, match='not steady'):
        run(status, rhs, bal)
    assert dst.read_text(encoding='utf-8') == 'kept'


def test_the_case_06_builder_writes_a_state_just_inside_its_bounds(case06):
    """max |dS/dt| one float below 1e-9 and F_bal within 0.99 of its bound give the snapshot with
    the width of the law and the commit."""
    run, dst = case06
    snap = run(0, np.nextafter(b06.MAX_RHS, 0.0), 1.0 - 0.99 * BAL_TOL)
    out = json.loads(dst.read_text(encoding='utf-8'))
    assert out['git_commit'] == SHA
    assert out['mlt_switch_width'] == b06.MLT_SWITCH_WIDTH_DEFAULT
    assert out['T_stag_final'] == snap['T_stag_final']
    stored = json.loads((Path(b06.__file__).parent / 'ssc_case_06_onset_law.json').read_text())
    tol = b06.MAX_RHS * max(stored['T_stag_final']) / (stored['H_W_per_kg'] * b06.SECS_PER_YEAR)
    assert tol == pytest.approx(BAL_TOL, rel=1e-3)


def test_the_case_06_builder_refuses_an_infinite_temperature(tmp_path, monkeypatch):
    """An infinite temperature makes the balance bound infinite and is no steady state."""
    snap = json.loads((Path(b06.__file__).parent / 'ssc_case_06_onset_law.json').read_text())
    snap['T_stag_final'][3] = float('inf')
    monkeypatch.setattr(b06, 'commit', lambda: SHA)
    result = {'status': 0, 'F_bal': 0.5}, snap
    monkeypatch.setattr(b06, 'run_single_steady_case', lambda spec: result)
    with pytest.raises(RuntimeError, match='not steady'):
        b06.main(str(tmp_path / 'case_06.json'))
