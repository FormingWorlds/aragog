"""The stored CVODE call ``reference/cvode_call_3099.npz`` and the guards of its builder and of the
case_06 builder.

Module under test: ``tests/reference/build_cvode_call_3099.py`` (``cut_eos``, ``decode``,
``on_kept``, ``load_fixture``) and ``tests/reference/build_ssc_case_06_law.py`` (``main``,
``commit``).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.reference import build_cvode_call_3099 as b3099
from tests.reference import build_ssc_case_06_law as b06

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.fixture(scope='module')
def fix():
    """The stored call, decoded."""
    return b3099.load_fixture(Path(__file__).parent / 'reference' / 'cvode_call_3099.npz')


def test_the_stored_reference_is_finite_and_its_tubes_hold_the_bound(fix):
    """Radau end state finite for every cell and the CMB gradient, one tube per cell and one for
    the node, each finite and >= 1e-3 J/kg/K, and times that span the stored call."""
    m, n = fix['meta'], fix['meta']['n']
    assert fix['yr'].shape == fix['y0'].shape == (n + 1,)
    assert np.all(np.isfinite(fix['yr'])) and np.all(np.isfinite(fix['y0']))
    assert fix['tube'].shape == (n,)
    for tube in (fix['tube'], fix['tube_node']):
        assert np.all(np.isfinite(tube)) and np.all(tube >= b3099.BOUND)
    assert fix['tspan'][0] == m['t0'] and fix['tspan'][-1] == m['t1']
    assert fix['kept_melt'].shape == tuple(m['kept_melt_shape'])


def test_the_stencil_check_tells_kept_from_padded_entries(fix):
    """The start state reads kept entries only; the outermost cell at 8000 J/kg/K, inside the
    entropy window but far below the cells, reads padded ones."""
    mesh, n = fix['data'][0], fix['meta']['n']
    p_cells = np.ravel(mesh.P_stag)
    s0 = fix['y0'][:n] * fix['sc'][:n]
    assert b3099.on_kept(fix, p_cells, s0).all()
    assert fix['S_window'][0] < 8000.0 < fix['S_window'][1]
    assert not b3099.on_kept(fix, p_cells[-1], 8000.0)


def test_cutting_the_tables_at_their_last_pressure_keeps_that_row(fix):
    """``cut_eos`` with the deepest pressure of the tables keeps every row instead of reading past
    the last one."""
    eos = fix['consts'][1]
    p_last = eos._temperature_melt.P_max
    sol = np.interp(np.ravel(fix['data'][0].P_stag), eos._solidus._P.value, eos._solidus._S)
    win = tuple(fix['S_window'])
    small, masks = b3099.cut_eos(
        eos, p_last, {'melt': win, 'solid': (sol.min(), sol.max()), 'state': win}
    )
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


@pytest.mark.parametrize(
    'status, rhs', [(-1, 0.0), (0, 2.0e-9), (0, float('nan')), (-1, 0.0523)], ids=str
)
def test_the_case_06_builder_refuses_a_state_that_is_not_steady(
    tmp_path, monkeypatch, status, rhs
):
    """A solve that ends with a status other than 0, or with max |dS/dt| above 1e-9 J/kg/K/yr or
    NaN, is refused and the destination keeps its content."""
    monkeypatch.setattr(b06, 'commit', lambda: 'a' * 40, raising=False)
    monkeypatch.setattr(
        b06,
        'run_single_steady_case',
        lambda spec: ({'status': status}, {'max_abs_rhs_J_kg_K_yr': rhs}),
    )
    dst = tmp_path / 'case_06.json'
    dst.write_text('kept', encoding='utf-8')
    with pytest.raises(RuntimeError, match='not steady'):
        b06.main(str(dst))
    assert dst.read_text(encoding='utf-8') == 'kept'


@pytest.mark.parametrize(
    'status, head',
    [(' M src/aragog/solver/entropy_solver.py\n', 'a' * 40), ('', 'not a sha\n')],
)
def test_the_case_06_builder_refuses_a_source_tree_it_cannot_name(monkeypatch, status, head):
    """A change under src or tools, or a HEAD that is not a commit hash, gives no commit."""

    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, status if 'status' in cmd else head, '')

    monkeypatch.setattr(b06.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='no clean commit'):
        b06.commit()
