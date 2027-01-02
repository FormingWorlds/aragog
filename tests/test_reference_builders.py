"""The stored CVODE call ``reference/cvode_call_3099.npz``, the stored case_06 law state
``reference/ssc_case_06_onset_law.json``, and the helpers and provenance guards of their builders.

Module under test: ``tests/reference/build_cvode_call_3099.py`` (``cut_eos``, ``windows``,
``decode``, ``add_fields``, ``load_fixture``, ``poisoned``, ``with_cell_mass``, ``commit``) and
``tests/reference/build_ssc_case_06_law.py`` (``commit``).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import aragog
from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT
from aragog.jax.phase import PhaseParams
from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.reference import build_cvode_call_3099 as b3099
from tests.reference import build_ssc_case_06_law as b06

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]
SHA = 'a' * 40
MAX_RHS = 1.0e-9  # J/kg/K/yr, the steady-state bound of the BC 5 test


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


def test_the_stored_cells_hold_the_table_density_of_the_start_state(fix):
    """The cell density of the stored mesh [kg/m^3] is the table density at the start state, and
    every cell is silicate; the density at an entropy 100 J/kg/K higher is another one."""
    (mesh, *_), (params, eos, _), n = fix['data'], fix['consts'], fix['meta']['n']
    s0 = fix['y0'][:n] * fix['sc'][:n]
    rho = np.asarray(mesh.cell_density)
    assert np.all((2000.0 < rho) & (rho < 8000.0))
    want, warm = (b3099.with_cell_mass(mesh, params, eos, s) for s in (s0, s0 + 100.0))
    np.testing.assert_allclose(rho, want.cell_density, rtol=1e-12)
    assert np.min(np.abs(np.asarray(warm.cell_density) / rho - 1.0)) > 1e-4
    np.testing.assert_array_equal(mesh.silicate_fraction, np.ones(n))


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


def test_the_windows_reach_a_cmb_node_and_a_bc5_surface_beyond_the_phase_boundaries(fix):
    """Cells at 4000 J/kg/K, the CMB node at 1000 J/kg/K below the solidus and a BC 5 surface at
    12000 J/kg/K above the liquidus: the state and melt windows span 1000 to 12000 J/kg/K."""
    n, sc, off = fix['meta']['n'], fix['sc'], fix['meta']['off']
    y0 = fix['y0'].copy()
    y0[:n], y0[n] = 4000.0 / sc[:n], -3000.0 / (off * sc[n])
    bc = copy.copy(fix['data'][1])
    object.__setattr__(bc, 'outer_bc_type', 5)
    object.__setattr__(bc, 'S_surf', 12000.0)
    data = (fix['data'][0], bc, *fix['data'][2:])
    win = b3099.windows(data, fix['consts'][1], y0, sc, off)[1]
    for key in ('state', 'melt'):
        np.testing.assert_allclose(win[key], (1000.0, 12000.0), rtol=1e-12)


def test_cutting_the_tables_at_their_last_pressure_keeps_that_row(fix):
    """``cut_eos`` with the deepest pressure of the tables keeps every row instead of reading past
    the last one."""
    eos = fix['consts'][1]
    win = b3099.windows(fix['data'], eos, fix['y0'], fix['sc'], fix['meta']['off'])[1]
    small, masks = b3099.cut_eos(eos, eos._temperature_melt.P_max, win)
    for name in b3099.TABLES:
        assert getattr(small, name).P_max == getattr(eos, name).P_max
        assert masks[name].shape == np.shape(getattr(small, name)._values)


def test_poisoning_makes_exactly_the_padded_entries_of_every_table_nan(fix):
    """Each poisoned table is NaN where its own mask is False and equal to the stored table where
    it is True; the stored tables stay as they were."""
    eos = fix['consts'][1]
    before = {k: np.array(getattr(eos, k)._values) for k in b3099.TABLES}
    pois = b3099.poisoned(fix)[1]
    for k in b3099.TABLES:
        v, kept = np.asarray(getattr(pois, k)._values), fix['kept'][k]
        np.testing.assert_array_equal(np.isnan(v), ~kept)
        np.testing.assert_array_equal(v[kept], before[k][kept])
        np.testing.assert_array_equal(np.asarray(getattr(eos, k)._values), before[k])


@pytest.mark.parametrize(
    'spec', [{'t': 'bogus'}, {'t': 'objx', 'cls': 'builtins.dict', 'f': {}}]
)
def test_the_decoder_refuses_an_unknown_tag(spec):
    """A tag the encoder does not write is refused, not read as a class description."""
    with pytest.raises(ValueError, match='unknown tag'):
        b3099.decode(spec, {})


def _phase_params(path):
    """Stored fields of the phase parameters and the arrays of a stored call."""
    with np.load(path, allow_pickle=False) as z:
        spec, arrays = json.loads(str(z['spec'])), {k: z[k] for k in z.files if k != 'spec'}
    return spec, spec['v'][1]['v'][0]['f'], arrays


@pytest.mark.parametrize(
    'field, default',
    [
        ('separation_subcell', False),
        ('separation_follows_temperature', False),
        ('melt_viscosity', 'constant'),
        ('mush_buoyancy', 'mean'),
    ],
)
@pytest.mark.parametrize('name', ['cvode_call_3099', 'cvode_call_126106'])
def test_a_new_field_gets_its_default_and_changes_nothing_else(tmp_path, name, field, default):
    """The decoder refuses a stored call without 1 of the fields of its classes. ``add_fields``
    then gives the field its default, at its place, and keeps every array bit for bit. A field
    without a default needs a new build."""
    stored = Path(__file__).parent / 'reference' / f'{name}.npz'
    old, new = tmp_path / 'old.npz', tmp_path / 'new.npz'
    spec, fields, arrays = _phase_params(stored)
    assert fields.pop(field) == {'t': 'py', 'v': default}
    np.savez_compressed(old, spec=np.array(json.dumps(spec)), **arrays)
    with pytest.raises(ValueError, match=rf"fields \['{field}'\] differ"):
        b3099.load_fixture(old)
    b3099.add_fields(old, new)
    assert new.read_bytes() == stored.read_bytes()
    value = getattr(b3099.load_fixture(new)['consts'][0], field)
    assert type(value) is type(default) and value == default

    missing = next(
        f for f in dataclasses.fields(PhaseParams) if f.default is dataclasses.MISSING
    )
    del fields[missing.name]
    np.savez_compressed(old, spec=np.array(json.dumps(spec)), **arrays)
    with pytest.raises(ValueError, match=f'{missing.name} has no default'):
        b3099.add_fields(old, new)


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
    assert '--porcelain' in paths and '--untracked-files=all' in paths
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


@pytest.fixture(scope='module')
def case06():
    """The stored case_06 law state and the case_06 entry of the case list."""
    ref = Path(__file__).parent / 'reference'
    cases = json.loads((ref / 'ssc_scaling_exponents_benchmarks.json').read_text('utf-8'))
    spec = next(c for c in cases['cases_spec'] if c['case_id'] == 'case_06')
    return json.loads((ref / 'ssc_case_06_onset_law.json').read_text('utf-8')), spec


def test_the_stored_case_06_law_state_is_steady(case06):
    """The law at its default width; finite positive temperatures and positive heat production H; max
    |dS/dt| below 1e-9 J/kg/K/yr; and, with no heat through the CMB, the finite-volume balance
    |F_top A_top / (H M) - 1| = |sum m T dS/dt| / (H M yr) <= max |dS/dt| max(T) / (H yr), plus
    eps R_out / (D / 2n), the round-off of the half-cell width at the surface."""
    snap, spec = case06
    t, h, rhs = np.asarray(snap['T_stag_final']), snap['H_W_per_kg'], np.abs(snap['rhs_final'])
    assert snap['mlt_switch_width'] == MLT_SWITCH_WIDTH_DEFAULT
    assert np.all(np.isfinite(t) & (t > 0.0)) and h > 0.0
    assert np.all(rhs < MAX_RHS) and snap['max_abs_rhs_J_kg_K_yr'] == rhs.max()
    f, rho = spec['R_in_m'] / spec['R_out_m'], spec.get('rho_kg_per_m3', 4000.0)
    bal = snap['F_top_W_m2'] / (rho * h * spec['D_m'] * (1.0 + f + f * f) / 3.0)
    eps = np.finfo(float).eps * spec['R_out_m'] * 2 * t.size / spec['D_m']
    assert abs(bal - 1.0) <= rhs.max() * t.max() / (h * SECS_PER_YEAR) + eps, bal - 1.0


@pytest.mark.parametrize(
    'key, value',
    [
        ('T_stag_final', float('inf')),
        ('T_stag_final', float('nan')),
        ('T_stag_final', -5.0),
        ('T_stag_final', 0.0),
        ('rhs_final', 1.0e-9),
        ('max_abs_rhs_J_kg_K_yr', 2.0e-12),
        ('H_W_per_kg', float('inf')),
        ('H_W_per_kg', 0.0),
        ('F_top_W_m2', 8.510673781559167),  # 20 ppm above the stored flux
        ('mlt_switch_width', 0.0),
    ],
    ids=str,
)
def test_a_case_06_state_that_is_not_steady_fails_the_check(case06, key, value):
    """A temperature that is infinite, NaN, negative or 0, |dS/dt| at 1e-9 J/kg/K/yr (with its
    stored maximum), a stored maximum that is not the maximum, infinite or zero heat production, a
    surface flux 20 ppm off the heat production, or the hard switch fails it."""
    snap = copy.deepcopy(case06[0])
    if isinstance(snap[key], list):
        snap[key][3] = value
    else:
        snap[key] = value
    if key == 'rhs_final':
        snap['max_abs_rhs_J_kg_K_yr'] = value
    with pytest.raises(AssertionError):
        test_the_stored_case_06_law_state_is_steady((snap, case06[1]))


def test_a_case_06_state_inside_the_balance_bound_passes_the_check(case06):
    """A surface flux that puts the balance off 1 by the larger term of the bound plus 3/4 of the
    smaller one passes: inside the bound, outside each term alone and outside the bound with the
    round-off term of n half cells instead of 2n."""
    snap, spec = copy.deepcopy(case06[0]), case06[1]
    t, h, d = np.asarray(snap['T_stag_final']), snap['H_W_per_kg'], spec['D_m']
    res = np.abs(snap['rhs_final']).max() * t.max() / (h * SECS_PER_YEAR)
    eps = np.finfo(float).eps * spec['R_out_m'] * 2 * t.size / d
    f, rho = spec['R_in_m'] / spec['R_out_m'], spec.get('rho_kg_per_m3', 4000.0)
    off = max(res, eps) + 0.75 * min(res, eps)
    snap['F_top_W_m2'] = rho * h * d * (1.0 + f + f * f) / 3.0 * (1.0 + off)
    test_the_stored_case_06_law_state_is_steady((snap, spec))
