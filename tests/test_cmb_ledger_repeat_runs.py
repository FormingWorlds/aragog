"""The repeat of a refused CMB ledger call in stored coupled PROTEUS runs.

A check of stored runs; it runs no solve (the repeat in the solver is tested in
``tests/test_cmb_ledger_repeat.py``). The 4 runs are the PROTEUS layer-trapping tutorial
(``trap_mode = "none"``, 1 Earth mass, energy_balance core) at rtol 1e-8, each from a start
changed at round-off level, to the tutorial end. The base run is the first start on the code
without the repeat. The stored file (``tests/validation/data/cmb_ledger_repeat_runs.json``, built
by ``tests/reference/build_cmb_ledger_repeat_runs.py``) holds each refused attempt with its
repeat, a summary of each run and the commits and start of each run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import assert_figure_legend_below

pytestmark = [pytest.mark.unit]

DATA = Path(__file__).parent / 'validation' / 'data' / 'cmb_ledger_repeat_runs.json'
N_RUNS = 4
T_END = 3.32e6  # [yr] the runs end when the mantle solidifies, near 3.33 Myr
PAGE = Path(__file__).parents[1] / 'docs' / 'Validation' / 'core.md'
SECTION = '## 19. The repeat of a call that the ledger refuses'


@pytest.fixture(scope='module')
def stored():
    """The stored runs and their refused calls."""
    return json.loads(DATA.read_text())


def test_the_stored_runs_name_their_commits_and_starts(stored):
    """Each run names its aragog, PROTEUS and Zalmoxis commits, its start and its log hash; the
    runs share one aragog commit and differ in their start; the base run has the first start on
    another commit."""
    prov = stored['provenance']
    assert set(prov) == {'config', 'runs', 'builder', 'note'}
    runs, base = stored['runs'], stored['base_runs']
    assert set(prov['runs']) == set(runs) | set(base) and len(runs) == N_RUNS and len(base) == 1
    for p in prov['runs'].values():
        assert all(
            re.fullmatch('[0-9a-f]{40}', p[k]) for k in ('aragog', 'proteus', 'zalmoxis')
        )
        assert re.fullmatch('[0-9a-f]{64}', p['log_sha256'])
    tip = {prov['runs'][k]['aragog'] for k in runs}
    starts = sorted(prov['runs'][k]['delta_T_super'] for k in runs)
    (b,) = base
    assert len(tip) == 1 and len(set(starts)) == N_RUNS
    assert (
        prov['runs'][b]['delta_T_super'] == starts[0] and prov['runs'][b]['aragog'] not in tip
    )


@pytest.mark.physics_invariant
def test_every_refused_call_passes_on_its_repeat_and_no_run_stops(stored, validation_plot):
    """Every repeat at rtol 1e-10 misses by at most the bound B and passes the keep rule of the
    solver; every run reaches its end with no failed repeat and no kept call above 10 B, while
    the base run stops on refused calls."""
    from aragog.solver.entropy_solver import _repeat_keeps

    rows, runs = stored['rows'], stored['runs']
    repeat = np.array([abs(r['r_repeat']) / r['bound_repeat'] for r in rows])
    assert rows and np.all(repeat <= 1.0)
    assert all(_repeat_keeps(r['bound'], r['r_repeat'], r['bound_repeat']) for r in rows)
    for name, run in runs.items():
        assert run['t_end'] > T_END and run['status'] == 'Completed (solidified)', (name, run)
        assert run['repeats_failed'] == run['refusals_without_repeat'] == 0, (name, run)
        assert run['kept_above_10_B'] == 0, (name, run)
        assert run['repeats_passed'] == sum(r['run'] == name for r in rows) > 0, (name, run)
    (base,) = stored['base_runs'].values()
    assert base['t_end'] < T_END and base['refusals_without_repeat'] >= 3
    assert not base['status'].startswith('Completed')
    assert_figure_legend_below(_figure(rows))
    validation_plot(lambda: _figure(rows), 'core_cmb_ledger_repeat')


def _span(values, fmt, unit=''):
    """``'<min><unit> to <max>'`` of ``values`` in the format of the page."""
    return f'{fmt(min(values))}{unit} to {fmt(max(values))}'


def _tex(x):
    """``x`` as the page writes a power of 10 with one digit, ``$5 \\times 10^{-7}$``."""
    m, e = f'{x:.0e}'.split('e')
    return f'${m} \\times 10^{{{int(e)}}}$'


def test_the_numbers_on_the_page_match_the_stored_runs(stored):
    """Every number of the stored runs in section 19 of the core validation page is in the page
    and follows from the stored file: each sentence fragment below is built from the file and
    must be in the section; every stored repeat also passes the ratio test of the commit of the
    runs."""
    text = PAGE.read_text()
    start = text.index(SECTION)
    ends = [k for k in (text.find('\n## ', start + 1), text.find('\n[^cite', start)) if k > 0]
    section = text[start : min(ends)]
    rows, runs = stored['rows'], stored['runs']
    (base,) = stored['base_runs'].values()
    v = list(runs.values())
    starts = [p['delta_T_super'] for k, p in stored['provenance']['runs'].items() if k in runs]
    per_run = [sum(r['run'] == k for r in rows) for k in runs]
    refused = [abs(r['r']) / r['bound'] for r in rows]
    repeat = [abs(r['r_repeat']) / r['bound_repeat'] for r in rows]
    shrink = max(abs(r['r_repeat']) / abs(r['r']) for r in rows)
    old_rule = (1.0e-10 / 1.0e-8) ** 0.25  # the extra ratio test of the commit of the runs
    assert shrink <= old_rule
    t_end = {round(x['t_end'] / 1e6, 2) for x in v}
    assert len(t_end) == 1
    fragments = [
        f'It reads {len(runs)} stored coupled PROTEUS runs',
        f'`delta_T_super` ({min(starts):.0f} K)',
        f'by about {_tex(max(starts) - min(starts))} K',
        f'$(10^{{-10}}/10^{{-8}})^{{1/4}} \\approx {old_rule:.2f}$ of the refused miss',
        f'its miss is at most {shrink:.2g} of the refused miss',
        f'near {t_end.pop():.2f} Myr',
        f'hold {len(rows)} refused calls, {_span(per_run, str)} per run',
        f'they miss by {_span(refused, "{:.1f}".format)} $B$',
        f'their repeats at `rtol = 1e-10` by {_span(repeat, "{:.2g}".format)} $B$',
        f'stops at {base["t_end"] / 1e6:.2f} Myr after {base["refusals_without_repeat"]} refused',
        'The repeats take {} % of the solver steps of a run'.format(
            _span([100 * x['steps_repeat'] / x['steps'] for x in v], '{:.2f}'.format, ' %')
        ),
        'the refused attempts {} %'.format(
            _span([100 * x['steps_refused'] / x['steps'] for x in v], '{:.2f}'.format, ' %')
        ),
        'In each run {} of the {} calls'.format(
            _span([x['kept_1_to_10_B'] for x in v], str),
            ' or '.join(map(str, sorted({x['calls'] for x in v}))),
        ),
        '({} %)'.format(
            _span([100 * x['kept_1_to_10_B'] / x['calls'] for x in v], '{:.1f}'.format, ' %')
        ),
        f'largest found {max(repeat):.2g} $B$',
    ]
    missing = [f for f in fragments if f not in section]
    assert not missing, missing


def _figure(rows):
    """Miss over bound of each refused call at rtol 1e-8 and of its repeat at 1e-10, against the
    time of the call."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    t = np.array([r['t'] for r in rows]) / 1.0e6
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    text = plt.rcParams['axes.labelcolor']
    for level, style in ((1.0, ':'), (10.0, '--')):
        ax.axhline(level, color=text, lw=1, ls=style, alpha=0.6)
    ax.plot(t, [abs(r['r']) / r['bound'] for r in rows], 'o', ms=4, color='C1')
    ax.plot(t, [abs(r['r_repeat']) / r['bound_repeat'] for r in rows], 's', ms=4, color='C0')
    ax.set_yscale('log')
    ax.margins(y=0.1)
    ax.set(xlabel='time of the call [Myr]', ylabel='|r| / B')
    handles = [
        Line2D([], [], color='C1', marker='o', ls='none', label='refused, rtol 1e-8'),
        Line2D([], [], color='C0', marker='s', ls='none', label='repeat, rtol 1e-10'),
        Line2D([], [], color=text, ls='--', alpha=0.6, label='10 B: refusal'),
        Line2D([], [], color=text, ls=':', alpha=0.6, label='B: warning'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.2, 1.0, 1.0))
    return fig
