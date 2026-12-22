"""Accuracy of ``phase_boundary_cap = 'rate'`` against a tight ``'fixed'`` run.

Computes the numbers in the accuracy table of ``docs/Explanations/energy_equation.md``.
Each case integrates one solver call with the CVODE entropy solver on the
test EOS (``ARAGOG_TEST_EOS_DIR``) and compares the cell temperatures at the
call end against a reference: ``'fixed'`` at rtol = atol = 1e-10 with every CVODE solve at
``max_step`` 1 yr (the solver keeps atol at 1e-8 or above):

====  ==============  ========  =====================  ========  ======  =====
Case  core_bc         Call [yr] Start                  F [W/m2]  w       Nodes
====  ==============  ========  =====================  ========  ======  =====
A     quasi_steady    1000      mushy (uniform)        1e4       0.01    24
B     quasi_steady    1e4       S_liq(P) + 230 J/kg/K  1e5       0.01    24
C     quasi_steady    2000      mushy (uniform)        1e4       0       24
D     energy_balance  3000      mushy (uniform)        1e4       0.01    16
====  ==============  ========  =====================  ========  ======  =====

The mushy start is the midpoint of the solidus and liquidus entropy at
140 GPa, in every cell. F is a prescribed surface flux
(``outer_boundary_condition = 4``); w is ``matprop_smooth_width``. The other
parameters are those of ``_build_mushy_parameters`` in
``tests/test_phi_step_cap_armed_smoke.py`` with ``phi_step_cap`` off,
``max_steps`` 1e7 and ``convective_threshold`` 0, the setting of the table. Run from the repository root::

    ARAGOG_TEST_EOS_DIR=<dir> python tools/verification/run_phase_boundary_cap_accuracy.py [--check] [--width=W] [--starts=N] [A B C D]

``--starts=N`` repeats each ``'rate'`` run from N starts, because its error depends on small
changes of the start: start 0 is that of the reference, and start k changes each cell by a random
relative 1e-10 at most (seed k). The row gives the largest error, and the smallest of ``'rate'``
at 1e-8.
``--check`` exits with status 1 when a ``'rate'`` run at 1e-8 is more than ``RATE_BOUND_K``
from the reference in any case. ``--width=W`` sets w of every case. The row also prints the
RHS evaluations of ``'rate'`` at 1e-8 from start 0.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from aragog.eos.entropy import EntropyEOS
from aragog.solver.entropy_solver import EntropySolver
from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters, _pick_mushy_S

CASES = {
    'A': dict(core='quasi_steady', end=1000.0, flux=1e4, width=0.01, start='mushy', n=24),
    'B': dict(core='quasi_steady', end=1e4, flux=1e5, width=0.01, start='liq+230', n=24),
    'C': dict(core='quasi_steady', end=2000.0, flux=1e4, width=0.0, start='mushy', n=24),
    'D': dict(core='energy_balance', end=3000.0, flux=1e4, width=0.01, start='mushy', n=16),
}
RUNS = (('fixed', 1e-8), ('rate', 1e-8), ('rate', 1e-10))
RATE_BOUND_K = 2e-4  # the bound the energy-equation docs state for 'rate' at 1e-8


def _one_year_steps(s):
    """Run every CVODE solve of ``s`` at ``max_step`` 1 yr; return the list of those solves."""
    solve, calls = s._solve_cvode, []

    def one_year(*args, **kw):
        kw['max_step'] = 1.0 / s._build_nondim_scales().t_ref
        calls.append(kw['max_step'])
        return solve(*args, **kw)

    s._solve_cvode = one_year
    return calls


def run_case(eos, case, mode, tol, one_year=False, start=0):
    """Integrate one call of ``case`` from start number ``start``.

    Returns the end temperatures [K], the CVODE step count and the RHS evaluations.
    """
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=case['n'], end_time=case['end'])
    p.energy = dataclasses.replace(
        p.energy, phase_boundary_cap=mode, phi_step_cap=None, convective_threshold=0.0
    )
    p.boundary_conditions = dataclasses.replace(
        p.boundary_conditions,
        outer_boundary_condition=4,
        outer_boundary_value=case['flux'],
        core_bc=case['core'],
    )
    p.phase_mixed.matprop_smooth_width = case['width']  # past the validator: case C is width 0
    p.solver.rtol = p.solver.atol = tol
    p.solver.max_steps = 10_000_000
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    calls = _one_year_steps(s) if one_year else None
    if case['start'] == 'mushy':
        S = np.full(s._n_stag, _pick_mushy_S(eos))
    else:
        S = np.asarray(eos.liquidus_entropy(s._P_stag_flat)).ravel() + 230.0
    if start:
        S *= 1.0 + 1e-10 * np.random.default_rng(start).uniform(-1.0, 1.0, S.size)
    s.set_initial_entropy(S)
    s.solve()
    sol = s._solution
    if sol.status != 0:
        raise RuntimeError(f'{mode} at {tol:g}: solver status {sol.status}')
    if calls == []:  # without CVODE the solver falls back to Radau, which has no 1 yr steps
        raise RuntimeError(f'{mode} at {tol:g}: the 1 yr reference ran no CVODE solve')
    T = np.asarray(eos.temperature(s._P_stag_flat, np.asarray(sol.y)[: s._n_stag, -1])).ravel()
    return T, int(sol.get('cvode_nst') or 0), int(sol.nfev)


def main(names, check=False, width=None, starts=1):
    """Print one markdown table row per case; return 1 when ``check`` and a bound fails."""
    eos_dir = os.environ.get('ARAGOG_TEST_EOS_DIR')
    if not eos_dir:
        sys.exit(
            'ARAGOG_TEST_EOS_DIR is not set: point it at the test EOS (SPIDER P-S tables).'
        )
    eos = EntropyEOS(eos_dir)
    print(
        r'| Case | Call [yr] | steps fixed / rate at 1e-8 | max \|dT\| fixed 1e-8 | rate 1e-8 '
        '| rate 1e-10 | smallest rate 1e-8 | RHS rate 1e-8 |'
    )
    print('|---|---|---|---|---|---|---|---|')
    failed = []
    for name in names:
        case = CASES[name] if width is None else dict(CASES[name], width=width)
        T_ref, _, _ = run_case(eos, case, 'fixed', 1e-10, one_year=True)
        dT, nst, nfev = [], [], []
        for mode, tol in RUNS:
            n_starts = starts if mode == 'rate' else 1
            runs = [run_case(eos, case, mode, tol, start=k) for k in range(n_starts)]
            dT.append([float(np.abs(T - T_ref).max()) for T, _, _ in runs])
            nst.append(runs[0][1])
            nfev.append(runs[0][2])
        print(
            f'| {name} | {case["end"]:g} | {nst[0]} / {nst[1]} | '
            + ' | '.join(f'{max(d):.3g} K' for d in dT)
            + f' | {min(dT[1]):.3g} K | {nfev[1]} |',
            flush=True,
        )
        if max(dT[1]) > RATE_BOUND_K:
            failed.append(name)
    if check and failed:
        print(f'rate at 1e-8 exceeds {RATE_BOUND_K:g} K in case(s) {", ".join(failed)}')
        return 1
    return 0


if __name__ == '__main__':
    flags = [a for a in sys.argv[1:] if a.startswith('--')]
    names = [a for a in sys.argv[1:] if not a.startswith('--')]
    widths = [float(a.split('=', 1)[1]) for a in flags if a.startswith('--width=')]
    starts = [int(a.split('=', 1)[1]) for a in flags if a.startswith('--starts=')]
    unknown = [
        a for a in flags if a != '--check' and a.split('=')[0] not in ('--width', '--starts')
    ]
    if unknown or set(names) - set(CASES):
        sys.exit(f'unknown option or case: {unknown + sorted(set(names) - set(CASES))}')
    sys.exit(
        main(
            names or list(CASES),
            '--check' in flags,
            (widths or [None])[-1],
            (starts or [1])[-1],
        )
    )
