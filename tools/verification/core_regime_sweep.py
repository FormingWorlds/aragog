"""Regime sweep of the core budget: stops, crashes, ledger closure and frozen-mass rates.

Runs each case of ``tests/reference/core_regime_cases.json`` over its scan of CMB
temperatures and prints one JSON line per case and a count table:

- stop: the first state that ``refuse_unmodelled_regime`` refuses, bisected to 1 mK;
- crash: any other exception, a refusal of a kind the harness does not name, an adaptive
  quadrature that does not converge, or a non-finite capacity, heat change or ledger difference
  in an accepted state;
- ledger: at up to 8 accepted states, the sum of ``heat_change`` over the scan steps from the
  top of the scan (as the solver books it, step by step) against an adaptive quadrature of
  ``capacity_batch`` (substitution T = T_onset - u^2 below onset, split at freeze-out and at
  the kinks of the budget), failed when the relative difference exceeds 1e-6 of the heat that
  left the core; ``span_max`` is the same difference for one ``heat_change`` call over the
  whole span, the form ``heat_content`` takes. Both integrate the same capacity: the ledger
  checks how the heat is booked, not the capacity terms;
- frozen (pure iron curves only): the latent heat that solid would release from the first solid
  to complete freezing, from the superheat on a radial grid, with each shell booked at its own
  melting temperature times ``ds_fusion``; its largest rate over 1 K and 10 K steps, as a
  multiple of the secular capacity, the largest frozen mass per kelvin [kg/K] over the same
  steps, and the frozen mass fraction 1, 10 and 100 K below the first solid. A bottom-up case
  checks this instrument against the budget's own ``latent_capacity``.

``--write-pins`` writes the path, first solid, stop and refusal kind of each case back into the
case file, and nothing when a case crashes or a ledger or one-span difference exceeds
``LEDGER_TOL``.

Usage::

    python tools/verification/core_regime_sweep.py [--write-pins] [--n-radial 20000]
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.integrate import IntegrationWarning, quad

ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = ROOT / 'tests' / 'reference' / 'core_regime_cases.json'
LEDGER_TOL = 1e-6


def _kind(message):
    from tests.test_core_regime_harness import REFUSAL_TEXT

    return next((k for k, text in REFUSAL_TEXT.items() if text in message), None)


def _capacity(budget, t):
    return float(np.asarray(budget.capacity_batch(np.full(8, t)))[0])


def _ledger(budget, t_top, t, booked):
    """Relative differences of the booked change and of one ``heat_change(t_top, t - t_top)``
    call against an adaptive quadrature of the capacity; a quadrature warning is raised."""
    on = float(budget.t_onset)
    kinks = [*np.asarray(budget._kinks), float(budget.t_freeze)]
    kink = sorted(np.sqrt(on - k) for k in kinks if t < k < on)
    with warnings.catch_warnings():
        warnings.simplefilter('error', IntegrationWarning)
        total = -quad(
            lambda x: _capacity(budget, x),
            max(t, on),
            t_top,
            epsabs=0.0,
            epsrel=1e-12,
            limit=200,
        )[0]
        if t < on:
            total -= quad(
                lambda u: 2.0 * u * _capacity(budget, on - u * u),
                0.0,
                np.sqrt(on - t),
                epsabs=0.0,
                epsrel=1e-12,
                limit=200,
                points=kink or None,
            )[0]
    span = float(budget.heat_change(t_top, t - t_top))
    return abs(booked - total) / abs(total), abs(span - total) / abs(total), booked


def _frozen(budget, n_radial, d_t=0.05):
    """Latent release of a pure iron core on a radial grid; see the module docstring."""
    from tests.test_core_regime_harness import _radial, _solid

    g, t_m, dm, lat = _radial(budget, n_radial)
    t_first = float(np.max(t_m / g))
    width = t_first - float(np.min(t_m / g))
    span = max(width, 100.0) + 10.0
    temps = t_first - np.arange(0.0, span + d_t / 2, d_t)
    lam, mass = np.array([[f @ lat, f @ dm] for f in (_solid(t, g, t_m) for t in temps)]).T
    c_sec = float(budget.secular_capacity())
    out = {
        't_first_radial': round(t_first, 3),
        'grid_check': None,
        'frozen_end': mass[-1] / dm.sum(),
    }
    for w in (1.0, 10.0):
        k = int(round(w / d_t))
        out[f'max_rate_{w:g}K_over_c_sec'] = float(np.max(lam[k:] - lam[:-k]) / w / c_sec)
        out[f'max_dMs_dT_{w:g}K'] = float(np.max(mass[k:] - mass[:-k]) / w)
    for w in (1.0, 10.0, 100.0):
        out[f'frozen_fraction_{w:g}K'] = float(mass[int(round(w / d_t))] / dm.sum())
    probe = t_first - 0.25 * width
    if int(np.asarray(budget.regime_batch(np.full(8, probe)))[0]) == 1:  # bottom-up: canary
        h = 1e-3
        rate = (_solid(probe - h, g, t_m) - _solid(probe + h, g, t_m)) @ lat / (2 * h)
        out['grid_check'] = float(rate / float(budget.latent_capacity(probe)) - 1.0)
    return out


def run(case, n_radial):
    from aragog.core.melting import IronMeltingCurve
    from tests.test_core_regime_harness import _budget, _first_refusal, _path, _scan

    rec = {'id': case['id']}
    try:
        budget = _budget(case)
        temps = _scan(budget)
        rec['path'], first = _path(budget, temps)
        rec['first_solid'] = None if first is None else round(first, 2)
        stop, seen = _first_refusal(budget, temps)
        rec['stop'] = None if stop is None else round(stop, 2)
        kinds = [_kind(m) for m in seen]
        rec['refusal'] = kinds[-1] if kinds else None
        if None in kinds:
            raise ValueError(
                f'refusal of a kind the harness does not name: {seen[kinds.index(None)]}'
            )
        accepted = temps if stop is None else temps[temps > stop]
        cap = np.asarray(budget.capacity_batch(accepted))
        steps = [
            budget.heat_change(float(a), float(b - a)) for a, b in zip(accepted, accepted[1:])
        ]
        booked = np.concatenate([[0.0], np.cumsum(steps)])
        picks = np.unique(np.linspace(1, max(accepted.size - 1, 1), 8).astype(int))
        picks = picks[picks < accepted.size]
        ledger = np.array(
            [_ledger(budget, float(temps[0]), float(accepted[i]), booked[i]) for i in picks]
        ).reshape(-1, 3)
        finite = all(np.all(np.isfinite(x)) for x in (cap, booked, ledger))
        rec['crash'] = (
            None if finite else 'non-finite capacity, heat change or ledger difference'
        )
        worst = ledger[:, :2].max(axis=0) if finite and picks.size else (None, None)
        rec['ledger_max'], rec['span_max'] = (None if x is None else float(x) for x in worst)
        curve = budget.melting_curve
        if isinstance(curve, IronMeltingCurve) and curve.light_element_fraction == 0.0:
            rec['frozen'] = _frozen(budget, n_radial)
    except Exception as err:  # noqa: BLE001 - every other failure is counted, not raised
        rec['crash'] = f'{type(err).__name__}: {err}'
    return rec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--write-pins', action='store_true')
    parser.add_argument('--n-radial', type=int, default=20000)
    args = parser.parse_args(argv)
    if args.n_radial < 1:
        parser.error('--n-radial must be at least 1')
    sys.path[:0] = [str(ROOT)]
    data = json.loads(CASE_FILE.read_text())
    recs = []
    for case in data['cases']:
        rec = run(case, args.n_radial)
        print(json.dumps(rec), flush=True)
        recs.append(rec)
    stops = sum(r.get('stop') is not None for r in recs)
    crashes = sum(r.get('crash') is not None for r in recs)
    ledger = sum((r.get('ledger_max') or 0.0) > LEDGER_TOL for r in recs)
    span = sum((r.get('span_max') or 0.0) > LEDGER_TOL for r in recs)
    print(
        f'cases {len(recs)}  stops {stops}  crashes {crashes}  ledger above {LEDGER_TOL:g}: '
        f'{ledger}  one-span heat change above {LEDGER_TOL:g}: {span}'
    )
    if args.write_pins:
        if crashes or ledger or span:
            raise SystemExit('a case crashed or failed its ledger check; pins not written')
        for case, rec in zip(data['cases'], recs):
            case.update({k: rec[k] for k in ('path', 'first_solid', 'stop', 'refusal')})
        lines = ',\n'.join(json.dumps(c, separators=(', ', ': ')) for c in data['cases'])
        head = json.dumps(data['setup'], separators=(', ', ': '))
        CASE_FILE.write_text(f'{{"setup": {head},\n"cases": [\n{lines}\n]}}\n')


if __name__ == '__main__':
    main()
