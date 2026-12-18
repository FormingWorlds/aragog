"""Regime sweep of the core budget: stops, crashes, ledger closure and frozen-mass rates.

Runs each case of ``tests/reference/core_regime_cases.json`` over its scan of CMB
temperatures and prints one JSON line per case and a count table:

- stop: the first state that ``refuse_unmodelled_regime`` refuses, bisected to 1 mK;
- crash: any other exception, or a non-finite capacity or heat change in an accepted state;
- ledger: at 8 accepted states, the sum of ``heat_change`` over the scan steps from the top of
  the scan (as the solver books it, step by step) against an adaptive quadrature of
  ``capacity_batch`` (substitution T = T_onset - u^2 below onset), failed when the relative
  difference exceeds 1e-6 of the heat that left the core; ``span_max`` is the same difference
  for one ``heat_change`` call over the whole span, the form ``heat_content`` takes;
- frozen (pure iron curves only): the latent heat that solid would release over the whole
  regime sequence, from the superheat on a radial grid, with each shell booked at its own
  melting temperature times ``ds_fusion``; its largest rate over 1 K and 10 K steps below
  the first solid, as a multiple of the secular capacity, the largest frozen mass per kelvin
  [kg/K] over the same steps, and the frozen mass fraction 1, 10 and 100 K below the first
  solid. A bottom-up case checks this instrument against the
  budget's own ``latent_capacity``.

``--write-pins`` writes the path, first solid, stop and refusal kind of each case back into the
case file.

Usage::

    python tools/verification/core_regime_sweep.py [--write-pins] [--n-radial 20000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad

ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = ROOT / 'tests' / 'reference' / 'core_regime_cases.json'
LEDGER_TOL = 1e-6


def _kind(message):
    from tests.test_core_regime_harness import REFUSAL_TEXT

    return next((k for k, text in REFUSAL_TEXT.items() if text in message), 'other')


def _capacity(budget, t):
    return float(np.asarray(budget.capacity_batch(np.full(8, t)))[0])


def _ledger(budget, t_top, t, booked):
    """Relative differences of the booked change and of one ``heat_change(t_top, t - t_top)``
    call against an adaptive quadrature of the capacity."""
    on = float(budget.t_onset)
    hi = max(t, on)
    total = -quad(
        lambda x: _capacity(budget, x), hi, t_top, epsabs=0.0, epsrel=1e-12, limit=200
    )[0]
    if t < on:
        kink = [np.sqrt(on - fr) for fr in [float(budget.t_freeze)] if t < fr < on]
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


def _frozen(budget, n_radial, d_t=0.05, span=400.0):
    """Latent release of a pure iron core on a radial grid; see the module docstring."""
    p = budget.profiles
    r = np.linspace(0.0, float(p.r_cmb), n_radial + 1)
    g = np.asarray(p.adiabat(r, 1.0))
    t_m = np.asarray(budget.melting_curve.t_melt(p.pressure(r)))
    rm = 0.5 * (r[1:] + r[:-1])
    dm = 4.0 * np.pi * rm**2 * np.asarray(p.density(rm)) * np.diff(r)
    lat = 0.5 * (t_m[1:] + t_m[:-1]) * budget.ds_fusion * dm
    t_first = float(np.max(t_m / g))
    temps = t_first - np.arange(0.0, span + d_t / 2, d_t)

    def solid(t):
        s = t * g - t_m
        a, b = s[:-1], s[1:]
        frac = np.where((a < 0) & (b < 0), 1.0, 0.0)
        mixed = (a < 0) != (b < 0)
        cut = np.where(mixed, a / np.where(mixed, a - b, 1.0), 0.0)
        return np.where(mixed, np.where(a < 0, cut, 1.0 - cut), frac)

    lam, mass = np.array([[f @ lat, f @ dm] for f in map(solid, temps)]).T
    c_sec = float(budget.secular_capacity())
    out = {'t_first_radial': round(t_first, 3), 'grid_check': None}
    for w in (1.0, 10.0):
        k = int(round(w / d_t))
        out[f'max_rate_{w:g}K_over_c_sec'] = float(np.max(lam[k:] - lam[:-k]) / w / c_sec)
        out[f'max_dMs_dT_{w:g}K'] = float(np.max(mass[k:] - mass[:-k]) / w)
    for w in (1.0, 10.0, 100.0):
        out[f'frozen_fraction_{w:g}K'] = float(mass[int(round(w / d_t))] / dm.sum())
    probe = t_first - 0.25 * span
    if int(np.asarray(budget.regime_batch(np.full(8, probe)))[0]) == 1:  # bottom-up: canary
        h = 1e-3
        rate = (solid(probe - h) - solid(probe + h)) @ lat / (2 * h)
        out['grid_check'] = float(rate / float(budget.latent_capacity(probe)) - 1.0)
    return out


def run(case, n_radial):
    from aragog.core.melting import IronMeltingCurve
    from tests.test_core_regime_harness import _budget, _first_refusal, _scan

    rec = {'id': case['id']}
    try:
        budget = _budget(case)
        temps = _scan(budget)
        codes = np.asarray(budget.regime_batch(temps))
        rec['path'] = [
            regime
            for i, regime in enumerate(_names(codes))
            if i == 0 or codes[i] != codes[i - 1]
        ]
        rec['first_solid'] = round(float(temps[np.argmax(codes != 0)]), 2)
        stop, message = _first_refusal(budget, temps)
        rec['stop'] = None if stop is None else round(stop, 2)
        rec['refusal'] = None if stop is None else _kind(message)
        accepted = temps if stop is None else temps[temps > stop]
        cap = np.asarray(budget.capacity_batch(accepted))
        steps = [
            budget.heat_change(float(a), float(b - a)) for a, b in zip(accepted, accepted[1:])
        ]
        booked = np.concatenate([[0.0], np.cumsum(steps)])
        picks = np.linspace(1, accepted.size - 1, 8).astype(int)
        ledger = [
            _ledger(budget, float(temps[0]), float(accepted[i]), booked[i]) for i in picks
        ]
        rec['ledger_max'] = max(e for e, _, _ in ledger)
        rec['span_max'] = max(e for _, e, _ in ledger)
        finite = np.all(np.isfinite(cap)) and np.all(np.isfinite(booked))
        rec['crash'] = None if finite else 'non-finite capacity or heat change'
        curve = budget.melting_curve
        if isinstance(curve, IronMeltingCurve) and curve.light_element_fraction == 0.0:
            rec['frozen'] = _frozen(budget, n_radial)
    except Exception as err:  # noqa: BLE001 - every other failure is counted, not raised
        rec['crash'] = f'{type(err).__name__}: {err}'
    return rec


def _names(codes):
    from aragog.core.regime import regime_name

    return [regime_name(int(c)) for c in codes]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--write-pins', action='store_true')
    parser.add_argument('--n-radial', type=int, default=20000)
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT)]
    data = json.loads(CASE_FILE.read_text())
    recs = []
    for case in data['cases']:
        rec = run(case, args.n_radial)
        print(json.dumps(rec), flush=True)
        recs.append(rec)
    stops = sum(r.get('stop') is not None for r in recs)
    crashes = sum(r.get('crash') is not None for r in recs)
    ledger = sum(r.get('ledger_max', 0.0) > LEDGER_TOL for r in recs)
    span = sum(r.get('span_max', 0.0) > LEDGER_TOL for r in recs)
    print(
        f'cases {len(recs)}  stops {stops}  crashes {crashes}  ledger above {LEDGER_TOL:g}: '
        f'{ledger}  one-span heat change above {LEDGER_TOL:g}: {span}'
    )
    if args.write_pins:
        if crashes:
            raise SystemExit('a case crashed; pins not written')
        for case, rec in zip(data['cases'], recs):
            case.update({k: rec[k] for k in ('path', 'first_solid', 'stop', 'refusal')})
        lines = ',\n'.join(json.dumps(c, separators=(', ', ': ')) for c in data['cases'])
        head = json.dumps(data['setup'], separators=(', ', ': '))
        CASE_FILE.write_text(f'{{"setup": {head},\n"cases": [\n{lines}\n]}}\n')


if __name__ == '__main__':
    main()
