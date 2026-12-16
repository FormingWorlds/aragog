"""PROBE: stall diagnosis for a133, on when ARAGOG_PROBE_DIAG names an output folder.

Logs every mixing-length evaluation whose dS/dr enters the switch band (-w, 0) or puts the CMB
slot within 10 w of 0 (trial states included), the CVODE step after each step, and dumps the
state, the dense JAX Jacobian and the NumPy diagnostics where the step falls below
ARAGOG_PROBE_DIAG_HMIN [yr] (default 1e-3) and where the step bound fires.
"""

import os
import time

import numpy as np

CTX = {'t': np.nan, 'kind': 0}  # kind: 0 other, 1 rhs, 2 jac, 3 dump
REC: list = []
COUNT = np.zeros(4, dtype=np.int64)
STEPS: list = []
STATE = {'call': 0, 'dumps': 0, 'last_dump_step': -10**9}
REC_CAP = 2_000_000


def folder():
    """Output folder, '' when the diagnosis is off."""
    return os.environ.get('ARAGOG_PROBE_DIAG', '')


def hmin():
    """Step size [yr] below which a state is dumped."""
    return float(os.environ.get('ARAGOG_PROBE_DIAG_HMIN', '1e-3'))


def mlt_cb(dsdr, w):
    """jax.debug.callback target: record evaluations in or near the band."""
    a = np.asarray(dsdr, dtype=float)
    a = a.reshape(-1, a.shape[-1])
    for row in a:
        COUNT[CTX['kind']] += 1
        band = (row > -w) & (row < 0.0)
        near0 = abs(row[0]) < 10.0 * w
        keep = band.any() or near0 or os.environ.get('ARAGOG_PROBE_DIAG_ALL') == '1'
        if keep and len(REC) < REC_CAP:
            idx = np.flatnonzero(band)
            REC.append(
                (CTX['t'], CTX['kind'], int(band.sum()), row[0],
                 idx[0] if idx.size else -1, idx[-1] if idx.size else -1, row[1])
            )


def step(t_nd, info, t_ref):
    """Record CVODE counters after a step; return True when a dump is due."""
    h = float(info.get('LastStep', np.nan)) * t_ref  # 'CurrentStep' of scikits is the solver time
    n = int(info.get('NumSteps', -1))
    if STEPS and STEPS[-1][1] == n:
        return False
    STEPS.append((t_nd * t_ref, n, h, float(info.get('CurrentStep', np.nan)) * t_ref,
                  int(info.get('CurrentOrder', -1)), int(info.get('NumErrTestFails', -1)),
                  int(info.get('NumRhsEvals', -1))))
    due = 0.0 < h < hmin() and n - STATE['last_dump_step'] >= 5000 and STATE['dumps'] < 40
    if due:
        STATE['last_dump_step'] = n
    return due


def dump(tag, t_nd, y, t_ref, jacfn, rhs, solver_self):
    """Save state, Jacobian, RHS and NumPy diagnostics of one state."""
    d = folder()
    out = {'t_yr': t_nd * t_ref, 'y_nd': np.array(y, dtype=float)}
    kind = CTX['kind']
    CTX['kind'] = 3
    try:
        if jacfn is not None:
            J = np.zeros((y.size, y.size))
            jacfn(t_nd, np.array(y, dtype=float), None, J)
            out['J_nd'] = J
        out['f_nd'] = np.asarray(rhs(t_nd, np.array(y, dtype=float)), dtype=float)
        st = solver_self.state
        for k in ('_dSdr', '_eddy_diffusivity', '_kappac', '_jconv', '_jcond', '_temperature_basic'):
            v = getattr(st, k, None)
            if v is not None:
                out['np' + k] = np.asarray(v, dtype=float)
        kin = getattr(st, '_cmb_kh_inputs', None)
        if kin is not None:
            out['np_cmb_kh_inputs'] = np.asarray(kin, dtype=float)
    except Exception as err:  # the diagnosis must not end the run
        out['error'] = repr(err)
    finally:
        CTX['kind'] = kind
    STATE['dumps'] += 1
    np.savez_compressed(f'{d}/dump_c{STATE["call"]:03d}_{STATE["dumps"]:02d}_{tag}.npz', **out)


RING: list = []


def ring(t_nd, y, info, t_ref, rhs, solver_self):
    """Keep face arrays and the state of the last ARAGOG_PROBE_DIAG_RING accepted steps."""
    n = int(os.environ.get('ARAGOG_PROBE_DIAG_RING', '0'))
    ns = int(info.get('NumSteps', -1))
    if n <= 0 or (RING and RING[-1]['n'] == ns):
        return
    kind = CTX['kind']
    CTX['kind'] = 3
    try:
        rhs(t_nd, np.array(y, dtype=float))
        st = solver_self.state
        rec = {'n': ns, 't': t_nd * t_ref, 'h': float(info.get('LastStep', np.nan)) * t_ref,
               'q': int(info.get('LastOrder', -1)), 'qc': int(info.get('CurrentOrder', -1)),
               'netf': int(info.get('NumErrTestFails', -1)), 'y': np.array(y, dtype=float)}
        for k in ('_dSdr', '_eddy_diffusivity', '_jconv', '_jcond'):
            rec[k] = np.array(getattr(st, k), dtype=float)
    finally:
        CTX['kind'] = kind
    RING.append(rec)
    if len(RING) > n:
        RING.pop(0)


def flush(t0, t1, tol=None):
    """Write the records of one CVODE call and clear them."""
    d = folder()
    if RING and tol is not None:
        out = {k: np.array([r[k] for r in RING]) for k in RING[0]}
        out['rtol'] = float(tol[0])
        out['atol'] = np.broadcast_to(np.asarray(tol[1], dtype=float), RING[0]['y'].shape).copy()
        np.savez_compressed(f'{d}/ring_{STATE["call"]:03d}.npz', **out)
    RING.clear()
    np.savez_compressed(
        f'{d}/call_{STATE["call"]:03d}.npz',
        t0=t0, t1=t1, wall=time.time(), count=COUNT.copy(),
        rec=np.array(REC, dtype=float).reshape(-1, 7), steps=np.array(STEPS, dtype=float).reshape(-1, 7),
    )
    REC.clear(), STEPS.clear()
    COUNT[:] = 0
    STATE['call'] += 1
    STATE['dumps'] = 0
    STATE['last_dump_step'] = -10**9
