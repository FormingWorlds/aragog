"""Build ``tests/reference/cvode_call_3099.npz``: the inputs of one CVODE call of a coupled run,
with the equation-of-state tables cut to the window the call reaches, and its Radau reference.

The call runs from 3099.48 yr to 3132.65 yr of a PROTEUS run of 1 Earth mass (``core_bc =
"energy_balance"``, onset law ``mlt_switch_width = 1e-8``, P-S tables from the PALEOS MgSiO3 unified
table, record r22776069, 1350 pressures). aragog ebfa40d7 (branch ``tl/probe-133-ledger-c4``) saved
its inputs as a pickle of the argument tree of ``aragog.solver.cvode_jax``: a dict with ``args =
(data, (phase_params, eos_jax, None))``, ``t0``, ``t1``, ``y0``, ``tspan``, ``opts``, ``sc = (time
scale, state scale, state offset)``, ``n`` and ``off``. The right-hand side of the stored tree is
the same at that commit and at the commit that builds this file.

The tables keep every pressure up to 3 grid rows above the deepest mesh pressure. A melt table
keeps the entropies from the liquidus to the cells, a solid table those of the solidus, and in
each row only the columns near the entropies the row is read at (the phase boundary at that
pressure and, for a melt table, the cells) keep their values; the other entries of a row repeat
its nearest kept value (:func:`cut_eos`, :func:`band`), and ``kept_melt`` marks the entries that
all 4 melt tables keep (:func:`on_kept`). The kept entries are the grid values, so this script checks that the right-hand side and the
Jacobian on the cut tables equal those on the full tables bit for bit at the start state, at every
state the Radau reference accepts and at its end state, that these states lie 2 columns or more
inside the cut melt tables, and that the CVODE replay gives the same end state on both tables and
reads the melt tables at its returned states on kept entries only. The Radau reference itself runs
on the full tables.
The tree is stored as arrays and a JSON description of its classes and fields (no pickle);
``decode`` builds it again from the current classes and fails on a field that the classes no
longer match.

The Radau reference (scipy, rtol 1e-11 and 1e-10, atol of the call times rtol / rtol of the call,
analytic Jacobian) runs to the end of the call plus 1e-3 of its length. The stored tube of each
cell, and of the CMB node entropy S_0 + off g, is max(1e-3 J/kg/K, change of the 1e-11 reference
within +-1e-3 of the call length).

Usage: ``python tests/reference/build_cvode_call_3099.py <call pickle> <out npz>``
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import importlib
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from aragog.jax.eos import EntropyEOS_JAX, StaticArray  # noqa: E402
from aragog.solver import cvode_jax as cj  # noqa: E402

MARGIN = 3  # entropy columns kept on each side of each range a table row is read in
BOUND = 1e-3  # J/kg/K
TABLES = tuple(
    f'_{field}_{phase}'
    for field in ('temperature', 'heat_capacity', 'density', 'dTdPs')
    for phase in ('melt', 'solid')
)


def encode(obj, arrays: dict) -> dict:
    """JSON description of ``obj``; its arrays go into ``arrays`` under the keys it names."""
    if obj is None:
        return {'t': 'none'}
    if isinstance(obj, np.generic):
        return {'t': 'np', 'd': obj.dtype.str, 'v': obj.item()}
    if isinstance(obj, (bool, int, float, str)):
        return {'t': 'py', 'v': obj}
    if isinstance(obj, (StaticArray, np.ndarray, jax.Array)):
        key = f'a{len(arrays)}'
        if isinstance(obj, StaticArray):
            arrays[key] = np.array(obj.value)
            return {'t': 'static', 'k': key}
        arrays[key] = np.array(obj)
        return {'t': 'arr', 'k': key, 'jax': isinstance(obj, jax.Array)}
    if isinstance(obj, tuple):
        return {'t': 'tuple', 'v': [encode(x, arrays) for x in obj]}
    if dataclasses.is_dataclass(obj):
        cls = type(obj)
        fields = {f.name: encode(getattr(obj, f.name), arrays) for f in dataclasses.fields(obj)}
        return {'t': 'obj', 'cls': f'{cls.__module__}.{cls.__qualname__}', 'f': fields}
    raise TypeError(f'no encoding for {type(obj)!r}')


def decode(spec: dict, arrays) -> object:
    """Build the object that ``encode`` described, from the current classes."""
    t = spec['t']
    if t == 'none':
        return None
    if t == 'py':
        return spec['v']
    if t == 'np':
        return np.dtype(spec['d']).type(spec['v'])
    if t == 'static':
        return StaticArray(arrays[spec['k']])
    if t == 'arr':
        a = np.array(arrays[spec['k']])
        return jnp.asarray(a) if spec['jax'] else a
    if t == 'tuple':
        return tuple(decode(x, arrays) for x in spec['v'])
    if t != 'obj':
        raise ValueError(f'unknown tag {t!r} in the stored tree')
    module, _, name = spec['cls'].rpartition('.')
    cls = getattr(importlib.import_module(module), name)
    have = {f.name for f in dataclasses.fields(cls)}
    if have != set(spec['f']):
        raise ValueError(
            f'{spec["cls"]} fields {sorted(have ^ set(spec["f"]))} differ from the stored tree; '
            'build the fixture again with tests/reference/build_cvode_call_3099.py'
        )
    obj = object.__new__(cls)
    for k, v in spec['f'].items():
        object.__setattr__(obj, k, decode(v, arrays))
    return obj


def programs(core_bc: str, data, consts):
    """NumPy RHS and Jacobian of the call through the program factory of the CVODE path."""
    data, consts = cj._strong(data), cj._strong(consts)
    paths, treedef = jax.tree_util.tree_flatten_with_path((data, *consts))
    mask = tuple(cj._is_constant(p) for p, _ in paths)
    held = cj._ByValue(tuple(x for (_, x), m in zip(paths, mask, strict=True) if m))
    leaves = [jnp.asarray(x) for (_, x), m in zip(paths, mask, strict=True) if not m]
    st = (core_bc, bool(data[3]), held, (treedef, mask))
    r, j, _, _ = cj._programs()

    def rhs(t, y):
        return np.asarray(r(*st, float(t), jnp.asarray(y), *leaves))

    def jac(t, y):
        return np.asarray(j(*st, float(t), jnp.asarray(y), *leaves))

    return rhs, jac


def load_fixture(path) -> dict:
    """The stored call: tree, start state, times, tolerances and the Radau reference."""
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z['meta']))
    arrays = {k: z[k] for k in z.files}
    data, consts = decode(json.loads(str(z['spec'])), arrays)
    cols = meta['kept_melt_shape'][1]
    return dict(
        meta=meta,
        data=data,
        consts=consts,
        kept_melt=np.unpackbits(z['kept_melt_bits'], axis=1, count=cols).astype(bool),
        **{
            k: arrays[k]
            for k in ('y0', 'tspan', 'atol', 'sc', 'yr', 'tube', 'tube_node', 'S_window')
        },
    )


def replay(fix: dict, watch=None):
    """Run the call with the CVODE options of an entropy solve, to its end time without root
    functions; return the states at the times of ``tspan`` [J/kg/K and J/kg/K/m], the time it
    reached [solver units], the CVODE flag and its counters, with ``jac_calls`` the calls of the
    analytic Jacobian."""
    import aragog.solver.entropy_solver as es

    m = fix['meta']
    f, jac = programs(m['core_bc'], fix['data'], fix['consts'])

    def rhs_fn(t, y, ydot):
        if watch is not None:
            watch(y)
        ydot[:] = f(t, y)
        return 0

    jac_calls = [0]

    def jacfn(t, y, fy, J, user_data=None):
        jac_calls[0] += 1
        J[...] = jac(t, y)
        return 0

    opts = es._cvode_options(m['rtol'], fix['atol'], m['max_steps'], m['max_step'], False)
    solver = es._scikits_cvode(rhs_fn, **opts, jacfn=jacfn)
    sol = solver.solve(fix['tspan'], fix['y0'])
    info = dict(solver.get_info(), jac_calls=jac_calls[0])
    return (
        np.asarray(sol.values.y) * fix['sc'],
        float(sol.values.t[-1]),
        int(sol.flag),
        info,
    )


def ratio(fix: dict, y_end: np.ndarray) -> float:
    """Largest |y_end - Radau| / tube over the entropy cells."""
    n = fix['meta']['n']
    return float(np.max(np.abs(y_end[:n] - fix['yr'][:n]) / fix['tube']))


def node(fix: dict, y: np.ndarray) -> float:
    """CMB node entropy S_0 + off g [J/kg/K] of a physical state."""
    return float(y[0] + fix['meta']['off'] * y[fix['meta']['n']])


def band(v: np.ndarray, S: np.ndarray, ranges: list) -> np.ndarray:
    """Copy of table ``v`` whose row i keeps the columns within MARGIN of each entropy range in
    ``ranges[i]`` [J/kg/K]; every other entry takes the nearest kept value of its row. Returns the
    copy and the mask of kept entries."""
    out, keep = v.copy(), np.zeros(v.shape, bool)
    cols = np.arange(S.size)
    for i, rs in enumerate(ranges):
        for lo, hi in rs:
            start = max(np.searchsorted(S, lo) - 1 - MARGIN, 0)
            stop = np.searchsorted(S, hi) + MARGIN + 1
            keep[i, start:stop] = True
        idx = np.flatnonzero(keep[i])
        out[i] = v[i, idx[np.abs(cols[:, None] - idx[None, :]).argmin(1)]]
    return out, keep


def on_kept(fix: dict, P, S) -> np.ndarray:
    """True where the bilinear stencil of the melt tables at (P [Pa], S [J/kg/K]) has only kept
    entries, with the cell index rule of ``aragog.jax.eos._bilinear_interp``."""
    tab = fix['consts'][1]._temperature_melt
    idx = []
    for grid, q in ((tab._P_grid.value, P), (tab._S_grid.value, S)):
        q = np.clip(np.asarray(q, dtype=float), grid[0], grid[-1])
        idx.append(np.clip(np.searchsorted(grid, q, side='right') - 1, 0, grid.size - 2))
    i, j, k = idx[0], idx[1], fix['kept_melt']
    return k[i, j] & k[i + 1, j] & k[i, j + 1] & k[i + 1, j + 1]


def cut_eos(eos: EntropyEOS_JAX, p_max: float, windows: dict) -> EntropyEOS_JAX:
    """Copy of ``eos`` with every table cut to P <= 3 rows above ``p_max``, and the tables of each
    phase to S within MARGIN columns of ``windows[phase]`` (phase 'melt' or 'solid', [J/kg/K]);
    the phase boundaries keep the same pressures. Each row of a melt table keeps the liquidus and
    the state window ``windows['state']``, each row of a solid table the solidus (:func:`band`).
    Returns the copy and the mask of kept entries of each table."""
    out, masks = copy.copy(eos), {}
    for name in TABLES:
        tab = getattr(eos, name)
        P, S, v = tab._P_grid.value, tab._S_grid.value, np.asarray(tab._values)
        s_lo, s_hi = windows[name.rsplit('_', 1)[1]]
        i1 = min(int(np.searchsorted(P, p_max)) + 3, P.size - 1)
        j0 = max(int(np.searchsorted(S, s_lo)) - 1 - MARGIN, 0)
        j1 = min(int(np.searchsorted(S, s_hi)) + MARGIN, S.size - 1)
        phase = name.rsplit('_', 1)[1]
        b = eos._liquidus if phase == 'melt' else eos._solidus
        s_b = np.interp(P[: i1 + 3], b._P.value, np.asarray(b._S))
        ranges = [
            [(s_b[max(i - 1, 0) : i + 2].min(), s_b[max(i - 1, 0) : i + 2].max())]
            for i in range(i1 + 1)
        ]
        if phase == 'melt':
            ranges = [r + [windows['state']] for r in ranges]
        cut, masks[name] = band(v[: i1 + 1, j0 : j1 + 1], S[j0 : j1 + 1], ranges)
        object.__setattr__(out, name, type(tab)(P[: i1 + 1], S[j0 : j1 + 1], cut))
    for name in ('_liquidus', '_solidus'):
        b = getattr(eos, name)
        P = b._P.value
        i1 = min(int(np.searchsorted(P, p_max)) + 3, P.size - 1)
        object.__setattr__(out, name, type(b)(P[: i1 + 1], np.asarray(b._S)[: i1 + 1]))
    tabs = [getattr(out, n) for n in TABLES]
    object.__setattr__(out, 'P_min', min(t.P_min for t in tabs))
    object.__setattr__(out, 'P_max', max(t.P_max for t in tabs))
    object.__setattr__(out, 'S_min', min(t.S_min for t in tabs))
    object.__setattr__(out, 'S_max', max(t.S_max for t in tabs))
    return out, masks


def s_window(eos: EntropyEOS_JAX) -> np.ndarray:
    """Entropy range [J/kg/K] that every cut melt table covers by 2 columns or more on each side."""
    melt = [n for n in TABLES if n.endswith('_melt')]
    lo = max(getattr(eos, n)._S_grid.value[2] for n in melt)
    hi = min(getattr(eos, n)._S_grid.value[-3] for n in melt)
    return np.array([lo, hi])


def main(src: str, dst: str) -> None:
    from scipy.integrate import solve_ivp

    raw = Path(src).read_bytes()
    c = pickle.loads(raw)
    data, (pp, eos, budget) = c['args']
    assert budget is None and c['core_bc'] == 'energy_balance'
    tr, sc, off0 = (
        float(c['sc'][0]),
        np.asarray(c['sc'][1], dtype=float),
        np.asarray(c['sc'][2]),
    )
    assert np.all(off0 == 0.0), 'the stored calls have no state offset'
    n, y0 = int(c['n']), np.asarray(c['y0'], dtype=float)
    mesh = data[0]
    s0 = y0[:n] * sc[:n]
    s_cmb = s0[0] + float(c['off']) * y0[n] * sc[n]
    s_all = [*s0, s_cmb] + ([float(data[1].S_surf)] if data[1].outer_bc_type == 5 else [])
    p_mesh = np.concatenate([np.ravel(mesh.P_basic), np.ravel(mesh.P_stag)])
    liq, sol = (
        np.interp(p_mesh, b._P.value, np.asarray(b._S)) for b in (eos._liquidus, eos._solidus)
    )
    windows = {
        'melt': (min(liq.min(), *s_all), max(liq.max(), *s_all)),
        'solid': (sol.min(), sol.max()),
        'state': (min(s_all), max(s_all)),
    }
    small, masks = cut_eos(eos, float(p_mesh.max()), windows)
    melt = [masks[k] for k in TABLES if k.endswith('_melt')]
    assert len({m.shape for m in melt}) == 1
    kept_melt = np.logical_and.reduce(melt)
    win = s_window(small)

    f_full, j_full = programs(c['core_bc'], data, (pp, eos, None))
    arrays: dict = {}
    spec = encode((data, (pp, small, None)), arrays)
    data2, consts2 = decode(json.loads(json.dumps(spec)), arrays)
    f, jac = programs(c['core_bc'], data2, consts2)
    t0, t1 = float(c['t0']), float(c['t1'])
    np.testing.assert_array_equal(f(t0, y0), f_full(t0, y0))
    np.testing.assert_array_equal(jac(t0, y0), j_full(t0, y0))

    seen = [np.inf, -np.inf]

    def extent(y):
        y = np.atleast_2d(y)
        cells = y[:, :n] * sc[:n]
        node = cells[:, 0] + float(c['off']) * y[:, n] * sc[n]
        return min(cells.min(), node.min()), max(cells.max(), node.max())

    def watch(y):
        lo, hi = extent(y)
        seen[0], seen[1] = min(seen[0], lo), max(seen[1], hi)

    rtol_c = float(c['opts']['rtol'])
    atol_c = np.broadcast_to(np.asarray(c['opts']['atol'], dtype=float), y0.shape)
    L = t1 - t0
    tw = t1 + np.linspace(-1e-3, 1e-3, 41) * L
    ref = {}
    for rt in (1e-10, 1e-11):
        s = solve_ivp(
            f_full,
            (t0, tw[-1]),
            y0,
            method='Radau',
            jac=j_full,
            rtol=rt,
            atol=atol_c * rt / rtol_c,
            dense_output=True,
        )
        assert s.success, s.message
        ref[rt] = s.sol(tw).T * sc
        for y in (s.y.T, s.sol(tw).T):
            lo, hi = extent(y)
            assert win[0] <= lo and hi <= win[1], ((lo, hi), win)
        for y, t in zip(s.y.T, s.t):
            np.testing.assert_array_equal(f(t, y), f_full(t, y))
            np.testing.assert_array_equal(jac(t, y), j_full(t, y))
    yr = ref[1e-11][20]
    np.testing.assert_array_equal(f(t1, yr / sc), f_full(t1, yr / sc))
    np.testing.assert_array_equal(jac(t1, yr / sc), j_full(t1, yr / sc))
    tube = np.maximum(np.abs(ref[1e-11][:, :n] - yr[:n]).max(0), BOUND)
    nodes = {rt: r[:, 0] + float(c['off']) * r[:, n] for rt, r in ref.items()}
    tube_node = max(float(np.abs(nodes[1e-11] - nodes[1e-11][20]).max()), BOUND)
    assert np.all(np.abs(ref[1e-10][20, :n] - yr[:n]) <= tube), 'the 2 references differ'
    assert abs(nodes[1e-10][20] - nodes[1e-11][20]) <= tube_node, 'the 2 references differ'
    meta = dict(
        core_bc=c['core_bc'],
        n=n,
        rtol=rtol_c,
        max_steps=int(c['opts']['max_steps']),
        max_step=float(c['opts']['max_step_size']),
    )
    tspan = np.asarray(c['tspan'], dtype=float)
    assert tspan[0] == t0 and tspan[-1] == t1, (tspan[[0, -1]], t0, t1)
    payload = dict(
        y0=y0, tspan=tspan, atol=atol_c, sc=sc, yr=yr, tube=tube, tube_node=tube_node
    )
    fix = dict(meta=meta, data=data2, consts=consts2, kept_melt=kept_melt, **payload)
    y_out, t_end, flag, info = replay(fix, watch)
    y_end = y_out[-1]
    assert flag == 0 and t_end == t1, (flag, t_end, t1)
    p_cells, p_node = np.ravel(mesh.P_stag), float(np.ravel(mesh.P_basic)[0])
    for y in (*(s.y.T * sc), *y_out):
        assert on_kept(fix, p_cells, y[:n]).all() and on_kept(
            fix, p_node, y[0] + float(c['off']) * y[n]
        )
    y_full, t_full, flag_full, _ = replay(dict(fix, data=data, consts=(pp, eos, None)))
    assert (flag_full, t_full) == (flag, t_end)
    np.testing.assert_array_equal(y_out, y_full)

    git = ['git', '-C', str(Path(__file__).resolve().parents[2])]
    run = dict(capture_output=True, text=True, check=True)
    here = 'tests/reference/build_cvode_call_3099.py'
    dirty = subprocess.run([*git, 'status', '--porcelain', '--', 'src', here], **run).stdout
    sha = subprocess.run([*git, 'rev-parse', 'HEAD'], **run).stdout.strip()
    assert not dirty and re.fullmatch('[0-9a-f]{40}', sha), (sha, dirty)
    meta.update(
        kept_melt_shape=list(kept_melt.shape),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_commit='ebfa40d7',
        table='PALEOS MgSiO3 unified r22776069, P-S tables 1350 x 280 (melt), 1350 x 281 (solid)',
        built_at_commit=sha,
        t0=t0,
        t1=t1,
        time_scale=tr,
        off=float(c['off']),
        margin_columns=MARGIN,
        replay_seen_S=[float(x) for x in seen],
        radau_dS_cmb_node=float(nodes[1e-11][20] - s_cmb),
        replay_dS_cmb_node=float((y_end[0] + float(c['off']) * y_end[n]) - s_cmb),
        replay_ratio=ratio(fix, y_end),
        replay_steps=int(info['NumSteps']),
    )
    np.savez_compressed(
        dst,
        spec=np.array(json.dumps(spec)),
        meta=np.array(json.dumps(meta)),
        kept_melt_bits=np.packbits(kept_melt, axis=1),
        **payload,
        S_window=win,
        **arrays,
    )
    print(json.dumps(meta, indent=1), Path(dst).stat().st_size, 'B')


if __name__ == '__main__':
    main(*sys.argv[1:3])
