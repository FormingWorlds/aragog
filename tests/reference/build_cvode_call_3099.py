"""Build ``tests/reference/cvode_call_3099.npz`` and ``cvode_call_126106.npz``: each the inputs of
one CVODE call of a coupled run, with the equation-of-state tables cut to the window the call
reaches, and its Radau reference.

The first call runs from 3099.48 yr to 3132.65 yr of a PROTEUS run of 1 Earth mass (``core_bc =
"energy_balance"``, onset law ``mlt_switch_width = 1e-8``, P-S tables from the PALEOS MgSiO3 unified
table, record r22776069, 1350 pressures), with inputs saved by aragog ebfa40d7. The second runs
from 126,106.41 yr to 130,106.41 yr of a similar run with P-S tables from the PALEOS 2-phase MgSiO3
tables, record r19680050, 1350 pressures, with inputs saved by aragog c56021e8. The input is a
pickle of the argument tree of ``aragog.solver.cvode_jax``: a dict with ``args = (data,
(phase_params, eos_jax, None))``, ``t0``, ``t1``, ``y0``, ``tspan``, ``opts``, ``sc = (time scale,
state scale, state offset)``, ``n``, ``off`` and, for the second call, ``commit`` and ``table``.
The right-hand side of the stored tree is the same at that commit and at the commit that builds
this file, except for the mass of a cell: the runs took it from the table density of each state, the
files hold the table density of the start state (:func:`with_cell_mass`), and the reference and the
replay both use that constant mass.

The tables keep every pressure up to 3 grid rows above the deepest mesh pressure. A melt table
keeps the entropies from the liquidus to the cells, a solid table those of the solidus, and in
each row only the columns near the entropies the row is read at (the phase boundary at that
pressure and, for a melt table, the cells) keep their values; the other entries of a row repeat
its nearest kept value (:func:`cut_eos`, :func:`band`); the file keeps the mask of kept entries of
each table. The kept entries are the grid values, so this script checks that the right-hand side
and the Jacobian on the cut tables are finite and equal those on the full tables bit for bit at the
start state, at every state the Radau reference accepts and at its end state, and that these states
lie 2 columns or more inside the cut melt tables, and that the CVODE replay gives the same flag,
times and states on the full tables. ``tests/test_cvode_call_replay.py`` replays the stored call:
flag 0 at the end of the call, every output state inside the window of the cut melt tables, and,
with the right-hand side on tables whose padded entries are NaN (:func:`poisoned`), the same
returned flag, times and states. A trial state of the solver far outside the window can read a
padded entry; no state inside it does. The Radau reference itself runs on the full tables.
The tree is stored as arrays and a JSON description of its classes and fields (no pickle);
``decode`` builds it again from the current classes and fails on a field that the classes no
longer match. A field that a class has gained goes into the stored files with ``--add-fields``: it
gets the default of the class, the value that a new build reads from a saved call without it.

The Radau reference (scipy, rtol 1e-11 and 1e-10, atol of the call times rtol / rtol of the call,
analytic Jacobian) runs to the end of the call plus 1e-3 of its length. The stored tube of each
cell, and of the CMB node entropy S_0 + off g, is max(1e-3 J/kg/K, change of the 1e-11 reference
within +-1e-3 of the call length).

The reference holds 1 melt fraction per face in the separation flux. One cell of the call is just
below its liquidus (melt fraction 0.9987), so the flux between 2 cells of ``aragog.separation``
moves the replay by at most 2e-6 J/kg/K. The stored mesh has no separation peak, so the
right-hand side searches it in each call, which gives the same flux. The stored reference of the
second call also holds 1 melt fraction per face; no test reads it, and the test of that call
solves its own reference.

Usage: ``python tests/reference/build_cvode_call_3099.py <call pickle> <out npz>``, from a commit
with no changes to ``src`` or this script; the script refuses ``python -O``. New fields only:
``python tests/reference/build_cvode_call_3099.py --add-fields <npz> <out npz>``.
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
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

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
            'build the fixture again with tests/reference/build_cvode_call_3099.py, which adds '
            'new fields with --add-fields'
        )
    obj = object.__new__(cls)
    for k, v in spec['f'].items():
        object.__setattr__(obj, k, decode(v, arrays))
    return obj


def with_new_fields(spec: dict) -> dict:
    """The tree ``spec`` of ``encode`` with each field it lacks at the default of its class."""
    if spec['t'] == 'tuple':
        return dict(spec, v=[with_new_fields(x) for x in spec['v']])
    if spec['t'] != 'obj':
        return spec
    module, _, name = spec['cls'].rpartition('.')
    old = dict(spec['f'])
    new = {}
    for field in dataclasses.fields(getattr(importlib.import_module(module), name)):
        if field.name in old:
            new[field.name] = with_new_fields(old.pop(field.name))
        elif field.default is dataclasses.MISSING:
            raise ValueError(f'{field.name} has no default: build the fixture from its pickle')
        else:
            new[field.name] = encode(field.default, {})
    return dict(spec, f=new | old)


def add_fields(src, dst) -> None:
    """Write the stored call ``src`` to ``dst`` with the fields that its classes have gained."""
    with np.load(src, allow_pickle=False) as z:
        stored = {k: z[k] for k in z.files}
    spec = with_new_fields(json.loads(str(stored['spec'])))
    np.savez_compressed(dst, **stored | {'spec': np.array(json.dumps(spec))})


def programs(core_bc: str, data, consts):
    """NumPy RHS and dense Jacobian of the call through the program factory of the CVODE path."""
    data, consts = cj._strong(data), cj._strong(consts)
    paths, treedef = jax.tree_util.tree_flatten_with_path((data, *consts))
    mask = tuple(cj._is_constant(p) for p, _ in paths)
    held = cj._ByValue(tuple(x for (_, x), m in zip(paths, mask, strict=True) if m))
    leaves = [jnp.asarray(x) for (_, x), m in zip(paths, mask, strict=True) if not m]
    st = (core_bc, bool(data[3]), held, (treedef, mask))
    r, _, j, _, _ = cj._programs()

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
    keys = ('y0', 'tspan', 'atol', 'sc', 'yr', 'tube', 'tube_node', 'S_window')
    kept = {
        k: np.unpackbits(z[f'kept{k}'], axis=1, count=meta['kept_columns'][k]).astype(bool)
        for k in TABLES
    }
    return dict(meta=meta, data=data, consts=consts, kept=kept, **{k: arrays[k] for k in keys})


def poisoned(fix: dict) -> tuple:
    """The constants of the call with every padded table entry set to NaN."""
    eos = copy.copy(fix['consts'][1])
    for k in TABLES:
        tab = getattr(eos, k)
        v = np.where(fix['kept'][k], np.asarray(tab._values), np.nan)
        object.__setattr__(eos, k, type(tab)(tab._P_grid.value, tab._S_grid.value, v))
    return fix['consts'][0], eos, fix['consts'][2]


def replay(fix: dict, watch=None, rhs_consts=None, *, strict_newton=False):
    """Run the call with the CVODE options of an entropy solve, to its end time without root
    functions, with the right-hand side on ``rhs_consts`` (default: the constants of the call) and
    the Jacobian on the constants of the call; return the states at the output times reached
    [J/kg/K and J/kg/K/m], those times [solver units], the CVODE flag and its counters, with
    ``jac_calls`` the calls of the analytic Jacobian. With ``strict_newton``, use a convergence
    coefficient of 1e-6 and set both refresh intervals to 1 step."""
    import aragog.solver.entropy_solver as es

    m = fix['meta']
    f = programs(m['core_bc'], fix['data'], rhs_consts or fix['consts'])[0]
    jac = programs(m['core_bc'], fix['data'], fix['consts'])[1]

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

    opts = es._cvode_options(
        m['rtol'], fix['atol'], m['max_steps'], m['max_step'], False, jacfn=jacfn
    )
    for key in ('old_api', 'lmm_type', 'nonlinsolver'):
        del opts[key]
    if strict_newton:
        opts.update(nonlin_conv_coef=1e-6, lsetup_frequency=1, jac_eval_frequency=1)
    solver = es._cvode(rhs_fn, **opts, jacfn=jacfn)
    sol = solver.solve(fix['tspan'], fix['y0'])
    info = dict(solver.get_info(), jac_calls=jac_calls[0])
    states = np.asarray(sol.values.y) * fix['sc']
    return states, np.asarray(sol.values.t), int(sol.flag), info


def ratio(fix: dict, y_end: np.ndarray) -> float:
    """Largest |y_end - Radau| / tube over the entropy cells."""
    n = fix['meta']['n']
    return float(np.max(np.abs(y_end[:n] - fix['yr'][:n]) / fix['tube']))


def node(fix: dict, y: np.ndarray) -> float:
    """CMB node entropy S_0 + off g [J/kg/K] of a physical state."""
    return float(y[0] + fix['meta']['off'] * y[fix['meta']['n']])


def basic(fix: dict, y: np.ndarray) -> np.ndarray:
    """Entropy [J/kg/K] at the basic nodes of a physical state, as the right-hand side of the call
    takes it: interpolated from the cells, the CMB node from :func:`node`."""
    from aragog.jax.phase import entropy_at_basic_nodes

    s = np.array(entropy_at_basic_nodes(fix['data'][0], jnp.asarray(y[: fix['meta']['n']])))
    s[0] = node(fix, y)
    return s


def band(v: np.ndarray, S: np.ndarray, ranges: list) -> tuple[np.ndarray, np.ndarray]:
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


def windows(data, eos: EntropyEOS_JAX, y0: np.ndarray, sc: np.ndarray, off: float) -> tuple:
    """Deepest mesh pressure [Pa] and the entropy windows [J/kg/K] of :func:`cut_eos`: the phase
    boundaries over the mesh, and the start state (cells, CMB node and, with BC 5, the surface)."""
    mesh, n = data[0], y0.size - 1
    s0 = y0[:n] * sc[:n]
    s_all = [*s0, s0[0] + off * y0[n] * sc[n]]
    s_all += [float(data[1].S_surf)] if data[1].outer_bc_type == 5 else []
    p_mesh = np.concatenate([np.ravel(mesh.P_basic), np.ravel(mesh.P_stag)])
    liq, sol = (
        np.interp(p_mesh, b._P.value, np.asarray(b._S)) for b in (eos._liquidus, eos._solidus)
    )
    return float(p_mesh.max()), {
        'melt': (min(liq.min(), *s_all), max(liq.max(), *s_all)),
        'solid': (sol.min(), sol.max()),
        'state': (min(s_all), max(s_all)),
    }


def cut_eos(
    eos: EntropyEOS_JAX, p_max: float, windows: dict
) -> tuple[EntropyEOS_JAX, dict[str, np.ndarray]]:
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


def commit() -> str:
    """HEAD of the repository; refused when ``src`` or this script has changes, or when aragog is
    not imported from ``src`` of this repository."""
    import aragog

    git = ['git', '-C', str(ROOT)]
    run = dict(capture_output=True, text=True, check=True)
    here = str(Path(__file__).resolve().relative_to(ROOT))
    dirty = subprocess.run(
        [*git, 'status', '--porcelain', '--untracked-files=all', '--', 'src', here], **run
    ).stdout
    sha = subprocess.run([*git, 'rev-parse', 'HEAD'], **run).stdout.strip()
    ours = Path(aragog.__file__).resolve().is_relative_to(ROOT / 'src')
    if dirty or not ours or not re.fullmatch('[0-9a-f]{40}', sha):
        raise RuntimeError(
            f'no clean commit to record: {sha!r}, changes {dirty!r}, {aragog.__file__}'
        )
    return sha


def with_cell_mass(mesh, params, eos: EntropyEOS_JAX, s_cells: np.ndarray):
    """``mesh`` of the saved call with the fields the run did not save: the table density at the
    cell entropies ``s_cells`` [J/kg/K] as the cell density [kg/m^3], and silicate only."""
    from aragog.jax.phase import evaluate_phase

    out = copy.copy(mesh)
    rho = evaluate_phase(eos, params, mesh.P_stag, jnp.asarray(s_cells)).density
    object.__setattr__(out, 'cell_density', rho)
    object.__setattr__(out, 'silicate_fraction', jnp.ones_like(rho))
    return out


def main(src: str, dst: str) -> None:
    if not __debug__:
        raise SystemExit('the checks of this script are asserts: run it without -O')
    from scipy.integrate import solve_ivp

    sha = commit()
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
    s_cmb = y0[0] * sc[0] + float(c['off']) * y0[n] * sc[n]
    data = (with_cell_mass(data[0], pp, eos, y0[:n] * sc[:n]), *data[1:])
    small, kept = cut_eos(eos, *windows(data, eos, y0, sc, float(c['off'])))
    win = s_window(small)

    f_full, j_full = programs(c['core_bc'], data, (pp, eos, None))
    arrays: dict = {}
    spec = encode((data, (pp, small, None)), arrays)
    data2, consts2 = decode(json.loads(json.dumps(spec)), arrays)
    f, jac = programs(c['core_bc'], data2, consts2)
    t0, t1 = float(c['t0']), float(c['t1'])

    def same(t, y):
        a, ja = f(t, y), jac(t, y)
        assert np.all(np.isfinite(a)) and np.all(np.isfinite(ja)), t
        np.testing.assert_array_equal(a, f_full(t, y))
        np.testing.assert_array_equal(ja, j_full(t, y))

    same(t0, y0)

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
            same(t, y)
    yr = ref[1e-11][20]
    same(t1, yr / sc)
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
    payload = dict(
        y0=y0, tspan=tspan, atol=atol_c, sc=sc, yr=yr, tube=tube, tube_node=tube_node
    )
    meta['off'] = float(c['off'])
    fix = dict(meta=meta, data=data2, consts=consts2, kept=kept, **payload)
    y_out, t_out, flag, info = replay(fix, watch)
    y_end = y_out[-1]
    y2, t2, flag2, _ = replay(dict(fix, data=data, consts=(pp, eos, None)))
    assert flag2 == flag and np.array_equal(t2, t_out) and np.array_equal(y2, y_out)

    meta.update(
        kept_columns={k: int(v.shape[1]) for k, v in kept.items()},
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_commit=c.get('commit', 'ebfa40d7'),
        table=c.get(
            'table',
            'PALEOS MgSiO3 unified r22776069, P-S tables 1350 x 280 (melt), 1350 x 281 (solid)',
        ),
        built_at_commit=sha,
        t0=t0,
        t1=t1,
        time_scale=tr,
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
        **{f'kept{k}': np.packbits(v, axis=1) for k, v in kept.items()},
        **payload,
        S_window=win,
        **arrays,
    )
    print(json.dumps(meta, indent=1), Path(dst).stat().st_size, 'B')


if __name__ == '__main__':
    if sys.argv[1] == '--add-fields':
        add_fields(*sys.argv[2:4])
    else:
        main(*sys.argv[1:3])
