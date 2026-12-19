"""Build ``tests/reference/mlt_switch_width_w0.npz``: the mixing-length law with the hard switch.

The file holds the outputs of the law at ``mlt_switch_width = 0`` for fixed inputs:
``compute_mlt`` (kappa_h, kappa_c, Reynolds number, viscous velocity) of the JAX path on the
gradients ``X`` with D = 0 and D = 1e-6 in 3 regimes (floor-resolving, inviscid, viscous), and
the right-hand side, kappa_h, kappa_c and dS/dr of the numpy path of the 15-node test solver on
the profiles ``mean(S0) + d k``, and the right-hand side on ``S0``, with inner boundary condition
1 (``np_``) and 3 (``np_bc3_``, value ``T_CMB``, which the right-hand side does not read).
``source_commit`` records HEAD of a clean checkout; a commit with the hard switch only takes no
width keyword.

Usage: copy this file into ``tests/reference/`` of a checkout of the commit to store and run
``PYTHONPATH=src:. ARAGOG_TEST_EOS_DIR=<spider_eos of test-data-v1> python
tests/reference/build_mlt_switch_width_w0.py`` from its root.
"""

from __future__ import annotations

from pathlib import Path

import jax

jax.config.update('jax_enable_x64', True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

OUT = Path(__file__).with_name('mlt_switch_width_w0.npz')
# dS/dr [J/kg/K/m]: 0, round-off scale, near w = 1e-8 and strongly unstable.
X = np.array(
    [
        0.0,
        1e-30,
        -1e-30,
        1e-12,
        -1e-12,
        3e-9,
        -3e-9,
        1e-8,
        -1e-8,
        1e-7,
        -1e-7,
        1e-4,
        -1e-4,
        -1.0,
    ]
)
# (mixing length [m], kinematic viscosity [m^2/s]): floor-resolving, inviscid, viscous.
REGIMES = ((1e2, 1.0), (1e5, 1e-6), (1e5, 1e12))
# Entropy step d [J/kg/K] between neighbouring cells of the numpy profiles mean(S0) + d k.
STEPS = (0.0, 2e-7, -2e-7, 2e-3, -2e-3, 2e-2, -2e-2, -20.0)
# Prescribed CMB temperature [K] of the inner boundary condition 3 case.
T_CMB = 4000.0


def w0_keyword() -> dict:
    """``{'mlt_switch_width': 0.0}`` where PhaseParams has the field, else ``{}``."""
    import dataclasses

    from aragog.jax import phase

    names = {f.name for f in dataclasses.fields(phase.PhaseParams)}
    return {'mlt_switch_width': 0.0} if 'mlt_switch_width' in names else {}


def build(width: dict) -> dict[str, np.ndarray]:
    """Outputs of the law for the fixed inputs; ``width`` holds the mlt_switch_width keyword."""
    import equinox as eqx

    from aragog.jax.phase import PhaseParams, compute_mlt
    from tests.test_cmb_closure_ledger import _solver
    from tests.test_jax_kappah_floor_mask import _mesh, _phase

    out = {}
    n = X.size
    for D in (0.0, 1e-6):
        for ml, nu in REGIMES:
            ph = eqx.tree_at(
                lambda q: q.kinematic_viscosity,
                _phase(n, np.linspace(0, 1, n)),
                jnp.full(n, nu),
            )
            p = PhaseParams(
                kappah_floor=10.0,
                phi_rheo=0.4,
                phi_width=0.15,
                eddy_diff_thermal=1.0,
                convective_threshold=D,
                **width,
            )
            r = compute_mlt(jnp.asarray(X), ph, _mesh(n, ml=ml), p, return_aux=True)
            for name, a in zip(('kh', 'kc', 're', 'vv'), r, strict=True):
                out[f'jax_D{D:g}_ml{ml:g}_nu{nu:g}_{name}'] = np.asarray(a)
    for tag, s in (
        ('np', _solver(0.9, core_bc='quasi_steady', solver_method='cvode')),
        ('np_bc3', _bc3_solver()),
    ):
        for key, value in width.items():
            setattr(s.state, f'_{key}', value)
        S0 = np.asarray(s._S0, dtype=float).copy()
        k = np.arange(S0.size)
        for d in STEPS:
            rhs = s._dSdt_single(0.0, S0.mean() + d * k)
            out[f'{tag}_d{d:g}_dSdt'] = np.asarray(rhs, dtype=float)
            for name, attr in (
                ('kh', '_eddy_diffusivity'),
                ('kc', '_kappac'),
                ('dSdr', '_dSdr'),
            ):
                out[f'{tag}_d{d:g}_{name}'] = np.asarray(
                    getattr(s.state, attr), dtype=float
                ).copy()
        out[f'{tag}_g09_dSdt'] = np.asarray(s._dSdt_single(0.0, S0), dtype=float)
    return out


def _bc3_solver():
    """The 15-node test solver of ``build`` with inner boundary condition 3 and the value ``T_CMB``."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.conftest import EOS_DIR, entropy_eos_copy
    from tests.test_cmb_closure_ledger import _profile
    from tests.test_entropy_solver_integration import _build_parameters

    params = _build_parameters(
        core_bc='quasi_steady',
        n_nodes=15,
        inner_boundary_condition=3,
        inner_boundary_value=T_CMB,
        solver_method='cvode',
    )
    eos = entropy_eos_copy(EOS_DIR)
    s = EntropySolver(params, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(_profile(s, eos, 0.9))
    return s


if __name__ == '__main__':
    import os
    from functools import partial
    from subprocess import check_output

    import aragog
    import tests

    root = Path(__file__).resolve().parents[2]
    found = {Path(aragog.__file__).resolve().parent, Path(tests.__file__).resolve().parent}
    if found != {root / 'src' / 'aragog', root / 'tests'}:
        raise SystemExit(f'aragog and tests must come from {root}: {found}')
    env = {k: v for k, v in os.environ.items() if k not in ('GIT_DIR', 'GIT_WORK_TREE')}
    git = partial(check_output, text=True, env=env, cwd=root)
    if Path(git(['git', 'rev-parse', '--show-toplevel']).strip()).resolve() != root:
        raise SystemExit(f'{root} is not the top of its git repository')
    if git(['git', 'status', '--porcelain', '--untracked-files=no']).strip():
        raise SystemExit(f'{root} has changes in tracked files')
    commit = git(['git', 'rev-parse', 'HEAD']).strip()
    arrays = build(w0_keyword())
    np.savez_compressed(OUT, source_commit=commit, **arrays)
    print(f'wrote {OUT} ({len(arrays)} arrays)')
