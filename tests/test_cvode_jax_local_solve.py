"""A mantle solve on the Jacobian from a few products ends as a solve on the dense one.

Module under test: ``aragog.solver.cvode_jax`` in ``EntropySolver.solve``. Invariants: a run without
a sub-grid lid or a stratified core, also one with the lid stress law in core_module, compiles only
the Jacobian from a few products. Its Newton iterations need at most 20% more rate calls than those
of the dense run. The final states agree to the tolerance defined below from the spread of the
dense runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from aragog.solver import cvode_jax as cj
from tests.conftest import entropy_eos_copy, needs_cvode, needs_eos
from tests.test_cmb_closure_ledger import _jax_args
from tests.test_cvode_jax_lid_stress import WEAK, _lid_states
from tests.test_cvode_jax_local import S_REF
from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build
from tests.test_jax_dsdt_core_module import _build_jax_pieces

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(900), needs_eos, needs_cvode]

N = 9
# Per case the core boundary, the excess of the core temperature over the basal node [K], None
# without one, and the lid stress law.
CASES = {
    'energy_balance': ('energy_balance', None, None),
    'core_module': ('core_module', 50.0, None),
    'lid stress': ('core_module', 2200.0, WEAK),
}


def _start(case):
    """Start entropies [J/kg/K]: a mush, or with the lid stress law a solid mantle that yields."""
    if case == 'lid stress':
        return _lid_states(N)['yielding'][:N] * S_REF
    return np.linspace(2950.0, 2600.0, N)


def _end_state(case, eos, seed=0):
    """End state of a solve over 200 yr and the diagnostics of each factory call. A ``seed`` above 0
    multiplies each start entropy by 1 + 1e-14 times a normal number."""
    core_bc, core_offset, rheology = CASES[case]
    core = core_bc == 'core_module'
    normal = np.random.default_rng(seed).standard_normal(N)
    noise = 1e-14 * normal * (seed > 0)
    solver = _build(
        core_bc,
        eos,
        CORE_MODULE_PARAMS if core else None,
        end_time=200.0,
        solver_method='cvode',
        s_init=_start(case) * (1.0 + noise),
        use_jax_jacobian=True,
        core_offset=core_offset,
        rheology=rheology,
    )
    args, infos = _build_jax_pieces(solver) if core else _jax_args(solver), []

    def factory(scales, mode):
        *callbacks, info = cj.build_jax_rhs_and_jacobian(
            *args[:4],
            np.zeros(N),
            scales,
            core_bc_mode=mode,
            core_module_budget=args[6] if core else None,
            core_module_ra_crit_cmb=solver._core_module_ra_crit_cmb,
        )
        infos.append(info)
        return callbacks

    solver.set_jax_cvode_factory(factory)
    solver.solve()
    assert solver._solution.status == 0
    return solver._solution.y[:, -1], infos


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', CASES)
def test_a_solve_ends_as_on_the_dense_jacobian(case, monkeypatch):
    """The end state differs from the one of the dense Jacobian by at most twice the spread of 5
    dense runs from start states with round-off, or by the relative tolerance 1e-8 of the solver
    where this is larger. The run on the local form compiles 1 Jacobian and no dense one. With the
    lid stress law the solve shows that this form stays on; a matrix without the 7 numbers of the
    lid needs the same rate calls here, so ``test_cvode_jax_lid_stress`` compares the matrix."""
    eos = entropy_eos_copy()
    cj.clear_jit_cache()
    y, infos = _end_state(case, eos)
    assert all(i['local_jac'] and i['jac_calls'] > 0 for i in infos)
    assert (cj._TRACE_COUNTERS['jac'], cj._TRACE_COUNTERS['dense_jac']) == (1, 0)
    monkeypatch.setattr(cj, '_is_local', lambda *_: False)
    reference, dense = _end_state(case, eos)
    assert (cj._TRACE_COUNTERS['jac'], cj._TRACE_COUNTERS['dense_jac']) == (1, 1)
    # In a mush an error of 1%, or a missing neighbour, needs 1.4 to 1.5 times the rate calls.
    assert sum(i['rhs_calls'] for i in infos) <= 1.2 * sum(i['rhs_calls'] for i in dense)
    spread = [np.abs(_end_state(case, eos, k)[0] - reference) for k in range(1, 6)]
    limit = np.maximum(2.0 * np.max(spread, axis=0), 1e-8 * np.abs(reference))
    assert np.all(np.abs(y - reference) <= limit)
    assert (_start(case) - reference[:N]).max() > 1.0  # at least 1 cell cools
