"""A mantle solve on the Jacobian from a few forward products ends as a solve on the dense one.

Module under test: ``aragog.solver.cvode_jax`` in ``EntropySolver.solve``. Invariants: a run without
a lid or a stratified core compiles only the local Jacobian. Its Newton iterations need at most
20% more rate calls than those of the dense run. The final states agree to the tolerance defined
below from the spread of the dense runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from aragog.solver import cvode_jax as cj
from tests.conftest import entropy_eos_copy, needs_cvode, needs_eos
from tests.test_cmb_closure_ledger import _jax_args
from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build
from tests.test_jax_dsdt_core_module import _build_jax_pieces

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos, needs_cvode]

INITIAL_ENTROPY = np.linspace(2950.0, 2600.0, 9)  # J/kg/K


def _end_state(core_bc, eos, seed=0):
    """End state of a solve over 200 yr and the diagnostics of each factory call. A ``seed`` above 0
    multiplies each start entropy by 1 + 1e-14 times a normal number."""
    core = core_bc == 'core_module'
    normal = np.random.default_rng(seed).standard_normal(INITIAL_ENTROPY.size)
    noise = 1e-14 * normal * (seed > 0)
    solver = _build(
        core_bc,
        eos,
        CORE_MODULE_PARAMS if core else None,
        end_time=200.0,
        solver_method='cvode',
        s_init=INITIAL_ENTROPY * (1.0 + noise),
        use_jax_jacobian=True,
        core_offset=50.0 if core else None,
    )
    args, infos = _build_jax_pieces(solver) if core else _jax_args(solver), []

    def factory(scales, mode):
        *callbacks, info = cj.build_jax_rhs_and_jacobian(
            *args[:4],
            np.zeros_like(INITIAL_ENTROPY),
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
@pytest.mark.parametrize('core_bc', ['energy_balance', 'core_module'])
def test_a_solve_ends_as_on_the_dense_jacobian(core_bc, monkeypatch):
    """The end state differs from the one of the dense Jacobian by at most twice the spread of 5
    dense runs from start states with round-off, or by the relative tolerance 1e-8 of the solver
    where this is larger. The run on the local form compiles 1 Jacobian and no dense one."""
    eos = entropy_eos_copy()
    cj.clear_jit_cache()
    y, infos = _end_state(core_bc, eos)
    assert all(i['local_jac'] and i['jac_calls'] > 0 for i in infos)
    assert (cj._TRACE_COUNTERS['jac'], cj._TRACE_COUNTERS['dense_jac']) == (1, 0)
    monkeypatch.setattr(cj, '_is_local', lambda *_: False)
    reference, dense = _end_state(core_bc, eos)
    assert (cj._TRACE_COUNTERS['jac'], cj._TRACE_COUNTERS['dense_jac']) == (1, 1)
    # A matrix with an error of 1%, or without a neighbour, needs 1.4 to 1.5 times the rate calls.
    assert sum(i['rhs_calls'] for i in infos) <= 1.2 * sum(i['rhs_calls'] for i in dense)
    spread = [np.abs(_end_state(core_bc, eos, k)[0] - reference) for k in range(1, 6)]
    limit = np.maximum(2.0 * np.max(spread, axis=0), 1e-8 * np.abs(reference))
    assert np.all(np.abs(y - reference) <= limit)
    change = np.abs(reference[: INITIAL_ENTROPY.size] - INITIAL_ENTROPY)
    assert change.max() > 1.0  # the mantle cools
