"""The options that an entropy call passes to CVODE.

Module under test: ``aragog.solver.entropy_solver`` (``EntropySolver._solve_cvode``).
"""

from __future__ import annotations

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from tests.test_entropy_solver_const_properties_smoke import _build_const_properties_parameters

pytestmark = [pytest.mark.unit, pytest.mark.timeout(300)]

CALLBACKS = ('rootfn', 'nr_rootfns', 'jacfn')
BASE = {
    'old_api': False,
    'lmm_type': 'BDF',
    'nonlinsolver': 'newton',
    'order': 2,
    'max_nonlin_iters': 10,
    'max_conv_fails': 25,
}
SOLVERS = {
    'quasi_steady': {'linsolver': 'band', 'lband': 2, 'uband': 2},
    'energy_balance': {'linsolver': 'dense'},
}


def _solve(monkeypatch, core_bc):
    """One CVODE solve of a 10-node constant-property mantle; returns the options of each call."""
    seen, real = [], es._scikits_cvode

    def record(rhs, **opts):
        seen.append(dict(opts))
        return real(rhs, **opts)

    monkeypatch.setattr(es, '_scikits_cvode', record)
    p = _build_const_properties_parameters(n_nodes=10, end_time=5.0)
    bc = p.boundary_conditions
    bc.inner_boundary_condition, bc.core_bc = 1, core_bc
    if core_bc == 'energy_balance':  # mixing length > 0 at the CMB face
        p.mesh.mixing_length_profile = 'constant'
    p.energy.solver_method = 'cvode'
    s = es.EntropySolver(p, entropy_eos=None)
    s.initialize()
    if core_bc == 'energy_balance':
        s.set_initial_dSdr_cmb(-2.0e-5)
    s.set_initial_entropy(3050.0)
    s.solve()
    assert seen, 'the solve made no CVODE call'
    return s, seen


@pytest.mark.parametrize('core_bc', sorted(SOLVERS))
def test_a_call_passes_the_cvode_options_of_its_mode(monkeypatch, core_bc):
    """BDF to order 2, Newton with 10 iterations and 25 convergence failures, the step budget and
    rtol of the solver, the per-state atol, and the banded solver only for quasi_steady."""
    s, seen = _solve(monkeypatch, core_bc)
    for opts in seen:
        fixed = {k: opts[k] for k in opts if k not in CALLBACKS + ('rtol', 'atol', 'max_steps')}
        fixed.pop('max_step_size', None)
        assert fixed == {**BASE, **SOLVERS[core_bc]}
        assert opts['max_steps'] == s._max_steps
        assert opts['rtol'] == s.parameters.solver.rtol
        assert np.ndim(opts['atol']) == 1 and np.size(opts['atol']) == np.size(s._S0)
        assert opts.get('max_step_size', 1.0) > 0.0


@pytest.mark.parametrize('core_bc', sorted(SOLVERS))
def test_the_option_helper_gives_the_options_of_the_call(monkeypatch, core_bc):
    """``_cvode_options`` gives the options of each call before its callbacks, in the same order."""
    _, seen = _solve(monkeypatch, core_bc)
    for opts in seen:
        base = {k: v for k, v in opts.items() if k not in CALLBACKS}
        built = es._cvode_options(
            opts['rtol'],
            opts['atol'],
            opts['max_steps'],
            opts.get('max_step_size'),
            core_bc == 'quasi_steady',
        )
        assert list(built) == list(base)
        np.testing.assert_equal(built, base)
