"""The options that an entropy call passes to CVODE.

Module under test: ``aragog.solver.entropy_solver`` (``EntropySolver._solve_cvode``).
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from tests.test_entropy_solver_const_properties_smoke import _build_const_properties_parameters

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.timeout(60),
    pytest.mark.skipif(es._scikits_cvode is None, reason='scikits-odes-sundials not installed'),
]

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
    """One CVODE solve of a 10-node constant-property mantle; returns the solver, the options of
    each CVODE call and the atol and max_step [solver units] that ``_solve_cvode`` received."""
    seen, real = [], es._scikits_cvode
    args, real_call = [], es.EntropySolver._solve_cvode

    def record(rhs, **opts):
        seen.append(dict(opts))
        return real(rhs, **opts)

    def record_call(self, *a, **k):
        bound = inspect.signature(real_call).bind(self, *a, **k).arguments
        args.append((np.array(bound['atol'], dtype=float), float(bound['max_step'])))
        return real_call(self, *a, **k)

    monkeypatch.setattr(es, '_scikits_cvode', record)
    monkeypatch.setattr(es.EntropySolver, '_solve_cvode', record_call)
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
    assert seen and len(seen) == len(args), (len(seen), len(args))
    return s, seen, args


@pytest.mark.parametrize('core_bc', sorted(SOLVERS))
def test_a_call_passes_the_cvode_options_of_its_mode(monkeypatch, core_bc):
    """BDF to order 2, Newton with 10 iterations and 25 convergence failures, the step budget and
    rtol of the solver, the banded solver only for quasi_steady, the step cap of a molten mantle
    (100 yr) in solver time, and an atol that is the physical atol of the solver on every state
    component (entropy scale S_ref, CMB gradient scale dSdr_ref)."""
    s, seen, args = _solve(monkeypatch, core_bc)
    t_ref = s._build_nondim_scales().t_ref
    scale = np.full(np.size(s._S0), s._S_ref)
    scale[s._n_stag :] = s._dSdr_ref
    for opts, (atol, max_step) in zip(seen, args, strict=True):
        skip = CALLBACKS + ('rtol', 'atol', 'max_steps', 'max_step_size')
        assert {k: v for k, v in opts.items() if k not in skip} == {**BASE, **SOLVERS[core_bc]}
        assert opts['max_steps'] == s._max_steps
        assert opts['rtol'] == s.parameters.solver.rtol
        np.testing.assert_array_equal(opts['atol'], atol)
        np.testing.assert_allclose(opts['atol'] * scale, s.parameters.solver.atol, rtol=1e-12)
        assert opts['max_step_size'] == max_step == pytest.approx(100.0 / t_ref, rel=1e-12)
