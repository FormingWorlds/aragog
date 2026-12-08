"""A failed mixing-length diffusivity check inside a CVODE solve reaches the caller.

Source: ``aragog.solver.entropy_solver`` (the NumPy CVODE right-hand side) and
``aragog.solver.entropy_state.check_mlt_diffusivities``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import needs_eos

pytest.importorskip('scikits_odes_sundials')

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


@needs_eos
def test_a_failed_diffusivity_check_inside_cvode_reaches_the_caller(monkeypatch):
    """A failed check_mlt_diffusivities in the NumPy CVODE right-hand side ends the call with its
    own error and message, not with a CVODE failure code."""
    from aragog.solver import entropy_state
    from tests.test_cmb_closure_ledger import _solver

    real, calls = entropy_state.check_mlt_diffusivities, []

    def negated(dsdr, kappa_h, kappa_c, inputs=()):
        calls.append(1)  # the first evaluations run before CVODE starts
        real(dsdr, kappa_h if len(calls) < 20 else -np.abs(kappa_h) - 1.0, kappa_c, inputs)

    monkeypatch.setattr(entropy_state, 'check_mlt_diffusivities', negated)
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    with pytest.raises(RuntimeError, match=r'mixing-length kappa_h\[0\] = ') as info:
        solver.solve()
    assert type(info.value).__name__ == 'MLTDiffusivityError'
    assert any('_cvode' in f.name or 'rhs_fn' in f.name for f in info.traceback), (
        'not raised in CVODE'
    )
