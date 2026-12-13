"""The scipy fallback names the install that brings SUNDIALS CVODE back."""

from __future__ import annotations

import pytest

from aragog.solver import entropy_solver as es
from tests.conftest import entropy_eos_copy, needs_eos
from tests.test_entropy_solver_core_module_smoke import _build

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60), needs_eos]


def test_cvode_fallback_names_the_cvode_extra(monkeypatch, caplog):
    """Without scikits-odes-sundials, a 'cvode' solve runs on scipy Radau and says what to install."""
    monkeypatch.setattr(es, '_CVODE_AVAILABLE', False)
    monkeypatch.setattr(es, '_CVODE_IMPORT_ERROR', 'ImportError: no libsundials', raising=False)
    solver = _build(
        'energy_balance', entropy_eos_copy(), end_time=1.0e-3, solver_method='cvode'
    )
    with caplog.at_level('WARNING'):
        solver.solve()
    assert solver._solution.status == 0
    assert caplog.text.count('falling back to scipy Radau') == 1
    assert (
        'scikits-odes-sundials cannot be imported (ImportError: no libsundials)' in caplog.text
    )
    assert 'pip install "fwl-aragog[cvode]"' in caplog.text
