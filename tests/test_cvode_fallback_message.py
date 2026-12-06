"""The scipy fallback names the install that brings SUNDIALS CVODE back."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from aragog.solver import entropy_solver as es
from tests.conftest import entropy_eos_copy, needs_eos

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_entropy_solver_core_module_smoke import _build  # noqa: E402

pytestmark = [pytest.mark.smoke, needs_eos]


def test_cvode_fallback_names_the_jax_extra(monkeypatch, caplog):
    """Without scikits-odes-sundials, a 'cvode' solve runs on scipy Radau and says what to install."""
    monkeypatch.setattr(es, '_CVODE_AVAILABLE', False)
    solver = _build(
        'energy_balance', entropy_eos_copy(), end_time=1.0e-3, solver_method='cvode'
    )
    with caplog.at_level('WARNING'):
        solver.solve()
    msgs = [
        r.getMessage()
        for r in caplog.records
        if 'falling back to scipy Radau' in r.getMessage()
    ]
    assert len(msgs) == 1
    assert 'scikits-odes-sundials is not installed' in msgs[0]
    assert 'pip install "fwl-aragog[jax]"' in msgs[0]
