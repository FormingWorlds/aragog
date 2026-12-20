"""Settings and diagnostics of the solid-state convection benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.verification import generate_ssc_0d_reference_benchmarks as benchmark

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]
REFERENCE_DIR = Path(__file__).resolve().parent / 'reference'


def test_verification_reports_a_missing_live_field(monkeypatch):
    """Propagate a missing flux through the full list of diagnostics."""

    def initial_state(solver):
        """Use the initial column for the unrelated 10 Myr yield tests."""
        solver._solution = SimpleNamespace(y=solver._S0.reshape(-1, 1))

    ref = json.loads((REFERENCE_DIR / 'ssc_25Myr.json').read_text())
    live = ref.copy()
    del live['F_top_W_m2']
    assert benchmark.segment_mismatches(live, ref) == ['25 Myr F_top_W_m2 mismatch']
    monkeypatch.setattr(benchmark, 'compute_segment', lambda: live)
    monkeypatch.setattr(benchmark.EntropySolver, 'solve', initial_state)
    data = json.loads((REFERENCE_DIR / 'ssc_0d_reference_benchmarks.json').read_text())
    assert '25 Myr F_top_W_m2 mismatch' in benchmark.verify_benchmarks(data)


def test_segment_solver_settings(monkeypatch):
    """Inspect the calibrated column and the step limit at the CVODE call."""

    def inspect(solver, *args, **kwargs):
        """Stop before integration, after the step override."""
        assert solver.parameters.solver.end_time == pytest.approx(2.5e7, abs=0)
        assert solver._cvode_output_points == 17
        assert solver.parameters.phase_solid.rheology.yield_stress_mu == pytest.approx(
            0.6, abs=0
        )
        assert solver.parameters.solver.rtol == pytest.approx(1e-9, abs=0)
        assert solver._atol_sf == pytest.approx(0.1, abs=0)
        assert kwargs['max_step'] == math.inf
        raise StopIteration

    monkeypatch.setattr(benchmark.EntropySolver, '_solve_cvode', inspect)
    with pytest.raises(StopIteration):
        benchmark.compute_segment()
