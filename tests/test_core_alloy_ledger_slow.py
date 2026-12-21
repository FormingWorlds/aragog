"""Validation page, section 21: a call of the alloy ledger across a liquidus table node on the
solver core, at 1e4 times tighter tolerances than the default (nightly; times per test are in
docs/Explanations/testing.md).

The call stays below 1e-5 of its CMB heat at the default tolerances and falls at least 20 times
at the tight ones (see tests/test_core_alloy_ledger.py for the alloy and the other rows).
"""

from __future__ import annotations

import pytest

from tests.conftest import entropy_eos_copy, needs_eos
from tests.test_core_alloy_ledger import ALLOY, ENRICHED, _node_call, _residuals
from tests.test_entropy_solver_core_module_smoke import needs_cvode

pytestmark = [pytest.mark.slow, pytest.mark.timeout(7800), needs_eos, needs_cvode]


@pytest.fixture(scope='module')
def shared_eos():
    return entropy_eos_copy()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('alloy', [ENRICHED, ALLOY], ids=['enriched', 'fixed'])
def test_a_call_across_a_node_converges_at_tighter_tolerances(shared_eos, request, alloy):
    """The node calls of the solver core at the default and at 1e4 times tighter tolerances: the
    residual falls at least 20 times (over 5 starts 0 to 4 float spacings apart: 91 to 156 times
    enriched, 48 to 1150 times fixed), so the small fall at 1e3 times tighter tolerances does not
    stop the convergence."""
    params, s_mantle, t_node = _node_call(shared_eos, request, 'gaussian', alloy, 55.0)
    (loose, tightest), ends = _residuals(
        shared_eos, params, t_node + 1e-3, s_mantle, (1.0, 1e-4)
    )
    assert all(t < t_node for t in ends), ends
    assert abs(loose) < 1e-5 and abs(loose) > 20.0 * abs(tightest), (loose, tightest)
