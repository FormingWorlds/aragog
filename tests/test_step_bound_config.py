"""The option ``solver.max_steps_per_call`` over its input domain.

Source: ``aragog.parser._SolverParameters`` and ``aragog.config.solver.SolverConfig``. Contract:
integers from 1 are kept, every other value is refused, and the default is 500000.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aragog.config.solver import SolverConfig
from aragog.parser import _SolverParameters

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _solver_fields(**kw):
    return _SolverParameters(start_time=0.0, end_time=1.0, **kw)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(
    st.one_of(
        st.booleans(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=3),
        st.none(),
        st.integers(max_value=0),
    )
)
def test_max_steps_per_call_rejects_non_positive_and_non_integer(value):
    """Booleans, floats (NaN, inf), strings, None and integers below 1 are refused."""
    with pytest.raises((TypeError, ValueError)):
        _solver_fields(max_steps_per_call=value)
    with pytest.raises((TypeError, ValueError)):
        SolverConfig(start_time=0.0, end_time=1.0, max_steps_per_call=value)


@settings(max_examples=30, deadline=None, derandomize=True)
@given(st.integers(min_value=1, max_value=10**12))
def test_max_steps_per_call_accepts_positive_integers(value):
    """Every integer from 1 up is accepted and kept."""
    assert _solver_fields(max_steps_per_call=value).max_steps_per_call == value
    assert (
        SolverConfig(start_time=0.0, end_time=1.0, max_steps_per_call=value).max_steps_per_call
        == value
    )


def test_max_steps_per_call_default():
    """The default bound is 500000 in the parameters and in the config schema."""
    assert _solver_fields().max_steps_per_call == 500000
    assert SolverConfig(start_time=0.0, end_time=1.0).max_steps_per_call == 500000
