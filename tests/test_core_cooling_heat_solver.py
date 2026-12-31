"""Fast cooling of a falling-crystal core in the entropy solver: each call books all heat.

The core of ``test_core_iron_snow_solver`` loses, in 10 yr, the heat that cools it 48 K or 58 K
below its first crystals. CVODE then takes steps of up to some K, long against the cooling that
freezes 1 shell of the core, and the heat that the core gives up must still be the heat that
flowed out of it.
"""

from __future__ import annotations

import numpy as np
import pytest

from aragog.core import iron_snow as snow
from tests.conftest import needs_eos
from tests.test_core_iron_snow_solver import FALL, _next_call, _solver
from tests.test_core_iron_snow_solver import eos as eos
from tests.test_core_iron_snow_solver import pytestmark as _marks

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600), needs_eos, _marks[-1]]

YEAR = 365.25 * 86400.0
YEARS = 10.0
MISS = 1e-4  # relative difference of the booked heat and the heat that flowed


def _cool(eos, sulfur, drop, calls=1, seen=None):
    """The core that loses the heat of cooling ``drop`` [K] below its first crystals in ``calls``
    equal calls: the solver and, per call, the booked heat and the heat that flowed [J]. The list
    ``seen`` takes the solver before the first call."""
    core = {**FALL, 'w_S': sulfur}
    probe = _solver(eos, YEARS, core=core)
    path = probe.core_snow.path
    path.extend(path.t_first - drop - 1.0)
    need = float(probe._core_module_budget.secular_capacity()) * (drop + 0.5)
    need += path.released_at(path.t_first - drop)
    core['q_radio'] = -need / (YEARS * YEAR)
    span = YEARS / calls
    s = _solver(eos, span, core=core)
    s.core_snow.path = path  # built once
    if seen is not None:
        seen.append(s)
    heat = []
    for k in range(calls):
        if k:
            _next_call(s, k * span, (k + 1) * span)
        s.solve()
        out = s.get_state()
        heat.append((out.step_dE_core_J, core['q_radio'] * span * YEAR - out.step_dE_F_cmb_J))
    return s, np.array(heat)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('sulfur', 'drop'), [(1e-2, 48.0), (3e-3, 58.0), (1e-3, 58.0), (1e-4, 58.0)]
)
def test_a_fast_cooling_call_books_the_heat_of_all_new_crystals(eos, sulfur, drop):
    """1 call of 10 yr books the heat that flowed out of the core, of which the crystals give
    over a quarter. The core cools by ``drop`` less the heat that the mantle takes or gives."""
    s, heat = _cool(eos, sulfur, drop)
    booked, flowed = heat[0]
    end = s.core_snow.result
    assert booked == pytest.approx(flowed, rel=MISS)
    assert s.core_snow.path.released_at(end.t_core) > 0.25 * abs(booked)
    assert s.core_snow.path.t_first - end.t_core == pytest.approx(drop, rel=0.05)


@pytest.mark.physics_invariant
def test_five_fast_calls_end_where_one_call_ends(eos):
    """5 calls of 2 yr, about 10 K each, book their heat 1 by 1, and end where 1 call of 10 yr
    ends, in temperature, inner core and heat."""
    one, heat = _cool(eos, 1e-2, 48.0)
    five, parts = _cool(eos, 1e-2, 48.0, calls=5)
    np.testing.assert_allclose(parts[:, 0], parts[:, 1], rtol=MISS)
    assert parts[:, 0].sum() == pytest.approx(heat[0, 0], rel=MISS)
    a, b = one.core_snow.result, five.core_snow.result
    assert b.t_core == pytest.approx(a.t_core, abs=5e-3)
    assert b.inner_core == pytest.approx(a.inner_core, rel=MISS)


@pytest.mark.physics_invariant
def test_a_call_that_loses_heat_stops(eos, monkeypatch):
    """With the inner core that grows by whole shells the call jumps over the heat of some of them:
    it stops with a message that gives both heats, not a RuntimeError, which a caller takes for
    a failed solve and skips. The solver then holds no solution and no crystals of that call."""
    seen = []
    monkeypatch.setattr(
        snow.SnowPath, '_surface', lambda self, t, col, f: (col.m_ic, col.moment(), 0.0 * f)
    )
    with pytest.raises(snow.CoreHeatError, match='does not close') as stop:
        _cool(eos, 3e-3, 25.0, seen=seen)
    assert not isinstance(stop.value, RuntimeError)
    assert seen[0]._solution is None
    assert seen[0].core_snow.result == seen[0].core_snow.entry
