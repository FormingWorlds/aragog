"""Melt levels of the lowest cell that end a solver call: the level, its root and its setting."""

from __future__ import annotations

import importlib.resources
import logging
import math
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from aragog.config.energy import CMB_TRANSITION_LEVELS_MAX, EnergyConfig
from aragog.parser import Parameters, _EnergyParameters
from aragog.solver.entropy_solver import (
    EntropySolver,
    _next_melt_level,
    _PhaseBoundarySegmentRoot,
    _phi_cap_event_factory,
    _PhiCapRootFunction,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

_FLAGS = dict(
    conduction=True, convection=True, gravitational_separation=False, mixing=False,
    radionuclides=False, tidal=False,
)  # fmt: skip
_BUILDERS = pytest.mark.parametrize('build', [_EnergyParameters, EnergyConfig])
_LEVELS = st.integers(2, CMB_TRANSITION_LEVELS_MAX)
S_SOL, S_LIQ = 3270.0, 3910.0  # near the base of an Earth-size mantle [J/kg/K]


# The level below a start


@pytest.mark.parametrize(
    ('x', 'level'),
    [
        (7.0, 1.0),  # far above the liquidus
        (1.126, 1.0),
        (1.125, 0.75),  # exactly half an interval above the liquidus: too close
        (1.0, 0.75),
        (0.876, 0.75),
        (0.875, 0.5),
        (0.126, 0.0),
        (0.125, None),  # exactly half an interval above the solidus
        (0.0, None),
        (-3.0, None),
        (math.nan, None),
        (math.inf, 1.0),
        (-math.inf, None),
    ],
)
def test_the_next_of_4_levels_lies_more_than_half_an_interval_below(x, level):
    """Hand values for 4 intervals (levels 1, 0.75, 0.5, 0.25, 0), with the ties, the starts
    outside the transition and the non-finite starts."""
    assert _next_melt_level(x, 4) == level
    assert level is None or not x - level <= 0.125


@given(x=st.floats(-2.0, 3.0), n=_LEVELS)
@example(x=1.0, n=3)
def test_the_next_level_is_the_highest_one_far_enough_below(x, n):
    """For any start and number of intervals the level is one of k / n, more than half an interval
    below the start, and the level above it is not; no level only below half an interval."""
    level = _next_melt_level(x, n)
    round_off = 1e-9
    if level is None:
        assert x * n <= 0.5 + round_off
    else:
        k = level * n
        assert k == pytest.approx(round(k), abs=round_off) and 0.0 <= level <= 1.0
        assert (x - level) * n > 0.5 - round_off
        assert level == 1.0 or (x - level) * n <= 1.5 + round_off


@given(n=_LEVELS, miss=st.floats(-1e-6, 1e-6))
def test_a_cooling_cell_meets_every_level_once(n, miss):
    """From above the liquidus, with each call ending within 1e-6 of its level, the calls end at
    all n + 1 levels from 1 to 0, each once and in order, and then no level is left."""
    x, met = 1.5, []
    while (level := _next_melt_level(x, n)) is not None:
        met.append(level)
        x = level + miss
        assert len(met) <= n + 1
    np.testing.assert_allclose(met, np.arange(n, -1, -1) / n, atol=1e-12)


# The root function and its scipy twin


def _roots(eos=None, **caps):
    """The CVODE root function and the scipy event of 3 cells at 3500 J/kg/K, state scale 1000."""
    kw = dict(
        eos=eos or MagicMock(),
        P_stag=np.array([130e9, 70e9, 10e9]),
        cell_mass=np.ones(3),
        n_stag=3,
        phi0_global=0.5,
        cap=0.0,
        state_scale=np.full(3, 1000.0),
        S0_per_cell=np.full(3, 3500.0),
        T0_per_cell=np.full(3, 4000.0),
    )
    kw.update(caps)
    return _PhiCapRootFunction(**kw), _phi_cap_event_factory(**kw)


def _values(roots, y):
    """Value and binding cap of both twins at the state ``y``, which must agree."""
    root, event = roots
    g = np.zeros(1)
    assert root.evaluate(0.0, y, g) == 0
    assert event(0.0, y) == pytest.approx(g[0], rel=1e-12, abs=1e-12)
    assert event.binding_cap == root.binding_cap
    return float(g[0]), root.binding_cap


def test_the_root_is_the_entropy_of_the_lowest_cell_above_its_level():
    """Both twins return S[0] - S_level in J/kg/K, positive above the level, 0 on it, negative
    below; the upper cells do not enter, and without a level nothing is armed."""
    roots = _roots(melt_level_entropy=3480.0, melt_level_scale=20.0)
    assert _values(roots, [3.5, 0.1, 9.0]) == (pytest.approx(20.0), 'cmb_level')
    assert _values(roots, [3.48, 9.0, 0.1]) == (pytest.approx(0.0, abs=1e-9), 'cmb_level')
    assert _values(roots, [3.47, 3.5, 3.5]) == (pytest.approx(-10.0), 'cmb_level')
    assert _values(_roots(), [3.47, 3.5, 3.5]) == (1.0, None)


def test_the_smallest_margin_of_all_armed_stops_binds():
    """With an entropy cap of 15 J/kg/K and a level 20 J/kg/K below the start, the cap binds while
    all cells cool together; with a cap of 25 the level binds."""
    y = [3.49, 3.49, 3.49]
    level = dict(melt_level_entropy=3480.0, melt_level_scale=20.0)
    assert _values(_roots(cap_entropy=15.0, **level), y) == (pytest.approx(5.0), 'entropy')
    assert _values(_roots(cap_entropy=25.0, **level), y) == (pytest.approx(10.0), 'cmb_level')
    floor = dict(floor_weights=np.array([0.0, 0.0, 1.0]), floor_level=3483.0, floor_margin=9.0)
    assert _values(_roots(**floor, **level), y) == (pytest.approx(7.0), 'eos_floor')


def test_a_failed_evaluation_does_not_end_the_call_at_a_level():
    """When the evaluation raises, both twins return a positive value and name no stop; with only
    a level armed that value is the interval between 2 levels."""
    root, event = _roots(melt_level_entropy=3480.0, melt_level_scale=20.0)
    g = np.zeros(1)
    assert root.evaluate(0.0, object(), g) == 0
    assert g[0] == 20.0 == event(0.0, object())
    assert root.binding_cap is None and event.binding_cap is None


def test_a_segment_root_scales_the_level_by_the_interval():
    """Without the found flags of CVODE, a rate segment names the component closest to 0 in its
    own unit: 1 J/kg/K from a level with intervals of 20 beats 2 J/kg/K of a stiff zone of 10."""
    cap = _roots(melt_level_entropy=3480.0, melt_level_scale=20.0)[0]
    S_liq, S_sol = np.full(4, 3469.0), np.full(4, 2000.0)
    segment = _PhaseBoundarySegmentRoot(
        S_liq, S_sol, np.full(3, 3.5), 10.0, None, np.full(3, 1000.0), 3, cap=cap
    )
    assert segment.names[0] == 'cap'
    assert segment.fired(0.0, np.full(3, 3.481)) == 'cap'
    assert segment.fired(0.0, np.array([3.4895, 3.4791, 3.5])) == 'stiff'


# The solver methods around a call


def _stub(n, core_bc='quasi_steady'):
    """The part of a solver that the 2 level methods read."""
    logged = []
    return SimpleNamespace(
        parameters=SimpleNamespace(energy=SimpleNamespace(cmb_transition_levels=n)),
        _core_bc=core_bc,
        _warn_once=lambda key, message, level: logged.append((level, message)),
        _solution='this call',
        logged=logged,
    )


def test_the_level_of_a_call_in_entropy():
    """At a melt fraction of 0.6 with 32 intervals the next level is 18/32 (0.6 - 1/64 lies above
    18/32 but below 19/32), at S_sol + 18/32 (S_liq - S_sol), with intervals of 20 J/kg/K."""
    level, stop = EntropySolver._melt_level_stop(_stub(32), S_SOL + 384.0, S_SOL, S_LIQ)
    assert level == 18 / 32
    assert stop == dict(
        melt_level_entropy=pytest.approx(3630.0), melt_level_scale=pytest.approx(20.0)
    )


@pytest.mark.parametrize(
    ('n', 'S_low', 'S_sol', 'S_liq'),
    [
        (0, 3600.0, S_SOL, S_LIQ),  # off
        (32, S_SOL + 9.0, S_SOL, S_LIQ),  # under half an interval above the solidus
        (32, 3600.0, 3400.0, 3400.0),  # no transition
        (32, 3600.0, 3500.0, 3400.0),  # curves crossed
        (32, math.nan, S_SOL, S_LIQ),
    ],
)
def test_no_stop_without_a_level_below_the_start(n, S_low, S_sol, S_liq):
    """No root is armed with the setting at 0, near the solidus, for a pressure without a melting
    interval and for a start that is not a number; nothing is logged."""
    stub = _stub(n)
    assert EntropySolver._melt_level_stop(stub, S_low, S_sol, S_liq) == (None, {})
    assert stub.logged == []


def test_the_gradient_core_says_that_it_does_not_use_the_levels():
    """The gradient core arms no level and says so at INFO, and only when the levels are on."""
    on, off = _stub(32, 'gradient'), _stub(0, 'gradient')
    assert EntropySolver._melt_level_stop(on, 3600.0, S_SOL, S_LIQ) == (None, {})
    assert EntropySolver._melt_level_stop(off, 3600.0, S_SOL, S_LIQ) == (None, {})
    assert [level for level, _ in on.logged] == [logging.INFO] and off.logged == []
    assert 'cmb_transition_levels' in on.logged[0][1]


@pytest.mark.parametrize('kind', [int, np.int8, np.uint8, np.int64])
def test_a_narrow_numpy_integer_gives_the_level_of_the_same_python_integer(kind):
    """From above the liquidus 127 intervals stop at the liquidus in every integer type: 127 + 1
    does not fit in an int8, which must not move the level."""
    level, stop = EntropySolver._melt_level_stop(_stub(kind(127)), S_LIQ + 20.0, S_SOL, S_LIQ)
    assert level == 1.0 and stop['melt_level_entropy'] == pytest.approx(S_LIQ)


@pytest.mark.parametrize('stop', ['cmb_level', 'entropy', None])
@pytest.mark.parametrize(
    ('times', 'S_end', 'reached'),
    [
        ((10.0, 12.0), 3630.0, True),
        ((10.0, 12.0), 3630.019, True),  # 0.95e-3 of an interval of 20 J/kg/K
        ((10.0, 12.0), 3630.021, False),
        ((10.0, 12.0), 3629.979, False),
        ((10.0, 10.0), 3630.0, False),  # no advance
        ((10.0, 12.0), math.nan, False),
    ],
)
def test_the_end_state_decides_whether_a_call_ended_at_its_level(stop, times, S_end, reached):
    """Whatever stop is named, a call that advanced ended at its level when the lowest cell is
    within 1e-3 of an interval of it. A call named for the level that is not there raises and
    puts the solution of the call start back."""
    stub = _stub(32)
    sol = SimpleNamespace(t=np.array(times), y=np.array([[3700.0, S_end], [3600.0, 3500.0]]))
    fails = stop == 'cmb_level' and not reached
    message = 'melt level of the lowest cell'
    with pytest.raises(RuntimeError, match=message) if fails else nullcontext():
        ended = EntropySolver._ended_at_melt_level(stub, sol, 'call start', stop, 3630.0, 20.0)
        assert ended is reached
    assert stub._solution == ('call start' if fails else 'this call')


# The setting


@_BUILDERS
@given(value=st.just(0) | _LEVELS | _LEVELS.map(np.int64))
def test_0_and_2_to_200_levels_are_kept(build, value):
    """0 and every integer from 2 to 200, also as a NumPy integer, are accepted as given."""
    assert build(**_FLAGS, cmb_transition_levels=value).cmb_transition_levels == value
    assert build(**_FLAGS).cmb_transition_levels == 0


@_BUILDERS
@given(
    value=st.integers(max_value=-1)
    | st.just(1)
    | st.integers(min_value=CMB_TRANSITION_LEVELS_MAX + 1)
    | st.floats()
    | st.sampled_from([True, False, np.True_, None, '32', np.array([32])])
)
def test_any_other_number_of_levels_is_refused(build, value):
    """A negative number, 1, more than 200, a float (also 32.0), NaN, a TOML true or false, text,
    None and an array are refused by name."""
    with pytest.raises(ValueError, match='cmb_transition_levels'):
        build(**_FLAGS, cmb_transition_levels=value)


def test_the_bundled_config_leaves_the_levels_off():
    """cfg/abe_solid.toml does not name the field; the config loader gives the default 0."""
    with importlib.resources.as_file(
        importlib.resources.files('aragog').joinpath('cfg/abe_solid.toml')
    ) as path:
        assert 'cmb_transition_levels' not in path.read_text(encoding='utf-8')
        assert Parameters.from_file(path).energy.cmb_transition_levels == 0
