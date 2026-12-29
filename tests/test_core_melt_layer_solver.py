"""A falling-crystal core that melts its inner core and freezes it again, in the entropy solver.

The core of ``test_core_iron_snow_solver`` with 0.05 % sulfur: its inner core of 40 yr of cooling
starts to melt 28 K above the lowest temperature and is gone 5.6 K later. Internal heat, which
stands for a hot mantle, takes it there in 10 yr.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.conftest import needs_eos
from tests.test_core_iron_snow_solver import FALL, _end, _end_t0, _next_call, _solver
from tests.test_core_iron_snow_solver import eos as eos
from tests.test_core_iron_snow_solver import pytestmark as _marks

pytestmark = [pytest.mark.integration, pytest.mark.timeout(600), needs_eos, _marks[-1]]

YEAR = 365.25 * 86400.0
CORE = {**FALL, 'w_S': 5e-4}
MISS = 2e-4  # relative ledger miss of 1 call


def _frozen(eos):
    """The core after 40 yr of cooling: solver, held mass, melting and full-melting temperature."""
    s = _solver(eos, 40.0, core=CORE)
    s.solve()
    mark, path = s.core_snow.result, s.core_snow.path
    mass, t_melt, _ = path.held(mark.t_min)
    assert mark.t_core == mark.t_min and mark.inner_core == mass > 0.0
    return s, mass, t_melt, float(path.melt.t[-1])


def _heat(s, years, t_goal, solid):
    """Internal heat [W] that takes the core to ``t_goal`` [K] with ``solid`` [kg] in ``years``."""
    mark, budget = s.core_snow.result, s._core_module_budget
    need = float(budget.secular_capacity()) * (t_goal - mark.t_core)
    need += CORE['latent_heat'] * (mark.inner_core - solid)
    area = 4.0 * np.pi * float(budget.profiles.r_cmb) ** 2
    return need / (years * YEAR) + s.get_state().F_cmb * area


def _run(s, start, end, q=0.0):
    """Next call with the internal heat ``q`` [W]. Checks the heat the core took against the heat
    that flowed in and, above ``t_min``, against its temperature and solid; returns it."""
    s.parameters.boundary_conditions.core_module_params = {**CORE, 'q_radio': q}
    before = s.core_snow.result
    _next_call(s, start, end)
    s.solve()
    out, after = s.get_state(), s.core_snow.result
    inflow = q * (end - start) * YEAR - out.step_dE_F_cmb_J
    assert out.step_dE_core_J == pytest.approx(inflow, rel=MISS)
    secular = float(s._core_module_budget.secular_capacity()) * (after.t_core - _end_t0(s))
    if after.t_min == before.t_min:
        melted = CORE['latent_heat'] * (before.inner_core - after.inner_core)
        assert out.step_dE_core_J == pytest.approx(secular + melted, rel=1e-9)
    return out.step_dE_core_J


@pytest.mark.physics_invariant
def test_the_solver_melts_the_inner_core_and_freezes_it_again(eos):
    """Warming ends half melted, with a root where the melting starts; the next call melts the
    rest, and cooling brings the same inner core back at the same root. Every call books the
    heat that flowed in, ``C_sec dT`` and the latent heat of the change of the solid. A call
    that goes on below the lowest temperature then grows crystals on the old path."""
    s, mass, t_melt, t_full = _frozen(eos)
    t_min = s.core_snow.result.t_min
    half = 0.5 * (t_melt + t_full)
    _run(s, 40.0, 50.0, _heat(s, 10.0, half, s.core_snow.path.solid(half, t_min)))
    assert s.core_snow.roots == ['melt'] and 0.0 < s.core_snow.result.inner_core < 0.9 * mass
    _run(s, 50.0, 60.0, _heat(s, 10.0, t_full + 3.0, 0.0))
    assert s.core_snow.result.inner_core == 0.0 and s.core_snow.roots == []
    assert s.core_snow.result.t_min == t_min
    _run(s, 60.0, 70.0, _heat(s, 10.0, t_melt - 5.0, mass))
    assert s.core_snow.roots == ['melt']
    assert s.core_snow.result.inner_core == mass and s.core_snow.result.t_core > t_min
    _run(s, 70.0, 80.0, _heat(s, 10.0, t_min - 2.0, mass))
    assert s.core_snow.roots == ['cross']
    assert s.core_snow.result.t_min < t_min and s.core_snow.result.inner_core > mass


@pytest.mark.physics_invariant
def test_one_call_takes_a_molten_core_through_the_melting_curve_to_new_crystals(eos):
    """A call from above the full melting to below the lowest temperature does not stop: it
    passes the root of the melting curve and the root of the lowest temperature."""
    s, mass, _, t_full = _frozen(eos)
    t_min = s.core_snow.result.t_min
    _run(s, 40.0, 50.0, _heat(s, 10.0, t_full + 2.0, 0.0))
    assert s.core_snow.result.inner_core == 0.0
    _run(s, 50.0, 60.0, _heat(s, 10.0, t_min - 2.0, mass))
    assert s.core_snow.roots == ['melt', 'cross']
    assert s.core_snow.result.inner_core > mass


@pytest.mark.physics_invariant
def test_two_calls_that_meet_half_melted_end_where_one_call_ends(eos):
    """2 calls of 10 yr at 1 internal heat, which meet on the melting curve, end within the call
    tolerance of 1 call of 20 yr, in temperature and heat."""
    ends = []
    for times in ([40.0, 60.0], [40.0, 50.0, 60.0]):
        s, mass, t_melt, t_full = _frozen(eos)
        q = _heat(s, 10.0, 0.5 * (t_melt + t_full), 0.4 * mass)
        heat, solids = 0.0, []
        for a, b in zip(times, times[1:]):
            heat += _run(s, a, b, q)
            solids.append(s.core_snow.result.inner_core)
        ends.append((s.core_snow.result.t_core, heat))
    assert 0.0 < solids[0] < mass and solids[1] == 0.0  # they meet on the melting curve
    (t1, h1), (t2, h2) = ends
    assert t2 == pytest.approx(t1, abs=1e-3)
    assert h2 == pytest.approx(h1, rel=1e-4)


@pytest.mark.physics_invariant
def test_a_resumed_half_melted_core_goes_on_bit_for_bit(eos):
    """A new solver that takes the saved shell state, core temperature, entropy and boundary
    gradient of a half melted core ends the next call bit for bit where the first solver does."""
    from aragog.solver.entropy_solver import EntropySolver

    s, mass, t_melt, t_full = _frozen(eos)
    half = 0.5 * (t_melt + t_full)
    _run(s, 40.0, 50.0, _heat(s, 10.0, half, 0.4 * mass))
    saved, y = json.loads(json.dumps(s.core_snow.save())), _end(s)
    _run(s, 50.0, 55.0)
    new = EntropySolver(s.parameters, entropy_eos=eos)
    new.initialize()
    new.core_snow.restore(saved)
    new.set_initial_dSdr_cmb(float(y[new._n_stag]))
    new.set_initial_core_temperature(float(y[new._n_stag + 1]))
    new.set_initial_entropy(y[: new._n_stag])
    assert 0.0 < new.core_snow.entry.inner_core < mass
    new.solve()
    np.testing.assert_array_equal(_end(new), _end(s))
    assert new.core_snow.result == s.core_snow.result
