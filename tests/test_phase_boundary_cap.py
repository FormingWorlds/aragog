"""Tests for ``energy.phase_boundary_cap``: the fixed 1 yr step and the rate-based step near a phase boundary."""

from __future__ import annotations

import dataclasses
import json
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from scipy.optimize import OptimizeResult

import aragog.solver.entropy_solver as es
from aragog.config import EnergyConfig
from aragog.parser import _EnergyParameters
from aragog.solver.entropy_solver import (
    _ZERO_ENERGY_INTEGRALS,
    EntropySolver,
    _PhaseBoundarySegmentRoot,
    _rate_phase_boundary_max_step,
)
from tests.conftest import assert_legend_clear, entropy_eos_copy, opaque_legend

from .test_phi_step_cap_armed_smoke import _build_mushy_parameters, _pick_mushy_S, needs_eos

needs_cvode = pytest.mark.skipif(
    not es._CVODE_AVAILABLE, reason='sundials4py CVODE not installed'
)
S_SOL, S_LIQ, DELTA = 1000.0, 1300.0, 10.0
WIDE = (0.0, 1e9)
# Step ends of the long-steps case, written by run_subsolidus_heating_cases.py --step-ends
LONG_STEPS_DATA = (
    Path(__file__).parent / 'validation' / 'data' / 'rate_cap_subsolidus_long_steps.json'
)
# Long enough for the mushy fixture to reach a progress root after the start segment.
_SEGMENT_SPAN_YR = 400.0


def _cap(S, dSdt, mass=None, **kw):
    n = len(S)
    kw.setdefault('rate_floor', False)
    return _rate_phase_boundary_max_step(
        np.asarray(S, float),
        np.asarray(dSdt, float),
        np.full(n, S_LIQ),
        np.full(n, S_SOL),
        np.ones(n) if mass is None else np.asarray(mass, float),
        DELTA,
        **kw,
    )


@pytest.mark.unit
def test_rate_cap_uses_next_boundary_in_the_direction_of_motion():
    """Cooling above the liquidus aims at the liquidus, inside the band at the solidus, heating at the liquidus."""
    assert _cap([1350.0], [-10.0], fraction=1.0, bounds=WIDE) == pytest.approx(5.0)
    assert _cap([1200.0], [-1.0], fraction=1.0, bounds=WIDE) == pytest.approx(200.0)
    assert _cap([1100.0], [2.0], fraction=1.0, bounds=WIDE) == pytest.approx(100.0)
    assert _cap([950.0], [0.5], fraction=1.0, bounds=WIDE) == pytest.approx(100.0)
    assert _cap([1350.0, 1200.0], [-10.0, -1.0], fraction=1.0, bounds=WIDE) == pytest.approx(
        5.0
    )


@pytest.mark.unit
def test_rate_cap_counts_far_cells_and_ignores_cells_without_a_boundary_ahead():
    """A far fast cell sets the cap; below the solidus cooling, above the liquidus heating, or dS/dt = 0 do not."""
    assert _cap([1510.0], [-50.0], fraction=1.0, bounds=WIDE) == pytest.approx(4.2)
    assert _cap([950.0, 1350.0, 1200.0], [-5.0, 5.0, 0.0]) == 100.0


@pytest.mark.unit
def test_rate_cap_stiff_zone_sets_the_lower_bound_in_any_direction():
    """Fast motion within delta of a boundary hits the lower bound in either direction."""
    assert _cap([1305.0], [5.0]) == 1.0
    assert _cap([995.0], [-5.0]) == 1.0
    assert _cap([1315.0], [5.0]) == 100.0


@pytest.mark.unit
def test_rate_cap_stiff_zone_scales_with_rate_for_slow_cells():
    """Inside the stiff zone a slow cell uses d_near / r_used and is not clamped to 1 yr."""
    assert _cap([1305.0], [0.01], fraction=0.1, bounds=(1.0, 100.0)) == pytest.approx(50.0)
    assert _cap([995.0], [-0.01], fraction=0.1, bounds=(1.0, 100.0)) == pytest.approx(50.0)


@pytest.mark.unit
def test_rate_cap_floor_uses_the_mass_weighted_rate_and_the_nearer_boundary():
    """A cell slower than the mass-weighted mean |dS/dt| uses that rate toward its nearer boundary."""
    S, dSdt, mass = [1200.0, 3000.0], [1e-8, -100.0], [9.0, 1.0]
    floor = (9.0 * 1e-8 + 100.0) / 10.0
    kw = dict(fraction=1.0, bounds=WIDE)
    assert _cap(S, dSdt, mass, rate_floor=True, **kw) == pytest.approx(100.0 / floor)
    assert _cap(S, dSdt, mass, **kw) == pytest.approx(17.0)
    assert _cap(S, dSdt, [9.0, 1.0], rate_floor=True, **kw) == _cap(
        S + [1200.0], dSdt + [1e-8], [9.0, 1.0, 0.0], rate_floor=True, **kw
    )


@pytest.mark.unit
def test_rate_cap_floor_skips_a_slow_cooling_cell_below_the_solidus():
    """A slow sub-solidus cell next to a mushy cell has no boundary ahead and sets no time."""
    S, dSdt = [980.0, 1200.0], [-1e-4, -1.0]
    assert _cap(S, dSdt, rate_floor=True, fraction=1.0, bounds=WIDE) == pytest.approx(200.0)


_cells = st.lists(
    st.tuples(
        st.floats(500.0, 1600.0),  # S around S_SOL = 1000 and S_LIQ = 1300
        st.floats(-10.0, 10.0),  # dS/dt
        st.floats(0.1, 10.0),  # mass
    ),
    min_size=1,
    max_size=4,
)


@pytest.mark.unit
@settings(max_examples=300, deadline=None)
@given(cells=_cells)
@example(cells=[(995.0, 1e-3, 1.0), (950.0, -1e-3, 1.0)])
def test_rate_cap_property_bounds_and_subsolidus_relaxation(cells):
    """max_step lies in [1, 100] yr with a cell above the solidus.

    With every cell at or below S_sol the step is 0.1 min t_c, clipped below at 1 yr only.
    Here t_c is max(S_sol - S, delta / 2) / max(|dS/dt|, floor) inside delta of the solidus,
    (S_sol - S) / max(|dS/dt|, floor) for a cell outside it that does not cool, and none for one
    that cools; the floor is the mass-weighted mean |dS/dt|.
    """
    S, dSdt, mass = (np.array(c, dtype=float) for c in zip(*cells))
    h = _cap(S, dSdt, mass, rate_floor=True, bounds=(1.0, 100.0))
    assert h >= 1.0
    if np.any(S > S_SOL):
        assert h <= 100.0
    if np.all(S <= S_SOL):
        dist = S_SOL - S
        speed = np.maximum(np.abs(dSdt), np.sum(mass * np.abs(dSdt)) / np.sum(mass))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            t_in = np.maximum(dist, 0.5 * DELTA) / speed
            t_out = np.where(dSdt < 0.0, np.nan, dist / speed)
        t_c = np.where(dist < DELTA, t_in, t_out)
        t_c = t_c[np.isfinite(t_c)]
        assert h == pytest.approx(max(0.1 * t_c.min(), 1.0) if t_c.size else np.inf, rel=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('rate', [5e-324, 1e-310, 0.0])
def test_rate_times_of_a_vanishing_rate_are_inf_without_a_warning(rate):
    """A subnormal or zero rate under a finite distance gives an infinite time and no warning.

    The subnormal rates overflow the division; the zero rate is the control that divides by 0.
    """
    S, S_sol, S_liq, mass = [950.0, 990.0], [1000.0] * 2, [1300.0] * 2, [1.0, 1.0]
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        t = es._rate_phase_boundary_times(
            *(np.array(a) for a in (S, [rate, rate], S_liq, S_sol, mass)), DELTA
        )
    assert np.all(np.isposinf(t))
    finite = es._rate_phase_boundary_times(
        *(np.array(a) for a in (S, [1.0, 1.0], S_liq, S_sol, mass)), DELTA
    )
    np.testing.assert_allclose(finite, [50.0, 10.0], rtol=1e-12)


@pytest.mark.unit
@pytest.mark.parametrize('broken', [np.nan, np.inf])
def test_rate_times_need_a_finite_mass_and_add_no_warning(broken):
    """A mass that is not finite gives no rate floor and so no times; NumPy adds no warning."""
    args = [np.array(a) for a in ([950.0, 990.0], [-1.0, 0.0], [1300.0] * 2, [1000.0] * 2)]
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter('always')
        got = es._rate_phase_boundary_times(*args, np.full(2, broken), DELTA)
    assert got is None and not raised
    assert es._rate_phase_boundary_times(*args, np.ones(2), DELTA) is not None


@pytest.mark.unit
def test_rate_cap_applies_fraction_and_clip():
    assert _cap([1200.0], [-1.0]) == pytest.approx(20.0)
    assert _cap([1350.0], [-10.0]) == 1.0
    assert _cap([1200.0], [-1e-3]) == 100.0


@pytest.mark.unit
def test_rate_cap_stiff_zone_boundary_landing_scales_with_rate_instead_of_floor():
    """Cells sitting at dist ~ 0 inside the stiff zone scale inversely with rate instead of pinning to 1.0 yr."""
    assert _cap(
        [1000.0 + 2.4e-11], [-0.01], fraction=0.1, bounds=(1.0, 100.0)
    ) == pytest.approx(50.0)
    assert _cap(
        [1300.0 - 2.4e-11], [-2.0e-5], fraction=0.1, bounds=(1.0, 100.0)
    ) == pytest.approx(100.0)
    assert _cap([1000.0 + 2.4e-11], [-5.0], fraction=0.1, bounds=(1.0, 100.0)) == 1.0


@pytest.mark.unit
def test_rate_cap_relaxes_upper_bound_when_all_cells_are_subsolidus():
    """When all cells are sub-solidus, the 100 yr ceiling relaxes to infinity."""
    assert np.isinf(
        _cap(
            [950.0, 980.0],
            [-0.01, -0.001],
            mass=[1.0, 1.0],
            rate_floor=True,
            bounds=(1.0, 100.0),
        )
    )
    assert _cap([995.0], [-1e-3], fraction=0.1, bounds=(1.0, 100.0)) == pytest.approx(500.0)
    assert _cap(
        [950.0, 1000.0], [-1e-4, -1e-4], fraction=0.1, bounds=(1.0, 100.0)
    ) == pytest.approx(5000.0)
    assert _cap([950.0, 1200.0], [-0.01, -1e-4], bounds=(1.0, 100.0)) == 100.0


@pytest.mark.unit
def test_rate_cap_relaxes_upper_bound_for_a_heating_subsolidus_cell_in_the_stiff_zone():
    """A sub-solidus cell heating within delta of the solidus sets fraction * t_c, no 100 yr
    ceiling."""
    # Without the rate floor (the _cap default), which isolates the clip; the 250 yr line uses
    # the floor, as the solver does.
    kw = dict(fraction=0.1, bounds=(1.0, 100.0))
    assert _cap([S_SOL - 1e-10, 950.0], [1e-4, -1e-2], **kw) == pytest.approx(5.0e3)
    assert _cap([950.0, 900.0], [1e-4, -1e-2], **kw) == pytest.approx(5.0e4)
    assert _cap([S_SOL - 1e-10, 950.0], [-1e-4, -1e-2], **kw) == pytest.approx(5.0e3)
    assert _cap([S_SOL - 0.7 * DELTA, 950.0], [1e-4, -1e-2], **kw) == pytest.approx(7.0e3)
    # A cell at the solidus counts as sub-solidus; the rate floor 2e-3 sets 250 yr (500 yr
    # without it).
    assert _cap([S_SOL, 950.0], [1e-4, -1e-2], **kw) == pytest.approx(5.0e3)
    assert _cap(
        [S_SOL - 2.0, 950.0], [1e-3, -3e-3], mass=[1.0, 1.0], rate_floor=True, **kw
    ) == pytest.approx(250.0)
    # dS/dt = 0 sets no time; a cell at exactly delta uses the distance ahead.
    assert _cap([S_SOL - 1.0, 950.0], [0.0, -1e-2], **kw) == np.inf
    assert _cap([S_SOL - DELTA, 950.0], [1e-4, -1e-2], **kw) == pytest.approx(1.0e4)


@pytest.mark.unit
def test_rate_cap_keeps_upper_bound_while_a_cell_is_mushy():
    """A mushy cell keeps the 100 yr ceiling, also a slow cell heating within delta of the
    liquidus."""
    kw = dict(fraction=0.1, bounds=(1.0, 100.0))
    assert _cap([1100.0, 950.0], [1e-6, -1e-2], **kw) == 100.0
    assert _cap([1295.0, 950.0], [1e-6, -1e-2], **kw) == 100.0
    assert _cap([S_SOL + 1e-10, 950.0], [1e-4, -1e-2], **kw) == 100.0


def _roots(S0, inside, cap=None):
    """Segment root on two cells (plus the CMB copy of cell 0), unit state scale."""
    return _PhaseBoundarySegmentRoot(
        np.full(3, S_LIQ),
        np.full(3, S_SOL),
        np.asarray(S0, float),
        DELTA,
        inside,
        np.ones(2),
        2,
        cap=cap,
    )


@pytest.mark.unit
def test_segment_root_is_anchored_at_the_segment_start_and_fires_on_progress():
    """At the anchor every component is positive; moving half the start distance fires 'progress'."""
    r = _roots([1200.0, 1500.0], inside=False)
    assert r.names == ['stiff', 'progress'] and r.n_roots == 2
    assert np.all(r.components(0.0, [1200.0, 1500.0]) > 0.0)
    moved = [1200.0 - 50.0, 1500.0]
    assert r.components(0.0, moved)[1] == pytest.approx(0.0)
    assert r.fired(0.0, moved) == 'progress'


@pytest.mark.unit
def test_segment_root_stiff_zone_entry_and_exit_with_hysteresis():
    """Outside, entry at delta fires 'stiff'; inside, exit sits at 2 delta and the other cells keep entry and progress."""
    out = _roots([1350.0, 1500.0], inside=False)
    assert out.components(0.0, [1310.0, 1500.0])[0] == pytest.approx(0.0)
    assert out.fired(0.0, [1310.0, 1500.0]) == 'stiff'
    ins = _roots([1305.0, 1500.0], inside=True)
    assert ins.names == ['stiff', 'entry', 'progress']
    assert ins.components(0.0, [1305.0, 1500.0])[0] == pytest.approx(-15.0)
    assert ins.components(0.0, [1320.0, 1500.0])[0] == pytest.approx(0.0)
    assert ins.components(0.0, [1305.0, 1400.0])[2] == pytest.approx(0.0)
    assert ins.fired(0.0, [1305.0, 1400.0]) == 'progress'
    assert ins.components(0.0, [1305.0, 1310.0])[1] == pytest.approx(0.0)
    assert ins.fired(0.0, [1305.0, 1310.0]) == 'entry'


@pytest.mark.unit
def test_segment_root_solidus_component_arms_only_for_a_subsolidus_start():
    """A start with every entry at or below S_sol arms 'solidus' = min(S_sol + 1e-6 delta - S);
    it fires just past S_sol."""
    eps = 1e-6 * DELTA
    sub = _roots([999.0, 900.0], inside=True)
    assert sub.names == ['stiff', 'entry', 'progress', 'solidus']
    assert sub.components(0.0, [999.0, 900.0])[3] == pytest.approx(1.0 + eps, rel=1e-12)
    assert sub.components(0.0, [999.0, 999.5])[3] == pytest.approx(0.5 + eps, rel=1e-12)
    assert sub.components(0.0, [1000.0, 900.0])[3] == pytest.approx(eps, rel=1e-9)
    assert sub.components(0.0, [1000.0 + eps, 900.0])[3] == pytest.approx(0.0, abs=1e-12)
    assert sub.components(0.0, [1000.0 + eps, 900.0])[2] == pytest.approx(4.0 - eps)
    assert sub.fired(0.0, [1000.0 + eps, 900.0]) == 'solidus'
    assert 'solidus' in _roots([S_SOL, 900.0], inside=None).names
    assert 'solidus' not in _roots([1000.5, 900.0], inside=None).names
    assert 'solidus' not in _roots([1200.0, 1500.0], inside=False).names


class _FakeCap:
    cap, cap_T, cap_S, phi0, evals, binding_cap = 0.05, 0.0, 0.0, 0.3, 7, 'phi'
    cap_surface = floor_margin = melt_level_scale = 0.0

    def __init__(self, g):
        self.g = g

    def evaluate(self, t, y, g, userdata=None):
        g[0] = self.g
        return 0


@pytest.mark.unit
def test_segment_root_scales_the_cap_by_the_cap_that_binds():
    """A phi cap 0.015 short of firing is not taken for the stiff root at 0.01 when a 20 K cap is also armed."""

    class _TwoCaps(_FakeCap):
        cap_T = 20.0

    r = _roots([1350.0, 1500.0], inside=False, cap=_TwoCaps(0.015))
    at_stiff = [1310.01, 1500.0]
    assert r.components(0.0, at_stiff)[1] == pytest.approx(0.01)
    assert r.fired(0.0, at_stiff) == 'stiff'
    assert (
        _roots([1350.0, 1500.0], inside=False, cap=_TwoCaps(1e-6)).fired(0.0, at_stiff) == 'cap'
    )


@pytest.mark.unit
def test_segment_root_scales_a_floor_root_by_the_margin_or_the_largest_cap():
    """A floor root 60 J/kg/K short of firing, with a 300 K cap also armed, is scaled by the
    100 J/kg/K margin, so the stiff root at 0.3 delta comes first; a floor-only cap without a
    binding name falls back to the margin, so a floor 20 short of firing comes first."""

    class _FloorAndT(_FakeCap):
        cap, cap_T, floor_margin, binding_cap = 0.0, 300.0, 100.0, 'eos_floor'

    class _FloorOnly(_FakeCap):
        cap, floor_margin, binding_cap = 0.0, 100.0, None

    at = [1313.0, 1500.0]
    assert _roots(at, inside=False, cap=_FloorAndT(60.0)).fired(0.0, at) == 'stiff'
    assert _roots(at, inside=False, cap=_FloorOnly(20.0)).fired(0.0, at) == 'cap'


@pytest.mark.unit
def test_segment_root_scales_a_surface_root_by_the_surface_cap():
    """A surface root 60 K short of its 300 K cap is at 0.2 of the cap, so it comes before the stiff
    root at 0.3 delta and after the one at 0.1 delta, also when a cap of another unit is armed."""

    class _SurfaceAndPhi(_FakeCap):
        cap, cap_surface, binding_cap = 0.05, 300.0, 'surface'

    for at, first in (([1313.0, 1500.0], 'cap'), ([1311.0, 1500.0], 'stiff')):
        assert _roots(at, inside=False, cap=_SurfaceAndPhi(60.0)).fired(0.0, at) == first


@pytest.mark.unit
def test_segment_root_puts_the_step_cap_first_and_forwards_its_attributes():
    """The step cap is component 0, names 'cap' when it is at zero, and its attributes reach _solve_cvode."""
    r = _roots([1200.0, 1500.0], inside=False, cap=_FakeCap(0.0))
    assert r.names == ['cap', 'stiff', 'progress'] and r.n_roots == 3
    assert r.fired(0.0, [1200.0, 1500.0]) == 'cap'
    assert (r.evals, r.binding_cap, r.phi0) == (7, 'phi', 0.3)
    bare = _roots([1200.0, 1500.0], inside=False)
    assert bare.phi0 == 0.0
    with pytest.raises(AttributeError):
        bare.not_an_attribute


@pytest.mark.unit
@settings(max_examples=80)
@given(st.one_of(st.floats(), st.integers(), st.booleans(), st.text(), st.none()))
@example(100)
@example(10000)
@example(1234.5)
@example(99.999)
@example(10000.001)
@example('1000')
@example(float('nan'))
@example(float('inf'))
def test_phase_boundary_max_step_yr_range(value):
    """Both energy configs require a number in the closed interval [100, 10000] yr."""
    for build in (EnergyConfig, _EnergyParameters):
        flags = (True, True, False, False, False, False)
        assert build(*flags).phase_boundary_max_step_yr == pytest.approx(100)
        if isinstance(value, (int, float)) and 100 <= value <= 10000:
            energy = build(*flags, phase_boundary_max_step_yr=value)
            assert energy.phase_boundary_max_step_yr == value
        else:
            with pytest.raises(ValueError, match='phase_boundary_max_step_yr'):
                build(*flags, phase_boundary_max_step_yr=value)


@pytest.mark.unit
def test_parser_rejects_unknown_phase_boundary_cap():
    kw = dict(
        conduction=True,
        convection=True,
        gravitational_separation=False,
        mixing=False,
        radionuclides=False,
        tidal=False,
    )
    assert _EnergyParameters(**kw).phase_boundary_cap is None
    with pytest.raises(ValueError, match='phase_boundary_cap'):
        _EnergyParameters(**kw, phase_boundary_cap='adaptive')
    assert EnergyConfig(**kw).phase_boundary_cap is None
    assert EnergyConfig(**kw, phase_boundary_cap='fixed').phase_boundary_cap == 'fixed'
    with pytest.raises(ValueError, match='phase_boundary_cap'):
        EnergyConfig(**kw, phase_boundary_cap='adaptive')


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_unset_phase_boundary_cap_runs_rate_segments(shared_eos):
    """With the key unset the solver runs the rate segments, like an explicit 'rate'."""
    unset = _solver(shared_eos, None, end_time=_SEGMENT_SPAN_YR)
    rate = _solver(shared_eos, 'rate', end_time=_SEGMENT_SPAN_YR)
    unset.solve()
    rate.solve()
    assert len(unset._solution.segments) >= 2
    np.testing.assert_array_equal(unset._solution.y, rate._solution.y)


def _solver(
    eos,
    mode,
    core_bc='quasi_steady',
    n_nodes=12,
    end_time=2.0,
    S=None,
    tol=None,
    outer_bc=None,
    outer_value=None,
    max_steps=None,
    width=None,
    **energy,
):
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=n_nodes, end_time=end_time)
    p.energy = dataclasses.replace(
        p.energy, phase_boundary_cap=mode, phi_step_cap=None, **energy
    )
    p.boundary_conditions.core_bc = core_bc
    if outer_bc is not None:
        p.boundary_conditions.outer_boundary_condition = outer_bc
    if outer_value is not None:
        p.boundary_conditions.outer_boundary_value = outer_value
    if tol is not None:
        p.solver.rtol = p.solver.atol = tol
    if max_steps is not None:
        p.solver.max_steps = max_steps
    # Set past the validator, so 0 (stiff zone at its 10 J/kg/K floor) works.
    if width is not None:
        p.phase_mixed.matprop_smooth_width = width
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(_pick_mushy_S(eos) if S is None else np.full(s._n_stag, S))
    return s


def _fake_rate(monkeypatch, s, rate):
    """Drive ``s`` with ``rate(t, y)``; its energy integrals are zero, as the fake has no physics."""
    monkeypatch.setattr(s, '_dSdt_single', rate)
    monkeypatch.setattr(
        s, '_compute_step_energy_integrals', lambda quad=None: dict(_ZERO_ENERGY_INTEGRALS)
    )


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_phase_boundary_max_step_yr_rejects_an_invalid_change(shared_eos):
    """A limit outside the valid range must stop a call even after initialisation."""
    solver = _solver(shared_eos, 'rate')
    solver.parameters.energy.phase_boundary_max_step_yr = 5.0
    with pytest.raises(ValueError, match='phase_boundary_max_step_yr'):
        solver.solve()


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_phase_boundary_max_step_yr_allows_a_rise_past_100(shared_eos, monkeypatch):
    """The rate estimate between events must permit a step longer than 100 yr."""
    solver = _solver(
        shared_eos, 'rate', width=0.0, end_time=8e4, phase_boundary_max_step_yr=1000
    )
    solidus = np.ravel(shared_eos.solidus_entropy(solver._P_stag_flat))
    solver.set_initial_entropy(solidus + 3.0)

    def cooling(t, y):
        """A pulse decays in 1 yr, then the entropy falls by 1e-8 J/kg/K per year."""
        return np.full_like(y, -0.00625 * np.exp(-float(np.ravel(t)[0])) - 1e-8)

    _fake_rate(monkeypatch, solver, cooling)
    solver.solve()
    limits = solver._solution.segments
    assert limits[0][2] == pytest.approx(80, rel=1e-5)
    assert any(reason == 'rate' and 100 < step <= 1000 for _, reason, step in limits)


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('years', [100, 1000, 1234.5, 10000])
def test_phase_boundary_max_step_yr_clips_a_slow_mushy_start(shared_eos, monkeypatch, years):
    """A slow mushy column reaches the requested upper bound on the first segment."""
    solver = _solver(shared_eos, 'rate', phase_boundary_max_step_yr=years)
    _fake_rate(monkeypatch, solver, lambda t, y: np.full_like(y, -1e-8))
    solver.solve()
    assert solver._solution.segments[0][1] == 'start'
    assert solver._solution.segments[0][2] == pytest.approx(years)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_fixed_and_gradient_keep_one_year_without_segments(shared_eos, monkeypatch):
    """'fixed' and the gradient core pass max_step 1 yr to one CVODE solve and never segment."""
    for mode, core_bc in (('fixed', 'quasi_steady'), ('rate', 'gradient')):
        s = _solver(shared_eos, mode, core_bc)
        seen, real = [], s._solve_cvode
        monkeypatch.setattr(
            s, '_solve_cvode', lambda **kw: seen.append(kw['max_step']) or real(**kw)
        )
        monkeypatch.setattr(s, '_solve_cvode_segments', None)
        s.solve()
        assert len(seen) == 1 and seen[0] * s._build_nondim_scales().t_ref == pytest.approx(1.0)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_joins_segments_into_one_call_trajectory(shared_eos):
    """Segments cover the call with every output point; each segment start is a point; time increases."""
    s = _solver(shared_eos, 'rate', end_time=_SEGMENT_SPAN_YR)
    s.solve()
    sol = s._solution
    starts = np.array([seg[0] for seg in sol.segments])
    assert len(starts) >= 2 and sol.t[0] == 0.0 and sol.t[-1] == pytest.approx(_SEGMENT_SPAN_YR)
    assert np.all(np.diff(sol.t) > 0.0) and sol.y.shape[1] == sol.t.size
    assert all(np.any(np.isclose(sol.t, t0, rtol=1e-12, atol=1e-9)) for t0 in starts)
    assert sol.t.size >= s._cvode_output_points + len(starts) - 1


def _isentropic_end(eos, mode, tol, core_bc='quasi_steady', end_time=200.0, width=0.0):
    s = _solver(
        eos, mode, core_bc, n_nodes=24, end_time=end_time, S=8182.3, tol=tol, width=width
    )
    s.solve()
    S = s._solution.y[: s._n_stag, -1]
    return s, np.asarray(eos.temperature(s._P_stag_flat, S)).ravel()


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('end_time', [200.0, 1000.0])
def test_rate_mode_from_an_isentropic_start_matches_a_tight_fixed_run(shared_eos, end_time):
    """Uniform start with most cells in or near the band: rate at tol 1e-8 within 0.01 K of
    fixed at 1e-9 over 200 and 1000 yr, a stiff-zone segment, no empty segment."""
    _, T_ref = _isentropic_end(shared_eos, 'fixed', 1e-9, end_time=end_time)
    s, T = _isentropic_end(shared_eos, 'rate', 1e-8, end_time=end_time)
    assert np.abs(T - T_ref).max() <= 0.01
    starts = [seg[0] for seg in s._solution.segments]
    assert 'stiff' in [seg[1] for seg in s._solution.segments]
    assert np.all(np.diff(starts) > 1e-6)


@needs_eos
@needs_cvode
@pytest.mark.smoke
@pytest.mark.timeout(180, method='signal')
def test_rate_mode_at_the_default_width_matches_a_tight_fixed_run(shared_eos, monkeypatch):
    """At the default width every segment uses a stiff zone wider than the 200 J/kg/K margin
    (252 J/kg/K), and rate at tol 1e-8 stays within 0.01 K of fixed at 1e-9 over 200 yr from
    the isentropic start."""
    deltas, real = [], es._PhaseBoundarySegmentRoot.__init__
    monkeypatch.setattr(
        es._PhaseBoundarySegmentRoot,
        '__init__',
        lambda self, *a, **k: real(self, *a, **k) or deltas.append(self.delta),
    )
    _, T_ref = _isentropic_end(shared_eos, 'fixed', 1e-9, width=None)
    s, T = _isentropic_end(shared_eos, 'rate', 1e-8, width=None)
    margin = s.parameters.energy.phase_boundary_entropy_margin
    assert deltas and min(deltas) > margin
    assert np.abs(T - T_ref).max() <= 0.01 and len(s._solution.segments) >= 1


def _heated_subsolidus(eos, mode, tol, isothermal=False, gap=2.0, flux=520.0, eps=0.0):
    """A 12-node column whose top cell starts ``gap`` J/kg/K below its solidus.

    Default: the other cells 300 J/kg/K below theirs, ``flux`` W/m2 into the top, 10 kyr.
    ``isothermal``: every cell at the top cell's start temperature, 1e-8 W/kg internal heating
    and an insulated top, 15 kyr. Returns the solver, output times, entropy, solidus and
    temperature. ``eps`` scales the start entropy by 1 + eps (a round-off start).
    """
    energy = dict(tidal=True, tidal_array=np.array([1e-8])) if isothermal else {}
    s = _solver(
        eos,
        mode,
        n_nodes=12,
        end_time=1.5e4 if isothermal else 1.0e4,
        tol=tol,
        outer_bc=4,
        outer_value=0.0 if isothermal else -flux,
        max_steps=10_000_000,
        convective_threshold=0.0,
        **energy,
    )
    P = np.ravel(s._P_stag_flat)
    S_sol = np.asarray(eos.solidus_entropy(P)).ravel()
    if isothermal:
        T0 = float(np.ravel(eos.temperature(P[-1:], S_sol[-1:] - gap))[0])
        S0 = np.array([float(np.ravel(eos.entropy_at_temperature(p, T0))[0]) for p in P])
    else:
        S0 = S_sol - 300.0
    S0[-1] = S_sol[-1] - gap
    s.set_initial_entropy(S0 * (1.0 + eps))
    if mode == 'fixed':
        s._atol_sf = tol / 1.0e-7  # physical atol = tol, not the floor 1e-8 times 10
    s.solve()
    S = np.asarray(s._solution.y)[: s._n_stag]
    T = np.asarray(eos.temperature(P[:, None] * np.ones_like(S), S))
    return s, np.asarray(s._solution.t), S, S_sol, T


def _max_dT_at_shared_outputs(ref, run):
    """Largest |T - T_ref| [K] over the output times of ``run`` that ``ref`` also has."""
    (t_ref, T_ref), (t, T) = ref, run
    pairs = [(i, int(np.argmin(np.abs(t_ref - x)))) for i, x in enumerate(t)]
    pairs = [(i, j) for i, j in pairs if abs(t_ref[j] - t[i]) <= 1e-9 * max(1.0, t[i])]
    assert len(pairs) >= 10
    return max(float(np.abs(T[:, i] - T_ref[:, j]).max()) for i, j in pairs)


def _step_ends(s):
    """Ends [yr] of the accepted CVODE steps: the energy trace with the output times taken out."""
    t_ref = s._build_nondim_scales().t_ref
    grid = np.asarray(s._output_grid(0.0, s._solution.t[-1] / t_ref)) * t_ref
    nodes = np.asarray(s._solution.energy_trace[0])
    return nodes[~np.isclose(nodes[:, None], grid[None, :], rtol=1e-12, atol=1e-9).any(axis=1)]


def _largest_step_before(s, t_lim):
    """Largest accepted CVODE step [yr] that ends at or before ``t_lim``."""
    ends = _step_ends(s)
    steps = np.diff(ends)
    return float(steps[ends[1:] <= t_lim + 1e-9].max())


@needs_eos
@needs_cvode
@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.timeout(720, method='signal')
def test_rate_mode_ends_a_subsolidus_segment_at_the_solidus(shared_eos, validation_plot):
    """A segment that starts sub-solidus has a step ceiling above 100 yr and ends where the
    heated top cell passes its solidus; the next segment starts mushy at 100 yr or less. Over
    the shared output times the run stays within 1.3e-4 K (the V3-R4 tolerance) of 'fixed' at
    1 yr, rtol = atol = 1e-10."""
    ref, t_ref, S_ref, _, T_ref = _heated_subsolidus(shared_eos, 'fixed', 1e-10)
    s, t, S, S_sol, T = _heated_subsolidus(shared_eos, 'rate', 1e-8)
    segs = s._solution.segments
    assert segs[0][2] > 100.0
    assert [g[1] for g in segs[1:2]] == ['solidus'] and segs[1][2] <= 100.0
    top = S[-1, int(np.argmin(np.abs(t - segs[1][0])))] - S_sol[-1]
    assert 0.0 <= top <= 1e-3
    assert _max_dT_at_shared_outputs((t_ref, T_ref), (t, T)) <= 1.3e-4

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.plot(t_ref, S_ref[-1] - S_sol[-1], '-', color='C0', lw=2.5, label="'fixed', 1 yr")
        ax.plot(t, S[-1] - S_sol[-1], '--', color='C1', label="'rate'")
        ax.plot(
            [g[0] for g in segs],
            [S[-1, int(np.argmin(np.abs(t - g[0])))] - S_sol[-1] for g in segs],
            'o',
            color='C3',
            label='segment start',
        )
        ax.axhline(0.0, color=plt.rcParams['text.color'], lw=0.8)
        ax.set_xscale('symlog', linthresh=100.0)
        ax.set_xlabel('time [yr]')
        ax.set_xlim(0.0, t[-1])
        ax.set_ylabel(r'top cell $S - S_\mathrm{sol}$ [J/kg/K]')
        opaque_legend(ax)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'rate_cap_subsolidus_solidus_root')


@needs_eos
@needs_cvode
@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.timeout(900, method='signal')
@pytest.mark.usefixtures('keep_energy_trace')
def test_rate_mode_takes_long_steps_while_a_cell_heats_to_the_solidus(
    shared_eos, validation_plot
):
    """With the whole column heated slowly from inside, CVODE takes steps above 1000 yr before
    the top cell reaches its solidus (the 100 yr ceiling of a heating cell would forbid them);
    the segment ends at the solidus root and the next one starts at 100 yr or less. Over the
    shared output times the run stays within 1.3e-4 K of 'fixed' at 1 yr, rtol = atol =
    1e-10."""
    ref, t_ref, S_ref, _, T_ref = _heated_subsolidus(
        shared_eos, 'fixed', 1e-10, isothermal=True
    )
    s, t, S, S_sol, T = _heated_subsolidus(shared_eos, 'rate', 1e-8, isothermal=True)
    segs = s._solution.segments
    assert segs[0][2] > 1000.0
    assert [g[1] for g in segs[1:2]] == ['solidus'] and segs[1][2] <= 100.0
    assert _largest_step_before(s, segs[1][0]) >= 1000.0
    assert _max_dT_at_shared_outputs((t_ref, T_ref), (t, T)) <= 1.3e-4

    def figure():
        import matplotlib.pyplot as plt

        steps = json.loads(LONG_STEPS_DATA.read_text())
        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.plot(t_ref, S_ref[-1] - S_sol[-1], '-', color='C0', lw=2.5, label="'fixed', 1 yr")
        ax.plot(t, S[-1] - S_sol[-1], '--', color='C1', label="'rate'")
        ax.plot(
            steps['step_end_yr'],
            steps['top_above_solidus'],
            '|',
            color='C3',
            ms=12,
            mew=1.6,
            label=f'CVODE step end, {steps["platform"]}',
        )
        ax.axhline(0.0, color=plt.rcParams['text.color'], lw=0.8)
        ax.set_xlabel('time [yr]')
        ax.set_xlim(0.0, t[-1])
        ax.set_ylabel(r'top cell $S - S_\mathrm{sol}$ [J/kg/K]')
        opaque_legend(ax)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'rate_cap_subsolidus_long_steps')


@needs_eos
@needs_cvode
@pytest.mark.smoke
@pytest.mark.timeout(180, method='signal')
def test_rate_mode_keeps_the_energy_balance_state(shared_eos):
    """With the extended energy_balance state, rate mode segments on the entropy block and keeps the CMB entry."""
    s_f, T_f = _isentropic_end(shared_eos, 'fixed', 1e-8, 'energy_balance')
    s_r, T_r = _isentropic_end(shared_eos, 'rate', 1e-8, 'energy_balance')
    assert s_r._solution.y.shape[0] == s_f._solution.y.shape[0] == s_r._n_stag + 1
    assert len(s_r._solution.segments) >= 2
    assert np.abs(T_r - T_f).max() <= 0.01
    assert s_r._solution.y[-1, -1] == pytest.approx(s_f._solution.y[-1, -1], rel=1e-4)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_cap_exception_fallback_returns_one_year(shared_eos, monkeypatch, caplog):
    """When dS/dt evaluation raises an exception during rate cap evaluation, fall back to 1 yr."""
    s = _solver(shared_eos, 'rate', end_time=10.0)

    calls = 0
    real_dSdt = s._dSdt_single

    def faulty_dSdt(t, y):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError('simulated dS/dt failure')
        return real_dSdt(t, y)

    monkeypatch.setattr(s, '_dSdt_single', faulty_dSdt)
    with caplog.at_level('WARNING'):
        s.solve()
    assert any('rate cap: dS/dt evaluation failed' in rec.message for rec in caplog.records)
    assert s._solution.segments[0][2] == pytest.approx(1.0)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_cap_segment_ceiling_falls_back_to_one_year(shared_eos, monkeypatch, caplog):
    """Reaching the segment count ceiling warns and falls back to 1 yr for the remaining call."""
    s = _solver(shared_eos, 'rate', end_time=_SEGMENT_SPAN_YR)
    orig_segments = s._solve_cvode_segments

    def capped_segments(**kw):
        return orig_segments(**{**kw, 'max_segments': 1})

    monkeypatch.setattr(s, '_solve_cvode_segments', capped_segments)
    with caplog.at_level('WARNING'):
        s.solve()
    assert any(
        'segments in one call; max_step 1 yr for the rest' in rec.message
        for rec in caplog.records
    )
    assert len(s._solution.segments) == 2
    assert s._solution.segments[-1][2] == pytest.approx(1.0)


@pytest.mark.unit
def test_rate_cap_slow_cell_moving_away_uses_nearer_boundary_when_floored():
    """A slow cell whose dS/dt moves away from boundary uses the nearer boundary when below floor."""
    res = _rate_phase_boundary_max_step(
        np.array([1350.0, 1500.0]),
        np.array([0.01, -10.0]),
        np.array([1300.0, 1300.0]),
        np.array([1000.0, 1000.0]),
        np.array([1.0, 1.0]),
        delta=10.0,
        rate_floor=True,
        bounds=(0.0, 100.0),
    )
    floor = (0.01 + 10.0) / 2.0
    expected = 0.1 * 50.0 / floor
    assert res == pytest.approx(expected)


@needs_eos
@pytest.mark.smoke
def test_rate_cap_scipy_fallback_runs_at_one_year(shared_eos, monkeypatch):
    """When scipy is used with rate cap, max_step stays at 1 yr."""
    p = _build_mushy_parameters(solver_method='bdf', n_nodes=12, end_time=2.0)
    p.energy = dataclasses.replace(p.energy, phase_boundary_cap='rate', phi_step_cap=None)
    s = EntropySolver(p, entropy_eos=shared_eos)
    s.initialize()
    s.set_initial_entropy(_pick_mushy_S(shared_eos))
    seen, real = [], es.solve_ivp
    monkeypatch.setattr(
        es, 'solve_ivp', lambda *a, **k: seen.append(k['max_step']) or real(*a, **k)
    )
    s.solve()
    assert seen[0] * s._build_nondim_scales().t_ref == pytest.approx(1.0)


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.usefixtures('keep_energy_trace')
def test_rate_mode_segments_reanchor_state_at_each_segment_start(shared_eos, monkeypatch):
    """Each CVODE segment must re-anchor its root function to the segment start state."""
    s = _solver(shared_eos, 'rate', end_time=_SEGMENT_SPAN_YR)
    anchored_roots = []

    orig_solve_segments = s._solve_cvode_segments

    def wrapped_solve_segments(*args, **kw):
        real_roots = kw['roots_at']

        def tracking_roots(y_nd, inside):
            r = real_roots(y_nd, inside)
            anchored_roots.append(r.S0.copy())
            return r

        kw['roots_at'] = tracking_roots
        return orig_solve_segments(*args, **kw)

    monkeypatch.setattr(s, '_solve_cvode_segments', wrapped_solve_segments)
    s.solve()

    assert len(anchored_roots) >= 2, 'Expected multiple segments in the run'
    assert not np.allclose(anchored_roots[0], anchored_roots[1]), (
        'Segment 1 root function was not re-anchored to the segment state!'
    )
    # The joined energy trace spans the whole call at internal-step resolution.
    t_tr, _ = s._solution.energy_trace
    assert t_tr[0] == s._solution.t[0] and t_tr[-1] == s._solution.t[-1]
    assert np.all(np.diff(t_tr) > 0.0) and t_tr.size > s._solution.t.size


@needs_eos
@pytest.mark.smoke
def test_rate_mode_zero_span_call_returns_the_start_state(shared_eos):
    """A call with start_time == end_time (PROTEUS setup) runs in rate mode like 'fixed'."""
    ends = []
    for mode in ('fixed', 'rate'):
        s = _solver(shared_eos, mode, end_time=0.0)
        S0 = np.array(s._S0, dtype=float)
        s.solve()
        assert s._solution.status == 0
        ends.append(np.asarray(s._solution.y)[:, -1])
        np.testing.assert_array_equal(ends[-1][: S0.size], S0)
    np.testing.assert_array_equal(ends[1], ends[0])


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_short_call_matches_fixed_over_the_same_span(shared_eos):
    """A call shorter than the grid tolerance (1e-4 yr at 1 Gyr) completes in rate mode and
    equals 'fixed' on a 2-point grid; 'fixed' on its default grid stops with status -1."""
    ends = {}
    for mode, n_out, status in (('fixed', None, -1), ('fixed', 2, 0), ('rate', None, 0)):
        s = _solver(shared_eos, mode)
        s.parameters.solver.start_time, s.parameters.solver.end_time = 1.0e9, 1.0e9 + 1.0e-4
        if n_out:
            s._cvode_output_points = n_out
        S0 = np.array(s._S0, dtype=float)
        s.solve()
        assert s._solution.status == status
        ends[(mode, n_out)] = np.asarray(s._solution.y)[: S0.size, -1]
    np.testing.assert_array_equal(ends[('fixed', None)], S0)
    np.testing.assert_array_equal(ends[('rate', None)], ends[('fixed', 2)])
    assert np.max(np.abs(ends[('rate', None)] - S0)) > 0.0


@pytest.mark.unit
def test_solve_cvode_segments_clamps_every_state_entry_in_its_own_unit():
    """Sub-solidus segments set atol * state_scale = min(caller, 1e-8) per entry, scales built once."""
    scale = np.array([100.0, 2.0, 0.5])  # two entropy cells and one temperature entry
    built = []
    s = EntropySolver.__new__(EntropySolver)
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 3)
    s._build_nondim_scales = lambda: built.append(1) or MagicMock(state_scale=scale)
    seen = []

    def fake_solve_cvode(**kw):
        seen.append((kw['rtol'], np.asarray(kw['atol']) * scale))
        t0, t1 = kw['tspan'][0], kw['tspan'][-1]
        if len(seen) == 1:
            t1 = 0.5 * (t0 + t1)  # the first segment ends at a root
        res = OptimizeResult(t=np.array([t0, t1]), y=np.column_stack([kw['y0'], kw['y0']]))
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = 2 if len(seen) == 1 else 0
        return res

    s._solve_cvode = fake_solve_cvode
    roots = lambda y, inside: _PhaseBoundarySegmentRoot(  # noqa: E731
        np.full(3, S_LIQ), np.full(3, S_SOL), y, DELTA, inside, scale, 2
    )
    caller = np.array([1e-6, 1e-12, 1e-7])  # physical atol per entry
    s._solve_cvode_segments(
        start_time=0.0,
        end_time=1.0,
        y0=np.array([9.0, 400.0, 3000.0]),  # S = 900 and 800 J/(kg K), below S_SOL
        roots_at=roots,
        h_at=lambda t, y: 0.5,
        t_ref=1.0,
        h_min=1.0,
        rtol=1e-7,
        atol=caller / scale,
    )
    assert len(seen) == 2 and len(built) == 1
    for rtol, atol_phys in seen:
        assert rtol == 1e-9
        np.testing.assert_allclose(atol_phys, [1e-8, 1e-12, 1e-8], rtol=1e-15)


@pytest.mark.unit
def test_solve_cvode_segments_gives_a_short_call_its_end_time():
    """A call shorter than the grid tolerance is one solve over [start, end]."""
    start, end = 1.0e9, 1.0e9 + 1.0e-4
    s = EntropySolver.__new__(EntropySolver)
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 65)
    spans = []

    def fake_solve_cvode(**kw):
        spans.append(np.asarray(kw['tspan']))
        res = OptimizeResult(t=np.asarray(kw['tspan']), y=np.ones((2, 2)))
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = 0
        return res

    s._solve_cvode = fake_solve_cvode
    res = s._solve_cvode_segments(
        start_time=start,
        end_time=end,
        y0=np.ones(2),
        roots_at=lambda y, inside: MagicMock(inside=False),
        h_at=lambda t, y: 15.0,
        t_ref=1.0,
        h_min=1.0,
    )
    assert len(spans) == 1 and spans[0].tolist() == [start, end]
    assert res.t[-1] == end


@pytest.mark.unit
def test_solve_cvode_segments_stops_at_a_root_just_below_the_call_end():
    """A root within 1e-12 of the call end ends the call; no segment gets a one-point tspan."""
    end = 1.0e6
    s = EntropySolver.__new__(EntropySolver)
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 5)
    calls = []

    def fake_solve_cvode(**kw):
        assert len(kw['tspan']) >= 2, 'CVODE needs at least 2 output times'
        calls.append(kw['start_time'])
        res = OptimizeResult(
            t=np.array([kw['start_time'], end * (1.0 - 1e-13)]), y=np.ones((2, 2))
        )
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = 2
        return res

    s._solve_cvode = fake_solve_cvode
    roots = MagicMock(inside=False)
    roots.fired.return_value = 'progress'
    res = s._solve_cvode_segments(
        start_time=0.0,
        end_time=end,
        y0=np.ones(2),
        roots_at=lambda y, inside: roots,
        h_at=lambda t, y: 15.0,
        t_ref=1.0,
        h_min=1.0,
    )
    assert calls == [0.0] and res.t[-1] == pytest.approx(end, rel=1e-12)
    assert res.cvode_flag == 0


@pytest.mark.unit
@pytest.mark.parametrize('hot', [False, True])
@pytest.mark.parametrize(('floats', 'end'), [(1, 10.0), (8, 10.0), (9, 4.0)])
def test_solve_cvode_segments_goes_on_from_a_cell_at_the_end_of_the_table(hot, floats, end):
    """A segment that ends with a cell within 8 float spacings of the table end is followed by
    the next one; a cell farther outside ends the call there, for the range check to refuse."""
    bounds = (0.3, 2.7)
    edge = bounds[hot]
    s = EntropySolver.__new__(EntropySolver)
    s._n_stag = 2
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 5)

    def fake_solve_cvode(**kw):
        first = kw['start_time'] == 0.0
        y1 = np.array([1.0, edge + (1 if hot else -1) * floats * np.spacing(edge)])
        res = OptimizeResult(
            t=np.array([kw['start_time'], 4.0 if first else 10.0]),
            y=np.column_stack([kw['y0'], y1]),
        )
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = 2 if first else 0
        return res

    s._solve_cvode = fake_solve_cvode
    roots = MagicMock(inside=False)
    roots.fired.return_value = 'progress'
    res = s._solve_cvode_segments(
        start_time=0.0,
        end_time=10.0,
        y0=np.ones(2),
        roots_at=lambda y, inside: roots,
        h_at=lambda t, y: 15.0,
        t_ref=1.0,
        h_min=1.0,
        eos_s_nd_bounds=bounds,
    )
    assert res.t[-1] == end


@pytest.mark.unit
def test_solve_cvode_segments_joins_the_energy_traces_without_repeating_a_segment_end():
    """Each later segment's trace starts at the previous root; the joined trace keeps it once."""
    s = EntropySolver.__new__(EntropySolver)
    s._output_grid = lambda t0, t1: np.linspace(t0, t1, 5)
    segs = iter([(np.array([0.0, 1.0, 2.5, 4.0]), 2), (np.array([4.0, 6.0, 10.0]), 0)])

    def fake_solve_cvode(**kw):
        t_nodes, flag = next(segs)
        assert kw['start_time'] == t_nodes[0]
        y = np.vstack([t_nodes, -t_nodes])
        res = OptimizeResult(t=t_nodes[[0, -1]], y=y[:, [0, -1]])
        call = es.CallNodes(kw['nodes'], t_nodes[0], y[:, 0], kw['tspan'], start=not kw['join'])
        for k in range(1, t_nodes.size):  # the states the real call's root function sees
            call.record(t_nodes[k], y[:, k])
        call.end(res.t, res.y)
        res.nfev = res.cvode_nst = res.cvode_nfe = res.status = 0
        res.cvode_flag = flag
        return res

    s._solve_cvode = fake_solve_cvode
    roots = MagicMock(inside=False)
    roots.fired.return_value = 'progress'
    res = s._solve_cvode_segments(
        start_time=0.0,
        end_time=10.0,
        y0=np.array([0.0, 0.0]),
        roots_at=lambda y, inside: roots,
        h_at=lambda t, y: 15.0,
        t_ref=1.0,
        h_min=1.0,
    )
    t_tr, y_tr = res.energy_trace
    np.testing.assert_array_equal(t_tr, [0.0, 1.0, 2.5, 4.0, 6.0, 10.0])
    np.testing.assert_array_equal(y_tr, np.vstack([t_tr, -t_tr]))
    np.testing.assert_array_equal(res.t, [0.0, 4.0, 10.0])


@pytest.fixture(scope='module')
def shared_eos():
    from .test_phi_step_cap_armed_smoke import EOS_DIR

    return entropy_eos_copy(EOS_DIR)


def _rtol_warnings(caplog):
    return [r for r in caplog.records if 'accuracy is measured at rtol' in r.getMessage()]


@needs_eos
@needs_cvode
@pytest.mark.smoke
@pytest.mark.parametrize(
    ('mode', 'tol', 'end_time', 'expected'),
    [
        ('rate', 1e-6, 2.0, 1),
        ('rate', 1e-7, 2.0, 0),
        ('rate', 1e-8, 2.0, 0),
        ('fixed', 1e-6, 2.0, 0),
        ('rate', 1e-6, 0.0, 0),
    ],
)
def test_rate_mode_warns_once_per_solver_when_rtol_is_loose(
    shared_eos, caplog, mode, tol, end_time, expected
):
    """Rate mode warns once over two solve() calls at rtol 1e-6; never at 1e-7 or 1e-8, in fixed
    mode or on a zero-span call."""
    s = _solver(shared_eos, mode, end_time=end_time, tol=tol)
    with caplog.at_level('WARNING'):
        s.solve()
        s.solve()
    assert len(_rtol_warnings(caplog)) == expected


@needs_eos
@needs_cvode
@pytest.mark.smoke
@pytest.mark.parametrize(
    ('mode', 'core', 'rtol', 'atol', 'end_time', 'expected', 'atol_clause'),
    [
        ('fixed', 'quasi_steady', 1e-6, 1e-8, 2.0, 1, False),
        ('fixed', 'energy_balance', 1e-6, 1e-6, 0.01, 1, True),
        ('fixed', 'energy_balance', 1e-6, 1e-8, 0.01, 1, False),
        ('fixed', 'energy_balance', 1e-6, 2e-8, 0.01, 1, True),
        ('fixed', 'quasi_steady', 1e-6, 1e-6, 2.0, 1, False),
        ('rate', 'quasi_steady', 1e-6, 1e-8, 2.0, 1, False),
        ('fixed', 'quasi_steady', 1e-8, 1e-6, 2.0, 0, False),
        ('fixed', 'energy_balance', 1e-8, 1e-6, 0.01, 0, False),
        ('fixed', 'quasi_steady', 1e-10, 1e-10, 0.01, 0, False),
        ('fixed', 'quasi_steady', 1e-7, 1e-7, 2.0, 1, False),
        ('fixed', 'quasi_steady', 2e-8, 1e-8, 2.0, 1, False),
        ('fixed', 'quasi_steady', 1e-6, 1e-6, 0.0, 0, False),
    ],
)
@pytest.mark.parametrize('w', [0.0, 1e-8])
def test_cvode_warns_once_per_solver_when_rtol_is_above_1e_8(
    shared_eos, caplog, monkeypatch, mode, core, rtol, atol, end_time, expected, atol_clause, w
):
    """Above rtol 1e-8 Aragog warns once over two solve() calls, naming a configured atol above
    1e-8 only on the energy_balance core; never for atol alone, at 1e-8 or on a zero-span call.
    The lock counts of the hard switch appear only at w = 0. CVODE gets the caller's rtol and the
    atol floored at 1e-8."""
    s = _solver(shared_eos, mode, core, end_time=end_time, mlt_switch_width=w)
    s.parameters.solver.rtol, s.parameters.solver.atol = rtol, atol
    seen, real = [], s._solve_cvode
    monkeypatch.setattr(s, '_solve_cvode', lambda **kw: seen.append(kw) or real(**kw))
    with caplog.at_level('WARNING'):
        s.solve()
        s.solve()
    hits = [r.getMessage() for r in caplog.records if 'CVODE at solver.rtol' in r.getMessage()]
    assert len(hits) == expected
    assert all(('configured solver.atol' in m) == atol_clause for m in hits)
    counts = (
        'drawn per run: 12 of 1133 at 1e-6, 0 of 1026 at 1e-8, and 0 of 80 at 1e-5 '
        'but about 12 times more RHS evaluations than at 1e-8'
    )
    for m in hits:
        assert 'Use 1e-8, the Aragog default, for rtol and atol' in m
        if w == 0.0:
            assert f'solver.rtol {rtol:.1e}: with the hard switch (mlt_switch_width = 0)' in m
            assert (
                'in test runs at convective_threshold = 0 with atol = rtol' in m and counts in m
            )
        else:
            assert f'solver.rtol {rtol:.1e} with mlt_switch_width {w:.1e}:' in m
            assert 'no lock rate is measured' in m and '12 of 1133' not in m
    scale = np.asarray(s._build_nondim_scales().state_scale)
    assert len(seen) >= 2 and all(kw['rtol'] == rtol for kw in seen)
    for kw in seen:
        np.testing.assert_allclose(kw['atol'] * scale, max(atol, 1e-8), rtol=1e-12)


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize(
    ('D', 'tol', 'end_time', 'n_stall', 'n_rtol'),
    [
        (0.0, 1e-8, 0.01, 0, 0),
        (1e-6, 1e-8, 0.01, 1, 0),
        (1e-6, 1e-6, 0.01, 1, 1),
        (1e-6, 1e-6, 0.0, 0, 0),
    ],
)
def test_cvode_warns_once_per_solver_when_the_threshold_is_positive(
    shared_eos, caplog, D, tol, end_time, n_stall, n_rtol
):
    """The D the RHS uses logs one stall warning over two CVODE calls when positive, apart from the
    rtol warning; D = 0 and a zero-span call log none."""
    s = _solver(
        shared_eos,
        'fixed',
        end_time=end_time,
        tol=tol,
        convective_threshold=D,
        mlt_switch_width=0.0,
    )
    assert s.state._convective_threshold == D
    s.parameters.energy = dataclasses.replace(s.parameters.energy, convective_threshold=0.0)
    with caplog.at_level('WARNING'):
        s.solve()
        s.solve()
    messages = [r.getMessage() for r in caplog.records]
    hits = [m for m in messages if 'can stall CVODE' in m]
    assert len(hits) == n_stall and sum('can lock CVODE' in m for m in messages) == n_rtol
    assert all(m.startswith('convective_threshold 1.0e-06 > 0') for m in hits)


def _two_calls(eos, with_state):
    s = _solver(eos, 'rate', end_time=20.0)
    s.solve()
    if with_state:
        s.get_state()
    S = np.array(s._solution.y[: s._n_stag, -1])
    s.parameters.solver.start_time, s.parameters.solver.end_time = 20.0, 40.0
    s.reset()
    s.set_initial_entropy(S)
    s.solve()
    return s._solution


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_get_state_between_calls_leaves_the_next_rate_call_unchanged(shared_eos):
    """get_state() evaluates the RHS at the final state; the next rate call's segments and trajectory stay bitwise the same."""
    a, b = _two_calls(shared_eos, True), _two_calls(shared_eos, False)
    assert a.segments == b.segments and len(a.segments) >= 1
    np.testing.assert_array_equal(a.y, b.y)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_cap_includes_the_cmb_entry_at_the_cmb_pressure(shared_eos, monkeypatch):
    """The cap sees every staggered cell plus the bottom cell at the CMB-pressure boundaries;
    the CMB entry copies the bottom cell's entropy and rate, and each cell has its structure mass."""
    seen, real = [], es._rate_phase_boundary_max_step
    monkeypatch.setattr(
        es,
        '_rate_phase_boundary_max_step',
        lambda *a, **k: seen.append((a, k)) or real(*a, **k),
    )
    s = _solver(shared_eos, 'rate', end_time=2.0)
    s.set_initial_entropy(_pick_mushy_S(shared_eos) + np.linspace(0.0, 30.0, s._n_stag))
    s.solve()
    (S, dSdt, S_liq, S_sol, mass, _), kw = seen[0]
    P_cmb = np.array([s._P_basic_flat[0]])
    assert S.size == s._n_stag + 1 and S[-1] == S[0] != S[-2] and mass[-1] == 0.0
    assert dSdt[-1] == dSdt[0] and dSdt[0] != dSdt[1]
    density = np.ravel(s.evaluator.mesh.staggered_effective_density)
    np.testing.assert_allclose(mass[:-1], density * s._volume_flat, rtol=1e-12)
    assert S_liq[-1] == pytest.approx(float(shared_eos.liquidus_entropy(P_cmb).item()))
    assert S_sol[-1] == pytest.approx(float(shared_eos.solidus_entropy(P_cmb).item()))


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize(
    ('margin', 'names'),
    [
        (100.0, ['cap', 'stiff', 'entry', 'progress', 'rate']),
        (0.0, ['stiff', 'entry', 'progress', 'rate']),
    ],
    ids=['floor on', 'floor off'],
)
def test_rate_mode_starts_inside_the_stiff_zone_when_a_cell_is_within_delta(
    shared_eos, monkeypatch, margin, names
):
    """A start with one cell 1 J/kg/K above its liquidus opens an inside segment that watches every
    other entry; the step-cap root leads it only when a cap, here the EOS floor, is armed, and
    the component of the moving limit follows, because the call starts at 1 yr."""
    s = _solver(shared_eos, 'rate', end_time=2.0, width=0.0, eos_floor_margin=margin)
    S_liq = np.asarray(shared_eos.liquidus_entropy(s._P_stag_flat)).ravel()
    S0 = np.full(s._n_stag, S_liq[5] + 1.0)
    assert np.abs(S0 - S_liq).min() < 10.0
    s.set_initial_entropy(S0)
    first, real = [], s._solve_cvode_segments

    def wrapped(*args, **kw):
        roots_at = kw['roots_at']
        kw['roots_at'] = lambda y, inside: first.append(roots_at(y, inside)) or first[-1]
        return real(*args, **kw)

    monkeypatch.setattr(s, '_solve_cvode_segments', wrapped)
    s.solve()
    assert first[0].inside and first[0].names == names
    assert not first[0].watch[5] and first[0].watch.sum() == s._n_stag


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_ends_a_segment_when_a_second_cell_approaches_inside_the_stiff_zone(
    shared_eos, monkeypatch
):
    """Cell A rests 1 J/kg/K above its liquidus; cell B falls from 150 J/kg/K above its own at 1 J/kg/K/yr.

    The call starts inside the stiff zone because of A, so only B's progress and stiff-zone entry
    can end a segment; one must fire before B crosses at 150 yr.
    """
    s = _solver(shared_eos, 'rate', end_time=200.0, width=0.0)
    S_liq = np.asarray(shared_eos.liquidus_entropy(s._P_stag_flat)).ravel()
    S0 = S_liq + 500.0
    S0[2], S0[8] = S_liq[2] + 1.0, S_liq[8] + 150.0
    s.set_initial_entropy(S0)
    rate = np.zeros(s._n_stag)
    rate[8] = -1.0
    _fake_rate(monkeypatch, s, lambda t, y: rate.copy())
    s.solve()
    starts = [seg[0] for seg in s._solution.segments]
    assert s._solution.t[-1] == pytest.approx(200.0)
    assert len(starts) >= 2 and s._solution.segments[1][1] == 'progress'
    assert starts[1] == pytest.approx(75.0, rel=1e-6)
    assert s._solution.y[8, -1] == pytest.approx(S_liq[8] - 50.0, abs=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize('bad', ['S', 'dSdt', 'mass'])
def test_rate_cap_returns_the_lower_bound_for_non_finite_input(bad):
    """A NaN entropy, rate or mass gives the 1 yr lower bound, not the 100 yr ceiling."""
    args = dict(S=[1200.0, 1350.0], dSdt=[-1.0, -2.0], mass=[1.0, 2.0])
    args[bad] = [np.nan, args[bad][1]]
    try:
        got = _cap(args['S'], args['dSdt'], args['mass'], rate_floor=True, bounds=(1.0, 100.0))
    except Exception as exc:  # a missing guard raises instead of returning the bound
        pytest.fail(f'non-finite {bad} raised {exc!r}')
    assert got == 1.0
    assert _cap([1200.0, 1350.0], [-1.0, -2.0], [1.0, 2.0], rate_floor=True) > 1.0
    S_liq = np.array([np.nan, S_LIQ])
    got = _rate_phase_boundary_max_step(
        np.array([1200.0, 1350.0]),
        np.array([-1.0, -2.0]),
        S_liq,
        np.full(2, S_SOL),
        np.ones(2),
        DELTA,
    )
    assert got == 1.0


@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('cap', ['rate', None])
@pytest.mark.parametrize(
    ('core_bc', 'method', 'message'),
    [
        ('gradient', 'cvode', 'not used by the gradient core'),
        ('quasi_steady', 'bdf', 'needs CVODE'),
    ],
)
def test_rate_mode_fallback_logs_once_and_skips_the_rtol_warning(
    shared_eos, caplog, core_bc, method, message, cap
):
    """Where 'rate' falls back to 1 yr, one line names the reason over two solves: WARNING when
    'rate' is set, INFO when it is the default; no rtol warning."""
    p = _build_mushy_parameters(solver_method=method, n_nodes=12, end_time=2.0)
    p.energy = dataclasses.replace(p.energy, phase_boundary_cap=cap, phi_step_cap=None)
    p.boundary_conditions.core_bc = core_bc
    p.solver.rtol = p.solver.atol = 1e-6
    s = EntropySolver(p, entropy_eos=shared_eos)
    s.initialize()
    s.set_initial_entropy(_pick_mushy_S(shared_eos))
    with caplog.at_level('INFO'):
        s.solve()
        s.solve()
    hits = [r for r in caplog.records if message in r.getMessage()]
    assert len(hits) == 1 and hits[0].levelname == ('WARNING' if cap else 'INFO')
    assert not _rtol_warnings(caplog)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_ends_the_call_at_a_real_phi_step_cap(shared_eos):
    """With phi_step_cap armed, the rate segments stop the call at the phi cap before the call end."""
    s = _solver(shared_eos, 'rate', end_time=2000.0)
    s.parameters.energy = dataclasses.replace(s.parameters.energy, phi_step_cap=0.05)
    s.solve()
    sol = s._solution
    assert getattr(sol, 'cap_fired', False) and sol.t[-1] < 2000.0
    assert sol.cap_label == 'phi' and sol.cap_value == pytest.approx(0.05)


@pytest.mark.unit
def test_solver_tolerances_default_to_1e_8():
    """rtol and atol default to 1e-8 in both solver schemas; explicit values are kept."""
    from aragog.config.solver import SolverConfig
    from aragog.parser import _SolverParameters

    for cls in (_SolverParameters, SolverConfig):
        default = cls(start_time=0.0, end_time=1.0)
        assert (default.rtol, default.atol) == (1e-8, 1e-8)
        assert cls(start_time=0.0, end_time=1.0, rtol=1e-6, atol=1e-9).rtol == 1e-6


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_ends_a_segment_when_a_cell_inside_the_zone_speeds_up(
    shared_eos, monkeypatch
):
    """A cell 8 J/kg/K above its liquidus falls at 0.01 J/kg/K/yr, at 2 from 100 to 300 yr.

    Its progress root (half of max(d0, delta) = 5 J/kg/K of motion) fires at 102 yr, before
    the crossing at 103.5 yr, and the next segment runs at the 1 yr lower bound.
    """
    s = _solver(shared_eos, 'rate', end_time=400.0, width=0.0)
    S_liq = np.asarray(shared_eos.liquidus_entropy(s._P_stag_flat)).ravel()
    S0 = S_liq + 3000.0
    S0[8] = S_liq[8] + 8.0
    s.set_initial_entropy(S0)

    def rate(t, y):
        r = np.zeros(s._n_stag)
        r[8] = -2.0 if 100.0 <= t < 300.0 else -0.01  # bounded: the rate reads physical time
        return r

    _fake_rate(monkeypatch, s, rate)
    s.solve()
    seg = s._solution.segments
    assert len(seg) >= 2 and seg[1][1] == 'progress'
    assert 100.0 < seg[1][0] < 103.5 and seg[1][0] == pytest.approx(102.0, abs=0.05)
    assert seg[1][2] == pytest.approx(1.0)


def _cooling_above_liquidus(
    eos, width, gap=230.0, end_time=100.0, tol=1e-6, mode='rate', core_bc='quasi_steady'
):
    """A solver whose cells all start ``gap`` above the liquidus, with smoothing ``width``."""
    s = _solver(eos, mode, core_bc, end_time=end_time, tol=tol, width=width)
    S_liq = np.asarray(eos.liquidus_entropy(s._P_stag_flat)).ravel()
    S_sol = np.asarray(eos.solidus_entropy(s._P_stag_flat)).ravel()
    s.set_initial_entropy(S_liq + gap)
    return s, S_liq, S_sol


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_at_the_default_width_uses_a_stiff_zone_of_three_widths(
    shared_eos, monkeypatch
):
    """At the default matprop_smooth_width 0.01 every segment of a mushy start uses the stiff
    zone 3 w max(S_liq - S_sol) over the cells and the CMB, far above the 10 J/kg/K floor of
    width 0; w is the width of the evaluators, not a value set in the parameters later."""
    deltas = []
    real = es._PhaseBoundarySegmentRoot.__init__

    def spy(self, *args, **kwargs):
        real(self, *args, **kwargs)
        deltas.append(self.delta)

    monkeypatch.setattr(es._PhaseBoundarySegmentRoot, '__init__', spy)
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=12, end_time=2.0)
    p.energy = dataclasses.replace(p.energy, phase_boundary_cap='rate', phi_step_cap=None)
    assert p.phase_mixed.matprop_smooth_width == pytest.approx(0.01, rel=1e-15)
    s = EntropySolver(p, entropy_eos=shared_eos)
    s.initialize()
    s.set_initial_entropy(_pick_mushy_S(shared_eos))
    s.parameters.phase_mixed.matprop_smooth_width = (
        0.5  # after the build: no evaluator reads it
    )
    s.solve()
    P = np.append(s._P_stag_flat, s._P_basic_flat[0])
    gap = np.ravel(shared_eos.liquidus_entropy(P)) - np.ravel(shared_eos.solidus_entropy(P))
    expected = 3.0 * 0.01 * float(np.max(gap))
    assert deltas and all(d == pytest.approx(expected, rel=1e-12) for d in deltas)
    assert expected > 10.0 * es._RATE_CAP_MIN_DELTA


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_arms_for_a_cell_inside_a_stiff_zone_wider_than_the_margin(
    shared_eos, monkeypatch
):
    """With width 0.01 the stiff zone (3 w (S_liq - S_sol)) is wider than the 200 J/kg/K margin:
    cells 230 above the liquidus arm the rate segments; with width 0 (10 J/kg/K zone) they do not."""
    deltas = []
    real = es._PhaseBoundarySegmentRoot.__init__

    def spy(self, *args, **kwargs):
        real(self, *args, **kwargs)
        deltas.append(self.delta)

    monkeypatch.setattr(es._PhaseBoundarySegmentRoot, '__init__', spy)
    s, S_liq, S_sol = _cooling_above_liquidus(shared_eos, 0.01)
    s.solve()
    P_cmb = np.array([s._P_basic_flat[0]])
    gap_cmb = float(shared_eos.liquidus_entropy(P_cmb).item()) - float(
        shared_eos.solidus_entropy(P_cmb).item()
    )
    expected = 3.0 * 0.01 * max(float(np.max(S_liq - S_sol)), gap_cmb)
    assert 230.0 < expected and len(s._solution.segments) >= 2
    assert deltas and all(d == pytest.approx(expected, rel=1e-12) for d in deltas)

    s0, _, _ = _cooling_above_liquidus(shared_eos, 0.0)
    s0.solve()
    assert not s0._solution.get('segments')


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_flips_the_stiff_zone_side_only_on_a_stiff_trigger(shared_eos, monkeypatch):
    """A segment starts inside the stiff zone when the call arms there; each 'stiff' trigger
    flips the side of the next segment and every other trigger keeps it."""
    inside = []
    real = es._PhaseBoundarySegmentRoot.__init__

    def spy(self, *args, **kwargs):
        real(self, *args, **kwargs)
        inside.append(self.inside)

    monkeypatch.setattr(es._PhaseBoundarySegmentRoot, '__init__', spy)
    s, _, _ = _cooling_above_liquidus(shared_eos, 0.01, end_time=1000.0)
    s.solve()
    triggers = [seg[1] for seg in s._solution.segments]
    assert inside[0] is True and triggers.count('stiff') >= 2
    for k in range(1, len(inside)):
        assert inside[k] is (not inside[k - 1] if triggers[k] == 'stiff' else inside[k - 1])


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_ceiling_segment_keeps_the_phi_step_cap(shared_eos, monkeypatch):
    """With one segment allowed, the ceiling segment that runs the rest of the call still
    carries the phi step cap, which then ends the call."""
    s = _solver(shared_eos, 'rate', end_time=2000.0)
    # 0.3: a progress root ends the first segment before the cap fires (0.05 fires in it).
    s.parameters.energy = dataclasses.replace(s.parameters.energy, phi_step_cap=0.3)
    real = s._solve_cvode_segments
    monkeypatch.setattr(
        s, '_solve_cvode_segments', lambda *a, **k: real(*a, **{**k, 'max_segments': 1})
    )
    s.solve()
    sol = s._solution
    assert len(sol.segments) == 2, 'the call must reach the ceiling segment'
    assert getattr(sol, 'cap_fired', False) and sol.cap_label == 'phi' and sol.t[-1] < 2000.0


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize(
    ('field', 'label', 'value'),
    [('temperature_step_cap', 'temperature', 20.0), ('entropy_step_cap', 'entropy', 20.0)],
)
def test_rate_mode_ends_the_call_at_a_temperature_or_entropy_step_cap(
    shared_eos, field, label, value
):
    """The temperature and entropy step caps also end a rate-segmented call, named and valued."""
    s = _solver(shared_eos, 'rate', end_time=2000.0)
    s.parameters.energy = dataclasses.replace(s.parameters.energy, **{field: value})
    s.solve()
    sol = s._solution
    assert sol.segments and getattr(sol, 'cap_fired', False) and sol.t[-1] < 2000.0
    assert sol.cap_label == label and sol.cap_value == pytest.approx(value)


def _tidal_cmb_flux_run(eos, mode):
    """Cells 230 above the liquidus (width 0.01), tidal heating and a 50 W/m^2 CMB flux, tol 1e-10."""
    p = _build_mushy_parameters(solver_method='cvode', n_nodes=12, end_time=100.0)
    # tidal_array is read at initialize(), so it is set before the solver is built.
    p.energy = dataclasses.replace(
        p.energy,
        phase_boundary_cap=mode,
        phi_step_cap=None,
        tidal=True,
        tidal_array=np.full(11, 1e-9),
    )
    p.boundary_conditions = dataclasses.replace(
        p.boundary_conditions, inner_boundary_value=50.0
    )
    p.phase_mixed = dataclasses.replace(p.phase_mixed, matprop_smooth_width=0.01)
    p.solver.rtol = p.solver.atol = 1e-10
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(np.asarray(eos.liquidus_entropy(s._P_stag_flat)).ravel() + 230.0)
    s.solve()
    return s._solution


@needs_cvode
@needs_eos
@pytest.mark.slow
def test_rate_segments_keep_every_energy_integral_of_a_tight_fixed_run(shared_eos):
    """Across many segments the per-call integrals (F_int, F_cmb, Q_tidal, state_heat) match a
    fixed run at tol 1e-10, and the energy closure is the fixed run's closure."""
    fixed, rate = (
        _tidal_cmb_flux_run(shared_eos, 'fixed'),
        _tidal_cmb_flux_run(shared_eos, 'rate'),
    )
    fi, ri = fixed.energy_integrals, rate.energy_integrals
    assert len(rate.segments) >= 5 and fi['F_cmb'] != 0.0 and fi['Q_tidal'] != 0.0
    for key in ('F_int', 'F_cmb', 'Q_tidal', 'state_heat'):
        assert ri[key] == pytest.approx(fi[key], rel=1e-5), key

    def closure(e):
        return e['F_int'] + e['F_cmb'] + e['Q_tidal'] - e['state_heat']

    assert abs(closure(ri) - closure(fi)) <= 1e-5 * abs(fi['state_heat'])


@pytest.mark.unit
@pytest.mark.parametrize(
    ('delta', 'cap_mode', 'core_bc', 'use_cvode', 'expected'),
    [
        (10.0, 'rate', 'quasi_steady', True, 200.0),  # delta below the margin: margin kept
        (252.0, 'rate', 'energy_balance', True, 252.0),  # wider stiff zone arms rate segments
        (252.0, 'fixed', 'quasi_steady', True, 200.0),
        (252.0, 'rate', 'quasi_steady', False, 200.0),
        (252.0, 'rate', 'gradient', True, 200.0),
    ],
)
def test_segment_arming_margin_widens_only_a_cvode_rate_call(
    delta, cap_mode, core_bc, use_cvode, expected
):
    """Only a 'rate' call on CVODE with a non-gradient core arms within the stiff zone when it
    is wider than the margin; fixed, scipy and the gradient core keep the margin."""
    assert es._segment_arming_margin(200.0, delta, cap_mode, core_bc, use_cvode) == expected


@pytest.mark.unit
def test_segment_root_takes_the_cmb_entry_from_the_bottom_cell():
    """The CMB entry is the bottom cell's entropy against the CMB-pressure boundaries."""
    S0 = np.array([1200.0, 1270.0])
    root = _PhaseBoundarySegmentRoot(
        np.array([S_LIQ, S_LIQ, 1250.0]),
        np.full(3, S_SOL),
        S0,
        DELTA,
        None,
        np.ones(2),
        2,
    )
    assert root.S0[-1] == S0[0]
    assert root.d0[-1] == pytest.approx(min(abs(S0[0] - 1250.0), abs(S0[0] - S_SOL)))


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_fixed_gradient_and_scipy_keep_the_margin_for_a_stiff_zone_beyond_it(
    shared_eos, monkeypatch
):
    """Cells 230 above the liquidus with width 0.01 (stiff zone ~252 > margin 200) leave fixed,
    the gradient core and a scipy fallback unclamped (max_step above 1 yr), as on main."""
    for mode, core_bc in (('fixed', 'quasi_steady'), ('rate', 'gradient')):
        s, _, _ = _cooling_above_liquidus(shared_eos, 0.01, mode=mode, core_bc=core_bc)
        seen, real = [], s._solve_cvode
        monkeypatch.setattr(
            s, '_solve_cvode', lambda **kw: seen.append(kw['max_step']) or real(**kw)
        )
        s.solve()
        assert seen and seen[0] * s._build_nondim_scales().t_ref > 1.0 + 1e-9, (mode, core_bc)

    s, _, _ = _cooling_above_liquidus(shared_eos, 0.01)
    monkeypatch.setattr(es, '_CVODE_AVAILABLE', False)
    steps, real_ivp = [], es.solve_ivp
    monkeypatch.setattr(
        es, 'solve_ivp', lambda *a, **k: steps.append(k['max_step']) or real_ivp(*a, **k)
    )
    s.solve()
    assert steps and steps[0] * s._build_nondim_scales().t_ref > 1.0 + 1e-9


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.parametrize('method', ['bdf', 'radau'])
def test_scipy_methods_keep_the_margin_with_cvode_installed(shared_eos, monkeypatch, method):
    """solver_method 'bdf' or 'radau' with CVODE installed keeps the margin: cells between the
    200 margin and the ~252 stiff zone leave the scipy max_step above 1 yr."""
    s, _, _ = _cooling_above_liquidus(shared_eos, 0.01)
    s.parameters.energy = dataclasses.replace(s.parameters.energy, solver_method=method)
    steps, real_ivp = [], es.solve_ivp
    monkeypatch.setattr(
        es, 'solve_ivp', lambda *a, **k: steps.append(k['max_step']) or real_ivp(*a, **k)
    )
    s.solve()
    assert steps and steps[0] * s._build_nondim_scales().t_ref > 1.0 + 1e-9


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.timeout(180, method='signal')
def test_max_steps_counts_per_output_interval_in_both_modes(shared_eos):
    """max_steps is SUNDIALS mxstep per output interval: half the unlimited step count (a
    SUNDIALS-build-dependent measure) completes on the same steps, a budget of 1 fails."""
    for mode in ('fixed', 'rate'):
        runs = {}
        for label, budget in (('free', 10**6), ('half', None), ('one', 1)):
            s = _solver(shared_eos, mode, n_nodes=16, end_time=200.0)
            s._max_steps = budget or runs['free'].cvode_nst // 2
            s.solve()
            runs[label] = s._solution
        free, half = runs['free'], runs['half']
        assert free.status == half.status == 0 and half.t[-1] == pytest.approx(200.0), mode
        assert half.cvode_nst == free.cvode_nst > 2, mode
        assert runs['one'].cvode_flag_name == 'TOO_MUCH_WORK', mode
        assert (len(half.get('segments') or []) >= 2) is (mode == 'rate'), mode


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_arms_the_step_caps_like_fixed_for_a_stiff_zone_beyond_the_margin(
    shared_eos, monkeypatch
):
    """The wider stiff zone arms rate segments only: with phi_step_cap 0.05, the EOS floor off and
    cells 230 above the liquidus (beyond the 200 margin) neither rate nor fixed builds the cap root;
    at 150 (within the margin) both build it."""
    built, real = [], es._PhiCapRootFunction.__init__

    def spy(self, *args, **kwargs):
        built.append(1)
        real(self, *args, **kwargs)

    monkeypatch.setattr(es._PhiCapRootFunction, '__init__', spy)
    for mode in ('rate', 'fixed'):
        for gap, armed in ((230.0, False), (150.0, True)):
            built.clear()
            s, _, _ = _cooling_above_liquidus(shared_eos, 0.01, gap=gap, mode=mode)
            s.parameters.energy = dataclasses.replace(
                s.parameters.energy, phi_step_cap=0.05, eos_floor_margin=None
            )
            s.solve()
            assert bool(built) is armed, (mode, gap)
            if not armed:
                sol = s._solution
                assert not getattr(sol, 'cap_fired', False) and sol.t[-1] == pytest.approx(
                    100.0
                )
                assert (len(sol.get('segments') or []) >= 2) is (mode == 'rate')


@needs_cvode
@needs_eos
@pytest.mark.smoke
@pytest.mark.timeout(120, method='signal')
def test_rate_mode_arms_and_completes_for_core_module(shared_eos, caplog):
    """A core_module run with phase_boundary_cap 'rate' arms the cap and completes without warning."""
    import logging

    with caplog.at_level(logging.WARNING):
        s, _, _ = _cooling_above_liquidus(
            shared_eos,
            width=0.01,
            gap=50.0,
            end_time=10.0,
            tol=1e-8,
            mode='rate',
            core_bc='core_module',
        )
        s.solve()

    sol = s._solution
    assert sol.status == 0
    assert sol.t[-1] == pytest.approx(10.0)
    assert len(getattr(sol, 'segments', [])) >= 2
    # The two trailing slots dSdr_cmb and T_core must be preserved
    assert sol.y.shape[0] == s._n_stag + 2
    messages = [r.getMessage() for r in caplog.records]
    assert not any('dS/dt evaluation failed' in m or 'can lock CVODE' in m for m in messages)


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_boundary_landing_does_not_pin_cap_to_floor_across_segments(shared_eos):
    """A cell that starts a segment on its solidus does not pin max_step to 1 yr."""
    s = _solver(
        shared_eos,
        'rate',
        n_nodes=12,
        end_time=15000.0,
        outer_bc=4,
        outer_value=20.0,
        max_steps=300,
        tol=1e-8,
        convective_threshold=0.0,
    )
    S_sol = np.asarray(shared_eos.solidus_entropy(s._P_stag_flat)).ravel()
    rate_delta = 10.0
    S0 = S_sol.copy() - 15.0
    S0[4] = S_sol[4] + 1.0e-9  # inside the stiff zone, almost on the solidus
    S0[5] = S_sol[5] + rate_delta + 2.5
    s.set_initial_entropy(S0)
    s.solve()
    sol = s._solution
    assert sol.status == 0, f'Solver aborted with status {sol.status}'
    segs = getattr(sol, 'segments', [])
    assert len(segs) > 0
    for k, seg in enumerate(segs):
        assert seg[2] >= 10.0, f'Segment {k} max_step {seg[2]} is below 10.0 yr'


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_relaxes_hundred_year_cap_after_phi_max_reaches_zero(shared_eos):
    """The 100 yr ceiling relaxes to inf once phi_max reaches zero.

    The case needs ``matprop_smooth_width = 0``: at the default width 0.01 the
    run ends after 3 segments, and max_step stays finite after the ceiling lifts.
    """
    s = _solver(
        shared_eos,
        'rate',
        n_nodes=12,
        end_time=2.0e5,
        outer_bc=4,
        outer_value=200.0,
        max_steps=300,
        tol=1e-8,
        convective_threshold=0.0,
        width=0.0,
    )
    assert s.parameters.phase_mixed.matprop_smooth_width == 0.0
    S_sol = np.asarray(shared_eos.solidus_entropy(s._P_stag_flat)).ravel()
    S0 = np.full_like(S_sol, S_sol[-1] + 5.0)
    s.set_initial_entropy(S0)
    s.solve()
    sol = s._solution
    assert sol.status == 0, f'Solver aborted with status {sol.status}'
    S_end = np.asarray(sol.y)[: s._n_stag, -1]
    assert np.max(shared_eos.melt_fraction(s._P_stag_flat, S_end)) == 0.0
    segs = getattr(sol, 'segments', [])
    assert len(segs) >= 10
    S_all = np.asarray(sol.y)[: s._n_stag, :]
    # This run lowers the smallest entropy by 294 J/(kg K); 350 leaves about 20 % margin.
    S_low = np.min(S0) - 350.0
    assert np.min(S_all) >= S_low, f'Entropy {np.min(S_all)} fell below {S_low}'
    assert any(not np.isfinite(seg[2]) for seg in segs), 'max_step never relaxed to inf'


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_lifts_hundred_year_cap_at_default_width_after_solidification(shared_eos):
    """At the default width 0.01, a segment that starts with phi_max = 0 takes max_step > 100 yr.

    The surface flux of 200 W/m^2 is chosen for the entropy range of the CI test table.
    """
    s = _solver(
        shared_eos,
        'rate',
        n_nodes=12,
        end_time=2.0e5,
        outer_bc=4,
        outer_value=200.0,
        max_steps=300,
        tol=1e-8,
        convective_threshold=0.0,
    )
    assert s.parameters.phase_mixed.matprop_smooth_width == pytest.approx(0.01, rel=1e-15)
    S_sol = np.asarray(shared_eos.solidus_entropy(s._P_stag_flat)).ravel()
    s.set_initial_entropy(np.full_like(S_sol, S_sol[-1] + 5.0))
    s.solve()
    sol = s._solution
    assert sol.status == 0, f'Solver aborted with status {sol.status}'
    t = np.asarray(sol.t)
    S_all = np.asarray(sol.y)[: s._n_stag, :]
    lifted = [seg for seg in getattr(sol, 'segments', []) if seg[2] > 100.0]
    assert lifted, 'max_step never above 100 yr'
    for seg in lifted:
        (i,) = np.flatnonzero(t == seg[0])
        phi = np.asarray(shared_eos.melt_fraction(s._P_stag_flat, S_all[:, i])).ravel()
        assert phi.max() == 0.0, (
            f'max_step {seg[2]} yr at t {seg[0]} yr with phi_max {phi.max()}'
        )


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_subsolidus_segment_tightens_loose_tolerances(shared_eos):
    """Sub-solidus segments use rtol 1e-9 and atol 1e-8; super-solidus keep caller tolerances.

    A loose caller rtol and a raised ``_atol_sf`` (as a retry raises them) stay clamped.
    """
    s = _solver(shared_eos, 'rate', tol=1.0e-7, end_time=100.0)
    s._atol_sf = 10.0
    S_sol = np.asarray(shared_eos.solidus_entropy(s._P_stag_flat)).ravel()
    S_liq = np.asarray(shared_eos.liquidus_entropy(s._P_stag_flat)).ravel()

    # Segment 0: partially molten (one sub-solidus cell, one super-solidus cell).
    S_part = 0.5 * (S_sol + S_liq)
    S_part[0] = S_sol[0] - 10.0
    s.set_initial_entropy(S_part)
    scales = s._build_nondim_scales()
    # Segment 1: exact solidus edge (cell 0 at exact solidus, cell 1 sub-solidus).
    S_edge = S_sol.copy()
    S_edge[1:] -= 10.0
    y_sub_nd = (S_edge - scales.state_offset) / scales.state_scale

    recorded = []

    def mock_solve_cvode(**kw):
        t = kw['start_time']
        rtol = kw.get('rtol')
        atol = kw.get('atol')
        y0 = kw.get('y0')
        recorded.append({'t': t, 'rtol': rtol, 'atol': atol, 'y0': y0})
        call_idx = len(recorded) - 1
        if call_idx == 0:
            # Segment 0: super-solidus start, fires root landing in sub-solidus.
            res = OptimizeResult(
                t=np.array([t, t + 10.0]),
                y=np.column_stack([y0, y_sub_nd]),
                status=0,
                cvode_flag=2,
                nfev=1,
                cvode_nst=1,
                cvode_nfe=1,
            )
        else:
            # Segment 1: sub-solidus start, completes call.
            res = OptimizeResult(
                t=np.array([t, kw['end_time']]),
                y=np.column_stack([y0, y0]),
                status=0,
                cvode_flag=0,
                nfev=1,
                cvode_nst=1,
                cvode_nfe=1,
            )
        return res

    s._solve_cvode = mock_solve_cvode
    s.solve()

    assert len(recorded) == 2, 'Expected two segments (super-solidus then sub-solidus)'
    assert recorded[0]['rtol'] == 1.0e-7, 'Super-solidus segment did not keep caller rtol'
    assert recorded[0]['atol'][0] * scales.state_scale[0] >= 1.0e-6

    assert recorded[1]['rtol'] == 1.0e-9, 'Sub-solidus segment did not tighten rtol to 1e-9'
    atol_phys = recorded[1]['atol'][0] * scales.state_scale[0]
    assert atol_phys == pytest.approx(1.0e-8), (
        'Sub-solidus segment did not set physical atol to 1e-8'
    )


@needs_cvode
@needs_eos
@pytest.mark.smoke
def test_rate_mode_subsolidus_segment_never_loosens_tighter_caller_tolerances(shared_eos):
    """Sub-solidus segments keep caller tolerances tighter than rtol 1e-9 and atol 1e-8."""
    s = _solver(shared_eos, 'rate', tol=1.0e-10, end_time=100.0)
    s._atol_sf = 1.0e-3
    S_sol = np.asarray(shared_eos.solidus_entropy(s._P_stag_flat)).ravel()
    s.set_initial_entropy(S_sol - 10.0)
    scales = s._build_nondim_scales()

    recorded = []

    def mock_solve_cvode(**kw):
        t = kw['start_time']
        rtol = kw.get('rtol')
        atol = kw.get('atol')
        y0 = kw.get('y0')
        recorded.append({'t': t, 'rtol': rtol, 'atol': atol, 'y0': y0})
        return OptimizeResult(
            t=np.array([t, kw['end_time']]),
            y=np.column_stack([y0, y0]),
            status=0,
            cvode_flag=0,
            nfev=1,
            cvode_nst=1,
            cvode_nfe=1,
        )

    s._solve_cvode = mock_solve_cvode
    s.solve()

    assert len(recorded) == 1, 'Expected one segment'
    assert recorded[0]['rtol'] == 1.0e-10, 'Sub-solidus segment loosened caller rtol from 1e-10'
    atol_phys = recorded[0]['atol'][0] * scales.state_scale[0]
    assert atol_phys == pytest.approx(1.0e-10), (
        'Sub-solidus segment loosened caller atol from 1e-10'
    )
