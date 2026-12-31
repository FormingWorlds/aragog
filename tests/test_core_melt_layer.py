"""Falling-crystal cores that warm: the inner core melts where pure iron melts (``iron_snow``).

Solid iron at radius ``r`` melts at the core temperature ``T*(r) = T_Fe(P(r)) / tau(r)``, with
``tau`` the adiabatic temperature over T_cmb. Below that temperature the crystals stay; above it
the inner core shrinks from its surface, its melt stays pure iron under the lighter liquid and
no shell changes its sulfur. So above the lowest temperature reached, ``t_min``, the core is a
function of its temperature, and the heat it has released is ``R(T, t_min) = R_path(t_min) -
L [m_ic(t_min) - m_ic(T, t_min)]``.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.integrate import quad
from scipy.optimize import OptimizeResult, brentq

from aragog.core import iron_snow as snow
from aragog.core.melting import IronMeltingCurve
from aragog.core.module import build_core_module_budget
from aragog.solver import cvode
from aragog.solver.energy_stream import ListSink
from tests.conftest import assert_figure_legend_below

pytestmark = pytest.mark.unit

L, BETA = 7.5e5, 0.8
EARTH = dict(
    rho_cen=13000.0, length_scale=8e6, alpha=1.3e-5, c_p=850.0, r_cmb=3480e3, p_cmb=136e9
)
SMALL = dict(rho_cen=7200.0, length_scale=4e6, alpha=4e-5, c_p=850.0, r_cmb=700e3, p_cmb=5e9)
# name: core, sulfur mass fraction, cooling below the first crystals [K]
CORES = {
    'earth_1': (EARTH, 0.01, 60.0),
    'earth_2': (EARTH, 0.02, 30.0),
    'small_10': (SMALL, 0.10, 60.0),
}


def _scaled(size):
    """A core between the small core (0) and the Earth core (1)."""
    return {k: SMALL[k] + size * (EARTH[k] - SMALL[k]) for k in EARTH}


def _budget(core, x0):
    cfg = dict(core)
    r_cmb, p_cmb = cfg.pop('r_cmb'), cfg.pop('p_cmb')
    cfg |= dict(melting_curve='alloy', w_S=x0, D_S=0.0, beta_S=BETA, latent_heat=L)
    cfg['freezing'] = 'fall'
    return build_core_module_budget(cfg, r_cmb=r_cmb, p_cmb_fallback=p_cmb)


def _state(budget, x0, n_shells=64, step=0.5):
    """Shell state on ``n_shells`` shells, as the solver builds it on 800."""
    shells = snow.SnowShells.from_profiles(
        budget.profiles, budget.melting_curve, n_shells=n_shells
    )
    budget.snow = shells
    return snow.CoreSnow(snow.SnowPath(shells, x0, latent_heat=L, beta=BETA, step=step))


def _call(budget, state, *temps):
    """1 solver call through the turning points ``temps`` [K]; returns the heat the core took."""
    state.start(temps[0])
    state.begin_call(temps[0])
    budget.snow_table = state.table()
    for t in temps[1:]:
        if t < state.t_min:
            state.root('turn', t)
            budget.snow_table = state.table()
    state.end_call(temps[-1])
    return budget.heat_change(temps[0], temps[-1] - temps[0])


@pytest.fixture(scope='module', params=sorted(CORES))
def frozen(request):
    """A core cooled from the liquid to the last knot of its cooling: budget, state, ``t_min``."""
    core, x0, drop = CORES[request.param]
    budget = _budget(core, x0)
    state = _state(budget, x0)
    t_min = state.path.t_first - drop
    _call(budget, state, state.path.t_first + 5.0, t_min)
    return SimpleNamespace(budget=budget, state=state, path=state.path, t_min=t_min, x0=x0)


def _again(f):
    """A new state at the lowest temperature of ``f`` on the same path."""
    state = snow.CoreSnow(f.path)
    _call(f.budget, state, f.path.t_first + 5.0, f.t_min)
    state.start(f.t_min)
    return state


def _t_star(profiles, r):
    """Core temperature [K] at which iron melts at radius ``r`` [m], from the profile functions."""
    t_fe = float(IronMeltingCurve.t_melt_pure(profiles.pressure(r)))
    return t_fe / float(profiles.adiabat(r, 1.0))


def _radius(profiles, mass):
    return brentq(
        lambda r: float(profiles.enclosed_mass(r)) - mass, 0.0, profiles.r_cmb, xtol=1e-6
    )


@pytest.mark.physics_invariant
def test_the_inner_core_melts_at_the_melting_point_of_iron_at_its_surface(frozen):
    """The temperature at which the inner core starts to melt is ``T_Fe(P(r_ic)) / tau(r_ic)``
    with ``r_ic`` from the enclosed mass of the profile: to 0.05 K on 64 shells and to 1e-3 K on
    800. The first crystals and the liquidus of the bulk are over 50 K below it."""
    p = frozen.budget.profiles
    mass, t_melt, shift = frozen.path.held(frozen.t_min)
    assert mass == frozen.path.inner_core_at(frozen.t_min) > 0.0 and shift == 0.0
    want = _t_star(p, _radius(p, mass))
    assert t_melt == pytest.approx(want, abs=0.05)
    fine = snow.SnowShells.from_profiles(p, frozen.budget.melting_curve)
    assert snow.MeltCurve(fine).temperature(mass) == pytest.approx(want, abs=1e-3)
    assert min(want - frozen.path.t_first, want - frozen.t_min) > 50.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_core_with_sulfur_melts_back_on_the_melting_point_of_iron(validation_plot):
    """An Earth core with 1 wt% S freezes for 60 K and warms until its inner core is gone. The
    solid stays, bit for bit, until pure iron melts at its surface. Above that it is the mass
    inside the radius where ``T_Fe(P(r)) = tau(r) T``, from the profile functions, to 1e-3 of
    the largest inner core, and the core takes ``C_sec dT`` and the latent heat of the melt, to
    1e-3. Without the latent heat it misses by over 10 %."""
    core, x0, drop = CORES['earth_1']
    budget = _budget(core, x0)
    p, state = budget.profiles, _state(budget, x0, n_shells=200)
    path, t_min = state.path, state.path.t_first - drop
    _call(budget, state, path.t_first + 5.0, t_min)
    held, t_melt, _ = path.held(t_min)
    total, t_full = float(p.enclosed_mass(p.r_cmb)), float(path.melt.t[-1])
    temps = np.r_[t_min, 0.5 * (t_min + t_melt), np.linspace(t_melt, t_full + 10.0, 14)]
    solid, heat = [held], [0.0]
    for a, b in zip(temps, temps[1:]):
        heat.append(heat[-1] + _call(budget, state, a, b))
        solid.append(state.result.inner_core)
    solid, heat = np.array(solid), np.array(heat)
    centre = _t_star(p, 1.0)
    want = [held if t <= t_melt else 0.0 for t in temps]
    for k in np.flatnonzero((temps > t_melt) & (temps < centre)):
        r = brentq(lambda x: _t_star(p, x) - temps[k], 1.0, p.r_cmb, xtol=1e-6)
        want[k] = float(p.enclosed_mass(r))
    want = np.array(want)
    assert np.all(solid[temps < t_melt] == held) and held > 0.05 * total and solid[-1] == 0.0
    assert np.abs(solid - want).max() <= 1e-3 * held
    secular = float(budget.secular_capacity()) * (temps - t_min)
    np.testing.assert_allclose(heat[1:], (secular + L * (held - want))[1:], rtol=1e-3)
    assert secular[-1] < 0.9 * heat[-1]

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(5.0, 6.4), sharex=True)
        fine = np.linspace(t_min, temps[-1], 120)
        warm = np.array([path.solid(t, t_min) for t in fine])
        on = path.knots >= t_min
        axes[0].plot(path.knots[on], path.inner_core[on] / total, '--', label='cooling')
        axes[0].plot(fine, warm / total, '-', label='warming')
        axes[0].plot(temps, want / total, 'o', mfc='none', label='profile functions')
        axes[0].set_ylabel('inner core / M')
        rate = float(budget.secular_capacity())
        axes[1].plot([], [])  # keeps the colour of each kind of line
        axes[1].plot(fine, (rate * (fine - t_min) + L * (held - warm)) / 1e28, '-')
        axes[1].plot(temps, (secular + L * (held - want)) / 1e28, 'o', mfc='none')
        axes[1].plot(temps[[0, -1]], secular[[0, -1]] / 1e28, ':', label='no latent heat')
        axes[1].set_ylabel(r'heat ($10^{28}$ J)')
        axes[1].set_xlabel(r'$T_\mathrm{cmb}$ (K)')
        handles, labels = axes[0].get_legend_handles_labels()
        more = axes[1].get_legend_handles_labels()
        fig.tight_layout(rect=(0.0, 0.1, 1.0, 1.0))
        fig.legend(
            handles + more[0],
            labels + more[1],
            loc='lower center',
            ncol=2,
            fontsize=8,
            frameon=False,
        )
        assert_figure_legend_below(fig)
        top, low = (ax.yaxis.label.get_window_extent() for ax in axes)
        assert not top.overlaps(low)
        return fig

    validation_plot(figure, 'core_melt_sulfur_cycle')


@pytest.mark.physics_invariant
def test_the_melting_curve_holds_the_profile_functions():
    """Each node of the curve is the closed form at a shell centre (relative 1e-9) with the mass
    below it, and the curve ends at the centre, where all iron melts, and at the CMB."""
    budget = _budget(EARTH, 0.01)
    p = budget.profiles
    shells = snow.SnowShells.from_profiles(p, budget.melting_curve, n_shells=64)
    melt = snow.MeltCurve(shells)
    rc = 0.5 * (shells.faces[1:] + shells.faces[:-1])
    assert melt.t.size == 66 and np.all(np.diff(melt.t) > 0.0) and np.all(np.diff(melt.m) < 0)
    want = [_t_star(p, r) for r in rc[::-1]]
    np.testing.assert_allclose(melt.t[1:-1], want, rtol=1e-9)
    mass = np.asarray(p.enclosed_mass(rc[::-1]))
    assert np.abs(melt.m[1:-1] - mass).max() < 2e-4 * melt.m[0]
    assert melt.m[-1] == 0.0 and melt.m[0] == pytest.approx(float(p.enclosed_mass(p.r_cmb)))
    assert melt.t[-1] == pytest.approx(_t_star(p, 1.0), abs=1e-3)
    assert melt.t[0] == pytest.approx(_t_star(p, p.r_cmb), abs=1.0)


@pytest.mark.physics_invariant
def test_the_window_closes_without_sulfur():
    """The window between the lowest temperature and the start of the melting is the depression
    of the liquidus: it falls with the sulfur to 0 within the step of the melting point over 1
    shell. For a trace the inner core freezes and melts on 1 curve, which the path and the
    melting curve interpolate to 0.02 K; where the path holds more, the melting curve shifts
    up, so the melting starts at the lowest temperature with no jump."""
    windows, shifts = [], []
    cores = [(EARTH, x0, 24.0) for x0 in (1e-2, 1e-3, 1e-4, 1e-7)]
    for core, x0, drop in [*cores, (_scaled(0.5), 1e-7, 10.0)]:
        budget = _budget(core, x0)
        path = _state(budget, x0).path
        for t_min in path.t_first - drop - 0.5 * np.arange(12.0):
            path.table(t_min, t_min, path.t_first)
            mass, t_melt, shift = path.held(t_min)
            assert mass > 0.0 and t_melt >= t_min and shift >= 0.0
            above = path.solid(np.nextafter(t_min, np.inf), t_min)
            assert above == pytest.approx(mass, rel=1e-9)
            k = int(np.searchsorted(-path.melt.m, -mass))
            step = path.melt.t[k] - path.melt.t[k - 1]
            assert shift < step
            shifts.append(shift)
        windows.append(t_melt - t_min)
    assert windows[:4] == sorted(windows[:4], reverse=True)
    assert windows[0] > 300.0 and max(windows[3:]) < step
    assert max(shifts[:48]) == 0.0 < max(shifts[48:]) < 0.02


@pytest.mark.physics_invariant
def test_the_heat_of_the_melt_branch_is_the_latent_heat_of_the_melt(frozen):
    """At a fixed lowest temperature ``Q - C_sec dT = -L dm_ic`` to 1e-12 between nodes of the
    melting curve, in both directions, with ``m_ic`` the mass inside the radius where iron melts
    (closed form, to 1e-3 on 64 shells). The gravitational term is 0."""
    f = frozen
    state, budget = _again(f), f.budget
    c_sec = float(budget.secular_capacity())
    _, t_melt, _ = f.path.held(f.t_min)
    nodes = f.path.melt.t[f.path.melt.t > t_melt]
    masses = f.path.melt.m[f.path.melt.t > t_melt]
    _call(budget, state, f.t_min, float(nodes[0]))
    j = nodes.size // 2
    up = _call(budget, state, float(nodes[0]), float(nodes[j]))
    content = budget.heat_content(float(nodes[j])) - budget.heat_content(float(nodes[0]))
    assert content == pytest.approx(up, rel=1e-9)
    down = _call(budget, state, float(nodes[j]), float(nodes[0]))
    phase = L * (masses[0] - masses[j])
    dt = float(nodes[j] - nodes[0])
    assert abs(up - c_sec * dt - phase) <= 1e-12 * abs(up) and phase > 0.05 * up
    assert down == pytest.approx(-up, rel=1e-12)
    p = budget.profiles
    r = brentq(lambda x: _t_star(p, x) - nodes[j], 1.0, p.r_cmb, xtol=1e-6)
    assert f.path.solid(nodes[j], f.t_min) == pytest.approx(float(p.enclosed_mass(r)), rel=1e-3)


@pytest.mark.physics_invariant
def test_two_calls_that_meet_on_the_melt_branch_take_the_heat_of_one(frozen):
    """A call takes the released heat of the shells at both of its ends, so 2 calls that meet
    half melted take the heat of 1 long call; with the released heat at the lowest temperature
    in place of the start, the second call would count the melt of the first again."""
    f = frozen
    _, t_melt, _ = f.path.held(f.t_min)
    t_full = float(f.path.melt.t[-1])
    meet, end = 0.5 * (t_melt + t_full), t_full + 5.0
    long = _call(f.budget, _again(f), f.t_min, end)
    state = _again(f)
    first = _call(f.budget, state, f.t_min, meet)
    second = _call(f.budget, state, meet, end)
    assert first + second == pytest.approx(long, rel=1e-12)
    # the melt of the first call is not small against the whole
    melted = L * (f.path.inner_core_at(f.t_min) - f.path.solid(meet, f.t_min))
    assert melted > 0.02 * long
    assert state.result.inner_core == 0.0


@pytest.mark.physics_invariant
def test_the_capacity_is_the_slope_of_the_heat_on_every_branch(frozen):
    """The capacity the core rate reads is positive on the path, between the lowest temperature
    and the melting, on the melting and in the liquid, and integrates to the heat the budget
    books over the 4 of them, so the solver and the ledger use 1 heat."""
    f = frozen
    state = _again(f)
    cap = lambda t: float(f.budget.effective_capacity(t))  # noqa: E731
    c_sec = float(f.budget.secular_capacity())
    _, t_melt, _ = f.path.held(f.t_min)
    t_full = float(f.path.melt.t[-1])
    cuts = np.r_[f.t_min, f.path.melt.t[f.path.melt.t > t_melt], t_full + 3.0]
    cuts = np.sort(np.r_[cuts, t_melt])
    total = _call(f.budget, state, f.t_min, float(cuts[-1]))
    values = [cap(t) for t in np.linspace(f.t_min - 20.0, t_full + 20.0, 200)]
    assert min(values) >= (1.0 - 1e-12) * c_sec > 0.0
    assert cap(0.5 * (f.t_min + t_melt)) == c_sec == cap(t_full + 1.0)
    assert cap(f.t_min - 0.1) > c_sec and cap(t_melt + 0.1) > 1.05 * c_sec
    parts = [quad(cap, a, b, epsrel=1e-10)[0] for a, b in zip(cuts, cuts[1:]) if b > a]
    assert math.fsum(parts) == pytest.approx(total, rel=1e-9)


@pytest.mark.physics_invariant
def test_a_full_cycle_leaves_the_gravitational_heat_of_the_layers(frozen):
    """From the liquid down to ``t_min`` and back to the same liquid temperature the core gives
    off ``G = beta (sum psi_i s_i - the same sum of the uniform liquid) > 0``: the latent heat
    returns, the sulfur stays layered because the melt does not mix. Warming and cooling again
    above ``t_min`` takes no net heat."""
    f = frozen
    shells = f.path.shells
    psi_s = []
    path = snow.SnowPath(shells, f.x0, latent_heat=L, beta=BETA, step=f.path.step)

    def layers(k, t, col):
        if np.any(col.kind == snow.ZONE):
            psi_s.append(math.fsum(col.psi * col.s))
            return
        # 1 liquid above the inner core, with all sulfur of the core
        room = col.mass - np.clip(path.inner_core[-1] - col.below, 0.0, col.mass)
        x = f.x0 * math.fsum(shells.mass) / math.fsum(room)
        psi_s.append(x * math.fsum(col.psi * room))

    path.extend(f.t_min, on_knot=layers)
    uniform = f.x0 * math.fsum(shells.potential * shells.mass)
    g = BETA * (psi_s[int(round((f.path.t_first - f.t_min) / f.path.step)) - 1] - uniform)
    top = float(f.path.melt.t[-1]) + 4.0
    state = snow.CoreSnow(f.path)
    down = _call(f.budget, state, top, f.t_min)
    solid = state.result.inner_core
    up = _call(f.budget, state, f.t_min, top)
    assert g > 0.0 and solid > 0.0 and state.result.inner_core == 0.0
    assert abs(down + up + g) <= 1e-12 * abs(up)
    c_dt = float(f.budget.secular_capacity()) * (top - f.t_min)
    assert up - c_dt == pytest.approx(L * solid, rel=1e-9)
    again = _call(f.budget, state, top, f.t_min) + _call(f.budget, state, f.t_min, top)
    assert abs(again) <= 1e-12 * up


@pytest.mark.physics_invariant
def test_the_heat_of_a_full_cycle_does_not_depend_on_the_latent_heat():
    """The core gives off as much latent heat on cooling as it takes on melting, also from a
    lowest temperature between 2 knots: twice the latent heat changes the heat that a full cycle
    leaves, the gravitational heat of the layers, by under 1e-9 of the latent heat."""
    budget, left = _budget(EARTH, 0.02), []
    shells = snow.SnowShells.from_profiles(budget.profiles, budget.melting_curve, n_shells=64)
    for latent in (L, 2.0 * L):
        path = snow.SnowPath(shells, 0.02, latent_heat=latent, beta=BETA, step=0.5)
        t_min = path.t_first - 6.75  # the first iron settles in this interval
        table = path.table(t_min, t_min, path.t_first)
        warm = float(path.melt.t[-1]) + 1.0
        left.append(float(table.heat(warm)) / shells.mass.sum())
        want = path.released_at(t_min) - latent * path.inner_core_at(t_min)
        assert left[-1] == pytest.approx(want / shells.mass.sum(), abs=1e-9 * latent)
    assert left[0] > 100.0 and left[1] == pytest.approx(left[0], abs=1e-9 * L)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('rise', [10.0, 100.0, 'window'])
def test_crystals_below_the_melting_point_stay(frozen, rise):
    """A core that warms by 10 K, 100 K or to 1 K below the melting of its inner core and cools
    back holds the same solid, bit for bit, at the turn and at the end; each leg takes
    ``C_sec dT``, in 1 call or in 2, and the cooling goes on along the same path."""
    f = frozen
    _, t_melt, _ = f.path.held(f.t_min)
    rise = t_melt - f.t_min - 1.0 if rise == 'window' else rise
    state = _again(f)
    before = (f.path.inner_core.copy(), f.path.moment.copy(), state.result)
    c_sec, top = float(f.budget.secular_capacity()), f.t_min + rise
    up = _call(f.budget, state, f.t_min, top)
    assert state.result.inner_core == before[2].inner_core > 0.0
    down = _call(f.budget, state, top, f.t_min)
    assert up == pytest.approx(c_sec * rise, rel=1e-12)
    assert down == pytest.approx(-c_sec * rise, rel=1e-12)
    assert state.result == before[2]
    np.testing.assert_array_equal(f.path.inner_core[: before[0].size], before[0])
    np.testing.assert_array_equal(f.path.moment[: before[1].size], before[1])
    one = _call(f.budget, _again(f), f.t_min, top, f.t_min)
    assert one == 0.0
    lower = _call(f.budget, state, f.t_min, f.t_min - 2.0)
    assert lower == _call(f.budget, _again(f), f.t_min, f.t_min - 2.0) < -2.0 * c_sec


@pytest.mark.physics_invariant
def test_the_melting_starts_at_its_temperature_and_not_below(frozen):
    """0.001 K below the melting temperature and at it the inner core is whole; 0.001 K above it
    has lost the mass of the melting curve over 0.001 K. No temperature stops the core, and a
    core lifted above the melting between 2 calls starts with the melted inner core."""
    f = frozen
    held, t_melt, _ = f.path.held(f.t_min)
    assert f.path.solid(t_melt - 1e-3, f.t_min) == held
    assert f.path.solid(t_melt, f.t_min) == pytest.approx(held, rel=1e-12)
    slope = float(f.path.melt.mass(t_melt + 5e-4, slope=True))
    lost = held - f.path.solid(t_melt + 1e-3, f.t_min)
    assert slope < 0.0 and lost == pytest.approx(-1e-3 * slope, rel=1e-3)
    state = _again(f)
    state.start(t_melt + 3.0)
    assert state.entry.t_min == f.t_min
    assert state.entry.inner_core == f.path.solid(t_melt + 3.0, f.t_min) < held
    _call(f.budget, state, t_melt + 3.0, f.path.melt.t[-1] + 500.0)
    assert state.result.inner_core == 0.0 and state.result.t_min == f.t_min


def test_a_warm_start_names_the_melting_and_the_missing_mixing_once(frozen, caplog):
    """The first start above the lowest temperature warns once, with the temperature at which
    the inner core starts to melt and the limit that no layer mixes."""
    state = _again(frozen)
    _, t_melt, _ = frozen.path.held(frozen.t_min)
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        _call(frozen.budget, state, frozen.t_min + 20.0, frozen.t_min + 30.0)
        _call(frozen.budget, state, frozen.t_min + 30.0, frozen.t_min + 40.0)
    notes = [r.getMessage() for r in caplog.records]
    assert len(notes) == 1
    assert '20.0 K' in notes[0] and f'{t_melt:.1f} K' in notes[0] and 'mix' in notes[0]


# T* rises 0.9 K from the centre and then falls; T* rises 36 K from the centre to the CMB
HALF, RISING = _scaled(0.7), {**SMALL, 'alpha': 1.2e-4}


@pytest.mark.parametrize(
    ('core', 'rise'), [(HALF, 0.85), (RISING, 36.55)], ids=['half', 'rising']
)
def test_the_solid_mass_is_the_iron_below_its_melting_point(core, rise):
    """Where ``T*(r)`` rises outward somewhere, the solid mass at ``T`` is still the mass of the
    iron with ``T*(r) > T``: against a sum over 20000 layers of the profile functions."""
    budget = _budget(core, 0.02)
    p = budget.profiles
    shells = snow.SnowShells.from_profiles(p, budget.melting_curve)
    melt = snow.MeltCurve(shells)
    r = np.linspace(0.0, p.r_cmb, 20001)
    below = np.array([float(m) for m in jax.vmap(p.enclosed_mass)(r)])
    star = np.asarray(jax.vmap(lambda x: IronMeltingCurve.t_melt_pure(p.pressure(x)))(r))
    star = star / np.asarray(jax.vmap(lambda x: p.adiabat(x, 1.0))(r))
    mid, dm = 0.5 * (star[1:] + star[:-1]), np.diff(below)
    assert star.max() - star[0] == pytest.approx(rise, abs=0.05)
    for t in np.linspace(star.min(), star.max(), 40)[1:-1]:
        assert float(melt.mass(t)) == pytest.approx(dm[mid > t].sum(), abs=2e-3 * below[-1])
    assert float(melt.mass(star.max() + 1e-3)) == 0.0


@pytest.fixture(scope='module', params=[(HALF, 40.0), (RISING, 60.0)], ids=['half', 'rising'])
def outward(request):
    """A core whose ``T*(r)`` rises outward somewhere, cooled until it has an inner core."""
    core, drop = request.param
    budget = _budget(core, 0.02)
    state = _state(budget, 0.02, step=1.0)
    t_min = state.path.t_first - drop
    _call(budget, state, state.path.t_first + 5.0, t_min)
    return SimpleNamespace(
        budget=budget, state=state, path=state.path, t_min=t_min, rising=core is RISING
    )


@pytest.mark.physics_invariant
def test_a_core_cools_and_melts_where_its_melting_point_rises_outward(outward):
    """Such a core grows its inner core on cooling as any other, and 1 call that melts it whole
    takes its latent heat and leaves the gravitational heat."""
    f = outward
    state, t_end = _again(f), float(f.path.melt.t[-1]) + 1.0
    held = f.state.result.inner_core
    assert held > 0.02 * f.path.shells.mass.sum()
    taken = _call(f.budget, state, f.t_min, t_end)
    secular = float(f.budget.secular_capacity()) * (t_end - f.t_min)
    assert taken == pytest.approx(secular + L * held, rel=1e-11)
    assert state.result.inner_core == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('alpha', 'drop'), [(9e-5, 20.0), (1.2e-4, 60.0)])
def test_the_iron_outside_the_inner_core_holds_no_iron_solid(alpha, drop):
    """Where ``T*(r)`` rises outward the inner core melts from its centre, over the range of
    ``T*`` inside it, while iron nearer to the CMB would still be solid. The solid is the iron
    of the inner core with ``T* > T``, against a sum over 20000 layers to 2e-3 of the core, and
    1 call to the highest ``T*`` inside takes ``C_sec dT`` and all its latent heat."""
    budget = _budget({**SMALL, 'alpha': alpha}, 0.02)
    p, state = budget.profiles, _state(budget, 0.02, n_shells=200)
    path, total = state.path, state.path.shells.mass.sum()
    t_min = path.t_first - drop
    _call(budget, state, path.t_first + 5.0, t_min)
    held, t_melt, shift = path.held(t_min)
    r = np.linspace(0.0, p.r_cmb, 20001)
    below = np.asarray(jax.vmap(p.enclosed_mass)(r))
    mid = 0.5 * (r[1:] + r[:-1])
    star = np.asarray(jax.vmap(lambda x: IronMeltingCurve.t_melt_pure(p.pressure(x)))(mid))
    star = star / np.asarray(jax.vmap(lambda x: p.adiabat(x, 1.0))(mid))
    inside = below[1:] <= held
    low, high = star[inside].min(), star[inside].max()
    assert held > 0.1 * total and shift == 0.0 and star.max() > high + 0.5 > low + 1.0
    assert t_melt == pytest.approx(low, abs=0.01)
    for t in np.linspace(low - 0.5, min(high, low + 4.9), 12):
        want = np.diff(below)[inside & (star > t)].sum()
        assert path.solid(t, t_min) == pytest.approx(want, abs=2e-3 * total)
    end = high + 0.02
    taken = _call(
        budget, _again(SimpleNamespace(budget=budget, path=path, t_min=t_min)), t_min, end
    )
    secular = float(budget.secular_capacity()) * (end - t_min)
    assert path.melt.t[-1] > end and taken == pytest.approx(secular + L * held, rel=1e-9)
    cap = lambda t: float(budget.effective_capacity(t))  # noqa: E731
    cuts = np.r_[t_min, path.melt.t[(path.melt.t > t_min) & (path.melt.t < end)], end]
    parts = [quad(cap, a, b, epsrel=1e-9)[0] for a, b in zip(cuts, cuts[1:])]
    assert math.fsum(parts) == pytest.approx(taken, rel=1e-6)


@pytest.mark.physics_invariant
def test_iron_beyond_a_minimum_of_the_melting_point_is_not_inner_core():
    """In a core whose ``T*`` falls outward to a minimum and rises again to the CMB, the solid of
    an inner core whose surface lies above, at or past the minimum is its own iron with ``T* >
    T``, to 5e-3 of the core. ``T*`` is linear in the mass between the nodes of 64 shells, each
    3e-2 of the core."""
    core = dict(rho_cen=9937.0, length_scale=5.5826e6, alpha=1.02e-5, c_p=850.0)
    budget = _budget({**core, 'r_cmb': 5.506e6, 'p_cmb': 1.28575e11}, 0.02)
    shells = snow.SnowShells.from_profiles(budget.profiles, budget.melting_curve, n_shells=64)
    whole = snow.MeltCurve(shells)
    inside, star, total = whole.inside, whole.star, shells.mass.sum()
    low = int(star.argmin())
    assert 50 < low < 63 and star[0] - 100.0 > star[-1] > star[low] + 2.0
    for k in range(low - 6, 64):
        held = inside[k - 1] + 0.99 * (inside[k] - inside[k - 1])
        x = np.r_[inside[:k], held]
        t_star = np.interp(x, inside, star)
        high, cold = np.maximum(t_star[1:], t_star[:-1]), np.minimum(t_star[1:], t_star[:-1])
        for t in np.linspace(t_star[-1] - 0.5, star[-1] + 0.5, 25):
            want = np.sum(np.diff(x) * np.clip((high - t) / (high - cold), 0.0, 1.0))
            got = min(held, float(whole.within(held).mass(t)))
            assert got == pytest.approx(want, abs=5e-3 * total)


_WARM_CENTRES = [
    dict(rho_cen=11778.0, length_scale=5.554e6, alpha=2.105e-5, r_cmb=4.397e6, p_cmb=2.021e10),
    dict(rho_cen=12290.0, length_scale=4.879e6, alpha=4.936e-5, r_cmb=2.180e6, p_cmb=5.000e9),
    dict(rho_cen=7200.0, length_scale=4e6, alpha=9e-5, r_cmb=700e3, p_cmb=5e9),
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core', _WARM_CENTRES)
def test_an_inner_core_starts_to_melt_at_its_coldest_iron(core):
    """Where ``T*`` rises outward an inner core starts to melt at the lowest ``T*`` inside it,
    for 1000 inner cores up to half of the core, and it is whole there and not 1 K above. Where
    ``T*`` is lowest at its surface the start lies between the 2 nodes next to it."""
    budget = _budget({**core, 'c_p': 850.0}, 0.02)
    shells = snow.SnowShells.from_profiles(budget.profiles, budget.melting_curve, n_shells=200)
    whole = snow.MeltCurve(shells)
    rises = int(whole.star.argmax())
    assert whole.star[rises] > whole.star[0] + 1.0
    for held in np.linspace(1e-3, 0.5, 1000) * shells.mass.sum():
        nodes = whole.star[whole.inside < held]
        surface = np.interp(held, whole.inside, whole.star)
        coldest = min(nodes.min(), surface)
        melt = whole.within(held)
        start = melt.temperature(held)
        if surface > coldest:
            assert start == coldest
        else:
            assert whole.star[nodes.size] - 1e-9 <= start <= nodes[-1] + 1e-9
        assert float(melt.mass(start)) == pytest.approx(held, rel=1e-9)
        if nodes.max() > coldest + 1.0:
            assert float(melt.mass(start + 1.0)) < held * (1.0 - 1e-6)


def test_a_call_that_ends_with_iron_far_above_its_melting_point_stops(outward):
    """The centre melts first in the core with a rise of 36 K, while the iron of the inner core
    nearer to its surface stays solid. A call can end with iron at the centre up to 5 K above
    its melting point; past that it stops with a ValueError that no caller takes for a failed
    solve. With a rise of 0.9 K no state is that far."""
    f = outward
    t_full, centre = float(f.path.melt.t[-1]), _t_star(f.budget.profiles, 0.0)
    state = _again(f)
    for t in np.linspace(f.t_min + 1.0, min(centre + 4.9, t_full), 20):
        _call(f.budget, state, state.result.t_core, t)
    if not f.rising:
        return
    assert 0.5 < state.result.inner_core / f.state.result.inner_core < 0.95
    with pytest.raises(snow.MeltOrderError, match=r'5\.1 K above its melting point') as stop:
        _call(f.budget, state, state.result.t_core, centre + 5.1)
    assert not isinstance(stop.value, RuntimeError)


def _resumed(f, saved, x0=None, **grid):
    """A new state for the core of ``f`` that takes ``saved``."""
    x0 = f.x0 if x0 is None else x0
    budget = f.budget if x0 == f.x0 else _budget(EARTH, x0)
    state = _state(budget, x0, **grid)
    state.restore(saved)
    return state


@pytest.mark.physics_invariant
@pytest.mark.parametrize('above', [0.0, 30.0, 'melt'])
def test_a_resumed_core_goes_on_as_the_core_that_did_not_stop(frozen, above):
    """The saved state survives JSON; a new core that takes it starts with the same solid and
    books the same next call, bit for bit, at the lowest temperature, above it and half
    melted. Without it a warm start holds no solid."""
    f = frozen
    _, t_melt, _ = f.path.held(f.t_min)
    t0 = f.t_min + above if above != 'melt' else 0.5 * (t_melt + float(f.path.melt.t[-1]))
    state = _again(f)
    _call(f.budget, state, f.t_min, t0)
    saved = json.loads(json.dumps(state.save()))
    want = _call(f.budget, state, t0, t0 + 1.0, f.t_min - 1.5)
    resumed = _resumed(f, saved)
    assert resumed.has_crystals
    got = _call(f.budget, resumed, t0, t0 + 1.0, f.t_min - 1.5)
    f.budget.snow = f.path.shells
    assert got == want and resumed.result == state.result
    if t0 >= f.path.t_first:
        new = snow.CoreSnow(f.path)
        new.start(t0)
        assert new.entry.inner_core == 0.0 < state.entry.inner_core


def test_a_resume_that_does_not_fit_its_core_stops():
    """A resume without a saved lowest temperature, with a value that is no finite number, or on
    another composition, core or grid stops with a ValueError, and so does one after the start."""
    x0 = 0.01
    budget = _budget(EARTH, x0)
    f = SimpleNamespace(budget=budget, x0=x0)
    state = _state(budget, x0)
    new = state.save()  # no crystals yet
    _call(budget, state, state.path.t_first + 1.0, state.path.t_first - 40.0)
    saved = state.save()
    assert _resumed(f, saved).save() == saved
    for bad in (None, {}, {k: v for k, v in saved.items() if k != 't_min'}, 5.0):
        with pytest.raises(ValueError, match='saved'):
            _resumed(f, bad)
    for value in (True, None, '4367', math.nan, math.inf, -math.inf, 0.0, -1.0):
        with pytest.raises(ValueError, match='t_min'):
            _resumed(f, {**saved, 't_min': value})
    with pytest.raises(ValueError, match='t_min'):
        _resumed(f, {**saved, 't_min': state.path.t_first + 1.0})
    for other in (dict(x0=0.0101), dict(n_shells=65)):
        with pytest.raises(ValueError, match='another core'):
            _resumed(f, saved, **other)
    for name in ('latent_heat', 'beta'):  # they act on the saved heat only once iron settles
        kept = dict(latent_heat=L, beta=BETA)
        path = snow.SnowPath(
            state.path.shells, x0, step=0.5, **{**kept, name: 0.5 * kept[name]}
        )
        with pytest.raises(ValueError, match=f'another core.*{name}'):
            snow.CoreSnow(path).restore(new)
    moved = SimpleNamespace(budget=_budget({**EARTH, 'alpha': 1.31e-5}, x0), x0=x0)
    with pytest.raises(ValueError, match='another core'):
        _resumed(moved, saved)
    with pytest.raises(ValueError, match='start'):
        state.restore(saved)


def test_a_call_with_too_many_crystal_events_stops(frozen):
    """Each crystal event starts a new part of the call inside the last one, so a call with more
    than 100 stops with a ValueError before Python ends it with a RecursionError, which is a
    RuntimeError that a caller takes for a failed solve and repeats."""
    state = _again(frozen)
    state.begin_call(frozen.t_min)
    for _ in range(100):
        state.root('turn', frozen.t_min)
    with pytest.raises(ValueError, match='100 crystal events') as stop:
        state.root('turn', frozen.t_min)
    assert not isinstance(stop.value, RuntimeError)


@pytest.mark.parametrize('bad', [math.nan, math.inf, -math.inf])
def test_a_start_at_a_temperature_that_is_not_finite_stops(frozen, bad):
    """A start needs a finite core temperature, at the first start and after a call."""
    for state in (snow.CoreSnow(frozen.path), _again(frozen)):
        entry = state.entry
        with pytest.raises(ValueError, match='finite'):
            state.start(bad)
        assert state.entry == entry


def test_a_call_that_fails_leaves_the_shells_of_its_start(frozen):
    """A call that ends with an error or a failed solve grew no crystals: the state, what a
    restart saves and the next start are those of its start, also after an earlier call from
    the same start that returned."""
    from aragog.solver.entropy_solver import EntropySolver

    state = _again(frozen)
    saved, low = state.save(), frozen.t_min - 3.0
    state.path.table(low - 60.0, low, frozen.t_min)
    state.begin_call(frozen.t_min)
    state.end_call(low)  # a call that returned
    state.begin_call(frozen.t_min)  # the caller repeats it from the same start, and it fails
    solver = EntropySolver.__new__(EntropySolver)
    solver.core_snow, solver._core_bc, solver.stop_early = state, 'core_module', True
    solver._solution, solver._final_extra_state = OptimizeResult(), lambda name: low
    solver._snow_end()
    assert state.result == state.entry and state.save() == saved


@pytest.mark.parametrize(
    'core_bc, shells, kept',
    [
        ('core_module', object(), 'start'),
        ('core_module', None, 'failed'),
        ('quasi_steady', object(), 'failed'),
    ],
)
def test_only_an_active_crystal_core_restores_the_solution_after_an_error(
    core_bc, shells, kept
):
    """For a plain RuntimeError without a lid, only an active crystal core restores
    the initial solution. An accepted state outside the EOS range has a separate rule.
    """
    from aragog.solver.entropy_solver import EntropySolver

    solver = EntropySolver.__new__(EntropySolver)
    solver.core_snow, solver._core_bc, solver._cmb_ledger_counts = shells, core_bc, {}
    solver._solution = 'start'

    def fail(_floor_discard, _start):
        solver._solution = 'failed'
        raise RuntimeError('the call failed')

    solver._solve_call = fail
    with pytest.raises(RuntimeError, match='the call failed'):
        solver.solve()
    assert solver._solution == kept


def _check_heat(core, flux, tol, source=0.0):
    """Check the change in core energy against production and outward heat over 1 yr.

    Parameters
    ----------
    core, flux, tol, source : float
        Energy change, outward heat, error scale and internal heat production, all in J.
    """
    from aragog.solver.entropy_solver import SECS_PER_YEAR, EntropySolver

    solver = EntropySolver.__new__(EntropySolver)
    solver.stop_early, solver._core_module_q_radio = False, source / SECS_PER_YEAR
    heat = dict(core=core, F_cmb=flux, core_tol=tol, F_cmb_step_avg=1.0)
    solver._solution = OptimizeResult(t=np.array([0.0, 1.0]), energy_integrals=heat)
    solver._check_core_heat()


@pytest.mark.parametrize(
    ('booked', 'scale'), [(math.inf, 0.0), (1.0, math.inf), (1.0, math.nan), (math.nan, 0.0)]
)
def test_a_core_heat_that_is_not_finite_does_not_close(booked, scale):
    """The check of the core heat stops on a heat or a tolerance that is not finite, and passes
    a finite call that closes."""
    _check_heat(1.0, -1.0, 0.0)
    with pytest.raises(snow.CoreHeatError, match='does not close'):
        _check_heat(booked, -2.0 if math.isinf(scale) else -1.0, scale)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('sign', [-1.0, 1.0])
def test_the_core_heat_closes_to_a_thousandth_of_the_heat_flows(sign):
    """A call can miss 0.1 % of the heat that crossed the core-mantle boundary and 10 times the
    error scale of the core temperature, in each direction, and stops above that."""
    flux = -4e28
    _check_heat(-flux * (1.0 + 0.9e-3 * sign), flux, 0.0)
    _check_heat(-flux * (1.0 + 2.9e-3 * sign), flux, 2e-4 * abs(flux))
    for miss, tol in ((1.1e-3, 0.0), (3.1e-3, 2e-4 * abs(flux))):
        with pytest.raises(snow.CoreHeatError, match='does not close'):
            _check_heat(-flux * (1.0 + miss * sign), flux, tol)


@pytest.mark.physics_invariant
def test_the_core_heat_limit_includes_production_and_loss():
    """Equal production and loss cancel in the energy balance. Their magnitudes add
    in the error limit, which permits a discrepancy of 0.2 % of either term.
    """
    produced = 4e28
    _check_heat(1.9e-3 * produced, produced, 0.0, source=produced)
    with pytest.raises(snow.CoreHeatError, match='does not close'):
        _check_heat(2.1e-3 * produced, produced, 0.0, source=produced)


# -- roots -----------------------------------------------------------------------------------


def _roots(temperature, rate, t_min, t_melt, held=1.0):
    table = SimpleNamespace(t_end=-1e3, t_last=-2e3, t_melt=t_melt, held=held)
    return snow.SnowRoots(SimpleNamespace(t_min=t_min), temperature, rate, lambda: table)


def _solve(roots, temp0, look):
    """CVODE on the rate of ``roots`` from ``temp0`` over 6 time units, with or without the look
    inside its steps."""

    def rhs(t, y, ydot):
        ydot[0] = roots.rate(t, y)
        return 0

    tol = {'rtol': 1e-3, 'atol': 1e-3}
    solver = cvode.CVODE(
        rhs, rootfn=roots.evaluate, nr_rootfns=roots.n_roots, linsolver='dense', **tol
    )
    assert solver.interpolate(0.0) is None  # no step yet
    roots.dense = solver.interpolate if look else None
    roots.arm(0.0, np.array([temp0]))
    return solver.solve([0.0, 6.0], np.array([temp0]))


@pytest.mark.parametrize(
    ('t_min', 't_melt', 'top', 'temp0', 'want', 'name'),
    [
        (-0.9, 50.0, 3.0, 8.0, 3.0 - math.sqrt(0.1), 'cross'),
        (-50.0, -0.9, 3.0, 8.0, 3.0 - math.sqrt(0.1), 'melt'),
        (8.0, 50.0, 0.0, 8.0, 0.0, 'cross'),
    ],
    ids=['dip_below_t_min', 'dip_below_t_melt', 'at_rest_at_t_min'],
)
@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_a_crossing_that_cvode_does_not_see_is_a_root(t_min, t_melt, top, temp0, want, name):
    """``T = (t - 3)^2 - 1`` dips below a limit at -0.9 inside 1 step that starts and ends above
    it, and ``T = 8 - t^2`` leaves the limit it starts on with the rate 0, for which CVODE
    switches the component off. Its own root search sees neither; the look inside the step gives
    the first crossing."""
    sign = 1.0 if top > 0.0 else -1.0
    roots = _roots(lambda y: float(y[0]), lambda t, y: 2.0 * sign * (t - top), t_min, t_melt)
    assert _solve(roots, temp0, False).flag == 0
    out = _solve(roots, temp0, True)
    t, y = float(out.roots.t[0]), out.roots.y[0]
    assert out.flag == 2 and roots.fired(t, y) == name
    assert t == pytest.approx(want, abs=5e-2)
    assert y[0] <= (t_melt if name == 'melt' else t_min) + 1e-9


@pytest.mark.parametrize('above', [True, False])
def test_the_melt_root_fires_on_the_side_it_leaves(above):
    """The melt component changes sign at the melting temperature; it fires when a segment that
    started above it is at or below it, and the reverse, and never without solid iron."""
    sign = 1.0 if above else -1.0
    roots = _roots(lambda y: y[0], lambda t, y: -sign, 0.0, 100.0)
    roots.arm(0.0, [100.0 + sign * 5.0])
    assert roots.components(0.0, [100.0 + sign * 5.0])[3] == sign * 5.0
    assert roots.fired(1.0, [100.0 + sign * 1.0]) is None
    assert roots.fired(1.0, [100.0]) == 'melt' == roots.fired(1.0, [100.0 - sign])
    roots.arm(1.0, [100.0])  # a segment that starts on the root goes on to the side of its rate
    assert roots.fired(1.5, [100.0 - sign * 1e-9]) is None
    assert roots.fired(2.0, [100.0 + sign * 1e-9]) == 'melt'
    none = _roots(lambda y: y[0], lambda t, y: -sign, 0.0, 100.0, held=0.0)
    none.arm(0.0, [100.0 + sign * 5.0])
    assert none.components(0.0, [100.0])[3] == 1.0
    assert none.fired(1.0, [100.0 - sign]) is None


def _turning_core(monkeypatch, turn):
    """A solver and the crystal roots of a core that cools below its lowest temperature until it
    turns at ``turn``, and the list of its crystal events; the state is ``(y, T_core)``."""
    from aragog.solver.entropy_solver import EntropySolver

    seen, solver = [], EntropySolver.__new__(EntropySolver)
    solver._core_bc, solver._cvode_output_points, solver._max_steps = 'core_module', 2, 10000
    solver._core_module_budget = SimpleNamespace(shell=None)
    monkeypatch.setattr(solver, '_set_snow_table', lambda: None)
    roots = _roots(lambda y: float(y[1]), lambda t, y: 2.0 * (t - turn), 5.0, 50.0, held=0.0)

    def root(name, t_core):
        seen.append(name)
        roots.snow.t_min = min(roots.snow.t_min, t_core)

    roots.snow.root, solver.core_snow = root, roots.snow
    return solver, roots, seen


@pytest.mark.parametrize('row', [0, 2, None])
@pytest.mark.parametrize('turn', [0.24, 0.25, 0.26])
@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_a_cap_or_the_lid_ends_a_call_at_a_crystal_event(monkeypatch, turn, row):
    """``dy/dt = 1`` with a limit at ``y = 0.25``, in a core that cools below its lowest
    temperature until it turns at ``turn``. The call goes on from a turn before the limit and
    ends at the limit, also when both roots fall on 1 time. A call that goes on there ends at 1,
    4 times the limit. ``row`` is the root component that fires: 0 and 2 are cap components, and
    None selects the surface lid."""

    def cap(t, y, g):
        g[:] = 1.0
        if row is not None:
            g[row] = 0.25 - y[0]
        return 0

    cap = SimpleNamespace(evaluate=cap, n_roots=3, binding_cap='phi', cap=0.25, phi0=0.0)
    solver, roots, seen = _turning_core(monkeypatch, turn)
    out = solver._solve_cvode(
        start_time=0.0,
        end_time=1.0,
        y0=np.array([0.0, 5.0]),
        atol=1e-9,
        rtol=1e-9,
        max_step=np.inf,
        rhs=lambda t, y: np.array([1.0, 2.0 * (t - turn)]),
        phi_cap_rootfn=cap,
        lid_rootfn=(lambda t, y: 0.25 - y[0]) if row is None else None,
        snow_roots=roots,
    )
    assert out.t[-1] == pytest.approx(0.25, abs=1e-9)
    assert out.y[0, -1] == pytest.approx(0.25, abs=1e-9)
    if row is None:
        assert out.lid_handover is True and not out.get('cap_fired')
    else:
        assert out.get('cap_fired') is True and out.cap_label == 'phi' and out.status == 0
    assert seen == (['turn'] if turn <= 0.25 else [])


@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_a_crystal_turn_at_a_segment_boundary_continues_the_call(monkeypatch):
    """The entropy rises from 1 at unit rate. The progress limit is half the distance
    to the solidus at 0.5. At t = 0.25 the core also turns from cooling to warming.
    The second segment must reach the end of the call.
    """
    from aragog.solver.entropy_solver import _PhaseBoundarySegmentRoot

    events_at_start = []

    def segment(y, inside):
        """End a segment when the entropy crosses half the distance to the nearer boundary."""
        events_at_start.append(tuple(seen))
        return _PhaseBoundarySegmentRoot(
            np.full(2, 3.0), np.full(2, 0.5), y, 0.01, inside, np.ones(2), 1
        )

    solver, roots, seen = _turning_core(monkeypatch, 0.25)
    # Both roots use the same entropy so round-off cannot put one before the other.
    roots.rate = lambda t, y: 2.0 * (y[0] - 1.25)
    out = solver._solve_cvode_segments(
        start_time=0.0,
        end_time=0.5,
        y0=np.array([1.0, 5.0]),
        h_at=lambda t, y: 0.125,
        roots_at=segment,
        t_ref=1.0,
        h_min=0.125,
        atol=1e-9,
        rtol=1e-9,
        rhs=lambda t, y: np.array([1.0, roots.rate(t, y)]),
        snow_roots=roots,
    )
    assert seen == ['turn'] and events_at_start == [(), ('turn',)]
    assert [name for _, name, _ in out.segments] == ['start', 'progress']
    assert out.segments[1][0] == pytest.approx(0.25, abs=1e-9)
    assert out.t[-1] == pytest.approx(0.5, abs=1e-9) and not out.get('cap_fired')


@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_the_solver_detects_cooling_from_rest_at_the_minimum(monkeypatch):
    """For T = 5 - t² the temperature leaves its minimum at zero rate. CVODE disables
    the root at the initial point, so only interpolation inside the step detects it.
    Inspect the first segment before a restart replaces its root flags.
    """
    solver, roots, seen = _turning_core(monkeypatch, 0.0)
    roots.rate = lambda t, y: -2.0 * t
    updates = []
    monkeypatch.setattr(solver, '_set_snow_table', lambda: updates.append(tuple(seen)))
    monkeypatch.setattr(solver, '_snow_join', lambda first, *args: first)
    out = solver._solve_cvode(
        start_time=0.0,
        end_time=1.0,
        y0=np.array([0.0, 5.0]),
        atol=1e-9,
        rtol=1e-9,
        max_step=np.inf,
        rhs=lambda t, y: np.array([0.0, -2.0 * t]),
        snow_roots=roots,
    )
    assert seen == ['cross']
    assert updates == [('cross',)]
    flags = out.cvode_roots[-roots.n_roots :]
    assert flags[roots.names.index('inside')] == -1


@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_a_crystal_event_at_the_end_of_a_call_completes_it(monkeypatch):
    """A call that ends at the time of its crystal event has covered its span: it returns as a
    complete call and not as one that its step cap, which never fires here, cut short."""

    def cap(t, y, g):
        g[0] = 1.0
        return 0

    cap = SimpleNamespace(evaluate=cap, n_roots=1, binding_cap='phi', cap=0.25, phi0=0.0)

    def call(end):
        solver, roots, seen = _turning_core(monkeypatch, 0.25)
        rhs, y0 = (lambda t, y: np.array([1.0, 2.0 * (t - 0.25)])), np.array([0.0, 5.0])
        kw = dict(atol=1e-9, rtol=1e-9, max_step=0.125, rhs=rhs, snow_roots=roots)
        span = dict(start_time=0.0, end_time=end, tspan=np.array([0.0, 0.1, end]))
        return solver._solve_cvode(y0=y0, phi_cap_rootfn=cap, **span, **kw), seen

    event = float(call(1.0)[0].t[2])
    out, seen = call(event)
    assert seen == ['turn'] and out.t[-1] == event == pytest.approx(0.25, abs=1e-9)
    assert out.status == 0 and out.cvode_flag == 0 and not out.get('cap_fired')


@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
def test_a_call_keeps_its_settings_after_a_crystal_event(monkeypatch):
    """The part after a crystal event gets every argument of ``_solve_cvode`` as the call had it;
    only its span, start state, outputs and ``join`` are its own: it writes the later outputs of
    the call, and the event once. An argument that the restart leaves out takes its default
    there, and nothing in the result shows it."""
    from aragog.solver.entropy_solver import EntropySolver

    solver, roots, seen = _turning_core(monkeypatch, 0.25)
    solve, parts = EntropySolver._solve_cvode, []

    def recorded(self, **kw):
        parts.append(kw)
        return solve(self, **kw)

    monkeypatch.setattr(EntropySolver, '_solve_cvode', recorded)

    def cap(t, y, g):
        g[0] = 1.0
        return 0

    call = dict(
        atol=1e-9,
        rtol=2e-9,
        max_step=0.125,
        rhs=lambda t, y: np.array([1.0, 2.0 * (t - 0.25)]),
        cvode_rhs_fn_override=None,
        cvode_jacfn=None,
        phi_cap_rootfn=cap,
        keep_points_before_root=True,
        lid_rootfn=lambda t, y: -1.0,
        nodes=ListSink(),
        snow_roots=roots,
        keep_high_order=True,
        temperature_scale=250.0,
    )
    span = dict(start_time=0.0, end_time=1.0, tspan=np.array([0.0, 0.1, 0.6, 1.0]))
    out = solver._solve_cvode(y0=np.array([0.0, 5.0]), **span, **call)
    assert seen == ['turn'] and len(parts) == 2 and parts[1].get('join') is True
    np.testing.assert_allclose(out.t, [0.0, 0.1, 0.25, 0.6, 1.0], rtol=0.0, atol=1e-9)
    own = {'start_time', 'end_time', 'y0', 'tspan', 'join'}
    names = set(inspect.signature(solve).parameters) - {'self'}
    assert set(call) == names - own, 'name the new argument here and in _snow_join'
    lost = [k for k in call if parts[1].get(k, 'left out') is not call[k]]
    assert not lost, f'the part after the event lost {lost}'
    solver, call['snow_roots'], _ = _turning_core(monkeypatch, 0.25)  # an output at the event
    call['keep_points_before_root'] = False
    again = solver._solve_cvode(y0=np.array([0.0, 5.0]), **{**span, 'tspan': out.t}, **call)
    np.testing.assert_array_equal(again.t, out.t)
    assert len(parts) == 4 and parts[-1]['keep_points_before_root'] is False
    assert parts[-1]['keep_high_order'] is True


# -- properties ------------------------------------------------------------------------------


@pytest.mark.physics_invariant
@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)
@given(
    size=st.floats(0.0, 1.0),
    log_x=st.floats(-6.0, -1.3),
    drop=st.floats(0.0, 25.0),
    turns=st.lists(st.floats(0.0, 1.3), min_size=1, max_size=4),
    cut=st.floats(0.01, 0.99),
)
def test_the_heat_of_a_core_does_not_depend_on_its_calls(size, log_x, drop, turns, cut):
    """For any sulfur, core size and history (cool below the first crystals, then turn at
    temperatures between ``t_min`` and past the full melting), split at any point: the calls
    add up to the change of ``R`` and the secular heat; the solid lies between 0 and the solid
    at ``t_min`` and never grows on warming; ``t_min`` never rises; the capacity is positive."""
    x0 = 10.0**log_x
    budget = _budget(_scaled(size), x0)
    state = _state(budget, x0, step=1.0)
    path = state.path
    t_min, top = path.t_first - drop, path.t_first + 3.0
    try:
        path.extend(t_min - snow.LOOKAHEAD - 2.0 * path.step)
    except snow._STOPS:
        if t_min <= path.knots[-2:][0]:  # the core reaches the stop itself
            return
    t_full = max(float(path.melt.t[-1]), path.t_first)
    temps = [top, t_min] + [t_min + u * (t_full - t_min) for u in turns]
    heat, low = [], state.path.t_first
    for a, b in zip(temps, temps[1:]):
        mid = a + cut * (b - a)
        heat += [_call(budget, state, a, mid), _call(budget, state, mid, b)]
        assert state.result.t_min <= low
        low = state.result.t_min
        assert float(budget.effective_capacity(b)) > 0.0
    held, t_melt, _ = path.held(low)
    end = temps[-1]
    solid = state.result.inner_core
    assert 0.0 <= solid <= held and t_melt >= low
    warm = [path.solid(t, low) for t in np.linspace(low, t_full + 5.0, 30)]
    assert np.all(np.diff(warm) <= 1e-12 * path.shells.mass.sum()) and warm[-1] == 0.0
    released = path.released_at(low) - L * (held - solid)
    want = float(budget.secular_capacity()) * (end - top) - released
    scale = sum(map(abs, heat)) + path.released_at(low)
    assert math.fsum(heat) == pytest.approx(want, abs=1e-11 * scale + 1e-9 * L)


@pytest.mark.physics_invariant
@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    size=st.floats(0.0, 1.0),
    steep=st.floats(1.0, 3.0),
    part=st.floats(1e-3, 1.0),
    at=st.lists(st.floats(0.0, 1.0), min_size=1, max_size=5),
)
def test_the_solid_of_an_inner_core_is_its_iron_below_the_melting_point(size, steep, part, at):
    """For any core size, expansivity up to 3 times that of the core, and inner core: the solid
    is the mass of the shells inside it with ``T* > T``, to the 2 shells that hold ``T`` and the
    surface. It is whole up to the start of the melting, 0 above the highest ``T*`` inside, and
    never grows with ``T``."""
    core = _scaled(size)
    budget = _budget({**core, 'alpha': steep * core['alpha']}, 0.02)
    shells = snow.SnowShells.from_profiles(budget.profiles, budget.melting_curve, n_shells=64)
    whole, total = snow.MeltCurve(shells), shells.mass.sum()
    held = part * total
    melt, star = whole.within(held), shells.t_iron / shells.ratio
    room = np.clip(held - np.r_[0.0, np.cumsum(shells.mass)[:-1]], 0.0, shells.mass)
    low, high = float(whole.t[0]), float(whole.t[-1])

    def solid(t):
        return min(held, float(melt.mass(t)))

    temps = sorted(low + u * (high - low) for u in at)
    for t in temps:
        near = np.sum(room[np.abs(star - t) <= np.abs(np.gradient(star))])
        slack = near + 2.0 * room.max()
        assert solid(t) == pytest.approx(room[star > t].sum(), abs=slack)
    assert np.all(np.diff([solid(t) for t in temps]) <= 1e-12 * total)
    t_melt = melt.temperature(held)
    assert solid(t_melt) == pytest.approx(held, rel=1e-9)
    top = float(np.max(whole.star[: int(np.searchsorted(whole.inside, held)) + 1]))
    assert solid(top + 1e-6) <= 1e-9 * total


_NOT_A_MARK = st.one_of(
    st.none(),
    st.booleans(),
    st.text(max_size=5),
    st.lists(st.floats(), max_size=2),
    st.sampled_from([math.nan, math.inf, -math.inf, 0.0, -0.0, -5e-324]),
    st.floats(max_value=0.0),
)


@settings(max_examples=60, deadline=None, derandomize=True)
@given(key=st.sampled_from(['t_min', 't_first', 'inner_core', 'released']), value=_NOT_A_MARK)
def test_a_saved_state_with_a_wrong_value_is_refused(key, value):
    """Any value that is not the finite positive number of the core stops the resume with a
    ValueError, whatever its type."""
    state = _saved_core()
    fresh = snow.CoreSnow(state.path)
    with pytest.raises(ValueError):
        fresh.restore({**state.save(), key: value})
    assert not fresh.has_crystals


_SAVED = []


def _saved_core():
    if not _SAVED:
        budget = _budget(EARTH, 0.01)
        state = _state(budget, 0.01, n_shells=32, step=1.0)
        _call(budget, state, state.path.t_first + 1.0, state.path.t_first - 40.0)
        _SAVED.append(state)
    return _SAVED[0]
