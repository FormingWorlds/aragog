"""The surface of a growing inner core between the shell centres of a falling-crystal core.

The rules of ``iron_snow`` freeze a shell at the freezing composition of its centre, so their
inner core grows in steps of 1 shell. The path takes the surface where the liquid on it is on its
liquidus, ``T_liq(P(r), x) = tau(r) T_cmb`` with ``x`` from the sulfur balance: the inner core and
the released heat are then smooth in the core temperature, and a solver step cannot miss the
latent heat of a shell. These tests need no table data.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq

from aragog.core import iron_snow as snow
from aragog.core.alloy import AlloyLiquidus
from aragog.core.module import build_core_module_budget
from aragog.core.profiles import GaussianCoreProfiles
from aragog.solver import cvode
from tests.test_core_melt_layer import EARTH, RISING, SMALL, _budget, _scaled, _state

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

R_CMB = 3480e3
LATENT, BETA = 7.0e5, 0.5
# the core of the solver tests: first crystals at the centre, freezing composition falls outward
CORE = dict(
    rho_cen=12500.0,
    length_scale=7200e3,
    alpha=1.35e-5,
    c_p=840.0,
    adiabat_mode='power_law',
)


def _path(x0, n_shells=100, step=0.5, p_cmb=300e9):
    profiles = GaussianCoreProfiles(r_cmb=R_CMB, p_cmb=p_cmb, **CORE)
    shells = snow.SnowShells.from_profiles(profiles, AlloyLiquidus({'S': x0}), n_shells)
    return profiles, snow.SnowPath(shells, x0, latent_heat=LATENT, beta=BETA, step=step)


def _centre(x0, p_cmb=300e9):
    """The budget of the model with an inner core at the centre and all sulfur in the liquid."""
    cfg = {**CORE, 'melting_curve': 'alloy', 'w_S': x0, 'D_S': 0.0, 'beta_S': BETA}
    cfg['latent_heat'] = LATENT
    return build_core_module_budget(cfg, r_cmb=R_CMB, p_cmb_fallback=p_cmb)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x0', [0.01, 1e-4])
def test_the_surface_of_the_inner_core_is_on_the_liquidus(x0):
    """At each knot the liquid that holds all sulfur of the core is on its liquidus at the surface
    of the inner core, from the profile functions and not from the shells: the mass agrees to
    3 % of a shell (the rules alone miss it by up to half a shell)."""
    profiles, path = _path(x0)
    liquidus, total = AlloyLiquidus({'S': x0}), float(path.shells.mass.sum())
    rules = [0.0]
    path.extend(path.t_first - 30.0, lambda k, t, col: rules.append(col.m_ic))

    def excess(r, t):
        x = x0 * total / (total - float(profiles.enclosed_mass(r)))
        return float(liquidus.t_melt(profiles.pressure(r), {'S': x})) - float(
            profiles.adiabat(r, t)
        )

    missed = []
    for k in range(6, len(path.knots), 6):
        r = brentq(excess, 0.0, 0.9 * R_CMB, args=(path.knots[k],), xtol=1e-3)
        i = int(np.searchsorted(path.shells.faces, r)) - 1
        want = float(profiles.enclosed_mass(r))
        missed.append(
            [(m - want) / path.shells.mass[i] for m in (path.inner_core[k], rules[k])]
        )
    missed = np.abs(missed)
    assert missed[:, 0].max() < 0.03 and missed[:, 1].max() > 0.3


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x0', [0.0, 0.01])
def test_the_released_heat_is_that_of_the_centre_model(x0):
    """Where all iron freezes on the inner core, the heat is the latent and gravitational heat of
    the model with 1 front on the continuous profile, and the difference falls with the square
    of the shell width (the heat of the rules is off by up to half a shell of latent heat)."""
    centre, miss = _centre(x0), []
    for n in (50, 100):
        _, path = _path(x0, n)
        path.extend(path.t_first - 40.0)
        t = path.knots[[20, 40, 60, 79]]
        taken = np.array([-centre.heat_change(path.t_first, v - path.t_first) for v in t])
        want = taken - float(centre.secular_capacity()) * (path.t_first - t)
        miss.append(np.abs(path.released[[20, 40, 60, 79]] / want - 1.0).max())
    assert miss[1] < 5e-3 and miss[0] / miss[1] > 3.0


@pytest.mark.physics_invariant
def test_the_released_heat_has_no_pulses():
    """The heat capacity of the freezing iron changes by under 20 % from 1 knot to the next
    once the inner core holds 10 shells; that of the rules falls to 0 between 2 shells."""
    _, path = _path(3e-3)
    rules = [0.0]
    path.extend(path.t_first - 40.0, lambda k, t, col: rules.append(col.m_ic))
    first = int(np.argmax(path.inner_core > path.shells.mass[:10].sum()))
    d = np.diff(path.released)[first:]
    assert d.size > 40 and np.abs(np.diff(d) / d[1:]).max() < 0.2
    assert np.diff(rules)[first:].min() < 1e-9 * d.max() / LATENT


@pytest.mark.physics_invariant
@pytest.mark.skipif(not cvode.available(), reason='sundials4py is not installed')
@pytest.mark.parametrize('calls', [1, 5])
@pytest.mark.parametrize(('x0', 'drop'), [(1e-2, 48.0), (3e-3, 58.0), (1e-4, 58.0)])
def test_a_core_that_loses_heat_fast_books_all_of_it(x0, drop, calls):
    """CVODE on ``C(T) dT/dt = -q`` alone, with ``q`` the heat of cooling ``drop`` [K]: 1 call
    and 5 calls end at that temperature, and the heat of each call is ``q`` times its time to
    1e-4."""
    _, path = _path(x0, 200, 0.125)
    secular = float(_centre(x0).secular_capacity())
    t = path.t_first
    path.extend(t - drop - 1.0)
    heat = secular * drop + path.released_at(t - drop)
    table = path.table(t - drop - 10.0, t, t)
    temps = [t]
    for _ in range(calls):

        def rhs(_, y, ydot):
            ydot[0] = -heat / (secular + float(table.capacity(temps[-1] + y[0])))
            return 0

        solver = cvode.CVODE(rhs, rtol=1e-6, atol=1e-6, order=2, linsolver='dense')
        out = solver.solve([0.0, 1.0 / calls], np.zeros(1))
        assert out.flag == 0
        temps.append(temps[-1] + float(out.values.y[-1, 0]))
        a, b = temps[-2:]
        booked = secular * (a - b) + float(table.released(b)) - float(table.released(a))
        assert booked == pytest.approx(heat / calls, rel=1e-4)
    assert temps[-1] == pytest.approx(t - drop, abs=5e-3)


@pytest.mark.physics_invariant
@settings(
    max_examples=30,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)
@given(size=st.floats(0.0, 1.0), log_x=st.floats(-8.0, -1.3), n=st.sampled_from([12, 25, 50]))
def test_the_surface_stays_within_half_a_shell_of_the_rules(size, log_x, n):
    """For any core size, sulfur and shell count: the inner core never shrinks on cooling, its
    radius lies within half a shell width of that of the rules (both lie on the same side of
    the 2 shell centres around the front), and its heat never falls."""
    x0 = 10.0**log_x
    path = _state(_budget(_scaled(size), x0), x0, n_shells=n, step=1.0).path
    shells, far = path.shells, []

    def check(k, t, col):
        far.append(shells.radius_of(path.inner_core[-1]) - shells.radius_of(col.m_ic))

    try:
        path.extend(path.t_first - 40.0, check)
    except snow._STOPS:
        pass
    if not far:
        return
    assert np.abs(far).max() <= (0.5 + 1e-6) * shells.faces[1]
    assert np.all(np.diff(path.inner_core) >= 0.0)
    assert np.all(np.diff(path.released) >= -1e-12 * path.released[-1])


@pytest.mark.physics_invariant
def test_a_knot_below_the_last_inner_core_keeps_it():
    """The inner core does not shrink on cooling: a knot whose surface lies 0.1 % below the inner
    core of the last knot takes the mass of that knot, and one 0.1 % above it its own."""
    path = _path(0.01)[1]
    path.extend(path.t_first - 20.0)
    t, own = path.knots[-1], path.inner_core[-1]
    f = path.shells.x_freeze(t)
    assert path._surface(t, path._col, f)[0] == own > 0.0
    for last, want in ((0.999 * own, own), (1.001 * own, 1.001 * own)):
        path._inner[-1] = last
        assert path._surface(t, path._col, f)[0] == want


@pytest.mark.physics_invariant
def test_a_front_under_zones_keeps_the_inner_core_of_the_rules():
    """Where the freezing composition rises outward the liquid above the front holds zones, whose
    sulfur sets the inner core: it is that of the rules bit for bit, and grows with no steps."""
    path = _state(_budget(RISING, 0.02), 0.02, step=1.0).path
    rules = [0.0]
    path.extend(path.t_first - 60.0, lambda k, t, col: rules.append(col.m_ic))
    np.testing.assert_array_equal(path.inner_core, rules)
    assert rules[-1] > 0.1 * path.shells.mass.sum()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core', [EARTH, SMALL], ids=['earth', 'small'])
def test_the_sulfur_of_the_smooth_front_closes(core):
    """The moment of the sulfur at each knot is that of a column whose liquid run on the inner
    core fills its room at 1 composition: for a core of 1 potential it is the potential times the
    sulfur, so moving the surface moves no sulfur in or out."""
    x0 = 0.005
    path = _state(_budget(core, x0), x0, step=1.0).path
    path.shells.potential = np.full_like(path.shells.potential, 2.5e7)
    path._col.psi = path.shells.potential
    path.extend(path.t_first - 30.0)
    assert path.inner_core[-1] > 0.0
    want = 2.5e7 * x0 * math.fsum(path.shells.mass)
    np.testing.assert_allclose(path.moment[1:], want, rtol=1e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('limit', ['density', 'eutectic'])
def test_the_liquid_on_the_smooth_surface_keeps_the_limits(limit):
    """Between shell centres the smooth inner core can be larger than that of the rules, so its
    liquid is richer: ``x0 M / (M - m_ic)`` for a core whose liquid is 1 mixed run. A limit that
    lies between the 2 compositions of a knot stops the path before that knot."""
    x0, rules = 0.01, []

    def liquid(k, t, col):
        assert np.all(col.kind[col.kind != snow.SOLID] == snow.LIQUID)
        rules.append(col.s.max() / col.m[np.argmax(col.s)])

    free = _path(x0)[1]
    free.extend(free.t_first - 60.0, on_knot=liquid)
    total = free.shells.mass.sum()
    smooth = x0 * total / (total - free.inner_core[1:])
    gap = smooth - np.maximum.accumulate(rules)
    before = np.maximum.accumulate(np.r_[0.0, smooth[:-1]])
    k = int(np.argmax(gap * (smooth > before)))
    bound = max(rules[k], before[k])
    assert smooth[k] - bound > 1e-6
    bound = 0.5 * (bound + smooth[k])
    path, stop = _path(x0)[1], snow.EutecticError
    if limit == 'density':
        stop = snow.DensityFactorError
        path = snow.SnowPath(
            path.shells,
            x0,
            latent_heat=LATENT,
            beta=(1.0 - snow.LIN_FACTOR_MIN) / bound,
            step=0.5,
        )
    else:
        path.shells.x_eutectic = np.full_like(path.shells.x_eutectic, bound)
    with pytest.raises(stop):
        path.extend(path.t_first - 60.0)
    assert path.knots.size == k + 1  # knot 0 and the k knots before the limit
    np.testing.assert_array_equal(path.inner_core, free.inner_core[: k + 1])
