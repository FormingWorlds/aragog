"""Unit tests of the falling-crystal core model (``aragog.core.iron_snow``) on small columns.

The column is a set of shells from the centre with fixed masses. Each knot gives the freezing
composition of every shell; :func:`advance` moves the column to the fixed point of the rules at
that knot: the front step on the lowest liquid shell, the sweep from the top (crystallisation in
the mixed layer up to the first hot shell, zone shells on their freezing composition, rain that
melts in the nearest liquid below or joins the inner core), mixing, and the volume rule. The
tests check each rule on a column whose result follows by hand, the inversion of the liquidus,
and the refusals of the factory.
"""

from __future__ import annotations

import math

import jax
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aragog.core import iron_snow as snow
from aragog.core.alloy import AlloyLiquidus, eutectic
from aragog.core.melting import IronMeltingCurve
from aragog.core.module import build_core_module_budget

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

R_CMB, P_CMB = 3480e3, 136e9
PROFILE = dict(rho_cen=12500.0, length_scale=7200e3, alpha=1.35e-5, c_p=840.0)
FALL = {
    'melting_curve': 'alloy',
    'w_S': 0.02,
    'D_S': 0.0,
    'beta_S': 0.5,
    'latent_heat': 7.0e5,
    'freezing': 'fall',
}


def _make(params):
    return build_core_module_budget({**PROFILE, **params}, r_cmb=R_CMB, p_cmb_fallback=P_CMB)


def _column(mass, x0):
    """An all-liquid column of uniform composition ``x0``; potential rises to 0 at the top."""
    mass = np.asarray(mass, dtype=float)
    psi = -1.0e6 * np.arange(mass.size)[::-1].astype(float)
    return snow.Column(mass, psi, x0)


def _single_front(mass, x_on, sulfur):
    """Inner-core mass of the single front on shells: shells freeze from the centre while the
    mixed liquid above is below the freezing composition of the shell, the last one in part."""
    total, m_ic, q = float(np.sum(mass)), 0.0, 0.0
    for dm, f in zip(mass, x_on):
        if f <= 0.0 or sulfur / (total - m_ic) >= f:
            break
        m_ic = min(total - sulfur / f, q + dm)
        q += dm
        if m_ic < q:
            break
    return m_ic


def _invariants(col, s0, m0):
    """Each shell holds its mass, no liquid lies inside the inner core, and Fe and S close."""
    chi = np.clip(col.m_ic - (np.cumsum(col.mass) - col.mass), 0.0, col.mass)
    live = col.kind != snow.SOLID
    np.testing.assert_allclose(col.m[live] + chi[live], col.mass[live], rtol=0, atol=1e-12)
    assert np.all(col.m[~live] == 0.0) and np.all(col.s[~live] == 0.0)
    assert math.isclose(math.fsum(col.s), s0, rel_tol=1e-12)
    assert math.isclose(math.fsum(col.m) + col.m_ic, m0, rel_tol=1e-13)


@pytest.mark.physics_invariant
def test_front_inside_the_base_shell():
    """Liquid above the centre below its freezing composition there: the inner core takes only
    the iron that brings the mixed liquid to that composition, M - S / x_on[0], inside shell 0."""
    col = _column([1.0] * 6, 0.02)
    x_on = np.array([0.021, 0.0205, 0.020, 0.019, 0.018, 0.017])
    snow.advance(col, x_on)
    expected = 6.0 - 0.12 / 0.021
    assert col.m_ic == pytest.approx(expected, rel=1e-13)
    assert 0.0 < col.m_ic < 1.0  # inside the base shell, not a whole shell
    np.testing.assert_allclose(col.s / col.m, 0.021, rtol=1e-13)
    assert col.m_ic == pytest.approx(_single_front(col.mass, x_on, 0.12), rel=1e-13)
    _invariants(col, 0.12, 6.0)


@pytest.mark.physics_invariant
def test_front_freezes_whole_shells_then_part():
    """A large freezing composition at the centre freezes shell 0 whole; its sulfur goes to the
    liquid above, and shell 1 then freezes in part: inner core 1.2 of 6, liquid x = 0.025."""
    col = _column([1.0] * 6, 0.02)
    x_on = np.array([0.03, 0.025, 0.0205, 0.019, 0.018, 0.017])
    snow.advance(col, x_on)
    assert col.m_ic == pytest.approx(1.2, rel=1e-13)
    assert col.kind[0] == snow.SOLID and col.kind[1] == snow.LIQUID
    np.testing.assert_allclose(col.s[1:] / col.m[1:], 0.025, rtol=1e-13)
    # freezing only to the composition of shell 0 gives 2 shells
    assert abs(col.m_ic - (6.0 - 0.12 / 0.03)) > 0.5
    _invariants(col, 0.12, 6.0)


@pytest.mark.physics_invariant
def test_pure_iron_front_freezes_whole_shells():
    """Without a light element every shell below its melting point freezes whole, in order."""
    col = _column([1.0] * 5, 0.0)
    x_on = np.array([0.01, 0.004, 1e-6, 0.0, 0.0])
    snow.advance(col, x_on)
    assert col.m_ic == 3.0
    assert list(col.kind) == [snow.SOLID] * 3 + [snow.LIQUID] * 2
    _invariants(col, 0.0, 5.0)


def _strip_column():
    """Shell 0 is inner core, shell 1 a zone on its freezing composition 0.031, shells 2 to 6 a
    mixed layer at x = 0.02 whose freezing composition falls outward at shells 4 and 6."""
    col = _column([1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0], 0.02)
    col.kind[0], col.m[0], col.s[0], col.m_ic = snow.SOLID, 0.0, 0.0, 1.0
    col.kind[1], col.s[1] = snow.ZONE, 0.031 * col.m[1]
    x_on = np.array([0.05, 0.031, 0.030, 0.031, 0.025, 0.040, 0.035])
    return col, x_on


@pytest.mark.physics_invariant
def test_strip_goes_up_to_the_first_hot_shell():
    """The mixed layer loses iron until it reaches the highest freezing composition between its
    base and the first hot shell (0.031, shell 4 is hot), not the maximum of the whole layer
    (0.040 at shell 5). Its iron joins the inner core (no liquid below), and the zone liquid it
    displaces has the layer composition, so the fixed point is reached in 1 round."""
    col, x_on = _strip_column()
    s0, m0 = math.fsum(col.s), math.fsum(col.m) + col.m_ic
    snow.advance(col, x_on)
    np.testing.assert_allclose(col.s[2:] / col.m[2:], 0.031, rtol=0, atol=1e-13)
    assert col.m_ic == pytest.approx(1.0 + 5.0 - 0.1 / 0.031, rel=1e-13)
    whole_layer = 1.0 + 5.0 - 0.1 / 0.040  # the reading through the whole layer
    assert abs(col.m_ic - whole_layer) > 0.5
    assert col.kind[1] == snow.ZONE
    _invariants(col, s0, m0)


@pytest.mark.parametrize('x_on', [[0.0, 0.025, 0.025 - 2e-15], [0.0, 0.03, 0.02]])
def test_strip_through_liquid_above_the_melting_point_of_iron_stops(x_on):
    """Rule 2 would send the iron of the layer to the inner core through liquid above the melting
    point of pure iron (F = 0), where it melts: the advance stops with a message. A top shell
    on the same freezing composition makes zones instead, and the column stays liquid."""
    col = _column([1.0, 1.0, 1.0], 0.02)
    with pytest.raises(RuntimeError, match='melting point of iron'):
        snow.advance(col, np.asarray(x_on))
    col = _column([1.0, 1.0, 1.0], 0.02)
    snow.advance(col, np.array([0.0, 0.025, 0.025]))
    assert col.m_ic == 0.0 and list(col.kind) == [snow.LIQUID, snow.ZONE, snow.ZONE]


@pytest.mark.physics_invariant
def test_zone_shell_rains_into_the_liquid_below():
    """A cold shell whose freezing composition rises outward is a zone: it sheds iron to its
    freezing composition, and the iron melts and mixes in the nearest liquid below."""
    col = _column([1.0] * 4, 0.02)
    x_on = np.array([0.0, 0.0, 0.0, 0.025])  # only the top shell is cold; it rises outward
    snow.advance(col, x_on)
    assert col.kind[3] == snow.ZONE and col.m_ic == 0.0
    # the volume rule moves the excess of the liquid below up into the full zone shell, which
    # sheds iron again; at the fixed point it holds its mass at its freezing composition
    assert col.m[3] == pytest.approx(1.0, rel=1e-12)
    assert col.s[3] / col.m[3] == pytest.approx(0.025, rel=1e-9)
    np.testing.assert_allclose(col.s[:3] / col.m[:3], (0.08 - 0.025) / 3.0, rtol=1e-9)
    # a single round would leave the liquid below at 0.06 / 3.2
    assert abs(col.s[0] / col.m[0] - 0.06 / 3.2) > 1e-4
    _invariants(col, 0.08, 4.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x0', [0.0005, 0.005, 0.03])
@pytest.mark.parametrize('profile', ['bottom_up', 'top_down', 'middle'])
def test_rules_hold_over_many_knots(profile, x0):
    """Over 40 knots of three freezing profiles, each shell holds its mass, no liquid lies inside
    the inner core, Fe and S close to round-off, and the inner core shrinks by round-off at most
    (the start of each knot sets it to the mass less the liquid)."""
    n = 30
    r = (np.arange(n) + 0.5) / n
    shape = {'bottom_up': 1.4 - r, 'top_down': 0.4 + r, 'middle': 1.0 - 2.0 * (r - 0.55) ** 2}
    mass = 0.5 + r**2
    col = _column(mass, x0)
    s0, m0, last = math.fsum(col.s), math.fsum(col.m), 0.0
    for k in range(1, 41):
        snow.advance(col, x0 * (0.8 + 0.01 * k) * shape[profile] / shape[profile].max() * 1.3)
        _invariants(col, s0, m0)
        assert col.m_ic >= last - 1e-14 * m0
        last = col.m_ic


@pytest.mark.physics_invariant
def test_round_off_of_the_mass_balance_goes_into_the_inner_core():
    """Round-off in the masses of a long path would collect in the top shell, where the volume
    rule moves it, and break the shell-mass check there. Each knot sets the inner core to the
    core mass less the liquid, so a balance that is off by round-off closes at the next knot and
    every shell keeps its mass."""
    col, x_on = _strip_column()
    snow.advance(col, x_on)
    total = math.fsum(col.mass)
    col.m_ic += 4e-15 * total
    snow.advance(col, x_on)
    assert abs(math.fsum(col.m) + col.m_ic - total) <= 2.0 * np.spacing(total)
    live = col.kind != snow.SOLID
    fill = np.abs(col.m + col.solid() - col.mass)[live]
    assert fill.max() <= 2.0 * np.spacing(total)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drift', [-4e-15, 4e-15])
def test_round_off_of_the_liquid_spreads_over_the_live_shells(drift):
    """Round-off in the masses of a long path leaves the liquid short of its room, or above it,
    by a few ulp of the core mass, also before an inner core exists. The volume rule spreads a
    deficit over the live shells in proportion to their liquid, as it spreads a surplus, so on
    800 shells with cold zones on top no single shell misses its mass."""
    n = 800
    col = _column(np.ones(n), 0.02)
    x_on = np.full(n, 0.02)
    x_on[-10:] = 0.025
    col.m[0] += drift * math.fsum(col.mass)
    snow.advance(col, x_on)
    live = col.kind != snow.SOLID
    fill = np.abs(col.m + col.solid() - col.mass)[live]
    assert fill.max() <= 1e-14


@pytest.mark.physics_invariant
@settings(max_examples=30, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_the_volume_rule_keeps_the_liquid_mass_of_a_long_run(seed):
    """Iron that leaves the zones on top of a long liquid run melts in the run, and the volume
    rule lifts the same mass back into the zones. On 800 shells of uneven mass the liquid mass
    changes by no more than the round-off of one shell, and every shell is full again."""
    rng = np.random.default_rng(seed)
    n, k = 800, 10
    col = _column(rng.uniform(0.5, 2.0, n), 0.02)
    short = rng.uniform(0.0, 1e-3, k) * col.mass[-k:]
    col.kind[-k:] = snow.ZONE
    col.m[-k:] -= short
    col.s[-k:] = 0.025 * col.m[-k:]
    col.m[0] += math.fsum(short)
    before = col.m.copy()
    snow._displace(col)
    assert abs(math.fsum([*col.m, *(-before)])) <= 4.0 * np.spacing(col.mass.max())
    fill = np.abs(col.m + col.solid() - col.mass)
    assert fill.max() <= 2.0 * np.spacing(col.mass.max())


_NEAR_TIES = [
    (0.02000000000001, 0.02, 0.03, 0.03),
    (0.02, 0.019999999, 0.03, 0.03),
    (0.025, 0.02499999999999, 0.025, 0.03),
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('f', _NEAR_TIES)
def test_a_front_shell_that_is_almost_inner_core_settles(f):
    """Near a tie of F the front fills the centre shell up to a room of ~5e-8 of its mass. The
    iron that the front still moves there is below the round-off of the inner core, so the
    liquid of that shell keeps a deficit of a fraction of an ulp of the core mass; the rules
    must leave it there and reach their fixed point."""
    col = _column(np.ones(4), 0.02)
    snow.advance(col, np.array(f))
    assert (col.mass - col.solid())[0] < 1e-6


@pytest.mark.physics_invariant
@pytest.mark.parametrize('deficit', [1e-13, 1e-12, 3e-12])
def test_a_spread_deficit_next_to_a_full_front_shell_settles(deficit):
    """A deficit in the top zone spreads over the live shells, also over a front shell with a
    room of ~5e-8 of its mass. After 1 spread every shell holds its share of the deficit, so
    the spread does not act again and the passes settle."""
    f = np.array(_NEAR_TIES[1])
    col = _column(np.ones(4), 0.02)
    snow.advance(col, f)
    col.m[-1] -= deficit
    col.s[-1] = col.m[-1] * f[-1]
    s0 = math.fsum(col.s)
    snow._displace(col)
    live = col.kind != snow.SOLID
    gap = (col.mass - col.solid() - col.m)[live]
    assert gap.max() < 0.5 * deficit
    assert any(not snow._pass(col, f) for _ in range(10))
    assert abs(math.fsum(col.s) - s0) <= 1e-12 * s0


@pytest.mark.physics_invariant
def test_zones_over_hot_liquid_reach_their_fixed_point():
    """Zones over liquid that is hotter than its freezing composition shed iron that melts below,
    and the volume rule lifts liquid back into them, so the passes approach the fixed point only
    as 1 / n. The advance reaches it: the zones hold all the sulfur on their freezing
    composition, and 1 more advance at the same knot changes nothing."""
    f = np.array([0.0, 0.03, 0.03])
    col = _column([1.0, 1.0, 1.0], 0.02)
    snow.advance(col, f)
    np.testing.assert_allclose(col.s / col.m, [0.0, 0.03, 0.03], rtol=0.0, atol=1e-15)
    assert col.m_ic == 0.0
    again = col.copy()
    snow.advance(again, f)
    for name in ('m', 's', 'kind'):
        np.testing.assert_array_equal(getattr(again, name), getattr(col, name))


def test_column_refuses_bad_input():
    """A negative or non-finite shell mass, a composition outside [0, 1) and a potential of
    another length are refused before any state exists."""
    psi = np.zeros(3)
    for mass, x0 in (([1.0, -1.0, 1.0], 0.01), ([1.0, np.nan, 1.0], 0.01), ([1.0] * 3, 1.0)):
        with pytest.raises(ValueError):
            snow.Column(np.asarray(mass), psi, x0)
    with pytest.raises(ValueError, match='potential'):
        snow.Column(np.ones(3), np.zeros(4), 0.01)
    col = _column([1.0] * 3, 0.01)
    with pytest.raises(ValueError, match='shells'):
        snow.advance(col, np.zeros(4))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('p_gpa', [20.0, 60.0, 136.0, 250.0, 330.0])
def test_freezing_composition_inverts_the_liquidus(p_gpa):
    """At 5 pressures the freezing composition puts the Fe-S liquidus at the given temperature
    to 1e-9 K; it is 0 at and above the pure-iron melting point and the eutectic composition at
    the eutectic temperature, where it is marked as past the eutectic below that temperature."""
    curve = AlloyLiquidus({'S': 0.01})
    p = p_gpa * 1e9
    ps = np.full(7, p)  # array and scalar melting points can differ by 1 ulp: use the array
    t_fe = float(np.asarray(IronMeltingCurve.t_melt_pure(ps))[0])
    t_e, w_e = (float(np.asarray(v)[0]) for v in eutectic('S', ps))
    temps = np.array(
        [t_fe + 5.0, t_fe, t_fe - 1.0, 0.5 * (t_fe + t_e), t_e + 1.0, t_e, t_e - 1.0]
    )
    w, past = snow.freezing_composition(curve, ps, temps)
    assert w[0] == 0.0 and w[1] == 0.0 and not past[:2].any()
    t_back = np.array([float(curve.t_melt(p, {'S': float(x)})) for x in w[2:5]])
    np.testing.assert_allclose(t_back, temps[2:5], rtol=0, atol=1e-9)
    assert np.all(np.diff(w[1:6]) > 0)  # colder liquid needs more sulfur
    assert w[5] == pytest.approx(w_e, rel=1e-12) and not past[5]
    assert past[6] and w[6] == pytest.approx(w_e, rel=1e-12)


@pytest.mark.parametrize('extra', [{}, {'freezing': 'centre'}])
def test_default_and_centre_build_the_same_budget(extra):
    """The default and ``freezing = 'centre'`` build the present budget, leaf by leaf."""
    base = {'melting_curve': 'alloy', 'w_S': 0.02, 'D_S': 0.0, 'latent_heat': 7.0e5}
    a, b = _make(base), _make({**base, **extra})
    leaves_a, tree_a = jax.tree_util.tree_flatten(a)
    leaves_b, tree_b = jax.tree_util.tree_flatten(b)
    assert tree_a == tree_b and len(leaves_a) == len(leaves_b) > 0
    for x, y in zip(leaves_a, leaves_b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert getattr(b, 'snow', None) is None


def test_pure_iron_with_fall_builds_the_present_budget():
    """Pure iron with ``freezing = 'fall'`` takes the present model: the same leaves, the same
    rate to the bit, and no shell state."""
    plain = {'melting_curve': 'alloy', 'w_S': 0.0, 'latent_heat': 7.0e5}
    a = _make({**plain, 'D_S': 0.0})
    b = _make({**plain, 'freezing': 'fall', 'D_S': 0.0})
    for x, y in zip(jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for t in (5000.0, 4000.0):
        assert float(a.dtcmb_dt(t, 1e13)) == float(b.dtcmb_dt(t, 1e13))
    assert getattr(b, 'snow', None) is None


def test_fall_builds_the_shell_model():
    """``freezing = 'fall'`` with sulfur builds the shell model on the budget's structure."""
    budget = _make(FALL)
    shells = budget.snow
    assert shells.mass.size == snow.N_SHELLS
    assert math.isclose(
        shells.mass.sum(), float(budget.profiles.enclosed_mass(R_CMB)), rel_tol=1e-10
    )
    assert np.all(np.diff(shells.pressure) < 0) and np.all(np.diff(shells.potential) > 0)


@pytest.mark.parametrize(
    'change, words',
    [
        (
            {
                'melting_curve': 'iron',
                'w_S': None,
                'D_S': None,
                'beta_S': None,
                'light_element_fraction': 0.1,
                'depression': 1.2,
            },
            'alloy',
        ),
        ({'w_C': 0.01}, 'only S'),
        ({'w_Si': 0.03}, 'only S'),
        ({'w_S': None, 'w_O': 0.01, 'D_S': None, 'D_O': 0.0}, 'only S'),
        ({'D_S': None}, 'D_S = 0'),
        ({'D_S': 0.5}, 'D_S = 0'),
        ({'stratification': True, 'k_core': 40.0}, 'stratification'),
        ({'capacity_mode': 'legacy', 'legacy_rho_core': 1e4, 'legacy_tfac': 1.1}, 'legacy'),
        ({'latent_heat': None}, 'latent_heat'),
        ({'profile_source': 'paleos'}, 'gaussian'),
        ({'w_S': 0.2}, 'eutectic'),
    ],
)
def test_fall_refuses_what_step_one_does_not_model(change, words):
    """Each setting outside the falling-crystal model of this version is refused by name."""
    params = {k: v for k, v in {**FALL, **change}.items() if v is not None}
    with pytest.raises(ValueError, match=words):
        _make(params)


@settings(max_examples=40, deadline=None)
@given(
    value=st.one_of(
        st.booleans(),
        st.integers(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(max_size=8).filter(lambda s: s not in ('centre', 'fall')),
        st.lists(st.just('fall'), min_size=1, max_size=2),
    )
)
def test_freezing_key_refuses_other_values(value):
    """Any ``freezing`` value but 'centre' and 'fall' (a TOML boolean, a number, NaN, another
    string, a list) is refused with the key name."""
    with pytest.raises(ValueError, match='freezing'):
        _make({**FALL, 'freezing': value})


@settings(max_examples=30, deadline=None)
@given(
    value=st.one_of(
        st.booleans(),
        st.floats(max_value=0.0),
        st.just(float('nan')),
        st.just(float('inf')),
        st.just('7e5'),
    )
)
def test_fall_refuses_a_latent_heat_that_is_not_a_positive_number(value):
    """With 'fall' the latent heat must be a positive finite number, not a boolean or a string."""
    with pytest.raises(ValueError, match='latent_heat'):
        _make({**FALL, 'latent_heat': value})
