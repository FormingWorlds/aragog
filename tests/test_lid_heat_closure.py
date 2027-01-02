"""Heat closure of the lid profile and the choice between its open and closed surface."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest

from aragog import surface_lid as sl
from aragog.lid_balance import SurfaceLaw, heat_fault, held_surface, profile_surface
from tests.test_entropy_solver_bc_dispatch_smoke import needs_eos

BASE, K = 1515.0, 4.0  # lid base temperature [K], conductivity [W/m/K]
DEPTH = 130.0  # lid thickness [m]
HEAT = -2.063e6  # lid heat per volume, relative to the base [J/m³]
HV = sl.LidEnthalpy.linear(3300.0, 1250.0, BASE, 0.0)
# a thick lid over strongly heated melt, with a cover that can stay open or closed
LAW = SurfaceLaw(1.0, 0.0272, 200.0, -6.0, 0.0, 360.0, 1.0, 200.0)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _solve(heat, seed, side=0, law=LAW):
    """Surface, balance and relative heat residual of the lid with ``heat`` [J/m³]."""
    surf, out = profile_surface(law, DEPTH, DEPTH * heat, BASE, K, HV, side, seed)
    got = HV.profile_heat(surf.s, BASE - max(sl.LID_DT_MIN, out.drop), BASE)
    return surf, out, got / heat - 1.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [1.0, 1.08, 1.3, 1.7])
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
def test_only_the_open_surface_holds_the_heat(scale, seed):
    """No closed lid has this heat, so each initial cover gives the same open surface."""
    surf, out, miss = _solve(scale * HEAT, seed)
    assert abs(miss) < 1.0e-9
    assert surf.clipped == 0
    assert out.side == -1 and out.margin > 0.0
    assert out.w < 1.0e-6
    closed = _solve(scale * HEAT, 1.0, side=1)
    assert closed[1].margin < 0.0  # the held closed surface lies beyond its fold


@pytest.mark.physics_invariant
def test_initial_cover_decides_between_two_surfaces():
    """Both surfaces hold this heat, so the saved cover selects one of them."""
    heat = 1.9 * HEAT
    low, high = _solve(heat, 0.0), _solve(heat, 1.0)
    for surf, out, miss in (low, high):
        assert abs(miss) < 1.0e-9
        assert surf.clipped == 0
        assert out.margin > 0.0
    assert low[1].w < 1.0e-6 and high[1].w > 0.999
    assert high[1].drop > 4.0 * low[1].drop
    for _, out, _ in (low, high):  # a restart from the saved cover returns the same surface
        assert _solve(heat, out.w)[1].w == pytest.approx(out.w, rel=1.0e-12, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 1.0])
def test_a_call_start_takes_a_surface_of_unknown_heat_last(monkeypatch, seed):
    """Both surfaces hold this heat, but the heat of the one with the saved cover is not finite,
    as beyond the range of the material table. The call starts with the other one."""
    heat = 1.9 * HEAT
    assert _solve(heat, seed)[1].w == pytest.approx(seed, abs=1.0e-3)

    def fault(held, wanted, clipped, w):
        return np.nan if abs(w - seed) < 0.5 else heat_fault(held, wanted, clipped, w)

    monkeypatch.setattr('aragog.lid_balance.heat_fault', fault)
    assert _solve(heat, seed)[1].w == pytest.approx(1.0 - seed, abs=1.0e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [2.2, 5.0])
@pytest.mark.parametrize('seed', [0.0, 1.0])
def test_only_the_closed_surface_holds_the_heat(scale, seed):
    """An open surface near the base temperature cannot hold the heat of a cold lid."""
    surf, out, miss = _solve(scale * HEAT, seed)
    assert abs(miss) < 1.0e-9
    assert surf.clipped == 0
    assert out.side == 1 and out.margin > 0.0
    assert out.w > 0.999
    assert _solve(scale * HEAT, 0.0, side=-1)[0].clipped == -1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
def test_a_closed_lid_beside_warm_melt_keeps_its_heat(seed):
    """The melt 8 K above the base would lose 800 times the flux that the atmosphere takes, so
    the open surface is the warmer one of 2. It cannot hold the heat of the lid."""
    law = LAW._replace(flux=2.0, slope=0.0, offset=0.0, excess=8.0)
    drop = law.flux * DEPTH / (K * sl.shape(1.0)[0])  # a closed lid conducts the flux alone
    heat = HV.profile_heat(1.0, BASE - drop, BASE)
    surf, out, miss = _solve(heat, seed, law=law)
    assert abs(miss) < 1.0e-9 and surf.clipped == 0
    assert out.side == 1 and out.margin > 0.0 and out.w > 0.999
    assert [surf.s, out.drop] == pytest.approx([1.0, drop], rel=1.0e-6)
    assert _solve(heat, 0.0, side=-1, law=law)[0].clipped == -1
    w, found, left = _compiled(law, DEPTH, heat, out.side)
    np.testing.assert_allclose([w[0], found[0]], [out.w, out.drop], rtol=1.0e-9)
    assert abs(left[0]) < 1.0e-9


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
@pytest.mark.parametrize('floor', [1.0, 0.99])
def test_a_remnant_of_the_call_before_goes_on_beside_a_closed_lid(floor, seed):
    """Only the closed surface holds the heat of this lid. A new remnant never wins against it.
    One of the call before keeps its open cover, unless a floor weight of 0.99 leaves a cover of
    0.01, where the solver refuses a remnant. The compiled lid has the same cover and surface."""
    law = LAW._replace(flux=2.0, slope=0.0, offset=0.0, excess=8.0, floor=floor)
    heat = HV.profile_heat(1.0, BASE - law.flux * DEPTH / K, BASE)
    for remnant in (0.0, 1.0e6):
        surf, out = profile_surface(law, DEPTH, DEPTH * heat, BASE, K, HV, 0, seed, remnant)
        goes_on = remnant > 0.0 and floor == 1.0 and seed == 0.0
        assert (out.side, surf.clipped) == ((-1, -1) if goes_on else (1, 0))
        assert out.margin > 0.0 and (out.w < 1.0e-3 if goes_on else out.w > 0.999)
        w, drop, _ = _compiled(law, DEPTH, heat, out.side)
        np.testing.assert_allclose(w, out.w, rtol=1.0e-8, atol=1.0e-12)
        np.testing.assert_allclose(drop, out.drop, rtol=1.0e-8)
    opened = held_surface(law, DEPTH, DEPTH * heat, BASE, K, HV, -1)[1]
    assert opened.margin > 0.0 and opened.w == pytest.approx(1.0 - floor, abs=1.0e-6)


def _evaluation(heat, seed, side=0):
    """The accepted lid evaluation with this heat, as the solver hands it to the check."""
    surf, out, _ = _solve(heat, seed, side)
    return SimpleNamespace(
        delta=DEPTH,
        E=DEPTH * heat,
        T_b=BASE,
        surf=surf,
        surface=out,
        law=LAW,
        rates=SimpleNamespace(w=out.w),
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 1.0])
def test_check_refuses_a_profile_without_the_stored_heat(seed):
    """The error names the state and the size of the miss, at low and at high cover."""
    from aragog.lid_balance import HEAT_RTOL, check_heat

    ev = _evaluation(1.9 * HEAT, seed)
    check_heat(ev, HV)
    ev.E *= 1.0 + 0.5 * HEAT_RTOL
    check_heat(ev, HV)
    ev.E *= 1.0 + HEAT_RTOL
    with pytest.raises(RuntimeError, match=r'heat .*by 764\.\d+ J/m².*thickness 130 m'):
        check_heat(ev, HV)
    ev.E = np.nan
    with pytest.raises(RuntimeError, match='misses the stored heat'):
        check_heat(ev, HV)
    ev.surface = None  # a prescribed surface has its own limits
    check_heat(ev, HV)


@pytest.mark.physics_invariant
def test_check_admits_the_cold_remnant_below_open_melt():
    """No open profile holds this heat. Up to a cover of 0.001 the lid passes, and the check
    returns the heat outside the profile."""
    from aragog.lid_balance import check_heat

    ev = _evaluation(5.0 * HEAT, 0.0, side=-1)
    assert ev.surf.clipped == -1 and ev.surface.w < 1.0e-9
    profile = DEPTH * HV.profile_heat(ev.surf.s, ev.surf.profile_top, BASE)
    for cover in (0.0, 0.0009):
        ev.surface = ev.surface._replace(w=cover)
        assert check_heat(ev, HV) == pytest.approx(profile - ev.E, rel=1.0e-9)
    assert profile - ev.E > 0.1 * abs(ev.E)
    ev.surface = ev.surface._replace(w=0.0011)
    with pytest.raises(RuntimeError, match='misses the stored heat'):
        check_heat(ev, HV)
    assert check_heat(_evaluation(HEAT, 0.0), HV) == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'cover, sign',
    [
        (0.0, -1.0),
        (0.0009, -1.0),
        (np.nextafter(0.001, 0.0), -1.0),
        (0.001, -1.0),
        (np.nextafter(0.001, 1.0), 1.0),
        (0.0011, 1.0),
        (1.0, 1.0),
    ],
)
def test_sign_of_the_heat_miss_tells_a_remnant_from_a_fault(cover, sign):
    """Both codes admit a miss only for a lid at the bound of its shape and with little cover.
    A lid without stored heat has a miss like any other."""
    jnp = pytest.importorskip('jax.numpy')
    from aragog.lid_balance import HEAT_RTOL, heat_fault

    for xp in (np, jnp):
        assert float(heat_fault(-1.0e6, -4.0e6, -1, cover, xp)) == sign * 3.0e6
        assert float(heat_fault(-1.0e6, -4.0e6, 0, cover, xp)) == 3.0e6
        assert float(heat_fault(-4.0e6, -1.0e6, 1, cover, xp)) == 3.0e6  # too warm a lid
        assert float(heat_fault(-1.0e6, 0.0, -1, cover, xp)) == sign * 1.0e6
        assert float(heat_fault(0.0, 0.0, -1, cover, xp)) == 0.0
        assert float(heat_fault(-1.0e6 * (1 + 0.9 * HEAT_RTOL), -1.0e6, -1, cover, xp)) == 0.0
        assert not float(heat_fault(np.nan, -4.0e6, -1, cover, xp)) <= 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('beyond', [0.0, 5.0e-7])
@pytest.mark.parametrize('seed', [0.05, 1.0])
def test_a_profile_at_the_bound_of_its_shape_holds_the_heat(beyond, seed):
    """The closed lid holds its coldest heat exactly at the bound, and one just beyond the bound
    within the tolerance. The open surface misses 96 % of it, also when the saved cover is low."""
    from aragog.lid_balance import balance

    law = LAW._replace(floor=0.95)
    slope = max(sl.shape(sl.LID_SHAPE_MIN)[0], sl.LID_SLOPE_MIN)
    closed = balance(law, K * slope / DEPTH, 1)
    heat = HV.profile_heat(sl.LID_SHAPE_MIN, BASE - closed.drop, BASE) * (1.0 + beyond)
    surf, out, miss = _solve(heat, seed, law=law)
    assert out.margin > 0.0 and out.w > 0.999 and abs(miss) < 1.0e-6
    assert abs(_solve(heat, 0.0, side=-1, law=law)[2]) > 0.9
    w, drop, left = _compiled(law, DEPTH, heat, out.side)
    np.testing.assert_allclose([w[0], drop[0]], [out.w, out.drop], rtol=1.0e-9)
    assert abs(left[0]) < 1.0e-6


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('drift', [0.0, 3.0e-3, -0.2, np.nan])
def test_compiled_ledger_refuses_a_profile_without_the_stored_heat(monkeypatch, drift):
    """Shift the solved shape and read the miss from the ledger of the accepted nodes."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl
    from tests import test_lid_balance as balance

    s, y = balance._at_cover(balance.column.__wrapped__(), 0.4, 0.04)
    s._dSdt_single(0.0, y)
    args = balance._top_args(s, y)
    original = jl._balance_surface

    def perturb(*values):
        """Return another profile than the one that holds the heat."""
        surf, *rest = original(*values)
        return (*surf[:3], surf[3] + drift, *surf[4:]), *rest

    monkeypatch.setattr(jl, '_balance_surface', perturb)
    fault = float(jax.jit(lambda *v: jl.lid_top(*v, check=True))(*args)[5][2])
    d, E, base = y[-2], y[-1], args[7]
    if drift == 0.0:
        assert fault == 0.0
    elif np.isnan(drift):
        assert not np.isfinite(fault)
    else:
        surf = s._lid_last.surf
        got = s._lid_hv.profile_heat(surf.s + drift, surf.profile_top, base)
        assert fault == pytest.approx(abs(d * got - E), rel=1.0e-5)  # [J/m²]


@cache
def _compiled_lid():
    """One compiled lid on a held branch: cover, drop and relative heat miss."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl

    @jax.jit
    def one(table, law, side, depth, heat, base):
        """Surface of a lid of ``depth`` [m] with ``heat`` [J/m³]."""
        lp = SimpleNamespace(k=K, side=side, e=table)
        surf, w, *_ = jl._balance_surface(lp, law, depth, depth * heat, base)
        top = jax.numpy.minimum(surf[0], base - sl.LID_DT_MIN)
        return w, base - surf[0], jl.profile_heat(table, surf[3], top, base) / heat - 1.0

    return one


def _compiled(law, depths, heats, sides, base=BASE):
    """Cover, drop and relative heat miss of the compiled lid at each thickness and heat."""
    one = _compiled_lid()
    from aragog.jax import surface_lid as jl

    T = np.linspace(base - 1200.0, base + 50.0, 400)
    hv = sl.LidEnthalpy.linear(3300.0, 1250.0, base, 0.0)
    table = jl.enthalpy(sl.LidEnthalpy.table(T, hv.H(T), np.full(T.size, 3300.0)))
    law = SurfaceLaw(*map(float, law))
    rows = np.broadcast(np.atleast_1d(depths), heats, sides)
    got = [one(table, law, int(side), float(d), float(q), base) for d, q, side in rows]
    return np.array(got, dtype=float).T


# 2 laws whose high or low cover ends at a fold and jumps to the only other cover near by
JUMPS = [
    (
        SurfaceLaw(169.2279, 0.0, 199.09063, 225.1313, 0.0, 2533.4895, 0.62622335, 200.0),
        0.097453916,
        np.linspace(-1.3e6, -1.1e6, 21),
    ),
    (
        SurfaceLaw(
            200.14334, 0.17652553, 1.9461347, 446.43132, 0.0, 0.26094174, 0.312897, 200.0
        ),
        7.8722313,
        np.array([-6.5809237e8]),
    ),
]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 1.0])
@pytest.mark.parametrize('law, depth, heats', JUMPS, ids=['high', 'low'])
def test_a_call_start_never_takes_the_jump_behind_a_fold(law, depth, heats, seed):
    """Behind its fold a held cover jumps to another one, and the search for the shape can stop
    at this jump with up to 22 % of the heat missing. The other branch holds the heat."""
    base = 1500.0
    hv = sl.LidEnthalpy.linear(3300.0, 1250.0, base, 0.0)
    found = []
    for heat in heats:
        surf, out = profile_surface(law, depth, depth * heat, base, K, hv, 0, seed)
        assert out.margin > 0.0
        assert hv.profile_heat(surf.s, surf.profile_top, base) == pytest.approx(heat, rel=1e-9)
        found.append((out.w, out.side))
    covers, sides = zip(*found, strict=True)
    w, _, miss = _compiled(law, depth, heats, sides, base)
    np.testing.assert_allclose(w, covers, rtol=1.0e-7)
    assert np.abs(miss).max() < 1.0e-9


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope', [0.0, 55.0])
def test_a_closing_surface_needs_a_drop_below_50_kelvin(slope):
    """A lid at rest below an open surface is 0.5 K colder than its base on average. The warmest
    profile of a closed lid is colder than its base by 1 % of its drop, so it holds this heat only
    up to a drop of 50 K, where the loss is 50 K times the sum of the skin and the slope."""
    depth, skin = 0.01, 200.0
    heat = HV.profile_heat(0.0, BASE - sl.LID_DT_MIN, BASE)
    for drop, clipped in ((49.0, 0), (51.0, 1)):
        law = SurfaceLaw(drop * (skin + slope), slope, skin, 0.0, 100.0, 0.0, 1.0, 400.0)
        surf, out = held_surface(law, depth, depth * heat, BASE, K, HV, 1)
        assert out.w == 1.0
        assert out.drop == pytest.approx(drop, rel=1e-12)
        assert surf.clipped == clipped
        profile = HV.profile_heat(surf.s, surf.profile_top, BASE)
        refused = float(heat_fault(profile, heat, surf.clipped, out.w)) > 0.0
        assert refused == bool(clipped)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope, limit', [(0.0, '10000'), (2.0, '10100')])
def test_error_names_the_loss_that_closes_the_surface_too_fast(slope, limit):
    """A lid at rest whose cover jumps to closed under a loss above 50 K times the skin and the
    slope: the error gives this loss at the base temperature and the limit. A lid that is too warm
    under a small loss, a cold lid, and one on the open side get no such sentence."""
    from aragog.lid_balance import LidFluxError, check_heat

    depth, skin, offset = 0.01, 200.0, 30.0
    rest = HV.profile_heat(0.0, BASE - sl.LID_DT_MIN, BASE)

    def error(drop, heat, clipped=1, side=1):
        """Message for a closed lid with this drop [K] and heat [J/m³]."""
        # the flux of the law belongs to a reference 30 K colder than the base
        law = SurfaceLaw(
            drop * (skin + slope) - slope * offset, slope, skin, offset, 100.0, 0.0, 1.0, 400.0
        )
        surf, out = held_surface(law, depth, depth * heat, BASE, K, HV, 1)
        assert surf.clipped == 1
        surf, out = replace(surf, clipped=clipped), out._replace(side=side)
        ev = SimpleNamespace(
            delta=depth, E=depth * heat, T_b=BASE, surf=surf, surface=out, law=law
        )
        with pytest.raises(LidFluxError, match='misses the stored heat') as caught:
            check_heat(ev, HV)
        return str(caught.value)

    loss = 60.0 * (skin + slope)
    text = error(60.0, rest)
    assert f'would lose {loss:.5g} W/m² at the base temperature' in text
    assert f'the largest loss is about {limit} W/m²' in text
    assert 'constant heat capacity' in text
    assert 'at the base temperature' not in error(40.0, 0.1 * rest)
    assert 'at the base temperature' not in error(60.0, rest, clipped=-1)
    assert 'at the base temperature' not in error(60.0, rest, side=-1)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'depth, slope, passes, refused, limit, conductance',
    [
        (2.0, 0.0, 6300.0, (6500.0, 12000.0), '6366.2', '127.32'),
        (2.0, 10.0, 6800.0, (6900.0, 12000.0), '6866.2', '127.32'),
        (5.0, 0.0, 2500.0, (2600.0, 12000.0), '2546.5', '50.93'),
    ],
)
def test_error_of_a_thick_lid_names_the_limit_of_its_conductance(
    depth, slope, passes, refused, limit, conductance
):
    """The warmest profile has a top slope of 63.66, so a lid thicker than 1.27 m conducts less
    than the skin of 200 W/m²/K. The error names the loss and the limit that the check applies,
    50 K (63.66 k/d + F'), not the 10,000 W/m² of a thin lid."""
    from aragog.lid_balance import LidFluxError, check_heat

    heat = depth * HV.profile_heat(0.0, BASE - sl.LID_DT_MIN, BASE)

    def closed(loss):
        """Evaluation of a lid at rest that closes under this loss at the base temperature."""
        law = SurfaceLaw(loss, slope, 200.0, 0.0, 0.0, 0.0, 1.0, 400.0)
        surf, out = held_surface(law, depth, heat, BASE, K, HV, 1)
        return SimpleNamespace(delta=depth, E=heat, T_b=BASE, surf=surf, surface=out, law=law)

    assert check_heat(closed(passes), HV) == 0.0
    for loss in refused:
        with pytest.raises(LidFluxError, match='misses the stored heat') as caught:
            check_heat(closed(loss), HV)
        assert f'would lose {loss:.5g} W/m² at the base temperature' in str(caught.value)
        assert f'the largest loss is about {limit} W/m²' in str(caught.value)
        parts = f'lid conductance {conductance} and the slope {slope:.5g} W/m²/K'
        assert parts in str(caught.value)
    still = closed(0.0)  # no loss, so no drop: a lid warmer than its base gets no such sentence
    assert still.surface.drop == 0.0
    still.E *= -1.0
    still.surf = replace(still.surf, clipped=1)
    refusal = pytest.raises(LidFluxError, match='misses the stored heat')
    with np.errstate(all='raise'), refusal as caught:
        check_heat(still, HV)
    assert 'at the base temperature' not in str(caught.value)


@needs_eos
def test_solver_hands_the_line_of_its_atmosphere_to_the_check():
    """The error for a refused lid of the solver names its surface temperature, the loss of its own
    line at the lid base, and the limit from its own skin and slope."""
    from aragog.lid_balance import LidFluxError, check_heat
    from tests import test_lid_balance as balance

    flux = 60000.0
    s, y = _bare_melt(balance.column.__wrapped__(), flux)
    ev = s._lid_last
    assert ev.law[:3] == pytest.approx((flux, ev.law.slope, 200.0), rel=1e-12)
    loss = flux + ev.law.slope * (ev.T_b - s._lid_held_surface())
    assert loss > 1.2 * flux
    closed = replace(ev, surf=replace(ev.surf, clipped=1), surface=ev.surface._replace(side=1))
    with pytest.raises(LidFluxError, match='misses the stored heat') as caught:
        check_heat(replace(closed, E=0.5 * ev.E), s._lid_hv)
    assert f'lose {loss:.5g} W/m² at the base' in str(caught.value)
    assert f'lid surface {ev.surf.T_s:.2f} K' in str(caught.value)
    assert f'the largest loss is about {50.0 * (200.0 + ev.law.slope):.5g} W/m²' in str(
        caught.value
    )


@pytest.mark.physics_invariant
def test_check_names_a_cold_lid_that_opens_in_part():
    """Above a cover of 0.001 a cold lid on the open side has its own error class. A cold closed
    lid and a lid warmer than every profile have the general one."""
    from aragog.lid_balance import LidFluxError, check_heat
    from aragog.solver.entropy_solver import PartialLidError

    cold = _evaluation(5.0 * HEAT, 0.0, side=-1)
    warm = _evaluation(-0.1 * HEAT, 0.0, side=-1)
    assert (cold.surf.clipped, warm.surf.clipped) == (-1, 1)
    for ev, side, cover, error in (
        (cold, -1, 0.0011, PartialLidError),
        (cold, -1, 0.7, PartialLidError),
        (cold, 1, 0.9999, LidFluxError),
        (warm, -1, 0.0011, LidFluxError),
    ):
        ev.surface = ev.surface._replace(w=cover, side=side)
        with pytest.raises(LidFluxError, match='misses the stored heat') as caught:
            check_heat(ev, HV)
        assert caught.type is error


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
@pytest.mark.parametrize(
    'law, depth, heat',
    [
        (SurfaceLaw(0.147, 0.0, 200.0, 259.4, 0.0, 1.83, 1.0, 200.0), 68.6, -5.02e8),
        (SurfaceLaw(8.58, 5.0, 200.0, 376.3, 100.0, 19.98, 1.0, 4.0), 0.856, -2.54e9),
    ],
    ids=['held flux', 'sloped flux'],
)
def test_a_call_start_takes_the_remnant_before_a_refused_closed_lid(law, depth, heat, seed):
    """Both covers are stable, and none holds the heat of the cold lid. The closed one is refused
    and the open one leaves an admitted remnant, so each saved cover gives the open one, and the
    compiled lid has the same cover, surface and heat outside its profile on that branch."""

    def fault(side):
        """Heat fault of the lid on one branch [J/m³]."""
        surf, out = held_surface(law, depth, depth * heat, BASE, K, HV, side)
        held = HV.profile_heat(surf.s, surf.profile_top, BASE)
        assert out.margin > 0.0 and surf.T_s > 0.0
        return float(heat_fault(held, heat, surf.clipped, out.w))

    assert fault(1) > 1.0e8 and fault(-1) < -4.0e8
    _, out = profile_surface(law, depth, depth * heat, BASE, K, HV, 0, seed)
    assert out.side == -1 and out.w < 1.0e-6
    w, drop, miss = _compiled(law, depth, heat, out.side)
    np.testing.assert_allclose(w, out.w, rtol=1.0e-8, atol=1.0e-12)
    np.testing.assert_allclose(drop, out.drop, rtol=1.0e-8)
    np.testing.assert_allclose(miss * heat, -fault(-1), rtol=1.0e-8)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 1.0])
def test_a_call_start_never_takes_a_surface_below_absolute_zero(seed):
    """A held flux of 8000 W/m² over a lid of 80 m has 2 stable covers that hold the heat. The
    closed one needs a surface at -1100 K, so the open one is taken from each saved cover."""
    law = SurfaceLaw(8000.0, 0.0, 200.0, 0.0, 0.0, 30000.0, 1.0, 200.0)
    heat = float(HV.H(BASE - 30.0))
    closed, out = profile_surface(law, 80.0, 80.0 * heat, BASE, K, HV, 1, seed)
    assert closed.T_s < -1000.0 and out.margin > 0.0
    surf, out = profile_surface(law, 80.0, 80.0 * heat, BASE, K, HV, 0, seed)
    assert out.side == -1 and out.margin > 0.0
    assert surf.T_s == pytest.approx(BASE - 8000.0 / 200.0, abs=1.0)
    assert HV.profile_heat(surf.s, surf.profile_top, BASE) == pytest.approx(heat, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('slopes', [(1.0, 1.0e4), (1.0e4, 1.0), (1.0, 1.0)])
def test_root_search_reaches_its_tolerance_at_a_kink(slopes):
    """A rise with a kink next to the root, where a fixed number of steps ends early."""
    jnp = pytest.importorskip('jax.numpy')
    from aragog.jax.surface_lid import _bracket_root

    def rise(x):
        """Increasing function with its root at 0.3 + 1e-4 and its kink at 0.3."""
        x = x - 0.3
        value = jnp.where(x < 0.0, slopes[0] * x, slopes[1] * x)
        return value - 1.0e-4 * slopes[1]

    lo, hi = jnp.asarray(-1.0), jnp.asarray(2.0)
    root = _bracket_root(rise, lo, hi, rise(lo), rise(hi), 1.0e-4 * slopes[1])
    assert abs(float(rise(root))) <= 1.0e-12 * 1.0e-4 * slopes[1]
    assert float(root) == pytest.approx(0.3001, abs=1.0e-15)


@pytest.mark.physics_invariant
def test_compiled_search_converges_where_the_minimum_drop_ends():
    """The heat has a kink in the shape where the drop leaves 1 K, close to the solution."""
    flux = 1.95
    law = SurfaceLaw(flux, 0.0, 200.0, 0.0, 0.0, 0.0, 1.0, 200.0)
    shapes = np.linspace(0.002, 0.008, 60)
    depths, heats = [], []
    for s in shapes:
        for drop in (1.0 + 1.0e-6, 1.0 + 1.0e-5, 1.0 + 1.0e-4):
            depths.append(K * sl.shape(s)[0] * drop / flux)
            heats.append(HV.profile_heat(s, BASE - drop, BASE))
    w, drop, miss = _compiled(law, depths, heats, 1)
    assert np.all(w == 1.0)
    assert np.abs(miss).max() < 1.0e-12
    np.testing.assert_allclose(
        drop, np.tile([1.0 + 1.0e-6, 1.0 + 1.0e-5, 1.0 + 1.0e-4], 60), rtol=1.0e-9
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
def test_both_codes_have_the_same_cover_on_the_branch_of_a_call_start(seed):
    """The heats belong to the open surface alone, to both and to the closed one alone."""
    heats = HEAT * np.array([1.0, 1.3, 1.7, 1.9, 2.2, 5.0])
    want = [_solve(heat, seed)[1] for heat in heats]
    w, drop, miss = _compiled(LAW, DEPTH, heats, [out.side for out in want])
    np.testing.assert_allclose(w, [out.w for out in want], rtol=1.0e-8, atol=1.0e-12)
    np.testing.assert_allclose(drop, [out.drop for out in want], rtol=1.0e-8)
    assert np.abs(miss).max() < 1.0e-9
    closed = [False, False, False, seed > 0.0, True, True]
    assert (w > 0.99).tolist() == closed


@pytest.mark.physics_invariant
@pytest.mark.parametrize('side, scales', [(-1, (0.4, 1.95)), (1, (1.9, 5.0))])
def test_compiled_lid_holds_the_heat_on_each_branch(side, scales):
    """The compiled surface closes the heat over the range that its branch can hold."""
    heats = HEAT * np.linspace(*scales, 40)
    _, _, miss = _compiled(LAW, DEPTH, heats, side)
    assert np.abs(miss).max() < 1.0e-10


def _bare_melt(column, flux):
    """Bare melt far above the lid base in balance with a black surface that loses ``flux``."""
    from tests.test_lid_mush_base import _solver

    eos, base = column
    s = _solver(
        eos,
        outer=4,
        F_atm=flux,
        thin=True,
        lid_delta_on=0.02,
        surface_temperature=base,
        lid_surface_flux_cap=1.0,
        lid_surface_flux_slope=1.0,
        open_lid_flux=0.0,
        open_skin_conductance=200.0,
        open_surface_slope=1.0,
        open_lid_conductance=0.0,
    )
    y = np.full(s._n_stag + 2, s._lid_S_sol + 400.0)
    y[-2:] = 0.01, 0.01 * s._lid_hv.profile_heat(0.0, base - 1.0, base)
    s._set_lid_open_reference(y)
    bc = s.evaluator.boundary_conditions._settings
    bc.surface_temperature = s._lid_T_m0 - flux / 200.0
    bc.open_surface_slope = bc.lid_surface_flux_slope = 2.268e-7 * bc.surface_temperature**3
    s._dSdt_single(0.0, y)
    return s, y


@pytest.mark.physics_invariant
@needs_eos
def test_flux_check_admits_the_round_off_of_a_steep_atmosphere():
    """The loss is a small difference of slope times temperature, far above the lid base."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl
    from aragog.lid_balance import check_flux
    from tests import test_lid_balance as balance

    column = balance.column.__wrapped__()
    top = jax.jit(lambda *v: jl.lid_top(*v, check=True))
    refused = []
    for flux in np.linspace(-900.0, 900.0, 37):
        s, y = _bare_melt(column, flux)
        ev = s._lid_last
        assert ev.rates.w == 0.0
        assert ev.surface.net == pytest.approx(flux, abs=1.0e-9)
        try:
            check_flux(ev, flux)
        except RuntimeError:
            refused.append(('NumPy', flux))
        got = top(*balance._top_args(s, y, flux))
        assert float(got[0]) == pytest.approx(flux, abs=1.0e-9)
        if float(got[5][2]) != 0.0:
            refused.append(('JAX', flux))
    assert refused == []
    for miss in (-1.0e-7, 1.0e-7):  # a true loss of heat [W/m²] is still refused
        wrong = replace(ev, surface=ev.surface._replace(net=ev.surface.open + miss))
        with pytest.raises(RuntimeError, match='Lid heat balance failed at cover 0'):
            check_flux(wrong, flux)


@needs_eos
@pytest.mark.parametrize('core_bc', ['quasi_steady', 'energy_balance', 'core_module'])
@pytest.mark.parametrize('depth', [0.01, 1.0, 130.0, 5.0e3])
def test_newton_limit_of_the_lid_states_exceeds_their_round_off(monkeypatch, core_bc, depth):
    """An implicit step can only converge where its limit is above the spacing of the state. The
    heat is integrated as its change, with an absolute tolerance far below 1e-8 of the heat."""
    from aragog.solver.entropy_solver import _cvode_newton_defaults
    from tests.test_subgrid_lid_jax_rhs import _lid_solver

    s = _lid_solver(core_bc)
    monkeypatch.setattr(s, '_lid_call_tol', (1.0e-8, 1.0e-8))
    y = s._S0.copy()
    y[-2:] = depth, depth * HEAT
    s._S0 = y.copy()
    scales = s._build_nondim_scales()
    np.testing.assert_array_equal(scales.state_offset[-2:], (0.0, y[-1]))
    atol, rtol = s._lid_call_tol
    y_nd = (y - scales.state_offset) / scales.state_scale
    tolerance = (rtol * np.abs(y_nd) + s._nondim_atol(atol, scales)) * scales.state_scale
    limit = _cvode_newton_defaults(object())['nonlin_conv_coef'] * tolerance
    assert np.all(np.spacing(np.abs(y[-2:])) < limit[-2:])
    assert tolerance[-1] < 0.3 * rtol * abs(y[-1])
    np.testing.assert_allclose(
        tolerance[:-2], rtol * np.abs(y_nd * scales.state_scale)[:-2] + atol
    )
