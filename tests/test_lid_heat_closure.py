"""Heat closure of the lid profile and the choice between its open and closed surface."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aragog import surface_lid as sl
from aragog.lid_balance import SurfaceLaw, profile_surface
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
    w, found, left = _compiled(law, np.array([DEPTH]), np.array([heat]), 0, seed)
    np.testing.assert_allclose([w[0], found[0]], [out.w, out.drop], rtol=1.0e-9)
    assert abs(left[0]) < 1.0e-9


def _evaluation(heat, seed, side=0):
    """The accepted lid evaluation with this heat, as the solver hands it to the check."""
    surf, out, _ = _solve(heat, seed, side)
    return SimpleNamespace(
        delta=DEPTH,
        E=DEPTH * heat,
        T_b=BASE,
        surf=surf,
        surface=out,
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
    with pytest.raises(RuntimeError, match=r'heat .*1\.5e-06.*thickness 130 m'):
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
    'cover, sign', [(0.0, -1.0), (0.0009, -1.0), (0.0011, 1.0), (1.0, 1.0)]
)
def test_sign_of_the_heat_miss_tells_a_remnant_from_a_fault(cover, sign):
    """Both codes admit a miss only for a lid at the bound of its shape and with little cover."""
    jnp = pytest.importorskip('jax.numpy')
    from aragog.lid_balance import HEAT_RTOL, heat_fault

    for xp in (np, jnp):
        assert float(heat_fault(-1.0e6, -4.0e6, -1, cover, xp)) == sign * 0.75
        assert float(heat_fault(-1.0e6, -4.0e6, 0, cover, xp)) == 0.75
        assert float(heat_fault(-1.0e6 * (1 + 0.9 * HEAT_RTOL), -1.0e6, -1, cover, xp)) == 0.0
        assert not float(heat_fault(np.nan, -4.0e6, -1, cover, xp)) <= 0.0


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
        assert fault == pytest.approx(abs(got / (E / d) - 1.0), rel=1.0e-5)


def _compiled(law, depths, heats, side, seed):
    """Cover, drop and relative heat miss of the compiled lid at each thickness and heat."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    from aragog.jax import surface_lid as jl

    T = np.linspace(BASE - 1200.0, BASE + 50.0, 400)
    table = jl.enthalpy(sl.LidEnthalpy.table(T, HV.H(T), np.full(T.size, 3300.0)))

    def one(d, heat):
        lp = SimpleNamespace(k=K, side=side, seed=seed, e=table)
        surf, w, *_ = jl._balance_surface(
            lp, SurfaceLaw(*map(jnp.float64, law)), d, d * heat, BASE
        )
        top = jnp.minimum(surf[0], BASE - sl.LID_DT_MIN)
        return w, BASE - surf[0], jl.profile_heat(table, surf[3], top, BASE) / heat - 1.0

    return map(np.asarray, jax.jit(jax.vmap(one))(jnp.asarray(depths), jnp.asarray(heats)))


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
    w, drop, miss = _compiled(law, depths, heats, 1, 1.0)
    assert np.all(w == 1.0)
    assert np.abs(miss).max() < 1.0e-10
    np.testing.assert_allclose(
        drop, np.tile([1.0 + 1.0e-6, 1.0 + 1.0e-5, 1.0 + 1.0e-4], 60), rtol=1.0e-9
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
def test_both_codes_choose_the_same_cover_at_a_call_start(seed):
    """The heats belong to the open surface alone, to both and to the closed one alone."""
    heats = HEAT * np.array([1.0, 1.3, 1.7, 1.9, 2.2, 5.0])
    want = [_solve(heat, seed)[1] for heat in heats]
    w, drop, miss = _compiled(LAW, np.full(heats.size, DEPTH), heats, 0, seed)
    np.testing.assert_allclose(w, [out.w for out in want], rtol=1.0e-8, atol=1.0e-12)
    np.testing.assert_allclose(drop, [out.drop for out in want], rtol=1.0e-8)
    assert np.abs(miss).max() < 1.0e-9
    closed = [False, False, False, seed > 0.0, True, True]
    assert (w > 0.99).tolist() == closed


@pytest.mark.physics_invariant
@pytest.mark.parametrize('seed', [0.0, 1.0])
def test_compiled_lid_holds_the_heat_without_a_held_branch(seed):
    """The compiled surface keeps one branch in the shape search and closes the heat."""
    heats = (
        HEAT * np.linspace(0.4, 1.95, 32) if seed == 0.0 else HEAT * np.linspace(0.4, 5.0, 47)
    )
    _, _, miss = _compiled(LAW, np.full(heats.size, DEPTH), heats, 0, seed)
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
        if float(top(*balance._top_args(s, y))[5][2]) != 0.0:
            refused.append(('JAX', flux))
    assert refused == []
    for miss in (-1.0e-7, 1.0e-7):  # a true loss of heat [W/m²] is still refused
        wrong = replace(ev, surface=ev.surface._replace(net=ev.surface.open + miss))
        with pytest.raises(RuntimeError, match='Lid heat balance failed at cover 0'):
            check_flux(wrong, flux)


@needs_eos
@pytest.mark.parametrize('core_bc', ['quasi_steady', 'energy_balance', 'core_module'])
@pytest.mark.parametrize('depth', [0.01, 1.0, 130.0, 5.0e3])
def test_newton_limit_of_the_lid_states_exceeds_their_round_off(core_bc, depth):
    """An implicit step can only converge where its limit is above the spacing of the state."""
    from aragog.solver.entropy_solver import _cvode_newton_defaults
    from tests.test_subgrid_lid_jax_rhs import _lid_solver

    s = _lid_solver(core_bc)
    s.parameters.solver.atol = s.parameters.solver.rtol = 1.0e-8
    y = s._S0.copy()
    y[-2:] = depth, depth * HEAT
    s._S0 = y.copy()
    scales = s._build_nondim_scales()
    atol, rtol = s._lid_call_tol
    y_nd = (y - scales.state_offset) / scales.state_scale
    tolerance = rtol * np.abs(y_nd) * scales.state_scale + atol
    limit = _cvode_newton_defaults(object())['nonlin_conv_coef'] * tolerance
    assert np.all(np.spacing(np.abs(y[-2:])) < limit[-2:])
    assert tolerance[-1] < 1.01 * rtol * abs(y[-1])  # the heat has the relative tolerance
