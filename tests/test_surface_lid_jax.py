"""JAX functions of the sub-grid lid against their NumPy and SciPy counterparts."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip('jax')

pytestmark = [pytest.mark.unit, pytest.mark.timeout(240)]


def _arguments():
    x = np.concatenate([np.geomspace(1e-8, 1.0, 2000), np.linspace(1.0, 75.0, 8000)])
    return np.concatenate([-x[::-1], [0.0], x])


def test_dawson_matches_scipy():
    """The sampling sum matches scipy.special.dawsn to relative 1e-12 for |x| <= 75, which
    covers the lid range sqrt(-LID_SHAPE_MIN) = 70.7, and is exactly 0 at 0."""
    from scipy.special import dawsn

    from aragog import surface_lid as sl
    from aragog.jax.surface_lid import dawson

    assert np.sqrt(-sl.LID_SHAPE_MIN) < 75.0
    x = _arguments()
    got, ref = np.asarray(jax.jit(dawson)(x)), dawsn(x)
    nz = ref != 0.0
    np.testing.assert_allclose(got[nz], ref[nz], rtol=1e-12, atol=0)
    assert got[x == 0.0] == 0.0


def test_dawson_derivative():
    """The JAX derivative equals F'(x) = 1 - 2 x F(x), including F'(0) = 1."""
    from scipy.special import dawsn

    from aragog.jax.surface_lid import dawson

    x = _arguments()
    got = np.asarray(jax.vmap(jax.grad(dawson))(x))
    np.testing.assert_allclose(got, 1.0 - 2.0 * x * dawsn(x), rtol=0, atol=1e-13)
    assert float(jax.grad(dawson)(0.0)) == pytest.approx(1.0, rel=1e-14)


def _shapes():
    from aragog import surface_lid as sl

    lo, hi = sl.LID_SHAPE_MIN, sl.LID_SHAPE_MAX
    s = np.concatenate([-np.geomspace(-lo, 1e-8, 400), [0.0], np.geomspace(1e-8, hi, 400)])
    return np.concatenate([s, [-1e-6, 1e-6, -1.0000001e-6, 1.0000001e-6]])


def test_shape_matches_numpy():
    """The JAX shape function equals the NumPy one over the full shape range of the lid, both
    sides of the series switch included: the slopes to relative 1e-12, the mean to absolute
    1e-14 (for s << 0 both forms lose digits in m = 1 + expm1(s) / (2 nu F(nu)), m >= 1e-4)."""
    from aragog import surface_lid as sl
    from aragog.jax.surface_lid import shape

    s = _shapes()
    got = np.array(jax.jit(jax.vmap(shape))(s)).T
    ref = np.array([sl.shape(v) for v in s])
    np.testing.assert_allclose(
        got[:, :2], ref[:, :2], rtol=1e-12, atol=1e-300
    )  # XLA flushes subnormals
    np.testing.assert_allclose(got[:, 2], ref[:, 2], rtol=0, atol=1e-14)


def test_shape_gradient_is_finite_and_matches_differences():
    """The derivative of each output in s is finite everywhere and equals a central
    difference of the NumPy shape function away from the series switch."""
    from aragog import surface_lid as sl
    from aragog.jax.surface_lid import shape

    s = _shapes()
    jac = np.array([jax.vmap(jax.grad(lambda v, i=i: shape(v)[i]))(s) for i in range(3)]).T
    assert np.all(np.isfinite(jac))
    far = (np.abs(s) > 1e-3) & (s > sl.LID_SHAPE_MIN * 0.99) & (s < sl.LID_SHAPE_MAX * 0.99)
    h = 1e-6 * np.maximum(np.abs(s[far]), 1.0)
    fd = np.array(
        [
            (np.array(sl.shape(v + d)) - np.array(sl.shape(v - d))) / (2 * d)
            for v, d in zip(s[far], h)
        ]
    )
    np.testing.assert_allclose(jac[far], fd, rtol=1e-6, atol=1e-12)


def _enthalpies():
    from aragog import surface_lid as sl
    from tests.test_surface_lid import _kinked_table

    return {'identity': sl.LidEnthalpy.linear(1.0, 1.0, 0.0, 0.0), 'kinked': _kinked_table()}


@pytest.mark.parametrize('name', ['identity', 'kinked'])
def test_enthalpy_profile_and_nodes_match_numpy(name):
    """The JAX enthalpy table, profile, quadrature nodes and profile heat equal the NumPy ones,
    outside the table knots included."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()[name]
    e = jl.enthalpy(hv)
    T = np.linspace(50.0, 1800.0, 997)
    np.testing.assert_allclose(np.asarray(jl.enthalpy_H(e, T)), hv.H(T), rtol=1e-13, atol=1e-6)
    for s_ in (-3000.0, -2.0, -1e-7, 0.0, 1e-7, 1.5, 300.0):
        x, w = sl.profile_nodes(s_)
        xj, wj = jl.profile_nodes(s_)
        np.testing.assert_allclose(np.asarray(xj), x, rtol=1e-14, atol=1e-16)
        np.testing.assert_allclose(np.asarray(wj), w, rtol=1e-13, atol=0)
        np.testing.assert_allclose(
            np.asarray(jl.profile(s_, x)), sl.profile(s_, x), rtol=1e-12, atol=1e-300
        )
        heat = float(jl.profile_heat(e, s_, 300.0, 1300.0))
        assert heat == pytest.approx(hv.profile_heat(s_, 300.0, 1300.0), rel=1e-12)
        rho = float(jl.profile_density(e, s_, 300.0, 1300.0))
        assert rho == pytest.approx(hv.profile_density(s_, 300.0, 1300.0), rel=1e-13)


def _surface_states(hv, n=200, seed=7):
    from aragog import surface_lid as sl

    rng = np.random.default_rng(seed)
    T_eq = rng.uniform(200.0, 400.0, n)
    T_b = rng.uniform(1300.0, 1800.0, n)
    frac = np.concatenate([rng.uniform(0.0, 1.0, n - 4), [0.0, 1.0, 1e-9, 1 - 1e-9]])
    delta = 10.0 ** rng.uniform(-3.0, 3.3, n)
    E = np.maximum(delta, sl.LID_DELTA_FLOOR) * hv.H(T_eq + frac * (T_b - T_eq))
    return dict(
        delta=delta,
        E=E,
        T_b=T_b,
        k=rng.uniform(2.0, 6.0, n),
        emissivity=rng.uniform(0.5, 1.0, n),
        T_eq=T_eq,
    )


KEYS = ('delta', 'E', 'T_b', 'k', 'emissivity', 'T_eq')


@pytest.mark.parametrize('name', ['identity', 'kinked'])
def test_surface_state_matches_numpy(name):
    """The JAX surface solve equals the NumPy one (Brent root) on random lid states, clipped
    ones included: same clip flag, and the surface temperature, fluxes and mean temperature to
    relative 1e-9."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()[name]
    e = jl.enthalpy(hv)
    st = _surface_states(hv)
    solve = jax.jit(jax.vmap(lambda *a: jl.surface_state(*a, sl.LID_DELTA_FLOOR, e)))
    got = solve(*(st[k] for k in KEYS))
    ref = [
        sl.surface_state(*(st[k][i] for k in KEYS), sl.LID_DELTA_FLOOR, hv) for i in range(200)
    ]
    np.testing.assert_array_equal(np.asarray(got[4]), [r.clipped for r in ref])
    assert {r.clipped for r in ref} == {-1, 0, 1}
    for j, field in ((0, 'T_s'), (1, 'F_s'), (2, 'q_b'), (5, 'T_m')):
        want = np.array([getattr(r, field) for r in ref])
        np.testing.assert_allclose(np.asarray(got[j]), want, rtol=1e-9, atol=1e-300)


@pytest.mark.physics_invariant
def test_grey_surface_follows_the_base_under_a_hot_atmosphere():
    """At and below the equilibrium temperature the lid is isothermal with zero flux.

    At equality the derivative follows the branch for a cooler base.
    Each energy selects a profile with a nonzero slope at a different face of the lid.
    """
    import jax.numpy as jnp

    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    e = jl.enthalpy(sl.LidEnthalpy.linear(3200.0, 1200.0, 1600.0, 0.0))

    def surface(base, equilibrium, energy):
        """Return the surface temperature [K] and both fluxes [W/m²]."""
        state = jl.surface_state(
            0.01, energy, base, 4.0, 1.0, equilibrium, sl.LID_DELTA_FLOOR, e
        )
        return jnp.asarray(state[:3])

    derivative = jax.jit(jax.jacrev(surface))
    for energy in (-1.0e4, 1.0e4):
        for equilibrium in (1600.0, 2000.0):
            args = (1600.0, equilibrium, energy)
            np.testing.assert_array_equal(surface(*args), [1600.0, 0.0, 0.0])
            np.testing.assert_array_equal(derivative(*args), [1.0, 0.0, 0.0])


@pytest.mark.parametrize('name', ['identity', 'kinked'])
def test_surface_state_derivatives_match_differences(name):
    """The implicit derivative of the surface flux in the lid thickness and the lid energy
    equals a central difference of the NumPy solve on unclipped states."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()[name]
    e = jl.enthalpy(hv)
    st = _surface_states(hv, 40, seed=11)
    grad = jax.jit(jax.grad(lambda *v: jl.surface_state(*v, 1e-5, e)[1], argnums=(0, 1)))
    n_checked = 0
    for i in range(40):
        a = [float(st[k][i]) for k in KEYS]
        if sl.surface_state(*a, 1e-5, hv).clipped:
            continue
        got = grad(*a)
        for j in (0, 1):
            h = 1e-6 * abs(a[j])
            up, dn = list(a), list(a)
            up[j], dn[j] = a[j] + h, a[j] - h
            fd = (sl.surface_state(*up, 1e-5, hv).F_s - sl.surface_state(*dn, 1e-5, hv).F_s) / (
                2 * h
            )
            assert float(got[j]) == pytest.approx(fd, rel=1e-4, abs=1e-12)
        n_checked += 1
    assert n_checked > 20


@pytest.mark.parametrize(('frac', 'want'), [(0.1, -0.9), (1e-9, -(1.0 - 1e-9)), (0.0, -1.0)])
def test_the_jax_melt_back_stop_factor_falls_to_minus_1_at_zero_thickness(frac, want):
    """The JAX stop factor of a melting lid of thickness frac * delta_lo is frac - 1, -1 at
    zero thickness, with the rate -r0 there."""
    from aragog.jax import surface_lid as jl

    lo, q = 0.5, 10.0
    r0 = -q / (3000.0 * 4e5)
    r, f = jl.stefan_rate(0.0, q, 3000.0, 4e5, frac * lo, 1e4, lo)
    assert float(f) == pytest.approx(want, rel=1e-12, abs=0.0)
    assert float(r) == pytest.approx(r0 * want, rel=1e-12, abs=0.0)


def test_rate_functions_match_numpy():
    """The JAX boundary-layer flux, Stefan rate with its stops and existence weight equal the
    NumPy ones on random states that cover each branch (no flux, growth, both stops, melt-back,
    a hidden and a present lid): the rates to relative 1e-12, the weight to absolute 1e-15."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    rng = np.random.default_rng(3)
    n = 300
    dT = rng.uniform(-50.0, 300.0, n)
    args = (rng.uniform(2, 6, n), rng.uniform(2e3, 4e3, n), rng.uniform(800, 1500, n))
    tail = (rng.uniform(1e-5, 5e-5, n), rng.uniform(5, 25, n), 10.0 ** rng.uniform(-1, 20, n))
    got = jax.vmap(jl.convective_base_flux)(dT, *args, *tail, np.full(n, 450.0))
    want = [
        sl.convective_base_flux(dT[i], *(a[i] for a in args + tail), 450.0) for i in range(n)
    ]
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=0)
    assert min(want) == 0.0 and max(want) > 0.0

    h_top, d_lo = 2000.0, 0.5
    delta = np.concatenate(
        [rng.uniform(0.0, 2000.0, n - 6), [0.3, 0.75, 1.0, 1580, 1595, 1700]]
    )
    q_b, F_b = rng.uniform(0, 200, n), rng.uniform(0, 200, n)
    F_b[:5] = q_b[:5]
    q_b[-6], F_b[-6] = 10.0, 100.0  # a melting lid below the stop, delta 0.3 < d_lo
    delta[0], q_b[0], F_b[0] = 0.1, 10.0, 100.0  # one far below it, factor -0.8
    dh = rng.uniform(-1e4, 5e5, n)
    got = jax.vmap(lambda *v: jl.stefan_rate(*v, h_top, d_lo))(
        q_b, F_b, np.full(n, 3e3), dh, delta
    )
    want = np.array(
        [sl.stefan_rate(q_b[i], F_b[i], 3e3, dh[i], delta[i], h_top, d_lo) for i in range(n)]
    )
    np.testing.assert_allclose(np.asarray(got).T, want, rtol=1e-12, atol=0)
    assert len({round(f, 3) for f in want[:, 1]} & {0.0, 1.0}) == 2 and np.any(
        (want[:, 1] > 0) & (want[:, 1] < 1)
    )
    assert np.any(want[:, 1] < 0.0)  # the branch below the melt-back stop

    F_b = np.concatenate([[0.0, -1.0, 1e9], 10.0 ** rng.uniform(-2, 6, n - 3)])
    T_b = rng.uniform(1200, 1800, n)
    got = jax.vmap(lambda f, t: jl.existence_weight(f, t, 4.0, 1.0, 255.0, 1.0))(F_b, T_b)
    want = [sl.existence_weight(F_b[i], T_b[i], 4.0, 1.0, 255.0, 1.0) for i in range(n)]
    # 0.5 (1 + tanh x) near the floor has an absolute error of 1 ulp of 1 in both forms
    np.testing.assert_allclose(np.asarray(got), want, rtol=0, atol=1e-15)
    w = np.asarray(want)
    assert np.any(w == 0.0) and np.any(w == 1.0) and np.any((w > 0.01) & (w < 0.99))


@pytest.mark.parametrize('name', ['identity', 'kinked'])
def test_lid_rates_match_numpy(name):
    """The JAX lid rates equal the NumPy ones on random states that cover a full, a partial and
    a hidden lid, growth and melt-back, to relative 1e-11."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()[name]
    e = jl.enthalpy(hv)
    solve = jax.jit(lambda d, E, T_b: jl.surface_state(d, E, T_b, 4.0, 1.0, 255.0, 1e-5, e))
    rng = np.random.default_rng(5)
    for i in range(40):
        delta = 10.0 ** rng.uniform(-0.2, 3.0)
        T_b = rng.uniform(1300.0, 1700.0)
        E = delta * float(hv.H(rng.uniform(300.0, T_b)))
        surf = sl.surface_state(delta, E, T_b, 4.0, 1.0, 255.0, 1e-5, hv)
        kw = dict(
            delta=delta,
            E_lid=E,
            F_b=rng.uniform(0.0, 2.0) * surf.q_b,
            F_grid=rng.uniform(0.0, 1e4),
            w=[1.0, 0.0, 0.37][i % 3],
            rho=3100.0,
            H_f=3100.0 * rng.uniform(-1e5, 6e5),
            T_b=T_b,
            H_b=float(hv.H(T_b)),
            h_top=2.0e3,
            delta_lo=0.5,
            heating=1e-9,
        )
        ref = sl.lid_rates(surf=surf, hv=hv, **kw)
        js = solve(delta, E, T_b)
        got = jl.lid_rates(surf=js, e=e, **kw)
        want = (ref.ddelta, ref.dE, ref.F_top, ref.w, ref.stop, ref.H_lid)
        got = np.array(got, dtype=float)
        np.testing.assert_allclose(got[[0, 1, 2, 4, 5, 6]], want, rtol=1e-11, atol=1e-25)
        # F_fluid sums terms that can cancel to round-off: bound it by their size
        terms = max(abs(ref.F_top), abs(ref.dE), abs(kw['H_f'] * ref.ddelta))
        assert abs(got[3] - ref.F_fluid) <= 1e-11 * terms


def test_surface_solve_evaluates_the_heat_content_at_most_27_times(monkeypatch):
    """The surface solve brackets the shape root with 12 bisection and 10 Illinois steps: at
    most 27 heat-content evaluations per solve, the 2 bound checks and the 3 of the implicit
    derivative included (counted with the loops run in Python)."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()['kinked']
    e, st = jl.enthalpy(hv), _surface_states(hv)
    i = next(
        i
        for i in range(200)
        if sl.surface_state(*(st[k][i] for k in KEYS), sl.LID_DELTA_FLOOR, hv).clipped == 0
    )
    calls, heat = [0], jl.profile_heat

    def counted(*a):
        calls[0] += 1
        return heat(*a)

    monkeypatch.setattr(jl, 'profile_heat', counted)
    with jax.disable_jit():
        jl.surface_state(*(jax.numpy.asarray(st[k][i]) for k in KEYS), sl.LID_DELTA_FLOOR, e)
    assert 0 < calls[0] <= 27


@pytest.mark.parametrize('name', ['identity', 'kinked'])
@pytest.mark.parametrize('s0', [0.0, 0.3])
def test_capped_surface_state_matches_numpy_near_the_switch(name, s0):
    """With the held surface and the flux cap, the JAX surface equals the NumPy rule (held state,
    then the flux state at the cap when the held flux exceeds it) for caps within 2 W/m^2 of
    the held flux, on both sides of the switch: q_b and F_s to relative 1e-9."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()[name]
    e = jl.enthalpy(hv)
    delta, T_b, k, T_held, floor = 0.1733, 1440.62788, 4.0, 992.744, sl.LID_DELTA_FLOOR
    E = delta * hv.profile_heat(s0, T_held, T_b)
    held = sl.fixed_surface_state(delta, E, T_b, k, T_held, floor, hv)
    assert held.clipped == 0
    for eps in (-2.0, -0.9, -0.5, -0.1, -0.01, 0.0, 0.01, 0.1, 0.5, 2.0):
        cap = held.F_s + eps
        want = (
            held if held.F_s <= cap else sl.flux_surface_state(delta, E, T_b, k, cap, floor, hv)
        )
        got = jl.surface_state(
            delta, E, T_b, k, 1.0, 0.0, floor, e,
            flux=1.0, F_atm=0.0, held=1.0, T_held=T_held, capped=1.0, cap=cap,
        )  # fmt: skip
        np.testing.assert_allclose(float(got[2]), want.q_b, rtol=1e-9, err_msg=f'q_b at {eps}')
        np.testing.assert_allclose(float(got[1]), want.F_s, rtol=1e-9, err_msg=f'F_s at {eps}')


@pytest.mark.parametrize('name', ['identity', 'kinked'])
@pytest.mark.parametrize('Fp', [1.0, 30.0, 300.0])
def test_robin_surface_state_matches_numpy(name, Fp):
    """With the held surface, the cap and a slope F', the JAX surface equals the NumPy Robin state
    where the held flux exceeds the cap, and the held state where it does not: q_b and F_s to
    relative 1e-9, and F_s = C + F' (T_s - T_held) on the capped side."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    hv = _enthalpies()[name]
    e = jl.enthalpy(hv)
    delta, T_b, k, T_held, floor = 0.1733, 1440.62788, 4.0, 992.744, sl.LID_DELTA_FLOOR
    E = delta * hv.profile_heat(0.3, T_held, T_b)
    held = sl.fixed_surface_state(delta, E, T_b, k, T_held, floor, hv)
    for eps in (-50.0, -1.0, 1.0):
        cap = held.F_s + eps
        if held.F_s <= cap:
            want = held
        else:
            want = sl.robin_surface_state(delta, E, T_b, k, cap, Fp, T_held, floor, hv)
        got = jl.surface_state(
            delta, E, T_b, k, 1.0, 0.0, floor, e,
            flux=1.0, F_atm=0.0, held=1.0, T_held=T_held, capped=1.0, cap=cap, slope=Fp,
        )  # fmt: skip
        np.testing.assert_allclose(float(got[2]), want.q_b, rtol=1e-9, err_msg=f'q_b at {eps}')
        np.testing.assert_allclose(float(got[1]), want.F_s, rtol=1e-9, err_msg=f'F_s at {eps}')
        if eps < 0.0:
            assert float(got[0]) > T_held
            np.testing.assert_allclose(
                float(got[1]), cap + Fp * (float(got[0]) - T_held), rtol=1e-9
            )


def test_floor_weight_matches_numpy():
    """The JAX floor weight equals the NumPy quintic ramp across and beyond the ramp."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    S_sol = 1000.0
    for dS in np.linspace(-2.0, 8.0, 41):
        assert float(jl.floor_weight(S_sol + dS, S_sol)) == pytest.approx(
            sl.floor_weight(S_sol + dS, S_sol), rel=1e-14, abs=1e-15
        )


@pytest.mark.physics_invariant
def test_floor_weight_does_not_round_above_1():
    """In the last 1e-4 J/kg/K of the ramp the JAX weight is 1 within 1e-13 and never above it,
    compiled or not."""
    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    S_sol = 1000.0
    end = S_sol + sl.LID_FLOOR_GAP + sl.LID_FLOOR_WIDTH
    S = np.linspace(end - 1.0e-4, end, 100001)
    for weight in (jl.floor_weight, jax.jit(jl.floor_weight)):
        g = np.asarray(weight(S, S_sol))
        assert 1.0 - 1.0e-13 < g.min() and g.max() == 1.0


def test_mush_base_flux_matches_numpy():
    """The JAX mush base flux equals the NumPy one with the flux from below scaled by the face
    areas and the floor weight of the NumPy ramp, across the ramp."""
    from types import SimpleNamespace

    from aragog import surface_lid as sl
    from aragog.jax import surface_lid as jl

    S_sol = 1000.0
    S = S_sol + np.array([0.0, 1.0, 2.0, 4.0, 6.0, 10.0])
    Phi = np.array([0.0, 2.0e4, 6.0e4, 1.5e5, 2.6e5, 5.0e5])
    phi_k = jl.enthalpy(sl.LidEnthalpy.table(S, Phi, np.zeros(S.size)))
    lp = SimpleNamespace(phi_k=phi_k, h_top=500.0, area=1.0, area_below=0.98, S_sol=S_sol)
    delta, F_in, q_conv = 2.0, 300.0, 40.0
    for dS in (0.5, 1.0, 2.0, 3.5, 5.0, 6.0, 8.0):
        S_f = S_sol + dS
        Phi_f = float(jl.enthalpy_H(phi_k, S_f))
        want = sl.mush_base_flux(
            Phi_f,
            lp.h_top,
            delta,
            F_in * lp.area_below / lp.area,
            sl.floor_weight(S_f, S_sol),
            q_conv,
        )
        got = float(jl.mush_base_flux(lp, S_f, delta, F_in, q_conv))
        assert got == pytest.approx(want, rel=1e-12), dS


def _cut_tables():
    """The kinked table and its first 90 knots: 2 lid tables of different knot counts."""
    from aragog import surface_lid as sl

    full = _enthalpies()['kinked']
    T, H, rho = full.data[1:]
    return full, sl.LidEnthalpy.table(T[:90], H[:90], rho[:90])


def test_padded_enthalpy_tables_share_one_program_and_keep_their_values():
    """Tables of 121 and 90 knots padded to 200 have one shape, so one jitted lid function
    traces once for both; H, the profile heat and density and their slopes in T_s and T_b equal
    those of the unpadded table bit for bit, below, inside and above the knots."""
    from aragog.jax import surface_lid as jl

    traces = []

    def ref(e, T, s, T_s, T_b):
        heat = jax.value_and_grad(jl.profile_heat, argnums=(2, 3))(e, s, T_s, T_b)
        return jl.enthalpy_H(e, T), heat, jl.profile_density(e, s, T_s, T_b)

    def lid(*args):
        traces.append(1)
        return ref(*args)

    jitted = jax.jit(lid)
    T = np.concatenate([np.linspace(50.0, 1800.0, 997), _enthalpies()['kinked'].data[1]])
    for hv in _cut_tables():
        padded = jl.enthalpy(hv, size=200)
        assert padded.T.shape == (200,) and padded.c.shape == (4, 199)
        for s_, T_s, T_b in (
            (-300.0, 260.0, 1300.0),
            (0.0, 400.0, 900.0),
            (1.5, 150.0, 1700.0),
        ):
            got = jax.tree_util.tree_leaves(jitted(padded, T, s_, T_s, T_b))
            want = jax.tree_util.tree_leaves(jax.jit(ref)(jl.enthalpy(hv), T, s_, T_s, T_b))
            for a, b in zip(got, want):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                assert np.all(np.isfinite(np.asarray(a)))
    assert sum(traces) == 1


def test_enthalpy_refuses_a_size_below_its_knots():
    """A pad size smaller than the knot count of the table is refused."""
    from aragog.jax import surface_lid as jl

    with pytest.raises(ValueError, match='121 knots'):
        jl.enthalpy(_enthalpies()['kinked'], size=120)
