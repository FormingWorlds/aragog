"""Heat from open melt and from the lid at a common surface temperature."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from aragog import surface_lid as sl
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

F, G, P = 1.95, 200.0, 0.5
CASES = [(1e-7, 0.03), (1e-6, 0.04), (1e-4, 0.05), (0.01, 0.06), (0.5, 0.03)]


@pytest.fixture(scope='module')
def column():
    """Entropy tables and solidus [K] of the upper cell."""
    eos = entropy_eos_copy(EOS_DIR)
    s = _solver(eos, outer=4, F_atm=F, thin=True, lid_delta_on=0.02, surface_temperature=1400.0)
    return eos, s._lid_T_sol


def _column(column, w, d):
    """Set a linear profile and a balanced interface at initial cover w and depth d [m]."""
    eos, base = column
    gl = 4.0 / d
    drop = F / (w * gl + (1 - w) * G)
    s = _solver(
        eos,
        outer=4,
        F_atm=F,
        thin=True,
        lid_delta_on=0.02,
        surface_temperature=base - drop,
        lid_surface_flux_cap=gl * drop,
        lid_surface_flux_slope=P,
        open_lid_flux=gl * drop,
        open_skin_conductance=G,
        open_surface_slope=P,
        open_lid_conductance=gl,
    )
    y = np.full(s._n_stag + 2, s._lid_S_sol + 1.0)
    y[-2:] = d, d * s._lid_hv.profile_heat(0.0, base - 1.0, base)
    s._set_lid_open_reference(y)
    return s, y


def _at_cover(column, w, d):
    """Choose the entropy from the basal supply and the prescribed initial temperature."""
    s, y = _column(column, w, d)
    base = column[1]

    def mismatch(gap):
        """Excess cover at the prescribed temperature, apart from the surface solve."""
        y[:-2] = s._lid_S_sol + gap
        s._dSdt_single(0.0, y)
        h = sl.flux_weight(s._lid_last.F_b, base, s._lid_held_surface(), 4.0, 1.0, 255.0, 0.02)
        return (1 - w) - sl.floor_weight(y[-3], s._lid_S_sol) * (1 - h)

    gap = brentq(mismatch, 1.0, 6.3, xtol=1.0e-13)
    assert abs(mismatch(gap)) < 1e-12
    assert abs(s._lid_last.rates.w - w) < 2.0e-10
    return s, y


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('weight,depth', CASES)
def test_closed_lid_carries_no_open_flux(column, weight, depth):
    """The melt loses only basal heat less the enthalpy of the moving front at full cover."""
    s, y = _at_cover(column, weight, depth)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.rates.w == 1.0
    assert ev.F_b == pytest.approx(
        s.state._heat_flux[-2] * s._area_flat[-2] / s._lid_area, abs=1e-12
    )
    basal = ev.surf.q_b - (ev.H_f - ev.H_b) * ev.rates.ddelta
    assert abs(ev.rates.F_fluid - basal) <= 1.0e-6 * F
    assert ev.rates.F_top == ev.surf.F_s


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_open_skin_carries_the_flux_after_full_cover(column):
    """Melt exposed within the step carries the flux through its own skin."""
    s, y = _column(column, 1.0, 0.04)
    s._dSdt_single(0.0, y)
    assert s._lid_last.rates.w == 1.0
    y[:-2] = s._lid_S_sol + 6.3
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.rates.w < 1.0e-5
    T_m = max(ev.T_b, float(np.ravel(s.state.phase_basic.temperature())[-1]))
    want = (1 - ev.rates.w) * G * (T_m - ev.surf.T_s)
    assert want > F * 0.9
    assert abs(ev.rates.F_top - ev.rates.w * ev.surf.F_s - want) <= 1.0e-6 * F


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_base_shift_uses_one_temperature_for_both_fluxes_and_the_weight(column, monkeypatch):
    """A 0.05 K rise of the base leaves the atmosphere tangent at its measured temperature."""
    s, y = _at_cover(column, 1e-6, 0.04)
    original = s._lid_base_state

    def move(*args):
        """Change only the temperature of the base."""
        state = original(*args)
        return dict(state, T_b=state['T_b'] + 0.05)

    monkeypatch.setattr(s, '_lid_base_state', move)
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.T_b == column[1] + 0.05
    g = sl.floor_weight(y[-3], s._lid_S_sol)

    def cover(ts):
        """Evaluate the two weight factors against the same base."""
        return 1.0 - g * (1.0 - sl.flux_weight(ev.F_b, ev.T_b, ts, 4.0, 1.0, 255.0, 0.02))

    assert cover(s._lid_held_surface()) > 0.1
    assert abs(ev.rates.w - cover(ev.surf.T_s)) < 1.0e-10
    assert ev.rates.w < 2.0e-6
    assert abs(ev.rates.F_top - F - P * (ev.surf.T_s - s._lid_held_surface())) < 1e-10


def _surface(ratio, side=0, depth=0.08, g=1.0, seed=0.0, warm=0.0, slope=P, x0=F / G):
    """Solve the surface for a linear lid over the prescribed column."""
    from aragog.lid_balance import SurfaceLaw, balance

    law = SurfaceLaw(F, slope, G, x0, warm, ratio * F, g, 4.0 / 0.02)
    return balance(law, 4.0 / depth, side, seed)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'side,ratio,before,after',
    [
        (-1, 1.3749252890348758, 0.1613464089205673, 0.9998998051297641),
        (1, 2.4637795905128557, 0.9537828457291351, 0.0003976850412305521),
    ],
)
def test_extremum_margin_changes_sign_at_each_fold(side, ratio, before, after):
    """Extrema of the inverse supply law for a linear 80 mm lid at constant floor weight."""
    assert _surface(ratio - side * 1.0e-6, side).margin > 0
    assert _surface(ratio + side * 1.0e-6, side).margin < 0
    left = _surface(ratio, side)
    right = _surface(ratio, -side)
    assert abs(left.margin) < 1.0e-12
    assert left.w == pytest.approx(before, abs=1.0e-7)
    assert right.w == pytest.approx(after, abs=1.0e-10)
    for result in (left, right):
        net = F + P * (F / G - result.drop)
        assert abs(net - result.w * result.lid - result.open) <= 64 * np.finfo(float).eps * abs(
            net
        )
    assert abs(right.net - left.net + P * (right.drop - left.drop)) < 1.0e-13
    assert side * (right.net - left.net) > 1.0e-3


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_same_supply_can_support_two_stable_surfaces():
    """The middle state at half cover has a negative restoring slope."""
    g = 0.6296933983179058
    x0 = F / (0.5 * G + 0.5 * 50.0)
    fb = G * x0 * ((2 * g - 1.0) ** (-np.log(10.0) / 20.0))
    args = dict(g=g, x0=x0)
    assert _surface(fb / F, seed=0.49, **args).w < 0.49
    assert _surface(fb / F, seed=0.51, **args).w > 0.99
    with pytest.raises(ValueError, match='unstable'):
        _surface(fb / F, seed=0.5, **args)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_falling_floor_weight_can_close_a_lid_continuously():
    """At high supply a thin lid covers the column as the melt reaches its solidus."""
    rows = [_surface(8.0 / F, depth=0.048, g=g) for g in np.linspace(1.0, 0.0, 201)]
    w = np.array([r.w for r in rows])
    assert w[0] < 1.0e-5 and w[-1] == 1.0
    assert np.all((np.diff(w) > 0) & (np.diff(w) < 0.006))
    assert rows[-1].open == 0.0
    assert np.all([r.margin > 0 for r in rows])


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('slope', [0.0, 0.5, 5.0])
def test_warm_melt_and_full_lid_use_the_same_atmosphere_tangent(slope):
    """Two independent linear equations give the flux per total open area."""
    for g in (0.0, 0.01, 0.5, 1.0):
        result = _surface(12.0, depth=0.048, g=g, warm=0.07, slope=slope)
        w = result.w
        x, op = np.linalg.solve(
            [[slope + w * 4.0 / 0.048, 1.0], [-(1.0 - w) * G, 1.0]],
            [F + slope * F / G, (1.0 - w) * G * 0.07],
        )
        assert result.drop == pytest.approx(x, abs=1.0e-13)
        assert result.open == pytest.approx(op, abs=1.0e-12)
        h = sl.flux_weight(12.0 * F, 2.0, 2.0 - x, 4.0, 1.0, 255.0, 0.02)
        assert abs(w - 1.0 + g * (1.0 - h)) < 1.0e-12


@pytest.mark.unit
@pytest.mark.parametrize('slope', [-1.0, float('nan'), float('inf')])
def test_reject_invalid_surface_response(slope):
    """A negative or nonfinite atmosphere derivative cannot define the tangent."""
    with pytest.raises(ValueError, match='surface'):
        _surface(1.0, slope=slope)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('bad', ['open', 'fluid', 'top', 'nan'])
def test_accepted_step_rejects_an_extra_heat_loss(column, bad):
    """Inject an open loss at full cover or disturb one side of the heat sum."""
    from dataclasses import replace

    s, y = _at_cover(column, 1.0e-6, 0.04)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    s._lid_call_tol = 1.0e-10, 1.0e-8
    s._check_lid_step(s._lid_delta_lo, 1, 1.0)
    assert ev.rates.w == 1.0
    leak = F - s._lid_open_part()[0]
    assert leak > 0.9
    if bad == 'open':
        s._lid_last = replace(ev, surface=ev.surface._replace(open=leak))
    else:
        key = 'F_top' if bad == 'top' else 'F_fluid'
        value = float('nan') if bad == 'nan' else getattr(ev.rates, key) + leak
        s._lid_last = replace(ev, rates=replace(ev.rates, **{key: value}))
    with pytest.raises(RuntimeError, match='Lid heat balance'):
        s._check_lid_step(s._lid_delta_lo, 1, 1.0)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('weight,depth', CASES)
def test_jax_uses_the_same_closed_surface(column, weight, depth):
    """The JAX column loses no energy through exposed melt after closure."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl
    from tests.conftest import entropy_eos_jax

    s, y = _at_cover(column, weight, depth)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    ph = s.state.phase_staggered

    def top(field):
        """Value in the cell or node at the top."""
        return float(np.ravel(field)[-1])

    props = dict(
        T=top(ph.temperature()),
        rho=top(ph.density()),
        cp=top(ph.heat_capacity()),
        k=top(ph.thermal_conductivity()),
        alpha=top(ph.thermal_expansivity()),
        g=top(ph.gravitational_acceleration()),
        eta=top(ph.viscosity()),
        phi=top(ph.melt_fraction()),
    )
    args = (
        s.jax_lid_params(),
        entropy_eos_jax(EOS_DIR),
        y[-2:],
        float(y[-3]),
        props,
        float(s.state._heat_flux[-2]),
        F,
        ev.T_b,
        top(s.state.heating),
        top(s.state.phase_basic.temperature()),
    )
    loss, fluid, _, speed, heat, _, cover = jax.jit(jl.lid_top)(*args)
    assert float(cover) == 1.0
    expected = ev.surf.q_b - (ev.H_f - ev.H_b) * float(speed)
    assert abs(float(fluid) - expected) <= 1.0e-6 * F
    np.testing.assert_allclose(
        [loss, fluid, speed, heat],
        [ev.rates.F_top, ev.rates.F_fluid, ev.rates.ddelta, ev.rates.dE],
        rtol=1.0e-7,
        atol=1.0e-10,
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_jax_derivative_matches_perturbations_on_both_branches():
    """Differentiate the cover as well as the fluxes, away from either turning point."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    from aragog.lid_balance import SurfaceLaw, balance

    def values(x, side, xp):
        """Fluxes per total area [W/m²] for a perturbation of the state."""
        basal, excess, gl, p, g = x
        law = SurfaceLaw(F, p, G, F / G, excess, basal, g, G)
        result = balance(law, gl, side, xp=xp)
        return xp.array([result.w, result.open, result.net, result.drop])

    point = np.array([1.8 * F, 1.0e-4, 50.0, P, 0.96])
    step = np.diag([1.0e-5, 1.0e-8, 1.0e-4, 1.0e-5, 1.0e-6])
    derivative = jax.jit(jax.jacfwd(lambda x, side: values(x, side, jnp)))
    for side in (-1, 1):
        reference = values(point, side, np)
        assert bool(reference[0] > 0.5) == (side > 0)
        np.testing.assert_allclose(
            values(point, side, jnp), reference, atol=2.0e-13, rtol=1.0e-12
        )
        diff = np.column_stack(
            [
                (values(point + v, side, np) - values(point - v, side, np)) / (2.0 * max(v))
                for v in step
            ]
        )
        np.testing.assert_allclose(derivative(point, side), diff, rtol=5.0e-5, atol=5.0e-8)
