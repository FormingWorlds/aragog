"""Heat from open melt and from the lid at a common surface temperature."""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq

from aragog import lid_balance
from aragog import surface_lid as sl
from aragog.lid_balance import LidFluxError
from aragog.solver.entropy_solver import LostLidError, _mantle_mass_fraction
from aragog.solver.entropy_state import MLTDiffusivityError
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

F, G, P = 1.95, 200.0, 0.5
CASES = [(1e-7, 0.03), (1e-6, 0.04), (1e-4, 0.05), (0.01, 0.06), (0.5, 0.03)]


def _jax64():
    """Use double precision even when the balance runs without the JAX solver."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    return jax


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


def _surface(ratio, side=-1, depth=0.08, g=1.0, warm=0.0, slope=P, x0=F / G):
    """Solve the surface for a linear lid over the prescribed column."""
    from aragog.lid_balance import SurfaceLaw, balance

    law = SurfaceLaw(F, slope, G, x0, warm, ratio * F, g, 4.0 / 0.02)
    return balance(law, 4.0 / depth, side)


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


def _stable_covers(law, gl):
    """All stable covers from a scan of the supply law in log-odds of the steady crust fraction.

    ``ln x`` of the supply law minus ``ln x`` of the heat balance rises through 0 at a stable
    cover. The fraction 0 is stable where the balance at an open surface gives no drop.
    """
    from scipy.special import expit

    n = 20.0 / np.log(10.0)
    a, b = law.slope + gl, law.floor * (law.skin - gl)
    c = law.flux + law.slope * law.offset

    def gap(z):
        """Drop of the supply law over the drop of the balance, as a logarithm."""
        bare = expit(-z)
        num = c - law.floor * law.skin * law.excess * bare
        with np.errstate(invalid='ignore', divide='ignore'):
            drop = np.where(num > 0.0, num / (a + b * bare), 0.0)
            return z / n + np.log(law.basal / law.onset) - np.log(drop)

    z = np.linspace(-30.0, 80.0, 40001)
    g = gap(z)
    up = np.flatnonzero((g[:-1] < 0.0) & (g[1:] >= 0.0))
    found = [expit(brentq(gap, z[i], z[i + 1], xtol=1e-14)) for i in up]
    # stable covers beyond the ends of the scan
    ends = [h for h, out in ((0.0, g[0] >= 0.0), (1.0, g[-1] < 0.0)) if out]
    return [1.0 - law.floor * (1.0 - h) for h in ends + found]


@pytest.mark.unit
@pytest.mark.physics_invariant
@settings(max_examples=400, deadline=None)
@given(
    flux=st.floats(-3.0, 5.0),
    slope=st.one_of(st.just(0.0), st.floats(-3.0, 3.0).map(lambda v: 10.0**v)),
    skin=st.floats(0.0, 3.0),
    offset=st.floats(-50.0, 50.0),
    excess=st.one_of(st.just(0.0), st.floats(-3.0, 3.0).map(lambda v: 10.0**v)),
    basal=st.floats(-3.0, 5.0),
    floor=st.floats(0.01, 1.0),
    thin=st.floats(-5.0, 0.0),
)
# a cold thick lid beside warm melt: the 2 stable covers have only 1 turning point between them
@example(-0.7, 0.0, 2.3010299956639813, 15.0, 8.3, 0.0, 1.0, -4.0)
def test_each_side_finds_every_stable_cover(
    flux, slope, skin, offset, excess, basal, floor, thin
):
    """The low side gives the smallest and the high side the largest cover of a dense scan. A
    side without a stable cover says so with a margin of at most 0."""
    from aragog.lid_balance import SurfaceLaw, balance

    G_skin = 10.0**skin
    law = SurfaceLaw(10.0**flux, slope, G_skin, offset, excess, 10.0**basal, floor, 200.0)
    covers = _stable_covers(law, G_skin * 10.0**thin)
    sides = [balance(law, G_skin * 10.0**thin, side) for side in (-1, 1)]
    assume(all(abs(s.margin) > 1.0e-6 for s in sides))
    held = [s.w for s in sides if s.margin > 0.0]
    assert held and covers
    assert min(held) == pytest.approx(min(covers), abs=1.0e-6)
    assert max(held) == pytest.approx(max(covers), abs=1.0e-6)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'flux, excess, gl', [(1e-6, 100.0, 1e-6), (1e-5, 500.0, 1e-5), (1e-4, 500.0, 1e-7)]
)
def test_a_closed_lid_beside_warm_melt_is_stable_down_to_a_small_flux(flux, excess, gl):
    """The fold lies at an open part of 1e-11. The closed lid conducts the whole flux, and the
    compiled law has a finite derivative there."""
    jax = _jax64()
    from aragog.lid_balance import SurfaceLaw, balance

    law = SurfaceLaw(flux, 0.0, G, 0.0, excess, 1.0, 1.0, 4.0 / 0.02)
    result = balance(law, gl, 1)
    assert 1.0 - 1.0e-9 < result.w <= 1.0
    assert 0.0 < result.margin < 1.0e-9
    assert result.drop == pytest.approx(flux / gl, rel=1.0e-3)

    def fluxes(v):
        """Drop and net loss of the compiled law."""
        out = balance(law, v, 1, jax.numpy)
        return jax.numpy.stack([out.drop, out.net, out.w])

    np.testing.assert_allclose(jax.jit(fluxes)(gl), [result.drop, flux, result.w], rtol=1e-12)
    slope = np.asarray(jax.jit(jax.jacfwd(fluxes))(gl))
    assert slope[0] == pytest.approx(-flux / gl**2, rel=2.0e-3) and np.all(np.isfinite(slope))


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_same_supply_can_support_two_stable_surfaces():
    """The middle state at half cover has a negative restoring slope."""
    g = 0.6296933983179058
    x0 = F / (0.5 * G + 0.5 * 50.0)
    fb = G * x0 * ((2 * g - 1.0) ** (-np.log(10.0) / 20.0))
    args = dict(g=g, x0=x0)
    low, high = (_surface(fb / F, side, **args) for side in (-1, 1))
    assert low.w < 0.49 and low.margin > 0.0
    assert high.w > 0.99 and high.margin > 0.0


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

    s, y = _at_cover(column, weight, depth)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    args = _top_args(s, y)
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
@pytest.mark.parametrize(
    'point,step',
    [
        ([1.8 * F, 1.0e-4, 50.0, P, 0.96], [1.0e-5, 1.0e-8, 1.0e-4, 1.0e-5, 1.0e-6]),
        ([4.0e3, 8.3, 0.02, 1.0e-3, 0.96], [0.4, 1.0e-3, 2.0e-6, 1.0e-7, 1.0e-4]),
    ],
    ids=['2 turning points', '1 turning point'],
)
def test_jax_derivative_matches_perturbations_on_both_branches(point, step):
    """Differentiate the cover as well as the fluxes, away from either turning point."""
    jax = _jax64()
    import jax.numpy as jnp

    from aragog.lid_balance import SurfaceLaw, balance

    def values(x, side, xp):
        """Fluxes per total area [W/m²] for a perturbation of the state."""
        basal, excess, gl, p, g = x
        law = SurfaceLaw(F, p, G, F / G, excess, basal, g, G)
        result = balance(law, gl, side, xp=xp)
        return xp.array([result.w, result.open, result.net, result.drop])

    point, step = np.array(point), np.diag(step)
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


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_jax_ledger_checks_interior_nodes_of_the_batch(column):
    """The batch applies the same area balance at partial and complete cover."""
    pytest.importorskip('jax')
    from aragog.jax.solver import StepPowersAux
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs

    s, y = _at_cover(column, 1.0e-6, 0.04)
    rhs, _, _ = _factory_rhs(s, s.jax_lid_params())
    states = np.stack((y, y, y), axis=1)
    states[:-2, 1] = s._lid_S_sol + 1.0
    areas = 4.0 * np.pi * s._r_basic_flat[[-1, 0]] ** 2
    params = StepPowersAux(A_int=areas[0], A_cmb=areas[1])
    powers = rhs.step_powers(np.arange(3.0), states, params)
    assert powers.shape == (3, 8) and np.all(powers[:, 7] == 0.0)
    want = np.array([s._step_powers(float(i), state) for i, state in enumerate(states.T)])
    np.testing.assert_allclose(powers[:, :6], want[:, :6], rtol=1.0e-10, atol=1.0e-300)
    assert abs(powers[0, 0] - powers[1, 0]) > 1.0e-4 * F * areas[0]
    assert np.all(np.abs(powers[:, 6]) < 1.0e-12 * np.max(np.abs(powers[:, :6]), axis=1))


@pytest.mark.unit
def test_batch_heat_failure_cannot_select_the_scalar_fallback():
    """A local heat error must reach the caller even when the scalar code can run. The NumPy checks
    of the same states run first, and the error stays where they refuse none."""
    from types import SimpleNamespace

    from aragog.solver.energy_stream import EnergyQuadrature

    def reject(t, y):
        """Refuse one interior node."""
        raise LidFluxError('Lid heat balance failed at t=1 yr')

    checked = []
    batch = SimpleNamespace(s=SimpleNamespace(_step_powers_batch=reject))
    batch._loop = lambda t, y, n0: checked.append((t.size, n0))
    with pytest.raises(LidFluxError, match='t=1 yr'):
        EnergyQuadrature._batch_powers(batch, np.arange(3.0), np.zeros((2, 3)), 0)
    # powers that report a refused lid at t = 1 yr without an error of their own
    powers = np.zeros((3, 8))
    powers[1, 7] = 2.0e6
    batch.s._step_powers_batch, batch.n_lid = lambda t, y: powers, 1
    with pytest.raises(LidFluxError, match='t=1 yr'):
        EnergyQuadrature._batch_powers(batch, np.arange(3.0), np.ones((2, 3)), 5)
    assert checked == [(3, 0), (3, 5)]


def _top_args(s, y, flux=F):
    """Inputs to the compiled lid using the properties of the current NumPy state."""
    from tests.conftest import entropy_eos_jax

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
    return (
        s.jax_lid_params(),
        entropy_eos_jax(EOS_DIR),
        y[-2:],
        float(y[-3]),
        props,
        float(s.state._heat_flux[-2]),
        flux,
        ev.T_b,
        top(s.state.heating),
        top(s.state.phase_basic.temperature()),
    )


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_jax_ledger_refuses_a_spurious_open_flux(column, monkeypatch):
    """Add the imbalance of the initial fluxes at full cover."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl

    s, y = _at_cover(column, 1.0e-6, 0.04)
    y[:-2] = s._lid_S_sol + 1.0
    s._dSdt_single(0.0, y)
    args = _top_args(s, y)
    original = jl.lid_rates
    leak = F - s._lid_open_part()[0]
    assert leak > 0.9

    def perturb(**kwargs):
        """Apply the wrong flux split to a closed surface."""
        kwargs['F_open_total'] += leak
        return original(**kwargs)

    def evaluate(*values):
        """Read the flag from the same ledger as the compiled batch."""
        return jl.lid_top(*values, check=True)

    clean = jax.jit(evaluate)(*args)
    assert not bool(clean[5][2])
    monkeypatch.setattr(jl, 'lid_rates', perturb)
    bad = jax.jit(lambda *values: evaluate(*values))(*args)
    assert float(bad[1] - clean[1]) == pytest.approx(leak)
    assert bool(bad[5][2])


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_profile_derivative_includes_the_heat_constraint(column):
    """Vary the stored heat at full cover beyond the minimum temperature drop."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl
    from aragog.lid_balance import SurfaceLaw, profile_surface

    s, y = _at_cover(column, 1.0e-6, 0.04)
    base = s._lid_T_sol
    d = 10.0
    law = SurfaceLaw(F, P, G, F / G, 0.0, 0.0, 0.0, G)
    lp = s.jax_lid_params()
    energy = d * s._lid_hv.profile_heat(0.0, base - (F + P * F / G) / (P + 4.0 / d), base)

    def state(E):
        """Net loss [W/m²] from NumPy at energy E [J/m²]."""
        surf, out = profile_surface(law, d, E, base, 4.0, s._lid_hv, 0, 0.0)
        assert surf.clipped == 0 and out.drop > 1.0
        assert s._lid_hv.profile_heat(surf.s, surf.T_s, base) == pytest.approx(
            E / d, rel=1.0e-10
        )
        return out.net

    def traced(E):
        """Net loss [W/m²] from JAX at energy E [J/m²]."""
        return jl._balance_surface(lp, law, d, E, base)[-1]

    eps = 1.0e-4 * d * float(s._lid_hv.H(base) - s._lid_hv.H(base - 1.0))
    finite = (state(energy + eps) - state(energy - eps)) / (2.0 * eps)
    net, deriv = jax.jit(jax.value_and_grad(traced))(energy)
    assert float(net) == pytest.approx(state(energy), abs=1.0e-9)
    assert abs(finite) > 1.0e-12
    assert float(deriv) == pytest.approx(finite, rel=1.0e-5, abs=1.0e-16)


@pytest.mark.unit
@pytest.mark.parametrize('bad', [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize('index', range(11))
def test_lid_balance_rejects_nonfinite_inputs(index, bad):
    """Neither an infinite tolerance nor a hidden term can admit a failed state."""
    from aragog.lid_balance import flux_error

    values = [1.0, F, 0.25, 1.25, 1.0e8, 1.0e-8, F, F, 0.0, F, F]
    assert not flux_error(*values)
    values[index] = bad
    with np.errstate(invalid='ignore'):
        assert flux_error(*values)


@pytest.mark.unit
@pytest.mark.parametrize(
    'margin, stable', [(1e-300, True), (0.0, False), (-0.1, False), (np.nan, False)]
)
def test_a_lid_cover_needs_a_margin_above_0(margin, stable):
    """A margin of 0 or NaN is no stable cover. Without an open part there is no margin."""
    surf = Mock(T_s=1500.0)
    words = rf'margin {margin:.4g}, lid surface 1500\.00 K'
    with nullcontext() if stable else pytest.raises(LidFluxError, match=words):
        lid_balance.check_cover(Mock(margin=margin), surf)
    lid_balance.check_cover(None, surf)


@pytest.mark.unit
def test_separate_check_of_the_surface_sum_at_partial_cover():
    """An erroneous area term must fail even when the reported loss matches the tangent."""
    from aragog.lid_balance import flux_error

    assert not flux_error(0.5, F, 0.0, 0.0, 0.0, 0.0, F, 0.5 * F, 0.5 * F, F, F)
    assert flux_error(0.5, F, 0.0, 0.0, 0.0, 0.0, F, 0.5 * F, 0.6 * F, F, F)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_thin_profile_mass_and_relaxation_use_the_heat_profile(column):
    """The mass and the hidden heat use the same temperature profile as the stored heat."""
    s, y = _at_cover(column, 1.0e-6, 0.04)
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert 0 < ev.T_b - ev.surf.T_s < sl.LID_DT_MIN
    t = ev.T_b - sl.LID_DT_MIN
    hv = s._lid_hv
    mass = ev.delta * hv.profile_density(ev.surf.s, t, ev.T_b)
    assert ev.m_lid == pytest.approx(mass, rel=1.0e-12)
    target = s._lid_delta_lo * hv.profile_heat(0.0, t, ev.T_b)
    relax = (1.0 - ev.rates.w) / sl.LID_TAU_HIDDEN
    speed = ev.rates.ddelta + relax * (ev.delta - s._lid_delta_lo)
    expected = ev.rates.w * (ev.surf.q_b - ev.surf.F_s) + ev.H_b * speed
    expected += ev.rates.H_lid - relax * (ev.E - target)
    assert abs(ev.rates.dE - expected) < 1.0e-10 * max(1.0, abs(expected))


@pytest.mark.smoke
@needs_eos
def test_nonzero_slope_needs_an_atmosphere_temperature(column):
    """A positive slope has no intercept without its measured surface temperature."""
    s, y = _column(column, 0.0, 0.04)
    bc = s.evaluator.boundary_conditions._settings
    bc.surface_temperature = None
    with pytest.raises(ValueError, match='surface_temperature'):
        s._dSdt_single(0.0, y)
    with pytest.raises(ValueError, match='surface_temperature'):
        s.jax_lid_params()


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_flat_tangent_needs_no_atmosphere_temperature(column):
    """A zero derivative fixes the total flux even with no surface reference."""
    s, y = _column(column, 0.0, 0.04)
    bc = s.evaluator.boundary_conditions._settings
    bc.surface_temperature = None
    bc.open_surface_slope = 0.0
    bc.lid_surface_flux_cap = bc.lid_surface_flux_slope = None
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert ev.surface is not None
    assert ev.rates.w == 1 and ev.rates.F_top == pytest.approx(F, rel=1e-12)
    assert ev.surface.open == 0.0


@pytest.mark.unit
@pytest.mark.parametrize('slope', [0.0, np.nextafter(0.0, 1.0), 30.0])
def test_config_requires_the_temperature_only_for_a_positive_slope(slope):
    """The atmosphere flux alone sets the intercept only when its slope vanishes."""
    from aragog.config.boundary import check_lid_surface

    part = (0.0, slope, 200.0, 0.0)
    check_lid_surface(4, True, 500.0, None, None, part)
    if slope > 0.0:
        with pytest.raises(ValueError, match='surface_temperature'):
            check_lid_surface(4, True, None, None, None, part)
    else:
        check_lid_surface(4, True, None, None, None, part)


def _solved(column):
    """Solver after a call of 1e-6 yr with a lid of 4 cm at a cover of 0.5."""
    s, y = _column(column, 0.5, 0.04)
    s.parameters.solver.end_time = 1.0e-6
    s.set_initial_lid(*y[-2:], cover=0.5)
    s.set_initial_entropy(y[:-2])
    s.solve()
    return s


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('percent,level', [(1.01, 'WARNING'), (0.1, 'INFO'), (0.0, None)])
def test_structure_update_reports_the_change_of_the_surface(column, caplog, percent, level):
    """A higher pressure of the top cell raises the solidus at the lid base. The ground follows
    it and gains a little more, because the cover changes with it. The report compares both
    structures under the same atmosphere."""
    s = _solved(column)
    old, base = s._lid_surface_state(), s._lid_T_sol
    s.parameters.mesh.surface_pressure += 0.01 * percent * s._P_stag_flat[-1]
    caplog.set_level('INFO', logger='fwl.aragog')
    s.reset()
    new = s._lid_surface_state()
    lines = [r for r in caplog.records if 'the new structure changes' in r.getMessage()]
    assert [r.levelname for r in lines] == [level] * (level is not None)
    assert new[0] / old[0] - 1.0 == pytest.approx(0.01 * percent, rel=1.0e-9, abs=1.0e-15)
    np.testing.assert_allclose(s.lid_structure_change, (new / old - 1.0)[[0, 2]], atol=1e-15)
    if percent:
        assert 1.0 < (new[1] - old[1]) / (s._lid_T_sol - base) < 2.0
        want = f'{percent:+.3g} percent, the surface temperature by {new[1] - old[1]:+.3g} K'
        assert want in lines[0].getMessage()
    s.reset()
    assert s.lid_structure_change == (0.0, 0.0)  # the same structure again


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_structure_update_reports_a_change_of_the_flux_alone(column, monkeypatch, caplog):
    """The report does not need a change of the pressure. It leaves the branch, the saved cover
    and the evaluation of the lid as they were."""
    s = _solved(column)
    held = s._lid_side, s._lid_seed, s._lid_last
    now = s._lid_surface_state()
    assert (s._lid_side, s._lid_seed, s._lid_last) == held
    monkeypatch.setattr(s, '_lid_surface_state', lambda: now * [1.0, 1.0, 0.97])
    caplog.set_level('INFO', logger='fwl.aragog')
    s._report_lid_move(now)
    assert s.lid_structure_change == pytest.approx((0.0, -0.03), abs=1.0e-12)
    (line,) = [r for r in caplog.records if 'the new structure changes' in r.getMessage()]
    assert line.levelname == 'WARNING'


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('refused', ['old', 'new', 'old and new'])
def test_structure_update_warns_where_the_lid_has_no_surface(column, caplog, refused):
    """A lid with more heat than every profile on a structure has no surface there: the report is
    NaN, not 0, with 1 warning for each such structure and no line on the size of the change. The
    next call refuses the start only when the new structure does."""
    s = _solved(column)
    caplog.set_level('INFO', logger='fwl.aragog')
    heat = s._solution.y[-1, -1]
    s._solution.y[-1, -1] = 1.0e13 if 'old' in refused else heat
    before = s._lid_surface_state()
    s._solution.y[-1, -1] = 1.0e13 if 'new' in refused else heat
    s._report_lid_move(before)
    assert np.isnan(s.lid_structure_change).all()
    lines = [r for r in caplog.records if 'sub-grid lid: ' in r.getMessage()]
    assert [r.levelname for r in lines] == ['WARNING'] * len(refused.split(' and '))
    want = f'no surface at a top cell pressure of {s._P_stag_flat[-1]:.6g} Pa'
    assert all(want in r.getMessage() for r in lines)
    s.set_initial_entropy(s._solution.y[: s._n_stag, -1])
    refusal = pytest.raises(LidFluxError, match='misses the stored heat')
    with refusal if 'new' in refused else nullcontext():
        s.solve()


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('fault', ['surface below 0 K', 'no stable cover'])
def test_structure_update_reports_only_a_surface_that_a_call_accepts(
    column, fault, monkeypatch, caplog
):
    """The report refuses what the next call refuses: a loss of 2e5 W/m2 needs a surface of -560 K
    above a lid of 4 cm, and a lid beyond both folds has no stable cover."""
    s = _solved(column)
    if fault == 'surface below 0 K':
        bc, base, d = s.parameters.boundary_conditions, s._lid_T_sol, s._solution.y[-2, -1]
        bc.open_surface_slope, bc.outer_boundary_value = 0.0, 2.0e5
        s._solution.y[-1, -1] = d * s._lid_hv.profile_heat(0.0, base - 5.0e4 * d, base)
        words = 'No physical equilibrium'
    else:
        found = lid_balance.held_surface

        def beyond(*args):
            """The surface of either side with a margin below 0."""
            surf, out = found(*args)
            return surf, out._replace(margin=-1.0)

        monkeypatch.setattr(lid_balance, 'held_surface', beyond)
        words = 'No stable lid cover'
    s.reset()
    assert np.isnan(s.lid_structure_change).all()
    assert words in caplog.text
    s.set_initial_entropy(s._solution.y[: s._n_stag, -1])
    with pytest.raises(RuntimeError, match=words):
        s.solve()


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize('refused', [False, True])
def test_structure_update_with_other_cells_reports_no_change(column, caplog, refused):
    """Another number of cells starts a new lid, so the update has no lid to compare, also after a
    lid that the old structure refuses."""
    s = _solved(column)
    if refused:
        s._solution.y[-1, -1] = 1.0e13
    s.parameters.mesh.number_of_nodes += 2
    s.reset()
    assert s.lid_structure_change == (0.0, 0.0)
    assert ('no surface at' in caplog.text) is refused


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_structure_update_refuses_a_remnant_that_the_next_call_refuses(column, monkeypatch):
    """The heat of a remnant that would change the top cell by more than 5 K ends the next call at
    its start. The report of the structure update then has no surface to give."""
    from aragog.solver import lid_remnant

    s = _solved(column)
    monkeypatch.setattr(lid_balance, 'check_heat', lambda ev, hv: 1.0e6)
    s.reset()
    assert s.lid_structure_change == (0.0, 0.0)
    monkeypatch.setattr(lid_remnant, 'LOST_LID_KELVIN', 1.0e-9)
    s.reset()
    assert np.isnan(s.lid_structure_change).all()
    s.set_initial_entropy(s._solution.y[: s._n_stag, -1])
    with pytest.raises(LostLidError):
        s.solve()


@pytest.mark.smoke
@needs_eos
def test_a_fault_of_the_report_does_not_stop_the_structure_update(column, monkeypatch, caplog):
    """A fault of the right-hand side in the report gives NaN and a warning, and the update goes
    on: only a call can refuse the state."""
    s = _solved(column)
    fault = MLTDiffusivityError('kappa_h below 0')
    monkeypatch.setattr(s, '_dSdt_single', Mock(side_effect=fault))
    pressure = s._P_stag_flat[-1]
    s.parameters.mesh.surface_pressure += 0.02 * pressure
    s.reset()
    assert s._P_stag_flat[-1] == pytest.approx(1.02 * pressure, rel=1.0e-9)
    assert np.isnan(s.lid_structure_change).all()
    assert 'kappa_h below 0' in caplog.text


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_structure_update_after_a_failed_call_reads_the_start_state(column):
    """The end of a failed call is no start. The report reads the set start, as in a new solver."""
    changes = []
    for failed in (True, False):
        s, y = _solved(column), _column(column, 0.5, 0.04)[1]
        if failed:
            s._solution.status = -1
            s._solution.y[:-2] += 50.0
        else:
            s = _column(column, 0.5, 0.04)[0]
        s.set_initial_lid(0.05, 1.25 * y[-1], cover=0.5)
        s.set_initial_entropy(y[:-2])
        s.parameters.mesh.surface_pressure += 0.02 * s._P_stag_flat[-1]
        s.reset()
        changes.append(s.lid_structure_change)
    assert changes[0] == pytest.approx(changes[1], rel=1.0e-9)
    assert changes[0][0] == pytest.approx(0.02, rel=1.0e-9)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_structure_update_reports_the_new_lid_of_the_start_state(column):
    """A start state without a set lid holds the thin lid of a new surface. A structure update
    before the first call reports it as the same lid when it is set, with an open cover."""
    changes = []
    for preset in (False, True):
        s, y = _column(column, 0.5, 0.04)
        s.set_initial_entropy(y[:-2])
        if preset:
            s.set_initial_lid(*s._S0[-2:], cover=0.0)
        assert s._S0[-2] > 0.0
        s.parameters.mesh.surface_pressure += 0.02 * s._P_stag_flat[-1]
        s.reset()
        changes.append(s.lid_structure_change)
    assert changes[0] == pytest.approx(changes[1], rel=1.0e-12)
    assert changes[0][0] == pytest.approx(0.02, rel=1.0e-9)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('start', ['previous solution', 'set lid', 'set lid after a solution'])
def test_structure_update_reports_the_start_of_the_next_call(column, start):
    """The core surface rises by 5 percent of the mantle depth, so the entropy profile moves with
    its mass to other cells. The report reads the state that the next call starts from, also for
    a set lid, with or without a solve before it, and it leaves the move of the entropy to that call."""
    if start == 'set lid':
        s, y = _column(column, 0.5, 0.04)
        s.set_initial_lid(*y[-2:], cover=0.5)
        cover = 0.5
    else:
        s = _solved(column)
        y, cover = s._solution.y[:, -1], s._solution.lid_cover
        if start == 'set lid after a solution':
            cover = 0.5
            s.set_initial_lid(*(1.25 * y[-2:]), cover=cover)
    n = s._n_stag
    y[:n] += np.linspace(40.0, 0.0, n)
    s.set_initial_entropy(y[:n])
    old, mass = s._lid_surface_state(), _mantle_mass_fraction(s.staggered_mass_coordinates)
    mesh = s.parameters.mesh
    mesh.inner_radius += 0.05 * (mesh.outer_radius - mesh.inner_radius)
    s.reset()
    moved = np.interp(_mantle_mass_fraction(s.staggered_mass_coordinates), mass, y[:n])
    assert np.abs(moved - y[:n]).max() > 1.0e-3
    s.set_initial_entropy(y[:n])
    np.testing.assert_allclose(s._S0[:n], moved, rtol=1.0e-14)
    s._lid_side, s._lid_seed = 0, cover
    s._dSdt_single(0.0, s._S0)
    want = s._P_stag_flat[-1] / old[0] - 1.0, s._lid_last.rates.F_top / old[2] - 1.0
    assert s.lid_structure_change == pytest.approx(want, rel=1.0e-9)
    assert want[0] < -0.03  # a thinner mantle has less pressure at the same relative depth


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_structure_update_reports_the_lid_cut_to_a_narrower_cell(column, caplog):
    """A lid above the growth stop of the new cell is reported as the next call starts it, and a
    surface that is not finite gives a warning."""
    s = _solved(column)
    s._lid_h_top, s._lid_T_m0 = 0.04, 1234.5
    pressure, T_s, flux = s._lid_surface_state()
    assert s._lid_T_m0 == pytest.approx(1234.5, abs=0)  # the fit of the report sets its own
    start = s._lid_fit_start(0.0, s._solution.y[:, -1])
    s._lid_side, s._lid_seed = 0, s._solution.lid_cover
    s._dSdt_single(0.0, start)
    ev = s._lid_last
    assert ev.delta == pytest.approx(0.8 * 0.04, rel=1.0e-12)
    assert [T_s, flux] == [ev.surf.T_s, ev.rates.F_top] and pressure > 0.0
    caplog.set_level('INFO', logger='fwl.aragog')
    s._report_lid_move(np.array([pressure, T_s, np.nan]))
    assert caplog.records[-1].levelname == 'WARNING'
