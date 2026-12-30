"""Tests of the mush base of the sub-grid lid: base at the solidus, floor flux, top-cell floor."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq

from aragog import surface_lid as sl
from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.conftest import entropy_eos_copy, returns
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build, needs_eos

# Pure-function and config tests are unit; tests that build a solver from the EOS tables are smoke.
pytestmark = pytest.mark.timeout(900)


def _solver(
    eos,
    S0=3050.0,
    end=1.0,
    mush=True,
    rheo=None,
    n_nodes=10,
    kappah_floor=None,
    outer=1,
    F_atm=1500.0,
    thin=False,
    **bc,
):
    """A solver with the sub-grid lid on outer boundary ``outer`` (value ``F_atm``); ``bc`` sets
    boundary fields before normalisation, ``thin`` gives a shell with a thin top cell."""
    from aragog.parser import SolidRheologyParams
    from aragog.solver.entropy_solver import EntropySolver

    p = _build(
        core_bc='quasi_steady',
        outer_bc=outer,
        inner_bc=2,
        n_nodes=n_nodes,
        end_time=end,
        outer_bc_value=F_atm,
    )
    if thin:  # a shell with a thin top cell, where the floor flux reaches a partial lid weight
        p.mesh.inner_radius = 6.346e6
        p.energy.convection = True
    p.boundary_conditions.subgrid_lid = True
    p.boundary_conditions.lid_mush_base = mush
    for name, value in bc.items():
        setattr(p.boundary_conditions, name, value)
    p.boundary_conditions.normalize()
    if kappah_floor is not None:
        p.energy.kappah_floor = kappah_floor
    p.phase_solid.rheology = rheo or SolidRheologyParams(
        enabled=True, stress_closure_mode='local', lid_base_mode='fixed'
    )
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(S0)
    return s


@pytest.mark.unit
def test_floor_weight_limits_and_smoothness():
    """The weight is 0 at and below the floor, 1 above floor + width, and C2 at both ends."""
    S_sol = 2000.0
    lo, hi = S_sol + sl.LID_FLOOR_GAP, S_sol + sl.LID_FLOOR_GAP + sl.LID_FLOOR_WIDTH
    assert sl.floor_weight(lo, S_sol) == 0.0
    assert sl.floor_weight(lo - 50.0, S_sol) == 0.0
    assert sl.floor_weight(hi, S_sol) == 1.0
    assert sl.floor_weight(hi + 50.0, S_sol) == 1.0
    assert sl.floor_weight(0.5 * (lo + hi), S_sol) == pytest.approx(0.5, abs=1e-14)
    h = 1e-4 * sl.LID_FLOOR_WIDTH
    for end, sign in ((lo, 1.0), (hi, -1.0)):
        y0 = sl.floor_weight(end, S_sol)
        y1 = sl.floor_weight(end + sign * h, S_sol)
        assert abs(y1 - y0) / h < 1e-6

    def d2(step, end, sign):
        y = [sl.floor_weight(end + i * sign * step, S_sol) for i in (0, 1, 2)]
        return abs(y[2] - 2.0 * y[1] + y[0]) / step**2

    # C2: the second difference at the end falls with the step (by 10 for the quintic); a ramp
    # with a second derivative that is not 0 at the end keeps it
    h2 = 1e-3 * sl.LID_FLOOR_WIDTH
    for end, sign in ((lo, 1.0), (hi, -1.0)):
        assert d2(0.1 * h2, end, sign) <= 0.2 * d2(h2, end, sign)


@pytest.mark.unit
def test_floor_weight_rises_from_1_to_6_j_per_kg_k_above_the_solidus():
    """The documented ramp: 0 up to S_sol + 1 J/kg/K, 0.5 at S_sol + 3.5, 1 from S_sol + 6."""
    S_sol = 2000.0
    assert sl.floor_weight(S_sol + 1.0, S_sol) == 0.0
    assert sl.floor_weight(S_sol + 1.05, S_sol) > 0.0
    assert sl.floor_weight(S_sol + 3.5, S_sol) == pytest.approx(0.5, abs=1e-14)
    assert sl.floor_weight(S_sol + 2.25, S_sol) == pytest.approx(
        0.103515625, abs=1e-14
    )  # x = 0.25
    assert sl.floor_weight(S_sol + 5.95, S_sol) < 1.0
    assert sl.floor_weight(S_sol + 6.0, S_sol) == 1.0


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6))
def test_floor_weight_stays_in_range(x):
    """The floor weight lies in [0, 1] for any entropy offset from the solidus."""
    assert 0.0 <= sl.floor_weight(x, 0.0) <= 1.0


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_surface_balance_accepts_each_floor_weight_below_the_end_of_the_ramp():
    """In the last 1e-4 J/kg/K of the ramp the weight is 1 within 1e-13, so only its round-off can
    take it above 1, where the surface balance refuses the state."""
    from aragog.lid_balance import SurfaceLaw, balance

    S_sol = 2000.0
    end = S_sol + sl.LID_FLOOR_GAP + sl.LID_FLOOR_WIDTH
    weights = [sl.floor_weight(S, S_sol) for S in np.linspace(end - 1.0e-4, end, 4001)]
    assert 1.0 - 1.0e-13 < min(weights) and max(weights) == 1.0
    for g in weights:
        out = balance(SurfaceLaw(1500.0, 5.0, 200.0, 0.0, 8.0, 360.0, g, 200.0), 1.0, -1)
        assert out.margin > 0.0 and 0.0 <= out.w <= 1.0


@pytest.mark.unit
def test_floor_flux_constant_diffusivity_hand_value():
    """rho T kappa (S_f - S_sol) / (h_f / 2) for a constant integrand: Phi is its integral."""
    Phi = 3000.0 * 1500.0 * 2.0 * 7.0  # rho T kappa dS
    h, delta = 2000.0, 400.0
    want = 3000.0 * 1500.0 * 2.0 * 7.0 / (0.5 * (h - delta))
    assert sl.floor_flux(Phi, h, delta) == pytest.approx(want, rel=1e-14)
    # a lid that fills the cell keeps a fluid width of 1 mm, so the flux stays finite
    for d in (h + 5.0, h):
        assert sl.floor_flux(Phi, h, d) == pytest.approx(Phi / (0.5 * 1.0e-3), rel=1e-14)


@pytest.mark.unit
@pytest.mark.parametrize(
    'field, value',
    [('lid_mush_base', 1), ('lid_mush_base', 'yes'), ('lid_mush_base', None)],
)
def test_lid_mush_base_must_be_bool(field, value):
    """A lid_mush_base of 1, 'yes' or None is refused with a ValueError naming the field."""
    from aragog.config.boundary import check_lid_mush_base

    with pytest.raises(ValueError, match=field):
        check_lid_mush_base(value, True)


@pytest.mark.unit
def test_lid_mush_base_is_off_by_default():
    """The lid_mush_base field of the boundary-condition parameters defaults to False."""
    from aragog.parser import _BoundaryConditionsParameters

    assert _BoundaryConditionsParameters.__dataclass_fields__['lid_mush_base'].default is False


@pytest.mark.smoke
@needs_eos
class TestSolver:
    @pytest.fixture(scope='class')
    def eos(self):
        return entropy_eos_copy(EOS_DIR)

    def test_refused_without_the_rheology(self, eos):
        """Setup with the mush base and the solid rheology disabled raises a ValueError."""
        from aragog.parser import SolidRheologyParams

        with pytest.raises(ValueError, match='lid_mush_base'):
            _solver(eos, rheo=SolidRheologyParams(enabled=False))

    def test_refused_at_a_start_below_the_floor(self, eos):
        """A start 10 J/kg/K below the solidus entropy is refused, naming lid_mush_base."""
        s = _solver(eos, S0=3050.0)
        S_cold = s._lid_S_sol - 10.0
        with pytest.raises(ValueError, match='lid_mush_base'):
            s.set_initial_entropy(S_cold)
            s.solve()

    def test_base_is_the_solidus(self, eos):
        """The lid base state takes the solidus entropy and the solidus temperature."""
        s = _solver(eos)
        base = s._lid_base_state(1500.0, 0.01, s._lid_S_sol + 3.0)
        assert base['S_b'] == s._lid_S_sol
        assert base['T_b'] == pytest.approx(s._lid_T_sol, rel=1e-12)

    def test_phi_table_is_the_quadrature_of_the_floor(self, eos):
        """Phi(S) against a direct fine quadrature with the solver's EOS and ramp."""
        from aragog.solver.entropy_state import tanh_weight, zero_anchored_weight

        s = _solver(eos)
        ph = s.state.phase_staggered
        P, a = s._lid_P, s._lid_S_sol
        b = a + 0.3 * (s._lid_S_liq - a)
        S = np.linspace(a, b, 40001)
        Pn = np.full(S.size, P)
        phi = np.asarray(eos.melt_fraction(Pn, S), dtype=float).ravel()
        f = np.asarray(zero_anchored_weight(tanh_weight, phi, ph._phi_rheo, ph._phi_width))
        y = np.asarray(eos.density(Pn, S) * eos.temperature(Pn, S)).ravel() * f
        want = float(np.trapezoid(y, S)) * s.parameters.energy.kappah_floor
        assert float(s._lid_Phi(b)) == pytest.approx(want, rel=1e-5)
        assert float(s._lid_Phi(a)) == 0.0

    def test_blend_at_the_floor_holds_the_fluid(self, eos):
        """At g = 0 the base flux is the flux from below and the lid acts: F_fluid = F_in up
        to the Stefan floor term, so the top cell has no flux term of cooling."""
        s = _solver(eos)
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[n - 1] = s._lid_S_sol + sl.LID_FLOOR_GAP
        y[-2:] = s._lid_start(y[n - 1])
        s._dSdt_single(0.0, y)
        ev = s._lid_last
        F_in = float(s.state._heat_flux[-2])
        assert ev.rates.w == 1.0
        A_in, A = s._area_flat[-2], s._area_flat[-1]
        assert A_in < A
        assert ev.F_b == F_in * A_in / A

    def test_floor_holds_the_fluid_on_a_sphere(self, eos):
        """At g = 0 the base takes the heat that enters through the smaller lower face, so the
        fluid entropy holds; with the flux per unit area of that face it falls."""
        s = _solver(eos)
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[n - 1] = s._lid_S_sol + sl.LID_FLOOR_GAP
        y[-2:] = s._lid_start(y[n - 1])
        dS = np.asarray(s._dSdt_single(0.0, y)).ravel()[n - 1]
        ev = s._lid_last
        F_in = float(s.state._heat_flux[-2])
        assert F_in > 0.0
        T_top = float(np.ravel(s.state.phase_staggered.temperature())[-1])
        cap = float(s.state.cell_density[-1]) * T_top * ev.V_fluid
        mismatch = (s._area_flat[-1] - s._area_flat[-2]) * F_in
        assert abs(dS) / SECS_PER_YEAR * cap < 1.0e-6 * mismatch

    @pytest.mark.parametrize(
        ('bc', 'holds'),
        [
            (dict(F_atm=200.0, surface_temperature=500.0), True),
            (
                dict(F_atm=200.0, surface_temperature=500.0, lid_surface_flux_cap=1.0e3),
                True,
            ),
            (dict(F_atm=200.0), False),
            (dict(F_atm=-50.0), False),
        ],
        ids=['held', 'held and capped', 'flux', 'negative flux'],
    )
    def test_floor_under_a_prescribed_surface(self, eos, bc, holds):
        """On outer boundary 4 the lid acts with weight 1 at g = 0. Under a held surface it grows
        and the fluid entropy of the top cell holds; under a prescribed flux below the flux from
        below it stays at the melt-back stop and the cell warms by exactly the flux difference."""
        s = _solver(eos, outer=4, **bc)
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[n - 1] = s._lid_S_sol + sl.LID_FLOOR_GAP
        y[-2:] = s._lid_start(y[n - 1])
        dS = np.asarray(s._dSdt_single(0.0, y)).ravel()[n - 1]
        ev = s._lid_last
        F_in = float(s.state._heat_flux[-2])
        assert ev.rates.w == pytest.approx(1.0, abs=1e-15)
        T_top = float(np.ravel(s.state.phase_staggered.temperature())[-1])
        cap = float(s.state.cell_density[-1]) * T_top * ev.V_fluid
        gain = F_in * s._area_flat[-2] - ev.rates.F_fluid * s._area_flat[-1]
        if holds:
            mismatch = (s._area_flat[-1] - s._area_flat[-2]) * F_in
            assert ev.rates.ddelta > 0.0
            assert abs(dS) / SECS_PER_YEAR * cap < 1.0e-6 * mismatch
        else:
            assert ev.rates.ddelta == pytest.approx(0.0, abs=1e-300) and gain > 0.0
            assert dS / SECS_PER_YEAR * cap == pytest.approx(gain, rel=1e-9)

    def test_a_solid_rest_of_the_top_cell_is_accepted_with_one_warning(self, eos, caplog):
        """The step check accepts a top cell below its solidus under a thin lid and warns once
        that the lid keeps its thickness; a cell that holds melt gives no warning."""
        s = _solver(eos)
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[-2:] = s._lid_start(3050.0)
        for dS, warned in ((0.1, 0), (-40.0, 1), (-80.0, 1)):
            y[n - 1] = s._lid_S_sol + dS
            s._dSdt_single(0.0, y)
            s._check_lid_step(s._lid_delta_lo, 3, 1.0)
            assert caplog.text.count('the top cell is solid below a lid') == warned
        assert s._lid_last.rates.ddelta == 0.0

    @pytest.mark.parametrize('closure', ['local', 'lid'])
    def test_the_lid_of_the_mush_base_does_not_hand_over(self, eos, closure):
        """A lid of 0.79 top cells, past the solidus root and the isotherm root, stays a lid for
        the whole call with either stress closure, and no hand-over time is written."""
        from aragog.parser import SolidRheologyParams

        rheo = SolidRheologyParams(
            enabled=True, stress_closure_mode=closure, lid_base_mode='fixed'
        )
        s = _solver(eos, rheo=rheo, end=0.2)
        delta = 0.79 * s._lid_h_top
        s.set_initial_lid(delta, _lid_E(s, delta))
        s.set_initial_entropy(s._lid_S_sol - 30.0)
        s.solve()
        state = s.get_state()
        assert s._solution.status == 0 and np.all(s._solution.y[-2] > 0.78 * s._lid_h_top)
        assert math.isnan(state.lid_handover_time)

    def test_the_onset_thickness_must_lie_below_the_growth_stop(self, eos):
        """An onset thickness of 0.79 top cells is taken and one of 0.8 refused at setup."""
        h = _solver(eos)._lid_h_top
        assert _solver(eos, lid_delta_on=0.79 * h)._lid_delta_on == 0.79 * h
        with pytest.raises(ValueError, match='below lid growth stop'):
            _solver(eos, lid_delta_on=0.8 * h)

    @pytest.mark.parametrize('floor', [0.0, -1.0])
    def test_the_mush_base_needs_a_floor(self, eos, floor):
        """The base flux of the mush base is the floor flux, so a floor of 0 or below is
        refused at setup with the setting named; a positive floor is used."""
        with pytest.raises(ValueError, match='lid_mush_base needs kappah_floor > 0'):
            _solver(eos, kappah_floor=floor)
        assert _solver(eos, kappah_floor=1.0).parameters.energy.kappah_floor == 1.0

    def test_the_mush_base_is_refused_in_the_constant_property_mode(self):
        """The constant-property column has no solidus, so the mush base is refused by name."""
        from aragog.solver.entropy_solver import EntropySolver
        from tests.test_subgrid_lid_const import _params

        p = _params()
        p.boundary_conditions.lid_mush_base = True
        p.boundary_conditions.normalize()
        with pytest.raises(ValueError, match='lid_mush_base needs the entropy EOS tables'):
            EntropySolver(p, entropy_eos=None).initialize()

    def test_short_run_closes_energy(self, eos):
        """A short mush-base run closes its energy budget; the hold at the floor is tested by
        the blend tests at g = 0."""
        s = _solver(eos, end=5.0)
        s.solve()
        sol = s._solution
        assert sol.status == 0
        ei = sol.energy_integrals
        budget = ei['F_int'] + ei['F_cmb'] + ei['Q_radio'] + ei['Q_tidal']
        assert abs(ei['solver_residual']) <= 1e-10 * abs(ei['F_int'])
        assert abs(ei['state_heat'] - budget) <= 1e-2 * abs(budget)

    def test_t_magma_is_the_blend_on_the_grey_body_boundary(self, eos, monkeypatch):
        """On outer boundary 1, as on boundary 4, the output T_magma is w T_b + (1 - w) T_m of
        the lid, ``T_m = max(T_node, T_b)``, at a partial and at a full weight."""
        s = _solver(eos, end=0.1)
        s.solve()
        assert s._outer_bc_kind == 1
        rhs = s._dSdt_single
        for w in (0.37, 1.0):

            def weighted(t, y, w=w):
                out = rhs(t, y)
                rates = dataclasses.replace(s._lid_last.rates, w=w)
                s._lid_last = dataclasses.replace(s._lid_last, rates=rates)
                return out

            monkeypatch.setattr(s, '_dSdt_single', weighted)
            T_w = s.get_state().T_magma
            T_node = float(np.asarray(s.state.phase_basic.temperature()).ravel()[-1])
            T_b = s._lid_last.T_b
            assert T_w == pytest.approx(w * T_b + (1.0 - w) * max(T_node, T_b), rel=1e-12)
            assert abs(T_w - T_node) > 1.0

    def test_jax_lid_top_matches_numpy(self, eos):
        """The JAX mush base flux and the JAX lid (surface loss, fluid flux and volume, rates,
        ledger terms) equal NumPy at four top-cell entropies above the solidus."""
        from aragog.jax import surface_lid as jl
        from tests.test_subgrid_lid_jax_rhs import lid_top_against_numpy

        s = _solver(eos)
        lp = s.jax_lid_params()
        assert float(lp.mush) == 1.0
        for dS in (0.5, 3.0, 40.0, 900.0):
            S_f = s._lid_S_sol + dS
            T_b = s._lid_T_sol
            top = dict(
                T=T_b + 0.1 * dS,
                rho=3000.0,
                cp=1200.0,
                k=4.0,
                alpha=2e-5,
                g=9.8,
                eta=1e20,
                phi=0.01,
            )
            y = np.array([3.0, 3.0 * float(s._lid_hv.profile_heat(0.0, 400.0, T_b))])
            F_b = sl.mush_base_flux(
                float(s._lid_Phi(S_f)),
                s._lid_h_top,
                3.0,
                50.0 * s._area_flat[-2] / s._area_flat[-1],
                sl.floor_weight(S_f, s._lid_S_sol),
                float(
                    sl.convective_base_flux(
                        top['T'] - T_b, 4.0, 3000.0, 1200.0, 2e-5, 9.8, 1e20, s._lid_ra_crit
                    )
                ),
            )
            assert float(
                jl.mush_base_flux(
                    lp,
                    S_f,
                    3.0,
                    50.0,
                    sl.convective_base_flux(
                        top['T'] - T_b, 4.0, 3000.0, 1200.0, 2e-5, 9.8, 1e20, s._lid_ra_crit
                    ),
                )
            ) == pytest.approx(F_b, rel=1e-10)
            y_full = s._S0.copy()
            y_full[: s._n_stag] = np.linspace(3050.0, S_f, s._n_stag)
            y_full[-2:] = y
            got, want = lid_top_against_numpy(s, y_full)
            np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-30)
        # an onset near the hand-over gives a partial weight under a partial floor: the blend acts
        s = _solver(eos, lid_delta_on=0.65 * s._lid_h_top, lid_delta_lo=0.3 * s._lid_h_top)
        S_f = s._lid_S_sol + 4.0
        y_full = s._S0.copy()
        y_full[: s._n_stag] = np.linspace(3050.0, S_f, s._n_stag)
        y_full[-2:] = (3.0, 3.0 * float(s._lid_hv.profile_heat(0.0, 400.0, s._lid_T_sol)))
        got, want = lid_top_against_numpy(s, y_full)
        g, w = sl.floor_weight(S_f, s._lid_S_sol), float(s._lid_last.rates.w)
        assert 0.1 < g < 0.9 and 1.0 - g < w < 0.99
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-30)


@pytest.mark.unit
def test_flux_surface_state_carries_the_prescribed_flux():
    """A lid under a prescribed flux: T_s from the conduction, F_s = F_atm; clipped at 1 K and
    at 1 K below the base."""
    hv = sl.LidEnthalpy.linear(3000.0, 1200.0, 1400.0, 0.0)
    delta, F_atm = 10.0, 60.0
    E = delta * hv.profile_heat(0.0, 1400.0 - F_atm * delta / 4.0, 1400.0)
    surf = sl.flux_surface_state(delta, E, 1400.0, 4.0, F_atm, sl.LID_DELTA_FLOOR, hv)
    assert surf.F_s == pytest.approx(F_atm, rel=1e-6)
    assert surf.T_s == pytest.approx(1400.0 - F_atm * delta / 4.0, rel=1e-6)
    hot = sl.flux_surface_state(delta, E, 1400.0, 4.0, 1e6, sl.LID_DELTA_FLOOR, hv)
    assert hot.T_s == 1.0
    assert hot.F_s < 1e6
    for F_cold in (0.0, -5.0):
        assert (
            sl.flux_surface_state(delta, E, 1400.0, 4.0, F_cold, sl.LID_DELTA_FLOOR, hv).T_s
            == 1399.0
        )


@pytest.mark.unit
@pytest.mark.physics_invariant
@settings(max_examples=60, deadline=None)
@given(
    delta=st.floats(min_value=0.05, max_value=3000.0),
    s=st.floats(min_value=-1.0, max_value=1.0),
    flux=st.floats(min_value=-1e3, max_value=1e3),
    slope=st.floats(min_value=0.0, max_value=100.0),
    T_held=st.floats(min_value=1.0, max_value=2000.0),
)
def test_a_lid_loses_at_most_the_flux_of_its_surface_condition(delta, s, flux, slope, T_held):
    """For any lid the prescribed flux, or the cap with its slope, bounds the surface loss, also
    where the 1 K drop of the profile conducts more, and the lid gains the heat that its
    profile conducts in minus the heat it conducts out, ``k (T_b - T_s) (f'(1) - f'(0)) / d``."""
    T_b, k, d = 1400.0, 4.0, np.hypot(delta, sl.LID_DELTA_FLOOR)
    E = delta * _HV_LIN.profile_heat(s, 900.0, T_b)
    args = (delta, E, T_b, k)
    prescribed = sl.flux_surface_state(*args, flux, sl.LID_DELTA_FLOOR, _HV_LIN)
    robin = sl.robin_surface_state(*args, flux, slope, T_held, sl.LID_DELTA_FLOOR, _HV_LIN)
    for surf, most in (
        (prescribed, flux),
        (robin, flux + slope * (robin.T_s - T_held) if slope else flux),
    ):
        assert surf.F_s <= most + 1e-6 * (1.0 + abs(most))
        f0, f1, _ = sl.shape(surf.s)
        gain = k * (T_b - surf.T_s) * (f1 - f0) / d
        assert surf.q_b - surf.F_s == pytest.approx(gain, rel=1e-6, abs=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize(
    'bc, mush, ok', [(4, True, True), (4, False, False), (1, True, True), (2, True, False)]
)
def test_prescribed_flux_needs_the_mush_base(bc, mush, ok):
    """Outer boundary 4 needs lid_mush_base; boundary 1 passes and boundary 2 is refused."""
    from aragog.config.boundary import check_subgrid_lid

    args = (True, 1.0, None, 3, 450.0, bc, 'quasi_steady', False)
    if ok:
        check_subgrid_lid(*args, lid_mush_base=mush)
    else:
        with pytest.raises(ValueError, match='outer'):
            check_subgrid_lid(*args, lid_mush_base=mush)


@pytest.mark.smoke
@needs_eos
class TestFluxSolver:
    @pytest.fixture(scope='class')
    def eos(self):
        return entropy_eos_copy(EOS_DIR)

    def _s(self, eos, F_atm=200.0, end=1.0, S0=None):
        return _solver(eos, S0=3050.0 if S0 is None else S0, end=end, outer=4, F_atm=F_atm)

    @pytest.mark.parametrize('F_atm', [0.0, -50.0])
    def test_the_phantom_start_keeps_a_drop_below_the_base(self, eos, F_atm):
        """Under a prescribed flux at or below 0 the phantom lid starts with its surface
        ``LID_DT_MIN`` below the base, as the flux state clamps it, not at or above the base."""
        s = self._s(eos, F_atm=F_atm)
        d, E = s._lid_start(3050.0)
        T_b = s._lid_T_sol
        assert d == s._lid_delta_lo
        assert E == pytest.approx(
            d * s._lid_hv.profile_heat(0.0, T_b - sl.LID_DT_MIN, T_b), rel=1e-14
        )

    def _melted_back(self, eos, F_atm, end, lo):
        """A full lid (top cell at the floor gap, so w = 1) set at 3 delta_lo under a prescribed
        flux below the flux from below, solved to ``end``; returns the solver and its trace."""
        from tests.test_subgrid_lid_solver import _phantom_energy

        s = _solver(eos, end=end, outer=4, F_atm=F_atm, lid_delta_lo=lo)
        n = s._n_stag
        S = np.full(n, 3050.0)
        S[n - 1] = s._lid_S_sol + sl.LID_FLOOR_GAP
        s.set_initial_entropy(S)
        d0 = 3.0 * s._lid_delta_lo
        s.set_initial_lid(d0, _phantom_energy(s, d0, 0.5 * (s._lid_T_sol + 300.0))[0])
        s.solve()
        sol = s._solution
        t, y = (np.array(v, dtype=float) for v in (sol.get('energy_trace') or (sol.t, sol.y)))
        return s, t, y

    @pytest.mark.usefixtures('keep_energy_trace')
    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('F_atm', [200.0, 1000.0])
    def test_a_lid_melted_back_past_its_stop_returns_to_it(self, eos, F_atm):
        """A full lid melts back to its stop; any undershoot the integrator leaves below
        delta_lo is pulled back by the rate below the stop, which has the slope of the rate
        above it: at the call end the lid lies within 1e-3 of its lowest undershoot of delta_lo,
        or within 1e-8 of delta_lo, 1 % of the solver tolerance."""
        s, t, y = self._melted_back(eos, F_atm, 1.0, 0.01)
        d, lo = y[-2], s._lid_delta_lo
        k = int(np.argmin(d))
        assert d[k] < lo * (1.0 + 1e-6), 'the lid must reach its stop in this case'
        s._dSdt_single(float(t[k]), y[:, k])
        assert s._lid_last.rates.w > 0.999
        undershoot = lo - float(d[k])
        assert undershoot < lo - s._lid_lo_bound(lo)
        assert abs(float(d[-1]) - lo) <= max(1e-3 * abs(undershoot), 1e-8 * lo)

    @pytest.mark.usefixtures('keep_energy_trace')
    @pytest.mark.physics_invariant
    def test_the_rate_below_the_stop_pulls_a_melting_lid_back(self, eos):
        """At a melting state of the melt-back solve moved 1e-7 m below delta_lo, the stop factor
        is (delta - delta_lo) / delta_lo < 0 and the lid rate is positive; the JAX right-hand
        side gives the same rate as NumPy."""
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

        s, t, y = self._melted_back(eos, 200.0, 1.0, 0.01)
        lo = s._lid_delta_lo
        melting = []
        for k in np.flatnonzero((y[-2] > lo) & (y[-2] < 1.5 * lo)):
            s._dSdt_single(float(t[k]), y[:, k])
            if s._lid_last.rates.ddelta < 0.0:
                melting.append(k)
        assert melting, 'the solve must melt back through the ramp of the stop'
        x = y[:, melting[-1]].copy()
        x[-2] = lo - 1e-7
        want = np.asarray(s._dSdt_single(0.0, x), dtype=float)
        rates = s._lid_last.rates
        assert rates.stop == pytest.approx(-1e-7 / lo, rel=1e-6)
        assert rates.ddelta > 0.0
        got = _physical(_factory_rhs(s, s.jax_lid_params())[0], s._build_nondim_scales())(x)
        np.testing.assert_allclose(got[-2], want[-2], rtol=1e-9)

    @pytest.mark.usefixtures('keep_energy_trace')
    @pytest.mark.physics_invariant
    def test_a_lid_that_freezes_after_an_undershoot_grows_from_its_stop(self, eos):
        """When the flux from below falls under the prescribed flux after the lid reached its
        stop, the lid grows well past it, and a freezing state below the stop keeps the full
        rate (stop factor 1)."""
        s, t, y = self._melted_back(eos, 200.0, 100.0, 0.5)
        d, lo = y[-2], s._lid_delta_lo
        assert d.min() < lo * (1.0 + 1e-6)
        s._dSdt_single(float(t[-1]), y[:, -1])
        assert d[-1] > 2.0 * lo and s._lid_last.rates.ddelta > 0.0
        x = y[:, -1].copy()
        x[-2] = lo - 1e-7
        s._dSdt_single(0.0, x)
        assert s._lid_last.rates.stop == 1.0 and s._lid_last.rates.ddelta > 0.0

    def test_surface_loss_is_the_prescribed_flux(self, eos):
        """With a prescribed flux of 200 the top heat flux is 200 and the crust is below the base."""
        s = self._s(eos)
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[n - 1] = s._lid_S_sol + sl.LID_FLOOR_GAP + 0.5 * sl.LID_FLOOR_WIDTH
        y[-2:] = s._lid_start(y[n - 1])
        y[-2:] *= 20.0
        s._dSdt_single(0.0, y)
        ev = s._lid_last
        assert float(s.state._heat_flux[-1]) == pytest.approx(200.0, rel=1e-6)
        assert ev.surf.T_s < ev.T_b

    def test_short_run_closes_energy_and_reports_the_crust_surface(self, eos, monkeypatch):
        """A short flux-mode run closes its energy budget and reports T_magma and the crust surface."""
        s = self._s(eos, end=2.0)
        s.solve()
        sol = s._solution
        assert sol.status == 0
        ei = sol.energy_integrals
        assert abs(ei['solver_residual']) <= 1e-10 * abs(ei['F_int'])
        st = s.get_state()
        ev = s._lid_last
        T_node = float(np.asarray(s.state.phase_basic.temperature()).ravel()[-1])
        want = ev.rates.w * ev.T_b + (1.0 - ev.rates.w) * max(T_node, ev.T_b)
        assert st.T_magma == pytest.approx(want, rel=1e-9)
        assert st.lid_T_surface == ev.surf.T_s
        assert st.lid_conductance == pytest.approx(
            s._lid_k * max(sl.shape(ev.surf.s)[0], 0.1) / ev.delta, rel=1e-12
        )
        # the surface slope of the conductance is at least 0.1
        rhs = s._dSdt_single
        for slope in (0.15, 0.05):
            v = brentq(lambda x: sl.shape(x)[0] - slope, sl.LID_SHAPE_MIN, -1.0)

            def thinning(t, y, v=v):
                out = rhs(t, y)
                surf = dataclasses.replace(s._lid_last.surf, s=v)
                s._lid_last = dataclasses.replace(s._lid_last, surf=surf)
                return out

            monkeypatch.setattr(s, '_dSdt_single', thinning)
            G = s.get_state().lid_conductance
            assert G == pytest.approx(s._lid_k * max(slope, 0.1) / ev.delta, rel=1e-9)
        # the blended T_magma at a partial and at a full weight, where it differs from T_node
        for w in (0.37, 1.0):

            def weighted(t, y, w=w):
                out = rhs(t, y)
                rates = dataclasses.replace(s._lid_last.rates, w=w)
                s._lid_last = dataclasses.replace(s._lid_last, rates=rates)
                return out

            monkeypatch.setattr(s, '_dSdt_single', weighted)
            T_w = s.get_state().T_magma
            T_node = float(np.asarray(s.state.phase_basic.temperature()).ravel()[-1])
            T_b = s._lid_last.T_b
            assert T_w == pytest.approx(w * T_b + (1.0 - w) * max(T_node, T_b), rel=1e-12)
            assert abs(T_w - T_node) > 1.0

    def test_jax_flux_mode_matches_numpy(self, eos):
        """The JAX flux-mode surface state and weight match NumPy, including a flux at or below 0."""
        from aragog.jax import surface_lid as jl

        s = self._s(eos)
        lp = s.jax_lid_params()
        assert float(lp.flux) == 1.0
        T_b = s._lid_T_sol
        y = np.array([3.0, 3.0 * float(s._lid_hv.profile_heat(0.0, 1300.0, T_b))])
        surf_j = jl.surface_state(
            y[0], y[1], T_b, s._lid_k, 1.0, 255.0, sl.LID_DELTA_FLOOR, lp.e, lp.flux, 100.0
        )
        surf_n = sl.flux_surface_state(
            y[0], y[1], T_b, s._lid_k, 100.0, sl.LID_DELTA_FLOOR, s._lid_hv
        )
        assert float(surf_j[0]) == pytest.approx(surf_n.T_s, rel=1e-9)
        assert float(surf_j[1]) == pytest.approx(surf_n.F_s, rel=1e-9)
        on = s._lid_delta_on
        for F_b, T_s in (
            (10.0, T_b - 100.0),
            (1.0e4, T_b - 1.0),
            (0.0, T_b - 5.0),
            (-2.0, T_b - 5.0),
            (7.0, T_b),
            (7.0, T_b + 3.0),
            (s._lid_k * 100.0 / on, T_b - 100.0),
            (3.0e4, T_b - 3.0e4 * on / s._lid_k),
            (3.0e4, T_b - 1.0e-3),
            (50.0, 300.0),
        ):
            assert float(
                jl.flux_weight(F_b, T_b, T_s, s._lid_k, 1.0, 255.0, on)
            ) == pytest.approx(
                sl.flux_weight(F_b, T_b, T_s, s._lid_k, 1.0, 255.0, on), rel=1e-12, abs=1e-14
            )
        for F_atm in (-5.0, 0.0):
            surf_j = jl.surface_state(
                y[0], y[1], T_b, s._lid_k, 1.0, 255.0, sl.LID_DELTA_FLOOR, lp.e, lp.flux, F_atm
            )
            assert float(surf_j[0]) == T_b - sl.LID_DT_MIN

    def test_a_lid_at_the_limit_of_its_profile_is_reported(self, eos, caplog):
        """A lid under a flux of 1e4 reaches the minimum surface temperature and logs a warning."""
        s = self._s(eos, F_atm=1.0e4)
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[n - 1] = s._lid_S_sol + sl.LID_FLOOR_GAP + 0.5 * sl.LID_FLOOR_WIDTH
        T_b = s._lid_T_sol
        y[-2:] = [1.0e4, 1.0e4 * float(s._lid_hv.profile_heat(0.0, 300.0, T_b))]
        s._dSdt_single(0.0, y)
        ev = s._lid_last
        assert ev.surf.T_s == sl.LID_T_S_MIN
        assert ev.surf.F_s < 1.0e4
        assert ev.rates.w > 0.5
        with caplog.at_level('WARNING', logger='fwl.aragog.solver.entropy_solver'):
            s._check_lid_step(s._lid_delta_lo, 0, 0.0)
        assert 'at a limit of its profile' in caplog.text


NOT_BOOL = st.one_of(
    st.integers(),
    st.floats(allow_nan=True),
    st.text(max_size=5),
    st.none(),
    st.lists(st.booleans(), max_size=2),
)
GOOD_LID = dict(
    lid_delta_on=1.0,
    lid_delta_lo=0.5,
    lid_handover_cells=1,
    lid_ra_crit=1000.0,
    core_bc='quasi_steady',
    param_utbl=False,
)


@pytest.mark.unit
@settings(max_examples=80, deadline=None)
@given(NOT_BOOL, st.booleans())
def test_lid_mush_base_refuses_every_other_type(value, subgrid):
    """Any non-bool lid_mush_base is refused with 'must be true or false'."""
    from aragog.config.boundary import check_lid_mush_base

    with pytest.raises(ValueError, match='lid_mush_base must be true or false'):
        check_lid_mush_base(value, subgrid)


@pytest.mark.unit
@settings(max_examples=40, deadline=None)
@given(st.booleans(), st.booleans())
def test_lid_mush_base_needs_the_lid(mush, subgrid):
    """lid_mush_base true without subgrid_lid is refused; other combinations return None."""
    from aragog.config.boundary import check_lid_mush_base

    if mush and not subgrid:
        with pytest.raises(ValueError, match='needs subgrid_lid'):
            check_lid_mush_base(mush, subgrid)
    else:
        assert check_lid_mush_base(mush, subgrid) is None


@pytest.mark.unit
@settings(max_examples=120, deadline=None)
@given(st.booleans(), st.booleans(), st.integers(min_value=0, max_value=6))
def test_outer_boundary_rule_of_the_lid(subgrid, mush, bc):
    """The lid runs on the grey body and the fixed surface temperature, and on the prescribed
    flux only with the mush base."""
    from aragog.config.boundary import check_subgrid_lid

    allowed = not subgrid or bc in (1, 5) or (bc == 4 and mush)
    args = dict(GOOD_LID, outer_boundary_condition=bc, lid_mush_base=mush)
    if allowed:
        assert check_subgrid_lid(subgrid, **args) is None
    else:
        with pytest.raises(ValueError, match='outer_boundary_condition'):
            check_subgrid_lid(subgrid, **args)


FLUX = st.floats(min_value=-1e7, max_value=1e7, allow_nan=False)


@pytest.mark.unit
@settings(max_examples=120, deadline=None)
@given(
    st.floats(min_value=-1e4, max_value=1e4, allow_nan=False),
    st.floats(min_value=0.0, max_value=1e4, allow_nan=False),
)
def test_floor_weight_does_not_fall_with_entropy(S, dS):
    """The floor weight does not decrease when the entropy rises."""
    assert sl.floor_weight(S + dS, 0.0) >= sl.floor_weight(S, 0.0)


@pytest.mark.unit
@settings(max_examples=120, deadline=None)
@given(
    st.floats(min_value=0.0, max_value=1e12, allow_nan=False),
    st.floats(min_value=1.0, max_value=1e5, allow_nan=False),
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    FLUX,
    st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    st.floats(min_value=0.0, max_value=1e7, allow_nan=False),
)
def test_base_flux_lies_between_its_two_limits(Phi, h, frac, F_lo, g, q_conv):
    """The base flux lies between the flux from below (g = 0) and the floor flux plus convection (g = 1)."""
    delta = frac * h
    F_k = sl.floor_flux(Phi, h, delta)
    assert F_k >= 0.0
    F_b = sl.mush_base_flux(Phi, h, delta, F_lo, g, q_conv)
    lo, hi = sorted((F_lo, F_k + q_conv))
    assert lo - 1e-9 * (abs(lo) + 1.0) <= F_b <= hi + 1e-9 * (abs(hi) + 1.0)
    assert sl.mush_base_flux(Phi, h, delta, F_lo, 0.0, q_conv) == F_lo
    assert sl.mush_base_flux(Phi, h, delta, F_lo, 1.0, q_conv) == pytest.approx(
        F_k + q_conv, rel=1e-12, abs=1e-6
    )


@pytest.mark.smoke
@needs_eos
class TestRestore:
    @pytest.fixture(scope='class')
    def solver(self):
        return _solver(entropy_eos_copy(EOS_DIR))

    @settings(
        max_examples=30,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        st.floats(min_value=1.0e-3, max_value=1e4),
        st.floats(min_value=-1e12, max_value=1e12),
        st.floats(min_value=-500.0, max_value=2000.0),
    )
    def test_a_resume_keeps_the_lid_bitwise_over_any_top_cell(self, solver, delta, E, dS):
        """A set lid starts unchanged, bit for bit, over a molten and over a solid top cell."""
        solver.set_initial_lid(delta, E)
        try:
            assert np.array_equal(solver._lid_start(solver._lid_S_sol + dS), [delta, E])
        finally:
            solver.set_initial_lid(None)

    def test_only_a_new_lid_needs_a_molten_top_cell(self):
        """A phantom lid is refused below the floor gap above the solidus and starts from there
        on; a lid carried from a solve starts over any top cell unchanged."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=1.0e-3)
        S = s._lid_S_sol
        for dS in (-10.0, 0.99 * sl.LID_FLOOR_GAP):
            with pytest.raises(ValueError, match='below the floor'):
                s._lid_start(S + dS)
        assert s._lid_start(S + 1.01 * sl.LID_FLOOR_GAP)[0] == s._lid_delta_lo
        s.solve()
        carried = s._previous_lid()
        assert carried is not None and carried[0] > 0.0
        for dS in (-10.0, 0.99 * sl.LID_FLOOR_GAP):
            assert np.array_equal(s._lid_start(S + dS), carried)

    def test_a_handed_over_state_may_resume_below_the_floor(self, solver):
        """A handed-over lid (0, 0) restarts unchanged with a top cell below the solidus."""
        solver.set_initial_lid(0.0, 0.0)
        try:
            start = solver._lid_start(solver._lid_S_sol - 50.0)
        finally:
            solver.set_initial_lid(None)
        assert np.array_equal(start, [0.0, 0.0])


def _flux_lid_run(hv, T_b, k, delta0, E0, F_atm, F_b, t_yr, H=None, w_of=None):
    """Lid states of the flux mode against time at a fixed flux from the atmosphere and a fixed
    delivery ``F_b``: the rates of :func:`aragog.surface_lid.lid_rates` in a stiff integrator."""
    from scipy.integrate import solve_ivp

    H_f, H_b, rho = H or (3.5e9, 0.0, 3000.0)
    floor = sl.LID_DELTA_FLOOR

    def rhs(_t, y):
        surf = sl.flux_surface_state(y[0], y[1], T_b, k, F_atm, floor, hv)
        r = sl.lid_rates(
            delta=y[0],
            E_lid=y[1],
            surf=surf,
            F_b=F_b,
            F_grid=F_atm,
            w=w_of(F_b, surf),
            rho=rho,
            H_f=H_f,
            T_b=T_b,
            H_b=H_b,
            hv=hv,
            h_top=1.0e6,
            delta_lo=0.5,
            heating=0.0,
        )
        return [r.ddelta, r.dE]

    yr = 3.15576e7
    sol = solve_ivp(
        rhs, (0.0, t_yr * yr), [delta0, E0], method='Radau', rtol=1e-7, atol=[1e-3, 1.0]
    )
    assert sol.status == 0
    y = sol.y[:, -1]
    return y[0], y[1], sl.flux_surface_state(y[0], y[1], T_b, k, F_atm, floor, hv)


@pytest.mark.smoke
@needs_eos
class TestFluxLidKnownAnswers:
    @pytest.fixture(scope='class')
    def s(self):
        return _solver(entropy_eos_copy(EOS_DIR))

    @staticmethod
    def _w(s):
        return lambda F_b, surf: sl.flux_weight(
            F_b, s._lid_T_sol, surf.T_s, s._lid_k, 1.0, 255.0, s._lid_delta_on
        )

    @pytest.mark.parametrize('F, delta0', [(1.0, 1000.0), (0.3, 3000.0), (5.0, 100.0)])
    def test_steady_crust_keeps_delta_and_the_conduction_law(self, s, F, delta0):
        """F_atm = F_b: delta holds and ``delta = k (T_b - T_s) / F``."""
        T_b, k, hv = s._lid_T_sol, s._lid_k, s._lid_hv
        T_s = T_b - F * delta0 / k
        E0 = delta0 * float(hv.profile_heat(0.0, T_s, T_b))
        delta, _E, surf = _flux_lid_run(hv, T_b, k, delta0, E0, F, F, 1.0e5, w_of=self._w(s))
        assert delta == pytest.approx(delta0, rel=1e-3)
        assert surf.T_s == pytest.approx(T_s, rel=1e-2)
        assert k * (T_b - surf.T_s) / F == pytest.approx(delta, rel=1e-2)

    def test_a_crust_off_the_linear_profile_relaxes_to_the_conduction_law(self, s):
        """A crust off the linear profile relaxes to the linear profile (shape s = 0, surface
        slope 1) and the conduction law."""
        T_b, k, hv = s._lid_T_sol, s._lid_k, s._lid_hv
        F, delta0 = 5.0, 100.0
        E0 = delta0 * float(hv.profile_heat(1.0, T_b - 2.0 * F * delta0 / k, T_b))
        delta, _E, surf = _flux_lid_run(hv, T_b, k, delta0, E0, F, F, 1.0e5, w_of=self._w(s))
        assert surf.s == pytest.approx(0.0, abs=1e-2)
        assert k * (T_b - surf.T_s) / F == pytest.approx(delta, rel=1e-2)

    def test_growth_above_the_delivery_runs_at_the_stefan_rate(self, s):
        """With a surface flux above the delivery, the lid grows at the Stefan rate within 5 percent."""
        T_b, k, hv = s._lid_T_sol, s._lid_k, s._lid_hv
        F, F_b, delta0 = 1.5, 1.0, 1000.0
        H_f, H_b = 3.5e9, 0.0
        E0 = delta0 * float(hv.profile_heat(0.0, T_b - F * delta0 / k, T_b))
        t = 1.0e3
        delta, _E, surf = _flux_lid_run(hv, T_b, k, delta0, E0, F, F_b, t, w_of=self._w(s))
        want = (surf.q_b - F_b) / (H_f - H_b) * t * 3.15576e7
        assert want > 1.0
        assert delta - delta0 == pytest.approx(want, rel=0.05)

    @pytest.mark.parametrize('F_atm', [0.0, -5.0, -1e4])
    def test_no_surface_flux_leaves_no_crust_above_the_base_temperature(self, s, F_atm):
        """A surface flux of 0 or below keeps the surface 1 K below the base; a surface at the base has weight 0."""
        T_b, k, hv = s._lid_T_sol, s._lid_k, s._lid_hv
        surf = sl.flux_surface_state(100.0, 1.0e12, T_b, k, F_atm, sl.LID_DELTA_FLOOR, hv)
        assert surf.T_s == T_b - sl.LID_DT_MIN
        assert sl.flux_weight(10.0, T_b, T_b, k, 1.0, 255.0, s._lid_delta_on) == 0.0

    def test_weight_is_the_steady_crust_under_the_surface(self, s):
        """Below ``T_b`` the weight is the existence weight of the steady crust under that surface,
        ``delta_eq = k (T_b - T_s) / F_b``: 0.5 where ``delta_eq = delta_on``."""
        k, T_b, on = s._lid_k, s._lid_T_sol, s._lid_delta_on
        for T_s in (1.0, 300.0, T_b - 30.0, T_b - 1.0e-3):
            want = sl.existence_weight(50.0, T_b, k, 1.0, 255.0, on, T_surf=T_s)
            assert sl.flux_weight(50.0, T_b, T_s, k, 1.0, 255.0, on) == want
        F_b = k * 100.0 / on
        T_half = T_b - 100.0
        assert sl.flux_weight(F_b, T_b, T_half, k, 1.0, 255.0, on) == pytest.approx(
            0.5, abs=1e-12
        )
        # no grey-body crust: a large surface drop under a small delivery carries a full lid
        assert sl.flux_weight(50.0, T_b, 300.0, k, 1.0, 255.0, on) > 0.99999
        assert sl.flux_weight(50.0, T_b, T_b, k, 1.0, 255.0, on) == 0.0
        assert sl.flux_weight(-3.0, T_b, T_b - 1.0, k, 1.0, 255.0, on) == 1.0

    def test_weight_has_no_step_at_the_base_temperature(self, s):
        """As the surface warms to ``T_b`` the weight falls to 0 without a step."""
        k, T_b, on = s._lid_k, s._lid_T_sol, s._lid_delta_on
        F_b = 3.0e4
        ws = [
            sl.flux_weight(F_b, T_b, T_b - dT, k, 1.0, 255.0, on)
            for dT in (100.0, 30.0, 10.0, 3.0, 1e-3)
        ]
        assert all(a >= b for a, b in zip(ws, ws[1:]))
        assert ws[-1] == 0.0
        assert sl.flux_weight(F_b, T_b, T_b - 1e-3, k, 1.0, 255.0, on) < 1e-9

    @given(dT1=st.floats(1e-6, 2000.0), dT2=st.floats(1e-6, 2000.0), F_b=st.floats(1e-3, 1e6))
    @settings(
        max_examples=200,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    def test_weight_falls_as_the_surface_warms(self, s, dT1, dT2, F_b):
        """A warmer held surface (smaller drop below ``T_b``) never carries a larger weight."""
        k, T_b, on = s._lid_k, s._lid_T_sol, s._lid_delta_on
        lo, hi = sorted((dT1, dT2))
        hi, lo = min(hi, T_b - 1.0), min(lo, T_b - 1.0)
        w_warm = sl.flux_weight(F_b, T_b, T_b - lo, k, 1.0, 255.0, on)
        w_cold = sl.flux_weight(F_b, T_b, T_b - hi, k, 1.0, 255.0, on)
        assert 0.0 <= w_warm <= w_cold <= 1.0


def _mush_states(s):
    """Top cells across the floor band and above it, with lids of 1 m to 1 km and a hand-over."""
    n = s._n_stag
    T_b = s._lid_T_sol
    for dS, d, T_s in (
        (sl.LID_FLOOR_GAP, 3.0, 1800.0),
        (sl.LID_FLOOR_GAP + 0.3 * sl.LID_FLOOR_WIDTH, 30.0, 1500.0),
        (sl.LID_FLOOR_GAP + 0.8 * sl.LID_FLOOR_WIDTH, 1000.0, 900.0),
        (40.0, 300.0, 1200.0),
        (700.0, 1.0, 2000.0),
        (700.0, 0.0, T_b),
    ):
        y = s._S0.copy()
        y[:n] = np.linspace(3050.0, 3000.0, n)
        y[n - 1] = s._lid_S_sol + dS
        y[-2:] = (d, d * float(s._lid_hv.profile_heat(0.0, T_s, T_b)))
        yield y


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize('outer', [1, 4])
def test_jax_factory_rhs_matches_on_the_mush_base(outer):
    """The factory that PROTEUS uses against the NumPy right-hand side, grey body and flux. The
    last 2 states have 4 solid cells at the top, with a lid and without one: only the lid makes
    the solid cells conduct to the crystallisation front."""
    from aragog.parser import SolidRheologyParams
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

    p = _build(
        core_bc='quasi_steady',
        outer_bc=outer,
        inner_bc=2,
        n_nodes=10,
        end_time=1.0,
        **({'outer_bc_value': 200.0} if outer == 4 else {}),
    )
    p.boundary_conditions.subgrid_lid = True
    p.boundary_conditions.lid_mush_base = True
    p.boundary_conditions.normalize()
    p.phase_solid.rheology = SolidRheologyParams(
        enabled=True, stress_closure_mode='local', lid_base_mode='fixed'
    )
    s = EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR))
    s.initialize()
    s.set_initial_entropy(3050.0)
    rhs_fn, _, info = _factory_rhs(s, s.jax_lid_params())
    assert info['lid'] and rhs_fn.lid
    f, n = _physical(rhs_fn, s._build_nondim_scales()), 0
    top = s._n_stag - 1
    states = list(_mush_states(s))
    crust = np.r_[np.full(top - 3, 3050.0), s._lid_S_sol_stag[-4:] - 100.0, states[0][-2:]]
    states += [crust, np.r_[crust[:-2], 0.0, 0.0]]
    for y in states:
        want = np.asarray(s._dSdt_single(0.0, y), dtype=float)
        got = f(y)
        n += 1
        np.testing.assert_allclose(got[-2:], want[-2:], rtol=1e-9, atol=1e-300)
        atol = 1e-12 * np.abs(want[: s._n_stag]).max()
        assert atol > 0.0
        np.testing.assert_allclose(got[top], want[top], rtol=1e-9, atol=atol)
        np.testing.assert_allclose(got[:top], want[:top], rtol=1e-12, atol=atol)
    assert info['rhs_calls'] == n


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(st.floats(min_value=1.0e-3, max_value=1.0e5), st.integers(0, 6), st.booleans())
def test_the_lid_is_held_at_the_surface_temperature_on_the_flux_boundary_with_the_mush(
    T, bc, mush
):
    """The held lid surface is surface_temperature only with outer boundary 4 and the mush base."""
    from aragog.config.boundary import held_lid_surface

    assert held_lid_surface(bc, mush, None) is None
    assert held_lid_surface(bc, mush, T) == (T if bc == 4 and mush else None)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(
    st.one_of(
        st.floats(max_value=0.0),
        st.just(float('nan')),
        st.just(float('inf')),
        st.booleans(),
        st.text(max_size=3),
    )
)
def test_lid_surface_flux_cap_refuses_every_other_value(value):
    """A lid_surface_flux_cap that is not a finite positive number is refused by name."""
    from aragog.config.boundary import check_lid_surface_flux_cap

    with pytest.raises(ValueError, match='lid_surface_flux_cap'):
        check_lid_surface_flux_cap(value, 4, True, 500.0)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(
    st.floats(min_value=1.0e-3, max_value=1.0e7),
    st.integers(0, 6),
    st.booleans(),
    st.one_of(st.none(), st.just(500.0)),
)
def test_lid_surface_flux_cap_needs_the_held_surface(C, bc, mush, T_held):
    """lid_surface_flux_cap needs boundary 4, the mush base and a held surface temperature."""
    from aragog.config.boundary import check_lid_surface_flux_cap

    assert check_lid_surface_flux_cap(None, bc, mush, T_held) is None
    if bc == 4 and mush and T_held is not None:
        assert check_lid_surface_flux_cap(C, bc, mush, T_held) is None
    else:
        with pytest.raises(ValueError, match='lid_surface_flux_cap'):
            check_lid_surface_flux_cap(C, bc, mush, T_held)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(
    st.one_of(
        st.floats(max_value=-1.0e-300),
        st.just(float('nan')),
        st.just(float('inf')),
        st.booleans(),
        st.text(max_size=3),
    )
)
def test_lid_surface_flux_slope_refuses_every_other_value(value):
    """A lid_surface_flux_slope that is not a finite number of 0 or above is refused by name."""
    from aragog.config.boundary import check_lid_surface_flux_slope

    with pytest.raises(ValueError, match='lid_surface_flux_slope'):
        check_lid_surface_flux_slope(value, 1.0e3)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(st.floats(min_value=0.0, max_value=1.0e5), st.one_of(st.none(), st.just(1.0e3)))
def test_lid_surface_flux_slope_needs_the_cap(Fp, cap):
    """lid_surface_flux_slope needs lid_surface_flux_cap."""
    from aragog.config.boundary import check_lid_surface_flux_slope

    assert check_lid_surface_flux_slope(None, cap) is None
    if cap is not None:
        assert check_lid_surface_flux_slope(Fp, cap) is None
    else:
        with pytest.raises(ValueError, match='lid_surface_flux_slope'):
            check_lid_surface_flux_slope(Fp, cap)


_HV_LIN = sl.LidEnthalpy.linear(3000.0, 1200.0, 1400.0, 0.0)


def _robin_args(delta=100.0, T_s0=600.0, C=None, T_held=500.0):
    """A linear lid at a held 500 K surface and a cap half its held flux."""
    E = delta * float(_HV_LIN.profile_heat(0.0, T_s0, 1400.0))
    held = sl.fixed_surface_state(delta, E, 1400.0, 3.0, T_held, sl.LID_DELTA_FLOOR, _HV_LIN)
    return delta, E, (0.5 * held.F_s if C is None else C), T_held


@pytest.mark.unit
def test_robin_state_with_zero_slope_is_the_cap_state():
    """F' = 0 gives the state of the flux cap, field for field."""
    delta, E, C, T_held = _robin_args()
    a = sl.robin_surface_state(
        delta, E, 1400.0, 3.0, C, 0.0, T_held, sl.LID_DELTA_FLOOR, _HV_LIN
    )
    b = sl.flux_surface_state(delta, E, 1400.0, 3.0, C, sl.LID_DELTA_FLOOR, _HV_LIN)
    assert a == b


@pytest.mark.unit
@pytest.mark.parametrize('Fp', [1.0, 30.0, 300.0])
def test_robin_state_carries_the_cap_plus_the_slope(Fp):
    """The surface carries ``C + F' (T_s - T_held)`` by conduction, at a surface above the held one."""
    delta, E, C, T_held = _robin_args()
    r = sl.robin_surface_state(
        delta, E, 1400.0, 3.0, C, Fp, T_held, sl.LID_DELTA_FLOOR, _HV_LIN
    )
    assert r.clipped == 0
    assert T_held < r.T_s < 1400.0 - sl.LID_DT_MIN
    assert r.F_s == pytest.approx(C + Fp * (r.T_s - T_held), rel=1e-9)
    assert r.F_s > C


@pytest.mark.unit
@settings(max_examples=100, deadline=None)
@given(
    Fp1=st.floats(0.0, 1.0e3),
    Fp2=st.floats(0.0, 1.0e3),
    frac=st.floats(0.05, 0.95),
    delta=st.floats(1.0, 1.0e4),
)
def test_robin_surface_is_cooler_for_a_steeper_slope(Fp1, Fp2, frac, delta):
    """Above the held surface a larger slope never gives a warmer surface."""
    lo, hi = sorted((Fp1, Fp2))
    d, E, _, T_held = _robin_args(delta=delta)
    held = sl.fixed_surface_state(d, E, 1400.0, 3.0, T_held, sl.LID_DELTA_FLOOR, _HV_LIN)
    C = frac * held.F_s
    a = sl.robin_surface_state(d, E, 1400.0, 3.0, C, lo, T_held, sl.LID_DELTA_FLOOR, _HV_LIN)
    b = sl.robin_surface_state(d, E, 1400.0, 3.0, C, hi, T_held, sl.LID_DELTA_FLOOR, _HV_LIN)
    assert b.T_s <= a.T_s + 1e-9 * a.T_s


def _held_solver(
    eos, T_held, F_atm=200.0, end=1.0, n_nodes=10, thin=False, cap=None, slope=None
):
    return _solver(
        eos,
        end=end,
        n_nodes=n_nodes,
        outer=4,
        F_atm=F_atm,
        thin=thin,
        surface_temperature=T_held,
        lid_surface_flux_cap=cap,
        lid_surface_flux_slope=slope,
    )


@pytest.mark.smoke
@needs_eos
class TestHeldSurface:
    @pytest.fixture(scope='class')
    def eos(self):
        return entropy_eos_copy(EOS_DIR)

    @staticmethod
    def _state(s, delta, T_s, dS=40.0):
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[n - 1] = s._lid_S_sol + dS
        y[-2:] = (delta, delta * float(s._lid_hv.profile_heat(0.0, T_s, s._lid_T_sol)))
        return y

    def test_surface_loss_is_the_conduction_to_the_held_surface(self, eos):
        """The surface flux does not read the flux value of the boundary."""
        out = []
        for F_atm in (200.0, 5.0e4):
            s = _held_solver(eos, 500.0, F_atm=F_atm)
            s._dSdt_single(0.0, self._state(s, 100.0, 500.0))
            ev = s._lid_last
            assert ev.rates.w == 1.0
            assert ev.surf.T_s == 500.0
            out.append(float(s.state._heat_flux[-1]))
        assert out[0] == out[1]
        assert out[0] == pytest.approx(s._lid_k * (s._lid_T_sol - 500.0) / 100.0, rel=1e-6)

    def test_a_cap_above_the_held_flux_leaves_the_held_state(self, eos):
        """Below the cap the lid is the held state, bit for bit."""
        y = None
        out = []
        for cap in (None, 1.0e9):
            s = _held_solver(eos, 500.0, cap=cap)
            y = self._state(s, 100.0, 500.0) if y is None else y
            dS = np.asarray(s._dSdt_single(0.0, y), dtype=float)
            out.append((dS, s._lid_last.surf.T_s, float(s.state._heat_flux[-1])))
        np.testing.assert_array_equal(out[0][0], out[1][0])
        assert out[0][1:] == out[1][1:] == (500.0, out[0][2])

    def test_a_cap_below_the_held_flux_sets_the_surface_flux(self, eos):
        """Above the cap the lid surface carries the cap, at a surface above the held one."""
        s = _held_solver(eos, 500.0)
        y = self._state(s, 100.0, 500.0)
        s._dSdt_single(0.0, y)
        F_held = float(s._lid_last.surf.F_s)
        C = 0.5 * F_held
        s = _held_solver(eos, 500.0, cap=C)
        s._dSdt_single(0.0, y)
        ev = s._lid_last
        assert ev.rates.w == 1.0
        assert ev.surf.F_s == pytest.approx(C, rel=1e-9)
        assert ev.surf.T_s > 500.0
        assert float(s.state._heat_flux[-1]) == pytest.approx(C, rel=1e-9)

    def test_a_cap_with_a_slope_takes_the_robin_flux(self, eos):
        """With a slope the capped lid carries ``C + F' (T_s - T_held)``; a slope of 0 is the cap
        state bit for bit."""
        s = _held_solver(eos, 500.0)
        y = self._state(s, 100.0, 500.0)
        s._dSdt_single(0.0, y)
        C = 0.5 * float(s._lid_last.surf.F_s)
        out = []
        for slope in (None, 0.0):
            s = _held_solver(eos, 500.0, cap=C, slope=slope)
            out.append(np.asarray(s._dSdt_single(0.0, y), dtype=float))
        np.testing.assert_array_equal(out[0], out[1])
        s = _held_solver(eos, 500.0, cap=C, slope=30.0)
        s._dSdt_single(0.0, y)
        ev = s._lid_last
        assert ev.surf.T_s > 500.0
        assert ev.surf.F_s == pytest.approx(C + 30.0 * (ev.surf.T_s - 500.0), rel=1e-9)
        assert ev.surf.F_s > C
        assert float(s.state._heat_flux[-1]) == pytest.approx(float(ev.surf.F_s), rel=1e-9)

    def test_change_of_the_slope_between_calls_is_read(self, eos):
        """A slope set between calls takes effect; a negative slope set later is refused at the solve."""
        s = _held_solver(eos, 500.0)
        y = self._state(s, 100.0, 500.0)
        s._dSdt_single(0.0, y)
        C = 0.5 * float(s._lid_last.surf.F_s)
        s.parameters.boundary_conditions.lid_surface_flux_cap = C
        s._dSdt_single(0.0, y)
        F0 = float(s._lid_last.surf.F_s)
        s.parameters.boundary_conditions.lid_surface_flux_slope = 30.0
        s._dSdt_single(0.0, y)
        assert float(s._lid_last.surf.F_s) > F0
        s.parameters.boundary_conditions.lid_surface_flux_slope = -1.0
        with pytest.raises(ValueError, match='lid_surface_flux_slope'):
            s.solve()

    def test_change_of_the_cap_between_calls_is_read(self, eos):
        """A cap set between calls takes effect; a negative cap set later is refused at the solve."""
        s = _held_solver(eos, 500.0)
        y = self._state(s, 100.0, 500.0)
        s._dSdt_single(0.0, y)
        C = 0.25 * float(s._lid_last.surf.F_s)
        s.parameters.boundary_conditions.lid_surface_flux_cap = C
        s._dSdt_single(0.0, y)
        assert s._lid_last.surf.F_s == pytest.approx(C, rel=1e-9)
        s.parameters.boundary_conditions.lid_surface_flux_cap = -1.0
        with pytest.raises(ValueError, match='lid_surface_flux_cap'):
            s.solve()

    @pytest.mark.parametrize('frac, slope', [(0.5, None), (2.0, None), (0.5, 30.0), (0.5, 0.0)])
    def test_jax_factory_matches_numpy_with_the_cap(self, eos, frac, slope):
        """The JAX factory matches NumPy at caps of 0.5 and 2 times the held flux, Jacobian finite."""
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

        s = _held_solver(eos, 500.0)
        y0 = self._state(s, 100.0, 500.0)
        s._dSdt_single(0.0, y0)
        s = _held_solver(eos, 500.0, cap=frac * float(s._lid_last.surf.F_s), slope=slope)
        rhs_fn, jac, _ = _factory_rhs(s, s.jax_lid_params())
        sc = s._build_nondim_scales()
        f, top = _physical(rhs_fn, sc), s._n_stag - 1
        states = [y0, *_mush_states(s)]
        wants = [np.asarray(s._dSdt_single(0.0, y), dtype=float) for y in states]
        # y0 is the held steady lid: its dE cancels to round-off of terms near the largest dE
        atol_lid = 1e-12 * max(np.abs(w[-2:]).max() for w in wants)
        for y, want in zip(states, wants):
            s._dSdt_single(0.0, y)
            got = f(y)
            atol = 1e-12 * np.abs(want[: s._n_stag]).max()
            np.testing.assert_allclose(got[-2:], want[-2:], rtol=1e-9, atol=atol_lid)
            np.testing.assert_allclose(got[top], want[top], rtol=1e-9, atol=atol)
            x = (y - sc.state_offset) / sc.state_scale
            J = np.zeros((x.size, x.size))
            assert jac(0.0, x, np.zeros(x.size), J) == 0
            assert np.all(np.isfinite(J))

    def test_a_surface_at_or_above_the_base_hands_the_surface_to_the_flux(self, eos):
        """A held surface at or above the base falls back to the prescribed flux with weight 0."""
        s = _held_solver(eos, 1.0e4, F_atm=123.0)
        s._dSdt_single(0.0, self._state(s, 100.0, 500.0, dS=sl.LID_FLOOR_WIDTH * 3.0))
        ev = s._lid_last
        assert ev.surf.T_s == s._lid_T_sol - sl.LID_DT_MIN
        assert ev.rates.w == 0.0
        assert float(s.state._heat_flux[-1]) == 123.0

    def test_change_of_the_held_surface_between_calls_is_read(self, eos):
        """A held surface temperature set between calls is used by the next call."""
        s = _held_solver(eos, 500.0)
        y = self._state(s, 100.0, 500.0)
        s._dSdt_single(0.0, y)
        s.parameters.boundary_conditions.surface_temperature = 800.0
        s._dSdt_single(0.0, y)
        assert s._lid_last.surf.T_s == 800.0

    def test_bad_value_set_between_calls_is_refused_at_the_solve(self, eos):
        """A negative held surface temperature set after setup is refused at the solve, by name."""
        s = _held_solver(eos, 500.0)
        s.parameters.boundary_conditions.surface_temperature = -3.0
        with pytest.raises(ValueError, match='surface_temperature'):
            s.solve()

    def test_jax_factory_matches_numpy_with_the_held_surface(self, eos):
        """The JAX factory matches NumPy for six mush states with a held surface at 500 K."""
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

        s = _held_solver(eos, 500.0)
        rhs_fn, _, info = _factory_rhs(s, s.jax_lid_params())
        f, top = _physical(rhs_fn, s._build_nondim_scales()), s._n_stag - 1
        for y in _mush_states(s):
            want = np.asarray(s._dSdt_single(0.0, y), dtype=float)
            got = f(y)
            atol = 1e-12 * np.abs(want[: s._n_stag]).max()
            np.testing.assert_allclose(got[-2:], want[-2:], rtol=1e-9, atol=1e-300)
            np.testing.assert_allclose(got[top], want[top], rtol=1e-9, atol=atol)
        assert info['rhs_calls'] == 6

    @pytest.mark.parametrize(
        'T_held, F_atm',
        [(500.0, 200.0), (1.0e4, 200.0), (None, -5.0), (None, 0.0), (None, 200.0)],
    )
    def test_jax_jacobian_is_finite_and_the_flux_goes_to_the_grid(self, eos, T_held, F_atm):
        """A surface at or above the base leaves the profile with no temperature drop."""
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs

        s = _held_solver(eos, T_held, F_atm=F_atm)
        _, jac, _ = _factory_rhs(s, s.jax_lid_params())
        sc = s._build_nondim_scales()
        for y in _mush_states(s):
            x = (y - sc.state_offset) / sc.state_scale
            J = np.zeros((x.size, x.size))
            assert jac(0.0, x, np.zeros(x.size), J) == 0
            assert np.all(np.isfinite(J))

    @pytest.mark.parametrize('form', ['parallel', 'series'])
    def test_flux_of_the_interior_against_the_balance_of_the_atmosphere(self, eos, form):
        """At partial weight the interior sums the lid and the open part. A parallel balance of
        the atmosphere is that sum; a series balance differs by w (F_lid - F_atm)."""
        from scipy.optimize import brentq

        sig, T_eq, G_skin = 5.670374419e-8, 255.0, 200.0
        s = _held_solver(eos, 1000.0, F_atm=5.0e4, thin=True)
        n = s._n_stag
        y = np.empty(n + 2)
        # entropy above the solidus and bracket with one balance at partial weight per form:
        # parallel 3 balances (w 0.97, 0.71, 0.10) and the bracket takes w 0.71; series 1 at w 0.60
        dS, lo, hi = (67.0, 850.0, 950.0) if form == 'parallel' else (78.0, T_eq + 1.0, 1400.0)
        y[:n] = np.asarray(eos.solidus_entropy(s._P_stag_flat), float).ravel() + dS
        y[-2:] = (0.6, 0.6 * float(s._lid_hv.profile_heat(0.0, 1000.0, s._lid_T_sol)))
        bc = s.parameters.boundary_conditions

        def balance(T_held):
            """Lid state and flux of the atmosphere balance at a held surface."""
            bc.surface_temperature = T_held
            s._dSdt_single(0.0, y)
            ev = s._lid_last
            w, T_b = float(ev.rates.w), float(ev.T_b)
            G_lid = s._lid_k * max(sl.shape(ev.surf.s)[0], 0.1) / ev.delta
            T_node = float(np.asarray(s.state.phase_basic.temperature()).ravel()[-1])
            if form == 'parallel':
                F = w * G_lid * (T_b - T_held) + (1.0 - w) * G_skin * (T_node - T_held)
            else:
                T_melt = w * T_b + (1.0 - w) * T_node
                F = (T_melt - T_held) / (w / G_lid + (1.0 - w) / G_skin)
            return w, G_lid, T_b, T_node, F

        g = lambda v: sig * (v**4 - T_eq**4) - balance(v)[4]  # noqa: E731
        assert g(lo) * g(hi) < 0.0
        T = brentq(g, lo, hi, xtol=1e-9)
        w, G_lid, T_b, T_node, F_atm = balance(T)
        assert 0.1 < w < 0.9  # the balance sits at a partial weight
        assert F_atm == pytest.approx(sig * (T**4 - T_eq**4), rel=1e-6)
        bc.outer_boundary_value = G_skin * (T_node - T) if form == 'parallel' else F_atm
        s._dSdt_single(0.0, y)
        F_int = float(s.state._heat_flux[-1])
        if form == 'parallel':
            assert F_int == pytest.approx(F_atm, rel=1e-6)
        else:
            assert abs(F_int - F_atm) > 0.05 * F_atm
            assert F_int - F_atm == pytest.approx(w * (G_lid * (T_b - T) - F_atm), rel=1e-6)

    def test_rows_follow_the_branch_of_the_previous_row(self, eos):
        """Under the lagged weight one row maps the held surface to the next: w from the held
        surface, then the atmosphere balance at that fixed w. On a state with 3 fixed points the
        rows converge to the stable one on the side of the start; the middle one is unstable."""
        from scipy.optimize import brentq

        sig, T_eq, G_skin = 5.670374419e-8, 255.0, 200.0
        s = _held_solver(eos, 1000.0, F_atm=5.0e4, thin=True)
        n = s._n_stag
        y = np.empty(n + 2)
        y[:n] = np.asarray(eos.solidus_entropy(s._P_stag_flat), float).ravel() + 67.0
        y[-2:] = (0.6, 0.6 * float(s._lid_hv.profile_heat(0.0, 1000.0, s._lid_T_sol)))
        bc = s.parameters.boundary_conditions

        def row(T_held):
            """Surface temperature and weight of the next row."""
            bc.surface_temperature = T_held
            s._dSdt_single(0.0, y)
            ev = s._lid_last
            w, T_b = float(ev.rates.w), float(ev.T_b)
            G_lid = s._lid_k * max(sl.shape(ev.surf.s)[0], 0.1) / ev.delta
            T_node = float(np.asarray(s.state.phase_basic.temperature()).ravel()[-1])

            def f(v):
                return sig * (v**4 - T_eq**4) - (
                    w * G_lid * (T_b - v) + (1.0 - w) * G_skin * (T_node - v)
                )

            return brentq(f, T_eq + 1e-6, 2000.0, xtol=1e-10), w

        def settle(T):
            for _ in range(40):
                T, w = row(T)
            return w

        assert settle(880.0) == pytest.approx(0.967, abs=5e-3)
        assert settle(910.0) == pytest.approx(0.100, abs=5e-3)
        mid = brentq(lambda v: row(v)[0] - v, 850.0, 950.0, xtol=1e-8)
        slope = (row(mid + 0.05)[0] - row(mid - 0.05)[0]) / 0.1
        assert slope > 1.0

    def test_coupled_budget_closes_and_reports_the_difference_from_the_atmosphere(self, eos):
        """Steps under a grey balance: the state heat of each call equals the integrated powers,
        and the mean lid flux differs from the flux of the atmosphere only by the crust change
        inside the step."""
        F_atm, T_held, y, t = None, None, None, 0.0
        sig, T_eq = 5.670374419e-8, 255.0
        k_s, d_s = 2.0, 0.01
        diffs = []
        for t_end in (
            20.0,
            22.0,
            24.2,
            26.6,
            29.3,
            32.2,
            35.4,
            38.9,
        ):  # ratio 1.1, as a coupling
            s = _held_solver(eos, T_held, F_atm=F_atm or 1.0e4, end=t_end)
            s.parameters.solver.start_time = t
            if y is None:
                s.set_initial_lid(
                    30.0, 30.0 * float(s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol))
                )
                P = np.asarray(s._P_stag_flat, float)
                S = np.asarray(eos.solidus_entropy(P), float).ravel() + 40.0
            else:
                S = y[: s._n_stag]
                s.set_initial_lid(float(y[-2]), float(y[-1]))
            s.set_initial_entropy(S)
            s.solve()
            sol = s._solution
            assert sol.status == 0
            ei = sol.energy_integrals
            gap = ei['state_heat'] - (ei['F_int'] + ei['F_cmb'] + ei['Q_radio'] + ei['Q_tidal'])
            assert abs(gap) <= 1.0e-3 * abs(ei['F_int'])
            assert abs(ei['solver_residual']) <= 1.0e-10 * abs(ei['F_int'])
            y = np.asarray(sol.y[:, -1])
            st = s.get_state()
            F_mean = -ei['F_int'] / (s._lid_area * (t_end - t) * SECS_PER_YEAR)
            if F_atm is not None:
                diffs.append((F_mean - F_atm) / F_atm)
            w, G_lid = float(st.lid_weight), float(st.lid_conductance)
            G = 1.0 / (w / G_lid + (1.0 - w) * d_s / k_s)
            from scipy.optimize import brentq

            T_held = brentq(
                lambda T: sig * (T**4 - T_eq**4) - G * (st.T_magma - T), T_eq, st.T_magma
            )
            F_atm = sig * (T_held**4 - T_eq**4)
            t = t_end
        assert len(diffs) == 7
        assert abs(diffs[0]) < 0.25  # the first call moves the surface to the balance
        assert max(abs(v) for v in diffs[1:]) < 0.05


def _lid_E(s, delta, T_s=1800.0):
    """Energy [J/m^2] of a linear lid of thickness ``delta`` [m] with its surface at ``T_s``."""
    return delta * float(s._lid_hv.profile_heat(0.0, T_s, s._lid_T_sol))


def _surface_node(s, S_below, S_top):
    """Entropy [J/kg/K] at the surface on the line through the centres of the top 2 cells, in the
    mass coordinate of the mesh, and at most that of the top cell."""
    r = np.ravel(s.evaluator.mesh.staggered.mass_radii)
    R = float(np.ravel(s.evaluator.mesh.basic.mass_radii)[-1])
    return S_top + min(S_top - S_below, 0.0) * (R - r[-1]) / (r[-1] - r[-2])


def _merge_energy(s, y):
    """Heat of the lid and the top cell per unit area [J/m^2] of the state ``y``."""
    n = s._n_stag
    S, delta, E = float(y[n - 1]), float(y[-2]), float(y[-1])
    W = float(s._lid_W(S))
    return (float(s._volume_flat[-1]) * W + float(s._lid_area) * (E - W * delta)) / float(
        s._lid_area
    )


@pytest.mark.smoke
@needs_eos
class TestLidStart:
    """A set or carried lid starts whatever its order with set_initial_entropy. One above the
    growth stop (0.8 of the top cell) is fitted to the cell at the solve, with the heat of the
    cell unchanged; one whose heat the cell cannot hold is refused."""

    @staticmethod
    def _set(s, order, delta, E, S_top):
        """Set the lid and a uniform entropy in one of the two orders."""
        if order == 'lid first':
            s.set_initial_lid(delta, E)
            s.set_initial_entropy(S_top)
        else:
            s.set_initial_lid(0.0, 0.0)
            s.set_initial_entropy(S_top)
            s.set_initial_lid(delta, E)

    @pytest.mark.parametrize('order', ['lid first', 'entropy first'])
    @pytest.mark.parametrize('dS', [-50.0, 0.6, 600.0])
    def test_a_lid_starts_the_solve_unchanged_in_either_order(self, order, dS):
        """A lid of 2 m starts bit for bit over a solid, a hardly molten and a molten cell."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=0.01)
        E = _lid_E(s, 2.0)
        self._set(s, order, 2.0, E, s._lid_S_sol + dS)
        s.solve()
        assert s._solution.status >= 0
        assert np.array_equal(s._solution.y[-2:, 0], [2.0, E])

    def test_a_lid_set_twice_starts_from_the_second(self):
        """The second lid replaces the first in the start; a refused one leaves the first."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=0.01)
        E2, E3 = _lid_E(s, 2.0), _lid_E(s, 3.0)
        s.set_initial_lid(2.0, E2)
        s.set_initial_entropy(3050.0)
        s.set_initial_lid(3.0, E3)
        with pytest.raises(ValueError, match='finite delta > 0'):
            s.set_initial_lid(-1.0, E3)
        s.solve()
        assert np.array_equal(s._solution.y[-2:, 0], [3.0, E3])

    @pytest.fixture(scope='class')
    def fitted(self):
        return _solver(entropy_eos_copy(EOS_DIR))

    @settings(
        max_examples=40,
        deadline=None,
        suppress_health_check=[HealthCheck.function_scoped_fixture],
    )
    @given(
        frac=st.floats(min_value=0.81, max_value=1.3),
        T_s=st.floats(min_value=500.0, max_value=1900.0),
        dS=st.floats(min_value=-200.0, max_value=300.0),
    )
    @example(frac=1.1796875, T_s=500.0, dS=99.0)  # a surface node near the end of the table
    def test_the_fit_keeps_the_heat_and_the_lid_profile(self, fitted, frac, T_s, dS):
        """For any lid above the growth stop, also one thicker than the cell, the start has a lid
        of 0.8 top cells, the heat of the cell to 1e-12, and the heat of its profile cut at that
        depth. It is refused exactly when that heat puts the rest of the cell or the surface
        node outside the EOS table, to the 1e-4 of the quadrature of the heat."""
        s, h = fitted, fitted._lid_h_top
        y = np.full(s._n_stag + 2, 3050.0)
        y[s._n_stag - 1] = s._lid_S_sol + dS
        y[-2:] = frac * h, _lid_E(s, frac * h, T_s)
        cap = sl.LID_CAP_FRAC * h
        try:
            got = s._lid_fit_start(0.0, y)
        except ValueError as exc:
            assert 'leaves the EOS table' in str(exc)
            got = None
        surf, T_b, z = s._lid_last.surf, s._lid_last.T_b, np.linspace(0.0, cap, 4001)
        T = surf.T_s + (T_b - surf.T_s) * sl.profile(surf.s, z / (frac * h))
        want = float(np.trapezoid(np.asarray(s._lid_hv.H(T)), z))
        if surf.clipped:  # no profile has the heat of the lid: the part keeps the mean heat
            want = float(y[-1]) * cap / (frac * h)
        lo, hi, before = s.entropy_eos.S_min, s.entropy_eos.S_max, _merge_energy(s, y)

        def in_table(heat):
            def miss(S):
                return _merge_energy(s, np.r_[y[: s._n_stag - 1], S, cap, heat]) - before

            if not miss(lo) <= 0.0 <= miss(hi):
                return False
            return lo <= _surface_node(s, 3050.0, brentq(miss, lo, hi)) <= hi

        band = 1e-4 * abs(y[-1])
        assert (got is not None) in {in_table(want - band), in_table(want + band)}
        if got is None:
            return
        assert got[-2] == cap and np.array_equal(got[: s._n_stag - 1], y[: s._n_stag - 1])
        scale = abs(before) + abs(y[-1])
        assert abs(_merge_energy(s, got) - before) <= 1e-12 * scale
        assert got[-1] == pytest.approx(want, rel=1e-4, abs=1e-4 * abs(y[-1]))

    def test_the_fit_of_a_lid_that_no_profile_holds_keeps_its_mean_heat(self):
        """A lid with the heat of a 500 K surface, under a surface held at 1500 K, has less heat
        than any profile between 1500 K and its base. The fit cuts it at its own mean heat: the
        layer that joins the rest of the cell brings that heat, and not the misfit of the
        profile."""
        s = _solver(entropy_eos_copy(EOS_DIR), outer=4, surface_temperature=1500.0)
        cap = sl.LID_CAP_FRAC * s._lid_h_top
        delta = 1.01 * cap
        y = np.full(s._n_stag + 2, s._lid_S_sol + 60.0)
        y[-2:] = delta, _lid_E(s, delta, 500.0)
        got = s._lid_fit_start(0.0, y)
        assert s._lid_last.surf.clipped == -1
        assert got[-1] / cap == pytest.approx(y[-1] / delta, rel=1e-12)
        before = _merge_energy(s, y)
        assert abs(_merge_energy(s, got) - before) <= 1e-12 * (abs(before) + abs(y[-1]))
        W_f, room = float(s._lid_W(y[s._n_stag - 1])), s._volume_flat[-1] / s._lid_area - cap
        W_new = W_f + (delta - cap) * (y[-1] / delta - W_f) / room
        assert float(s._lid_W(got[s._n_stag - 1])) == pytest.approx(W_new, rel=1e-9)

    @pytest.mark.parametrize('open_part', [False, True], ids=['closed', 'open part'])
    def test_a_fitted_start_runs_as_the_fitted_state_itself(self, open_part):
        """The step limits and the reference of the open part read the start after the fit: a
        solve from a lid of 0.92 top cells ends at the same time and state, and with the same
        reference temperature, as one from the fitted state, with an entropy cap of 0.01."""
        ends, kw, T_s = [], {}, 1800.0
        if open_part:
            kw = dict(outer=4, F_atm=5.0e3, surface_temperature=900.0)
            kw |= dict(open_lid_flux=5.0e3, open_surface_slope=200.0)
            kw |= dict(open_skin_conductance=200.0, open_lid_conductance=200.0)
            T_s = 1400.0  # colder than the base: this surface balance refuses a warmer lid
        for fit_first in (False, True):
            s = _solver(entropy_eos_copy(EOS_DIR), end=1.0, thin=True, **kw)
            s.parameters.energy.entropy_step_cap = 0.01
            S, h = s._lid_S_sol + 60.0, s._lid_h_top
            s.set_initial_lid(0.92 * h, _lid_E(s, 0.92 * h, T_s))
            s.set_initial_entropy(S)
            if fit_first:
                y = s._lid_fit_start(0.0, s._S0)
                s.set_initial_lid(float(y[-2]), float(y[-1]))
                s.set_initial_entropy(y[:-2])
            given = s._S0.copy()
            s.solve()
            np.testing.assert_array_equal(s._S0, given)
            ends.append((s._solution.t[-1], s._solution.y[:, -1], s._lid_T_m0))
        assert ends[0][0] == pytest.approx(ends[1][0], rel=1e-6, abs=0.0) and ends[0][0] < 1.0
        np.testing.assert_allclose(ends[0][1], ends[1][1], rtol=1e-9)
        assert ends[0][2] == ends[1][2]

    @pytest.mark.parametrize('mush', [True, False])
    def test_the_lid_of_the_mush_base_stays_with_the_lid_stress_closure(self, mush):
        """The 'lid' stress closure arms the hand-over of a lid without the mush base. At the
        start of a call whose crust has passed the hand-over depth that lid goes to the mesh,
        and the lid of the mush base stays."""
        from aragog.parser import SolidRheologyParams

        rheo = SolidRheologyParams(enabled=True, stress_closure_mode='lid')
        s = _solver(entropy_eos_copy(EOS_DIR), end=1e-3, mush=mush, rheo=rheo)
        delta = 0.1 * s._lid_h_top
        s.set_initial_lid(delta, _lid_E(s, delta))
        assert s._lid_handover_armed()
        s._lid_root_value = lambda t, y: 1.0  # the crust is deeper than the hand-over depth
        s.solve()
        thickness = s._solution.y[-2]
        assert np.all(thickness > 0.99 * delta) if mush else np.all(thickness == 0.0)
        assert np.isnan(s.get_state().lid_handover_time) == mush

    def test_the_fit_accepts_a_rest_near_the_hot_end_of_the_table(self):
        """The rest of the cell lies 200 J/kg/K below the highest entropy of the table, over a
        cell 1000 J/kg/K colder. The line to the surface leaves the table, but the surface node
        is at most the top cell, so the fit accepts it."""
        s = _solver(entropy_eos_copy(EOS_DIR))
        n, hi = s._n_stag, float(s.entropy_eos.S_max)
        y = np.full(n + 2, hi - 1200.0)
        y[n - 1] = hi - 200.0
        delta = 1.01 * sl.LID_CAP_FRAC * s._lid_h_top
        y[-2:] = delta, delta * float(s._lid_W(y[n - 1]))
        got = returns(s._lid_fit_start, 0.0, y)
        line = np.asarray(s.evaluator.mesh._quantity_transform)[-1] @ got[:n]
        assert got[n - 1] < hi < line

    @pytest.mark.parametrize('case', ['linear', 'limited', 'held surface', 'cold rest'])
    def test_the_fit_refuses_a_rest_or_a_surface_node_outside_the_table(self, case):
        """The rest of the cell takes an entropy inside the table, 200 J/kg/K above its lowest
        value, over a cell 1000 J/kg/K warmer: the line to the surface leaves the table, so the
        fit is refused by the surface node. A limited node and one held at the surface
        temperature do not follow that line and accept it. A rest that the heat puts below
        the table is refused by its own check."""
        kw = dict(outer=5, F_atm=1500.0) if case == 'held surface' else {}
        kw |= dict(top_node='limited') if case == 'limited' else {}
        s = _solver(entropy_eos_copy(EOS_DIR), **kw)
        lo, cap = float(s.entropy_eos.S_min), sl.LID_CAP_FRAC * s._lid_h_top
        y = np.full(s._n_stag + 2, lo + 1200.0)
        y[s._n_stag - 1] = lo + 200.0
        delta = 1.01 * cap
        T_b = float(s.entropy_eos.temperature(s._lid_P, y[s._n_stag - 1]))
        y[-2:] = delta, delta * float(s._lid_W(y[s._n_stag - 1]))
        if case == 'cold rest':
            y[-1] *= 40.0
        assert T_b > 0.0 and _surface_node(s, y[s._n_stag - 2], y[s._n_stag - 1]) < lo
        if case in ('limited', 'held surface'):
            got = s._lid_fit_start(0.0, y)
            assert lo < got[s._n_stag - 1] < lo + 1200.0 and got[-2] == cap
            return
        match = (
            'with the heat of the lid' if case == 'cold rest' else 'entropy of the surface node'
        )
        with pytest.raises(ValueError, match=match):
            s._lid_fit_start(0.0, y)

    def test_a_top_cell_without_room_below_the_growth_stop_is_refused(self):
        """On cells so thick that the lid at its growth stop holds the whole spherical volume of
        the top cell, the setup refuses the lid."""
        s = _solver(entropy_eos_copy(EOS_DIR), n_nodes=4, lid_handover_cells=1)
        s.parameters.mesh.inner_radius = 2.5e6
        with pytest.raises(ValueError, match='no room below the growth stop'):
            s.reset()

    def test_the_room_holds_for_the_thickest_lid_that_an_accepted_state_can_have(self):
        """Cells of 0.21501 radii hold a lid of 0.8 widths with 5e-4 of the volume to spare, and
        not one of 0.8008, which the accuracy of the integrator accepts: the setup refuses."""
        s = _solver(entropy_eos_copy(EOS_DIR), n_nodes=4, lid_handover_cells=1)
        mesh = s.parameters.mesh
        mesh.mass_coordinates = False
        mesh.inner_radius = mesh.outer_radius * (1.0 - 3 * 0.21501)
        with pytest.raises(ValueError, match='no room below the growth stop'):
            s.reset()
        r = np.ravel(s.evaluator.mesh.basic.radii)
        share = (r[-1] ** 3 - r[-2] ** 3) / (3.0 * r[-1] ** 2 * (r[-1] - r[-2]))
        assert 0.8 < share < 0.8 * 1.001

    def test_a_lid_at_or_below_the_growth_stop_is_not_changed(self, fitted):
        """The start state is returned as it is up to the growth stop."""
        s = fitted
        y = np.full(s._n_stag + 2, 3050.0)
        for frac in (0.3, sl.LID_CAP_FRAC):
            y[-2:] = frac * s._lid_h_top, _lid_E(s, frac * s._lid_h_top)
            assert s._lid_fit_start(0.0, y) is y

    def test_a_carried_lid_after_a_top_cell_shrink_starts_in_the_new_cell(self):
        """A lid of 0.79 top cells, carried across a mesh whose top cell gets thinner by a factor
        1.36, is thicker than the new cell; it starts at 0.8 of that cell with the heat kept to
        1e-12, and the energy budget of the call closes."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=0.1)
        h0 = s._lid_h_top
        delta = 0.79 * h0
        s.set_initial_lid(delta, _lid_E(s, delta))
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        s.solve()
        mesh = s.parameters.mesh
        mesh.inner_radius = mesh.outer_radius - (mesh.outer_radius - mesh.inner_radius) / 1.36
        s.reset()
        carried = s._previous_lid()
        assert h0 / s._lid_h_top >= 1.36 and carried[0] > s._lid_h_top
        s.parameters.solver.start_time, s.parameters.solver.end_time = 0.1, 0.2
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        assert np.array_equal(s._S0[-2:], carried)
        before = _merge_energy(s, s._S0)
        s.solve()
        start = s._solution.y[:, 0]
        assert s._solution.status >= 0
        assert start[-2] == pytest.approx(sl.LID_CAP_FRAC * s._lid_h_top, rel=1e-12)
        assert start[s._n_stag - 1] < s._lid_S_sol
        scale = abs(before) + abs(carried[1])
        assert abs(_merge_energy(s, start) - before) <= 1e-12 * scale
        ei = s._solution.energy_integrals
        assert abs(ei['solver_residual']) <= 1e-10 * abs(ei['F_int'])

    @pytest.mark.parametrize(
        ('denser', 'smaller'), [(1.047, 1.0), (0.95, 1.0), (1.36, 1.0), (1.03, 0.996)]
    )
    def test_a_carried_lid_keeps_its_mass_and_heat_at_a_structure_update(self, denser, smaller):
        """A new structure makes the top cell denser by up to a factor 1.36 and the planet
        smaller. The carried lid keeps its mass and its heat to round-off, and under a held
        surface temperature its profile keeps the temperature at each fraction of its depth. A lid
        that keeps its thickness instead gets another profile, because the same heat then belongs
        to another mass of rock."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=0.1, outer=5, F_atm=1100.0)
        s.set_initial_lid(100.0, _lid_E(s, 100.0, 1000.0))
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        s.solve()
        rho, area, lid = s._lid_rho, s._lid_area, s._solution.y[-2:, -1].copy()

        def profile(state):
            s._dSdt_single(s.parameters.solver.end_time, state)
            return s._lid_last.surf.s, s._lid_last.surf.T_s, s._lid_last.T_b

        before = profile(s._solution.y[:, -1].copy())
        mesh = s.parameters.mesh
        mesh.surface_density *= denser  # with density times gravity the pressure stays
        mesh.gravitational_acceleration /= denser * smaller
        mesh.inner_radius *= smaller
        mesh.outer_radius *= smaller
        s.reset()
        s.parameters.solver.start_time, s.parameters.solver.end_time = 0.1, 0.2
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        start = s._S0[-2:]
        assert s._lid_rho * s._lid_area == pytest.approx(denser * smaller**2 * rho * area, 1e-9)
        assert start[0] * s._lid_rho * s._lid_area == pytest.approx(lid[0] * rho * area, 1e-13)
        assert start[1] * s._lid_area == pytest.approx(lid[1] * area, 1e-13)
        np.testing.assert_allclose(profile(s._S0), before, rtol=1e-3)
        assert abs(profile(np.r_[s._S0[:-2], lid])[0] / before[0] - 1.0) > 0.1
        s.solve()
        ei = s._solution.energy_integrals
        assert s._solution.status >= 0
        assert abs(ei['solver_residual']) <= 1e-10 * abs(ei['F_int'])

    @given(
        delta=st.one_of(st.just(0.0), st.floats(1e-4, 1e5)),
        heat=st.one_of(st.just(0.0), st.floats(1.0, 3e9), st.floats(-3e9, -1.0)),
        old=st.tuples(st.floats(500.0, 1e4), st.floats(1e12, 1e16)),
        new=st.tuples(st.floats(500.0, 1e4), st.floats(1e12, 1e16)),
    )
    def test_the_carried_lid_conserves_heat_and_mass_for_any_two_cells(
        self, delta, heat, old, new
    ):
        """For any density and area of the old and the new top cell the heat of the lid stays,
        and its mass stays unless that takes it below the melt-back stop; a lid handed over
        stays at zero, and an equal cell gives the same bits."""
        from types import SimpleNamespace

        from aragog.solver.entropy_solver import EntropySolver

        lid = np.array([delta, delta * heat])
        s = SimpleNamespace(_lid_rho=new[0], _lid_area=new[1], _lid_delta_lo=0.01)
        got = EntropySolver._lid_from_cell(s, lid, *old)
        mass = delta * old[0] * old[1] / (new[0] * new[1])
        assert got[0] == pytest.approx(max(mass, min(delta, 0.01)), rel=1e-12, abs=0.0)
        assert got[1] * new[1] == pytest.approx(lid[1] * old[1], rel=1e-12, abs=0.0)
        s._lid_rho, s._lid_area = old
        np.testing.assert_array_equal(EntropySolver._lid_from_cell(s, lid, *old), lid)

    @pytest.mark.parametrize('path', ['set lid', 'state as solution'])
    def test_a_resumed_lid_keeps_its_mass_and_heat_at_a_structure_update(self, path):
        """A resumed run sets the lid of its snapshot on the old structure, or hands the state
        over as a solution, and then takes the new structure. The lid moves with it at each of
        2 updates, as in a run without a stop."""
        from scipy.optimize import OptimizeResult

        s = _solver(entropy_eos_copy(EOS_DIR), outer=4, F_atm=35.0)
        lid = np.array([100.0, _lid_E(s, 100.0, 1000.0)])
        s.set_initial_lid(*lid)
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        if path == 'state as solution':
            s._solution = OptimizeResult(y=s._S0.reshape(-1, 1).copy(), t=np.zeros(1), status=0)
            s._lid_init = None
        rho, area, mesh = s._lid_rho, s._lid_area, s.parameters.mesh
        for denser in (1.047, 1.009):
            mesh.surface_density *= denser
            mesh.inner_radius *= 0.998
            mesh.outer_radius *= 0.998
            s.reset()
            s.set_initial_entropy(s._lid_S_sol + 60.0)
            delta, E = s._S0[-2:]
            assert delta * s._lid_rho * s._lid_area == pytest.approx(100.0 * rho * area, 1e-13)
            assert E * s._lid_area == pytest.approx(lid[1] * area, 1e-13)

    def test_a_failed_structure_update_and_a_prepared_start_keep_the_lid_mass(self):
        """A reset that fails on a setting leaves the lid on the old structure, so the reset
        after the repair still moves it, once. A solve right after a reset, without a new
        entropy, starts from the moved lid too."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=1e-4, outer=4, F_atm=35.0)
        s.set_initial_lid(100.0, _lid_E(s, 100.0, 1000.0))
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        s.solve()
        mass = s._solution.y[-2, -1] * s._lid_rho * s._lid_area
        floor, s.parameters.energy.kappah_floor = s.parameters.energy.kappah_floor, 0.0
        s.parameters.mesh.surface_density *= 1.047
        with pytest.raises(ValueError, match='needs kappah_floor > 0'):
            s.reset()
        s.parameters.energy.kappah_floor = floor
        s.reset()
        prepared = s._S0[-2] * s._lid_rho * s._lid_area
        assert prepared == pytest.approx(100.0 * mass / s._solution.y[-2, -1], rel=1e-13)
        s.set_initial_entropy(s._lid_S_sol + 60.0)
        assert s._S0[-2] * s._lid_rho * s._lid_area == pytest.approx(mass, rel=1e-13)
        s.parameters.mesh.surface_density *= 1.009
        s.reset()
        s.solve()
        got = s._solution.y[-2, 0] * s._lid_rho * s._lid_area
        assert got == pytest.approx(mass, rel=1e-13)

    def test_a_structure_update_leaves_the_phantom_lid_at_the_melt_back_stop(self):
        """A phantom lid lies at the melt-back stop, the thinnest state of a lid. In a denser
        top cell it stays there with its heat, and does not start below the stop."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=1e-6)
        s.solve()
        lid = s._solution.y[-2:, -1].copy()
        assert lid[0] == pytest.approx(s._lid_delta_lo, rel=1e-9)
        s.parameters.mesh.surface_density *= 1.36
        s.parameters.mesh.gravitational_acceleration /= 1.36
        s.reset()
        s.set_initial_entropy(3050.0)
        np.testing.assert_array_equal(s._S0[-2:], lid)

    @pytest.mark.parametrize(
        ('delta', 'E', 'S_top', 'match'),
        [
            (3.0, -3.0e13, 3050.0, 'leaves the EOS table'),
            (0.01, 1.0e6, float('nan'), 'not finite'),
        ],
        ids=['too thick', 'not finite'],
    )
    def test_a_refused_lid_leaves_the_state(self, delta, E, S_top, match):
        """A lid whose heat the top cell cannot hold is refused at the solve, and a lid over a
        cell that is not finite too; the start, the solution and the set lid stay."""
        s = _solver(entropy_eos_copy(EOS_DIR))
        s.set_initial_lid(0.0, 0.0)
        s.set_initial_entropy(3050.0)
        s._S0[s._n_stag - 1] = S_top
        s.set_initial_lid(delta * s._lid_h_top, E)
        S0, sol = s._S0.copy(), getattr(s, '_solution', None)
        with pytest.raises(ValueError, match=match):
            s.solve()
        assert np.array_equal(s._S0, S0, equal_nan=True)
        assert getattr(s, '_solution', None) is sol
        assert s._lid_init == (delta * s._lid_h_top, E)

    def test_a_refused_entropy_leaves_the_state(self):
        """An entropy that is not finite is refused with a carried lid, and the state and the
        one-shot remap grid of a structure update stay as they were."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=0.1)
        s.solve()
        before, grid = s._S0.copy(), s.staggered_mass_coordinates.copy()
        s._xi_pre_resolve = grid
        S = np.array(before[: s._n_stag])
        S[-1] = np.nan
        with pytest.raises(ValueError, match='not finite'):
            s.set_initial_entropy(S)
        assert np.array_equal(s._S0, before) and s._xi_pre_resolve is grid
        s.set_initial_entropy(3050.0)
        assert s._xi_pre_resolve is None

    def test_a_handed_over_state_goes_on_without_a_lid_and_warns_once(self, caplog):
        """A resume of a state with no lid (0, 0) runs without one and says so once."""
        s = _solver(entropy_eos_copy(EOS_DIR), end=0.05)
        for k in range(2):
            s.parameters.solver.start_time = 0.05 * k
            s.parameters.solver.end_time = 0.05 * (k + 1)
            s.set_initial_lid(0.0, 0.0)
            s.set_initial_entropy(s._lid_S_sol - 50.0)
            s.solve()
            assert np.all(s._solution.y[-2:] == 0.0)
            assert caplog.text.count('this state has no lid') == 1

    def test_without_the_mush_base_a_set_lid_above_the_growth_stop_is_refused(self):
        """Without the mush base a set lid above 0.8 of the top cell is refused at the start."""
        s = _solver(entropy_eos_copy(EOS_DIR), mush=False)
        delta = 0.85 * s._lid_h_top
        s.set_initial_lid(delta, _lid_E(s, delta))
        with pytest.raises(ValueError, match='growth stop'):
            s.set_initial_entropy(3050.0)


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize('fault', [0.0, 1e-9])
@pytest.mark.parametrize(('delta', 'dS'), [(0.5, 1.0), (200.0, 0.0), (1000.0, 0.0)])
def test_the_energy_check_of_an_insulated_column_allows_only_round_off(
    monkeypatch, delta, dS, fault
):
    """A column with no heat at its boundaries that moves heat between its cells, or only
    between its lid and the melt below, has a residual of round-off, far above 1e-6 of its
    boundary powers: the check passes it, and still refuses 1e-9 of the largest inner flow."""
    s = _solver(entropy_eos_copy(EOS_DIR), end=0.01, outer=4, F_atm=0.0, thin=True)
    s.set_initial_lid(delta, _lid_E(s, delta))
    s.set_initial_entropy(s._lid_S_sol + 60.0 + np.linspace(dS, 0.0, s._n_stag))
    powers = type(s)._step_powers

    def faulty(self, t, state):
        P = powers(self, t, state)
        inner = max(np.max(np.abs(self.state._heat_flux)), abs(self._lid_last.rates.F_fluid))
        P[6] += fault * inner * self._lid_area
        return P

    monkeypatch.setattr(type(s), '_step_powers', faulty)
    if fault:
        with pytest.raises(RuntimeError, match='energy residual'):
            s.solve()
    else:
        s.solve()
        ei = s._solution.energy_integrals
        assert s._solution.status == 0 and ei['F_int'] == 0.0


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('flux', 'want', 'held', 'method'),
    [
        (0.0, 0.0, {}, 'radau'),
        (0.1, 0.1, {}, 'cvode'),
        (-2.0, -2.0, {}, 'radau'),
        (5.0, 0.1, dict(surface_temperature=1300.0, lid_surface_flux_cap=0.1), 'radau'),
    ],
    ids=['insulated', 'small flux', 'heated', 'held with a cap'],
)
def test_a_crust_over_rock_loses_the_flux_of_its_surface_condition(flux, want, held, method):
    """A lid of 1 m over solid rock loses the prescribed flux, also 0 and a flux into the planet,
    and under a held surface no more than the cap: the heat lost in the call is that flux times
    area and time."""
    s = _solver(entropy_eos_copy(EOS_DIR), end=0.1, outer=4, F_atm=flux, thin=True, **held)
    s.parameters.energy.solver_method = method
    S = s._lid_S_sol - 50.0
    T_b = float(s.entropy_eos.temperature(s._lid_P, S))
    s.set_initial_lid(1.0, float(s._lid_hv.profile_heat(0.0, T_b - 5.0, T_b)))
    s.set_initial_entropy(S)
    s.solve()
    assert s._solution.status == 0
    lost = -s._solution.energy_integrals['F_int'] / (s._lid_area * 0.1 * SECS_PER_YEAR)
    assert lost == pytest.approx(want, rel=1e-6, abs=1e-9)


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_three_cells_without_a_lid_sum_the_melt_mass_before_division():
    """The mass fraction sets the step limit. Normalising each mass first can move the last bit."""
    from aragog.solver.entropy_solver import EntropySolver

    eos = entropy_eos_copy(EOS_DIR)
    params = _build(core_bc='quasi_steady', outer_bc=4, inner_bc=2, n_nodes=4, end_time=1e-4)
    params.energy.convection = False
    solver = EntropySolver(params, entropy_eos=eos)
    solver.initialize()
    solid = np.ravel(eos.solidus_entropy(solver._P_stag_flat))
    liquid = np.ravel(eos.liquidus_entropy(solver._P_stag_flat))
    for phi in ([0.1, 0.4, 0.9], [0.3, 0.5, 0.7], [0.75, 0.65, 0.6], [0.06, 0.12, 0.19]):
        solver.set_initial_entropy(solid + np.array(phi) * (liquid - solid))
        solver.solve()
        out = solver.get_state()
        assert out.status == 0 and out.mass_stag.size == 3
        assert np.all((out.phi_stag > 0) & (out.phi_stag < 1))
        expected = np.sum(out.mass_stag * out.phi_stag) / out.mass_stag.sum()
        assert out.Phi_global.hex() == expected.hex()


@pytest.mark.smoke
@needs_eos
@pytest.mark.physics_invariant
def test_the_lid_counts_as_solid_mantle():
    """A molten column under a solid lid of 0.4 top cells: the mass of the lid is solid, the melt
    fraction is the melt below it over the whole mass, and the volume fraction leaves out the
    volume of the lid. Without a lid the whole column is liquid."""
    s = _solver(entropy_eos_copy(EOS_DIR), end=1e-4, thin=True)
    S_molten = float(np.max(s.entropy_eos.liquidus_entropy(s._P_stag_flat))) + 50.0
    delta = 0.4 * s._lid_h_top
    for lid in (delta, 0.0):
        s.set_initial_lid(lid, _lid_E(s, lid) if lid else 0.0)
        s.set_initial_entropy(S_molten)
        s.solve()
        out = s.get_state()
        thickness = float(s._solution.y[-2, -1])
        solid = s._lid_area * thickness
        assert np.all(out.phi_stag == 1.0)
        assert out.M_mantle_solid == pytest.approx(
            solid * s.state.cell_density[-1], rel=1e-9, abs=1e-15 * out.M_mantle
        )
        assert out.M_mantle_liquid + out.M_mantle_solid == pytest.approx(
            out.M_mantle, rel=1e-14
        )
        assert out.Phi_global == pytest.approx(out.M_mantle_liquid / out.M_mantle, rel=1e-14)
        assert 1.0 - out.Phi_global_vol == pytest.approx(solid / np.sum(out.vol), rel=1e-9)
        if lid:
            assert thickness == pytest.approx(delta, rel=0.1)
            assert 1.0 - out.Phi_global > 0.03


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize('method', ['cvode', 'radau'])
def test_the_melt_step_limit_starts_from_the_melt_below_the_lid(monkeypatch, method):
    """The limit on the change of the melt fraction in a call reads the melt below the lid at the
    start and at each state: a call whose lid does not move does not reach a limit of 0.02,
    although the lid holds 0.04 of the mantle."""
    s = _solver(entropy_eos_copy(EOS_DIR), end=1e-4, thin=True)
    s.parameters.energy.phi_step_cap = 0.02
    s.parameters.energy.solver_method = method
    seen, module = [], s.solve.__func__.__globals__
    root = module['_PhiCapRootFunction']

    class Recorded(root):
        def __init__(self, **kw):
            super().__init__(**kw)
            seen.append(self)

    monkeypatch.setitem(module, '_PhiCapRootFunction', Recorded)
    delta = 0.4 * s._lid_h_top
    s.set_initial_lid(delta, _lid_E(s, delta))
    s.set_initial_entropy(s._lid_S_sol + 200.0)
    s.solve()
    assert s._solution.t[-1] == pytest.approx(1e-4)
    out, cap = s.get_state(), seen[-1]
    share = s._lid_area * delta * s.state.cell_density[-1] / out.M_mantle
    whole = float(np.dot(out.phi_stag, out.mass_stag) / out.M_mantle)
    assert cap.phi0 == pytest.approx(whole - share * out.phi_stag[-1], rel=1e-3)
    assert whole - cap.phi0 > 0.02 * out.phi_stag[-1]


def _past_the_trigger(eos, S_below, excess, merged):
    """A solver without the solid rheology whose lid is at its hand-over at the call start, on
    cells at ``S_below`` [J/kg/K] under a top cell ``excess`` [J/kg/K] above its solidus, or the
    same column with the lid already ``merged``; and the entropies of the cells before the merge.
    The trigger is set by hand, so that the merge can freeze a top cell that holds melt."""
    from aragog.parser import SolidRheologyParams

    s = _solver(eos, mush=False, rheo=SolidRheologyParams(enabled=False))
    s._lid_root_value = lambda t, y: 1.0 if y[-2] else -1.0
    n = s._n_stag
    S = np.append(np.full(n - 1, S_below), eos.solidus_entropy(s._P_stag_flat[-1:]) + excess)
    s.set_initial_entropy(S)
    delta = 0.8 * s._lid_h_top
    s.set_initial_lid(delta, delta * float(s._lid_hv.H(1200.0)))
    assert s._lid_root_value(0.0, s._S0) > 0.0
    if merged:
        s.set_initial_entropy(s._lid_merge(s._S0)[0][:n])
        s.set_initial_lid(0.0, 0.0, handover_time=0.0)
    return s, S


@needs_eos
@pytest.mark.smoke
def test_every_step_limit_starts_from_a_lid_merged_at_the_call_start(monkeypatch):
    """The start values of the melt fraction, temperature and entropy caps and the rates that
    the EOS floor check reads are those of the merged state, here a top cell that the merge
    freezes."""
    from aragog.solver import entropy_solver as es

    eos, root, starts = entropy_eos_copy(EOS_DIR), es._PhiCapRootFunction, []
    monkeypatch.setattr(es, '_PhiCapRootFunction', lambda **kw: starts.append(kw) or root(**kw))
    floor, rates = es._floor_start_level, []

    def floor_spy(weights, S, rate_fn, *a):
        rates.append(rate_fn())
        return floor(weights, S, rate_fn, *a)

    monkeypatch.setattr(es, '_floor_start_level', floor_spy)
    for merged in (False, True):
        s, S = _past_the_trigger(eos, 3050.0, 60.0, merged)
        for cap in ('phi_step_cap', 'temperature_step_cap', 'entropy_step_cap'):
            setattr(s.parameters.energy, cap, 0.1)
        s.parameters.energy.eos_floor_margin = 100.0
        s.solve()
    np.testing.assert_array_equal(*rates)
    first, second = starts
    for name in ('phi0_global', 'phi0_per_cell', 'T0_per_cell', 'S0_per_cell'):
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)
    assert first['S0_per_cell'][-1] < S[-1] - 100.0 and first['phi0_per_cell'][-1] == 0.0


@needs_eos
@pytest.mark.smoke
def test_the_tolerance_of_a_call_is_that_of_the_merged_state():
    """The absolute tolerance is 10 times larger below a mean melt fraction of 0.01. Only the
    top cell holds melt here, and the merge of its lid freezes it, so the call has the larger
    tolerance from its start."""
    eos, tolerance = entropy_eos_copy(EOS_DIR), []
    for merged in (False, True):
        s, S = _past_the_trigger(eos, 1000.0, 1000.0, merged)
        assert np.mean(eos.melt_fraction(s._P_stag_flat, S)) > 0.01
        s.solve()
        tolerance.append(s._call_tol[0])
    assert tolerance[0] == tolerance[1] == 10.0 * max(s.parameters.solver.atol, 1.0e-8)
