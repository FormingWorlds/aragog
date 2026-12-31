"""Heat flux through exposed melt and solid crust at a common surface temperature."""

from __future__ import annotations

import dataclasses
import logging
from contextlib import nullcontext

import attrs
import numpy as np
import pytest

from aragog.solver.entropy_solver import SECS_PER_YEAR
from aragog.surface_lid import LID_DT_MIN
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver

pytestmark = pytest.mark.timeout(900)

G_OPEN = 0.5  # open-part conductance of the tests [W/m^2/K]


@pytest.mark.unit
def test_the_held_lid_surface_is_the_surface_temperature_field():
    """One surface temperature field: the lid field is gone; the 4 open-part fields replace
    the single open conductance."""
    from aragog.config.boundary import OPEN_PART_FIELDS, BoundaryConfig
    from aragog.parser import _BoundaryConditionsParameters

    names = {f.name for f in dataclasses.fields(_BoundaryConditionsParameters)}
    config = {a.name: a for a in attrs.fields(BoundaryConfig)}
    for fields in (names, set(config)):
        assert 'lid_surface_temperature' not in fields
        assert 'open_surface_conductance' not in fields
        assert set(OPEN_PART_FIELDS) <= fields
        assert 'surface_temperature' in fields
    assert all(config[n].default is None for n in OPEN_PART_FIELDS)


@pytest.mark.unit
def test_lid_weight_refuses_an_unknown_mode_and_a_right_hand_side_without_the_lid(monkeypatch):
    """``lid_weight`` names the mode it has no parts function for, and refuses parts without
    the lid."""
    import types

    from aragog.jax import solver as js

    stub = {'no_lid': lambda t, y, args: types.SimpleNamespace(lid=None)}
    cases = (
        ('no_such_mode', "mode='no_such_mode' is not supported by lid_weight"),
        ('no_lid', 'lid_weight needs a right-hand side with the lid'),
    )
    for mode, message in cases:
        with pytest.raises(Exception) as err:
            js.lid_weight(0.0, np.zeros(3), (), mode)
        assert err.type is ValueError and str(err.value) == message
        monkeypatch.setattr(js, '_PARTS_REGISTRY', stub)


@pytest.mark.unit
def test_normalize_runs_the_open_part_check():
    """``normalize`` refuses an open-part field out of range and a partial set, by name."""
    from tests.test_entropy_solver_bc_dispatch_smoke import _build

    p = _build(core_bc='quasi_steady', outer_bc=4, inner_bc=2, n_nodes=10, outer_bc_value=1.0)
    p.boundary_conditions.subgrid_lid = True
    p.boundary_conditions.lid_mush_base = True
    p.boundary_conditions.surface_temperature = 500.0
    for name, value in _open_fields(1.0, 0.5).items():
        setattr(p.boundary_conditions, name, value)
    p.boundary_conditions.normalize()
    p.boundary_conditions.open_skin_conductance = 0.0
    with pytest.raises(ValueError, match='open_skin_conductance'):
        p.boundary_conditions.normalize()
    p.boundary_conditions.open_skin_conductance = None
    with pytest.raises(ValueError, match='missing open_skin_conductance'):
        p.boundary_conditions.normalize()


def _open_fields(F_atm, G):
    """Set equal skin and atmosphere conductances, or a flat atmosphere for G=0."""
    if G is None:
        return {}
    two = 2.0 * G if G > 0.0 else 1.0  # G = 0: F' = 0 and any skin conductance above 0
    return dict(
        open_lid_flux=F_atm,
        open_surface_slope=2.0 * G,
        open_skin_conductance=two,
        open_lid_conductance=two,
    )


def _open_solver(eos, G=None, F_atm=-1.0, T_s=500.0, delta_on=1.0, end=1.0):
    """A thin shell with the atmosphere flux measured at T_s [K]."""
    return _solver(
        eos,
        end=end,
        outer=4,
        F_atm=F_atm,
        thin=True,
        surface_temperature=T_s,
        lid_delta_on=delta_on,
        **_open_fields(F_atm, G),
    )


def _state(s, dS, flat=True, d=1.0, T_s=500.0):
    """A state with the top cells (4 when ``flat``, else 1) at ``S_sol + dS`` and a lid ``d``."""
    n = s._n_stag
    y = np.full(n + 2, 3050.0)
    y[n - 4 if flat else n - 1 : n] = s._lid_S_sol + dS
    y[-2:] = (d, d * float(s._lid_hv.profile_heat(0.0, T_s, s._lid_T_sol)))
    return y


def _eval(s, y):
    """``(dS/dt, F_top, w, T_node, T_b)`` of the NumPy right-hand side at ``y``."""
    dS = np.asarray(s._dSdt_single(0.0, y), dtype=float)
    ev = s._lid_last
    T_node = float(np.ravel(s.state.phase_basic.temperature())[-1])
    return dS, float(s.state._heat_flux[-1]), float(ev.rates.w), T_node, float(ev.T_b)


GAP_F_ATM, GAP_G_L = 200.0, 4.0  # atmosphere flux and lid conductance of the start-gap tests


def _gap_solver(eos, L, T_s=500.0):
    """Set the stored flux per lid area independently of the current profile."""
    return _solver(
        eos,
        end=1.0,
        outer=4,
        F_atm=GAP_F_ATM,
        thin=True,
        surface_temperature=T_s,
        lid_delta_on=1.0,
        open_lid_flux=L,
        open_surface_slope=40.0,
        open_skin_conductance=200.0,
        open_lid_conductance=GAP_G_L,
    )


def _clamped_gap(eos, T_s=1450.0):
    """Use a measured surface warmer than the new base for a 2 cm profile."""
    probe = _gap_solver(eos, 0.0, T_s)
    y = _state(probe, 2.0, d=0.02)
    probe._set_lid_open_reference(y)
    y0 = _state(probe, 2.0, d=0.02, T_s=_eval(probe, y)[4] - LID_DT_MIN)
    T_b = _eval(probe, y0)[4]
    return _gap_solver(eos, GAP_G_L * (T_b - T_s), T_s), y0, T_b


def _check_balance(s, y):
    """Solve the two linear flux equations in the actual surface drop and total loss."""
    from aragog import surface_lid as lid

    rates, flux, w, node, base = _eval(s, y)
    ev = s._lid_last
    bc = s.parameters.boundary_conditions
    skin, p = bc.open_skin_conductance, bc.open_surface_slope
    gl = min(
        skin,
        s._lid_k
        * max(lid.shape(ev.surf.s)[0], lid.LID_SLOPE_MIN)
        / max(y[-2], lid.LID_DELTA_FLOOR),
    )
    a, b = w * gl, (1.0 - w) * skin
    drop, total = np.linalg.solve(
        [[p, 1.0], [a + b, -1.0]],
        [
            bc.outer_boundary_value + p * (base - bc.surface_temperature),
            -b * max(node - base, 0.0),
        ],
    )
    assert ev.surf.T_s == pytest.approx(base - drop, abs=1.0e-10)
    assert flux == pytest.approx(total, rel=1e-12, abs=1e-12)
    assert ev.surface.open == pytest.approx(
        b * (drop + max(node - base, 0.0)), rel=1e-9, abs=1e-10
    )
    assert ev.surf.F_s == pytest.approx(gl * drop, rel=1e-9, abs=1e-10)
    return rates, total, w, node, base


@pytest.fixture(scope='class')
def eos():
    """An EOS copy per test class."""
    return entropy_eos_copy(EOS_DIR)


@pytest.mark.smoke
@needs_eos
class TestOpenFluxNumpy:
    @pytest.mark.physics_invariant
    @pytest.mark.parametrize(
        'offset, flux, refused',
        [
            (-37.0, 1000.0, False),
            (-1.0, 1000.0, True),
            (-1.0, 20.0, False),
            (-37.0, 5000.0, True),
        ],
    )
    def test_new_lid_heat_on_a_restored_profile(self, eos, offset, flux, refused):
        """At the same loss the colder ground admits a profile and the warmer one does not."""
        from aragog import lid_balance

        solidus = _open_solver(eos)._lid_T_sol
        ground = solidus + offset
        s = _open_solver(eos, G=0.0, F_atm=flux, T_s=ground, delta_on=0.05)
        s.set_initial_entropy(s._lid_S_sol + 3.0)
        start = s._S0.copy()
        last, lid = object(), object()
        s._lid_last, s._lid_y = last, lid
        s._lid_side, s._lid_seed, s._lid_T_m0 = 1, 0.4, 1700.0
        if refused:
            with pytest.raises(ValueError, match='Start from an earlier row') as error:
                s.check_new_lid_heat()
            assert isinstance(error.value.__cause__, lid_balance.LidFluxError)
            text = str(error.value)
            # Zero slope and a skin conductance of 1 W/m²/K at full cover.
            assert f'lid surface {solidus - flux:.2f} K' in text
            assert f'Ground {ground:.2f} K' in text and f'solidus {solidus:.2f} K' in text
            cell = float(s._lid_props.temperature(s._lid_P, s._lid_S_sol + 3.0))
            assert cell > solidus + 0.1 and f'Top cell {cell:.2f} K' in text
            assert (
                f'ground minus solidus {offset:+.2f} K' in text
                and 'misses the stored heat' in text
            )
            assert f'Heat limit {abs(start[-1]) * lid_balance.HEAT_RTOL:.6g} J/m²' in text
        else:
            s.check_new_lid_heat()
        assert (s._lid_side, s._lid_seed, s._lid_T_m0) == pytest.approx((1, 0.4, 1700.0))
        assert s._lid_last is last and s._lid_y is lid
        np.testing.assert_array_equal(s._S0, start)

    def test_a_solver_without_a_lid_passes_the_check_of_a_new_lid(self, eos):
        """A loss that no new lid can carry is no fault of a surface without a lid."""
        with pytest.raises(ValueError, match='Cannot start a new lid'):
            _open_solver(eos, G=0.0, F_atm=5000.0, delta_on=0.05).check_new_lid_heat()
        bare = _solver(eos, mush=False, outer=4, F_atm=5000.0, thin=True, subgrid_lid=False)
        assert not bare._n_lid
        bare.check_new_lid_heat()

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize(
        'skin, surface, held',
        [
            (40.0, -310.0, True),
            (200.0, -160.0, True),
            (40.0, 190.0, True),
            (32.0, -0.001, True),
            (32.0, 0.0, True),
            (32.0, 0.001, True),
            (32.0, 0.001, False),
            (32.0, -1.0, False),
        ],
    )
    def test_a_new_lid_needs_a_surface_above_0_k(self, eos, skin, surface, held):
        """At full cover and zero slope, refuse a new lid whose balancing surface is not above
        0 K."""
        from copy import copy

        from aragog import lid_balance

        solidus = _open_solver(eos)._lid_T_sol
        ground = solidus - 100.0 if held else None
        flux = skin * (solidus - surface)
        s = _open_solver(eos, G=0.0, F_atm=flux, T_s=ground, delta_on=0.05)
        s.parameters.boundary_conditions.open_skin_conductance = skin
        s.set_initial_entropy(s._lid_S_sol + 3.0)
        trial = copy(s)
        y = trial._prepare_lid_start(s._S0.copy())
        trial._dSdt_single(s.parameters.solver.start_time, y)
        assert trial._lid_last.surf.T_s == pytest.approx(surface, abs=1e-10)
        start = s._S0.copy()
        last, lid = object(), object()
        s._lid_last, s._lid_y = last, lid
        if surface <= 0.0:
            with pytest.raises(ValueError, match='Start from an earlier row') as error:
                s.check_new_lid_heat()
            assert isinstance(error.value.__cause__, lid_balance.LidFluxError)
            text = str(error.value)
            assert f'lid surface {surface:.6g} K is not above 0 K' in text
            assert 'stored heat' not in text and 'Heat limit' not in text
            assert f'yr. {"Ground" if held else "Top cell"} ' in text
            assert ('ground minus solidus' in text) is held
        else:
            s.check_new_lid_heat()
        assert s._lid_last is last and s._lid_y is lid
        np.testing.assert_array_equal(s._S0, start)

    @pytest.mark.parametrize(
        'flux, delta_on, skin, ground, stable, holds',
        [
            (1000.0, 0.05, 1.0, 1439.0, True, False),
            (1000.0, 0.05, 1.0, None, True, False),
            (50000.0, 1.0, 200.0, 300.0, False, True),
            (50000.0, 1.0, 200.0, None, False, False),
        ],
    )
    def test_a_new_lid_names_a_cover_that_is_not_stable_before_its_heat(
        self, eos, flux, delta_on, skin, ground, stable, holds
    ):
        """Without a stable cover the error gives the margin, also where the heat misses as well,
        and the solve refuses the same start. A stable cover with a wrong heat keeps the heat
        error."""
        from copy import copy

        from aragog import lid_balance

        s = _open_solver(eos, G=0.0, F_atm=flux, T_s=ground, delta_on=delta_on)
        s.parameters.boundary_conditions.open_skin_conductance = skin
        s.set_initial_entropy(s._lid_S_sol + 3.0)
        start = s._S0.copy()
        trial = copy(s)
        trial._dSdt_single(
            s.parameters.solver.start_time, trial._prepare_lid_start(start.copy())
        )
        margin = float(trial._lid_last.surface.margin)
        surface = float(trial._lid_last.surf.T_s)
        assert (margin > 0.0) is stable and surface > 0.0
        with nullcontext() if holds else pytest.raises(lid_balance.LidFluxError, match='heat'):
            lid_balance.check_heat(trial._lid_last, trial._lid_hv)
        with pytest.raises(ValueError, match='Start from an earlier row') as error:
            s.check_new_lid_heat()
        assert isinstance(error.value.__cause__, lid_balance.LidFluxError)
        text = str(error.value)
        assert f'yr. {"Ground" if ground else "Top cell"} ' in text
        assert ('misses the stored heat' in text) is stable
        assert ('Heat limit' in text) is stable
        assert f'lid surface {surface:.2f} K' in text
        np.testing.assert_array_equal(s._S0, start)
        if not stable:
            words = f'No stable lid cover at the start of the call: margin {margin:.4g}, '
            assert words in text
            with pytest.raises(lid_balance.LidFluxError) as refused:
                s.solve()
            assert str(refused.value) in text

    def test_the_held_lid_takes_the_surface_temperature(self, eos):
        """The lid surface sits at ``surface_temperature`` and its loss is the conduction to it."""
        s = _open_solver(eos)
        y = _state(s, 20.0, flat=False, d=100.0)
        s._dSdt_single(0.0, y)
        ev = s._lid_last
        assert ev.surf.T_s == 500.0
        assert float(ev.surf.F_s) == pytest.approx(
            s._lid_k * (ev.T_b - 500.0) / 100.0, rel=1e-6
        )

    def test_start_of_step_reference(self, eos):
        """A consistent atmosphere reference gives exactly the imposed flux at entry."""
        s = _open_solver(eos, G=G_OPEN)
        y = _state(s, 100.0)
        s._set_lid_open_reference(y)
        node, base = _eval(s, y)[3:]
        assert node > base
        s.parameters.boundary_conditions.surface_temperature = node + 1.0
        _, loss, w, _, _ = _check_balance(s, y)
        assert w == 0.0
        assert loss == pytest.approx(-1.0, abs=1.0e-12)

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('L', [150.0, -30.0])
    def test_flux_uses_the_current_profile(self, eos, L):
        """Neither sign of a stored lid flux can set the loss on a changed mesh."""
        s = _gap_solver(eos, L)
        y = _state(s, 100.0)
        s._set_lid_open_reference(y)
        _, total, w, _, _ = _check_balance(s, y)
        assert 0.0 < w < 1.0
        assert abs(total - (GAP_F_ATM + w * (s._lid_last.surf.F_s - L))) > 1.0

    @pytest.mark.physics_invariant
    def test_warm_surface_keeps_the_profile_drop_out_of_the_weight(self, eos):
        """A warm atmosphere heats the lid even at the minimum profile drop."""
        s, y, base = _clamped_gap(eos)
        s._set_lid_open_reference(y)
        _, loss, w, _, _ = _check_balance(s, y)
        ev = s._lid_last
        assert ev.surf.T_s > base and ev.surf.F_s < 0
        assert 0.0 < w < 1.0 and loss < GAP_F_ATM
        assert ev.surf.T_m < base

    @pytest.mark.parametrize('flat,first,last', [(True, 100.0, 140.0), (False, 60.0, 70.0)])
    def test_skin_takes_the_warmer_of_the_top_node_and_base(self, eos, flat, first, last):
        """The melt temperature changes with the node only above the base."""
        s = _open_solver(eos, G=G_OPEN, T_s=1200.0)
        s._set_lid_open_reference(_state(s, first, flat=flat))
        _, _, _, node, base = _check_balance(s, _state(s, last, flat=flat))
        assert bool(node > base) == flat
        assert bool(max(node, base) > s._lid_T_m0) == flat

    @pytest.mark.parametrize('dS, flat', [(100.0, True), (140.0, True), (60.0, False)])
    def test_zero_slope_holds_the_total_flux(self, eos, dS, flat):
        """A flat atmosphere tangent leaves the total loss independent of cover."""
        s = _open_solver(eos, G=0.0)
        y = _state(s, dS, flat=flat)
        s._set_lid_open_reference(y)
        assert _check_balance(s, y)[1] == pytest.approx(-1.0, abs=1e-12)
        assert s._lid_last.rates.F_top == pytest.approx(-1.0, abs=1e-12)

    def test_solve_sets_the_reference_from_its_start_state(self, eos):
        s = _open_solver(eos, G=G_OPEN, end=1.0)
        y0 = _state(s, 100.0)
        s._S0 = y0.copy()
        s.solve()
        _, _, _, T_node, T_b = _eval(_open_solver(eos), y0)
        assert s._lid_T_m0 == max(T_node, T_b)

    @pytest.mark.usefixtures('keep_energy_trace')
    def test_booked_surface_energy_holds_the_open_flux_response(self, eos):
        """Replay the accepted nodes with an independent two-equation heat balance."""
        s = _open_solver(eos, G=G_OPEN, F_atm=-200.0, end=20.0)
        s._S0 = _state(s, 100.0)
        s.solve()
        _check_integral(s)

    def test_an_inward_start_flux_shrinks_as_the_node_warms(self, eos):
        """An increasing atmosphere flux reduces the heat absorbed by the planet."""
        gained, rise = [], []
        for G in (0.0, 5.0):
            s = _open_solver(eos, G=G, F_atm=-2000.0, T_s=1500.0, end=50.0)
            y0 = _state(s, 100.0)
            s._S0 = y0.copy()
            s.solve()
            sol = s._solution
            assert sol.success
            gained.append(sol.energy_integrals['F_int'])
            rise.append(float(sol.y[s._n_stag - 1, -1] - y0[s._n_stag - 1]))
        assert gained[0] > 0.0 and rise[0] > 0.0
        assert 0.0 < gained[1] < gained[0]
        assert rise[1] < rise[0]

    def test_the_magma_temperature_row_takes_the_floored_node(self, eos):
        """Ruling 9: under a live lid the row ``T_magma`` is ``w T_b + (1 - w) T_m``, with the
        node below the lid base held at ``T_b``."""
        s = _open_solver(eos, end=1.0e-3)
        s._S0 = _state(s, 5.0, flat=False)
        s.solve()
        assert s._solution.success
        out = s.get_state()
        y_end = np.asarray(s._solution.y, dtype=float)[:, -1]
        _, _, w, T_node, T_b = _eval(_open_solver(eos), y_end)
        assert 0.0 < w < 1.0 and T_node < T_b
        assert out.T_magma == pytest.approx(w * T_b + (1.0 - w) * max(T_node, T_b), rel=1e-12)
        assert out.T_magma > w * T_b + (1.0 - w) * T_node + 1.0

    @pytest.mark.usefixtures('keep_energy_trace')
    @pytest.mark.parametrize('chunk', [4, 2048])
    def test_largest_lid_weight_of_the_accepted_states(self, eos, monkeypatch, chunk):
        """``lid_weight_max`` of a call is the largest weight over its accepted states, also
        when the nodes pass in 4-node chunks."""
        from aragog.solver import energy_stream

        monkeypatch.setattr(energy_stream, 'CHUNK', chunk)
        s = _open_solver(eos, G=G_OPEN, end=200.0)
        s._S0 = _state(s, 100.0)
        s.solve()
        sol = s._solution
        t, Y = sol.get('energy_trace') or (sol.t, sol.y)  # the nodes of the booking
        ref = _open_solver(eos, G=G_OPEN)
        ref._lid_T_m0 = s._lid_T_m0
        w = [_eval(ref, yi)[2] for yi in np.asarray(Y, dtype=float).T]
        assert sol.lid_weight_max == max(w)
        assert 0.0 < sol.lid_weight_max
        assert s.get_state().lid_weight_max == sol.lid_weight_max


@pytest.mark.smoke
@needs_eos
class TestOpenFluxJax:
    @staticmethod
    def _rhs(s):
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

        rhs_fn, jac_fn, info = _factory_rhs(s, s.jax_lid_params())
        assert info['lid']
        return rhs_fn, jac_fn, _physical(rhs_fn, s._build_nondim_scales())

    def test_lid_params_carry_the_open_part_and_the_reference(self, eos):
        """The JAX lid parameters carry the 4 open-part fields, the flag and ``T_m0``; zeros
        without the fields."""
        s = _open_solver(eos, G=G_OPEN)
        s._set_lid_open_reference(_state(s, 100.0))
        lp = s.jax_lid_params()
        assert (lp.open_on, lp.open_L) == (1.0, -1.0)
        assert lp.open_Fp == lp.open_G == lp.open_Gl == 2.0 * G_OPEN
        assert lp.open_T_m0 == s._lid_T_m0
        lp0 = _open_solver(eos).jax_lid_params()
        assert (lp0.open_on, lp0.open_L, lp0.open_Fp, lp0.open_G, lp0.open_Gl) == (0.0,) * 5
        assert _open_solver(eos)._lid_open_T_m0() == 0.0

    @pytest.mark.physics_invariant
    @pytest.mark.parametrize('case', ['hand-set', 'clamped'])
    def test_jax_uses_the_present_lid_flux(self, eos, case):
        """JAX and NumPy use the current profile for both signs of the temperature drop."""
        if case == 'clamped':
            s, y0, _ = _clamped_gap(eos)
        else:
            s = _gap_solver(eos, 150.0)
            y0 = _state(s, 100.0)
        s._set_lid_open_reference(y0)
        dS = _eval(s, y0)[0]
        L = s.parameters.boundary_conditions.open_lid_flux
        top = s._n_stag - 1
        got = self._rhs(s)[2](y0)
        np.testing.assert_allclose(got[top], dS[top], rtol=1e-9)
        s2 = _gap_solver(eos, L + 50.0, s.parameters.boundary_conditions.surface_temperature)
        s2._set_lid_open_reference(y0)
        got2 = self._rhs(s2)[2](y0)
        np.testing.assert_allclose(got2[top], _eval(s2, y0)[0][top], rtol=1e-9)
        np.testing.assert_array_equal(got2, got)

    def test_start_of_step_and_response_match_numpy(self, eos):
        """Compare both lid rates and the entropy rate at entry and on a warmer mesh."""
        s = _open_solver(eos, G=G_OPEN)
        s._set_lid_open_reference(_state(s, 100.0))
        f = self._rhs(s)[2]
        for gap in (100.0, 140.0):
            y = _state(s, gap)
            got = f(y)
            want = _check_balance(s, y)[0]
            np.testing.assert_allclose(got[-3:], want[-3:], rtol=1e-9, atol=1.0e-300)

    @staticmethod
    def _smooth(s, dS):
        """A smooth profile up to a top cell at ``S_sol + dS`` under a 1 m lid."""
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[:n] = np.linspace(800.0, s._lid_S_sol + dS, n)
        y[-2:] = (1.0, float(s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol)))
        return y

    def _top_column(self, s, y):
        """The JAX Jacobian column of the top cell and its central difference, nondimensional."""
        rhs_fn, jac_fn, _ = self._rhs(s)
        sc = s._build_nondim_scales()
        x = (y - sc.state_offset) / sc.state_scale
        n, top = x.size, s._n_stag - 1
        J, fy, fp, fm = np.zeros((n, n)), np.empty(n), np.empty(n), np.empty(n)
        assert rhs_fn(0.0, x, fy) == 0 and jac_fn(0.0, x, fy, J) == 0
        h = 1e-6 * max(abs(x[top]), 1.0)
        rhs_fn(0.0, x + h * (np.arange(n) == top), fp)
        rhs_fn(0.0, x - h * (np.arange(n) == top), fm)
        return J[:, top], (fp - fm) / (2.0 * h)

    def test_jacobian_holds_the_response(self, eos):
        """The response term of the JAX Jacobian (with less without the conductance) against
        the same difference of central differences, on a smooth state above the lid base."""
        s0, s1 = _open_solver(eos), _open_solver(eos, G=50.0)
        y0, y1 = self._smooth(s1, 100.0), self._smooth(s1, 140.0)
        s1._set_lid_open_reference(y0)
        _, _, _, T_node, T_b = _eval(s0, y1)
        assert T_node > T_b + 1.0
        (J0, fd0), (J1, fd1) = self._top_column(s0, y1), self._top_column(s1, y1)
        top = s1._n_stag - 1
        assert J1[top] == pytest.approx(fd1[top], rel=1e-6)
        assert J1[top] - J0[top] == pytest.approx(fd1[top] - fd0[top], rel=1e-6)
        assert abs(J1[top] - J0[top]) > 1e-3 * abs(J0[top])

    def test_lid_params_use_the_measured_reference(self, eos):
        """The tangent uses the measured atmosphere temperature even before the first step."""
        s = _open_solver(eos, G=G_OPEN)
        lp = s.jax_lid_params()
        assert lp.T_held == 500.0
        y = _state(s, 100.0)
        np.testing.assert_allclose(
            self._rhs(s)[2](y)[-3:], _check_balance(s, y)[0][-3:], rtol=1e-9
        )

    def test_the_lid_weight_batch_matches_numpy_and_falls_back(self, eos, caplog):
        """The JAX batch of lid weights equals the NumPy weight at each node (rel 1e-9); when the
        batch raises, ``_lid_weights_of`` falls back to the NumPy loop."""
        s = _open_solver(eos, G=G_OPEN)
        s._set_lid_open_reference(_state(s, 100.0))
        rhs_fn = self._rhs(s)[0]
        dS = (20.0, 60.0, 80.0, 100.0, 120.0)
        Y = np.column_stack([_state(s, d) for d in dS])
        t = np.zeros(len(dS))
        want = []
        for y in Y.T:
            s._dSdt_single(0.0, y)
            want.append(s._lid_weight_now())
        want = np.array(want)
        assert np.ptp(want) > 0.5  # the nodes span the onset
        np.testing.assert_allclose(rhs_fn.lid_weights(t, Y), want, rtol=1e-9, atol=1e-15)
        empty = rhs_fn.lid_weights(t[:0], Y[:, :0])
        assert empty.shape == (0,) and empty.dtype == np.float64
        with pytest.raises(ValueError, match=r'Y_nodes shape \('):
            rhs_fn.lid_weights(t[:2], Y)
        s._cvode_lid_weights_batch = rhs_fn.lid_weights
        np.testing.assert_allclose(s._lid_weights_of(t, Y), want, rtol=1e-9, atol=1e-15)
        s._cvode_lid_weights_batch = None
        with caplog.at_level(logging.WARNING):
            np.testing.assert_array_equal(s._lid_weights_of(t, Y), want)
        assert 'batch lid weights failed' not in caplog.text

        def broken(t_pts, y_pts):
            raise RuntimeError('batch failed')

        s._cvode_lid_weights_batch = broken
        with caplog.at_level(logging.WARNING):
            got = s._lid_weights_of(t, Y)
        np.testing.assert_array_equal(got, want)
        assert 'batch lid weights failed (batch failed)' in caplog.text

    def test_jax_with_zero_slope_matches_the_constant_flux_balance(self, eos):
        """Both implementations conserve the imposed flux at zero slope."""
        s = _open_solver(eos, G=0.0)
        s._set_lid_open_reference(_state(s, 100.0))
        f = self._rhs(s)[2]
        for gap in (100.0, 140.0):
            y = _state(s, gap)
            np.testing.assert_allclose(f(y)[-3:], _check_balance(s, y)[0][-3:], rtol=1e-9)

    def test_core_module_matches_numpy_with_open_conductance(self, eos):
        """With ``core_bc='core_module'`` and a live lid, the JAX right-hand side passes
        the top basic node for the open-part response and matches NumPy (rel 1e-9)."""
        from aragog.parser import SolidRheologyParams
        from aragog.solver.entropy_solver import EntropySolver
        from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS
        from tests.test_entropy_solver_core_module_smoke import _build as _cm_build

        def _cm_open(G):
            p = _cm_build(
                core_bc='core_module', shared_eos=eos, core_module_params=CORE_MODULE_PARAMS
            ).parameters
            p.mesh.inner_radius = 6.346e6
            p.energy.convection = True
            p.boundary_conditions.outer_boundary_condition = 4
            p.boundary_conditions.outer_boundary_value = -1.0
            p.boundary_conditions.surface_temperature = 500.0
            p.boundary_conditions.subgrid_lid = True
            p.boundary_conditions.lid_mush_base = True
            p.boundary_conditions.lid_delta_on = 1.0
            for name, value in _open_fields(-1.0, G).items():
                setattr(p.boundary_conditions, name, value)
            p.boundary_conditions.normalize()
            p.phase_solid.rheology = SolidRheologyParams(
                enabled=True, stress_closure_mode='local', lid_base_mode='fixed'
            )
            s = EntropySolver(p, entropy_eos=eos)
            s.initialize()
            s.set_initial_entropy(3050.0)
            return s

        s0, s1 = _cm_open(None), _cm_open(G_OPEN)
        n = s1._n_stag
        y0 = s1._S0.copy()
        y0[n - 4 : n] = s1._lid_S_sol + 100.0
        y0[-2:] = (1.0, float(s1._lid_hv.profile_heat(0.0, 500.0, s1._lid_T_sol)))
        y1 = y0.copy()
        y1[n - 4 : n] = s1._lid_S_sol + 140.0
        s1._set_lid_open_reference(y0)
        want = np.asarray(s1._dSdt_single(0.0, y1), dtype=float)
        got0 = self._rhs(s0)[2](y1)
        got1 = self._rhs(s1)[2](y1)
        top = n - 1
        np.testing.assert_allclose(got1[top], want[top], rtol=1e-9)
        assert got1[top] != got0[top]


@pytest.mark.smoke
@needs_eos
class TestAcceptedRange:
    @staticmethod
    def _sol(s, bad):
        from scipy.optimize import OptimizeResult

        n = s._S0.size
        y = np.tile(np.asarray(s._S0, dtype=float)[:, None], (1, 3))
        if bad:
            y[2, 1] = float(s.entropy_eos.S_max) + 50.0
        t = np.array([0.0, 1.0, 2.0])
        sol = OptimizeResult(t=t, y=y, status=0, success=True)
        sol['energy_trace'] = (t, y)
        assert y.shape[0] == n
        return sol

    def _plain(self, eos, strict):
        from aragog.solver.entropy_solver import EntropySolver
        from tests.test_entropy_solver_bc_dispatch_smoke import _build

        p = _build(core_bc='quasi_steady', outer_bc=4, inner_bc=2, n_nodes=10, end_time=1.0)
        p.solver.strict_accepted_range = strict
        s = EntropySolver(p, entropy_eos=eos)
        s.initialize()
        s.set_initial_entropy(3050.0)
        return s

    def test_strict_check_raises_on_an_accepted_state_out_of_the_table(self, eos):
        """With ``strict_accepted_range`` an accepted state outside the tables raises a
        named error with the node, the entropy and the time; without it the call fails."""
        from aragog.solver.entropy_solver import AcceptedStateRangeError

        s = self._plain(eos, strict=True)
        assert s._eos_table_failure(self._sol(s, bad=False)) is None
        with pytest.raises(AcceptedStateRangeError, match=r'cell 2 .*t=1\.0+e\+00 yr'):
            s._eos_table_failure(self._sol(s, bad=True))
        s = self._plain(eos, strict=False)
        t_bad, msg = s._eos_table_failure(self._sol(s, bad=True))
        assert t_bad == 1.0 and 'cell 2' in msg

    @pytest.mark.parametrize('bad', [1, 0, 'true', None])
    def test_strict_accepted_range_is_off_by_default_and_a_bool(self, bad):
        """Off by default in the parser and in the config; anything but a bool is refused."""
        from aragog.config.solver import SolverConfig
        from aragog.parser import _SolverParameters

        assert _SolverParameters(start_time=0.0, end_time=1.0).strict_accepted_range is False
        assert SolverConfig(start_time=0.0, end_time=1.0).strict_accepted_range is False
        with pytest.raises(TypeError, match='strict_accepted_range'):
            _SolverParameters(start_time=0.0, end_time=1.0, strict_accepted_range=bad)
        with pytest.raises(TypeError, match='strict_accepted_range'):
            SolverConfig(start_time=0.0, end_time=1.0, strict_accepted_range=bad)

    def test_a_handed_over_lid_has_weight_0(self, eos):
        """After the hand-over the lid weight of the last evaluation reads 0, whatever its rates."""
        s = _open_solver(eos, G=G_OPEN)
        s._set_lid_open_reference(_state(s, 100.0))
        s._dSdt_single(0.0, _state(s, 60.0))
        w_live = s._lid_weight_now()
        assert w_live > 0.5
        s._lid_active = False
        assert s._lid_weight_now() == 0.0

    def test_the_error_is_a_runtime_error(self):
        from aragog.solver.entropy_solver import AcceptedStateRangeError

        assert issubclass(AcceptedStateRangeError, RuntimeError)


@pytest.mark.smoke
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@needs_eos
def test_the_open_part_follows_the_open_node_across_the_lid_base():
    """Compare both sides of the temperature cut with the two flux equations."""
    eos = entropy_eos_copy(EOS_DIR)
    gaps, losses = [], []
    for flat, T_s, grid in (
        (True, 500.0, range(-40, 170, 10)),
        (False, 1200.0, range(60, 130, 10)),
    ):
        s = _open_solver(eos, G=G_OPEN, T_s=T_s)
        s._set_lid_open_reference(_state(s, 100.0, flat=flat))
        f = TestOpenFluxJax._rhs(s)[2]
        for gap in grid:
            y = _state(s, float(gap), flat=flat)
            want, total, _, node, base = _check_balance(s, y)
            assert float(f(y)[-3]) == pytest.approx(float(want[-3]), rel=1e-9)
            if not flat:
                assert node < base
            gaps.append(node - base)
            losses.append(total)
    assert min(gaps) < 0 and max(gaps) > 1
    assert np.ptp(losses) > 1.0


def _check_integral(s):
    """Compare the booked energy in J with trapezoids of the independently solved loss."""
    sol = s._solution
    assert sol.success
    t, y = sol.get('energy_trace') or (sol.t, sol.y)
    assert len(t) >= 3
    loss = np.array([_check_balance(s, state)[1] for state in y.T])
    area = 4 * np.pi * s._r_basic_flat[-1] ** 2
    total = -area * SECS_PER_YEAR * np.sum(0.5 * (loss[1:] + loss[:-1]) * np.diff(t))
    assert abs(sol.energy_integrals['F_int'] - total) <= 1.0e-6 * abs(total)
    held = (
        -area
        * SECS_PER_YEAR
        * (t[-1] - t[0])
        * s.parameters.boundary_conditions.outer_boundary_value
    )
    assert abs(total - held) > 1.0e-3 * abs(total)
