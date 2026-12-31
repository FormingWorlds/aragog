"""Heat, growth and the Jacobian of a lid supplied by the top cell."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

from aragog import lid_supply
from aragog.parser import SolidRheologyParams
from aragog.separation import SEPARATION_HEAT_MODES, heat_of_moving_melt
from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build, needs_eos
from tests.test_separation_heat import _ends_from_the_files, _phase_heat

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(300), needs_eos]


def _column(
    enabled=True,
    floor=0.0,
    separation=True,
    share=1.0,
    drag='melt',
    thin=False,
    heat='phase',
    grain=1.0e-3,
    eos_dir=EOS_DIR,
):
    """Build a column with a mush base and a prescribed atmosphere flux."""
    params = _build(
        core_bc='quasi_steady',
        outer_bc=4,
        outer_bc_value=20.0,
        inner_bc=2,
        n_nodes=10,
        end_time=1.0,
    )
    bc = params.boundary_conditions
    if thin:
        params.mesh.inner_radius = 6.346e6
        bc.surface_temperature = 500.0
    bc.subgrid_lid = bc.lid_mush_base = True
    if enabled is not None:
        bc.lid_base_supply = enabled
        bc.lid_crystal_retention = share
    bc.normalize()
    params.energy.kappah_floor = floor
    params.energy.gravitational_separation = separation
    params.energy.separation_heat = heat
    params.phase_mixed.separation_viscosity = drag
    params.phase_mixed.grain_size = grain  # [m]
    params.energy.convection = True
    params.phase_solid.rheology = SolidRheologyParams(
        enabled=True, stress_closure_mode='local', lid_base_mode='fixed'
    )
    solver = EntropySolver(params, entropy_eos=entropy_eos_copy(eos_dir))
    solver.initialize()
    solver.set_initial_entropy(3050.0)
    return solver


def test_supply_requires_separation():
    """Only the supply law can operate with a zero floor."""
    with pytest.raises(ValueError, match='gravitational_separation'):
        _column(separation=False)
    with pytest.raises(ValueError, match='kappah_floor'):
        _column(enabled=False)
    assert _column()._lid_supply is not None


@pytest.mark.physics_invariant
def test_default_and_disabled_rates_are_bit_equal():
    """An explicit false leaves the default heat and entropy rates unchanged."""
    from tests.test_lid_mush_base import _mush_states

    a, b = _column(None, 10.0), _column(False, 10.0, share=0.0)
    assert a._lid_supply is b._lid_supply is None
    for y in _mush_states(a):
        left = a._dSdt_single(0.0, y)
        right = b._dSdt_single(0.0, y)
        assert np.isfinite(left).all()
        assert np.asarray(left).tobytes() == np.asarray(right).tobytes()


def test_solver_checks_options_changed_after_parsing():
    """A value set on the parsed parameters gets the same limits as one in a file. Without the
    supply law nothing of it stays."""
    s = _column()
    bc = s.parameters.boundary_conditions
    for name, value in (('lid_crystal_retention', 1.5), ('lid_base_supply', 1)):
        valid = getattr(bc, name)
        setattr(bc, name, value)
        with pytest.raises(ValueError, match=name):
            s.initialize()
        setattr(bc, name, valid)
    s.initialize()
    assert s._lid_budget is not None
    bc.lid_base_supply, s.parameters.energy.kappah_floor = False, 10.0
    s.initialize()
    assert s._lid_supply is s._lid_budget is None


@pytest.mark.physics_invariant
def test_viscous_scale_at_constant_pressure():
    """A central difference includes the melt and temperature parts of viscosity."""
    from copy import copy

    from scipy.optimize import brentq

    from aragog.lid_supply import viscous_temperature

    s = _column()
    ph = copy(s.state.phase_staggered)
    ph.set_pressure(np.array([s._lid_P]))

    def state(entropy):
        """Return the temperature in K and log viscosity in Pa s."""
        ph.set_entropy(np.array([entropy]))
        ph.update()
        return float(ph.temperature().item()), np.log(ph.viscosity().item())

    table = s._lid_supply
    for x in (0.12, 0.32, 0.45):
        entropy = s._lid_S_sol + x * (s._lid_S_liq - s._lid_S_sol)
        t, _ = state(entropy)

        def log_eta(target):
            """Evaluate the phase viscosity at a specified temperature in K."""
            root = brentq(lambda v: state(v)[0] - target, s._lid_S_sol, s._lid_S_liq)
            return state(root)[1]

        ref = 0.002 / (log_eta(t - 0.001) - log_eta(t + 0.001))
        slope = np.interp(entropy, table.entropy, table.slope)
        assert ref > 0.0
        assert viscous_temperature(slope) == pytest.approx(ref, rel=1.0e-4)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', SEPARATION_HEAT_MODES)
def test_heat_supply_at_cell_pressure(mode):
    """Compare the heat table with a solidus gradient and an upward mass flux, and the heat that
    1 kg of arriving melt moves with the heat of moving melt from the table files."""
    s = _column(share=0.4, heat=mode)
    table, eos = s._lid_supply, s.entropy_eos
    gravity = abs(s.state.phase_staggered.gravitational_acceleration().ravel()[-1])
    pressure = s._lid_P * np.array([0.9, 1.1])
    temperature = eos.temperature(pressure, eos.solidus_entropy(pressure).ravel())
    depth = np.ptp(pressure) / (s.state.cell_density[-1] * gravity)
    conduction = s._lid_k * np.diff(temperature.ravel()).item() / depth
    assert conduction > 0
    assert table.conduction == pytest.approx(conduction, rel=1.0e-10)

    # A solid receiver admits the largest heat flux between its melt fraction and the donor's.
    x = np.linspace(0.0, 1.0, 16385)
    mass = s.state.separation_law(lid=True)(x[:, None]).ravel()
    whole = eos.latent_heat(s._lid_P).item()
    heat = np.full_like(x, whole)
    if mode == 'phase':
        heat = _phase_heat(_ends_from_the_files(np.array([s._lid_P])), x)
        assert heat.max() < 0.9 * whole
    assert 0 < mass[len(x) // 8] < mass.max() and mass[-1] == 0
    for fraction in (0.125, 1.0):
        entropy = s._lid_S_sol + fraction * (s._lid_S_liq - s._lid_S_sol)
        expected = (heat * mass)[x <= fraction].max()
        flux = np.interp(entropy, table.entropy, table.melt_flux)
        assert flux == pytest.approx(expected, rel=1.0e-6)
        if mode == 'phase':
            moved = np.interp(entropy, table.entropy, table.counterflow)
            at_x = np.interp(fraction, x, heat)
            assert moved == pytest.approx((1.0 - 0.4 * fraction) * at_x, rel=1.0e-6)
            assert np.interp(entropy, s._lid_budget.entropy, s._lid_budget.supply) == flux
    assert (table.counterflow is None) == (s._lid_budget is None) == (mode == 'interval')


@pytest.mark.physics_invariant
@pytest.mark.parametrize('share', [0.0, 0.5, 1.0])
def test_the_solver_checks_the_melt_that_the_lid_takes(share):
    """The solver accepts its growth at 6 melt fractions. With the heat of the whole interval in
    the supply, in the freezing or in both it stops as soon as the cell loses 2e-6 more heat."""
    s = _column(share=share)
    right, interval = s._lid_supply, _column(share=share, heat='interval')._lid_supply
    wrong = (
        right._replace(melt_flux=interval.melt_flux),
        right._replace(counterflow=None),
        interval,
    )
    refused = [0, 0, 0]
    for x in (0.003, 0.02, 0.05, 0.1, 0.2, 0.4):
        s._lid_supply = right
        lid = _set_lid(s, x, 30.0)
        s._check_lid_step(s._lid_delta_lo, 0, 0.0)
        assert lid.surf.q_b > lid.F_c and lid.rates.stop == 1.0
        for k, table in enumerate(wrong):
            s._lid_supply = table
            slower = _set_lid(s, x, 30.0).F_b > lid.F_b + 2.0e-6 * lid.surf.q_b
            with pytest.raises(RuntimeError, match='the lid ') if slower else nullcontext():
                s._check_lid_step(s._lid_delta_lo, 0, 0.0)
            refused[k] += slower
    assert refused[0] > 0
    assert (refused[1] > 0) == (share > 0.0)
    assert refused[2] == (5 if share > 0.0 else refused[0])


@pytest.mark.physics_invariant
def test_the_check_does_not_take_its_heat_from_the_table_of_the_lid(monkeypatch):
    """The solver refuses its growth when the table is built with the heat of the interval."""
    modes = []

    def swapped(eos, pressure, mode):
        """Return the heat of the whole interval at the first call, for the table."""
        modes.append(mode)
        return heat_of_moving_melt(eos, pressure, 'interval' if len(modes) == 1 else mode)

    monkeypatch.setattr(lid_supply, 'heat_of_moving_melt', swapped)
    s = _column(share=1.0)
    assert modes[0] == 'phase'
    assert s._lid_supply.melt_flux.max() > 1.1 * s._lid_budget.supply.max()
    _set_lid(s, 0.2, 30.0)
    with pytest.raises(RuntimeError, match=r'violated at step 7, t=2.5\d*e\+01 yr: the lid '):
        s._check_lid_step(s._lid_delta_lo, 7, 25.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('right', [True, False])
def test_a_solve_stops_with_the_error_of_the_melt_check(right):
    """A solve of 0.01 yr lets the lid grow, and stops when the lid takes its heat from a table
    with the heat of the whole interval."""
    s = _column(floor=1.0e-6)
    s.parameters.solver.end_time = 0.01
    start = np.array(s._S0[: s._n_stag])
    start[-1] = s._lid_S_sol + 0.3 * (s._lid_S_liq - s._lid_S_sol)
    s.set_initial_lid(30.0, 30.0 * s._lid_hv.profile_heat(0.0, 950.0, s._lid_T_sol))
    s.set_initial_entropy(start)
    if not right:
        s._lid_supply = _column(floor=1.0e-6, heat='interval')._lid_supply
    with (
        nullcontext()
        if right
        else pytest.raises(
            RuntimeError, match=r'lid invariant violated at step \d+, t=\S+ yr: the lid '
        )
    ):
        s.solve()
        assert s.get_state().lid_delta > 30.0


def _set_lid(s, x, thickness, surface=950.0):
    """Evaluate a full lid [m] over a melt fraction x, with a surface temperature [K]."""
    y = s._S0.copy()
    y[s._n_stag - 1] = s._lid_S_sol + x * (s._lid_S_liq - s._lid_S_sol)
    y[-2:] = (thickness, thickness * s._lid_hv.profile_heat(0.0, surface, s._lid_T_sol))
    s._dSdt_single(0.0, y)
    return s._lid_last


@pytest.mark.physics_invariant
def test_the_solver_accepts_its_growth_between_the_nodes_of_the_table():
    """Where the supply curve bends upwards its straight lines lie above it. The solver accepts the
    growth there for lids over which rising melt or freezing melt limits the front."""
    s = _column()
    limited = 0
    for x in (0.0051, 0.01003, 0.065338, 0.077, 0.0775, 0.08, 0.085):
        for thickness in np.geomspace(300.0, 700.0, 25):
            lid = _set_lid(s, x, thickness)
            supply = np.interp(lid.S_f, s._lid_supply.entropy, s._lid_supply.melt_flux)
            limited += lid.surf.q_b - lid.F_c > supply
            s._check_lid_step(s._lid_delta_lo, 0, 0.0)
    assert 50 < limited < 175


@pytest.mark.physics_invariant
def test_the_solver_accepts_its_growth_close_to_the_heat_balance():
    """The front of a lid that conducts hardly more than the cell brings keeps all crystals. The
    heat that drives it is then a small difference of 2 fluxes of 538 W/m²."""
    from scipy.optimize import brentq

    s = _column()

    def drive(x):
        """Heat that freezing must supply [W/m²]."""
        lid = _set_lid(s, x, 30.0)
        return lid.surf.q_b - lid.F_c

    balance = brentq(drive, 0.5, 0.55, xtol=1.0e-16)
    drives = []
    for offset in np.geomspace(1.0e-5, 1.0e-15, 41):
        drives.append(drive(balance - offset))
        s._check_lid_step(s._lid_delta_lo, 0, 0.0)
    assert drives[0] > 0.1 and min(drives) < 1.0e-10


@pytest.mark.physics_invariant
@pytest.mark.parametrize('share', [0.0, 1.0])
def test_melt_denser_than_the_crystals_supplies_no_heat(share):
    """Melt that sinks brings nothing to the lid, and the solver accepts the growth of the lid."""
    s = _column(share=share, thin=True, grain=0.1)
    assert s.state.separation_law(lid=True)(np.array([[0.3]])).item() < 0.0
    assert np.all(s._lid_supply.melt_flux == 0.0)
    for x in (0.1, 0.2, 0.3):
        lid = _set_lid(s, x, 300.0, surface=500.0)
        assert lid.rates.speed > 0.0 and lid.rates.stop == 1.0
        assert 0.0 <= lid.F_b - lid.F_c < 1.0e-3 * lid.surf.q_b
        s._check_lid_step(s._lid_delta_lo, 0, 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('case', ['last melt', 'thickness limit'])
def test_the_check_leaves_out_a_front_that_a_stop_slows(case):
    """In the last 0.5 J/kg/K above the solidus and near 80 % of the top cell a stop slows the
    front, so it needs more melt than can rise. The solver accepts this."""
    from dataclasses import replace

    s = _column(thin=True)
    x, thickness = 0.3, 0.79 * s._lid_h_top
    if case == 'last melt':
        x, thickness = 0.2 / (s._lid_S_liq - s._lid_S_sol), 300.0
    lid = _set_lid(s, x, thickness, surface=500.0)
    assert lid.surf.q_b > lid.F_c and lid.rates.w == 1.0 and lid.rates.speed > 0.0
    assert (lid.rates.stop < 1.0) == (case == 'thickness limit')
    s._check_lid_step(s._lid_delta_lo, 0, 0.0)
    s._lid_last = replace(
        lid, rates=replace(lid.rates, stop=1.0), S_f=max(lid.S_f, s._lid_S_sol + 1.0)
    )
    with pytest.raises(RuntimeError, match='the lid needs melt'):
        s._check_lid_step(s._lid_delta_lo, 0, 0.0)


@pytest.mark.physics_invariant
def test_the_check_needs_a_lid_that_grows():
    """A table with the heat of the interval fails under a growing lid over all or a small part of
    the surface. The check leaves out a cell without a lid and a lid that melts from below."""
    from dataclasses import replace

    s = _column()
    s._lid_supply = _column(heat='interval')._lid_supply
    growing, melting = _set_lid(s, 0.2, 30.0), _set_lid(s, 0.56, 30.0)
    assert growing.rates.speed > 0.0 > melting.rates.speed and melting.rates.w > 0.9
    for cover in (1.0, 1.0e-6):
        with pytest.raises(RuntimeError, match='the lid '):
            s._check_lid_melt(replace(growing, rates=replace(growing.rates, w=cover)))
    s._check_lid_melt(replace(growing, rates=replace(growing.rates, w=0.0)))
    s._check_lid_melt(melting)


@pytest.mark.physics_invariant
def test_separation_law_at_the_pressure_of_the_lid():
    """The flux is rho x (1 - x) times the relative velocity in the top cell itself."""
    from copy import copy

    s = _column()
    x = np.array([0.2, 0.3, 0.5])
    ph = copy(s.state.phase_staggered)
    ph.set_pressure(np.full(3, s._lid_P))
    ph.set_entropy(s._lid_S_sol + x * (s._lid_S_liq - s._lid_S_sol))
    ph._g = abs(np.ravel(s.state.phase_staggered.gravitational_acceleration())[-1])
    ph.update()
    expected = ph.density() * x * (1.0 - x) * ph.relative_velocity()
    flux = s.state.separation_law(lid=True)(x[:, None]).ravel()
    np.testing.assert_allclose(flux, np.ravel(expected), rtol=1.0e-6)
    faces = np.broadcast_to(x[:, None], (3, s._n_stag - 1))
    below = s.state.separation_law()(faces)[:, -1]
    assert np.all(np.abs(below / flux - 1.0) > 1.0e-3)


@pytest.mark.physics_invariant
def test_lid_refuses_invalid_heat_and_temperature():
    """A conductivity that is not finite and a base hotter than the cell stop the solver."""
    from dataclasses import replace

    from aragog.lid_supply import build_supply

    s = _column(thin=True)
    y = s._S0.copy()
    y[-2:] = (20.0, 20.0 * s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol))
    s._dSdt_single(0.0, y)
    s._check_lid_step(s._lid_delta_lo, 0, 0.0)
    cell = s.state.phase_staggered.temperature().ravel()[-1]
    for change in ({'T_b': cell + 1.0}, {'F_b': np.nan}):
        valid = s._lid_last
        s._lid_last = replace(valid, **change)
        with pytest.raises(RuntimeError, match='base temperature'):
            s._check_lid_step(s._lid_delta_lo, 0, 0.0)
        s._lid_last = valid
    s._lid_k_crust = np.nan
    with pytest.raises(ValueError, match='Invalid heat'):
        build_supply(s, 1.0)


def test_separation_at_lid_requires_one_peak(monkeypatch):
    """An extra peak at the pressure of the lid invalidates the supply from melt."""
    from aragog.lid_supply import build_supply

    s = _column()

    def two_peaks(*, lid):
        """Return a synthetic mass flux in kg/m²/s with two equal maxima."""
        assert lid
        return lambda x: np.sin(2 * np.pi * x) ** 2

    monkeypatch.setattr(s.state, 'separation_law', two_peaks)
    with pytest.raises(ValueError, match='more than 1 peak'):
        build_supply(s, 1.0)


def test_the_lid_refuses_tables_without_heat_for_the_phase_change(monkeypatch):
    """Tables that leave no heat for the melt at the pressure of the lid base stop the setup."""
    from aragog import lid_supply

    s = _column()
    no_heat = np.array([-1.0]), np.array([1.0e5])
    monkeypatch.setattr(lid_supply, 'heat_of_moving_melt', lambda *_: no_heat)
    with pytest.raises(ValueError, match='heat of moving melt must be positive'):
        lid_supply.build_supply(s, 1.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('heat', SEPARATION_HEAT_MODES)
@pytest.mark.parametrize('share', [0.0, 1.0])
def test_column_rates_and_jacobian(share, heat):
    """Compare both live paths and their derivatives away from changes of branch."""
    jax = pytest.importorskip('jax')
    from tests.test_subgrid_lid_jax_rhs import (
        _evaluate,
        _factory_rhs,
        _physical,
        lid_top_against_numpy,
    )

    s = _column(share=share, heat=heat)
    rhs, jac, info = _factory_rhs(s, s.jax_lid_params())
    assert info['lid']
    scales = s._build_nondim_scales()
    y = s._S0.copy()
    top = s._n_stag - 1
    y[:top] = np.linspace(3050.0, 3000.0, top)
    y[top] = s._lid_S_sol + 0.13731 * (s._lid_S_liq - s._lid_S_sol)
    y[-2:] = (30.0, 30.0 * float(s._lid_hv.profile_heat(0.0, 950.0, s._lid_T_sol)))
    got, want = lid_top_against_numpy(s, y)
    np.testing.assert_allclose(got, want, rtol=1.0e-10, atol=1.0e-14)
    physical = _physical(rhs, scales)
    expected = s._dSdt_single(0.0, y)
    np.testing.assert_allclose(physical(y)[-2:], expected[-2:], rtol=1.0e-10, atol=1.0e-14)
    assert s._lid_last.T_b <= s.state.phase_staggered.temperature().ravel()[-1]
    assert jax.config.x64_enabled
    _, matrix = _evaluate(rhs, jac, y, scales)
    for index, step in ((top, 1.0e-4), (-2, 1.0e-4), (-1, abs(y[-1]) * 1.0e-5)):
        perturb = np.zeros_like(y)
        perturb[index] = step
        plus = s._dSdt_single(0.0, y + perturb).copy()
        minus = s._dSdt_single(0.0, y - perturb).copy()
        fd = (plus - minus) / (2 * step)
        measured = matrix[:, index] / scales.rhs_scale / scales.state_scale[index]
        np.testing.assert_allclose(measured[-2:], fd[-2:], rtol=1.0e-6, atol=1.0e-14)

    # At higher melt fraction the supply exceeds the heat demand of the lid.
    y[top] = s._lid_S_sol + 0.25 * (s._lid_S_liq - s._lid_S_sol)
    numpy_speed = s._dSdt_single(0.0, y)[-2]
    ev = s._lid_last
    mass = s.state.separation_law(lid=True)(np.array([[0.25]])).item()
    first, last = heat_of_moving_melt(s.entropy_eos, np.array([s._lid_P]), heat)
    assert mass * (0.75 * first + 0.25 * last).item() > ev.surf.q_b > 0
    assert ev.rates.w == 1 and ev.rates.stop == 1
    assert (numpy_speed > 0) == (share == 1)
    assert physical(y)[-2] == pytest.approx(numpy_speed, rel=1.0e-10, abs=1.0e-14)


@pytest.mark.physics_invariant
def test_jax_lid_over_rock_and_exposed_melt():
    """Both libraries agree where the base is colder than the solidus and where melt is exposed."""
    pytest.importorskip('jax')
    from tests.test_subgrid_lid_jax_rhs import lid_top_against_numpy

    s = _column()
    top, span = s._n_stag - 1, s._lid_S_liq - s._lid_S_sol
    y = s._S0.copy()
    y[-2:] = (30.0, 30.0 * s._lid_hv.profile_heat(0.0, 950.0, s._lid_T_sol))
    covers = []
    # The table holds the solidus temperature in a band below the solidus entropy.
    for offset in (-300.0, -100.0, 0.57 * span, 0.58 * span, 0.585 * span):
        y[top] = s._lid_S_sol + offset
        got, want = lid_top_against_numpy(s, y)
        np.testing.assert_allclose(got, want, rtol=1.0e-9, atol=1.0e-14)
        covers.append(float(s._lid_last.rates.w))
        assert (s._lid_last.T_b < s._lid_T_sol) == (offset < 0.0)
    assert covers[0] == covers[1] == pytest.approx(1.0)
    assert any(0.05 < cover < 0.95 for cover in covers)


@pytest.mark.physics_invariant
def test_jax_reports_a_flux_that_is_not_finite(monkeypatch):
    """A viscosity that is not a number sets the fault of the lid in the JAX function."""
    pytest.importorskip('jax')
    from aragog.jax import surface_lid as jsl
    from tests.test_subgrid_lid_jax_rhs import lid_top_against_numpy

    s = _column()
    y = s._S0.copy()
    y[-2:] = (30.0, 30.0 * s._lid_hv.profile_heat(0.0, 950.0, s._lid_T_sol))
    calls, lid_top = [], jsl.lid_top
    monkeypatch.setattr(jsl, 'lid_top', lambda *args: calls.append(args) or lid_top(*args))
    lid_top_against_numpy(s, y)
    *state, cell, flux_in, flux_grid, isotherm, heating = calls[0]
    for eta, expected in ((cell['eta'], 0.0), (np.nan, 1.0)):
        changed = {**cell, 'eta': eta}
        result = lid_top(*state, changed, flux_in, flux_grid, isotherm, heating, check=True)
        assert np.isfinite(result[1]) == (expected == 0.0)
        assert result[5][-1] == expected


def test_supply_rejects_mixture_drag():
    """A fixed supply curve needs melt viscosity as the drag law."""
    with pytest.raises(ValueError, match='lid_base_supply.*separation_viscosity'):
        _column(drag='mixture')
    assert _column(enabled=False, floor=10.0, drag='mixture')._lid_supply is None


@pytest.mark.parametrize('floor', [-0.01, np.inf, np.nan, True])
def test_supply_requires_nonnegative_finite_diffusivity(floor):
    """The interior still needs a physical diffusivity in m²/s."""
    with pytest.raises(ValueError, match='kappah_floor'):
        _column(floor=floor)


@pytest.mark.physics_invariant
def test_stop_warning_at_batch_node(caplog):
    """A short encounter with the growth limit must appear even between output times."""
    from aragog.solver.energy_stream import EnergyQuadrature

    s = _column(thin=True)
    t = np.array([0.0, 1.0, 2.0])
    y = np.tile(s._S0[:, None], (1, len(t)))
    y[s._n_stag - 1] = s._lid_S_sol + 20.0
    y[-2] = s._lid_h_top * np.array([0.5, 0.8, 0.5])
    y[-1] = y[-2] * s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol)
    for k in range(t.size):
        s._dSdt_single(t[k], y[:, k])
        assert s._lid_stop_with_melt(s._lid_last) == (k == 1)
    for offset in (20.0, 20.0, -1.0):
        y[s._n_stag - 1, 1] = s._lid_S_sol + offset
        stream = EnergyQuadrature(s)
        stream._start(t, y, None)
        stream._batch_checks(t, y, 0)
        assert not stream.errors
        assert stream.lid_stop_with_melt is (offset > 0)
        assert caplog.text.count('Lid growth stops with melt') == 1


@pytest.mark.physics_invariant
def test_stop_survives_freezing_in_the_same_call():
    """Report a stop on the first accepted state even if the last state is solid."""
    from scipy.optimize import OptimizeResult

    s = _column(thin=True)
    y = np.tile(s._S0[:, None], (1, 2))
    y[-2] = s._lid_h_top * 0.8
    y[-1] = y[-2] * s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol)
    for offset in (20.0, -1.0, 20.0):
        y[s._n_stag - 1] = s._lid_S_sol + np.array([offset, -1.0])
        s._solution = OptimizeResult(y=y.copy(), t=np.array([0.0, 1.0]), status=0)
        result = s.get_state()
        assert not s._lid_stop_with_melt(s._lid_last)
        assert result.lid_stop_with_melt is (offset > 0)


@pytest.mark.physics_invariant
def test_front_temperature_at_phase_boundaries():
    """The base takes the cell temperature over solid rock, including the smoothing band."""
    s = _column(thin=True)
    y = s._S0.copy()
    y[-2:] = (20.0, 20.0 * s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol))
    for offset in (-30.0, -4.0, -0.5, 0.0, 0.5, 10.0, 80.0):
        y[s._n_stag - 1] = s._lid_S_sol + offset
        s._dSdt_single(0.0, y)
        cell = s.state.phase_staggered.temperature().ravel()[-1]
        ev = s._lid_last
        assert ev.T_b <= cell
        if offset <= 0.0:
            assert ev.T_b == cell
            assert ev.rates.ddelta == 0.0
            assert ev.F_b == pytest.approx(ev.surf.q_b, rel=1.0e-12)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'enabled, fraction, expected', [(True, 0.8, True), (True, 0.4, False), (False, 0.4, None)]
)
def test_stop_flag_in_snapshot(enabled, fraction, expected, tmp_path):
    """Report the growth limit only for a supply calculation."""
    import netCDF4

    s = _column(enabled=enabled, floor=10.0, thin=True)
    s.parameters.solver.end_time = 1.0e-5
    initial = np.asarray(s._S0[: s._n_stag]).copy()
    initial[-1] = s._lid_S_sol + 20.0
    delta = s._lid_h_top * fraction
    s.set_initial_lid(delta, delta * s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol))
    s.set_initial_entropy(initial)
    s.solve()
    result = s.get_state()
    assert not result.failed
    assert result.lid_stop_with_melt is expected
    path = tmp_path / 'lid.nc'
    result.to_netcdf(path)
    with netCDF4.Dataset(path) as output:
        key = 'lid_stop_with_melt'
        if enabled:
            assert int(output[key][...]) == int(expected)
            assert 'lost by the cell' in output['lid_F_base'].long_name
            assert 'limited lid growth over melt' in output[key].long_name
        else:
            assert key not in output.variables
            assert output['lid_F_base'].long_name == 'Flux into the base of the sub-grid lid'


@pytest.mark.physics_invariant
def test_constant_viscosity_in_hot_liquid():
    """Above the smoothing band a constant melt viscosity leaves the full flux."""
    from copy import copy

    from aragog.lid_supply import base_heat_supply
    from aragog.surface_lid import convective_base_flux

    s = _column()
    ph = copy(s.state.phase_staggered)
    gravity = abs(ph.gravitational_acceleration().ravel()[-1])
    entropy = s._lid_S_liq + 0.75 * (s._lid_S_liq - s._lid_S_sol)
    ph.set_pressure(np.full(3, s._lid_P))
    ph.set_entropy(entropy + np.array([-1.0, 0.0, 1.0]))
    ph.update()
    assert np.all(np.diff(ph.temperature().ravel()) > 0.0)
    assert np.all(np.diff(ph.viscosity().ravel()) == 0.0)
    props = (
        ph.thermal_conductivity().ravel()[1],
        ph.density().ravel()[1],
        ph.heat_capacity().ravel()[1],
        ph.thermal_expansivity().ravel()[1],
        gravity,
        ph.viscosity().ravel()[1],
    )
    drop = ph.temperature().ravel()[1] - s._lid_T_sol
    full = convective_base_flux(drop, *props, s._lid_ra_crit)
    flux, _ = base_heat_supply(s._lid_supply, entropy, full, *props)
    assert full > 0.0
    assert flux - s._lid_supply.conduction == pytest.approx(full, rel=1.0e-10)
