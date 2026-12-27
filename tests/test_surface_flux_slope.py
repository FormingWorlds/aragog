"""Settings and checks of the surface flux with a slope and of the surface temperature cap."""

from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from aragog.config.boundary import BoundaryConfig, check_surface_flux_slope
from aragog.config.energy import EnergyConfig
from aragog.jax.solver import BoundaryParams
from aragog.parser import _BoundaryConditionsParameters, _EnergyParameters
from aragog.solver.entropy_solver import (
    EntropySolver,
    _phi_cap_event_factory,
    _PhiCapRootFunction,
)

pytestmark = pytest.mark.unit

BOUNDARY = dict(
    outer_boundary_condition=4,
    outer_boundary_value=1.0e4,
    inner_boundary_condition=1,
    inner_boundary_value=0.0,
    emissivity=1.0,
    equilibrium_temperature=255.0,
    core_heat_capacity=880.0,
)
FLAGS = dict(
    conduction=True,
    convection=True,
    gravitational_separation=False,
    mixing=False,
    radionuclides=False,
    tidal=False,
)


def jax_boundary(slope, T_ref, *, kind=4):
    """JAX boundary with a reference flux of 1000 W/m^2."""
    return BoundaryParams(
        outer_bc_type=kind,
        outer_bc_value=1.0e3,
        emissivity=1.0,
        T_eq=255.0,
        inner_bc_type=2,
        inner_bc_value=0.0,
        core_density=10500.0,
        core_heat_capacity=880.0,
        tfac_core_avg=1.147,
        surface_flux_slope=slope,
        surface_flux_reference_temperature=T_ref,
    )


def parsed(**kw):
    """The boundary section as the parser holds it."""
    section = _BoundaryConditionsParameters(**{**BOUNDARY, **kw})
    section.normalize()
    return section


SECTIONS = pytest.mark.parametrize(
    'build',
    [parsed, lambda **kw: BoundaryConfig(**{**BOUNDARY, **kw})],
    ids=['parser', 'config'],
)
ENERGY = pytest.mark.parametrize('build', [_EnergyParameters, EnergyConfig])
DURATIONS = [np.timedelta64(8, 'ns'), np.timedelta64(8, 's')]
NOT_A_NUMBER = [True, False, np.True_, np.nan, np.inf, -np.inf, '100', np.array([1.0]), 10**400]
NOT_A_NUMBER += DURATIONS


@SECTIONS
@given(slope=st.floats(0.0, 1e300), T_ref=st.floats(1e-300, 1e300))
def test_a_slope_of_0_or_above_and_a_temperature_above_0_are_kept(build, slope, T_ref):
    """Any finite slope >= 0 with a finite temperature > 0 is accepted as given."""
    section = build(surface_flux_slope=slope, surface_flux_reference_temperature=T_ref)
    assert section.surface_flux_slope == slope
    assert section.surface_flux_reference_temperature == T_ref


@SECTIONS
@given(
    bad=st.sampled_from(NOT_A_NUMBER) | st.floats(max_value=0.0, exclude_max=True),
    good=st.floats(1.0, 1e4),
)
def test_a_slope_that_is_no_number_or_below_0_is_refused(build, bad, good):
    """A TOML true, NaN, an infinity, text and a negative slope, which would give a second
    balance temperature, are refused by name."""
    with pytest.raises(ValueError, match='surface_flux_slope must be'):
        build(surface_flux_slope=bad, surface_flux_reference_temperature=good)
    assert build(surface_flux_slope=0.0, surface_flux_reference_temperature=good)


@SECTIONS
@given(bad=st.sampled_from(NOT_A_NUMBER) | st.floats(max_value=0.0))
def test_a_reference_temperature_that_is_no_number_above_0_is_refused(build, bad):
    """0 K, a negative temperature and every value that is no finite number are refused by name."""
    with pytest.raises(ValueError, match='surface_flux_reference_temperature must be'):
        build(surface_flux_slope=1.0, surface_flux_reference_temperature=bad)
    assert build().surface_flux_reference_temperature is None


@SECTIONS
def test_the_2_fields_are_set_together_on_the_flux_boundary(build):
    """1 field alone, another outer boundary, and the sub-grid lid, which has its own surface
    flux, are refused; without the fields nothing changes."""
    assert build().surface_flux_slope is None
    with pytest.raises(ValueError, match='set together'):
        build(surface_flux_slope=1.0)
    with pytest.raises(ValueError, match='set together'):
        build(surface_flux_reference_temperature=2000.0)
    pair = dict(surface_flux_slope=1.0, surface_flux_reference_temperature=2000.0)
    with pytest.raises(ValueError, match='outer_boundary_condition = 4'):
        build(**pair, outer_boundary_condition=1)
    with pytest.raises(ValueError, match='subgrid_lid'):
        build(**pair, subgrid_lid=True, lid_mush_base=True)


@given(boundary=st.integers(0, 6), lid=st.booleans())
def test_no_slope_passes_on_every_boundary(boundary, lid):
    """The check acts only on a set slope: None passes on each boundary and with the lid."""
    assert check_surface_flux_slope(None, None, boundary, lid) is None
    if boundary != 4 or lid:
        with pytest.raises(ValueError, match='surface_flux_slope needs'):
            check_surface_flux_slope(1.0, 2000.0, boundary, lid)


@ENERGY
@given(value=st.none() | st.floats(1e-300, 1e300) | st.integers(1, 10**6))
def test_a_cap_above_0_or_none_is_kept(build, value):
    """The cap of the surface temperature is None, which is off, or any finite number above 0."""
    assert (
        build(**FLAGS, surface_temperature_step_cap=value).surface_temperature_step_cap == value
    )
    assert build(**FLAGS).surface_temperature_step_cap is None


@ENERGY
@given(value=st.sampled_from(NOT_A_NUMBER) | st.floats(max_value=0.0))
def test_a_cap_of_0_or_that_is_no_number_is_refused(build, value):
    """A cap that would silently be off is refused: 0, a negative number, NaN, a TOML true."""
    with pytest.raises(ValueError, match='surface_temperature_step_cap'):
        build(**FLAGS, surface_temperature_step_cap=value)
    assert build(**FLAGS, surface_temperature_step_cap=100.0)


def cap_arguments(node, start=2000.0, cap=100.0, **kw):
    """Arguments of a root function on 2 cells of scale 10 whose node temperature is ``node``."""
    base = dict(eos=None, P_stag=np.zeros(2), cell_mass=np.ones(2), n_stag=2, phi0_global=0.0)
    base.update(cap=0.0, state_scale=np.array([10.0, 10.0, 1.0]))
    return base | dict(surface_node=node, surface_start=start, cap_surface=cap) | kw


@pytest.mark.physics_invariant
@given(change=st.floats(-500.0, 500.0), cap=st.floats(1.0, 400.0))
def test_the_root_is_the_distance_of_the_surface_to_its_cap(change, cap):
    """The CVODE root and the scipy event are cap - |T_node - T_start|, equal for a fall and a
    rise, with the node temperature of the physical entropies."""

    def node(S):
        assert S == pytest.approx([20.0, 30.0])
        return 2000.0 + change

    kw = cap_arguments(node, cap=cap)
    y, g = np.array([2.0, 3.0, 7.0]), np.empty(1)
    root, event = _PhiCapRootFunction(**kw), _phi_cap_event_factory(**kw)
    assert root.evaluate(0.0, y, g) == 0
    assert g[0] == pytest.approx(cap - abs(change), abs=1e-9)
    assert event(0.0, y) == pytest.approx(g[0], abs=1e-12)
    assert root.binding_cap == event.binding_cap == 'surface'


def test_the_tightest_cap_ends_the_call_and_a_failed_lookup_does_not():
    """With an entropy cap that is nearer, that cap is the one named; a node temperature that
    cannot be read leaves a positive root, so the integration goes on."""
    kw = cap_arguments(lambda S: 1990.0, cap_entropy=5.0, S0_per_cell=np.array([21.0, 31.0]))
    root, g = _PhiCapRootFunction(**kw), np.empty(1)
    root.evaluate(0.0, np.array([2.0, 3.0, 0.0]), g)
    assert g[0] == pytest.approx(4.0) and root.binding_cap == 'entropy'

    def broken(S):
        raise ValueError('no table')

    kw = cap_arguments(broken, cap=30.0)
    root, event = _PhiCapRootFunction(**kw), _phi_cap_event_factory(**kw)
    root.evaluate(0.0, np.zeros(3), g)
    assert g[0] == event(0.0, np.zeros(3)) == 30.0
    assert root.binding_cap is None


@pytest.mark.parametrize('core_bc, lid', [('gradient', False), ('energy_balance', True)])
def test_the_surface_cap_is_refused_on_a_gradient_core_and_under_a_lid(core_bc, lid):
    """The state of the gradient core holds no cell entropies, and under a lid the top node is not
    the surface. Without the cap both settings pass."""
    solver = EntropySolver.__new__(EntropySolver)
    solver._core_bc, solver._lid_on = core_bc, lid
    energy = SimpleNamespace(surface_temperature_step_cap=None)
    solver.parameters = SimpleNamespace(energy=energy)
    assert solver._surface_cap(np.zeros(3)) == {}
    energy.surface_temperature_step_cap = 30.0
    with pytest.raises(ValueError, match='surface_temperature_step_cap needs'):
        solver._surface_cap(np.zeros(3))


@pytest.mark.parametrize(
    'end, stop, failure',
    [
        (1970.0, {'status': 0}, None),
        (1969.0, {'status': 0}, 'changed by 31 K'),
        (2031.0, {'status': 0}, 'changed by 31 K'),
        (1969.0, {'status': 1}, 'changed by 31 K'),
        (1969.0, {'status': 1, 'cap_fired': True, 'cap_label': 'surface'}, None),
        (1969.0, {'status': 1, 'cap_fired': True, 'cap_label': 'phi'}, 'changed by 31 K'),
        (1969.0, {'status': 0, 'cap_fired': True, 'cap_label': 'surface'}, None),
        (1968.0, {'status': 0, 'cap_fired': True, 'cap_label': 'surface'}, 'changed by 32 K'),
        (np.nan, {'status': 0, 'cap_fired': True, 'cap_label': 'surface'}, 'changed by nan K'),
        (1969.0, {'status': 0, 'cap_fired': True, 'cap_label': 'phi'}, 'changed by 31 K'),
        (1969.0, {'status': 0, 'cap_fired': True, 'cap_label': None}, 'changed by 31 K'),
        (1970.0, {'status': 0, 'cap_fired': True, 'cap_label': 'phi'}, None),
        (np.nan, {'status': 0}, 'changed by nan K'),
        (
            1969.0,
            {'status': 1, 'cap_fired': True, 'cap_label': 'surface', 't': [5.0, 5.0]},
            'in no time',
        ),
        (
            1999.0,
            {'status': 0, 'cap_fired': True, 'cap_label': 'phi', 't': [5.0, 5.0]},
            'in no time',
        ),
    ],
)
def test_a_surface_past_its_cap_fails_unless_the_cap_ended_the_call(end, stop, failure):
    """The end of a call 31 K from its start fails with a cap of 30 K, also where another cap or an
    unnamed one ended the call. A stop of this cap passes up to 1.05 times the cap, for the error
    of its time. No stop passes without time."""
    solver = EntropySolver.__new__(EntropySolver)
    solver._n_stag = 1
    cap = {'surface_node': lambda S: S[0], 'surface_start': 2000.0, 'cap_surface': 30.0}
    sol = SimpleNamespace(**{'t': [5.0, 6.0], 'y': np.array([[2000.0, end]]), **stop})
    message = solver._surface_change_failure(sol, cap)
    assert message is None if failure is None else failure in str(message)


def law(slope, T_ref):
    return SimpleNamespace(surface_flux_slope=slope, surface_flux_reference_temperature=T_ref)


def solver_with(slope, T_ref):
    """A solver of which only the settings of the law are read, with a flux of 1000 W/m^2."""
    solver = EntropySolver.__new__(EntropySolver)
    settings = law(slope, T_ref)
    settings.outer_boundary_value = 1.0e3
    solver.evaluator = SimpleNamespace(boundary_conditions=SimpleNamespace(_settings=settings))
    return solver


def callback(slope, T_ref, flux=1.0e3):
    """A right-hand side that names the law it was built with."""
    boundary = law(slope, T_ref)
    boundary.outer_bc_value = flux
    return SimpleNamespace(boundary_params=boundary)


@pytest.mark.parametrize(
    'built',
    [
        callback(None, None),
        callback(2.0, 2000.0),
        callback(1.0, 1999.0),
        callback(1.0, 2000.0, flux=-1.0e3),
        SimpleNamespace(),
    ],
    ids=['no_slope', 'other_slope', 'other_temperature', 'other_flux', 'unnamed'],
)
def test_a_jax_right_hand_side_of_another_law_is_refused(built):
    """The solver refuses a right-hand side with another slope, reference temperature or flux than
    its settings, or one that does not name them, before the integration."""
    with pytest.raises(ValueError, match='surface_flux_slope'):
        solver_with(1.0, 2000.0)._check_jax_factory_slope(built)
    assert solver_with(1.0, 2000.0)._check_jax_factory_slope(callback(1.0, 2000.0)) is None


def test_a_jax_right_hand_side_with_a_slope_the_solver_lacks_is_refused():
    """A stale slope of an earlier call is refused; without a slope on both sides, or with a
    right-hand side that carries no boundary, nothing is checked. A boundary mode that ignores the
    flux value can carry an array."""
    with pytest.raises(ValueError, match='surface_flux_slope'):
        solver_with(None, None)._check_jax_factory_slope(callback(0.0, 2000.0))
    for flux in (1.0e3, -1.0e3, np.ones(2)):
        built = callback(None, None, flux)
        assert solver_with(None, None)._check_jax_factory_slope(built) is None
    assert solver_with(None, None)._check_jax_factory_slope(SimpleNamespace()) is None


@pytest.mark.parametrize(
    'wrap',
    [float, np.float32, np.array, jnp.asarray, lambda v: jnp.asarray(v, jnp.bfloat16)],
    ids=['float', 'float32', 'array', 'jax', 'jax_bfloat16'],
)
def test_the_jax_boundary_takes_the_law_as_a_number_or_a_scalar_array(wrap):
    """``BoundaryParams`` stores arrays, so it also takes the values of another instance."""
    b = jax_boundary(wrap(8.0), wrap(2000.0))
    again = jax_boundary(b.surface_flux_slope, b.surface_flux_reference_temperature)
    assert float(again.surface_flux_slope) == 8.0
    assert float(again.surface_flux_reference_temperature) == 2000.0


@pytest.mark.parametrize(
    'bad', [*NOT_A_NUMBER, -1.0, jnp.asarray(-1.0), jnp.asarray(True), np.array(8, 'm8[ns]')]
)
def test_the_jax_boundary_refuses_a_law_that_is_no_number(bad):
    """Reject each invalid number in either field of the flux law."""
    for slope, T_ref in ((bad, 2000.0), (8.0, bad)):
        with pytest.raises(ValueError, match='surface_flux_'):
            jax_boundary(slope, T_ref)


def test_the_jax_flux_law_needs_both_fields_and_boundary_four():
    """Reject a missing reference temperature and a grey-body boundary."""
    with pytest.raises(ValueError, match='surface_flux_'):
        jax_boundary(8.0, None)
    with pytest.raises(ValueError, match='outer_boundary_condition = 4'):
        jax_boundary(8.0, 2000.0, kind=1)
