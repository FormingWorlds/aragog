"""Validation of the separation flux on the real EOS tables: a cell exports only a phase that it
holds, on the numpy and on the JAX path, and the heat of the column is conserved.

Module under test: ``aragog.separation`` through the separation blocks of
``aragog.solver.entropy_state`` and ``aragog.jax.phase``. Physics context:
../docs/Explanations/two_phase_flow.md, ../docs/Validation/separation_flux.md.
"""

from __future__ import annotations

import functools
import itertools
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from aragog.rheology import SolidRheologyParams
from aragog.separation import PEAK_ERROR, check_single_peak, face_flux, peak_melt_fraction
from aragog.solver.entropy_solver import SECS_PER_YEAR
from aragog.solver.entropy_state import _spider_get_smoothing
from tests.conftest import assert_legend_clear, entropy_eos_jax, needs_eos, opaque_legend
from tests.test_mixing_face_flux_smoke import _parity_solver, _profile

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(60)]

G_CELLS = (-1.0, -0.1, 0.0, 1e-9, 0.05, 0.3, 0.6, 0.8, 0.95, 1.0 - 1e-9, 1.0, 1.1, 2.0)


def _separation_solver(rheology=False, transition=None, solid_viscosity=None, **energy):
    """The BC 5 table solver with separation on, mixing off and the drag of the mixture; the
    rheological transition and the solid viscosity [Pa s] of the solver if not given."""
    energy = {'gravitational_separation': True, 'mixing': False} | energy
    s = _parity_solver(rheology=rheology, **energy)
    s.parameters.phase_mixed.separation_viscosity = 'mixture'
    for key, value in (transition or {}).items():
        setattr(s.parameters.phase_mixed, f'rheological_transition_{key}', value)
    if solid_viscosity is not None:
        s.parameters.phase_solid.viscosity = solid_viscosity
    s.initialize()
    return s


def _mass_flux(s, g):
    """Separation mass flux [kg/m^2/s] at the interior faces for the cell positions ``g``: 0 at
    the solidus and 1 at the liquidus."""
    s.dSdt(0.0, _profile(s, g))
    return np.asarray(s.state._mass_flux).ravel()[1:-1].copy()


def _jax_mass_flux(s, entropy, eos=None, **mesh_fields):
    """Separation mass flux of the JAX path at all nodes [kg/m^2/s] for the cell entropies
    [J/kg/K], with other EOS tables or other fields of the mesh, for example ``gravity``."""
    import equinox as eqx
    import jax.numpy as jnp

    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    for name, value in mesh_fields.items():
        mesh = eqx.tree_at(
            lambda m: getattr(m, name), mesh, jnp.asarray(value), is_leaf=lambda x: x is None
        )
    args = eos or entropy_eos_jax(), PhaseParams.from_parameters(s.parameters), mesh
    fluxes = compute_fluxes(jnp.asarray(entropy), 0.0, *args, jnp.zeros(s._n_stag))
    return np.asarray(fluxes.mass_flux)


def _missing_phase(j, below, above):
    """Faces whose flux ``j`` takes melt or crystals out of a cell that holds none: positive
    ``j`` takes melt from the cell below and crystals from the cell above, negative the reverse."""
    return ((j > 0) & ((below <= 0) | (above >= 1))) | ((j < 0) & ((above <= 0) | (below >= 1)))


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
def test_no_cell_exports_a_phase_that_it_does_not_hold(rheology):
    """Every pair of cell positions g from -1 (solid) to 2 (melt), in both orders, at every face
    pressure of an Earth-size column: the numpy flux is exactly 0 at a face where the phase that
    would leave a cell is missing there, some faces carry a flux, and the JAX flux equals the
    numpy one to 1e-12 of its largest value."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s = _separation_solver(rheology)
    n = s._n_stag
    pairs = [
        np.where(np.arange(n) % 2 == 0, a, b) for a, b in itertools.product(G_CELLS, repeat=2)
    ]
    flux = np.array([_mass_flux(s, g) for g in pairs])
    below, above = np.array(pairs)[:, :-1], np.array(pairs)[:, 1:]
    bad = _missing_phase(flux, below, above)
    assert not bad.any(), (bad.sum(), below[bad][:3], above[bad][:3], flux[bad][:3])
    assert flux.max() > 1e-6

    eos, params = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters)
    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    entropies = jax.numpy.asarray(np.array([_profile(s, g) for g in pairs]))
    zero = jax.numpy.zeros(n)
    on_jax = jax.jit(
        jax.vmap(lambda y: compute_fluxes(y, 0.0, eos, params, mesh, zero).mass_flux)
    )(entropies)
    on_jax = np.asarray(on_jax)
    assert np.all(on_jax[:, [0, -1]] == 0.0)
    assert not _missing_phase(on_jax[:, 1:-1], below, above).any()
    np.testing.assert_allclose(on_jax[:, 1:-1], flux, rtol=0, atol=1e-12 * np.abs(flux).max())


@pytest.mark.physics_invariant
def test_both_paths_take_the_extremum_of_the_law_between_the_cells():
    """For cells on 2 sides of the peak the numpy and the JAX flux equal the smallest law value
    between the melt fractions of the 2 cells where the melt fraction rises upward and the largest
    where it falls, sampled at 4001 melt fractions. The larger of the 2 end values misses the
    peak by more than 10 %."""
    pytest.importorskip('jax')
    s = _separation_solver()
    n = s._n_stag
    grid = np.linspace(0.0, 1.0, 4001)
    law = s.state.separation_law()(np.repeat(grid[:, None], n - 1, axis=1))
    for pair in ((1.0, 0.0), (0.95, 0.7), (0.99, 0.6)):
        x = np.where(np.arange(n) % 2 == 0, *pair)
        low, high = np.rint(4000 * np.sort(pair)).astype(int)
        between, ends = law[low : high + 1], np.maximum(law[low], law[high])
        falls = x[:-1] > x[1:]
        expected = np.where(falls, between.max(axis=0), between.min(axis=0))
        assert np.all(ends[falls] < 0.9 * expected[falls])
        found, on_jax = _mass_flux(s, x), _jax_mass_flux(s, _profile(s, x))
        scale = np.abs(expected).max()
        np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-9 * scale)
        np.testing.assert_allclose(on_jax[1:-1], expected, rtol=1e-4, atol=1e-9 * scale)


@pytest.mark.physics_invariant
def test_the_cubic_law_is_the_tanh_law_with_the_weight_16_x2_1_minus_x_2():
    """The 2 forms of phase_smoothing give flux laws that differ only by their weights. A weight
    4 x (1 - x) misses by more than 50 % at a melt fraction of 0.1."""
    x = np.array([0.1, 0.3, 0.5, 0.9])
    law = {}
    for form in ('tanh', 'cubic_hermite'):
        s = _separation_solver(phase_smoothing=form)
        law[form] = s.state.separation_law()(np.repeat(x[:, None], s._n_stag - 1, axis=1))
    tanh, cubic = _spider_get_smoothing(x), 16.0 * x**2 * (1.0 - x) ** 2
    assert abs(4.0 * x[0] * (1.0 - x[0]) / cubic[0] - 1.0) > 0.5
    assert np.abs(law['tanh']).max() > 1e-6
    np.testing.assert_allclose(
        law['cubic_hermite'], law['tanh'] * (cubic / tanh)[:, None], rtol=1e-12
    )


@pytest.mark.physics_invariant
def test_the_flux_of_both_paths_scales_with_the_gravity_of_its_own_face():
    """With a gravity that rises from 8 to 12 m/s^2 along the nodes, the numpy and the JAX flux
    change at each face by the gravity of this face over the constant one."""
    pytest.importorskip('jax')
    s = _separation_solver()
    n = s._n_stag
    mush = np.linspace(0.7, 0.6, n)
    constant = _mass_flux(s, mush)
    gravity = np.linspace(8.0, 12.0, n + 1)
    expected = constant * (gravity / np.ravel(s.state.phase_basic._g))[1:-1]
    assert np.abs(constant).max() > 1e-6

    on_jax = _jax_mass_flux(s, _profile(s, mush), gravity=gravity)
    s.state.phase_basic._g = gravity
    np.testing.assert_allclose(_mass_flux(s, mush), expected, rtol=1e-12)
    np.testing.assert_allclose(on_jax[1:-1], expected, rtol=1e-9)


@pytest.mark.physics_invariant
def test_no_path_moves_mass_when_separation_is_off():
    """On a mush whose flux is above 1e-6 kg/m^2/s with gravitational_separation = true, the
    numpy and the JAX flux are exactly 0 at every node with false."""
    pytest.importorskip('jax')
    for on in (True, False):
        s = _separation_solver(gravitational_separation=on)
        mush = np.linspace(0.7, 0.6, s._n_stag)
        for flux in (_mass_flux(s, mush), _jax_mass_flux(s, _profile(s, mush))):
            assert flux.max() > 1e-6 if on else np.all(flux == 0.0)


def test_the_setup_refuses_a_law_with_2_peaks(monkeypatch):
    """A law with 2 peaks stops the setup of the solver, with and without solid rheology."""
    from aragog.solver.entropy_state import EntropyState

    for rheology in (False, True):
        s = _separation_solver(rheology)
        with monkeypatch.context() as patched:
            law = lambda self, eta_solid=None: lambda x: np.sin(2.0 * np.pi * x) ** 2  # noqa: E731
            patched.setattr(EntropyState, 'separation_law', law)
            with pytest.raises(ValueError, match='more than 1 peak'):
                s.initialize()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('smoothing', ['tanh', 'cubic_hermite'])
@pytest.mark.parametrize('buoyancy', ['mixture', 'solid'])
def test_the_transition_limits_give_1_peak_at_every_solid_viscosity(smoothing, buoyancy):
    """Solid rheology with the mixture drag allows a rheological transition with its centre at a
    melt fraction of at most 0.7 and a width of 0.05 to 0.2. At the corners of these limits the
    law of the EOS tables has 1 peak at 57 solid viscosities from that of the melt to 1e40 times
    it, to a dip of 1e-12 kg/m^2/s. A centre of 0.9 at a width of 0.05 and a width of 0.3 at a
    centre of 0.7 give 2 peaks."""
    s = _separation_solver(phase_smoothing=smoothing)
    phase, pressure = s.state.phase_basic, s._P_basic_flat[1:-1]
    phase._separation_buoyancy, phase._matprop_smooth_width = buoyancy, 0.01
    decades = np.append(np.arange(0.0, 4.0, 0.2), np.arange(4.0, 41.0))
    solids = phase._visc_liquid * 10.0**decades

    def refused(centre, width):
        phase._phi_rheo, phase._phi_width = centre, width
        for solid in solids:
            try:
                check_single_peak(
                    s.state.separation_law(solid), pressure, np.full(pressure.size, 1e9)
                )
            except ValueError:
                return True
        return False

    assert not any(refused(c, w) for c in (0.2, 0.7) for w in (0.05, 0.2))
    assert refused(0.9, 0.05) and refused(0.7, 0.3)


@settings(max_examples=60, deadline=None)
@given(centre=st.floats(), width=st.floats(), rheology=st.booleans())
@example(centre=0.7, width=0.05, rheology=True)
@example(centre=0.7, width=0.2, rheology=True)
@example(centre=0.7 + 1e-9, width=0.2, rheology=True)
@example(centre=0.4, width=0.05 - 1e-9, rheology=True)
@example(centre=0.4, width=0.2 + 1e-9, rheology=True)
@example(centre=0.4, width=0.002, rheology=False)
@example(centre=0.4, width=0.002 - 1e-9, rheology=False)
@example(centre=0.4, width=np.inf, rheology=False)
def test_the_drag_of_the_mixture_refuses_a_transition_outside_its_limits(
    centre, width, rheology
):
    """With solid rheology any centre above 0.7 and any width outside 0.05 to 0.2 is refused by
    name, also NaN and infinity. At a fixed viscosity the width must be finite and at least 0.002,
    which the check of the law resolves; there the law itself decides on the centre."""
    s = _limits_solver(rheology)
    phase = s.state.phase_basic
    phase._phi_rheo, phase._phi_width = centre, width
    low, high = (0.05, 0.2) if rheology else (0.002, np.finfo(float).max)
    valid = low <= width <= high and (centre <= 0.7 or not rheology)
    with patch('aragog.solver.entropy_solver.check_single_peak'):
        if valid:
            s._check_separation_law()
        else:
            with pytest.raises(ValueError, match='rheological_transition_'):
                s._check_separation_law()


@functools.lru_cache(maxsize=2)
def _limits_solver(rheology):
    return _separation_solver(rheology)


def test_solid_rheology_refuses_a_solid_that_is_softer_than_the_melt():
    """With the solid viscosity of the state in the drag, a configured solid viscosity below that
    of the melt stops the setup and one in the output state stops ``get_state``. A solid with the
    viscosity of the melt passes the setup. The drag of the melt does not read the solid, and no
    drag reads it at the 2 walls, where the flux is 0."""
    melt = _limits_solver(True).state.phase_basic._visc_liquid
    with pytest.raises(ValueError, match=r'phase_solid\.viscosity .*softer than the melt'):
        _separation_solver(True, solid_viscosity=0.99 * melt)
    _separation_solver(True, solid_viscosity=melt)
    s = _separation_solver(True, solid_viscosity=1e4)
    s.solve()
    assert s.get_state().jgrav_b.size == s._n_stag + 1
    s.state.phase_basic._visc_liquid = 1.01 * s.state._eta_eff_basic[1:-1].min()
    s.state.phase_basic._separation_viscosity = 'melt'
    s._check_separation_law(s.state._eta_eff_basic)
    s.state.phase_basic._separation_viscosity = 'mixture'
    with pytest.raises(ValueError, match='output state .*softer than the melt'):
        s.get_state()
    walls = np.full(s._n_stag + 1, 1e22)
    walls[[0, -1]] = 1e-3 * melt
    s._check_separation_law(walls)


@pytest.mark.parametrize('phase', ['solid', 'liquid'])
def test_the_setup_refuses_a_viscosity_that_is_not_a_number(phase):
    """A mistyped viscosity of either phase stops the setup by name."""
    s = _parity_solver()
    getattr(s.parameters, f'phase_{phase}').viscosity = '1e10 Pa s'
    with pytest.raises(ValueError, match=rf"phase_{phase}\.viscosity .*'1e10 Pa s'"):
        s.initialize()


@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan, np.inf, 'nan', True])
@pytest.mark.parametrize('phase', ['solid', 'liquid'])
def test_the_setup_refuses_a_viscosity_that_is_not_positive_and_finite(phase, bad):
    """A viscosity of either phase of 0, a negative one, NaN, infinity or a boolean stops the
    setup by name, also without gravitational separation."""
    s = _parity_solver()
    getattr(s.parameters, f'phase_{phase}').viscosity = bad
    with pytest.raises(ValueError, match=rf'phase_{phase}\.viscosity must be'):
        s.initialize()


@pytest.mark.parametrize('threshold', [0.501, 0.99])
def test_the_mixture_drag_refuses_a_viscosity_switch_near_the_liquidus(threshold):
    """With the solid viscosity of the state in the drag, ``phi_visc_single`` above 0.5 stops the
    setup by name; 0.5 and below pass. The drag of the melt does not read it."""
    s = _separation_solver(True)
    phase = s.state.phase_basic
    for allowed in (0.01, 0.5):
        phase._rheology = replace(phase._rheology, phi_visc_single=allowed)
        s._check_separation_law()
    phase._rheology = replace(phase._rheology, phi_visc_single=threshold)
    with pytest.raises(ValueError, match='phi_visc_single must be at most 0.5'):
        s._check_separation_law()
    phase._separation_viscosity = 'melt'
    s._check_separation_law()


def _largest_heat_flux_error(s, solid):
    """Largest error [W/m^2] of the separation flux at a solid viscosity ``solid`` [Pa s] between a
    solid or clear cell and a cell at 65 melt fractions, in both orders. The right flux is the
    extremum of the law between the cells, at 2001 melt fractions and at the peak that is found."""
    pressure = s._P_basic_flat[1:-1]
    law = s.state.separation_law(solid)
    peak = peak_melt_fraction(law, pressure.size)
    grid = np.repeat(np.linspace(0.0, 1.0, 2001)[:, None], pressure.size, axis=1)
    x = np.vstack([grid, peak])
    values, error = law(x), np.zeros(pressure.size)
    cells = grid[np.r_[0:1950:50, 1950:2001:2]]
    for one, other in itertools.product(cells, grid[[0, -1]]):
        for below, above in ((one, other), (other, one)):
            outside = (x < np.minimum(below, above)) | (x > np.maximum(below, above))
            between = np.ma.array(values, mask=outside)
            right = (between.max if below[0] > above[0] else between.min)(axis=0)
            error = np.maximum(error, np.abs(face_flux(law, below, above, peak) - right))
    return (error * s.state.phase_basic._eos.latent_heat(pressure)).max()


@pytest.mark.physics_invariant
def test_the_flux_is_right_with_the_viscosity_switch_at_its_limit_and_wrong_near_the_liquidus():
    """With the switch ``phi_visc_single`` at 0.5 the flux between 2 cells is right to 1e-6 W/m^2
    for a solid as viscous as the melt and for one 1e16 times as viscous, with a smoothing width
    of 0.01. With the switch at 0.98 the flux of the stiff solid is wrong by more than 1e4 W/m^2:
    below the switch the solid raises the viscosity again, so the law has a second peak."""
    s = _separation_solver(True)
    phase = s.state.phase_basic
    phase._matprop_smooth_width = 0.01
    stiff = 1e16 * phase._visc_liquid
    for solid in (phase._visc_liquid, stiff):
        assert _largest_heat_flux_error(s, solid) < 1e-6
    phase._rheology = replace(phase._rheology, phi_visc_single=0.98)
    assert _largest_heat_flux_error(s, stiff) > 1e4


def test_a_viscosity_switch_near_the_liquidus_passes_the_setup_without_the_solid_rheology():
    """Without the solid rheology no viscosity reads ``phi_visc_single``, so the setup takes a
    value of 0.99 with the drag of the mixture, and the flux is that of the default value."""
    s = _parity_solver(gravitational_separation=True, mixing=False)
    s.parameters.phase_mixed.separation_viscosity = 'mixture'
    s.parameters.phase_solid.rheology = SolidRheologyParams(phi_visc_single=0.99)
    s.initialize()
    phase = s.state.phase_basic
    assert not phase._rheology.enabled and phase._separation_viscosity == 'mixture'
    cells = np.linspace(0.9, 0.1, s._n_stag)
    np.testing.assert_array_equal(_mass_flux(s, cells), _mass_flux(_separation_solver(), cells))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('lower', [0.5, 0.0], ids=['mush below', 'solid below'])
def test_a_clear_cell_gives_no_crystals_where_the_melting_interval_is_narrow(
    monkeypatch, lower
):
    """With a melting interval of 0.8 J/kg/K everywhere, a cell 0.008 J/kg/K above its liquidus
    is clear and gives no crystals to a half-molten or a solid cell below it, on both paths."""
    pytest.importorskip('jax')
    import equinox as eqx

    s = _separation_solver()
    eos, liquidus = s.entropy_eos, s.entropy_eos.liquidus_entropy
    monkeypatch.setattr(eos, 'solidus_entropy', lambda P: liquidus(P) - 0.8)
    monkeypatch.setattr(s.state, '_match_surface_gradient', lambda: None)
    s.state._P_stag_cached_id = s.state._P_basic_cached_id = None
    clear = np.arange(s._n_stag) % 2 == 1
    entropy = liquidus(s._P_stag_flat) + np.where(clear, 0.008, -0.8 * (1.0 - lower))
    s.state.update(entropy, 0.0)
    melt = np.ravel(s.state.phase_staggered.melt_fraction())
    assert np.all(melt[clear] == 1.0) and np.all(np.abs(melt[~clear] - lower) < 1e-6)
    tables = entropy_eos_jax()
    solidus = eqx.tree_at(lambda curve: curve._S, tables._liquidus, tables._liquidus._S - 0.8)
    narrow = eqx.tree_at(lambda e: e._solidus, tables, solidus)
    on_jax = _jax_mass_flux(s, entropy, eos=narrow)
    for flux in (np.ravel(s.state._mass_flux), on_jax):
        assert np.all(flux[1:-1][clear[1:]] == 0.0)


@pytest.mark.parametrize(('drag', 'searches'), [('melt', 1), ('mixture', 3)])
def test_the_peak_is_searched_again_only_where_the_solid_enters_the_drag(drag, searches):
    """With the solid rheology the peak of the law moves with the state for the drag of the
    mixture; for the drag of the melt 1 search serves all 3 right-hand sides."""
    import aragog.solver.entropy_state as module

    s = _parity_solver(rheology=True, gravitational_separation=True, mixing=False)
    s.parameters.phase_mixed.separation_viscosity = drag
    s.initialize()
    with patch.object(module, 'peak_melt_fraction', wraps=module.peak_melt_fraction) as search:
        for melt in (0.3, 0.5, 0.7):
            s.dSdt(0.0, _profile(s, np.linspace(melt, 0.9, s._n_stag)))
    assert search.call_count == searches


@pytest.mark.parametrize(
    ('rheology', 'drag', 'stored'),
    [(False, 'mixture', True), (True, 'melt', True), (True, 'mixture', False)],
)
def test_the_jax_factory_replaces_the_peak_of_another_law(rheology, drag, stored):
    """The factory of the JAX right-hand side stores the peak of its own law where the solid
    viscosity of the state does not enter the drag, and no peak where it does. A mesh that comes
    with the peak of a pressure-independent law at a melt fraction of 0.3 gives the rates of a
    mesh without a peak bit for bit. The flux with a stored peak is that of the search."""
    pytest.importorskip('jax')
    import equinox as eqx
    import jax.numpy as jnp

    import aragog.jax.phase as module
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian
    from tests.test_cmb_closure_ledger import _jax_args

    s = _parity_solver(rheology=rheology, gravitational_separation=True, mixing=False)
    s.parameters.phase_mixed.separation_viscosity = drag
    s.initialize()
    surface = s.parameters.boundary_conditions  # a constant heat loss needs no surface state
    surface.outer_boundary_condition, surface.outer_boundary_value = 4, 100.0
    eos, _, mesh, walls, heating, _ = _jax_args(s)
    params = module.PhaseParams.from_parameters(s.parameters)
    entropy = _profile(s, np.where(np.arange(s._n_stag) % 2 == 0, 0.95, 0.6))
    other = eqx.tree_at(
        lambda m: m.separation_peak,
        mesh,
        jnp.full(s._n_stag - 1, 0.3),
        is_leaf=lambda x: x is None,
    )
    scales = s._build_nondim_scales()
    y, rates = entropy / scales.state_scale, np.empty((2, scales.n))
    for rate, start in zip(rates, (mesh, other), strict=True):
        parts = eos, params, start, walls, heating, scales, 'quasi_steady'
        assert build_jax_rhs_and_jacobian(*parts)[0](0.0, y, rate) == 0
    np.testing.assert_array_equal(rates[1], rates[0])
    assert np.abs(rates[0]).max() > 0.0

    peak = module.with_separation_peak(other, eos, params).separation_peak
    assert (peak is not None) == stored
    searched = _jax_mass_flux(s, entropy)
    wrong = _jax_mass_flux(s, entropy, separation_peak=other.separation_peak)
    assert np.abs(wrong - searched).max() > 0.1 * np.abs(searched).max() > 1e-7
    if stored:
        with patch.object(module, 'peak_melt_fraction', side_effect=AssertionError):
            found = _jax_mass_flux(s, entropy, separation_peak=peak)
        np.testing.assert_array_equal(found, searched)
    off = module.PhaseParams.from_parameters(s.parameters, grav_sep=False)
    assert module.with_separation_peak(other, eos, off).separation_peak is None


@pytest.mark.parametrize(
    ('rheology', 'drag'), [(False, 'mixture'), (True, 'melt'), (True, 'mixture')]
)
def test_a_rate_takes_3_values_of_the_law_at_each_face(rheology, drag):
    """A rate of the CVODE path evaluates the law of a face at the peak and at the 2 cells only,
    also where the law follows the solid viscosity of the state. A Jacobian does this twice, for
    the slopes in the cells and in the tables, whatever its number of rows."""
    pytest.importorskip('jax')
    import aragog.jax.phase as module
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian, clear_jit_cache
    from tests.test_cmb_closure_ledger import _jax_args

    s = _separation_solver(rheology=rheology)
    s.parameters.phase_mixed.separation_viscosity = drag
    s.initialize()
    surface = s.parameters.boundary_conditions
    surface.outer_boundary_condition, surface.outer_boundary_value = 4, 100.0
    eos, _, mesh, walls, heating, _ = _jax_args(s)
    params = module.PhaseParams.from_parameters(s.parameters)
    scales = s._build_nondim_scales()
    clear_jit_cache()
    rhs, jac = build_jax_rhs_and_jacobian(eos, params, mesh, walls, heating, scales)[:2]
    values, law_of = [], module.separation_law

    def counted(*args):
        law = law_of(*args)
        return lambda x: values.append(x.shape[0]) or law(x)

    y = _profile(s, np.linspace(0.3, 0.9, s._n_stag)) / scales.state_scale
    n = scales.n
    with patch.object(module, 'separation_law', counted):
        assert rhs(0.0, y, np.empty(n)) == 0
        assert sum(values) == 3
        assert jac(0.0, y, None, np.empty((n, n))) == 0
    assert sum(values) == 3 + 6


@pytest.mark.parametrize(
    ('transition', 'width', 'smoothing', 'error'),
    [
        ({'width': 0.2, 'melt_fraction': 0.4}, 0.01, 'tanh', 1e-9),
        ({'width': 0.05, 'melt_fraction': 0.7}, 0.01, 'tanh', 1e-9),
        ({'width': 0.1, 'melt_fraction': 0.5}, 0.0, 'cubic_hermite', 1e-9),
        ({'width': 0.2, 'melt_fraction': 0.7}, 0.01, 'tanh', PEAK_ERROR),
    ],
)
def test_the_stored_law_has_the_peak_of_the_law(transition, width, smoothing, error):
    """The peak from the stored law is the peak of the full search for solids of 1e2 to 1e42 Pa s,
    at every face where the melt is lighter: the melt fractions differ by at most the last
    spacing of the search, and the flux by a relative 1e-9. Where the transition puts the peak
    next to the clear melt, the flux keeps the accepted error of the peak."""
    pytest.importorskip('jax')
    import jax
    import jax.numpy as jnp

    import aragog.jax.phase as module

    s = _separation_solver(rheology=True, transition=transition)
    s.parameters.phase_mixed.matprop_smooth_width = width
    s.parameters.phase_mixed.phase_smoothing = smoothing
    params = module.PhaseParams.from_parameters(s.parameters)
    eos, mesh = entropy_eos_jax(), module.MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    stored = module.with_separation_peak(mesh, eos, params).separation_table
    n = s._n_stag - 1

    @jax.jit
    def both(log10_eta):
        law = module.separation_law(eos, params, mesh, log10_eta)
        peaks = jnp.stack(
            [
                peak_melt_fraction(law, n, xp=jnp),
                module.peak_of_stored_law(stored, log10_eta),
            ]
        )
        return peaks, law(peaks)

    lighter = 0
    for log10_eta in np.arange(2.0, 42.0, 0.25):
        peaks, flux = map(np.asarray, both(log10_eta + 0.25 * np.arange(n) / n))
        rises = flux[0] > 0.0
        lighter += rises.sum()
        assert np.abs(peaks[1] - peaks[0])[rises].max() <= 2.0**-16
        assert np.abs(flux[1] / flux[0] - 1.0)[rises].max() <= error
    assert lighter >= 160 * n // 2


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_heat_of_the_column_changes_only_through_its_walls():
    """Melt over mush over solid, without convection: the sum of rho T V dS/dt over the cells
    equals the heat that enters at the CMB minus the heat that leaves at the surface, to 1e-12 of
    the heat that separation moves between cells."""
    s = _separation_solver(convection=False)
    n = s._n_stag
    rate = np.ravel(s.dSdt(0.0, _profile(s, np.linspace(-0.2, 1.2, n))))[:n] / SECS_PER_YEAR
    storage = np.ravel(s.state.capacitance_staggered()) * s._volume_flat * rate
    area = 4.0 * np.pi * s._r_basic_flat**2
    heat = np.ravel(s.state.heat_flux) * area
    moved = np.abs(np.ravel(s.state._jgrav_heat) * area).max()
    assert moved > 1e15
    assert storage.sum() == pytest.approx(heat[0] - heat[-1], abs=1e-12 * moved)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_flux_out_of_a_mush_stops_as_the_cell_above_clears(validation_plot):
    """Melt rises from a cell at melt fraction 0.8 into the cell above. The flux never rises as
    the upper cell goes from 0.6 to 1 and is exactly 0 from 1 on, where no crystals are left to
    sink. The flux at the face state (the entropy interpolated to the face, weighted with the cell
    below) keeps more than a third of its size."""
    s = _separation_solver()
    face = s._n_stag // 4 * 2  # between an even cell below and an odd cell above
    even = np.arange(s._n_stag) % 2 == 0
    above = np.linspace(0.6, 1.1, 101)
    flux, at_face = np.empty((2, above.size))
    for i, x in enumerate(above):
        flux[i] = _mass_flux(s, np.where(even, 0.8, x))[face]
        at_face[i] = np.ravel(s.state.phase_basic.melt_fraction())[1:-1][face]
    law, weight = s.state.separation_law(), _spider_get_smoothing
    old = law(np.broadcast_to(at_face[:, None], (above.size, s._n_stag - 1)))[:, face]
    old = old * weight(0.8) / weight(at_face)
    equal = int(np.argmin(np.abs(above - 0.8)))
    assert np.all(np.diff(flux) <= 1e-8 * flux[0]) and np.all(flux[above < 1.0 - 1e-9] > 0.0)
    assert np.all(flux[above >= 1.0] == 0.0)
    assert old[above >= 1.0].min() > old[equal] / 3.0
    assert old[equal] == pytest.approx(flux[equal], rel=0.01)
    # the entropy of the face still rises above g = 1, where the mean melt fraction stays at 0.9
    assert old[-1] < 0.7 * old[above >= 1.0][0]

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.axvline(1.0, color=plt.rcParams['text.color'], lw=0.8, alpha=0.5)
        ax.plot(above, flux, color='C0', label='separation flux')
        ax.plot(above, old, ':', color='C1', label='flux at the\nface state')
        ax.set_xlabel('melt position $g$ of the cell above')
        ax.set_ylabel('mass flux [kg m$^{-2}$ s$^{-1}$]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'separation_face_flux')
