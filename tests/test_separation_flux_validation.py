"""Validation of the separation flux on the real EOS tables: a cell exports only a phase that it
holds, on the numpy and on the JAX path, and the heat of the column is conserved.

Module under test: ``aragog.separation`` through the separation blocks of
``aragog.solver.entropy_state`` and ``aragog.jax.phase``. Physics context:
../docs/Explanations/two_phase_flow.md, ../docs/Validation/separation_flux.md.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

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
    if solid_viscosity:
        s.parameters.phase_solid.viscosity = solid_viscosity
    s.initialize()
    return s


def _mass_flux(s, g):
    """Separation mass flux [kg/m^2/s] at the interior faces for the cell positions ``g``: 0 at
    the solidus and 1 at the liquidus."""
    s.dSdt(0.0, _profile(s, g))
    return np.asarray(s.state._mass_flux).ravel()[1:-1].copy()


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


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_both_paths_take_the_extremum_of_the_law_between_the_cells():
    """For cells on 2 sides of the peak the numpy and the JAX flux equal the smallest law value
    between the melt fractions of the 2 cells where the melt fraction rises upward and the largest
    where it falls, sampled at 4001 melt fractions. The larger of the 2 end values misses the
    peak by more than 10 %."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s = _separation_solver()
    n = s._n_stag
    args = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters)
    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    grid = np.linspace(0.0, 1.0, 4001)
    law = s.state.separation_law()(np.repeat(grid[:, None], n - 1, axis=1))
    for pair in ((1.0, 0.0), (0.95, 0.7), (0.99, 0.6)):
        x = np.where(np.arange(n) % 2 == 0, *pair)
        rows = np.rint(4000 * np.stack([x[:-1], x[1:]])).astype(int)
        expected, ends = np.empty((2, n - 1))
        for k, (a, b) in enumerate(rows.T):
            between = law[min(a, b) : max(a, b) + 1, k]
            expected[k] = between.min() if a <= b else between.max()
            ends[k] = max(law[a, k], law[b, k])
        falls = x[:-1] > x[1:]
        assert np.all(ends[falls] < 0.9 * expected[falls])
        found = _mass_flux(s, x)
        entropy = jax.numpy.asarray(_profile(s, x))
        on_jax = compute_fluxes(entropy, 0.0, *args, mesh, jax.numpy.zeros(n)).mass_flux
        scale = np.abs(expected).max()
        np.testing.assert_allclose(found, expected, rtol=1e-4, atol=1e-9 * scale)
        np.testing.assert_allclose(on_jax[1:-1], expected, rtol=1e-4, atol=1e-9 * scale)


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


def test_the_flux_of_both_paths_scales_with_the_gravity_of_its_own_face():
    """With a gravity that rises from 8 to 12 m/s^2 along the nodes, the numpy and the JAX flux
    change at each face by the gravity of this face over the constant one."""
    jax = pytest.importorskip('jax')
    import equinox as eqx

    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s = _separation_solver()
    n = s._n_stag
    mush = np.linspace(0.7, 0.6, n)
    constant = _mass_flux(s, mush)
    gravity = np.linspace(8.0, 12.0, n + 1)
    expected = constant * (gravity / np.ravel(s.state.phase_basic._g))[1:-1]
    assert np.abs(constant).max() > 1e-6

    mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    mesh = eqx.tree_at(lambda m: m.gravity, mesh, jax.numpy.asarray(gravity))
    args = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters), mesh
    entropy = jax.numpy.asarray(_profile(s, mush))
    on_jax = compute_fluxes(entropy, 0.0, *args, jax.numpy.zeros(n)).mass_flux
    s.state.phase_basic._g = gravity
    np.testing.assert_allclose(_mass_flux(s, mush), expected, rtol=1e-12)
    np.testing.assert_allclose(on_jax[1:-1], expected, rtol=1e-9)


@pytest.mark.physics_invariant
def test_no_path_moves_mass_when_separation_is_off():
    """On a mush whose flux is above 1e-6 kg/m^2/s with gravitational_separation = true, the
    numpy and the JAX flux are exactly 0 at every node with false."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    for on in (True, False):
        s = _separation_solver(gravitational_separation=on)
        mush = np.linspace(0.7, 0.6, s._n_stag)
        mesh = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
        args = entropy_eos_jax(), PhaseParams.from_parameters(s.parameters), mesh
        entropy = jax.numpy.asarray(_profile(s, mush))
        on_jax = compute_fluxes(entropy, 0.0, *args, jax.numpy.zeros(s._n_stag)).mass_flux
        for flux in (_mass_flux(s, mush), np.asarray(on_jax)):
            assert flux.max() > 1e-6 if on else np.all(flux == 0.0)


@pytest.mark.parametrize(
    ('rheology', 'reach'), [(False, (0.0, np.inf)), (True, (1e6, 1e15))], ids=['fixed', 'solid']
)
def test_the_setup_refuses_a_law_with_2_peaks(monkeypatch, rheology, reach):
    """A law with 2 peaks stops the setup of the solver, also when it has them only at solid
    viscosities that the solid rheology can reach and the configured viscosity is outside."""
    from aragog.solver.entropy_state import EntropyState

    one_peak = EntropyState.separation_law

    def law_with_2_peaks(self, eta_solid=None):
        if not reach[0] < eta_solid < reach[1]:
            return one_peak(self, eta_solid)
        return lambda x: np.sin(2.0 * np.pi * x) ** 2

    s = _separation_solver(rheology)
    if rheology:
        assert not reach[0] < s.state.phase_basic._visc_solid < reach[1]
    monkeypatch.setattr(EntropyState, 'separation_law', law_with_2_peaks)
    with pytest.raises(ValueError, match='more than 1 peak.*solid viscosity'):
        s.initialize()


def test_the_output_refuses_a_law_with_2_peaks_at_the_viscosity_of_its_state():
    """At a solid viscosity of about 800 Pa s, between 2 viscosities of the setup check, a
    rheological transition of width 0.002 at a melt fraction of 0.92 gives the law a second
    peak. The output of a state with this viscosity raises, and passes with the default
    transition."""
    for transition in ({}, {'width': 0.002, 'melt_fraction': 0.92}):
        s = _separation_solver(True, transition, solid_viscosity=1e4)
        s.solve()
        x = np.where(np.arange(s._n_stag) % 2 == 0, 0.81, 0.9)
        s._solution.y[:, -1] = _profile(s, x)
        if transition:
            with pytest.raises(ValueError, match='more than 1 peak.*of the output state'):
                s.get_state()
        else:
            assert s.get_state().jgrav_b.max() > 1.0


@pytest.mark.physics_invariant
def test_a_clear_cell_gives_no_crystals_where_the_melting_interval_is_narrow(monkeypatch):
    """With a melting interval of 0.8 J/kg/K everywhere, a cell 0.008 J/kg/K above its liquidus
    is clear and gives no crystals to the half-molten cell below it."""
    s = _separation_solver()
    eos, liquidus = s.entropy_eos, s.entropy_eos.liquidus_entropy
    monkeypatch.setattr(eos, 'solidus_entropy', lambda P: liquidus(P) - 0.8)
    monkeypatch.setattr(s.state, '_match_surface_gradient', lambda: None)
    s.state._P_stag_cached_id = s.state._P_basic_cached_id = None
    clear = np.arange(s._n_stag) % 2 == 1
    s.state.update(liquidus(s._P_stag_flat) + np.where(clear, 0.008, -0.4), 0.0)
    melt = np.ravel(s.state.phase_staggered.melt_fraction())
    assert np.all(melt[clear] == 1.0) and np.all(np.abs(melt[~clear] - 0.5) < 1e-6)
    np.testing.assert_allclose(s.state._phi_sep_stag, melt, rtol=0, atol=1e-12)
    into_clear = np.ravel(s.state._mass_flux)[1:-1][clear[1:]]
    assert np.all(into_clear == 0.0)


@pytest.mark.parametrize(('drag', 'searches'), [('melt', 1), ('mixture', 3)])
def test_the_peak_is_searched_again_only_where_the_solid_enters_the_drag(
    monkeypatch, drag, searches
):
    """With the solid rheology the peak of the law moves with the state for the drag of the
    mixture; for the drag of the melt 1 search serves all 3 right-hand sides."""
    import aragog.solver.entropy_state as module

    s = _parity_solver(rheology=True, gravitational_separation=True, mixing=False)
    s.parameters.phase_mixed.separation_viscosity = drag
    s.initialize()
    calls, search = [], module.peak_melt_fraction
    monkeypatch.setattr(
        module, 'peak_melt_fraction', lambda *a, **k: calls.append(1) or search(*a, **k)
    )
    for melt in (0.3, 0.5, 0.7):
        s.dSdt(0.0, _profile(s, np.linspace(melt, 0.9, s._n_stag)))
    assert len(calls) == searches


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
