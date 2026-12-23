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


def _separation_solver(rheology=False, **energy):
    """The BC 5 table solver with separation on, mixing off and the drag of the mixture."""
    s = _parity_solver(rheology=rheology, gravitational_separation=True, mixing=False, **energy)
    s.parameters.phase_mixed.separation_viscosity = 'mixture'
    s.initialize()
    return s


def _mass_flux(s, g):
    """Separation mass flux [kg/m^2/s] at the interior faces for the cell positions ``g``."""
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
    np.testing.assert_allclose(
        np.asarray(on_jax)[:, 1:-1], flux, rtol=0, atol=1e-12 * np.abs(flux).max()
    )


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
    sink. The flux at the mean melt fraction of the 2 cells keeps more than half of its size."""
    s = _separation_solver()
    face = s._n_stag // 4 * 2  # between an even cell below and an odd cell above
    even = np.arange(s._n_stag) % 2 == 0
    above = np.linspace(0.6, 1.1, 101)
    flux = np.array([_mass_flux(s, np.where(even, 0.8, x))[face] for x in above])
    law, weight = s.state.separation_law(), _spider_get_smoothing
    mean = 0.5 * (0.8 + np.minimum(above, 1.0))
    old = law(np.broadcast_to(mean[:, None], (mean.size, s._n_stag - 1)))[:, face]
    old = old * weight(0.8) / weight(mean)
    equal = int(np.argmin(np.abs(above - 0.8)))
    assert np.all(np.diff(flux) <= 1e-8 * flux[0]) and np.all(flux[above < 1.0 - 1e-9] > 0.0)
    assert np.all(flux[above >= 1.0] == 0.0)
    assert old[above >= 1.0].min() > 0.5 * old[equal]
    assert old[equal] == pytest.approx(flux[equal], rel=1e-9)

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
