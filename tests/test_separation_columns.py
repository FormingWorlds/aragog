"""Validation of the separation flux on the PALEOS P-S tables: a stored interior of a coupled run
with a nearly clear top cell over a mush.

Module under test: the separation flux of ``aragog.solver.entropy_state`` and
``aragog.jax.phase`` through the CVODE solve of ``aragog.solver.entropy_solver``. Physics context: ../docs/Explanations/two_phase_flow.md,
../docs/Validation/separation_flux.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from aragog.parser import (
    Parameters,
    _BoundaryConditionsParameters,
    _EnergyParameters,
    _InitialConditionParameters,
    _MeshParameters,
    _PhaseMixedParameters,
    _PhaseParameters,
    _SolverParameters,
)
from aragog.rheology import SolidRheologyParams
from tests.conftest import (
    assert_legend_clear,
    entropy_eos_copy,
    needs_cvode,
    opaque_legend,
    write_ps_table,
)

pytestmark = [pytest.mark.reference_pinned, pytest.mark.physics_invariant]

STORE = Path(__file__).parent / 'reference' / 'separation_columns.npz'
SECONDS_PER_YEAR = 3.15576e7
FILES = {'dTdPs': 'adiabat_temp_grad'}


@pytest.fixture(scope='module')
def store(tmp_path_factory):
    """The stored columns, with ``eos_dir``: the cut P-S tables as files."""
    data = dict(np.load(STORE))
    folder = tmp_path_factory.mktemp('spider_eos')
    for phase in ('solid', 'melt'):
        for quantity in ('temperature', 'density', 'heat_capacity', 'dTdPs'):
            path = folder / f'{FILES.get(quantity, quantity)}_{phase}.dat'
            write_ps_table(path, data['P'], data[f'S_{phase}'], data[f'{quantity}_{phase}'])
    for boundary in ('solidus', 'liquidus'):
        rows = '\n'.join(
            f'{p:.17g} {s:.17g}' for p, s in zip(data['P'], data[boundary], strict=True)
        )
        (folder / f'{boundary}_P-S.dat').write_text(
            f'# 5 {len(data["P"])}\n#\n#\n#\n# 1 1\n{rows}\n'
        )
    np.savetxt(folder / 'pulse.dat', data['pulse_structure'], fmt='%.17g')
    np.savetxt(folder / 'slab.dat', data['slab_structure'], fmt='%.17g')
    data['eos_dir'] = folder
    return data


def _column(store, name, entropy, years, rheology, **mesh):
    """Solver of the stored column ``name`` with the cell entropies ``entropy`` [J/kg/K] for
    ``years`` [yr]: constant heat loss at the surface, core energy balance at the base,
    separation with the drag viscosity and the buoyancy of the mixture, no mixing flux."""
    from aragog.jax.eos import EntropyEOS_JAX
    from aragog.jax.phase import PhaseParams
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_cmb_closure_ledger import _jax_args

    gradient, loss, core_density, core_cp, t_eq = store[f'{name}_scalars']
    structure = store[f'{name}_structure']
    files = [str(store['eos_dir'] / f'{b}_P-S.dat') for b in ('solidus', 'liquidus')]
    solver = EntropySolver(
        Parameters(
            boundary_conditions=_BoundaryConditionsParameters(
                4, loss, 1, 0.0, 1.0, t_eq, core_cp
            ),
            energy=_EnergyParameters(True, True, True, False, False, False),
            mesh=_MeshParameters(
                structure[-1, 0],
                structure[0, 0],
                entropy.size + 1,
                'constant',
                core_density,
                eos_method=2,
                eos_file=str(store['eos_dir'] / f'{name}.dat'),
                **mesh,
            ),
            initial_condition=_InitialConditionParameters(3),
            phase_solid=_PhaseParameters(
                4000.0,
                1000.0,
                0.0,
                4.0,
                1e-5,
                1e22,
                rheology=SolidRheologyParams(enabled=rheology),
            ),
            phase_liquid=_PhaseParameters(3000.0, 1000.0, 1.0, 4.0, 1e-5, 1e2),
            phase_mixed=_PhaseMixedParameters(
                4e6, 0.4, 0.2, *files, 'mixed', 0.1, 1e-3, separation_viscosity='mixture'
            ),
            radionuclides=[],
            solver=_SolverParameters(0.0, years, rtol=1e-6),
        ),
        entropy_eos_copy(store['eos_dir']),
    )
    solver.initialize()
    solver.set_initial_dSdr_cmb(float(gradient))
    solver.set_initial_entropy(entropy)
    _, _, mesh_arrays, boundary, heating, _ = _jax_args(solver)
    phases = PhaseParams.from_parameters(solver.parameters)
    tables = EntropyEOS_JAX(store['eos_dir'])

    def factory(scales, core_bc):
        return build_jax_rhs_and_jacobian(
            tables, phases, mesh_arrays, boundary, heating, scales, core_bc_mode=core_bc
        )[:2]

    solver.set_jax_cvode_factory(factory, phase_params=phases)
    return solver


@pytest.mark.slow
@needs_cvode
@pytest.mark.timeout(900)
def test_a_clear_cell_over_a_mush_loses_only_the_surface_flux(store, validation_plot):
    """In a coupled step of 3200 yr with a nearly clear top cell over a mush, no heat enters the
    top cell from below: its entropy falls by the integral of F A / (rho V T), to 1e-3. With the
    flux at the face state the same cell gains entropy."""
    s = _column(store, 'pulse', store['pulse_S'], 3200.0, rheology=True)
    radii = s._r_basic_flat
    np.testing.assert_allclose(radii, store['pulse_radii'], rtol=0, atol=1e-2)
    s.solve()
    out = s._solution
    assert out.status == 0 and out.t[-1] == pytest.approx(3200.0)
    top = out.y[s._n_stag - 1]
    P = np.full(top.size, s._P_stag_flat[-1])
    eos = s.entropy_eos
    storage = eos.density(P, top) * eos.temperature(P, top) * s._volume_flat[-1]
    loss = store['pulse_scalars'][1] * 4.0 * np.pi * radii[-1] ** 2
    surface = -cumulative_trapezoid(loss / storage, out.t * SECONDS_PER_YEAR, initial=0.0)
    print('top cell', top[-1] - top[0], 'surface loss alone', surface[-1], 'J/kg/K')
    np.testing.assert_allclose(top - top[0], surface, rtol=0, atol=1e-3 * abs(surface[-1]))
    assert surface[-1] == pytest.approx(-70.8, abs=0.1)
    face_time, face_entropy = store['pulse_face_state']
    assert face_entropy[-1] - face_entropy[0] > 300.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.plot(out.t, surface, color='C0', lw=3.0, label='surface loss alone')
        ax.plot(out.t[::4], (top - top[0])[::4], 'o', color='C3', ms=3, label='top cell')
        label = 'top cell,\nflux at the face state'
        ax.plot(face_time, face_entropy - face_entropy[0], ':', color='C1', label=label)
        ax.set_xlabel('time [yr]')
        ax.set_ylabel('entropy change [J/kg/K]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'separation_heat_pulse')
