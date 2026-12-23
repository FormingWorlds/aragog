"""Validation of the separation flux in columns on the PALEOS P-S tables: a closed column that
settles, against its exact solution, and 2 stored interiors of coupled runs, one with a clear top
cell over a mush and one with a clear magma over a mush.

Module under test: ``aragog.separation`` through the CVODE solve of
``aragog.solver.entropy_solver``. Physics context: ../docs/Explanations/two_phase_flow.md,
../docs/Validation/separation_flux.md.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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
from aragog.separation import face_flux, peak_melt_fraction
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


PRESSURE, GRAVITY, DEPTH = 5e9, 10.0, 1e5  # settling column [Pa, m/s^2, m]
STARTS = (0.7, 0.9, 0.97)  # melt fractions of the settling columns before they settle


def _exact(law, start, density, end, fraction):
    """Melt fraction at the heights ``fraction * DEPTH`` after ``end`` seconds of settling from
    the uniform melt fraction ``start`` (Kynch 1952): in the wave from each wall the melt fraction
    ``x`` at the speed ``r / t`` minimises ``j(x) - density (r / t) x`` over the states between the
    wall and the start."""
    x = np.linspace(0.0, 1.0, 20001)
    j = np.asarray(law(x[:, None]))[:, 0]
    k = int(round(start * 20000))
    out = np.empty(fraction.size)
    for i, height in enumerate(fraction * DEPTH):
        bed = np.argmin(j[: k + 1] - density * height / end * x[: k + 1])
        clear = k + np.argmin(j[k:] - density * (height - DEPTH) / end * x[k:])
        assert bed == k or clear == k, 'the 2 waves have met'
        out[i] = x[bed] if bed < k else x[clear]
    return out


def _settle(params, tables, cells, face_state=False):
    """Melt fractions of closed columns of ``cells`` equal cells, one per start in ``STARTS``,
    after 0.3 of the time that the fastest wave needs to cross them; the end times [s], the
    densities [kg/m^3] and the 1-face law. ``face_state`` takes the flux at the mean melt fraction
    of the 2 cells, weighted by the cell below, instead of the extremum between them."""
    import jax
    import jax.numpy as jnp

    from aragog.jax.phase import evaluate_phase, phase_boundary_smoothing, separation_law

    def at(faces):
        ends = jnp.ones(faces + 2)
        mesh = SimpleNamespace(P_basic=PRESSURE * ends, gravity=GRAVITY * ends)
        return separation_law(tables, params, mesh)

    single, law = at(1), at(cells - 1)
    x = np.linspace(0.0, 1.0, 20001)
    P, starts = jnp.full(len(STARTS), PRESSURE), jnp.array(STARTS)
    entropy = (1.0 - starts) * tables.solidus_entropy(P) + starts * tables.liquidus_entropy(P)
    density = evaluate_phase(tables, params, P, entropy).density
    slope = np.abs(np.gradient(np.asarray(single(x[:, None]))[:, 0], x)).max()
    end, steps = 0.3 * DEPTH * density / slope, int(np.ceil(0.75 * cells))
    peak = peak_melt_fraction(law, cells - 1, xp=jnp)

    def step(x, _):
        a, b = jnp.clip(x[:-1], 0.0, 1.0), jnp.clip(x[1:], 0.0, 1.0)
        if face_state:
            middle = jnp.clip(0.5 * (x[:-1] + x[1:]), 0.0, 1.0)
            weight = phase_boundary_smoothing(a, params) / phase_boundary_smoothing(
                middle, params
            )
            flux = law(middle[None])[0] * weight
        else:
            flux = face_flux(law, a, b, peak, xp=jnp)
        return x - 0.3 * cells / (steps * slope) * jnp.diff(flux, prepend=0.0, append=0.0), None

    final = jax.jit(jax.vmap(lambda x: jax.lax.scan(step, x, None, length=steps)[0]))(
        starts[:, None] * jnp.ones(cells)
    )
    return np.asarray(final), np.asarray(end), np.asarray(density), single


@pytest.mark.smoke
@pytest.mark.timeout(120)
def test_a_settling_column_converges_to_its_exact_solution(store, validation_plot):
    """Crystals that sink in a closed column leave a clear layer on top and a bed below. From 80
    to 640 cells the mean error falls at order 0.5 or more, to less than 1e-3; the melt mass stays
    to 1e-12 and no cell leaves [0, 1]. The flux at the face state keeps an error above 1e-2."""
    from aragog.jax.eos import EntropyEOS_JAX
    from aragog.jax.phase import PhaseParams

    tables = EntropyEOS_JAX(store['eos_dir'])
    params = PhaseParams(
        phi_width=0.2,
        viscosity_solid=1e22,
        viscosity_liquid=1e2,
        matprop_smooth_width=0.01,
        grav_sep=True,
        separation_viscosity='mixture',
    )
    grids, fine = np.array([80, 160, 320, 640]), (np.arange(5120) + 0.5) / 5120
    columns = []
    for cells in grids:
        x, end, density, law = _settle(params, tables, cells)
        np.testing.assert_allclose(x.mean(axis=1), STARTS, rtol=1e-12)
        assert x.min() >= 0.0 and x.max() <= 1.0 + 1e-12
        columns.append(x)
    columns.append(_settle(params, tables, 640, face_state=True)[0])
    exact = np.array(
        [_exact(law, *case, fine) for case in zip(STARTS, density, end, strict=True)]
    )
    np.testing.assert_allclose(exact.mean(axis=1), STARTS, atol=1e-4)
    errors = np.array(
        [
            np.abs(x - exact.reshape(3, x.shape[1], -1).mean(axis=2)).mean(axis=1)
            for x in columns
        ]
    )
    print(errors)
    assert np.all(np.log2(errors[0] / errors[3]) / 3.0 >= 0.5)
    assert np.all(errors[3] < 1e-3)
    assert np.all(errors[4] > 1e-2)

    def column():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.plot(exact[1], fine * DEPTH / 1e3, color='C0', lw=3.0, label='exact')
        height = (np.arange(640) + 0.5) / 640 * DEPTH / 1e3
        ax.plot(columns[4][1], height, ':', color='C1', label='flux at the face state')
        ax.plot(columns[3][1], height, '--', color='C2', label='640 cells')
        height = (np.arange(80) + 0.5) / 80 * DEPTH / 1e3
        ax.plot(columns[0][1], height, 'o', color='C3', ms=3, label='80 cells')
        ax.set_xlabel('melt fraction')
        ax.set_ylabel('height [km]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    def order():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        for (start, error), mark in zip(zip(STARTS, errors.T, strict=True), 'os^', strict=True):
            (line,) = ax.loglog(grids, error[:4], f'{mark}-', label=f'start {start}')
            ax.loglog(
                640, error[4], mark, color=line.get_color(), mfc='none', label=f'{start}, face'
            )
        ax.axhline(1e-3, color=plt.rcParams['text.color'], lw=0.8, alpha=0.5)
        ax.set_xticks(grids, [str(n) for n in grids])
        ax.minorticks_off()
        ax.set_xlabel('number of cells')
        ax.set_ylabel('mean error of melt fraction', fontsize='small')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(column, 'separation_settling_column')
    validation_plot(order, 'separation_settling_order')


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
