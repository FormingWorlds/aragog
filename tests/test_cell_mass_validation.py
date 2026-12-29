"""Validation of the cell mass: mass closure, cooling time, heat balance and radiogenic power.

The structures are mantle profiles of coupled PROTEUS runs of GJ 9827 d with 4 % water in its
melt (``wet``) and of a dry Earth-mass planet (``dry``), on the entropy tables of the wet run
(``tests/validation/data/mantle_structures_provenance.json``). Every reference is computed here
from the profile, the Stefan-Boltzmann law or the decay law, not by the solver.
"""

from __future__ import annotations

import tomllib
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.constants import Julian_year, Stefan_Boltzmann
from scipy.interpolate import PchipInterpolator

from tests.conftest import assert_figure_legend_below, write_ps_table
from tests.test_entropy_solver_bc_dispatch_smoke import _build

pytest.importorskip('jax')
pytest.importorskip('sundials4py')

from tests.test_subgrid_lid_jax_rhs import _factory_rhs  # noqa: E402

pytestmark = [
    pytest.mark.reference_pinned,
    pytest.mark.smoke,
    pytest.mark.timeout(600),
]

DATA = Path(__file__).parent / 'validation' / 'data' / 'mantle_structures.npz'
TABLES = ('temperature', 'density', 'heat_capacity', 'thermal_exp', 'adiabat_temp_grad')
T_SKY = 255.0  # [K]
# state: call length [yr], emissivity of the grey surface, nodes, label
CALLS = {
    'wet0': (300.0, 1.0e-2, 40, 'wet, molten'),
    'wet1': (500.0, 1.0e-2, 30, 'wet, 80 % melt'),
    'dry0': (300.0, 1.0e-2, 40, 'dry, molten'),
}


def _write_boundary(path, P, S):
    rows = '\n'.join(f'{p:.17g} {s:.17g}' for p, s in zip(P, S))
    path.write_text(f'# 5 {len(P)}\n#\n#\n#\n# 1 1\n{rows}\n')


@pytest.fixture(scope='module')
def stored():
    return dict(np.load(DATA))


@pytest.fixture(scope='module')
def eos(stored, tmp_path_factory):
    """Folder of the PALEOS entropy tables of the wet run."""
    folder = tmp_path_factory.mktemp('paleos')
    for phase in ('solid', 'melt'):
        for name in TABLES:
            values = stored[f'{name}_{phase}'].astype(float)
            write_ps_table(
                folder / f'{name}_{phase}.dat', stored['P'], stored[f'S_{phase}'], values
            )
    for name in ('solidus', 'liquidus'):
        _write_boundary(folder / f'{name}_P-S.dat', stored['P'], stored[name])
    return folder


def _solver(
    eos, path, columns, nodes, years, emissivity, sky=T_SKY, conductivity=None, isotopes=()
):
    """A solver on the structure ``columns`` and the tables in the folder ``eos``, with a grey
    surface and no heat from the core, on the JAX right-hand side that PROTEUS uses.

    ``conductivity`` [W/m/K] replaces convection, for a column of one temperature;
    ``isotopes`` heat the mantle.
    """
    from aragog.eos.entropy import EntropyEOS
    from aragog.solver.entropy_solver import EntropySolver

    np.savetxt(path, columns, fmt='%.17e')
    p = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2, n_nodes=nodes, end_time=years)
    r = columns[:, 0]
    p = replace(
        p,
        mesh=replace(
            p.mesh,
            eos_method=2,
            eos_file=str(path),
            mass_coordinates=True,
            inner_radius=r[0],
            outer_radius=r[-1],
        ),
        solver=replace(p.solver, atol=1.0e-8, rtol=1.0e-8),
        energy=replace(
            p.energy,
            solver_method='cvode',
            use_jax_jacobian=True,
            radionuclides=bool(isotopes),
        ),
        radionuclides=list(isotopes),
    )
    if conductivity is not None:
        p.energy.convection = False
        p.phase_liquid.thermal_conductivity = conductivity
    p.boundary_conditions.emissivity = emissivity
    p.boundary_conditions.equilibrium_temperature = sky
    p.boundary_conditions.normalize()
    s = EntropySolver(p, entropy_eos=EntropyEOS(eos))
    s.initialize()
    s.set_jax_cvode_factory(lambda *_: _factory_rhs(s, None, eos_dir=eos)[:2])
    return s


def _solve(s):
    """Solve on the JAX path and return the output."""
    s.solve()
    result = s.get_state()
    assert result.status == 0 and s._cvode_step_powers_batch is not None
    return result


def profile_masses(columns, faces, weight=None):
    """Mass [kg] of the cells between ``faces`` [m]: the integral of ``4 pi r^2 rho`` with a
    cubic density between the rows, exact by 3 Gauss-Legendre points between rows and faces."""
    rho = columns[:, 2] if weight is None else columns[:, 2] * weight
    density = PchipInterpolator(columns[:, 0], rho)
    x, w = np.polynomial.legendre.leggauss(3)
    edges = np.union1d(columns[:, 0], faces)
    half = 0.5 * np.diff(edges)
    r = 0.5 * (edges[1:] + edges[:-1])[:, None] + half[:, None] * x
    inside = np.append(0.0, np.cumsum(4.0 * np.pi * half * np.sum(w * r**2 * density(r), 1)))
    return np.diff(inside[np.searchsorted(edges, faces)])


@pytest.fixture(scope='module')
def calls(stored, eos, tmp_path_factory):
    """One cooling call per state from the entropy that the mantle had there, with the snapshots
    of time [s], entropy, temperature, table density and surface flux [W/m^2]."""
    folder, out = tmp_path_factory.mktemp('structures'), {}
    for name, (years, emissivity, nodes, label) in CALLS.items():
        columns = stored[f'{name}_structure']
        s = _solver(eos, folder / f'{name}.dat', columns, nodes, years, emissivity)
        cells = stored[f'{name}_cells'][np.argsort(stored[f'{name}_cells'][:, 0])]
        s.set_initial_entropy(np.interp(s._P_stag_flat, cells[:, 0], cells[:, 1]))
        result = _solve(s)
        S, t = s.entropy_staggered, s._solution.t * Julian_year
        T, rho, T_top = [], [], []
        for column in S.T:
            s.state.update(column, 0.0)
            T.append(np.ravel(s.state.phase_staggered.temperature()).copy())
            rho.append(np.ravel(s.state.phase_staggered.density()).copy())
            T_top.append(float(np.ravel(s.state.top_temperature)[0]))
        flux = emissivity * Stefan_Boltzmann * (np.array(T_top) ** 4 - T_SKY**4)
        faces = np.asarray(s._r_basic_flat)
        out[name] = SimpleNamespace(
            label=label,
            result=result,
            t=t,
            S=S,
            T=np.array(T).T,
            power=flux * 4.0 * np.pi * faces[-1] ** 2,
            mass=profile_masses(columns, faces),
            table=np.array(rho).T * result.vol[:, None],
            P=np.asarray(s._P_stag_flat),
            # every snapshot, every 4th and every 16th, always with the last one
            samples=[np.union1d(np.arange(0, t.size, n), t.size - 1) for n in (1, 4, 16)],
        )
    return out


def _heat_error(c, mass, k):
    """Heat ``sum(m T dS)`` that left the cells over the heat through the surface, minus 1, from
    the snapshots ``k``; ``mass`` [kg] is one column or one per snapshot."""
    mass = np.broadcast_to(mass.reshape(mass.shape[0], -1), c.S.shape)[:, k]
    mean = lambda q: 0.5 * (q[:, 1:] + q[:, :-1])  # noqa: E731
    heat = -np.sum(mean(mass) * mean(c.T[:, k]) * np.diff(c.S[:, k], axis=1))
    return heat / np.trapezoid(c.power[k], c.t[k]) - 1.0


@pytest.mark.physics_invariant
def test_the_cell_masses_close_on_the_mantle_mass_of_the_structure(calls, validation_plot):
    """After the entropy has changed for a call, each cell still holds the mass of the structure
    to 0.2 % and the mantle to 0.1 %. In the wet mantle the table density misses by over 3 %."""
    for name, c in calls.items():
        assert np.max(np.abs(c.S[:, -1] - c.S[:, 0])) > 5.0  # [J/kg/K]
        np.testing.assert_allclose(c.result.mass_stag, c.mass, rtol=2.0e-3)
        assert np.sum(c.result.mass_stag) == pytest.approx(c.mass.sum(), rel=1.0e-3)
        for k in (0, -1):
            miss = np.sum(c.table[:, k]) / c.mass.sum() - 1.0
            assert miss > 0.03 if name.startswith('wet') else abs(miss) < 0.015
    assert_figure_legend_below(_mass_figure(calls))
    validation_plot(lambda: _mass_figure(calls), 'cell_mass_closure')


def _mass_figure(calls):
    """Cell mass over the profile integral against pressure, wet and dry, start and end."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 3.8), sharey=True)
    for ax, c in zip(axes, calls.values()):
        P = c.P / 1.0e9
        for k, style, when in ((0, '-', 'start'), (-1, '--', 'end')):
            ax.plot(P, c.table[:, k] / c.mass, style, color='C1', label=f'table, {when}')
        ax.plot(
            P[::4], (c.result.mass_stag / c.mass)[::4], 'o', color='C0', ms=4, label='solver'
        )
        ax.set(xlabel='pressure [GPa]', title=c.label)
        ax.locator_params(nbins=3)
    axes[0].set_ylabel('cell mass / structure mass')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0.0, 0.1, 1.0, 1.0))
    return fig


@pytest.mark.physics_invariant
@pytest.mark.parametrize('name', CALLS)
def test_the_heat_of_the_cells_is_the_heat_through_the_surface(calls, name):
    """``sum(m T dS)`` over the snapshots equals the radiated heat to 0.5 % with the masses of the
    structure, and converges with the number of snapshots. With the table density the wet
    mantle misses by over 2 %."""
    c = calls[name]
    errors = [abs(_heat_error(c, c.mass, k)) for k in c.samples]
    assert max(errors) < 5.0e-3
    assert errors[0] < 5.0e-4
    # more snapshots never make the sum worse; 1e-6 is above the spread between machines
    assert np.all(np.diff(errors) > -1.0e-6) and errors[2] > 1.1 * errors[0]
    if name.startswith('wet'):
        assert _heat_error(c, c.table, c.samples[0]) > 0.02


def test_the_plot_of_the_heat_balance(calls, validation_plot):
    """The plot shows both sums of every call against the number of snapshots."""
    assert_figure_legend_below(_heat_figure(calls))
    validation_plot(lambda: _heat_figure(calls), 'cell_mass_heat_balance')


def _heat_figure(calls):
    """Heat of the cells over the heat through the surface against the number of snapshots."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for c, marker in zip(calls.values(), 'osD'):
        n = [k.size for k in c.samples]
        for mass, colour in ((c.mass, 'C0'), (c.table, 'C1')):
            ax.plot(
                n,
                # 4 decimals: the ratio differs by up to 2.5e-7 between macOS and Linux
                np.round([1.0 + _heat_error(c, mass, k) for k in c.samples], 4),
                marker=marker,
                color=colour,
                ms=5,
            )
    text = plt.rcParams['axes.labelcolor']
    for edge in (0.995, 1.005):
        ax.axhline(edge, color=text, ls=':')
    ax.set(xscale='log', xlabel='snapshots', ylabel='heat of the cells / surface heat')
    ax.set_xticks([5, 20, 70], ['5', '20', '70'])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    handles = [
        Line2D([], [], color='C0', label='structure density'),
        Line2D([], [], color='C1', label='table density'),
        Line2D([], [], color=text, ls=':', label='tolerance'),
    ]
    for c, marker in zip(calls.values(), 'osD'):
        handles.append(Line2D([], [], color=text, marker=marker, ls='none', label=c.label))
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.2, 1.0, 1.0))
    return fig


# A column of one temperature under a black surface and a black sky.
C_P, T_START, S_START = 1200.0, 3000.0, 3000.0  # [J/kg/K], [K], [J/kg/K]
RHO_TABLE, RHO_STRUCTURE = 4500.0, 4320.0  # [kg/m^3], 4 % apart
R_CMB, R_SURF = 3.480e6, 6.371e6  # [m]


def cooling_time(T, density):
    """Time [yr] at which ``M c dT/dt = -4 pi R^2 sigma T^4`` reaches ``T`` [K] from T_START."""
    mass = density * 4.0 / 3.0 * np.pi * (R_SURF**3 - R_CMB**3)
    area = 4.0 * np.pi * R_SURF**2
    return mass * C_P * (T**-3 - T_START**-3) / (3.0 * area * Stefan_Boltzmann) / Julian_year


@pytest.fixture(scope='module')
def cooling(tmp_path_factory):
    """Time [yr] and surface temperature [K] of the column, and its largest temperature range."""
    folder = tmp_path_factory.mktemp('one_temperature')
    P, S = np.linspace(1.0e5, 2.0e11, 5), np.linspace(100.0, 3600.0, 701)
    columns = {
        'temperature': T_START * np.exp((S - S_START) / C_P),
        'density': np.full(S.size, RHO_TABLE),
        'heat_capacity': np.full(S.size, C_P),
        'thermal_exp': np.zeros(S.size),
        'adiabat_temp_grad': np.zeros(S.size),
    }
    for phase in ('solid', 'melt'):
        for name, values in columns.items():
            write_ps_table(folder / f'{name}_{phase}.dat', P, S, np.tile(values, (P.size, 1)))
    _write_boundary(folder / 'solidus_P-S.dat', P, np.full(P.size, 200.0))
    _write_boundary(folder / 'liquidus_P-S.dat', P, np.full(P.size, 300.0))
    r = np.linspace(R_CMB, R_SURF, 200)
    pressure = 1.0e5 + RHO_STRUCTURE * 10.0 * (R_SURF - r)
    structure = np.column_stack(np.broadcast_arrays(r, pressure, RHO_STRUCTURE, 10.0, T_START))
    s = _solver(
        folder,
        folder / 's.dat',
        structure,
        20,
        450.0,
        1.0,
        0.0,
        conductivity=5.0e13,
    )
    s.set_initial_entropy(S_START)
    _solve(s)
    T = T_START * np.exp((s.entropy_staggered - S_START) / C_P)
    return s._solution.t, T[-1], np.ptp(T, axis=0).max()


@pytest.mark.physics_invariant
def test_a_column_of_one_temperature_cools_at_the_analytic_rate(cooling, validation_plot):
    """The time to each temperature follows the radiation law to 0.5 % with the mass of the
    structure; the mass of the table density, 4.2 % larger, lies outside this."""
    t, T, spread = cooling
    assert spread < 0.5  # [K]
    late = t > 0.05 * t[-1]
    assert late.sum() > 20 and T[-1] < 0.55 * T_START
    np.testing.assert_allclose(t[late], cooling_time(T[late], RHO_STRUCTURE), rtol=5.0e-3)
    assert np.all(np.abs(t[late] / cooling_time(T[late], RHO_TABLE) - 1.0) > 0.03)
    assert_figure_legend_below(_cooling_figure(cooling))
    validation_plot(lambda: _cooling_figure(cooling), 'cell_mass_cooling_law')


def _cooling_figure(cooling):
    """Temperature against time, and the time over the analytic time."""
    import matplotlib.pyplot as plt

    t, T, _ = cooling
    fig, (ax, low) = plt.subplots(2, 1, figsize=(5.6, 5.0), sharex=True, height_ratios=(2, 1))
    fine = np.linspace(T_START, 1500.0, 300)
    ax.plot(
        cooling_time(fine, RHO_STRUCTURE), fine, color='C0', label='analytic, structure mass'
    )
    ax.plot(cooling_time(fine, RHO_TABLE), fine, '--', color='C1', label='analytic, table mass')
    ax.plot(t[::4], T[::4], 'o', color='C0', ms=4, mfc='none', label='solver')
    ax.set_ylabel('temperature [K]')
    late = t > 0.05 * t[-1]
    exact = cooling_time(T[late], RHO_STRUCTURE)
    low.plot(t[late][::3], (t[late] / exact)[::3], 'o', color='C0', ms=4, mfc='none')
    low.axhline(RHO_TABLE / RHO_STRUCTURE, color='C1', ls='--')
    low.set(xlabel='time [yr]', ylabel='time /\nanalytic time', ylim=(0.99, 1.05))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.12, 1.0, 1.0))
    return fig


def _isotopes():
    """The isotopes of the bundled configuration ``abe_solid.toml``."""
    from aragog.parser import _Radionuclide

    path = files('aragog').joinpath('cfg/abe_solid.toml')
    config = tomllib.loads(path.read_text())
    return [_Radionuclide(**v) for k, v in config.items() if k.startswith('radionuclide')]


@pytest.fixture(scope='module')
def radiogenic(stored, eos, tmp_path_factory):
    """Water mass fraction, and radiogenic power [W] with and without the silicate column, on the
    molten wet structure whose silicate stays while its water leaves."""
    folder = tmp_path_factory.mktemp('radiogenic')
    base = stored['wet0_structure']
    silicate = base[:, 2] * (1.0 - 0.0421)  # the melt of this state holds 4.21 % water
    out = []
    for i, water in enumerate((0.0421, 0.03, 0.02, 0.01, 0.0)):
        columns = np.column_stack([base, np.full(base.shape[0], 1.0 - water)])
        columns[:, 2] = silicate / (1.0 - water)
        powers = []
        for path, rows in (('with', columns), ('without', columns[:, :5])):
            s = _solver(
                eos, folder / f'{path}{i}.dat', rows, 30, 1.0, 1.0, isotopes=_isotopes()
            )
            s.set_initial_entropy(4774.0)
            powers.append(s._step_powers(0.0, s._S0)[2])
        out.append((water, *powers))
    mass = profile_masses(base, base[[0, -1], 0], weight=1.0 - 0.0421).item()
    heating = sum(q.get_heating(0.0) for q in s.evaluator.radionuclides)
    return np.array(out), mass * heating


@pytest.mark.physics_invariant
def test_the_radiogenic_power_stays_when_water_leaves(radiogenic, validation_plot):
    """The isotopes stay in the silicate, so the power is the silicate mass times the heating at
    any water content: constant to 1e-10 and equal to the profile integral to 0.1 %. A heating of
    the total mass falls with the water."""
    rows, expected = radiogenic
    np.testing.assert_allclose(rows[:, 1], rows[0, 1], rtol=1.0e-10)
    assert rows[0, 1] == pytest.approx(expected, rel=1.0e-3)
    assert rows[-1, 2] / rows[0, 2] == pytest.approx(1.0 - 0.0421, rel=1.0e-3)
    assert_figure_legend_below(_radiogenic_figure(radiogenic))
    validation_plot(lambda: _radiogenic_figure(radiogenic), 'cell_mass_radiogenic_power')


def _radiogenic_figure(radiogenic):
    """Radiogenic power against the water content of the mantle."""
    import matplotlib.pyplot as plt

    rows, expected = radiogenic
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    x = 100.0 * rows[:, 0]
    ax.axhline(expected / 1.0e12, color='C0', label='silicate mass times heating')
    ax.plot(x, rows[:, 1] / 1.0e12, 'o', color='C0', mfc='none', label='with the column')
    ax.plot(x, rows[:, 2] / 1.0e12, 's', color='C1', label='without the column')
    ax.set(xlabel='water in the mantle [mass %]', ylabel='radiogenic power [TW]')
    fig.legend(loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0.0, 0.15, 1.0, 1.0))
    return fig
