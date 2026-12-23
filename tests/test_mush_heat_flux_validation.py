"""Validation of the convective heat flux of a mush on PALEOS tables of an Earth-size mantle.

While melt and crystals stay in equilibrium, turbulent mixing carries F = -rho T kappa dS/dr, with
S the entropy of melt plus crystals: the latent heat is inside dS/dr. ``energy.mixing = true`` adds
the flux of Bower et al. (2018) Eq. 9, which counts the latent heat a second time. Each case holds
for the first law and fails with the second flux switched on.

Module under test: ``aragog.solver.entropy_state``. Physics context:
../docs/Explanations/heat_transport.md, ../docs/Validation/mush_heat_flux.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from aragog.solver.entropy_solver import SECS_PER_YEAR
from tests.conftest import (
    assert_legend_clear,
    entropy_eos_copy,
    opaque_legend,
    write_ps_table,
)
from tests.test_entropy_solver_core_module_smoke import _build

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

CUT = Path(__file__).parent / 'validation' / 'data' / 'paleos_mush_cut.npz'
S_START = 3500.0  # J/kg/K, inside the mush at every pressure of the column
KAPPA = 1.0e6  # m2/s, the prescribed eddy diffusivity
CELLS = (20, 40, 80)


def _flat(a) -> np.ndarray:
    """``a`` as a 1-D copy."""
    return np.array(a, dtype=float).ravel()


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Folder with the cut PALEOS tables in the text layout that ``EntropyEOS`` reads."""
    folder = tmp_path_factory.mktemp('paleos_mush')
    with np.load(CUT) as d:
        for name in d.files:
            path, phase = folder / f'{name}.dat', name.rsplit('_', 1)[-1]
            if name.endswith('P-S'):
                head = f'5 {d[name].shape[1]}\n\n\n\n1 1'
                np.savetxt(path, d[name].T, header=head, fmt='%.17g')
            elif d[name].ndim == 2:
                write_ps_table(path, d[f'P_{phase}'], d[f'S_{phase}'], d[name])
    return folder


def _checked(fig):
    """``fig`` after a check that its axis labels stay inside it and off each other, and that its
    legend covers nothing."""
    fig.tight_layout()
    assert_legend_clear(fig)
    boxes = [a.label.get_window_extent() for ax in fig.axes for a in (ax.xaxis, ax.yaxis)]
    for k, box in enumerate(boxes):
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
        assert not any(box.overlaps(other) for other in boxes[:k])
    return fig


def _column(tables, mixing, cells, kappa=None):
    """Solver of a mantle from 5 to 142 GPa without conduction and separation, closed at both ends.

    The rheological transition is at a melt fraction of 0.02, so the mush flows as a liquid.
    ``kappa`` [m2/s] replaces the mixing-length eddy diffusivity on every face."""
    s = _build('quasi_steady', entropy_eos_copy(tables), n_nodes=cells + 1)
    p = s.parameters
    p.mesh.surface_pressure, p.mesh.outer_radius = 5.0e9, 6.233e6
    ends = p.boundary_conditions
    ends.outer_boundary_condition, ends.outer_boundary_value = 4, 0.0
    ends.inner_boundary_condition, ends.inner_boundary_value = 2, 0.0
    p.energy.conduction, p.energy.mixing, p.energy.kappah_floor = False, mixing, 0.0
    if kappa is not None:
        p.energy.eddy_diffusivity_thermal = p.energy.eddy_diffusivity_chemical = -kappa
    p.phase_mixed.rheological_transition_melt_fraction = 0.02
    p.phase_mixed.rheological_transition_width = 0.01
    s.initialize()
    return s


def _flux(s, entropy) -> np.ndarray:
    """Heat flux [W/m2] at every face, positive upward, for the cell entropies [J/kg/K]."""
    s.dSdt(0.0, entropy)
    return _flat(s.state._heat_flux)


def _radii(s) -> tuple[np.ndarray, np.ndarray]:
    """Radii of the cell centres and of the faces [m]."""
    mesh = s.state._evaluator.mesh
    return _flat(mesh.staggered.radii), _flat(mesh.basic.radii)


def _melting_interval(s, pressure) -> tuple[np.ndarray, np.ndarray]:
    """Entropy of the solidus and entropy of melting [J/kg/K] at ``pressure`` [Pa]."""
    eos = s.state.phase_staggered._eos
    solidus = _flat(eos.solidus_entropy(pressure))
    return solidus, _flat(eos.liquidus_entropy(pressure)) - solidus


def _jacobian(rate, y) -> np.ndarray:
    """Jacobian of ``rate`` at ``y`` from central differences of 1e-3 J/kg/K."""
    steps = 1.0e-3 * np.eye(y.size)
    return np.array([(rate(y + e) - rate(y - e)) / 2.0e-3 for e in steps]).T


def _heat_change(s, start, change) -> tuple[np.ndarray, np.ndarray]:
    """Mass of each cell [kg] at the entropies ``start``, and the heat [J] that it takes up when
    its entropy moves by ``change`` [J/kg/K] at its pressure: the integral of m T dS."""
    phase = s.state.phase_staggered
    _flux(s, start)
    mass = _flat(phase.density()) * _flat(s.state._evaluator.mesh.basic.volume)
    x, w = np.polynomial.legendre.leggauss(20)
    path = []
    for q in x:
        _flux(s, start + (q + 1) / 2 * change)
        path.append(_flat(phase.temperature()))
    return mass, mass * (w / 2 @ np.array(path)) * change


def _relax(s) -> dict:
    """10 kyr of a closed column whose cells keep their mass and pressure, m T dS/dt = net heat.

    Then dh = T dS, the enthalpy is constant and the total entropy cannot fall."""
    area, r = _flat(s.state._evaluator.mesh.basic.area), _radii(s)[0]
    phase = s.state.phase_staggered
    start = S_START - 1.0e-6 * (r - r.mean())
    mass = _heat_change(s, start, 0.0 * start)[0]

    def rate(y):
        heat = -np.diff(_flux(s, y) * area)
        return heat / (mass * _flat(phase.temperature())) * SECS_PER_YEAR

    t = np.r_[0.0, np.logspace(-8, 4, 97)]
    sol = solve_ivp(
        lambda _, y: rate(y), (0, t[-1]), start, method='Radau', rtol=1e-8, atol=1e-7, t_eval=t
    )
    assert sol.status == 0
    change = sol.y[:, -1] - start
    return {
        'pressure': _flat(phase.pressure),
        'time': t,
        'spread': np.ptp(sol.y, axis=0),
        'change': change,
        'entropy': mass @ (sol.y - start[:, None]) / mass.sum(),
        'enthalpy': _heat_change(s, start, change)[1].sum() / mass.sum(),
        'rate': rate,
        'mean': np.full(start.size, np.average(start, weights=mass)),
    }


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('cells', CELLS)
def test_a_closed_mush_relaxes_to_uniform_entropy(tables, cells, request):
    """Second law: stirring a closed mush column at 1e6 m2/s for 10 kyr makes its entropy uniform
    to 1e-3 J/kg/K; the total entropy never falls by more than 1e-6 J/kg/K in an output step, the
    enthalpy stays to 1e-2 J/kg, and the spread decays at the rate of the slowest decay mode to 1 %.
    With the mixing flux on, the same column unmixes by more than 100 J/kg/K and loses more than
    1 J/kg/K of entropy, which the second law forbids."""
    one = _relax(_column(tables, False, cells, KAPPA))
    assert one['spread'][-1] < 1.0e-3
    assert np.diff(one['entropy']).min() > -1.0e-6 and one['entropy'][-1] > 0.1
    assert abs(one['enthalpy']) < 1.0e-2
    decay = -np.sort(np.linalg.eigvals(_jacobian(one['rate'], one['mean'])).real)[-2]
    fit = (one['spread'] > 1.0e-4) & (one['spread'] < 1.0) & (one['time'] > 0)
    slope = np.polyfit(one['time'][fit], np.log(one['spread'][fit]), 1)[0]
    assert -slope == pytest.approx(decay, rel=0.01)

    two = _relax(_column(tables, True, cells, KAPPA))
    assert two['spread'][-1] > 100.0 and two['entropy'][-1] < -1.0
    assert abs(two['enthalpy']) < 1.0e-2

    def figure():
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 4.1))
        for run, style, label in zip(
            (one, two), ('-', '--'), ('convection', 'with mixing flux')
        ):
            left.plot(run['change'], run['pressure'] / 1e9, style, label=label)
            right.semilogx(run['time'][1:], run['entropy'][1:], style, label=label)
        left.invert_yaxis()
        left.set_xlabel(r'cell $\Delta S$ [J kg$^{-1}$ K$^{-1}$]')
        left.set_ylabel('pressure [GPa]')
        right.set_xlabel('time [yr]')
        right.set_ylabel(r'column $\Delta S$ [J kg$^{-1}$ K$^{-1}$]')
        opaque_legend(right, loc='lower left')
        return _checked(fig)

    if cells == 40:
        request.getfixturevalue('validation_plot')(figure, 'mush_closed_column')


def _march(s, y, target, first) -> None:
    """Fill the cell entropies ``y`` [J/kg/K] outward from cell ``first`` so that every inner face
    carries its ``target`` flux [W/m2].

    The flux of a face depends on its 2 cells only and is 0 for equal entropies, so each step has
    the entropy difference across one face as its only unknown."""
    step = 1.0
    pairs = [(k, k + 1) for k in range(first, y.size - 1)]
    pairs += [(k, k - 1) for k in range(first, 0, -1)]
    for known, new in pairs:

        def excess(x):
            y[new] = y[known] + (known - new) * x
            return _flux(s, y)[max(known, new)] - target[max(known, new)]

        while excess(step) < 0.0:
            step *= 2.0
        while excess(step) >= 0.0:
            step /= 2.0
        step = brentq(excess, step, 2.0 * step, xtol=1.0e-12 * step, rtol=1.0e-12)
        excess(step)
    np.testing.assert_allclose(_flux(s, y)[1:-1], target[1:-1], rtol=1.0e-6)


def _steady_state(s, top_flux) -> dict:
    """The state that carries ``top_flux`` [W/m2] upward, with the heat content of a uniform start;
    the heat content sets the entropy of the middle cell."""
    r, faces = _radii(s)
    target = top_flux * (faces[-1] / faces) ** 2
    start = np.full(r.size, S_START)
    y, middle = start.copy(), r.size // 2
    for _ in range(5):
        _march(s, y, target, middle)
        mass, heat = _heat_change(s, start, y - start)
        off = heat.sum() / (mass @ _flat(s.state.phase_staggered.temperature()))
        if abs(off) < 0.1:
            break
        y[middle] -= off
    assert abs(off) < 0.1
    _flux(s, y)
    return {
        'pressure': _flat(s.state.phase_basic.pressure)[1:-1],
        'flux': target[1:-1],
        'gradient': _flat(s.state._dSdr)[1:-1],
    }


def _law_gradients(s, flux) -> tuple[np.ndarray, np.ndarray]:
    """Entropy gradients [J/kg/K/m] that carry ``flux`` [W/m2] by convection alone.

    F = rho T l^2 (g a / 16)^(1/2) x^(3/2) with x = -dS/dr and l the mixing length. Zhang & Rogers
    (2022, Eqs. B21 and B30 of arXiv:2208.06523) take a = rho (1/rho_liq - 1/rho_sol) / dS_melt.
    Aragog takes a = alpha T / c_p, and its onset law turns x^(3/2) into x^2 / (x + w)^(1/2)."""
    inner, basic = slice(1, -1), s.state.phase_basic
    pressure, rho, temp = (
        _flat(q)[inner] for q in (basic.pressure, basic.density(), basic.temperature())
    )
    liquid, solid = (
        _flat(basic._eos._lookup_at_phase_boundary('density', pressure, q))
        for q in ('melt', 'solid')
    )
    printed = rho * (1.0 / liquid - 1.0 / solid) / _melting_interval(s, pressure)[1]
    own = _flat(basic.thermal_expansivity())[inner] * temp / _flat(basic.heat_capacity())[inner]
    gravity = _flat(basic.gravitational_acceleration())[inner]
    scale = rho * temp * _flat(s.state._mixing_length)[inner] ** 2 * np.sqrt(gravity / 16.0)
    width = s.state._mlt_switch_width
    roots = [
        brentq(lambda x: c * x**2 / np.sqrt(x + width) - f, 0.0, 1.0e-2, xtol=1e-18, rtol=1e-13)
        for c, f in zip(scale * np.sqrt(own), flux)
    ]
    return -((flux / (scale * np.sqrt(printed))) ** (2.0 / 3.0)), -np.array(roots)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('cells', CELLS)
def test_the_gradient_of_a_heated_mush_is_that_of_convection_alone(tables, cells, request):
    """A mush column with an imposed heat flow of 1e4 and 1e6 W/m2 has, on every inner face, the
    entropy gradient of the convective law with the coefficients of Aragog to 1e-6, and at 1e6 W/m2
    that of Zhang & Rogers (2022) with the phase densities to 15 %. With the mixing flux on at
    1e6 W/m2, every face misses the first form by more than 1 % and the median face carries more
    than 5 times the gradient of the second."""
    one = _column(tables, False, cells)
    for top_flux in (1.0e4, 1.0e6):
        state = _steady_state(one, top_flux)
        printed, own = _law_gradients(one, state['flux'])
        np.testing.assert_allclose(state['gradient'], own, rtol=1.0e-6)
    np.testing.assert_allclose(state['gradient'], printed, rtol=0.15)

    two = _column(tables, True, cells)
    both = _steady_state(two, 1.0e6)
    other, with_own = _law_gradients(two, both['flux'])
    assert np.median(both['gradient'] / other) > 5.0
    assert np.abs(both['gradient'] / with_own - 1.0).min() > 0.01

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.6, 3.9))
        ax.semilogx(
            -both['gradient'], both['pressure'] / 1e9, 's--', ms=3, label='with mixing flux'
        )
        ax.semilogx(-state['gradient'], state['pressure'] / 1e9, 'o', ms=5, label='convection')
        ax.semilogx(-printed, state['pressure'] / 1e9, '-', label='Zhang & Rogers (2022)')
        ax.invert_yaxis()
        ax.set_xlabel(r'$-\partial S/\partial r$ [J kg$^{-1}$ K$^{-1}$ m$^{-1}$]')
        ax.set_ylabel('pressure [GPa]')
        opaque_legend(ax, loc='upper left', bbox_to_anchor=(1.01, 1.0))
        return _checked(fig)

    if cells == 40:
        request.getfixturevalue('validation_plot')(figure, 'mush_imposed_flux')


def _parcel_flux(s, slope, distance) -> np.ndarray:
    """Heat flux [W/m2] at the inner faces of 2 parcels that swap places over ``distance`` [m].

    Each parcel keeps its entropy and arrives at the pressure of the face, where its enthalpy
    differs by the integral of T dS at that pressure; ``slope`` is dS/dr [J/kg/K/m]."""
    r, faces = _radii(s)
    basic = s.state.phase_basic
    p, entropy = _flat(basic.pressure), S_START + slope * (faces - r.mean())
    x, w = np.polynomial.legendre.leggauss(8)
    path = [
        _flat(basic._eos.temperature(p, entropy - (q + 1) / 2 * slope * distance)) for q in x
    ]
    enthalpy = -slope * distance * (w / 2 @ path)
    return (_flat(basic.density()) * KAPPA * enthalpy / distance)[1:-1]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_mush_flux_is_the_enthalpy_that_two_parcels_carry(tables, validation_plot):
    """At a prescribed diffusivity the flux of the code is the enthalpy that 2 parcels in
    melt-solid equilibrium carry over 12.5 km, to 1 %, for dS/dr of -1e-4, -1e-5 and 1e-5
    J/kg/K/m. On an isentrope the parcels carry nothing and the flux is below 1e-6 of the size
    rho kappa T |A| of the latent heat terms, with A the change of S along r at a constant melt
    fraction. With the mixing flux on, the isentrope carries a downward flux above half that size."""
    distances = np.array([2.0e5, 1.0e5, 5.0e4, 2.5e4, 1.25e4])
    errors, still = {}, {}
    for mixing in (False, True):
        for cells in CELLS:
            s = _column(tables, mixing, cells, KAPPA)
            r, faces = _radii(s)
            for slope in (-1.0e-4, -1.0e-5, 1.0e-5):
                flux = _flux(s, S_START + slope * (r - r.mean()))[1:-1]
                miss = [np.abs(flux / _parcel_flux(s, slope, d) - 1.0).max() for d in distances]
                errors[mixing, cells, slope] = np.array(miss)
            flux = _flux(s, np.full(r.size, S_START))
            p = _flat(s.state.phase_basic.pressure)
            solidus, melting = _melting_interval(s, p)
            phi = (S_START - solidus) / melting
            along = np.gradient(solidus, faces) + phi * np.gradient(melting, faces)
            density, temp = (
                _flat(f())
                for f in (s.state.phase_basic.density, s.state.phase_basic.temperature)
            )
            still[mixing, cells] = (
                p[1:-1],
                (flux / (density * KAPPA * temp * np.abs(along)))[1:-1],
            )
    for cells in CELLS:
        for slope in (-1.0e-4, -1.0e-5, 1.0e-5):
            assert errors[False, cells, slope][-1] < 0.01
        assert np.abs(still[False, cells][1]).max() < 1.0e-6
        assert still[True, cells][1].max() < -0.5

    def figure():
        import matplotlib.pyplot as plt

        fig, (left, right) = plt.subplots(1, 2, figsize=(8.6, 4.1))
        for mixing, style, label in (
            (False, 'o-', 'convection'),
            (True, 's--', 'with mixing flux'),
        ):
            pressure, flux = still[mixing, 40]
            left.plot(flux, pressure / 1e9, style[1:], label=label)
            right.loglog(distances / 1e3, errors[mixing, 40, -1.0e-5], style, ms=4, label=label)
        left.invert_yaxis()
        left.set_xlabel(r'flux / $\rho\,\kappa\,T\,|A|$')
        left.set_ylabel('pressure [GPa]')
        right.set_xticks([12.5, 50, 200], ['12.5', '50', '200'])
        right.minorticks_off()
        right.set_xlabel('parcel distance [km]')
        right.set_ylabel('relative miss of the flux')
        opaque_legend(right, loc='center left')
        return _checked(fig)

    validation_plot(figure, 'mush_two_parcels')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_small_change_of_a_convecting_mush_does_not_grow(tables, validation_plot):
    """A flux that rises with -dS/dr diffuses entropy, so no small change of a convecting mush
    column (dS/dr = -1e-6 J/kg/K/m, mixing-length diffusivity) grows faster than 1 per year. The
    mixing flux turns the sign: growth above 1e5 per year, 3 to 5 times faster for half the cell
    size, the law of a negative diffusivity."""
    growth = {}
    for mixing in (False, True):
        for cells in CELLS:
            s = _column(tables, mixing, cells)
            r = _radii(s)[0]
            start = S_START - 1.0e-6 * (r - r.mean())
            matrix = _jacobian(lambda y: _flat(s.dSdt(0.0, y)), start)
            growth[mixing, cells] = np.linalg.eigvals(matrix).real.max()
    one, two = (np.array([growth[m, n] for n in CELLS]) for m in (False, True))
    assert np.all(one < 1.0)
    assert np.all(two > 1.0e5)
    assert np.all((two[1:] / two[:-1] > 3.0) & (two[1:] / two[:-1] < 5.0))

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.loglog(CELLS, one, 'o-', label='convection')
        ax.loglog(CELLS, two, 's--', label='with mixing flux')
        ax.loglog(CELLS, two[0] / 30 * (np.array(CELLS) / 20.0) ** 2, ':', label='slope 2')
        ax.set_xticks(CELLS, [str(n) for n in CELLS])
        ax.minorticks_off()
        ax.set_xlabel('number of cells')
        ax.set_ylabel('fastest growth rate [1/yr]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        return _checked(fig)

    validation_plot(figure, 'mush_growth_rate')


@pytest.mark.physics_invariant
def test_the_mixing_flux_does_not_reach_a_column_of_one_phase(tables):
    """A column of melt or of solid, 0.05 of the melting interval or more from the phase boundary,
    has the same right-hand side byte for byte with the mixing flux on and off. Melt 0.005 to
    0.015 above the liquidus does not: the smoothed melt fraction still varies there."""
    sides = {}
    for mixing in (False, True):
        s = _column(tables, mixing, 20, KAPPA)
        p = _flat(s.state.phase_staggered.pressure)
        solidus, melting = _melting_interval(s, p)
        x = np.linspace(0.0, 1.0, p.size)
        for name, position in {
            'melt': 1.05 + 0.1 * x,
            'solid': -0.05 - 0.1 * x,
            'edge': 1.005 + 0.01 * x,
        }.items():
            sides[name, mixing] = _flat(s.dSdt(0.0, solidus + position * melting))
            assert np.abs(sides[name, mixing]).max() > 0.0
    for name in ('melt', 'solid'):
        assert sides[name, False].tobytes() == sides[name, True].tobytes()
    assert np.abs(sides['edge', True] / sides['edge', False] - 1.0).max() > 0.01
