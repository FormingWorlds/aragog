"""The lid of the mush base as a permanent layer of the top cell: validation of the crust that
grows past the top cell against a resolved mesh and against steady conduction.

The molten shell is ``permanent_lid_column`` of ``tests/reference/surface_lid_v2_column.py``.
Its resolved runs and its late lid runs cool below the 300 K floor of the SPIDER test tables, so
they use the PALEOS table extended to 67 K, named by ``ARAGOG_LOWT_EOS_DIR``.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import Stefan_Boltzmann
from scipy.optimize import brentq

from aragog import surface_lid as sl
from tests.conftest import assert_legend_clear, entropy_eos_copy, opaque_legend
from tests.reference.surface_lid_v2_column import (
    LIVE_T_EQ,
    LIVE_TIMES_YR,
    LOWT_EOS_MD5,
    REMELT_CRUST_M,
    REMELT_TIMES_YR,
    REMELT_YR,
    melt_start,
    permanent_lid_column,
    shell,
)
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(1800), needs_eos]

REF = Path(__file__).resolve().parent / 'reference'
FLUX_TOL, LOST_TOL = 0.10, 0.03  # heat flow and summed heat of the molten shell
# Start of the two comparisons by number of nodes; cells of 2.8 km cool too slowly before.
FLUX_FROM_YR, LOST_FROM_YR = {20: 100.0, 10: 125.0}, {20: 500.0, 10: 625.0}
RERUN_TOL = 1e-4  # stored lid run against its repeat
OVERLAP_TOL = 0.01  # the two references of the molten shell where both hold
DEEP_TOL = 0.15  # heat flow of the deep column once the crust fills the top cell
REMELT_TOL = 1e-4  # heat lost against heat content over the melt-back
LIVE_FLUX_TOL, LIVE_LOST_TOL = 0.10, 0.02  # the live crust on the test tables
LINK_TOL = 1e-3  # steady conduction through the crust
RESUME_TOL = 1e-6  # state, heat flow and heat of a resumed run


def lowt_eos():
    """The extended PALEOS table of ``ARAGOG_LOWT_EOS_DIR``, checked by md5; skips without it."""
    table = os.environ.get('ARAGOG_LOWT_EOS_DIR')
    if not table:
        pytest.skip('ARAGOG_LOWT_EOS_DIR is not set')
    md5 = hashlib.md5((Path(table) / 'temperature_solid.dat').read_bytes()).hexdigest()
    assert md5 == LOWT_EOS_MD5
    return entropy_eos_copy(table)


def resolved_crust():
    """Reference of the molten shell at 41 times: the heat flux [W/m^2] of 400 Aragog nodes to
    5000 yr and of the resolved column after, and the heat [J/m^2] lost since 100 yr. From 2500
    to 5000 yr, where the crust hides the convection of the melt, the two agree."""
    with np.load(REF / 'surface_lid_molten_crust.npz') as d:
        t, flux, tc, Fc, Qc = (
            d[k] for k in ('mesh_t', 'mesh_flux', 'column_t', 'column_flux', 'column_lost')
        )
    fine = np.geomspace(t[0], t[-1], 4001)
    F = np.exp(np.interp(np.log(fine), np.log(t), np.log(flux)))
    dQ = 0.5 * (F[1:] + F[:-1]) * np.diff(fine) * 365.25 * 86400.0
    lost = np.interp(t, fine, np.r_[0.0, np.cumsum(dQ)])
    both = t > 2500.0
    column = np.exp(np.interp(np.log(t[both]), np.log(tc), np.log(Fc)))
    np.testing.assert_allclose(flux[both], column, rtol=OVERLAP_TOL)
    late = tc > 1.05 * t[-1]
    Q5 = np.interp(t[-1], tc, Qc)
    return np.r_[t, tc[late]], np.r_[flux, Fc[late]], np.r_[lost, lost[-1] + Qc[late] - Q5]


def crust_errors(run, flux, lost):
    """Relative errors of the heat flux and of the heat lost since the first time."""
    dQ = (run['lost'] - run['lost'][0])[1:]
    return run['flux'] / flux - 1.0, dQ / lost[1:] - 1.0


def stored_run(name: str) -> dict:
    """The stored lid run ``name`` of ``build_surface_lid_permanent.py``."""
    with np.load(REF / 'surface_lid_permanent.npz') as d:
        run = {k[len(name) + 1 :]: d[k] for k in d.files if k.startswith(name + '_')}
    assert run, name
    return run


def finish_figure(fig, ax, **legend):
    """``fig`` with the legend on ``ax``, clear of the curves."""
    opaque_legend(ax, **legend)
    fig.tight_layout()
    assert_legend_clear(fig)
    return fig


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_crust_past_the_top_cell_matches_the_resolved_mesh(validation_plot):
    """Shells on 20 and 10 nodes (cells of 1.3 and 2.8 km) with the lid of the mush base lose
    heat as the resolved mesh within FLUX_TOL from FLUX_FROM_YR and LOST_TOL from LOST_FROM_YR to
    24,000 yr, while the crust grows from the top cell into the cells below. With
    ``ARAGOG_LOWT_EOS_DIR`` set, the 10-node run is repeated to 1000 yr."""
    times, flux, lost = resolved_crust()
    errors = {}
    for n in (20, 10):
        run = stored_run(f'shell_{n}')
        errors[n] = e_flux, e_lost = crust_errors(run, flux, lost)
        np.testing.assert_allclose(e_flux[times >= FLUX_FROM_YR[n]], 0.0, atol=FLUX_TOL)
        np.testing.assert_allclose(e_lost[times[1:] >= LOST_FROM_YR[n]], 0.0, atol=LOST_TOL)
        assert run['delta'][-1] == pytest.approx(run['delta'].max(), rel=1e-3)
        if n == 10 and os.environ.get('ARAGOG_LOWT_EOS_DIR'):
            live = permanent_lid_column(n, times[times < 1000.0], lowt_eos())['flux']
            np.testing.assert_allclose(live, run['flux'][: live.size], rtol=RERUN_TOL)

    def figure():
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.8))
        limits = (a, FLUX_TOL, FLUX_FROM_YR, '(a)'), (b, LOST_TOL, LOST_FROM_YR, '(b)')
        for ax, tol, start, title in limits:
            band = {'color': 'C0', 'alpha': 0.15, 'lw': 0, 'label': f'{tol:.0%} band'}
            ax.fill_between([start[20], times[-1]], 1 - tol, 1 + tol, **band)
            ax.axvline(start[10], color='C2', ls=':', lw=1.0, label='start, 10 nodes')
            ax.axhline(1.0, color=plt.rcParams['text.color'], lw=0.8)
            ax.set(
                xscale='log',
                xlabel='time [yr]',
                title=title,
                ylim=(1 - 3.0 * tol, 1 + 2.2 * tol),
            )
            ax.minorticks_off()
        for n, ls, color in ((20, '-', 'C1'), (10, '--', 'C2')):
            a.plot(times, 1 + errors[n][0], ls, color=color, label=f'{n} nodes')
            b.plot(times[1:], 1 + errors[n][1], ls, color=color)
        a.set_ylabel('surface flux / resolved')
        b.set_ylabel('summed heat / resolved')
        return finish_figure(fig, a, loc='upper right', ncol=2)

    validation_plot(figure, 'surface_lid_crust_past_the_top_cell')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_live_crust_grows_into_the_cells_below_as_the_resolved_column():
    """The solver takes a 20-node shell with 2 % melt from 0 to 20,000 yr on the test tables, over
    the growth stop at about 5,900 yr. The surface flux and the heat lost follow the resolved
    column within LIVE_FLUX_TOL and LIVE_LOST_TOL at 25 times. The lid then stays at its stop
    with weight 1 and has no hand-over time, and its cell and the 2 below it are solid."""
    with np.load(REF / 'surface_lid_molten_crust.npz') as d:
        flux, lost = d['live_flux'], d['live_lost']
    eos = entropy_eos_copy(EOS_DIR)
    run = permanent_lid_column(20, LIVE_TIMES_YR, eos, T_eq=LIVE_T_EQ, mush=True)
    np.testing.assert_allclose(run['flux'], flux, rtol=LIVE_FLUX_TOL)
    np.testing.assert_allclose(run['lost'], lost, rtol=LIVE_LOST_TOL)
    stop = sl.LID_CAP_FRAC * run['h_top']
    first = int(np.argmax(run['delta'] > 0.999 * stop))
    assert 4500.0 < LIVE_TIMES_YR[first] < 7500.0
    np.testing.assert_allclose(run['delta'][first:], stop, rtol=1e-3)
    s = shell(20, True, eos, 2.1e4, 2.0e4, LIVE_T_EQ, convection=True, mush_base=True)
    y = run['y']
    assert np.all(y[-5:-2] < s._lid_S_sol_stag[-3:])
    s._dSdt_single(0.0, y)
    assert s._lid_active and s._lid_last.rates.w == 1.0


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_crust_in_thick_cells_follows_the_resolved_column(validation_plot):
    """In a column of 406 km with 2 % melt, runs with cells of 10 and 58 km give the flux of the
    resolved column within DEEP_TOL at every time from the first at which the lid fills 0.7 of
    the top cell, and the lid stays at 0.8 of it. The steady crust ``z = k (1700 K - T_s) / F`` of
    the resolved flux ``F`` reaches that depth at a time ``t_z``: the lid fills its cell between
    ``t_z / 5`` and ``1.5 t_z``, early in thick cells, which pass on too little heat of the melt."""
    with np.load(REF / 'surface_lid_molten_crust.npz') as d:
        times, flux, lost = d['deep_t'], d['deep_flux'], d['deep_lost']
    ratio, T_s = {}, (flux / Stefan_Boltzmann + 255.0**4) ** 0.25
    crust = 4.0 * (1700.0 - T_s) / flux
    for name in ('deep_10km', 'deep_58km'):
        run = stored_run(name)
        first = int(np.argmax(run['delta'] >= 0.7 * run['h_top']))
        full = np.arange(times.size) >= first
        assert 5 <= full.sum() < times.size
        t_z = times[np.argmax(crust >= 0.7 * run['h_top'])]
        assert t_z / 5.0 < times[first] < 1.5 * t_z
        np.testing.assert_allclose(run['delta'][-5:], 0.8 * run['h_top'], rtol=1e-3)
        ratio[name] = run['flux'] / flux, full, run['lost'] / lost
        np.testing.assert_allclose(run['flux'][full], flux[full], rtol=DEEP_TOL)

    def figure():
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.8))
        a.axhspan(
            1 - DEEP_TOL, 1 + DEEP_TOL, color='C0', alpha=0.15, label=f'{DEEP_TOL:.0%} band'
        )
        for ax, title in ((a, '(a)'), (b, '(b)')):
            ax.axhline(1.0, color=plt.rcParams['text.color'], lw=0.8)
            ax.set(xscale='log', xlabel='time [Myr]', title=title, ylim=(0.0, 1.4))
            ax.minorticks_off()
        for (r, full, q), color, label in zip(ratio.values(), ('C1', 'C2'), ('10 km', '58 km')):
            a.plot(times[full] / 1e6, r[full], color=color, label=f'{label} cells')
            a.plot(times / 1e6, r, ':', color=color)
            b.plot(times / 1e6, q, color=color)
        a.set_ylabel('surface flux / resolved')
        b.set_ylabel('summed heat / resolved')
        return finish_figure(fig, a, loc='upper right', ncol=3)

    validation_plot(figure, 'surface_lid_crust_in_thick_cells')


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_a_crust_over_new_melt_thins_and_grows_back(validation_plot):
    """With 30 % melt set in every cell below a crust that fills its top cell, the lid melts back
    below 0.1 of the cell, then grows to its stop again, and the heat that the shell loses equals
    the fall of its heat content within REMELT_TOL. With ``ARAGOG_LOWT_EOS_DIR`` set, the
    melt-back is repeated from its start until the lid is thinnest."""
    run, times = stored_run('remelt'), REMELT_TIMES_YR - REMELT_YR
    with np.load(REF / 'surface_lid_molten_crust.npz') as d:
        flux = d['remelt_flux']
    stop, thin = 0.8 * run['h_top'], int(np.argmin(run['delta']))
    assert run['start'][-2] == pytest.approx(stop, rel=1e-3)
    assert REMELT_CRUST_M == pytest.approx(stop, rel=1e-3)
    assert 0 < thin < times.size - 5
    assert np.all(np.diff(run['delta'][: thin + 1]) < 0.0)
    assert 0.0 < run['thinnest'].min() <= run['delta'][thin] < 0.01 * stop
    assert run['delta'][-1] == pytest.approx(stop, rel=1e-3)
    np.testing.assert_allclose(run['state'], run['lost'], rtol=REMELT_TOL, atol=0.0)
    if os.environ.get('ARAGOG_LOWT_EOS_DIR'):
        n = int(np.argmin(run['delta'])) + 1
        start = (REMELT_YR, run['start'])
        live = permanent_lid_column(20, REMELT_TIMES_YR[:n], lowt_eos(), start=start, tol=1e-8)
        for key in ('delta', 'lost'):
            np.testing.assert_allclose(live[key], run[key][:n], rtol=10 * RERUN_TOL)

    def figure():
        import matplotlib.pyplot as plt

        fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.8))
        a.plot(times, run['delta'], color='C1')
        a.set(xscale='log', yscale='log', xlabel='time after the reheat [yr]', title='(a)')
        a.set_ylabel('lid thickness [m]')
        b.plot(times, flux, color=plt.rcParams['text.color'], label='resolved column')
        b.plot(times, run['flux'], 'o', color='C1', ms=3, label='20 nodes with lid')
        b.set(xscale='log', yscale='log', xlabel='time after the reheat [yr]', title='(b)')
        b.set_ylabel('surface flux [W/m2]')
        for ax in (a, b):
            ax.minorticks_off()
        return finish_figure(fig, b, loc='upper right')

    validation_plot(figure, 'surface_lid_melt_back')


def surface_temperature(k: float, T_b: float, z: float) -> float:
    """Temperature [K] of the grey surface (500 K equilibrium) over a base ``T_b`` [K] at the
    depth ``z`` [m] in steady conduction with ``k`` [W/m/K]."""

    def excess(T):
        return Stefan_Boltzmann * (T**4 - 500.0**4) - k * (T_b - T) / z

    return brentq(excess, 500.0, T_b, xtol=1e-12)


@pytest.mark.physics_invariant
def test_a_live_crust_over_new_melt_melts_back_and_grows_again():
    """The solver takes a steady crust of 1.5 cells, whose cells then all hold 30 % melt below
    the lid, over 420 yr on the test tables. The lid falls from its stop of 1055 m to less than
    2 m, then grows to more than twice its smallest thickness, and the heat lost equals the fall
    of the heat content within REMELT_TOL."""
    s, y, _ = steady_crust(1, 0.5)
    y[:-2] = melt_start(s, s.entropy_eos, 0.3)
    times = np.array([10.0, 60.0, 110.0, 140.0, 170.0, 220.0, 300.0, 420.0])
    run = permanent_lid_column(
        20, times, s.entropy_eos, start=(0.0, y), T_eq=LIVE_T_EQ, mush=True
    )
    thin = int(np.argmin(run['delta']))
    assert 0 < thin < times.size - 2 and np.all(np.diff(run['delta'][: thin + 1]) < 0.0)
    assert 0.0 < run['thinnest'].min() < 2.0
    assert np.all(np.diff(run['delta'][thin:]) > 0.0)
    assert run['delta'][-1] > 2.0 * run['thinnest'].min()
    np.testing.assert_allclose(run['state'], run['lost'], rtol=REMELT_TOL, atol=0.0)


def steady_crust(n: int, x: float, delta_frac: float = 0.8):
    """Solver and state of a steady crust whose front lies the fraction ``x`` into the cell
    below ``n`` solid ones, and its exact flux ``k (T_front - T_s) / z_front`` [W/m^2].

    The solid cells sit on the linear profile between the grey surface and the front, the front
    cell at its melt temperature with ``1 - x`` of the entropy above the solidus of the cell
    below it, and the lid fills ``delta_frac`` of the top cell with the same profile.
    """
    eos = entropy_eos_copy(EOS_DIR)
    s = shell(20, True, eos, 1.0, T_eq=500.0, mush_base=True)
    P, r, rb = s._P_stag_flat, s._r_stag_flat, s._r_basic_flat
    y = np.empty(s._n_stag + 2)
    X = np.full(s._n_stag, 20.0)
    X[-1 - n] = 20.0 * (1.0 - x)
    y[:-2] = np.asarray(eos.solidus_entropy(P), dtype=float).ravel() + X
    s.state.update(y[:-2], 0.0)  # the front temperature with the phase blend of the solver
    T_front = float(np.ravel(s.state.phase_staggered.temperature())[-1 - n])
    z_front = float(rb[-1] - rb[-1 - n] + x * (rb[-1 - n] - rb[-2 - n]))
    k = s._lid_k
    T_s = surface_temperature(k, T_front, z_front)
    q = k * (T_front - T_s) / z_front
    delta = delta_frac * s._lid_h_top
    depth = rb[-1] - r[-n:]
    depth[-1] = delta  # the rest of the top cell is at the temperature of the lid base
    for i, z in zip(range(s._n_stag - n, s._n_stag), depth):
        y[i] = float(eos.entropy_at_temperature(float(P[i]), T_s + q * z / k))
    y[-2:] = delta, delta * s._lid_hv.profile_heat(0.0, T_s, T_s + q * delta / k)
    return s, y, q


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_steady_crust_conducts_to_the_front_inside_a_cell(validation_plot):
    """The flux through the surface and through each face of the crust is the steady conduction
    to the front ``(n + x)`` cells deep, for a front in cell ``n + 1`` below ``n`` = 1, 2 and 5
    solid ones; conduction to the centre of the front cell gives ``(n + x) / (n + 0.5)`` of it."""
    xs, ratio = np.array([0.05, 0.3, 0.5, 0.8, 0.95]), {}
    for n in (1, 2, 5):
        for x in xs:
            s, y, q = steady_crust(n, float(x))
            s._dSdt_single(0.0, y)
            faces = s.state.heat_flux[-1 - n :]
            np.testing.assert_allclose(faces, q, rtol=LINK_TOL)
            ratio.setdefault(n, []).append(faces[0] / q)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.8))
        ax.axhline(1.0, color=plt.rcParams['text.color'], lw=0.8)
        for i, (n, mark) in enumerate(zip(ratio, 'os^')):
            ax.plot(xs, (n + xs) / (n + 0.5), '--', color=f'C{i}', lw=1.0)
            ax.plot(xs, ratio[n], mark, color=f'C{i}', ms=5, label=f'{n} solid')
        ax.plot([], [], '--', color='0.5', lw=1.0, label='to the cell centre')
        ax.set(xlabel='frozen fraction x of the cell with the front', ylim=(0.6, 1.75))
        ax.set_ylabel('flux / steady conduction')
        return finish_figure(fig, ax, loc='upper left', ncol=2)

    validation_plot(figure, 'surface_lid_front_in_a_cell')


def crust_states():
    """Solvers with states of a crust: steady ones on 1, 2 and 5 solid cells, and from each the
    states with a rest halfway to the full rate, a molten rest that melts the lid back, and a
    thin lid over a solid rest, as ``(solver, state, name)``."""
    for n, x in ((1, 0.3), (2, 0.8), (5, 0.5)):
        s, y, _ = steady_crust(n, x)
        s.set_initial_lid(float(y[-2]), float(y[-1]))
        s.set_initial_entropy(y[:-2])
        yield s, y, 'steady'
        for name, dS, lid in (
            ('grows at half rate', 0.25, 0.6),
            ('melts back', 10.0, 0.6),
            ('solid rest', -40.0, 0.4),
        ):
            z = y.copy()
            z[s._n_stag - 1] = s._lid_S_sol + dS
            z[-2:] *= lid
            yield s, z, name


def melt_heat(s) -> float:
    """Heat [J/kg] from the solidus to 30 % melt at the top-cell pressure, from the tables."""
    S = s._lid_S_sol + np.linspace(0.0, 0.3 * (s._lid_S_liq - s._lid_S_sol), 2001)
    P = np.full_like(S, s._P_stag_flat[-1])
    return float(np.trapezoid(np.ravel(s.entropy_eos.temperature(P, S)), S))


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('offset', 'share'), [(0.125, 0.25), (0.25, 0.5), (0.375, 0.75)])
@pytest.mark.parametrize('melts', [False, True])
def test_the_base_over_hardly_molten_rock_moves_at_a_share_of_its_rate(offset, share, melts):
    """At 0.125, 0.25 and 0.375 J/kg/K above the solidus the base moves at 0.25, 0.5 and 0.75 of
    ``(q_b - F_b) / (rho dh)``: the lid grows with the floor ``dh`` of 1000 J/kg, as less heat
    than that is left to freeze. A lid that is warm almost to its surface, over a molten cell,
    conducts less than it gets and melts back with the heat to 30 % melt."""
    s, y, _ = steady_crust(1, 0.3, 0.6)
    y[s._n_stag - 1] = s._lid_S_sol + offset
    T_b = float(s.entropy_eos.temperature(s._P_stag_flat[-1], s._lid_S_sol))
    T_s = surface_temperature(s._lid_k, T_b, y[-2])
    y[-1] = y[-2] * s._lid_hv.profile_heat(4.0 if melts else 0.0, T_s, T_b)
    y[s._n_stag - 2] += 600.0 * melts
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    assert bool(ev.F_b > ev.surf.q_b) is melts and ev.rates.w == 1.0
    heat = melt_heat(s) if melts else 1.0e3
    speed = share * (ev.surf.q_b - ev.F_b) / (s.state.cell_density[-1] * heat)
    assert ev.rates.ddelta == pytest.approx(speed, rel=1e-3)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_crust_law_closes_energy_and_matches_jax(validation_plot):
    """At each crust state the heat gained by the cells and the lid equals the boundary powers
    to 1e-10, the lid moves in the direction of its state, and the JAX right-hand side equals
    NumPy to 1e-10 with a Jacobian that equals its central differences to 1e-6. A lid that melts
    back, with the full weight, takes the surplus heat over the heat from the solidus to 30 %
    melt, integrated here from the tables. Over the entropy of the rest of the top cell the lid
    holds, grows and melts back, on both."""
    pytest.importorskip('jax')
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

    solver, seen = None, set()
    direction = {'steady': 0, 'grows at half rate': 1, 'melts back': -1, 'solid rest': 0}
    for s, y, name in crust_states():
        if s is not solver:
            solver, scales = s, s._build_nondim_scales()
            rhs_fn, jac_fn, _ = _factory_rhs(s, s.jax_lid_params())
        P = s._step_powers(0.0, y)
        assert abs(P[6]) <= 1e-10 * np.max(np.abs(P[:4])), name
        want, rates = np.asarray(s._dSdt_single(0.0, y), dtype=float), s._lid_last.rates
        assert np.sign(np.round(rates.ddelta * 3.156e7, 6)) == direction[name]
        if name == 'melts back':
            ev = s._lid_last
            assert rates.w == pytest.approx(1.0, abs=1e-6)
            speed = (ev.surf.q_b - ev.F_b) / (s.state.cell_density[-1] * melt_heat(s))
            assert rates.ddelta == pytest.approx(speed, rel=1e-3)
        got = _physical(rhs_fn, scales)(y)
        # the terms of dE/dt cancel in a steady lid, so its round-off is that of the base flux
        yr, q = 3.15576e7, s._lid_last.surf.q_b
        atol = np.r_[
            np.full(s._n_stag, 1e-10 * np.max(np.abs(want[:-2]))), 1e-14, 1e-10 * q * yr
        ]
        assert np.all(np.abs(got - want) <= atol + 1e-10 * np.abs(want)), name
        x = (y - scales.state_offset) / scales.state_scale
        J, D = np.zeros((x.size, x.size)), np.zeros((x.size, x.size))
        assert jac_fn(0.0, x, np.zeros(x.size), J) == 0
        for j in range(x.size):
            step = np.zeros(x.size)
            step[j] = 1e-6 * max(abs(x[j]), 1e-3)
            up, down = np.empty(x.size), np.empty(x.size)
            assert rhs_fn(0.0, x + step, up) == 0 and rhs_fn(0.0, x - step, down) == 0
            D[:, j] = (up - down) / (2.0 * step[j])
        assert np.all(np.abs(J - D) <= 1e-6 * np.max(np.abs(D), axis=1, keepdims=True)), name
        seen.add(name)
    assert len(seen) == 4

    X = np.r_[np.linspace(-1.0, 2.0, 13), np.geomspace(2.5, 300.0, 16)]
    speed = np.empty((2, X.size))
    f_jax = _physical(rhs_fn, scales)
    T_b, delta = float(s.entropy_eos.temperature(s._P_stag_flat[-1], s._lid_S_sol)), 800.0
    T_s = surface_temperature(s._lid_k, T_b, delta)
    y[-2:] = delta, delta * s._lid_hv.profile_heat(0.0, T_s, T_b)
    for j, dS in enumerate(X):
        y[s._n_stag - 1] = s._lid_S_sol + dS
        P = s._step_powers(0.0, y)
        assert abs(P[6]) <= 1e-10 * np.max(np.abs(P[:4]))
        speed[:, j] = s._dSdt_single(0.0, y)[-2], f_jax(y)[-2]
    np.testing.assert_allclose(speed[1], speed[0], rtol=1e-10, atol=1e-14)
    np.testing.assert_array_equal(speed[0][X <= 0.0], 0.0)
    assert np.all(speed[0][(X > 0.0) & (X <= 1.0)] > 0.0) and speed[0][-1] < 0.0

    def figure():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
        for ax, part, title in zip(axes, (X <= 2.0, X >= 1.0), ('(a)', '(b)')):
            ax.axhline(0.0, color=plt.rcParams['text.color'], lw=0.8)
            ax.plot(X[part], speed[0][part], color='C0', label='NumPy')
            ax.plot(X[part], speed[1][part], 'o', ms=4, mfc='none', color='C1', label='JAX')
            ax.set(xlabel='entropy above the solidus [J/kg/K]', title=title)
            ax.set_ylabel('growth of the lid [m/yr]')
        axes[1].set_xscale('log')
        return finish_figure(fig, axes[0], loc='upper left')

    validation_plot(figure, 'surface_lid_growth_and_melt_back')


def freezing_shell():
    """Entropy, lid and times of a 20-node shell 2 J/kg/K above its solidus with a lid of 0.75
    top cells: the lid passes 0.794 of the cell at 10 yr, stops at 0.8 at 40 yr, and the rest of
    the cell is solid from 80 yr on."""
    s, y, _ = steady_crust(1, 0.1, 0.75)
    y[:-2] = s._lid_S_sol_stag + 2.0
    return s, y, [10.0, 40.0, 80.0, 160.0]


@pytest.mark.physics_invariant
def test_a_resume_before_at_and_after_the_growth_stop_keeps_the_run():
    """A run that stops and resumes 10 yr before the growth stop, at it and with a solid rest
    of the top cell ends as the run without a stop."""
    s, y, times = freezing_shell()
    eos = entropy_eos_copy(EOS_DIR)
    stops = permanent_lid_column(20, times, eos, start=(0.0, y), T_eq=500.0)
    whole = permanent_lid_column(20, times[-1:], eos, start=(0.0, y), T_eq=500.0)
    h = s._lid_h_top
    assert 0.78 * h < stops['delta'][0] < 0.799 * h
    np.testing.assert_allclose(stops['delta'][1:], sl.LID_CAP_FRAC * h, rtol=1e-4)
    assert stops['y'][s._n_stag - 1] < s._lid_S_sol - 10.0
    np.testing.assert_allclose(stops['y'], whole['y'], rtol=RESUME_TOL)
    for key in ('flux', 'lost'):
        assert stops[key][-1] == pytest.approx(whole[key][-1], rel=RESUME_TOL)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('narrower', 'fall'), [(0.02, 0.019), (0.1, 0.081), (0.2, 0.112)])
def test_the_fit_to_a_narrower_cell_changes_the_surface_flux_by_about_that_fraction(
    narrower, fall
):
    """A steady lid of 0.8 of its top cell, which then gets thinner by the fraction ``narrower``,
    keeps its heat at the fit; its base takes the temperature of the colder rest, and its
    surface flux falls by ``fall``."""
    s, y, _ = steady_crust(1, 0.5)
    T_b = float(s.entropy_eos.temperature(s._P_stag_flat[-1], y[s._n_stag - 1]))
    delta = y[-2] / (1.0 - narrower)
    T_s = surface_temperature(s._lid_k, T_b, delta)
    y[-2:] = delta, delta * s._lid_hv.profile_heat(0.0, T_s, T_b)
    fluxes = []
    for state in (y, s._lid_fit_start(0.0, y)):
        s._dSdt_single(0.0, state)
        fluxes.append(s._lid_last.surf.F_s)
        if state is y:  # steady before the fit: the base conducts what the surface loses
            assert s._lid_last.surf.q_b == pytest.approx(fluxes[0], rel=1e-9)
    assert 1.0 - fluxes[1] / fluxes[0] == pytest.approx(fall, abs=2e-3)


def test_the_energy_check_reads_every_accepted_state(monkeypatch):
    """A fault of 1e-5 of the surface power at 1 accepted state inside the call fails it, with
    the step and the time of that state."""
    s, y, _ = freezing_shell()
    s.parameters.solver.end_time = 0.01
    s.set_initial_lid(float(y[-2]), float(y[-1]))
    s.set_initial_entropy(y[:-2])
    s.solve()
    t_bad = float(s._solution.t[4])
    assert 4 < s._solution.t.size - 1
    powers = type(s)._step_powers

    def faulty(self, t, state):
        P = powers(self, t, state)
        P[6] += 1e-5 * abs(P[0]) * (t == t_bad)
        return P

    monkeypatch.setattr(type(s), '_step_powers', faulty)
    s.set_initial_lid(float(y[-2]), float(y[-1]))
    s.set_initial_entropy(y[:-2])
    with pytest.raises(RuntimeError, match=f't={t_bad:.6e} yr: energy residual'):
        s.solve()


def test_the_solve_refuses_a_lid_that_loses_energy(monkeypatch):
    """An accepted state whose lid gains 1e-5 of the surface flux from nowhere fails the energy
    check of the call; without the fault the same call passes."""
    import dataclasses

    s, y, _ = freezing_shell()
    s.parameters.solver.end_time = 0.01
    for fault in (0.0, 1e-5):
        s.set_initial_lid(float(y[-2]), float(y[-1]))
        s.set_initial_entropy(y[:-2])
        rates_of = sl.lid_rates

        def leaky(fault=fault, **kw):
            r = rates_of(**kw)
            return dataclasses.replace(r, dE=r.dE + fault * r.F_top)

        monkeypatch.setattr(sl, 'lid_rates', leaky)
        if fault:
            with pytest.raises(RuntimeError, match='energy residual'):
                s.solve()
        else:
            s.solve()
            assert s._solution.status == 0
        monkeypatch.undo()
