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
from tests.conftest import entropy_eos_copy
from tests.reference.surface_lid_v2_column import LOWT_EOS_MD5, permanent_lid_column, shell
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(1800), needs_eos]

REF = Path(__file__).resolve().parent / 'reference'
FLUX_TOL, LOST_TOL = 0.10, 0.03  # heat flow and summed heat of the molten shell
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
    """Reference of the molten shell at 34 times: the heat flux [W/m^2] of 400 Aragog nodes to
    5000 yr and of the resolved conduction column after, and the heat [J/m^2] lost since 100 yr."""
    with np.load(REF / 'surface_lid_molten_crust.npz') as d:
        t, flux, tc, Fc, Qc = (
            d[k] for k in ('mesh_t', 'mesh_flux', 'column_t', 'column_flux', 'column_lost')
        )
    fine = np.geomspace(t[0], t[-1], 4001)
    F = np.exp(np.interp(np.log(fine), np.log(t), np.log(flux)))
    dQ = 0.5 * (F[1:] + F[:-1]) * np.diff(fine) * 365.25 * 86400.0
    lost = np.interp(t, fine, np.r_[0.0, np.cumsum(dQ)])
    late = tc > 1.05 * t[-1]
    Q5 = np.interp(t[-1], tc, Qc)
    return np.r_[t, tc[late]], np.r_[flux, Fc[late]], np.r_[lost, lost[-1] + Qc[late] - Q5]


def crust_errors(run, times, flux, lost):
    """Relative errors of the heat flux and of the heat lost since the first time."""
    dQ = (run['lost'] - run['lost'][0])[1:]
    return run['flux'] / flux - 1.0, dQ / lost[1:] - 1.0


@pytest.mark.reference_pinned
def test_the_crust_past_the_top_cell_matches_the_resolved_mesh():
    """A 20-node shell (1.3 km cells) with the lid of the mush base loses heat as the resolved
    mesh within FLUX_TOL and LOST_TOL from 100 to 24,000 yr, while its crust grows from the top
    cell into the cells below."""
    times, flux, lost = resolved_crust()
    run = permanent_lid_column(20, times, lowt_eos())
    e_flux, e_lost = crust_errors(run, times, flux, lost)
    np.testing.assert_allclose(e_flux, 0.0, atol=FLUX_TOL)
    np.testing.assert_allclose(e_lost[times[1:] >= 500.0], 0.0, atol=LOST_TOL)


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
    T_s = brentq(
        lambda T: Stefan_Boltzmann * (T**4 - 500.0**4) - k * (T_front - T) / z_front,
        500.0,
        T_front,
        xtol=1e-12,
    )
    q = k * (T_front - T_s) / z_front
    delta = delta_frac * s._lid_h_top
    depth = rb[-1] - r[-n:]
    depth[-1] = delta  # the rest of the top cell is at the temperature of the lid base
    for i, z in zip(range(s._n_stag - n, s._n_stag), depth):
        y[i] = float(eos.entropy_at_temperature(float(P[i]), T_s + q * z / k))
    y[-2:] = delta, delta * s._lid_hv.profile_heat(0.0, T_s, T_s + q * delta / k)
    return s, y, q


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x', [0.05, 0.3, 0.5, 0.8, 0.95])
@pytest.mark.parametrize('n', [1, 2, 5])
def test_steady_crust_conducts_to_the_front_inside_a_cell(n, x):
    """The flux through the surface and through each face of the crust is the steady conduction
    to the front ``(n + x)`` cells deep; conduction to the centre of the front cell misses it by
    ``(x - 0.5) / (n + 0.5)`` of the flux, or more."""
    s, y, q = steady_crust(n, x)
    s._dSdt_single(0.0, y)
    faces = s.state.heat_flux[-1 - n :]
    np.testing.assert_allclose(faces, q, rtol=LINK_TOL)


def crust_states():
    """Solvers with states of a crust: steady ones on 1, 2 and 5 solid cells, and from each the
    states with a half-solid rest, a hot rest that melts the lid back, and a thin lid over a
    solid rest, as ``(solver, state, name)``."""
    for n, x in ((1, 0.3), (2, 0.8), (5, 0.5)):
        s, y, _ = steady_crust(n, x)
        s.set_initial_lid(float(y[-2]), float(y[-1]))
        s.set_initial_entropy(y[:-2])
        yield s, y, 'steady'
        for name, dS, lid in (
            ('half solid', 0.5 * sl.LID_SOLID_WIDTH, 0.6),
            ('melts back', 300.0, 0.6),
            ('solid rest', -40.0, 0.4),
        ):
            z = y.copy()
            z[s._n_stag - 1] = s._lid_S_sol + dS
            z[-2:] *= lid
            yield s, z, name


def test_the_crust_law_closes_energy_and_matches_jax():
    """At each crust state the heat gained by the cells and the lid equals the boundary powers
    to 1e-10, the lid moves in the direction of its state, and the JAX right-hand side equals
    NumPy to 1e-10 with a Jacobian that equals its central differences to 1e-6."""
    pytest.importorskip('jax')
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

    solver, seen = None, set()
    for s, y, name in crust_states():
        if s is not solver:
            solver, scales = s, s._build_nondim_scales()
            rhs_fn, jac_fn, _ = _factory_rhs(s, s.jax_lid_params())
        P = s._step_powers(0.0, y)
        assert abs(P[6]) <= 1e-10 * np.max(np.abs(P[:4])), name
        want, rates = np.asarray(s._dSdt_single(0.0, y), dtype=float), s._lid_last.rates
        assert (
            np.sign(np.round(rates.ddelta * 3.156e7, 6))
            == dict(zip(('steady', 'half solid', 'melts back', 'solid rest'), (0, 1, -1, 0)))[
                name
            ]
        )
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
    np.testing.assert_allclose(stops['delta'][1:], sl.LID_CAP_FRAC * h, rtol=1e-5)
    assert stops['y'][s._n_stag - 1] < s._lid_S_sol - 10.0
    np.testing.assert_allclose(stops['y'], whole['y'], rtol=RESUME_TOL)
    for key in ('flux', 'lost'):
        assert stops[key][-1] == pytest.approx(whole[key][-1], rel=RESUME_TOL)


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
