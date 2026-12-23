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

from tests.conftest import entropy_eos_copy
from tests.reference.surface_lid_v2_column import LOWT_EOS_MD5, permanent_lid_column, shell
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(1800), needs_eos]

REF = Path(__file__).resolve().parent / 'reference'
FLUX_TOL, LOST_TOL = 0.10, 0.03  # heat flow and summed heat of the molten shell
LINK_TOL = 1e-3  # steady conduction through the crust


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
