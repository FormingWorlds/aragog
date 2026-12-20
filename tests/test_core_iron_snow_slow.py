"""Slow checks of the falling-crystal path: an independent program and the resolution.

The independent program is a second implementation of the rules, written apart from this
module, that reads the shell masses, potentials, adiabat ratios, eutectic and freezing
compositions this module exports and steps the same knots. Its output for 2 and 3 wt% S on the
Gaussian Earth-like core is stored in ``tests/validation/data/core_iron_snow_independent.csv`` with
the command and the SHA-256 of the program and of its input in the header.
"""

from __future__ import annotations

import csv
import pathlib

import numpy as np
import pytest

from aragog.core import iron_snow as snow
from aragog.core.alloy import AlloyLiquidus
from aragog.core.profiles import GaussianCoreProfiles

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

INDEPENDENT = (
    pathlib.Path(__file__).parent / 'validation' / 'data' / 'core_iron_snow_independent.csv'
)
LATENT, BETA, C_P = 7.0e5, 7.0 / 13.85, 840.0
ROUND_OFF = 1e-14  # largest fall of the inner core between knots, per core mass


def _path(x0, n_shells=800, step=0.125):
    prof = GaussianCoreProfiles(
        rho_cen=12500.0,
        length_scale=7200e3,
        r_cmb=3480e3,
        p_cmb=136e9,
        alpha=1.35e-5,
        c_p=C_P,
        adiabat_mode='power_law',
    )
    shells = snow.SnowShells.from_profiles(prof, AlloyLiquidus({'S': x0}), n_shells=n_shells)
    return snow.SnowPath(shells, x0, latent_heat=LATENT, beta=BETA, step=step)


def _heat(path, cooled):
    """Heat per kg of core [J/kg] lost while T_cmb falls ``cooled`` K below the first
    crystals: the secular part c_p sum(w_i a_i) dT plus the released latent and gravitational."""
    sh = path.shells
    a = sh.temperature(1.0)
    total = sh.mass.sum()
    secular = C_P * float(np.dot(sh.mass, a)) / total
    return secular * cooled + path.released_at(path.t_first - cooled) / total


def _rows():
    header, rows = [], []
    with INDEPENDENT.open() as fh:
        for line in fh:
            (header if line.startswith('#') else rows).append(line)
    return header, list(csv.DictReader(rows))


def test_independent_file_names_its_source():
    """The stored file gives the command, the SHA-256 of the program and of each input, and
    rows for both sulfur contents down to 400 K below the first crystals."""
    header, rows = _rows()
    text = ''.join(header)
    for word in ('command', 'sha256 program', 'sha256 input'):
        assert word in text
    for x0 in ('0.02', '0.03'):
        cooled = [float(r['cooled_K']) for r in rows if r['x0'] == x0]
        assert cooled and max(cooled) == 400.0 and len(cooled) == 400


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('x0', [0.02, 0.03])
def test_path_matches_the_independent_program(x0):
    """On the same 800 shells and 0.125 K knots, the inner-core fraction agrees with the
    independent program to 1e-6 of the core mass and the heat to 1e-5, at every kelvin down
    to 400 K below the first crystals; the inner core falls between knots by round-off at most."""
    _, rows = _rows()
    rows = [r for r in rows if r['x0'] == f'{x0}']
    path = _path(x0)
    path.extend(path.t_first - 400.0 - path.step)  # 400 K lies 1 knot inside the end
    total = path.shells.mass.sum()
    assert np.diff(path.inner_core).min() >= -ROUND_OFF * total
    for r in rows:
        cooled = float(r['cooled_K'])
        k = int(round(cooled / path.step))
        assert path.knots[k] == path.t_first - k * path.step
        assert abs(path.inner_core[k] / total - float(r['solid'])) <= 1e-6
        assert _heat(path, cooled) == pytest.approx(float(r['heat_Jkg']), rel=1e-5)
    # discrimination: the secular heat alone misses the stored heat by far more than 1e-5
    last = rows[-1]
    secular = _heat(path, 400.0) - path.released_at(path.t_first - 400.0) / total
    assert abs(secular / float(last['heat_Jkg']) - 1.0) > 1e-3


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x0', [0.02, 0.03])
def test_heat_to_cool_100_and_400_k_is_resolved(x0):
    """The heat to cool 100 K and 400 K below the first crystals (the cooling time at a fixed
    heat flow) changes by less than 1 % between 800 and 1600 shells and between 0.125 K and
    0.0625 K knots."""
    base = _path(x0)
    fine = _path(x0, n_shells=1600)
    half = _path(x0, step=0.0625)
    for p in (base, fine, half):
        p.extend(p.t_first - 400.0 - p.step)
        assert np.diff(p.inner_core).min() >= -ROUND_OFF * p.shells.mass.sum()
    for cooled in (100.0, 400.0):
        h0 = _heat(base, cooled)
        assert _heat(fine, cooled) == pytest.approx(h0, rel=1e-2)
        assert _heat(half, cooled) == pytest.approx(h0, rel=1e-2)
