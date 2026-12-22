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
from tests.conftest import assert_legend_clear, opaque_legend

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


def _heat(path, cooled, released=None):
    """Heat per kg of core [J/kg] lost while T_cmb falls ``cooled`` K below the first
    crystals: the secular part c_p sum(w_i a_i) dT plus the released latent and gravitational
    heat, ``released`` [J] or that of the path."""
    sh = path.shells
    a = sh.temperature(1.0)
    total = sh.mass.sum()
    secular = C_P * float(np.dot(sh.mass, a)) / total
    if released is None:
        released = path.released_at(path.t_first - cooled)
    return secular * cooled + released / total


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
        assert cooled == [float(c) for c in range(1, 401)]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('x0', [0.02, 0.03])
def test_path_matches_the_independent_program(x0, validation_plot):
    """On the same 800 shells and 0.125 K knots, the inner-core fraction of the shell rules agrees
    with the independent program to 1e-6 of the core mass and their heat to 1e-5, at every kelvin
    down to 400 K below the first crystals; the inner core falls between knots by round-off at
    most. The surface between the shell centres, which the solver uses, moves the inner core by
    at most half a shell."""
    _, rows = _rows()
    rows = [r for r in rows if r['x0'] == f'{x0}']
    path = _path(x0)
    rules = [(0.0, path.moment[0])]
    path.extend(  # 400 K lies 1 knot inside the end
        path.t_first - 400.0 - path.step, lambda k, t, c: rules.append((c.m_ic, c.moment()))
    )
    total = path.shells.mass.sum()
    m_ic, moment = np.array(rules).T
    released = LATENT * m_ic + BETA * (moment - moment[0])
    assert np.diff(path.inner_core).min() >= -ROUND_OFF * total
    cooled = np.array([float(r['cooled_K']) for r in rows])
    solid_ref = np.array([float(r['solid']) for r in rows])
    heat_ref = np.array([float(r['heat_Jkg']) for r in rows])
    k = np.rint(cooled / path.step).astype(int)
    assert np.array_equal(path.knots[k], path.t_first - k * path.step)
    solid = m_ic[k] / total
    heat = np.array([_heat(path, c, r) for c, r in zip(cooled, released[k])])
    assert np.abs(path.inner_core - m_ic).max() <= 0.5 * path.shells.mass.max()
    assert np.abs(solid - solid_ref).max() <= 1e-6
    np.testing.assert_allclose(heat, heat_ref, rtol=1e-5)

    def figure():
        import matplotlib.pyplot as plt

        floor = 1e-9  # above the round-off, which differs between machines
        fig, (top, low) = plt.subplots(2, 1, figsize=(5.0, 4.8), sharex=True)
        top.plot(cooled[3::4], solid[3::4], '-', label='Aragog')
        top.plot(
            cooled[9::20], solid_ref[9::20], 'o', mfc='none', ms=6, label='independent program'
        )
        top.set_ylabel('inner core / M')
        opaque_legend(top, loc='lower right')
        low.semilogy(
            cooled[3::4],
            np.maximum(np.abs(solid - solid_ref), floor)[3::4],
            lw=3.0,
            label='inner core',
        )
        low.semilogy(
            cooled[3::4],
            np.maximum(np.abs(heat / heat_ref - 1), floor)[3::4],
            lw=0.8,
            label='heat',
        )
        low.axhline(1e-6, ls='--', lw=1.0, label='tolerance, inner core')
        low.axhline(1e-5, ls=':', lw=1.0, label='tolerance, heat')
        low.set_ylim(3e-10, 1e-2)
        low.set_yticks([1e-9, 1e-7, 1e-5, 1e-3])
        low.minorticks_off()
        low.set_xlabel('cooling below the first crystals (K)')
        low.set_ylabel('difference')
        opaque_legend(low, loc='upper center', ncol=2)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, f'core_iron_snow_independent_{round(100 * x0)}wt')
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
