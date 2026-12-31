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
# largest differences from the independent program: inner core per core mass, heat relative
RULES, SURFACE = (1e-6, 1e-5), (2e-5, 1e-3)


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


def _figure(cooled, solid, solid_ref, differences):
    """The inner core of Aragog and of the independent program against cooling [K], and the
    largest differences in each 10 K of the shell rules and of the surface of a run, with their
    tolerances."""
    import matplotlib.pyplot as plt

    floor, tens = 1e-9, slice(9, None, 10)  # floor above the round-off between machines
    fig, axes = plt.subplots(3, 1, figsize=(5.0, 6.6), sharex=True)
    axes[0].plot(cooled[tens], solid[tens], '-', label='Aragog')
    axes[0].plot(
        cooled[9::40], solid_ref[9::40], 'o', mfc='none', ms=6, label='independent program'
    )
    axes[0].set_ylabel('inner core / M')
    for i, label in enumerate(('inner core', 'heat')):
        ax = axes[i + 1]
        styles = (
            (RULES, '--', 3.5),
            (SURFACE, ':', 1.5),
        )  # the thin line lies on the thick one
        for (name, d), (tol, ls, lw) in zip(differences.items(), styles):
            largest = np.maximum(d[i].reshape(-1, 10).max(axis=1), floor)  # of each 10 K
            (line,) = ax.semilogy(cooled[tens] - 4.5, largest, lw=lw, label=name)
            ax.axhline(tol[i], ls=ls, lw=1.0, color=line.get_color())
        ax.set_ylim(3e-10, 3e-3 if i else 3e-2)
        ax.set_yticks([1e-9, 1e-6, 1e-3])
        ax.minorticks_off()
        ax.set_ylabel(rf'$\Delta$ {label}')
    opaque_legend(axes[0], loc='lower right')
    opaque_legend(axes[1], loc='upper right', ncol=2)
    axes[-1].set_xlabel('cooling below the first crystals (K)')
    fig.tight_layout()
    assert_legend_clear(fig)
    return fig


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
    most. The surface between the shell centres, which the solver uses and the program does not
    have, moves the inner core by at most half a shell and agrees to 2e-5 of the core mass and
    1e-3 in heat."""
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
    assert np.abs(path.inner_core - m_ic).max() <= 0.5 * path.shells.mass.max()
    differences = {}
    for name, mass, heat, (tol_mass, tol_heat) in (
        ('shell rules', solid, released[k], RULES),
        ('surface of a run', path.inner_core[k] / total, np.array(path.released)[k], SURFACE),
    ):
        lost = np.array([_heat(path, c, r) for c, r in zip(cooled, heat)])
        difference = np.abs(mass - solid_ref), np.abs(lost / heat_ref - 1.0)
        assert difference[0].max() <= tol_mass, name
        assert difference[1].max() <= tol_heat, name
        differences[name] = difference

    validation_plot(
        lambda: _figure(cooled, solid, solid_ref, differences),
        f'core_iron_snow_independent_{round(100 * x0)}wt',
    )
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
