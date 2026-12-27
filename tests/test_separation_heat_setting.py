"""The setting ``energy.separation_heat``, the check of its 2 heats and the melt fraction of a face,
without EOS tables.

Module under test: ``aragog.separation`` (``check_separation_heat``, ``heat_of_moving_melt``,
``check_moving_melt_heat``, ``face_fluxes``), the config classes and ``aragog.jax.phase.PhaseParams``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from scipy.optimize import brentq

from aragog.config.energy import EnergyConfig
from aragog.parser import _EnergyParameters
from aragog.separation import (
    SEPARATION_HEAT_MODES,
    check_moving_melt_heat,
    face_flux,
    face_fluxes,
    heat_of_moving_melt,
    peak_melt_fraction,
)
from aragog.solver.entropy_state import EntropyState

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

ENERGY = dict.fromkeys(
    (
        'conduction',
        'convection',
        'gravitational_separation',
        'mixing',
        'radionuclides',
        'tidal',
    ),
    True,
)


MELT = st.floats(0.0, 1.0)


def _law(sign):
    return lambda y: sign * y**3 * (1.0 - y)


@given(x=st.tuples(MELT, MELT), sign=st.sampled_from([1.0, -1.0]), last=st.floats(0.75, 1.2))
def test_the_heat_flux_of_a_face_lies_between_those_of_its_2_ends(x, sign, last):
    """For any 2 cells and either sign of the law, the heat flux over the mass flux is the heat of
    1 kg at a melt fraction between the 2 cells, and exactly that heat where it is the same at
    every melt fraction. The heat is 1 at the solidus and ``last`` at the liquidus. The limit of
    3e-3 is for the peaks of the mass flux and of the heat flux, which are up to 0.015 apart."""
    below, above = (np.array([v]) for v in x)
    law, peak = _law(sign), peak_melt_fraction(_law(sign), 1)
    mass, heat = face_fluxes(law, (1.0, last), below, above, peak)
    assert mass[0] == face_flux(law, below, above, peak)[0]
    low, high = sorted(1.0 + v * (last - 1.0) for v in x)
    size = abs(mass[0])
    assert (low - 3e-3) * size <= abs(heat[0]) <= (high + 3e-3) * size
    assert heat[0] * mass[0] >= 0.0
    same = face_fluxes(law, (last, last), below, above, peak)[1]
    assert same[0] == mass[0] * last


@given(
    supplier=st.floats(0.05, 0.7), last=st.floats(0.5, 2.0), sign=st.sampled_from([1.0, -1.0])
)
def test_the_heat_flux_has_no_step_where_supply_and_intake_are_equal(supplier, last, sign):
    """The taker holds the melt fraction above the peak at which it lets in just the mass that the
    supplier gives. A change of 1e-9 to both sides changes the heat flux by less than 1e-7, although
    the melt fraction that gives the mass flux changes from one cell to the other."""
    law, peak = _law(sign), peak_melt_fraction(_law(sign), 1)
    supply = abs(law(supplier))
    taker = brentq(lambda y: abs(law(y)) - supply, peak[0], 1.0, xtol=1e-15)
    fluxes = []
    for step in (-1e-9, 0.0, 1e-9):
        cells = np.array([supplier]), np.array([taker + step])
        cells = cells if sign > 0.0 else cells[::-1]
        fluxes.append(face_fluxes(law, (1.0, last), *cells, peak)[1][0])
    assert np.ptp(fluxes) < 1e-7


@example(first=1e308, last=1e308)
@given(
    first=st.floats(-1e6, 1e6),
    last=st.floats(-1e6, 1e6) | st.sampled_from([np.nan, np.inf, 0.0, -0.0]),
)
def test_the_check_takes_only_heats_that_are_positive_and_finite(first, last):
    """2 end values pass exactly when both are positive and finite, so that every melt fraction
    between them has a positive heat."""
    pressure, ones = np.array([1e9, 2e9, 3e9]), np.ones(3)
    ends = np.array([1.0, first, 1.0]), np.array([1.0, last, 1.0])
    if first > 0.0 and 0.0 < last < np.inf:
        check_moving_melt_heat(pressure, *ends)
    else:
        with pytest.raises(ValueError, match='2 GPa'):
            check_moving_melt_heat(pressure, *ends)
    check_moving_melt_heat(pressure, ones, ones)


@given(
    value=st.none()
    | st.booleans()
    | st.integers()
    | st.floats()
    | st.text()
    | st.lists(st.sampled_from(SEPARATION_HEAT_MODES))
)
@pytest.mark.parametrize('config', [_EnergyParameters, EnergyConfig])
def test_the_setting_takes_only_its_2_words(config, value):
    """``separation_heat`` is ``'phase'`` or ``'interval'``; every other word or type is refused
    by name in both config classes and by the heat itself."""
    if value in SEPARATION_HEAT_MODES:
        assert config(**ENERGY, separation_heat=value).separation_heat == value
        return
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        config(**ENERGY, separation_heat=value)
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        heat_of_moving_melt(None, np.ones(1), value)


def test_the_default_is_the_heat_of_the_phase_change():
    """Both config classes and the JAX parameters default to ``'phase'``."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    for config in (_EnergyParameters, EnergyConfig):
        assert config(**ENERGY).separation_heat == 'phase'
    assert PhaseParams().separation_heat == 'phase'
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        PhaseParams(separation_heat='latent')


@pytest.mark.parametrize(
    ('cls', 'older'),
    [
        (_EnergyParameters, 'tidal_array'),
        (EnergyConfig, 'tidal_array'),
        (EntropyState, 'cmb_from_node_1'),
        ('PhaseParams', 'cmb_from_node_1'),
    ],
)
def test_the_setting_comes_after_the_older_arguments(cls, older):
    """A call that passes the older arguments by position keeps their meaning."""
    if cls == 'PhaseParams':
        pytest.importorskip('jax')
        from aragog.jax.phase import PhaseParams as cls
    names = list(inspect.signature(cls).parameters)
    assert names.index('separation_heat') > names.index(older)
