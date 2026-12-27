"""The setting ``energy.separation_heat``, the check of its 2 heats and the melt fraction of a face,
without EOS tables.

Module under test: ``aragog.separation`` (``check_separation_heat``, ``heat_of_moving_melt``,
``check_moving_melt_heat``, ``face_state``), the config classes and ``aragog.jax.phase.PhaseParams``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from aragog.config.energy import EnergyConfig
from aragog.parser import _EnergyParameters
from aragog.separation import (
    SEPARATION_HEAT_MODES,
    check_moving_melt_heat,
    face_state,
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


@given(x=st.tuples(*[st.floats(0.0, 1.0)] * 2), sign=st.sampled_from([1.0, -1.0]))
def test_the_melt_fraction_of_a_face_gives_its_flux(x, sign):
    """For any 2 cells and either sign of the law, the law at the returned melt fraction is the
    returned flux, and that melt fraction lies between the 2 cells."""

    def law(y):
        return sign * y**3 * (1.0 - y)

    below, above = (np.array([v]) for v in x)
    peak = peak_melt_fraction(law, 1)
    flux, at = face_state(law, below, above, peak)
    assert law(at)[0] == flux[0]
    assert min(x) - 1.5e-5 <= at[0] <= max(x) + 1.5e-5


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
