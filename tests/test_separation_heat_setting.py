"""The setting ``energy.separation_heat``, the check of its 2 heats and the heat flux of a face,
without EOS tables.

Module under test: ``aragog.separation`` (``check_separation_heat``, ``heat_of_moving_melt``,
``check_moving_melt_heat``, ``heat_flux_law``), the config classes and ``aragog.jax.phase.PhaseParams``.
Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

import importlib.resources
import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from aragog.config.energy import EnergyConfig
from aragog.parser import Parameters, _EnergyParameters
from aragog.separation import (
    SEPARATION_HEAT_MODES,
    check_moving_melt_heat,
    face_flux,
    heat_flux_law,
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


def _between(law, peak, below, above):
    """The flux of a law with 1 peak between 2 cells: its smallest value between their melt
    fractions where the melt fraction rises upward, its largest value where it falls."""
    values = [law(x) for x in (below, above)]
    if min(below, above) < peak < max(below, above):
        values.append(law(peak))
    return min(values) if below <= above else max(values)


@pytest.mark.physics_invariant
@given(
    cells=st.tuples(MELT, MELT) | MELT.map(lambda x: (x, x)),
    last=st.floats(0.01, 100.0),
    sign=st.sampled_from([1.0, -1.0]),
)
@example(cells=(0.73509, 0.73509), last=0.75, sign=1.0)
@example(cells=(0.60299, 0.60299), last=0.01, sign=-1.0)
@example(cells=(0.7, 0.796), last=0.8, sign=1.0)
def test_the_heat_flux_is_the_extremum_of_the_heat_law_between_the_cells(cells, last, sign):
    """For the mass flux ``x^3 (1 - x)`` of either sign and a heat that goes from 1 at the solidus
    to ``last`` at the liquidus, the flux between any 2 cells is the extremum of the product, with
    its peak from the quadratic of its slope, to 1e-8. So 2 equal cells carry the mass flux times
    their heat, and in all cases 1 kg carries a heat between those of the 2 cells."""

    def mass(x):
        return sign * x**3 * (1.0 - x)

    law, below, above = heat_flux_law(mass, 1.0, last), *(np.array([x]) for x in cells)
    heat = face_flux(law, below, above, peak_melt_fraction(law, 1))[0]
    roots = np.roots([-5.0 * (last - 1.0), 4.0 * (last - 2.0), 3.0])
    peak = next(x for x in np.sort(roots.real) if 0.0 < x < 1.0)
    assert heat == pytest.approx(_between(law, peak, *cells), rel=1e-8, abs=0.0)
    size = abs(_between(mass, 0.75, *cells))
    low, high = sorted(1.0 + x * (last - 1.0) for x in cells)
    assert low * size * (1.0 - 1e-8) <= abs(heat) <= high * size * (1.0 + 1e-8)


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


def test_the_check_names_the_first_face_without_a_heat():
    """With 2 faces at fault the message gives the pressure and the heats of the lower one."""
    pressure, last = np.array([3e9, 2e9, 1e9]), np.ones(3)
    with pytest.raises(ValueError, match=r'got -1 J/kg .* 1 J/kg .* 2 GPa \(2 such faces\)'):
        check_moving_melt_heat(pressure, np.array([1.0, -1.0, -5.0]), last)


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
    by name in both config classes, by the numpy state and by the heat itself."""
    if value in SEPARATION_HEAT_MODES:
        assert config(**ENERGY, separation_heat=value).separation_heat == value
        return
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        config(**ENERGY, separation_heat=value)
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        heat_of_moving_melt(None, np.ones(1), value)
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        EntropyState(MagicMock(), None, None, separation_heat=value)


@pytest.mark.parametrize(('gap', 'ends'), [(800.0, (1.1e6, 1.4e6)), (-800.0, (-2.1e6, -2.6e6))])
def test_the_heat_has_the_sign_of_the_entropy_of_melting(gap, ends):
    """T dS less the heat that warms the phase over the 500 K of the mush, by hand: 2000 K x 800
    J/kg/K - 500 K x 1000 J/kg/K at the solidus. A melt with less entropy than the crystals gives
    a negative heat, which the check refuses."""
    values = {
        ('temperature', 'solid'): 2000.0,
        ('temperature', 'melt'): 2500.0,
        ('heat_capacity', 'solid'): 1000.0,
        ('heat_capacity', 'melt'): 1200.0,
    }
    pressure = np.array([2e10])
    eos = SimpleNamespace(
        solidus_entropy=lambda p: 3000.0 + 0.0 * p,
        liquidus_entropy=lambda p: 3000.0 + gap + 0.0 * p,
        _lookup_at_phase_boundary=lambda name, p, phase: values[name, phase] + 0.0 * p,
    )
    heats = heat_of_moving_melt(eos, pressure, 'phase')
    np.testing.assert_allclose(np.ravel(heats), ends, rtol=1e-12)
    if gap < 0.0:
        with pytest.raises(ValueError, match='positive and finite'):
            check_moving_melt_heat(pressure, *heats)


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


def _verification_tool(name):
    """Import a script of ``tools/verification`` as a module."""
    path = Path(__file__).resolve().parents[1] / 'tools' / 'verification' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


def test_the_reference_tool_keeps_the_heat_of_the_whole_interval():
    """The stored fluxes without rheology hold the heat of the whole interval: the tool sets it in
    the numpy parameters and hands the setting of the solver to the JAX parameters."""
    pytest.importorskip('jax')
    tool = _verification_tool('generate_rheology_off_reference')
    cfg = importlib.resources.files('aragog').joinpath('cfg/abe_solid.toml')
    with importlib.resources.as_file(cfg) as path:
        parameters = Parameters.from_file(path)
    assert parameters.energy.separation_heat == 'phase'
    parameters.energy = tool._hard_switch(parameters.energy)
    assert parameters.energy.separation_heat == 'interval'
    assert tool._phase_params(parameters).separation_heat == 'interval'


def test_the_spider_runs_carry_the_heat_of_the_whole_interval(monkeypatch):
    """Aragog runs that are compared with SPIDER use the heat of SPIDER, with separation on or off."""
    pytest.importorskip('matplotlib')
    monkeypatch.setattr(sys, 'path', list(sys.path))  # the script adds its source folder
    monkeypatch.setattr(
        Path, 'mkdir', lambda *args, **kwargs: None
    )  # the script makes a folder
    tool = _verification_tool('run_spider_parity_qrs')
    for name in ('entropy.EntropyEOS', 'entropy_phase.EntropyPhaseEvaluator'):
        monkeypatch.setattr(f'aragog.eos.{name}', MagicMock())
    settings = []

    def stop(**kwargs):
        settings.append((kwargs['gravitational_separation'], kwargs['separation_heat']))
        raise InterruptedError

    monkeypatch.setattr('aragog.solver.entropy_state.EntropyState', stop)
    for separation in (True, False):
        with pytest.raises(InterruptedError):
            tool.run_aragog('S', 6.371e6, 3.48e6, 9.81, 1.0, grav_sep=separation)
    assert settings == [(True, 'interval'), (False, 'interval')]
