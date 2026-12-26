"""Viscosity of the melt from pressure and temperature: the law, its range, and the option.

The law is the fit ``ln eta = A(P) + B(P) 1000 / (T - 1000 K)`` of
``aragog.rheology_melt.log10_melt_viscosity`` for liquid MgSiO3. These tests check its values and
its range, that the phase evaluators of both codes use it wherever they used the constant
viscosity of the liquid, and what the option ``melt_viscosity`` accepts.

Module under test: ``aragog.rheology_melt``, ``aragog.eos.entropy_phase``, ``aragog.jax.phase``.
Physics context: ../docs/Explanations/melt_viscosity.md.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip('jax')
hypothesis = pytest.importorskip('hypothesis')

import jax.numpy as jnp  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from aragog.config.phases import MixedPhaseConfig  # noqa: E402
from aragog.eos.entropy_phase import EntropyPhaseEvaluator  # noqa: E402
from aragog.jax.phase import (  # noqa: E402
    PhaseParams,
    blend_viscosity_with_solid_jax,
    relative_velocity,
)
from aragog.parser import _PhaseMixedParameters  # noqa: E402
from aragog.rheology_melt import (  # noqa: E402
    DATA_PRESSURE_MAX,
    TEMPERATURE_MIN,
    log10_melt_viscosity,
)
from tests.test_separation_viscosity_config import (  # noqa: E402
    _build_solver_params,
    _StubJaxEOS,
    _StubPhaseBoundaryEOS,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

# P [GPa], T [K], viscosity [Pa s], worked out by hand from the coefficients of the law
HAND_VALUES = (
    (0.0, 2000.0, 0.17920),
    (0.0, 2500.0, 0.021152),
    (25.0, 3834.0, 0.0076010),
    (135.0, 5944.0, 0.013666),
    (1000.0, 10000.0, 0.032451),
)
PRESSURES = st.floats(0.0, 5.0e12)  # [Pa]
TEMPERATURES = st.floats(TEMPERATURE_MIN, 3.0e4)  # [K]
MIXED = dict(
    latent_heat_of_fusion=4.0e5,
    rheological_transition_melt_fraction=0.4,
    rheological_transition_width=0.15,
    solidus='solidus.dat',
    liquidus='liquidus.dat',
    phase='mixed',
    phase_transition_width=0.01,
    grain_size=1.0e-3,
)


def _evaluator(phi, temperature, pressure, smth=1.0, **kwargs):
    """A NumPy phase evaluator at a given melt fraction, temperature [K] and pressure [Pa]."""
    ev = EntropyPhaseEvaluator(_StubPhaseBoundaryEOS(), 10.0, viscosity_liquid=100.0, **kwargs)
    shape = np.broadcast(phi, temperature, pressure, smth).shape or (1,)
    ev.set_pressure(np.broadcast_to(pressure, shape))
    ev._temperature = np.broadcast_to(np.asarray(temperature, float), shape)
    ev._melt_fraction = np.broadcast_to(np.asarray(phi, float), shape)
    ev._smth_val = np.broadcast_to(np.asarray(smth, float), shape)
    ev._density = np.full(shape, 4000.0)
    return ev


@pytest.mark.physics_invariant
@pytest.mark.parametrize('pressure, temperature, viscosity', HAND_VALUES)
def test_the_law_gives_the_values_of_a_hand_calculation(pressure, temperature, viscosity):
    """The viscosity equals 5 hand-calculated values to 5 digits. A pressure read in GPa in place
    of Pa, or a natural logarithm returned in place of the decimal one, misses them."""
    value = 10.0 ** log10_melt_viscosity(temperature, pressure * 1e9)
    assert value == pytest.approx(viscosity, rel=5e-5)
    if pressure > 0.0:
        assert 10.0 ** log10_melt_viscosity(temperature, pressure) != pytest.approx(
            viscosity, rel=0.1
        )


@pytest.mark.physics_invariant
@given(pressure=PRESSURES, temperature=TEMPERATURES, step=st.floats(1.0, 1.0e3))
@settings(deadline=None, max_examples=300)
def test_a_hotter_melt_is_always_thinner(pressure, temperature, step):
    """At each pressure up to 5000 GPa the viscosity is finite and above 0, and it falls when the
    temperature rises."""
    cold, hot = log10_melt_viscosity(np.array([temperature, temperature + step]), pressure)
    assert np.isfinite(cold) and np.isfinite(hot)
    assert 10.0**hot > 0.0
    assert hot < cold


@pytest.mark.physics_invariant
@given(pressure=PRESSURES, temperature=TEMPERATURES)
@settings(deadline=None, max_examples=300)
def test_both_codes_give_the_same_viscosity(pressure, temperature):
    """NumPy and JAX agree to 1e-12 in the decimal logarithm of the viscosity, for scalars and for
    a column of nodes."""
    numpy_value = log10_melt_viscosity(temperature, pressure)
    assert float(log10_melt_viscosity(temperature, pressure, xp=jnp)) == pytest.approx(
        numpy_value, abs=1e-12
    )
    column = log10_melt_viscosity(np.full(3, temperature), np.full(3, pressure))
    np.testing.assert_array_equal(column, np.full(3, numpy_value))


@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
@given(cold=st.floats(-1.0e4, TEMPERATURE_MIN), below=st.floats(-1.0e12, 0.0))
@settings(deadline=None, max_examples=100)
def test_values_outside_the_range_are_held_at_its_edge(xp, cold, below):
    """Below 1400 K the law keeps its value at 1400 K, although it has a pole at 1000 K, and a
    pressure below 0 counts as 0. The held value at 0 GPa is near 2.7e3 Pa s."""
    edge = log10_melt_viscosity(TEMPERATURE_MIN, 2.0e9)
    assert float(log10_melt_viscosity(cold, 2.0e9, xp=xp)) == pytest.approx(edge, abs=1e-12)
    surface = log10_melt_viscosity(2000.0, 0.0)
    assert float(log10_melt_viscosity(2000.0, below, xp=xp)) == pytest.approx(
        surface, abs=1e-12
    )
    assert 10.0 ** log10_melt_viscosity(1000.0, 0.0) == pytest.approx(2.7e3, rel=0.05)


@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
def test_a_value_that_is_not_a_number_is_not_hidden(xp):
    """NaN in the temperature or the pressure gives NaN, not the value at the edge of the range,
    and leaves the other nodes as they are."""
    nan = float('nan')
    out = np.asarray(
        log10_melt_viscosity(
            xp.asarray([nan, 2500.0, 2500.0]), xp.asarray([1e9, nan, 1e9]), xp=xp
        )
    )
    np.testing.assert_array_equal(np.isnan(out), [True, True, False])
    assert out[2] == pytest.approx(log10_melt_viscosity(2500.0, 1e9), abs=1e-12)


@pytest.mark.physics_invariant
@given(
    phi=st.floats(0.0, 1.0),
    smth=st.floats(0.0, 1.0),
    temperature=st.floats(300.0, 8000.0),
    pressure=st.floats(0.0, 1.5e11),
    log10_solid=st.floats(15.0, 30.0),
)
@settings(deadline=None, max_examples=200)
def test_the_blend_of_melt_and_solid_uses_the_viscosity_at_the_node(
    phi, smth, temperature, pressure, log10_solid
):
    """With the law, the blend equals the one of a constant that has the value of the law at the
    pressure and temperature of the node, in both codes; the configured constant has no effect."""
    law = _evaluator(phi, temperature, pressure, smth, melt_viscosity='mgsio3')
    at_node = 10.0 ** log10_melt_viscosity(temperature, pressure)
    fixed = _evaluator(phi, temperature, pressure, smth)
    fixed._visc_liquid = at_node
    expected = fixed.blend_viscosity_with_solid(10.0**log10_solid)
    value = law.blend_viscosity_with_solid(10.0**log10_solid)
    np.testing.assert_allclose(value, expected, rtol=1e-11)
    in_jax = blend_viscosity_with_solid_jax(
        jnp.asarray(phi),
        jnp.asarray(smth),
        log10_solid,
        log10_melt_viscosity(jnp.asarray(temperature), jnp.asarray(pressure), xp=jnp),
        PhaseParams(viscosity_liquid=100.0, melt_viscosity='mgsio3'),
    )
    np.testing.assert_allclose(np.ravel(in_jax), np.ravel(expected), rtol=1e-11)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drag', ['melt', 'mixture'])
def test_the_separation_drag_follows_the_law(drag):
    """The speed of the melt goes as 1 over the drag viscosity of the node. With drag 'melt' that
    is the law, so 2 nodes of different temperature have different speeds; the constant of
    100 Pa s would give the same."""
    temperature, pressure = np.array([2000.0, 3000.0]), np.array([1.0e9, 1.0e9])
    ev = _evaluator(
        0.5, temperature, pressure, melt_viscosity='mgsio3', separation_viscosity=drag
    )
    ev._viscosity_val = np.array([1.0e3, 1.0e3])
    log10_melt = log10_melt_viscosity(temperature, pressure)
    speed = np.asarray(ev.relative_velocity())
    ratio = 10.0 ** (log10_melt[0] - log10_melt[1]) if drag == 'melt' else 1.0
    assert speed[1] / speed[0] == pytest.approx(ratio, rel=1e-10)
    in_jax = relative_velocity(
        _StubJaxEOS(),
        PhaseParams(viscosity_liquid=100.0, melt_viscosity='mgsio3', separation_viscosity=drag),
        P=jnp.asarray(pressure),
        density=jnp.full(2, 4000.0),
        melt_fraction=jnp.full(2, 0.5),
        gravity=10.0,
        viscosity=jnp.full(2, 1.0e3),
        log10_visc_melt=jnp.asarray(log10_melt),
    )
    np.testing.assert_allclose(np.asarray(in_jax), speed, rtol=1e-10)
    assert speed[0] > 0.0


def _sites():
    """Each place that takes the option, as a function of its value."""
    config = {k: v for k, v in MIXED.items()}
    return {
        'evaluator': lambda v: EntropyPhaseEvaluator(None, 10.0, melt_viscosity=v),
        'jax parameters': lambda v: PhaseParams(melt_viscosity=v),
        'parser': lambda v: _PhaseMixedParameters(**config, melt_viscosity=v),
        'configuration class': lambda v: MixedPhaseConfig(**config, melt_viscosity=v),
    }


@pytest.mark.parametrize('site', _sites())
@given(
    value=st.one_of(
        st.text(max_size=12),
        st.booleans(),
        st.none(),
        st.integers(),
        st.floats(),
        st.binary(max_size=3),
        st.lists(st.just('mgsio3'), max_size=2),
    ).filter(lambda v: v not in ('constant', 'mgsio3'))
)
@settings(deadline=None, max_examples=60)
def test_every_other_value_of_the_option_is_refused(site, value):
    """Each place that takes ``melt_viscosity`` refuses a value that is not 'constant' or
    'mgsio3', and names the option."""
    with pytest.raises(ValueError, match='melt_viscosity'):
        _sites()[site](value)


@pytest.mark.parametrize('site', _sites())
def test_both_values_of_the_option_are_accepted_and_the_constant_is_the_default(site):
    """'constant' and 'mgsio3' pass at each place, and without the option it is 'constant'."""
    build = _sites()[site]

    def stored(built):
        return getattr(built, 'melt_viscosity', None) or built._melt_viscosity

    assert [stored(build(v)) for v in ('constant', 'mgsio3')] == ['constant', 'mgsio3']
    default = {
        'evaluator': lambda: EntropyPhaseEvaluator(None, 10.0),
        'jax parameters': PhaseParams,
        'parser': lambda: _PhaseMixedParameters(**MIXED),
        'configuration class': lambda: MixedPhaseConfig(**MIXED),
    }[site]()
    assert stored(default) == 'constant'


@pytest.mark.parametrize('site', ['evaluator', 'parser', 'configuration class'])
def test_the_law_is_refused_with_constant_properties(site):
    """With ``const_properties`` the viscosity is ``const_log10visc``, so the law would have no
    effect: the pair is refused. Each of the 2 settings alone passes."""
    build = {
        'evaluator': lambda **kw: EntropyPhaseEvaluator(None, 10.0, **kw),
        'parser': lambda **kw: _PhaseMixedParameters(**MIXED, **kw),
        'configuration class': lambda **kw: MixedPhaseConfig(**MIXED, **kw),
    }[site]
    with pytest.raises(ValueError, match='const_properties'):
        build(const_properties=True, melt_viscosity='mgsio3')
    for alone in ({'const_properties': True}, {'melt_viscosity': 'mgsio3'}):
        build(**alone)


@pytest.mark.parametrize('mode', ['constant', 'mgsio3'])
def test_the_jax_parameters_take_the_option_from_the_configuration(mode):
    """``PhaseParams.from_parameters`` copies the option, so both codes use the same law."""
    parameters = _build_solver_params(None)
    parameters.phase_mixed = replace(
        parameters.phase_mixed, const_properties=False, melt_viscosity=mode
    )
    params = PhaseParams.from_parameters(parameters)
    assert params.melt_viscosity == mode
    assert float(params.log10_visc_liquid) == pytest.approx(1.0)


@pytest.mark.parametrize('top, warns', [(1.0, False), (1.0001, True)])
def test_a_mantle_above_the_pressure_of_the_data_gives_a_warning(caplog, top, warns):
    """The simulated states end at 1160 GPa: a mesh that goes deeper logs a warning with its
    pressure, and only with the law."""
    from aragog.solver.entropy_solver import warn_melt_viscosity_range

    pressure = np.array([1.0e9, top * DATA_PRESSURE_MAX])
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        warn_melt_viscosity_range('constant', pressure)
        assert caplog.text == ''
        warn_melt_viscosity_range('mgsio3', pressure)
    assert ('1160 GPa' in caplog.text) is warns
