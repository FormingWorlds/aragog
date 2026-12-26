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
from functools import partial

import numpy as np
import pytest

pytest.importorskip('jax')
hypothesis = pytest.importorskip('hypothesis')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from aragog import rheology_melt  # noqa: E402
from aragog.config.phases import MixedPhaseConfig  # noqa: E402
from aragog.eos.entropy_phase import EntropyPhaseEvaluator  # noqa: E402
from aragog.jax.phase import (  # noqa: E402
    PhaseParams,
    blend_viscosity_with_solid_jax,
    evaluate_phase,
    relative_velocity,
)
from aragog.parser import _PhaseMixedParameters  # noqa: E402
from aragog.rheology_melt import (  # noqa: E402
    TEMPERATURE_MIN,
    log10_melt_viscosity,
)
from tests.conftest import (  # noqa: E402
    EOS_DIR,
    entropy_eos_copy,
    entropy_eos_jax,
    needs_eos,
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
    (1.0, 2000.0, 0.12138),
    (3.0, 2000.0, 0.091122),
    (6.0, 2000.0, 0.11181),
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


def _evaluator(phi, temperature, pressure, smth=1.0, *, viscosity_liquid=100.0, **kwargs):
    """A NumPy phase evaluator at a given melt fraction, temperature [K] and pressure [Pa]."""
    ev = EntropyPhaseEvaluator(
        _StubPhaseBoundaryEOS(), 10.0, viscosity_liquid=viscosity_liquid, **kwargs
    )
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
    """The viscosity equals 8 hand-calculated values to 5 digits; at 2000 K it falls to 3 GPa and
    rises after. A pressure read in GPa in place of Pa, or a natural logarithm returned in place
    of the decimal one, misses them."""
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
@given(column=st.lists(st.tuples(TEMPERATURES, PRESSURES), min_size=2, max_size=5))
@settings(deadline=None, max_examples=300)
def test_both_codes_give_the_same_viscosity(column):
    """NumPy and JAX agree to 1e-12 in the decimal logarithm of the viscosity for a column of
    nodes with different temperatures and pressures, and each node has the value of a scalar
    call."""
    T, P = np.array(column).T
    in_numpy = log10_melt_viscosity(T, P)
    in_jax = log10_melt_viscosity(jnp.asarray(T), jnp.asarray(P), xp=jnp)
    np.testing.assert_allclose(np.asarray(in_jax), in_numpy, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(
        [log10_melt_viscosity(t, p) for t, p in column], in_numpy, rtol=0.0, atol=1e-12
    )


def test_jax_with_single_precision_is_refused():
    """Without 64-bit arithmetic JAX would miss the NumPy value by 1e-7 or more, so the law
    refuses it; NumPy needs no such setting."""
    before = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', False)
    try:
        with pytest.raises(RuntimeError, match='64-bit'):
            log10_melt_viscosity(3000.0, 0.0, xp=jnp)
        assert 10.0 ** log10_melt_viscosity(3000.0, 0.0) == pytest.approx(0.0072673, rel=5e-5)
    finally:
        jax.config.update('jax_enable_x64', before)


@pytest.mark.physics_invariant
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


@pytest.mark.physics_invariant
@pytest.mark.parametrize('temperature', [300.0, 1000.0, 1399.0, 1400.0, 1401.0])
@pytest.mark.parametrize('pressure', [-1.0e9, 0.0, 1.0e9])
def test_the_slopes_stay_finite_at_the_edge_of_the_range(temperature, pressure):
    """JAX derives finite slopes in temperature and pressure at the edge of the range and outside
    of it, also at the pole of 1000 K: the solver takes them at the cold solid nodes too. The
    slope in temperature is 0 below 1400 K and negative above."""
    slopes = jax.grad(partial(log10_melt_viscosity, xp=jnp), (0, 1))(temperature, pressure)
    assert np.all(np.isfinite(slopes))
    assert (slopes[0] == 0.0) if temperature < 1400.0 else (slopes[0] < 0.0)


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
    fixed = _evaluator(phi, temperature, pressure, smth, viscosity_liquid=at_node)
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


def test_the_law_needs_the_viscosity_of_the_node_in_the_separation_speed():
    """With the law, a separation speed without the viscosity of the melt at the nodes is refused:
    the constant of the configuration would give a speed that is wrong by orders of magnitude.
    With 'constant' the argument stays optional and gives the same speed."""
    node = dict(
        P=jnp.full(2, 1.0e9),
        density=jnp.full(2, 4000.0),
        melt_fraction=jnp.full(2, 0.5),
        gravity=10.0,
        viscosity=jnp.full(2, 1.0e3),
    )
    with pytest.raises(ValueError, match='log10_visc_melt'):
        relative_velocity(_StubJaxEOS(), PhaseParams(melt_viscosity='mgsio3'), **node)
    constant = PhaseParams(viscosity_liquid=100.0)
    speed = relative_velocity(_StubJaxEOS(), constant, **node)
    np.testing.assert_array_equal(
        speed, relative_velocity(_StubJaxEOS(), constant, **node, log10_visc_melt=2.0)
    )
    assert np.all(np.asarray(speed) > 0.0)


@needs_eos
@pytest.mark.physics_invariant
def test_a_registered_law_acts_in_both_codes(monkeypatch):
    """A law that joins ``MELT_VISCOSITY_LAWS`` sets the viscosity of clear melt in the NumPy and
    in the JAX evaluator. Here it is 7 Pa s everywhere, which is neither the constant nor MgSiO3."""
    monkeypatch.setitem(
        rheology_melt.MELT_VISCOSITY_LAWS,
        'seven',
        lambda temperature, pressure, xp=np: xp.full_like(temperature, np.log10(7.0)),
    )
    eos = entropy_eos_copy(EOS_DIR)
    P = np.full(2, 5.0e10)
    S = np.asarray(eos.liquidus_entropy(P)) + np.array([300.0, 400.0])
    ev = EntropyPhaseEvaluator(eos, 10.0, viscosity_liquid=100.0, melt_viscosity='seven')
    ev.set_pressure(P)
    ev.set_entropy(S)
    ev.update()
    np.testing.assert_allclose(ev.viscosity(), 7.0, rtol=1e-10)
    params = PhaseParams(viscosity_liquid=100.0, melt_viscosity='seven')
    in_jax = evaluate_phase(entropy_eos_jax(), params, jnp.asarray(P), jnp.asarray(S))
    np.testing.assert_allclose(np.asarray(in_jax.viscosity), 7.0, rtol=1e-10)


# Each place that takes the option; the evaluator keeps it in a private attribute.
SITES = {
    'evaluator': partial(EntropyPhaseEvaluator, None, 10.0),
    'jax parameters': PhaseParams,
    'parser': partial(_PhaseMixedParameters, **MIXED),
    'configuration class': partial(MixedPhaseConfig, **MIXED),
}


@pytest.mark.parametrize('site', SITES)
@given(
    value=st.one_of(
        st.text(max_size=12),
        st.booleans(),
        st.none(),
        st.integers(),
        st.floats(),
        st.binary(max_size=3),
        st.lists(st.just('mgsio3'), max_size=2),
        st.lists(st.sampled_from(['constant', 'mgsio3']), max_size=2).map(np.array),
        st.sampled_from(['constant', 'mgsio3']).map(np.array),
    ).filter(lambda v: not isinstance(v, str) or v not in ('constant', 'mgsio3'))
)
@settings(deadline=None, max_examples=60)
def test_every_other_value_of_the_option_is_refused(site, value):
    """Each place that takes ``melt_viscosity`` refuses a value that is not the string 'constant'
    or 'mgsio3', and names the option. An array that holds one of the 2 strings is refused too:
    it can change after JAX has compiled the solver with it."""
    with pytest.raises(ValueError, match='melt_viscosity'):
        SITES[site](melt_viscosity=value)


@pytest.mark.parametrize('site', SITES)
def test_both_values_of_the_option_are_accepted_and_the_constant_is_the_default(site):
    """'constant' and 'mgsio3' pass at each place, and without the option it is 'constant'."""
    name = '_melt_viscosity' if site == 'evaluator' else 'melt_viscosity'
    for mode in ('constant', 'mgsio3'):
        assert getattr(SITES[site](melt_viscosity=mode), name) == mode
    assert getattr(SITES[site](), name) == 'constant'


@pytest.mark.parametrize('site', ['evaluator', 'parser', 'configuration class'])
def test_the_law_is_refused_with_constant_properties(site):
    """With ``const_properties`` the viscosity is ``const_log10visc``, so the law would have no
    effect: the pair is refused. Each of the 2 settings alone passes."""
    with pytest.raises(ValueError, match='const_properties'):
        SITES[site](const_properties=True, melt_viscosity='mgsio3')
    for alone in ({'const_properties': True}, {'melt_viscosity': 'mgsio3'}):
        SITES[site](**alone)


def test_an_override_of_the_jax_parameters_meets_the_same_check():
    """``PhaseParams.from_parameters`` refuses the law as an override on a configuration with
    constant properties, and accepts it without them."""
    parameters = _build_solver_params(None)
    parameters.phase_mixed = replace(parameters.phase_mixed, const_properties=True)
    with pytest.raises(ValueError, match='const_properties'):
        PhaseParams.from_parameters(parameters, melt_viscosity='mgsio3')
    parameters.phase_mixed = replace(parameters.phase_mixed, const_properties=False)
    assert PhaseParams.from_parameters(parameters, melt_viscosity='mgsio3').melt_viscosity == (
        'mgsio3'
    )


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


@pytest.mark.parametrize(
    'top, warns',
    [(1160.784e9, False), (np.nextafter(1160.784e9, np.inf), True), (1161.0e9, True)],
)
def test_a_mantle_above_the_pressure_of_the_data_gives_a_warning(caplog, top, warns):
    """The simulated states end at 1160.784 GPa: a mesh that goes deeper logs a warning with that
    limit and its own pressure. A constant and a law without these data log nothing."""
    from aragog.solver.entropy_solver import warn_melt_viscosity_range

    pressure = np.array([1.0e9, top])
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        for other in ('constant', 'seven'):
            warn_melt_viscosity_range(other, pressure)
        assert caplog.text == ''
        warn_melt_viscosity_range('mgsio3', pressure)
    if warns:
        assert 'up to 1160.784 GPa' in caplog.text
        assert f'exceeds this limit by {top - 1160.784e9:.6g} Pa' in caplog.text
    else:
        assert caplog.text == ''
