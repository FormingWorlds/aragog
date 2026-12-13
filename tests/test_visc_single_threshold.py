"""Single-phase step of the two-stage viscosity blend: the viscosity and ``visc_solid_weight``
switch from the solid to the liquid value above a melt fraction of 0.5 with the solid rheology
off and above ``phi_visc_single`` with it on, and the step shows only where the boundary
smoothing weight ``smth`` is below 1."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from aragog.rheology import SolidRheologyParams
from tests.conftest import EOS_DIR, entropy_eos_copy, entropy_eos_jax, needs_eos

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

VISC_SOLID, VISC_LIQUID = 1.0e21, 1.0e-1
LV_S, LV_L = np.log10(VISC_SOLID), np.log10(VISC_LIQUID)
PHI_RHEO, PHI_WIDTH = 0.4, 0.15
GPHI = np.array([0.05, 0.45, 0.55, 0.95])
PRESSURES = np.full(GPHI.size, 2.0e10)


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


def _expected_solid_weight(gphi, smw, threshold):
    """Closed form of ``visc_solid_weight``: tanh weight at PHI_RHEO, SPIDER smoothing weight,
    single-phase step to the liquid side above ``threshold``. Returns the weight and ``smth``."""
    w = 0.5 * (1.0 + np.tanh((gphi - PHI_RHEO) / PHI_WIDTH))
    smth = np.where(
        gphi > 0.5, 0.5 * (1.0 - np.tanh((gphi - 1.0) / smw)), 0.5 * (1.0 + np.tanh(gphi / smw))
    )
    return smth * (1.0 - w) + (1.0 - smth) * np.where(gphi > threshold, 0.0, 1.0), smth


def _expected_log10_viscosity(gphi, smw, threshold, lv_s=LV_S):
    w_s, smth = _expected_solid_weight(gphi, smw, threshold)
    return w_s * lv_s + (1.0 - w_s) * LV_L, smth


def _entropies(eos):
    S_sol = np.ravel(eos.solidus_entropy(PRESSURES))
    return S_sol + GPHI * (np.ravel(eos.liquidus_entropy(PRESSURES)) - S_sol)


def _numpy_evaluator(eos, smw, rheology, viscosity_solid=VISC_SOLID):
    ev = EntropyPhaseEvaluator(
        entropy_eos=eos,
        gravitational_acceleration=10.0,
        rheological_transition_melt_fraction=PHI_RHEO,
        rheological_transition_width=PHI_WIDTH,
        viscosity_solid=viscosity_solid,
        viscosity_liquid=VISC_LIQUID,
        matprop_smooth_width=smw,
        rheology=rheology,
    )
    ev.set_pressure(PRESSURES)
    ev.set_entropy(_entropies(eos))
    ev.update()
    return ev


def _jax_props(eos, smw, rheology, include_rheology=False):
    jnp = pytest.importorskip('jax.numpy')
    from aragog.jax.phase import PhaseParams, evaluate_phase

    params = PhaseParams(
        phi_rheo=PHI_RHEO,
        phi_width=PHI_WIDTH,
        viscosity_solid=VISC_SOLID,
        viscosity_liquid=VISC_LIQUID,
        matprop_smooth_width=smw,
        rheology=rheology,
    )
    P, S = jnp.asarray(PRESSURES), jnp.asarray(_entropies(eos))
    return evaluate_phase(
        entropy_eos_jax(EOS_DIR), params, P, S, include_rheology=include_rheology
    )


RHEOLOGY_OFF = pytest.mark.parametrize(
    'rheology',
    [None, SolidRheologyParams(enabled=False, phi_visc_single=0.3)],
    ids=['default', 'off-0.3'],
)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('smw', [0.2, 0.5])
@RHEOLOGY_OFF
def test_rheology_off_single_phase_step_at_half_melt(eos, smw, rheology):
    """With the rheology off, the viscosity and ``visc_solid_weight`` step at a melt fraction
    of 0.5 on both sides of it with ``smth`` below 1, also when ``phi_visc_single`` is set."""
    ev = _numpy_evaluator(eos, smw, rheology)
    np.testing.assert_allclose(np.ravel(ev.melt_fraction()), GPHI, rtol=0, atol=1e-9)
    expected, smth = _expected_log10_viscosity(GPHI, smw, 0.5)
    assert np.all(smth < 0.999), smth
    log_visc = np.log10(np.ravel(ev.viscosity()))
    np.testing.assert_allclose(log_visc, expected, rtol=0, atol=1e-9)

    # visc_solid_weight carries the same step: log10 eta = w_s log10 eta_s + (1 - w_s) log10 eta_l
    w_s = np.ravel(ev.visc_solid_weight())
    np.testing.assert_allclose(w_s * LV_S + (1.0 - w_s) * LV_L, log_visc, rtol=0, atol=1e-9)

    # Discrimination: a step at 0.4 or 0.6 moves the node on that side by more than 0.1 decade
    for threshold, node in ((0.4, 1), (0.6, 2)):
        shifted, _ = _expected_log10_viscosity(GPHI, smw, threshold)
        assert abs(shifted[node] - log_visc[node]) > 0.1


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('smw', [0.2, 0.5])
@pytest.mark.parametrize('threshold,node', [(0.3, 1), (0.7, 2)])
def test_rheology_on_single_phase_step_at_phi_visc_single_numpy(eos, smw, threshold, node):
    """With the rheology on, the numpy ``visc_solid_weight`` steps at ``phi_visc_single``, and
    the viscosity blends the Arrhenius solid viscosity ``eta_diff`` with that weight."""
    ev = _numpy_evaluator(
        eos, smw, SolidRheologyParams(enabled=True, phi_visc_single=threshold)
    )
    np.testing.assert_allclose(np.ravel(ev.melt_fraction()), GPHI, rtol=0, atol=1e-9)
    expected, smth = _expected_solid_weight(GPHI, smw, threshold)
    w_s = np.ravel(ev.visc_solid_weight())
    np.testing.assert_allclose(w_s, expected, rtol=0, atol=1e-9)
    # The node between threshold and 0.5 is on the other side of a step at 0.5
    assert abs(_expected_solid_weight(GPHI, smw, 0.5)[0][node] - w_s[node]) > 0.01

    lv_diff = np.log10(np.maximum(np.ravel(ev.eta_diff()), 1.0e-30))
    log_visc = np.log10(np.ravel(ev.viscosity()))
    np.testing.assert_allclose(log_visc, w_s * lv_diff + (1.0 - w_s) * LV_L, rtol=0, atol=1e-9)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('smw', [0.2, 0.5])
@pytest.mark.parametrize(
    'rheology,threshold',
    [
        (None, 0.5),
        (SolidRheologyParams(enabled=False, phi_visc_single=0.3), 0.5),
        (SolidRheologyParams(enabled=True, phi_visc_single=0.3), 0.3),
    ],
    ids=['default', 'off-0.3', 'on-0.3'],
)
def test_single_phase_step_jax(eos, smw, rheology, threshold):
    """The JAX ``evaluate_phase`` viscosity and ``visc_solid_weight`` step at 0.5 with the
    rheology off and at ``phi_visc_single`` with it on, where ``smth`` is below 1. The solid
    branch is the constant solid viscosity (``include_rheology=False``)."""
    props = _jax_props(eos, smw, rheology)
    np.testing.assert_allclose(np.asarray(props.melt_fraction), GPHI, rtol=0, atol=1e-9)
    expected, smth = _expected_log10_viscosity(GPHI, smw, threshold)
    np.testing.assert_allclose(np.asarray(props.smth), smth, rtol=0, atol=1e-9)
    assert np.all(smth < 0.999), smth
    log_visc = np.log10(np.asarray(props.viscosity))
    np.testing.assert_allclose(log_visc, expected, rtol=0, atol=1e-9)
    w_s = np.asarray(props.visc_solid_weight)
    np.testing.assert_allclose(w_s * LV_S + (1.0 - w_s) * LV_L, expected, rtol=0, atol=1e-9)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('threshold,node', [(0.3, 1), (0.7, 2)])
def test_rheology_on_single_phase_step_jax_with_solid_rheology(eos, threshold, node):
    """With ``include_rheology=True``, the JAX weight steps at ``phi_visc_single`` and the
    viscosity blends the Arrhenius solid viscosity ``eta_diff`` with that weight."""
    props = _jax_props(
        eos, 0.5, SolidRheologyParams(enabled=True, phi_visc_single=threshold), True
    )
    expected, _ = _expected_solid_weight(GPHI, 0.5, threshold)
    w_s = np.asarray(props.visc_solid_weight)
    np.testing.assert_allclose(w_s, expected, rtol=0, atol=1e-9)
    assert abs(_expected_solid_weight(GPHI, 0.5, 0.5)[0][node] - w_s[node]) > 0.01
    lv_diff = np.log10(np.asarray(props.eta_diff))
    log_visc = np.log10(np.asarray(props.viscosity))
    np.testing.assert_allclose(log_visc, w_s * lv_diff + (1.0 - w_s) * LV_L, rtol=0, atol=1e-9)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', ['numpy', 'jax'])
def test_node_at_the_threshold_is_on_the_solid_side(eos, path):
    """A node whose melt fraction equals ``phi_visc_single`` takes the solid single-phase value
    (strict ``>``), in the weight and in the viscosity."""
    smw, node = 0.5, 1
    if path == 'numpy':
        threshold = float(np.ravel(_numpy_evaluator(eos, smw, None).melt_fraction())[node])
        ev = _numpy_evaluator(
            eos, smw, SolidRheologyParams(enabled=True, phi_visc_single=threshold)
        )
        phi = np.ravel(ev.melt_fraction())
        w_s = np.ravel(ev.visc_solid_weight())
        lv_s = np.log10(np.maximum(np.ravel(ev.eta_diff()), 1.0e-30))
        log_visc = np.log10(np.ravel(ev.viscosity()))
    else:
        threshold = float(np.asarray(_jax_props(eos, smw, None).melt_fraction)[node])
        props = _jax_props(
            eos, smw, SolidRheologyParams(enabled=True, phi_visc_single=threshold)
        )
        phi = np.asarray(props.melt_fraction)
        w_s = np.asarray(props.visc_solid_weight)
        lv_s = np.full(GPHI.size, LV_S)
        log_visc = np.log10(np.asarray(props.viscosity))
    assert phi[node] == threshold
    expected, smth = _expected_solid_weight(phi, smw, threshold)
    assert 1.0 - smth[node] > 0.1, smth
    np.testing.assert_allclose(w_s, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(log_visc, w_s * lv_s + (1.0 - w_s) * LV_L, rtol=0, atol=1e-9)


@needs_eos
@pytest.mark.parametrize('viscosity_solid', [0.0, 1.0e-35])
def test_rheology_off_solid_viscosity_floor(eos, viscosity_solid):
    """With the rheology off, a solid viscosity below 1e-30 Pa s (0 included) is floored at
    1e-30 Pa s in the blend, so the viscosity stays finite."""
    ev = _numpy_evaluator(eos, 0.2, None, viscosity_solid=viscosity_solid)
    expected, _ = _expected_log10_viscosity(GPHI, 0.2, 0.5, lv_s=-30.0)
    np.testing.assert_allclose(np.log10(np.ravel(ev.viscosity())), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    'kwargs,threshold',
    [
        ({}, 0.5),
        ({'enabled': False, 'phi_visc_single': 0.3}, 0.5),
        ({'enabled': True, 'phi_visc_single': 0.3}, 0.3),
        ({'enabled': True, 'phi_visc_single': 0.7}, 0.7),
    ],
)
def test_visc_single_threshold_is_phi_visc_single_only_with_rheology(kwargs, threshold):
    """The one threshold is ``phi_visc_single`` with the rheology on and 0.5 with it off."""
    rheo = SolidRheologyParams(**kwargs)
    assert rheo.visc_single_threshold == threshold
    assert rheo.phi_visc_single == kwargs.get('phi_visc_single', 0.5)


@pytest.mark.parametrize('bad', [True, False, '0.3', None])
@pytest.mark.parametrize('enabled', [True, False])
def test_phi_visc_single_wrong_type_raises_type_error(bad, enabled):
    """A TOML boolean, a string or a missing value for ``phi_visc_single`` raises ``TypeError``
    with the rheology on and off."""
    with pytest.raises(TypeError, match='phi_visc_single must be a real number'):
        SolidRheologyParams(enabled=enabled, phi_visc_single=bad)
