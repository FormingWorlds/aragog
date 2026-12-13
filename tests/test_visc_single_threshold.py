"""Single-phase viscosity step of the two-stage viscosity blend with the solid rheology off:
the step sits at a melt fraction of 0.5 in the viscosity update and in ``visc_solid_weight``,
and it only shows where the boundary smoothing weight ``smth`` is below 1."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from aragog.rheology import SolidRheologyParams
from tests.conftest import EOS_DIR, entropy_eos_copy, entropy_eos_jax, needs_eos

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

VISC_SOLID, VISC_LIQUID = 1.0e21, 1.0e-1
PHI_RHEO, PHI_WIDTH = 0.4, 0.15
GPHI = np.array([0.05, 0.45, 0.55, 0.95])
PRESSURES = np.full(GPHI.size, 2.0e10)


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


def _expected_log10_viscosity(gphi, smw, threshold):
    """Closed form of the blend: tanh weight at PHI_RHEO, SPIDER smoothing weight, single step."""
    w = 0.5 * (1.0 + np.tanh((gphi - PHI_RHEO) / PHI_WIDTH))
    smth = np.where(
        gphi > 0.5, 0.5 * (1.0 - np.tanh((gphi - 1.0) / smw)), 0.5 * (1.0 + np.tanh(gphi / smw))
    )
    lv_s, lv_l = np.log10(VISC_SOLID), np.log10(VISC_LIQUID)
    single = np.where(gphi > threshold, lv_l, lv_s)
    return smth * ((1.0 - w) * lv_s + w * lv_l) + (1.0 - smth) * single, smth


RHEOLOGY_OFF = pytest.mark.parametrize(
    'rheology',
    [None, SolidRheologyParams(enabled=False, phi_visc_single=0.3)],
    ids=['default', 'off-0.3'],
)


def _entropies(eos):
    S_sol = np.ravel(eos.solidus_entropy(PRESSURES))
    return S_sol + GPHI * (np.ravel(eos.liquidus_entropy(PRESSURES)) - S_sol)


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('smw', [0.2, 0.5])
@RHEOLOGY_OFF
def test_rheology_off_single_phase_step_at_half_melt(eos, smw, rheology):
    """With the rheology off, the viscosity and ``visc_solid_weight`` step at a melt fraction
    of 0.5 on both sides of it with ``smth`` below 1, also when ``phi_visc_single`` is set."""
    ev = EntropyPhaseEvaluator(
        entropy_eos=eos,
        gravitational_acceleration=10.0,
        rheological_transition_melt_fraction=PHI_RHEO,
        rheological_transition_width=PHI_WIDTH,
        viscosity_solid=VISC_SOLID,
        viscosity_liquid=VISC_LIQUID,
        matprop_smooth_width=smw,
        rheology=rheology,
    )
    ev.set_pressure(PRESSURES)
    ev.set_entropy(_entropies(eos))
    ev.update()

    np.testing.assert_allclose(np.ravel(ev.melt_fraction()), GPHI, rtol=0, atol=1e-9)
    expected, smth = _expected_log10_viscosity(GPHI, smw, 0.5)
    assert np.all(smth < 0.999), smth
    log_visc = np.log10(np.ravel(ev.viscosity()))
    np.testing.assert_allclose(log_visc, expected, rtol=0, atol=1e-9)

    # visc_solid_weight carries the same step: log10 eta = w_s log10 eta_s + (1 - w_s) log10 eta_l
    w_s = np.ravel(ev.visc_solid_weight())
    lv_s, lv_l = np.log10(VISC_SOLID), np.log10(VISC_LIQUID)
    np.testing.assert_allclose(w_s * lv_s + (1.0 - w_s) * lv_l, log_visc, rtol=0, atol=1e-9)

    # Discrimination: a step at 0.4 or 0.6 moves the node on that side by more than 0.1 decade
    for threshold, node in ((0.4, 1), (0.6, 2)):
        shifted, _ = _expected_log10_viscosity(GPHI, smw, threshold)
        assert abs(shifted[node] - log_visc[node]) > 0.1


@needs_eos
@pytest.mark.physics_invariant
@RHEOLOGY_OFF
def test_rheology_off_single_phase_step_at_half_melt_jax(eos, rheology):
    """The JAX ``evaluate_phase`` viscosity and ``visc_solid_weight`` step at 0.5 with the
    rheology off, on both sides of it with ``smth`` below 1, also when ``phi_visc_single`` is set."""
    jnp = pytest.importorskip('jax.numpy')
    from aragog.jax.phase import PhaseParams, evaluate_phase

    smw = 0.5
    params = PhaseParams(
        phi_rheo=PHI_RHEO,
        phi_width=PHI_WIDTH,
        viscosity_solid=VISC_SOLID,
        viscosity_liquid=VISC_LIQUID,
        matprop_smooth_width=smw,
        rheology=rheology,
    )
    props = evaluate_phase(
        entropy_eos_jax(EOS_DIR), params, jnp.asarray(PRESSURES), jnp.asarray(_entropies(eos))
    )
    np.testing.assert_allclose(np.asarray(props.melt_fraction), GPHI, rtol=0, atol=1e-9)
    expected, _ = _expected_log10_viscosity(GPHI, smw, 0.5)
    log_visc = np.log10(np.asarray(props.viscosity))
    np.testing.assert_allclose(log_visc, expected, rtol=0, atol=1e-9)
    w_s = np.asarray(props.visc_solid_weight)
    lv_s, lv_l = np.log10(VISC_SOLID), np.log10(VISC_LIQUID)
    np.testing.assert_allclose(w_s * lv_s + (1.0 - w_s) * lv_l, expected, rtol=0, atol=1e-9)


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
    assert rheo.visc_single_threshold == pytest.approx(threshold, abs=0.0)
    assert rheo.phi_visc_single == pytest.approx(kwargs.get('phi_visc_single', 0.5), abs=0.0)


@pytest.mark.parametrize('enabled,expected', [(True, 0.0), (False, 1.0)])
def test_const_properties_porosity_follows_the_rheology(enabled, expected):
    """Under ``const_properties`` the porosity is 0 with the rheology on and 1 with it off, and the
    relative velocity is 0 in both cases."""
    ev = EntropyPhaseEvaluator(
        entropy_eos=None,
        gravitational_acceleration=10.0,
        const_properties=True,
        rheology=SolidRheologyParams(enabled=enabled),
    )
    ev.set_pressure(np.array([1.0e9, 2.0e10, 5.0e10]))
    ev.set_entropy(np.array([2900.0, 3000.0, 3100.0]))
    ev.update()
    np.testing.assert_array_equal(ev.porosity(), np.full(3, expected))
    np.testing.assert_array_equal(ev.relative_velocity(), np.zeros(3))
