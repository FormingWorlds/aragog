"""Single-phase viscosity step of the two-stage viscosity blend with the solid rheology off:
the step sits at a melt fraction of 0.5 in the viscosity update and in ``visc_solid_weight``,
and it only shows where the boundary smoothing weight ``smth`` is below 1."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from aragog.rheology import SolidRheologyParams
from tests.conftest import EOS_DIR, entropy_eos_copy, entropy_eos_jax, needs_eos

pytest.importorskip('hypothesis')
from hypothesis import example, given  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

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
    props = evaluate_phase(entropy_eos_jax(EOS_DIR), params, P, S, include_rheology=False)
    np.testing.assert_allclose(np.asarray(props.melt_fraction), GPHI, rtol=0, atol=1e-9)
    expected, smth = _expected_log10_viscosity(GPHI, smw, threshold)
    np.testing.assert_allclose(np.asarray(props.smth), smth, rtol=0, atol=1e-9)
    assert np.all(smth < 0.999), smth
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
    assert rheo.visc_single_threshold == threshold
    assert rheo.phi_visc_single == kwargs.get('phi_visc_single', 0.5)


@given(phi=st.floats(min_value=0.0, max_value=1.0, exclude_min=True, exclude_max=True))
def test_visc_single_threshold_over_the_valid_range(phi):
    """Over the open range (0, 1), the threshold is 0.5 with the rheology off for every
    ``phi_visc_single`` and equals it with the rheology on."""
    assert SolidRheologyParams(enabled=False, phi_visc_single=phi).visc_single_threshold == 0.5
    assert SolidRheologyParams(enabled=True, phi_visc_single=phi).visc_single_threshold == phi


@given(
    bad=st.one_of(
        st.floats(max_value=0.0),
        st.floats(min_value=1.0),
        st.sampled_from([float('nan'), float('inf'), -float('inf')]),
    ),
    enabled=st.booleans(),
)
@example(bad=0.0, enabled=False)
@example(bad=1.0, enabled=False)
@example(bad=0.0, enabled=True)
@example(bad=1.0, enabled=True)
def test_phi_visc_single_range_is_checked_with_the_rheology_on_and_off(bad, enabled):
    """A ``phi_visc_single`` at or outside the limits of (0, 1), NaN or infinite raises
    ``ValueError`` whether the rheology is on or off."""
    with pytest.raises(ValueError, match='phi_visc_single must be in'):
        SolidRheologyParams(enabled=enabled, phi_visc_single=bad)


@pytest.mark.parametrize('bad', [True, False, '0.3', None])
@pytest.mark.parametrize('enabled', [True, False])
def test_phi_visc_single_wrong_type_raises_type_error(bad, enabled):
    """A TOML boolean, a string or a missing value for ``phi_visc_single`` raises ``TypeError``
    with the rheology on and off."""
    with pytest.raises(TypeError, match='phi_visc_single must be a real number'):
        SolidRheologyParams(enabled=enabled, phi_visc_single=bad)
