"""Input contracts for the buoyancy of partially molten rock."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from aragog.config.phases import MixedPhaseConfig
from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@given(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.floats(),
        st.lists(st.text()),
        st.text().filter(lambda value: value not in ('local', 'mean')),
    )
)
@example(True)
@example(0)
@example(-1)
@example(float('nan'))
@example(float('inf'))
@example('LOCAL')
def test_unknown_buoyancy_law(value):
    """Refuse invalid names and non-string values at each public entry point."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    mixed = _build_mushy_parameters(solver_method='bdf').phase_mixed
    error = ValueError if isinstance(value, str) else TypeError
    with pytest.raises(error, match='mush_buoyancy'):
        replace(mixed, mush_buoyancy=value)
    with pytest.raises(error, match='mush_buoyancy'):
        MixedPhaseConfig(**(asdict(mixed) | {'mush_buoyancy': value}))
    with pytest.raises(error, match='mush_buoyancy'):
        EntropyPhaseEvaluator(None, 10.0, mush_buoyancy=value)
    with pytest.raises(error, match='mush_buoyancy'):
        PhaseParams(mush_buoyancy=value)


@pytest.mark.parametrize('option', [{'const_properties': True}, {'cp_blend': 'linear'}])
def test_local_requires_latent_heat(option):
    """Keep both alternatives for mean and name the way out for local."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    params = _build_mushy_parameters(solver_method='bdf')
    mixed = replace(params.phase_mixed, **option)
    assert mixed.mush_buoyancy == MixedPhaseConfig(**asdict(mixed)).mush_buoyancy == 'mean'
    pattern = 'mush_buoyancy.*' + next(iter(option)) + '.*mean'
    with pytest.raises(ValueError, match=pattern):
        replace(mixed, mush_buoyancy='local')
    with pytest.raises(ValueError, match=pattern):
        MixedPhaseConfig(**(asdict(mixed) | {'mush_buoyancy': 'local'}))
    with pytest.raises(ValueError, match=pattern):
        EntropyPhaseEvaluator(None, 10.0, mush_buoyancy='local', **option)
    params.phase_mixed = mixed
    with pytest.raises(ValueError, match=pattern):
        PhaseParams.from_parameters(params, mush_buoyancy='local')


@pytest.mark.physics_invariant
def test_volume_identity_excludes_a_wrong_density_contrast():
    """Reject the wrong contrast for light melt and isolate the bad JAX cell."""
    import numpy as np

    jnp = pytest.importorskip('jax.numpy')
    from aragog.eos.mush import local_buoyancy

    rho = 48000 / 13  # one quarter melt by mass
    alpha = (4000 - 3000) / (500 * rho)
    args = (2000.0, rho, 4000.0, 3000.0, 1000.0, 500.0)
    trial = np.array([alpha, -alpha, np.nan])
    with pytest.raises(ValueError, match='volume derivative'):
        local_buoyancy(trial, *args, xp=np)
    expansion, cp = local_buoyancy(jnp.asarray(trial), *args, xp=jnp)
    np.testing.assert_array_equal(np.isfinite(expansion), [True, False, False])
    np.testing.assert_array_equal(np.isfinite(cp), [True, False, False])
    assert float(expansion[0] * 2000 / cp[0]) == pytest.approx(4 / 13000, rel=1e-14)


def test_buoyancy_before_solver_initialisation():
    """Reject the wrong law on a factory registered before the phase state exists."""
    from types import SimpleNamespace

    from aragog.solver.entropy_solver import EntropySolver

    params = _build_mushy_parameters(solver_method='bdf')
    params.phase_mixed.mush_buoyancy = 'local'
    solver = EntropySolver(params)
    solver._check_jax_factory_width(SimpleNamespace(mush_buoyancy='local'))
    with pytest.raises(ValueError, match='mush_buoyancy'):
        solver._check_jax_factory_width(SimpleNamespace(mush_buoyancy='mean'))
