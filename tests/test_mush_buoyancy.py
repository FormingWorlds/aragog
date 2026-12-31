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
