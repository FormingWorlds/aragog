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


@pytest.fixture(scope='module')
def phase_params_type():
    """Import the optional compiled solver once before the examples run."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    return PhaseParams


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
def test_unknown_buoyancy_law(phase_params_type, value):
    """Refuse invalid names and non-string values at each public entry point."""
    mixed = _build_mushy_parameters(solver_method='bdf').phase_mixed
    error = ValueError if isinstance(value, str) else TypeError
    with pytest.raises(error, match='mush_buoyancy'):
        replace(mixed, mush_buoyancy=value)
    with pytest.raises(error, match='mush_buoyancy'):
        MixedPhaseConfig(**(asdict(mixed) | {'mush_buoyancy': value}))
    with pytest.raises(error, match='mush_buoyancy'):
        EntropyPhaseEvaluator(None, 10.0, mush_buoyancy=value)
    with pytest.raises(error, match='mush_buoyancy'):
        phase_params_type(mush_buoyancy=value)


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
    """Reject the wrong contrast in both density orders and isolate the bad JAX cell."""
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
    dense = (2000.0, rho, 3000.0, 4000.0, 1000.0, 500.0)
    with pytest.raises(ValueError, match='volume derivative'):
        local_buoyancy(np.array([alpha]), *dense, xp=np)
    expansion, cp = local_buoyancy(jnp.asarray(-trial), *dense, xp=jnp)
    np.testing.assert_array_equal(np.isfinite(expansion), [True, False, False])
    assert float(expansion[0] * 2000 / cp[0]) == pytest.approx(-4 / 13000, rel=1e-14)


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


@pytest.mark.parametrize('name,value', [('cp_blend', 'linear'), ('const_properties', True)])
def test_mixed_config_assignment(name, value):
    """Reject incompatible assignments in either order and retain the valid settings."""
    mixed = _build_mushy_parameters(solver_method='bdf').phase_mixed
    config = MixedPhaseConfig(**asdict(mixed))
    config.mush_buoyancy = 'local'
    with pytest.raises(ValueError, match='mush_buoyancy'):
        setattr(config, name, value)
    assert getattr(config, name) == getattr(mixed, name)
    config.mush_buoyancy = 'mean'
    setattr(config, name, value)
    with pytest.raises(ValueError, match='mush_buoyancy'):
        config.mush_buoyancy = 'local'
    assert config.mush_buoyancy == 'mean'


@pytest.mark.physics_invariant
@pytest.mark.parametrize('span', [0.0, -1.0, 10.0, float('inf'), float('nan')])
def test_local_melting_interval(span):
    """Reject collapsed intervals and a heat capacity below the floor in either density order."""
    import numpy as np

    jnp = pytest.importorskip('jax.numpy')
    from aragog.eos.mush import local_buoyancy

    rho = 24000 / 7
    for solid, liquid in ((4000.0, 3000.0), (3000.0, 4000.0)):
        alpha = (solid - liquid) / (500 * rho)
        args = (
            np.array([alpha, alpha]),
            2000.0,
            rho,
            solid,
            liquid,
            np.array([1000.0, span]),
            500.0,
        )
        with np.errstate(all='raise'), pytest.raises(ValueError, match='volume derivative'):
            local_buoyancy(*args, xp=np)
        for field in local_buoyancy(*map(jnp.asarray, args), xp=jnp):
            np.testing.assert_array_equal(np.isfinite(field), [True, False])


@pytest.mark.parametrize('name', ['abe_solid.toml', 'abe_mixed.cfg'])
def test_read_mush_buoyancy(tmp_path, name):
    """Read both file formats with the default and an explicit choice."""
    from importlib.resources import files

    from aragog.parser import Parameters

    source = files('aragog').joinpath('cfg', name).read_text(encoding='utf-8')
    header = '[phase_mixed]'
    assert source.count(header) == 1
    path = tmp_path / name
    path.write_text(source)
    assert Parameters.from_file(path).phase_mixed.mush_buoyancy == 'mean'
    value = '"local"' if name.endswith('.toml') else 'local'
    path.write_text(source.replace(header, f'{header}\nmush_buoyancy = {value}'))
    assert Parameters.from_file(path).phase_mixed.mush_buoyancy == 'local'
