"""Input contracts for the buoyancy of partially molten rock."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from aragog.config.phases import MixedPhaseConfig
from aragog.eos.entropy_phase import EntropyPhaseEvaluator
from aragog.eos.mush import check_mush_table, local_buoyancy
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
@pytest.mark.usefixtures('phase_params_type')
def test_volume_identity_excludes_a_wrong_density_contrast():
    """Reject the wrong contrast in both density orders and isolate the bad JAX cell."""
    jnp = pytest.importorskip('jax.numpy')

    for solid, liquid in ((4000.0, 3000.0), (3000.0, 4000.0)):
        rho = 48000 / 13
        alpha = (solid - liquid) / (500 * rho)
        args = (2000.0, rho, solid, liquid, 1000.0, 500.0)
        # The volume sum is 7 times the absolute contrast, so 64 eps on the sum
        # allows a relative error of 448 eps (about 1e-13) in expansivity.
        inside = alpha * (1.0 + 5e-14)
        outside = alpha * (1.0 + 1.5e-13)
        for field in local_buoyancy(inside, *args, xp=np):
            assert np.isfinite(field)
        for wrong in (-alpha, outside):
            with pytest.raises(ValueError, match='volume derivative'):
                local_buoyancy(np.array([wrong]), *args, xp=np)
        trial = jnp.asarray([alpha, inside, -alpha, np.nan, outside])
        expansion, cp = local_buoyancy(trial, *args, xp=jnp)
        for field in (expansion, cp):
            np.testing.assert_array_equal(np.isfinite(field), [True, True, False, False, False])
        expected = np.copysign(4 / 13000, solid - liquid)
        assert float(expansion[0] * 2000 / cp[0]) == pytest.approx(expected, rel=1e-14)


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
@pytest.mark.usefixtures('phase_params_type')
@pytest.mark.parametrize('span', [0.0, -1.0, 10.0, float('inf'), float('nan')])
def test_local_melting_interval(span):
    """Reject collapsed intervals and a heat capacity below the floor in either density order."""
    jnp = pytest.importorskip('jax.numpy')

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


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('phase_params_type')
@pytest.mark.parametrize(
    'ds,dt',
    [
        (1e-11, 1e-10),
        (1000.0, 0.0),
        (1000.0, -1.0),
        (1000.0, 1e-11),
        (10.0, 500.0),
    ],
)
def test_local_property_floors(ds, dt):
    """Reject sub-limit intervals even when equal densities give a zero derivative."""
    jnp = pytest.importorskip('jax.numpy')

    args = (0.0, 2000.0, 3500.0, 3500.0, 3500.0, ds, dt)
    weights = np.array([0.0, 1e-14, 0.5, 1.0])
    with np.errstate(all='raise'), pytest.raises(ValueError, match='node 1.*dS=.*dT=.*Cp='):
        local_buoyancy(*args, xp=np, weight=weights, pressure=np.array([20e9]))
    for field in local_buoyancy(*args, xp=jnp, weight=jnp.asarray(weights)):
        np.testing.assert_array_equal(np.isfinite(field), [True, False, False, False])


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('phase_params_type')
@pytest.mark.parametrize(
    'rho,solid,liquid',
    [
        (0.0, 4000.0, 3000.0),
        (3500.0, 0.0, 3000.0),
        (3500.0, 4000.0, 0.0),
        (3500.0, 4000.0, -5000.0),
        (np.nextafter(1.0, 0), 3500.0, 3500.0),
        (3500.0, np.nextafter(1.0, 0), 3000.0),
        (3500.0, 4000.0, np.nextafter(1.0, 0)),
    ],
)
def test_local_density_floor(rho, solid, liquid):
    """Reject the raw densities if the evaluator would use a different specific volume."""
    jnp = pytest.importorskip('jax.numpy')

    alpha = (solid - liquid) / (500 * max(rho, 1.0))
    args = (alpha, 2000.0, rho, solid, liquid, 1000.0, 500.0)
    message = 'mush_buoyancy.*invalid phase or mixture density.*P=20000000000'
    with np.errstate(all='raise'), pytest.raises(ValueError, match=message):
        local_buoyancy(*args, xp=np, pressure=np.array([20e9]))
    for field in local_buoyancy(*args, xp=jnp):
        assert np.isnan(field)


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('phase_params_type')
def test_local_lower_bounds():
    """Accept the exact interval limits and the minimum heat capacity for flow."""
    jnp = pytest.importorskip('jax.numpy')

    for xp in (np, jnp):
        alpha, cp = local_buoyancy(0.0, 100.0, 1.0, 1.0, 1.0, 1e-10, 1e-10, xp=xp)
        assert float(alpha) == 0
        assert float(cp) == pytest.approx(100.0)


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('phase_params_type')
def test_zero_weight_excludes_nonfinite_mixture():
    """A pure phase has finite blend terms even when the unused mixture overflows."""
    jnp = pytest.importorskip('jax.numpy')
    for xp in (np, jnp):
        with np.errstate(all='raise'):
            alpha, cp = local_buoyancy(
                np.inf, np.inf, 1.0, 1.0, 1.0, 100.0, 1.0, weight=0.0, xp=xp
            )
        assert float(alpha) == 0.0
        assert float(cp) == 100.0


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('phase_params_type')
@pytest.mark.parametrize('solid,liquid', [(4000.0, 3999.999), (3999.999, 4000.0)])
def test_small_density_contrast(solid, liquid):
    """Check both signs of the volume derivative at half melt with densities in kg/m^3."""
    jnp = pytest.importorskip('jax.numpy')
    rho = 2.0 * solid * liquid / (solid + liquid)
    alpha = (solid - liquid) / (500.0 * rho)
    # At equal phase masses, rho times the specific volume difference reduces to this ratio.
    expected = 2 * (solid - liquid) / (solid + liquid) / 1000.0
    args = (2000.0, rho, solid, liquid, 1000.0, 500.0)
    with pytest.raises(ValueError, match='volume derivative'):
        local_buoyancy(-alpha, *args, xp=np)
    for field in local_buoyancy(-alpha, *args, xp=jnp):
        assert np.isnan(field)
    for xp in (np, jnp):
        a, cp = local_buoyancy(alpha, *args, xp=xp)
        assert float(cp) == pytest.approx(4000.0)
        assert float(a * 2000.0 / cp) == pytest.approx(expected, rel=1e-14, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.usefixtures('phase_params_type')
@pytest.mark.parametrize(
    'alpha,rho,solid,liquid,reason',
    [
        (0.0, 3500.0, np.inf, np.inf, 'invalid phase or mixture density'),
        (0.0, 3500.0, np.inf, 3500.0, 'invalid phase or mixture density'),
        (0.0, 3500.0, 3500.0, np.inf, 'invalid phase or mixture density'),
        (0.0, np.inf, 3500.0, 3500.0, 'invalid phase or mixture density'),
        (1.0, 1e308, 1.0, 1.0, 'inconsistent or non-finite terms'),
        (1.0, 1e308, 2.0, 1.0, 'inconsistent or non-finite terms'),
    ],
)
def test_nonfinite_volume_terms(alpha, rho, solid, liquid, reason):
    """Two infinite phase densities isolate the JAX density check from the volume identity."""
    jnp = pytest.importorskip('jax.numpy')
    args = (alpha, 1000.0, rho, solid, liquid, 0.1, 1.0)
    with np.errstate(all='raise'), pytest.raises(ValueError, match=reason):
        local_buoyancy(*args, xp=np)
    for field in local_buoyancy(*args, xp=jnp):
        assert np.isnan(field)


@pytest.mark.physics_invariant
def test_mesh_property_limits():
    """Accept the lower bounds and report the first invalid node at its pressure in Pa."""
    import re
    from types import SimpleNamespace

    pressure = np.array([3e9, 2e9, 1e9])
    density = {'solid': np.ones(3), 'melt': np.ones(3)}
    # Each node tests one limit, solidus Cp of 100 J/kg/K, dS of 1e-10 J/kg/K or dT of 1e-10 K.
    entropy = {'solid': np.zeros(3), 'melt': np.array([100.0, 1e-10, 1000.0])}
    temperature = {
        'solid': np.array([1000.0, 1000.0, 1e-10]),
        'melt': np.array([2000.0, 1000.0 + 5e-10, 2e-10]),
    }
    tables = {'density': density, 'temperature': temperature, 'entropy': entropy}

    def lookup(name, p, phase):
        """Return density [kg/m^3], temperature [K] or entropy [J/kg/K] at pressures [Pa]."""
        np.testing.assert_array_equal(p, pressure)
        return tables[name][phase]

    table = SimpleNamespace(
        _lookup_at_phase_boundary=lookup,
        solidus_entropy=lambda p: lookup('entropy', p, 'solid'),
        liquidus_entropy=lambda p: lookup('entropy', p, 'melt'),
    )
    check_mush_table(table, pressure, 'basic')
    entropy['melt'][1] = np.nextafter(1e-10, 0)
    with pytest.raises(ValueError, match='basic node 1 .*dS='):
        check_mush_table(table, pressure, 'basic')
    entropy['melt'][1] = 1e-10
    for liquidus_temperature in (np.nextafter(2e-10, 0), 1e-10):
        temperature['melt'][2] = liquidus_temperature
        with np.errstate(all='raise'), pytest.raises(ValueError, match='basic node 2 .*dT='):
            check_mush_table(table, pressure, 'basic')
    temperature['melt'][2] = temperature['solid'][2]
    entropy['melt'][2] = entropy['solid'][2]
    with np.errstate(all='raise'), pytest.raises(ValueError, match='basic node 2 .*dS=0'):
        check_mush_table(table, pressure, 'basic')
    entropy['melt'][2] = 1000.0
    temperature['melt'][2] = 2e-10
    for phase in ('solid', 'melt'):
        density[phase][1:] = np.nextafter(1.0, 0)
        message = f'basic node 1 at P=2000000000.0 Pa has {phase} density={density[phase][1]}'
        with pytest.raises(ValueError, match=re.escape(message)):
            check_mush_table(table, pressure, 'basic')
        density[phase][1:] = 1.0
    entropy['melt'][0] = np.nextafter(100.0, 0)
    cp = re.escape(str(entropy['melt'][0]))
    with pytest.raises(ValueError, match=rf'basic node 0 .*solidus flow Cp={cp}'):
        check_mush_table(table, pressure, 'basic')
    entropy['melt'][0] = 1e308
    with (
        np.errstate(over='raise'),
        pytest.raises(ValueError, match='basic node 0 .*liquidus flow Cp=inf'),
    ):
        check_mush_table(table, pressure, 'basic')
