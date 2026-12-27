"""The heat that 1 kg of melt carries as it moves against crystals, on the real EOS tables.

Module under test: ``aragog.separation`` (``heat_of_moving_melt``, ``check_moving_melt_heat``,
``face_state``) through the separation blocks of ``aragog.solver.entropy_state`` and
``aragog.jax.phase``. Physics context: ../docs/Explanations/separation_flux.md.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.interpolate import RegularGridInterpolator

from aragog.config.energy import EnergyConfig
from aragog.parser import _EnergyParameters
from aragog.separation import (
    SEPARATION_HEAT_MODES,
    check_moving_melt_heat,
    face_state,
    heat_of_moving_melt,
    peak_melt_fraction,
)
from tests.conftest import EOS_DIR, entropy_eos_copy, entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile
from tests.test_separation_flux_validation import _separation_solver

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(240)]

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
PAIRS = (
    (0.8, 0.95),
    (0.3, 0.6),
    (0.6, 0.3),
    (0.2, 0.99),
    (0.99, 0.5),
    (0.05, 0.98),
    (1.0, 0.7),
)


def _ends_from_the_files(pressure):
    """T [K] and c_p [J/kg/K] of crystals at the solidus and of melt at the liquidus, and the
    entropy between the 2 boundaries [J/kg/K], read from the table files and not with the EOS."""

    def boundary(name):
        path = EOS_DIR / f'{name}_P-S.dat'
        scale = np.fromstring(path.read_text().split('\n')[4].strip('# '), sep=' ')
        return np.interp(pressure, *(np.loadtxt(path) * scale).T)

    def table(quantity, phase, entropy):
        path = EOS_DIR / f'{quantity}_{phase}.dat'
        header = path.read_text().split('\n')[:5]
        n_p, n_s = (int(n) for n in header[0].split()[2:4])
        p, s, value = (np.loadtxt(path) * np.fromstring(header[4].strip('# '), sep=' ')).T
        grid = RegularGridInterpolator((s[::n_p], p[:n_p]), value.reshape(n_s, n_p))
        return grid(np.column_stack([entropy, pressure]))

    at = {'solid': boundary('solidus'), 'melt': boundary('liquidus')}
    out = {
        f'{quantity}_{phase}': table(quantity, phase, entropy)
        for quantity in ('temperature', 'heat_capacity')
        for phase, entropy in at.items()
    }
    return SimpleNamespace(**out, gap=at['melt'] - at['solid'])


def _phase_heat(at, x):
    """Heat of 1 kg of moving melt at the melt fraction ``x`` [J/kg]: the heat T(x) dS that melts
    a mush at constant pressure, less the heat that only warms its crystals and its melt."""
    width = at.temperature_melt - at.temperature_solid
    bulk = (at.temperature_solid + x * width) * at.gap
    return bulk - width * (x * at.heat_capacity_melt + (1.0 - x) * at.heat_capacity_solid)


def _faces(s):
    """Pressures of the interior faces [Pa]."""
    return np.ravel(s.state.phase_basic.pressure)[1:-1]


def _picked(s, below, above):
    """Melt fraction at which the flux law is lowest (melt fraction rises upward) or highest
    (falls) between the 2 cells of each face, from 4001 evenly spaced melt fractions."""
    grid = np.linspace(0.0, 1.0, 4001)[:, None]
    x = np.minimum(below, above) + grid * np.abs(above - below)
    law = s.state.separation_law()(x)
    k = np.where(above >= below, law.argmin(axis=0), law.argmax(axis=0))
    return x[k, np.arange(below.size)]


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', ['numpy', 'jax'])
def test_the_heat_follows_from_the_tables_at_the_solidus_and_the_liquidus(path):
    """At the faces of an Earth-size column the heat at 5 melt fractions equals that from the
    table files, read apart from the EOS, to 1e-10. With the 2 heat capacities exchanged, or at
    the mean temperature of the interval, the same formula is off by more than 1 %."""
    P = _faces(_separation_solver())
    eos = entropy_eos_copy(EOS_DIR) if path == 'numpy' else entropy_eos_jax()
    first, last = (np.asarray(v) for v in heat_of_moving_melt(eos, P, 'phase'))
    at = _ends_from_the_files(P)
    swapped = SimpleNamespace(**vars(at))
    swapped.heat_capacity_melt, swapped.heat_capacity_solid = (
        at.heat_capacity_solid,
        at.heat_capacity_melt,
    )
    for x in (0.0, 0.2, 0.5, 0.8, 1.0):
        found = first + x * (last - first)
        np.testing.assert_allclose(found, _phase_heat(at, x), rtol=1e-10)
        if x in (0.0, 1.0):
            assert np.abs(_phase_heat(swapped, x) / found - 1.0).max() > 0.01
            assert np.abs(_phase_heat(at, 0.5) / found - 1.0).max() > 0.01


@pytest.mark.physics_invariant
def test_the_heat_of_the_phase_change_and_of_the_warming_melt_the_whole_mush():
    """Melting 1 kg from the solidus to the liquidus takes ``latent_heat(P)``. That is the mean of
    the heat of the moving melt over the melt fraction plus the heat that warms crystals and
    melt over the interval; the heat of the moving melt alone is at least 10 % smaller."""
    P = _faces(_separation_solver())
    eos, at = entropy_eos_copy(EOS_DIR), _ends_from_the_files(P)
    width = at.temperature_melt - at.temperature_solid
    warming = 0.5 * width * (at.heat_capacity_solid + at.heat_capacity_melt)
    moving = 0.5 * sum(heat_of_moving_melt(eos, P, 'phase'))
    np.testing.assert_allclose(moving + warming, eos.latent_heat(P), rtol=1e-10)
    assert np.all(moving < 0.9 * eos.latent_heat(P))


@pytest.mark.physics_invariant
def test_a_narrow_melting_interval_gives_the_heat_of_the_whole_interval():
    """With the liquidus temperature ``D`` above the solidus and all else from the tables, the
    heat of the moving melt tends to that of the whole interval, linearly in ``D``: at half melt
    the difference is below 1e-3 at 0.1 K and 10 times larger at 1 K."""
    P = np.array([1e5, 1e9, 3e9, 1e10, 3e10, 6e10, 1e11, 1.3e11])
    real = entropy_eos_copy(EOS_DIR)

    def difference(width):
        def at(name, pressure, phase):
            hotter = width if (name, phase) == ('temperature', 'melt') else 0.0
            table = 'solid' if name == 'temperature' else phase
            return real._lookup_at_phase_boundary(name, pressure, table) + hotter

        eos = SimpleNamespace(
            _lookup_at_phase_boundary=at,
            solidus_entropy=real.solidus_entropy,
            liquidus_entropy=real.liquidus_entropy,
        )
        gap = real.liquidus_entropy(P) - real.solidus_entropy(P)
        whole = (at('temperature', P, 'solid') + 0.5 * width) * gap
        return 1.0 - 0.5 * sum(heat_of_moving_melt(eos, P, 'phase')) / whole

    small, large = difference(0.1), difference(1.0)
    assert np.all((small > 0.0) & (small < 1e-3))
    np.testing.assert_allclose(large / small, 10.0, rtol=2e-3)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
@pytest.mark.parametrize('pair', PAIRS)
def test_each_face_carries_the_heat_at_the_melt_fraction_of_its_flux(pair, rheology):
    """On every face between 2 cells the heat flux over the mass flux is the heat of the moving
    melt at the melt fraction that gave the mass flux: that of a cell to 1e-10, that of the peak
    of the law to 1e-4. The heat of the other cell is off by more than 1e-3 on some face. A face
    without mass flux carries exactly no heat."""
    s = _separation_solver(rheology)
    x = np.where(np.arange(s._n_stag) % 2 == 0, *pair)
    s.dSdt(0.0, _profile(s, x))
    mass, heat = (np.ravel(v)[1:-1] for v in (s.state._mass_flux, s.state.jgrav_heat))
    if not rheology:
        below, above, at = x[:-1], x[1:], _ends_from_the_files(_faces(s))
        picked = _picked(s, below, above)
        cell = (picked == below) | (picked == above)
        ratio = heat[mass != 0.0] / mass[mass != 0.0]
        expected = _phase_heat(at, picked)[mass != 0.0]
        off = np.abs(ratio / expected - 1.0)
        assert np.all(off <= np.where(cell[mass != 0.0], 1e-10, 1e-4)), off.max()
        other = np.where(picked == below, above, below)
        assert np.abs(ratio / _phase_heat(at, other)[mass != 0.0] - 1.0).max() > 1e-3
    assert np.all(heat[mass == 0.0] == 0.0) and np.any(mass != 0.0)
    assert np.all(np.sign(heat) == np.sign(mass))


@pytest.mark.physics_invariant
def test_the_interval_setting_carries_the_heat_of_the_whole_interval():
    """With ``separation_heat = 'interval'`` the heat flux is the mass flux times
    ``latent_heat(P)``, bit for bit. The mass flux is the same with both settings, and the default
    is ``'phase'``, which carries 10 % less heat or lower on every face."""
    default, phase, whole = (
        _separation_solver(**kw)
        for kw in ({}, {'separation_heat': 'phase'}, {'separation_heat': 'interval'})
    )
    n = default._n_stag
    y = _profile(default, np.linspace(0.2, 0.9, n))
    for s in (default, phase, whole):
        s.dSdt(0.0, y)
    mass = np.ravel(whole.state._mass_flux)
    for s in (default, phase):
        np.testing.assert_array_equal(np.ravel(s.state._mass_flux), mass)
    np.testing.assert_array_equal(default.state.jgrav_heat, phase.state.jgrav_heat)
    latent = np.ravel(whole.state.phase_basic.latent_heat())
    np.testing.assert_array_equal(np.ravel(whole.state.jgrav_heat), mass * latent)
    moves = mass != 0.0
    assert moves.sum() == n - 1
    ratio = np.ravel(phase.state.jgrav_heat)[moves] / (mass * latent)[moves]
    assert np.all((ratio > 0.0) & (ratio < 0.9))


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['phase', 'interval'])
@pytest.mark.parametrize('rheology', [False, True], ids=['fixed viscosity', 'solid rheology'])
def test_both_paths_give_the_same_heat_flux(mode, rheology):
    """The mass flux and the separation part of the heat flux of the JAX path equal those of the
    numpy path to 1e-12 of the largest value, for cells on both sides of the peak, and exactly 0
    where a phase is missing."""
    jax = pytest.importorskip('jax')
    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes

    s = _separation_solver(rheology, separation_heat=mode)
    n = s._n_stag
    params = PhaseParams.from_parameters(s.parameters)
    assert params.separation_heat == mode
    args = entropy_eos_jax(), params, MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    off = PhaseParams.from_parameters(s.parameters, grav_sep=False)
    rate = jax.jit(compute_fluxes)
    for pair in (*PAIRS, (0.0, 0.5), (0.5, 1.0)):
        y = _profile(s, np.where(np.arange(n) % 2 == 0, *pair))
        s.dSdt(0.0, y)
        with_flux = rate(y, 0.0, *args, np.zeros(n))
        without = rate(y, 0.0, args[0], off, args[2], np.zeros(n))
        mass, heat = np.ravel(s.state._mass_flux), np.ravel(s.state.jgrav_heat)
        assert np.abs(mass).max() > 0.0
        np.testing.assert_allclose(
            with_flux.mass_flux, mass, rtol=0, atol=1e-12 * np.abs(mass).max()
        )
        total = np.abs(np.ravel(s.state.heat_flux)).max()
        found = np.asarray(with_flux.heat_flux) - np.asarray(without.heat_flux)
        np.testing.assert_allclose(found, heat, rtol=0, atol=1e-12 * total)
        assert np.all(np.asarray(with_flux.mass_flux)[mass == 0.0] == 0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', ['phase', 'interval'])
def test_the_heat_of_a_closed_column_only_moves(mode):
    """Over a closed column the separation heat fluxes through both faces of every cell add up to
    0, to 1e-12 of the heat that they exchange, and no heat crosses the CMB or the surface."""
    s = _separation_solver(separation_heat=mode)
    s.dSdt(0.0, _profile(s, np.linspace(-0.2, 1.2, s._n_stag)))
    power = np.ravel(s.state.jgrav_heat) * 4.0 * np.pi * s._r_basic_flat**2
    assert power[0] == power[-1] == 0.0
    gain = -np.diff(power)
    assert np.abs(gain).sum() > 1e15
    assert abs(gain.sum()) < 1e-12 * np.abs(gain).sum()


@given(x=st.tuples(*[st.floats(0.0, 1.0)] * 2), sign=st.sampled_from([1.0, -1.0]))
def test_the_melt_fraction_of_a_face_gives_its_flux(x, sign):
    """For any 2 cells and either sign of the law, the law at the returned melt fraction is the
    returned flux, and that melt fraction lies between the 2 cells."""

    def law(y):
        return sign * y**3 * (1.0 - y)

    below, above = (np.array([v]) for v in x)
    peak = peak_melt_fraction(law, 1)
    flux, at = face_state(law, below, above, peak)
    assert law(at)[0] == flux[0]
    assert min(x) - 1.5e-5 <= at[0] <= max(x) + 1.5e-5


@pytest.mark.parametrize('scale', [1.0, 5.0])
def test_the_setup_refuses_a_table_that_gives_no_heat_of_melting(scale):
    """A heat capacity of the melt 5 times too large leaves no heat for the phase change of the
    last crystals. ``initialize`` then stops and names the pressure. The unchanged table and the
    ``'interval'`` setting pass."""

    def build(**energy):
        s = _separation_solver(**energy)
        table = s.entropy_eos._tables['heat_capacity_melt']
        table['interp'].values[...] *= scale
        s.initialize()
        return s

    if scale == 1.0:
        build()
        return
    build(separation_heat='interval')
    with pytest.raises(ValueError, match=r'heat of moving melt .* GPa'):
        build()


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
    by name in both config classes."""
    if value in SEPARATION_HEAT_MODES:
        assert config(**ENERGY, separation_heat=value).separation_heat == value
        return
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        config(**ENERGY, separation_heat=value)


def test_the_default_is_the_heat_of_the_phase_change():
    """Both config classes and the JAX parameters default to ``'phase'``."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    for config in (_EnergyParameters, EnergyConfig):
        assert config(**ENERGY).separation_heat == 'phase'
    assert PhaseParams().separation_heat == 'phase'
    with pytest.raises(ValueError, match='separation_heat must be one of'):
        PhaseParams(separation_heat='latent')


def test_a_factory_with_the_other_heat_is_refused():
    """The JAX right-hand side of a solver must carry the same heat as its numpy path."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams

    s = _separation_solver(separation_heat='interval')
    params = PhaseParams.from_parameters(s.parameters)
    s._check_jax_factory_width(params)
    other = PhaseParams.from_parameters(s.parameters, separation_heat='phase')
    with pytest.raises(ValueError, match='separation_heat'):
        s._check_jax_factory_width(other)
