"""Mass and heat transfer between mantle cells at different temperatures."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from aragog import separation
from aragog.config.energy import EnergyConfig
from aragog.parser import _EnergyParameters

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
jax.config.update('jax_enable_x64', True)
pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def supplied(x, velocity, xp):
    """Evaluate the real supply and intake function for a prescribed drift in kg m⁻² s⁻¹."""

    def law(phi):
        """Use a single peak at melt fraction 0.5."""
        return 4 * velocity * phi * (1 - phi)

    return separation.face_flux(law, x[:-1], x[1:], xp.full_like(x[1:], 0.5), xp=xp)


def pair(xp, sign, jump, reference, x=(0.5, 0.5)):
    """Use a signed face flux and a specified temperature drop and reference in K."""
    phase = xp.asarray(x, dtype=float)
    raw = supplied(phase, sign, xp)
    t = xp.array([3000.0 + jump, 3000.0])
    ts = xp.array([2800.0 + reference, 2800.0])
    return separation.temperature_limited_flux(raw, t, phase, ts, ts + 400, xp=xp)[0]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
def test_factor(xp):
    """Check the cap, an affine slope and both signs against exact face values."""
    targets = [0, 0, 0.25, 0.5, 1, 1]
    observed = [
        float(pair(xp, s, s * j, ref)) / s
        for s in [1, -1]
        for ref in [4, -4]
        for j in [-1, 0, 1, 2, 4, 8]
    ]
    assert min(observed) >= 0 and max(observed) <= 1
    assert abs(observed[2] - 1) > 1e-12
    np.testing.assert_allclose(observed, targets * 4, rtol=1e-12, atol=0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
def test_uniform_mush(xp):
    """Keep the original flux at uniform melt and reduce it at unequal melt."""
    s = xp.array([2802.0, 2800.0])
    l = xp.array([3206.0, 3200.0])
    x = xp.array([0.25, 0.25])
    mass = supplied(x, 1.0, xp)
    full = separation.temperature_limited_flux(mass, s + x * (l - s), x, s, l, xp=xp)
    np.testing.assert_allclose(full, mass, rtol=1e-10, atol=0)
    x = xp.array([0.25, 0.255])
    mass = supplied(x, 1.0, xp)
    partial = separation.temperature_limited_flux(mass, s + x * (l - s), x, s, l, xp=xp)
    assert abs(float((partial / mass)[0]) - 1 / 3) > 1e-10
    np.testing.assert_allclose(partial / mass, [1 / 3.01], rtol=1e-12, atol=0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
def test_limits(xp):
    """Keep blocked donors and receivers closed and forbid transfer at equal temperature."""
    assert pair(xp, 0.0, 1.0, 0.0) == 0.0
    assert pair(xp, 1.0, 1.0, 1.0, (0.0, 1.0)) == 0.0
    assert pair(xp, -1.0, -1.0, 1.0, (1.0, 0.0)) == 0.0
    allowed = float(pair(xp, 1.0, 1.0, 0.0, (1.0, 0.0)))
    assert allowed == pytest.approx(1.0)
    values = [
        float(pair(xp, 1.0, j, d)) for j, d in [(0.0, 1.0), (0.0, 0.0), (-1.0, 0.0), (1.0, 0.0)]
    ]
    np.testing.assert_array_equal(values, [0, 0, 0, 1])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
@pytest.mark.parametrize('slot', ['temperature', 'melt', 'solidus', 'liquidus'])
def test_nonfinite(xp, slot):
    """An invalid active input must never yield a finite, accepted flux."""
    x = xp.full(2, 0.5)
    raw = supplied(x, 1.0, xp)
    values = {
        'temperature': [3001.0, 3000.0],
        'melt': [0.5, 0.5],
        'solidus': [2802.0, 2800.0],
        'liquidus': [3202.0, 3200.0],
    }
    values[slot][0] = np.nan
    assert np.isfinite(raw).all()
    result = separation.temperature_limited_flux(raw, *map(xp.asarray, values.values()), xp=xp)
    assert np.isnan(np.asarray(result)).all(), (slot, result)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('kink', [0.0, 4.0], ids=['zero', 'cap'])
@pytest.mark.parametrize('sign', [1.0, -1.0], ids=['rise', 'sink'])
def test_kink(kink, sign):
    """Compare the JAX tie convention with the mean of the two one-sided slopes."""

    def flow(u):
        """Return signed mass flux for a signed drive in K."""
        return pair(jnp, sign, sign * u, 4.0)

    h = 2**-10
    value, slope = jax.jvp(flow, (kink,), (1.0,))
    a, b, c = [float(pair(np, sign, sign * u, 4.0)) for u in [kink - h, kink, kink + h]]
    left, right = (b - a) / h, (c - b) / h
    expected = [0.0, sign / 4] if kink == 0 else [sign / 4, 0.0]
    assert abs(left - right) > 1e-6, (left, right, float(slope))
    np.testing.assert_allclose([left, right], expected, atol=0.0, rtol=1e-6)
    assert float(value) == pytest.approx(b, abs=1e-12)
    assert float(slope) == pytest.approx((c - a) / (2 * h), rel=1e-6, abs=0.0)
    for u, target in zip([kink - h, kink + h], expected, strict=True):
        assert float(jax.grad(flow)(u)) == pytest.approx(target, rel=1e-6, abs=0.0)


@pytest.mark.physics_invariant
def test_variable_reference():
    """Differentiate the cell mean as well as the raw flux and temperature."""

    def sample(w, xp):
        """Vary the flux, temperature and melt fraction independently of pressure."""
        x = xp.array([0.3 + w, 0.6])
        m = supplied(x, 1 + w, xp)
        return separation.temperature_limited_flux(
            m,
            xp.array([3002.0 + w, 3000.0]),
            x,
            xp.array([2802.0, 2800.0]),
            xp.array([3208.0, 3200.0]),
            xp=xp,
        )[0]

    h = 2**-14
    y, d = jax.jvp(lambda w: sample(w, jnp), (0.0,), (1.0,))
    # Stay away from the raw supply and intake tie for this directional check.
    v = float(y)
    assert 0 < v < 0.84, v
    fd = (sample(h, np) - sample(-h, np)) / (2 * h)
    assert float(d) == pytest.approx(fd, rel=1e-6, abs=0.0)
    assert abs(float(d) - (0.84 / 4.7 + (0.84 + 1.6) * 2 / 4.7)) > 1e-6


@pytest.mark.parametrize('cls', [EnergyConfig, _EnergyParameters])
@given(
    invalid=st.one_of(st.integers(), st.floats(), st.text(), st.none(), st.lists(st.booleans()))
)
def test_strict_energy_field(cls, invalid):
    """Only a Boolean selects the law, with no restriction by default."""
    options = dict(
        conduction=True,
        convection=True,
        gravitational_separation=True,
        mixing=False,
        radionuclides=False,
        tidal=False,
    )
    assert cls(**options).separation_follows_temperature is False
    for value in (True, False):
        assert (
            cls(**options, separation_follows_temperature=value).separation_follows_temperature
            is value
        )
    with pytest.raises(TypeError, match='separation_follows_temperature'):
        cls(**options, separation_follows_temperature=invalid)


@pytest.mark.physics_invariant
def test_pressure_message(caplog):
    """Report one pressure range for the faces where dense melt moves towards hotter rock."""
    p = np.array([14, 12, 10, 8, 6]) * 1e9
    solid = np.array([3004.0, 3003.0, 3002.0, 3001.0, 3000.0])
    contrast = np.array([1.0, -1.0, -1.0, 0.0])
    with caplog.at_level(logging.WARNING):
        separation.warn_temperature_reversal(p, solid, solid + 400, abs(contrast))
        assert not caplog.records
        separation.warn_temperature_reversal(p, solid, solid + 400, contrast)
    lines = [r.getMessage() for r in caplog.records if 'GPa' in r.getMessage()]
    assert len(lines) == 1
    assert '8.000' in lines[0] and '12.000' in lines[0]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
def test_dense_melt(xp):
    """A positive solidus drop and an inward mass flux give a partial or blocked flux."""
    assert pair(xp, -1.0, -1.0, 4.0) == pytest.approx(-0.25)
    assert pair(xp, -1.0, 4.0, 4.0) == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('bad', [np.inf, -np.inf, np.nan])
def test_heat_guard(bad):
    """Reject open walls, loss of thermal entropy and invalid heat or temperature."""
    t = np.array([3000.0, 3001.0, 3000.0])
    good = np.array([0.0, -2.0, 1.0, 0.0])
    separation.check_separation_heat_direction(good, t)
    for i in range(len(good)):
        heat = good.copy()
        heat[i] = -heat[i] if heat[i] else 1.0
        with pytest.raises(ValueError, match='hotter|boundary'):
            separation.check_separation_heat_direction(heat, t)
        heat[i] = bad
        with pytest.raises(ValueError, match='finite'):
            separation.check_separation_heat_direction(heat, t)
    for value in (bad, 0.0, -1.0):
        with pytest.raises(ValueError, match='positive'):
            separation.check_separation_heat_direction(good, np.array([3000.0, value, 3000.0]))
    assert np.all(good[1:-1] * np.diff(1 / t) > 0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('xp', [np, jnp], ids=['numpy', 'jax'])
def test_nonfinite_reference_at_zero_drive(xp):
    """A zero drop cannot hide an invalid curve, temperature, mass or fraction."""
    mass = xp.ones(1)
    temp = xp.full(2, 3000.0)
    melt = xp.full(2, 0.5)
    solid = temp - 200
    liquid = temp + 200
    for i in range(5):
        for bad in (xp.inf, -xp.inf, xp.nan):
            args = [mass, temp, melt, solid, liquid]
            args[i] = xp.full_like(args[i], bad)
            with np.errstate(invalid='ignore'):
                assert xp.isnan(separation.temperature_limited_flux(*args, xp=xp)[0])
    assert separation.temperature_limited_flux(mass, temp, melt, solid, liquid, xp=xp)[0] == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drive', [-1.0, 0.0, 1.0])
def test_flat_solidus_derivative(drive):
    """For a flat solidus the mass at a fixed drop is constant near a vanishing fraction."""

    def flux(fraction):
        """Hold temperatures and signed supply fixed as the reference drop varies."""
        return separation.temperature_limited_flux(
            jnp.ones(1),
            jnp.array([2800.0 + drive, 2800.0]),
            jnp.array([fraction, 0.0]),
            jnp.full(2, 2800.0),
            jnp.array([3210.0, 3200.0]),
            xp=jnp,
        )[0]

    assert float(flux(1e-200)) == float(drive > 0)
    assert float(jax.jacfwd(flux)(1e-200)) == 0
    assert float(jax.jacrev(flux)(1e-200)) == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('drop, expected', [(-1e-9, 0.0), (0.0, 0.0), (1e-9, 1.0)])
def test_flat_melting_curves_give_no_slope(drop, expected):
    """With no pressure change of either melting curve the flux steps from 0 to its full value at
    equal temperatures, and its slope on both sides, and in the Jacobian at the step, is 0."""

    def flux(u, xp=jnp):
        """Return the limited flux [W/m²] for a temperature drop u [K] along the flow."""
        return pair(xp, 1.0, u, 0.0)

    assert float(flux(drop)) == float(flux(drop, np)) == expected

    def mixed(x):
        """Flux for curves of opposite slope, which give no reference drop at x = 0.5."""
        t, solid, liquid = [3000.0 + drop, 3000.0], [2798.0, 2800.0], [3202.0, 3200.0]
        args = [jnp.array(v) for v in (t, [x, 0.5], solid, liquid)]
        return separation.temperature_limited_flux(jnp.ones(1), *args, xp=jnp)[0]

    assert float(mixed(0.5)) == expected
    for law, at in ((flux, drop), (mixed, 0.5)):
        assert float(jax.jacfwd(law)(at)) == float(jax.jacrev(law)(at)) == 0.0


@pytest.mark.parametrize('shapes', [((3, 1), (2, 1)), ((4,), (2,)), ((0,), (0,))])
def test_heat_shapes(shapes):
    """Require one flat heat array with one more face than there are cells."""
    heat, temperature = (np.ones(shape) for shape in shapes)
    with pytest.raises(ValueError, match='shape'):
        separation.check_separation_heat_direction(heat * 0, temperature)
    separation.check_separation_heat_direction(np.zeros(3), np.ones(2))
