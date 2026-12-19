"""Finite energy and element balances for retained crystals."""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('d', [0.0, 0.4, 1.0])
@pytest.mark.parametrize('side', [0, 1])
def test_growth_at_either_boundary(d, side):
    """Moving rejected mass through half the potential drop changes sign at the top."""
    from aragog.core.inventory import advance

    growth = np.zeros(2)
    growth[side] = 0.5
    solid, work = advance(
        np.full(2, 0.5),
        np.zeros(2),
        np.zeros((1, 2)),
        growth,
        np.array([0.1]),
        np.array([d]),
        np.array([0.6]),
        np.array([-10.0, 0.0]),
    )
    trapped = 0.1 * (1 - 0.5**d)
    assert solid[0, side] == pytest.approx(trapped, abs=1e-14)
    assert solid[0, 1 - side] == 0
    assert work == pytest.approx((1 - 2 * side) * 6 * (0.05 - trapped), abs=1e-14)
    if d < 1:
        assert abs(work) > 0.1


@pytest.mark.physics_invariant
def test_band_and_inventory_error():
    """A uniform potential offset cancels only with closed element inventories."""
    from aragog.core.inventory import advance

    mass = np.ones(3)
    growth = np.array([0.25, 0.75, 0.0])
    bulk = np.array([0.1, 0.2])
    d = np.array([0.0, 0.4])
    beta = np.array([1.0, 0.5])
    psi = np.array([-4.0, -3.0, 0.0])
    args = mass, mass * 0, np.zeros((2, 3)), growth, bulk, d, beta
    frozen, work = advance(*args, psi)
    np.testing.assert_allclose(frozen[0], 0, atol=1e-14)
    np.testing.assert_allclose(frozen[1], growth * 0.6 * (1 - (2 / 3) ** 0.4))
    assert advance(*args, psi + 100)[1] == pytest.approx(work, abs=1e-13)
    for error in (0.001, np.nan):
        frozen[0, 1] = error
        with pytest.raises(ValueError, match='inventory'):
            advance(mass, growth, frozen, growth / 4, bulk, d, beta, psi)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('d', [0.0, 0.4, 1.0])
def test_contact_fraction(d):
    """For one element, the liquid mass at contact follows the inverse Rayleigh law."""
    from aragog.core.inventory import contact_fraction

    f = contact_fraction([0.1], [d], [2.0])
    expected = 0.2 ** (1 / (1 - d)) if d < 1 else 0
    assert f == pytest.approx(expected, abs=1e-12)
    if 0 < d < 1:
        assert abs(f - 0.2) > 0.1
    assert contact_fraction([0.5], [d], [2.0]) == pytest.approx(1)


@pytest.mark.physics_invariant
def test_mixed_contact():
    """Different partition ratios give one common limit, also for diluted solute."""
    from aragog.core.inventory import contact_fraction

    f = contact_fraction([0.017, 0.008, 0.002, 0.01], [0.8, 0, 0.33, 1], [10, 5, 20, 1])
    assert (0.17 * f**-0.2 + 0.04 / f + 0.04 * f**-0.67) / 0.99 == pytest.approx(1, abs=1e-12)
    assert abs(f - 0.25 / 0.99) > 0.05
