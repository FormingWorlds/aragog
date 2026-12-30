"""Conservation and thermodynamic equilibrium of a plane column at fixed pressure."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import Julian_year

from aragog import separation
from tests.conftest import assert_legend_clear, opaque_legend

pytestmark = [pytest.mark.slow, pytest.mark.timeout(300)]


def ledger(flux, dt, mass):
    """Return increments from the lower and upper faces in SI units per kg."""
    lower = dt * np.r_[0.0, flux] / mass
    upper = -np.r_[flux, 0.0] * (dt / mass)
    defect = lower[1:] + upper[:-1]
    scale = np.maximum(abs(lower[1:]), abs(upper[:-1]))
    assert np.all(abs(defect) <= 1e-10 * scale)
    return lower + upper


def evolve(n, direction, enabled):
    """Advance the heat per kg and the net melt transfer for 10,000 yr."""

    def law(x):
        """Return the prescribed melt flux in kg m⁻² s⁻¹."""
        return direction * 0.004 * x**3 * (1 - x)

    ds = 2.789e6 / 3000.0
    width = 667.0
    dz = 51200.0 / n
    mass = 3600.0 * dz
    slope = 3600.0 * 22.9 * (1 / 3250.0 - 1 / 4037.0) / ds
    z = ((np.arange(n) + 0.5) * dz)[::direction]
    ts = 3000.0 - slope * z - width / 2
    latent = ds * (ts + width / 2)
    face_l = (latent[1:] + latent[:-1]) / 2
    x = np.full(n, 0.47)
    temp = ts + width * x
    energy = ds * x * (ts + width * x / 2)
    h0 = energy.sum()
    equilibrium = np.sqrt(np.mean(ts**2) + 2 * width * energy.mean() / ds)
    exact = (equilibrium - ts) / width
    assert np.all((0 < exact) & (exact < 1))
    steps = int(
        np.ceil(
            1.0e4
            * Julian_year
            / (0.2 * mass * ds * min(slope * dz, 0.2 * width) / (0.004 * 0.1055 * 2.789e6))
        )
    )
    dt = 1.0e4 * Julian_year / steps
    net = np.zeros(n)
    peak = np.full(n - 1, 0.75)
    decrease = wrong = balance = 0.0
    for _ in range(steps):
        j = separation.face_flux(law, x[:-1], x[1:], peak)
        if enabled:
            j = separation.temperature_limited_flux(j, temp, x, ts, ts + width)
        q = face_l * j
        wrong += np.count_nonzero(q * np.diff(1 / temp) < 0)
        net += ledger(j, dt, mass)
        energy += ledger(q, dt, mass)
        balance = max(balance, abs(net.sum()) / (n * 0.47), abs(energy.sum() / h0 - 1))
        previous = x.mean()
        temp = np.sqrt(ts**2 + 2 * width * energy / ds)
        x = (temp - ts) / width
        assert np.all((0 <= x) & (x <= 1)), 'the analytical mush relation no longer applies'
        decrease = max(decrease, (previous - x.mean()) / previous)
    assert balance <= 1e-10
    if enabled:
        assert wrong == 0 and decrease <= 1.0e-12 and x.mean() > 0.47, (
            wrong,
            decrease,
            x.mean(),
        )
        np.testing.assert_allclose(x, exact, rtol=0.0, atol=0.01)
        np.testing.assert_allclose(temp, equilibrium, rtol=0.0, atol=1.0)
    else:
        assert wrong > 0 and decrease > 1.0e-12 and x.mean() < 0.47
        assert max(abs(temp - equilibrium)) > 1.0
    return z / 1000, x, exact


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_closed_column(validation_plot):
    """Test the isothermal limit from dh = T ds at fixed pressure on three grids."""
    _, control, _ = evolve(16, 1, False)
    profiles = {}
    for cells in (16, 32, 64):
        profiles[cells] = evolve(cells, 1, True)
        result = profiles[cells][1]
        _, reverse, _ = evolve(cells, -1, True)
        np.testing.assert_allclose(result, reverse[::-1], atol=1e-10, rtol=0.0)
        assert abs(result[0] - result[-1]) > 0.01
    height, result, exact = profiles[16]

    def figure():
        """Compare the two flux laws with thermal equilibrium at fixed pressure."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(height, exact, label='equilibrium')
        ax.plot(height, result, 'o', fillstyle='none', label='with limit')
        ax.plot(height, control, '--', label='without limit')
        ax.set_xlabel('Height [km]')
        ax.set_ylabel('Melt mass fraction')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'separation_temperature')
