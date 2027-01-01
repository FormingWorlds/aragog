"""Local heat transport with a prescribed flux and melt fraction."""

from __future__ import annotations

import numpy as np
import pytest

from tests.test_mush_heat_flux_validation import _column, _flat, _melting_interval, _radii
from tests.test_mush_heat_flux_validation import tables as tables

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


def _heated_layers(s, fraction, target):
    """Find the slope magnitude [J/kg/K/m] that carries the flux [W/m2] at each pressure.

    Each face is an independent layer. Its entropy fixes the melt fraction. Prescribe
    the gradient separately so that the search leaves the fraction unchanged.
    """
    state = s.state

    def entropy(pressure):
        """Use the specified melt fraction at each pressure [Pa]."""
        start, span = _melting_interval(s, _flat(pressure))
        return start + fraction * span

    cell = entropy(state.phase_staggered.pressure)
    face = entropy(state.phase_basic.pressure)

    def flux(slope):
        """Return the outward heat flux [W/m2] on the interior faces."""
        state.update(cell, 0.0, dSdr=-np.pad(slope, 1), entropy_basic=face)
        return _flat(state.heat_flux)[1:-1]

    low, high = np.zeros_like(target), np.full_like(target, 0.01)
    assert np.all(flux(low) < target) and np.all(flux(high) > target)
    for _ in range(50):
        mid = (low + high) / 2
        below = flux(mid) < target
        low, high = np.where(below, mid, low), np.where(below, high, mid)
    np.testing.assert_allclose(flux(mid), target, rtol=1e-6, atol=0)
    np.testing.assert_allclose(
        _flat(state.phase_basic.melt_fraction())[1:-1], fraction, atol=1e-10, rtol=0
    )
    return mid


def _layer_reference(s, fraction, flux, viscosity, viscous):
    """Invert Zhang & Rogers (2022), B28 and B30, for -dS/dr [J/kg/K/m].

    Equations B21 and B27 give a = rho (1/rho_l - 1/rho_s) / (S_l - S_s) [kg K/J].
    The flux is in W/m2 and the dynamic viscosity in Pa s.
    Both the specific volume and the temperature are linear in melt mass fraction.
    """
    state = s.state
    basic = state.phase_basic
    pressure = _flat(basic.pressure)[1:-1]
    gravity = _flat(basic.gravitational_acceleration())[1:-1]
    length = _flat(state._mixing_length)[1:-1]

    def endpoints(name):
        """Read the solid and liquid values from the phase boundaries."""
        return tuple(
            _flat(basic._eos._lookup_at_phase_boundary(name, pressure, phase))
            for phase in ('solid', 'melt')
        )

    solid, liquid = endpoints('density')
    cold, hot = endpoints('temperature')
    rho = 1 / ((1 - fraction) / solid + fraction / liquid)
    temperature = cold + fraction * (hot - cold)
    a = rho * (1 / liquid - 1 / solid) / _melting_interval(s, pressure)[1]
    assert np.all((a > 0) & (gravity > 0) & (length > 0))
    scale = gravity * a * length**4
    heat = flux / (rho * temperature)
    if viscous:
        return np.sqrt(18 * (viscosity / rho) * heat / scale)
    return np.cbrt(16 * heat**2 / scale)


def _gradients(tables, viscous):
    """Compare both laws with the same prescribed luminosity and viscosity."""
    solver = _column(tables, False, 20)
    # The enthalpy grid spans both phase tables. Require every slope lookup to lie inside its own table.
    solver.entropy_eos.strict_range = True
    p = solver.parameters
    p.energy.mlt_switch_width = 0.0
    p.energy.convective_threshold = 0.0
    p.phase_mixed.matprop_smooth_width = 1e-5
    viscosity = 1e15 if viscous else 10.0  # Pa s
    p.phase_solid.viscosity = p.phase_liquid.viscosity = viscosity
    faces = _radii(solver)[1]
    flux = 1e6 * (faces[-1] / faces[1:-1]) ** 2  # W/m2
    curves = {fraction: {} for fraction in (0.05, 0.5, 0.9)}
    for law in ('local', 'mean'):
        p.phase_mixed.mush_buoyancy = law
        solver.initialize()
        for fraction, result in curves.items():
            result[law] = _heated_layers(solver, fraction, flux)
            reynolds = solver.state._last_reynolds[1:-1]
            assert np.all(reynolds < 0.1) if viscous else np.all(reynolds > 10)
            if law == 'local':
                result['reference'] = _layer_reference(
                    solver, fraction, flux, viscosity, viscous
                )
    return _flat(solver.state.phase_basic.pressure)[1:-1], curves


def _figure(pressure, curves):
    """Plot slope magnitude and the relative error of the mean law against pressure [Pa]."""
    import matplotlib.pyplot as plt

    fig, (slope, error) = plt.subplots(1, 2, figsize=(7.4, 3.9))
    x = pressure * 1e-9
    for fraction, values in curves.items():
        ref = values['reference']
        (line,) = slope.semilogy(x, ref, label=f'{fraction:.0%} melt')
        slope.plot(
            x, values['local'], 'o', ms=4, markevery=2, fillstyle='none', color=line.get_color()
        )
        error.plot(x, 100 * (values['mean'] / ref - 1), color=line.get_color())
    slope.set(xlabel='Pressure [GPa]', ylabel='Slope G [J/kg/K/m]', title='(a) Local law')
    error.set(xlabel='Pressure [GPa]', ylabel='Slope difference [%]', title='(b) Mean law')
    slope.minorticks_off()
    error.minorticks_off()
    legend = fig.legend(loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.canvas.draw()
    for ax in (slope, error):
        for artist in [legend, ax.title, ax.xaxis.label, ax.yaxis.label]:
            box = artist.get_window_extent()
            assert all(fig.bbox.contains(*corner) for corner in box.get_points())
            for line in ax.lines:
                path = line.get_path().transformed(line.get_transform())
                assert not box.contains(*path.vertices[0])
                assert not path.intersects_bbox(box, filled=False)
    return fig


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('viscous', [False, True], ids=['free', 'viscous'])
def test_heated_mush_gradient(tables, viscous, validation_plot):
    """Compare independent layers with Zhang & Rogers (2022), B21, B27, B28 and B30.

    With only convection active, match the slope at every interior face to 1 percent.
    The mean law must miss this tolerance somewhere away from half melt.
    """
    pressure, curves = _gradients(tables, viscous)
    for result in curves.values():
        np.testing.assert_allclose(result['local'], result['reference'], rtol=0.01, atol=0)
    assert any(
        np.any(abs(values['mean'] / values['reference'] - 1) > 0.01)
        for fraction, values in curves.items()
        if fraction != 0.5
    )
    regime = 'viscous' if viscous else 'free'
    validation_plot(lambda: _figure(pressure, curves), f'mush_gradient_{regime}')
