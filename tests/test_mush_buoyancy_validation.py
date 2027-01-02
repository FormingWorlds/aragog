"""Buoyancy of an unblended mixture on the pressure and entropy tables."""

from __future__ import annotations

import numpy as np
import pytest

from aragog.solver.entropy_solver import EntropySolver
from tests.conftest import entropy_eos_copy, entropy_eos_jax, needs_eos
from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(60)]


def _volume_derivative(eos, pressure, fraction):
    """Return entropy [J/kg/K] and the fractional volume slope [kg K/J] at fixed pressure."""
    solid = eos.solidus_entropy(pressure)
    span = eos.liquidus_entropy(pressure) - solid
    entropy = solid + fraction * span
    step = 1e-4 * span
    assert np.all((solid < entropy - step) & (entropy + step < solid + span))
    above = 1 / eos.density(pressure, entropy + step)
    below = 1 / eos.density(pressure, entropy - step)
    return entropy, eos.density(pressure, entropy) * (above - below) / (2 * step)


def _products(params, eos, pressure, entropy):
    """Return the raw adiabatic and flow coefficients [kg K/J] of both evaluators."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams, evaluate_phase

    solver = EntropySolver(params, entropy_eos=eos)
    solver.initialize()
    phase = solver.state.phase_basic
    phase.set_pressure(pressure)
    phase.set_entropy(entropy)
    phase.update()
    compiled = evaluate_phase(
        entropy_eos_jax(), PhaseParams.from_parameters(params), pressure, entropy
    )
    for state in (phase, compiled):

        def field(name):
            """Read the same physical quantity from each evaluator."""
            value = getattr(state, name)
            return np.asarray(value() if callable(value) else value)

        yield field('density') * field('dTdPs')
        # Invert the smooth positivity map to compare the product before regularisation.
        alpha = field('thermal_expansivity')
        raw = alpha - (0.5e-8) ** 2 / alpha
        yield raw * field('temperature') / field('flow_heat_capacity')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_mush_volume_derivative(validation_plot):
    """Check Zhang & Rogers (2022), B21 and B27, by differences of specific volume.

    The difference step stays inside the mush even at 0.1 and 99.9 percent melt.
    The local product must agree to one part per million before the phase blend.
    """
    pressure_gpa = np.arange(4, 133, 8)
    fraction = np.linspace(0.001, 0.999, 17)
    pressure = np.repeat(pressure_gpa * 1e9, fraction.size)
    eos = entropy_eos_copy()
    entropy, reference = _volume_derivative(eos, pressure, np.tile(fraction, pressure_gpa.size))
    assert np.all(np.isfinite(reference) & (reference != 0))
    params = _build_mushy_parameters(solver_method='bdf')
    params.phase_mixed.matprop_smooth_width = 1e-5
    params.phase_mixed.mush_buoyancy = 'local'
    products = []
    for product in _products(params, eos, pressure, entropy):
        np.testing.assert_allclose(product, reference, rtol=1e-6, atol=0)
        products.append(product)
    assert len(products) == 4
    params.phase_mixed.mush_buoyancy = 'mean'
    mean = next(_products(params, eos, pressure, entropy))
    at_solidus = np.flatnonzero(pressure == 20e9)[0]
    assert abs(mean[at_solidus] / reference[at_solidus] - 1) > 0.2

    def figure():
        """Compare local flow coefficients with the volume derivative at four pressures."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 3.6))
        for index in (0, 2, 8, 16):
            row = slice(index * fraction.size, (index + 1) * fraction.size)
            (line,) = ax.plot(
                fraction, products[1][row] * 1e6, label=f'{pressure_gpa[index]} GPa'
            )
            ax.plot(
                fraction, reference[row] * 1e6, 'o', fillstyle='none', color=line.get_color()
            )
        ax.set(
            xlabel='Melt mass fraction', ylabel=r'$\alpha T/c_\mathrm{flow}$ [$10^{-6}$ kg K/J]'
        )
        legend = ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        fig.tight_layout()
        fig.canvas.draw()
        for text in [legend, ax.xaxis.label, ax.yaxis.label, *legend.get_texts()]:
            box = text.get_window_extent()
            for line in ax.lines:
                assert not box.contains(*line.get_transform().transform(line.get_xydata()[0]))
                assert (
                    not line.get_path()
                    .transformed(line.get_transform())
                    .intersects_bbox(box, filled=False)
                )
        return fig

    validation_plot(figure, 'mush_volume_derivative')
