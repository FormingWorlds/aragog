"""The numpy and JAX right-hand sides agree inside the band of the smooth mixing-length switch.

Source: ``aragog.solver.entropy_state`` and ``aragog.jax.solver.dSdt_core_module``. Contract: on a
state whose interior gradients lie in [-3 w, 3 w] both paths give the same rates.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from tests.conftest import needs_eos

pytestmark = [pytest.mark.slow, pytest.mark.timeout(3600)]

W = 1.0e-8  # width of the smooth switch, the default


@pytest.mark.reference_pinned
@needs_eos
@pytest.mark.parametrize('w', [W, 3.0 * W], ids=['1w', '3w'])
@pytest.mark.parametrize('no_floor', [False, True], ids=['floor', 'no-floor'])
def test_numpy_and_jax_rhs_agree_inside_the_band(no_floor, w, request):
    """On a state whose interior gradients lie in [-3 w, 3 w] the numpy and JAX RHS agree to
    5e-10, and the width changes the numpy RHS there (the check is not vacuous). The floor of
    the harness exceeds the mixing-length diffusivity there; without it the drive sets kappa_h.
    A second width catches a width fixed at the default in one of the 2 paths. With the floor
    the plot shows dS/dt per node on both paths."""
    from aragog.jax.solver import dSdt_core_module
    from tests.test_jax_dsdt_core_module import (
        _build_jax_pieces,
        _build_numpy_solver,
        entropy_eos_copy,
    )

    solver = _build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    if no_floor:
        solver.parameters.energy.kappah_floor = solver.state._kappah_floor = 0.0
    solver.parameters.energy.mlt_switch_width = solver.state._mlt_switch_width = w
    args = _build_jax_pieces(solver)
    n = solver._n_stag
    assert solver.state._mlt_switch_width == args[1].mlt_switch_width == w
    r = np.asarray(args[2].radii_stag, dtype=float)
    c = 3.0 * np.sin(np.arange(1, n))  # gradient / w on the interior faces
    y = np.asarray(solver._S0, dtype=float).copy()
    y[:n] = y[:n].mean() + np.concatenate([[0.0], np.cumsum(-c * w * np.diff(r))])
    f_np = np.asarray(solver.dSdt(0.0, y)).ravel()
    g = np.asarray(solver.state._dSdr, dtype=float)[1:-1] / w
    assert np.all(np.abs(g) < 3.5) and (g > 0).any() and (g < 0).any(), g
    f_jax = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), args)).ravel()
    # the hard switch (w = 0) pair differs by 1.3e-10 on this state: rates cancel face fluxes
    np.testing.assert_allclose(f_np, f_jax, rtol=5e-10, atol=1e-30)
    solver.state._mlt_switch_width = 0.0
    f_hard = np.asarray(solver.dSdt(0.0, y)).ravel()
    assert np.max(np.abs(f_hard[:n] - f_np[:n]) / np.abs(f_np[:n])) > 1e-3
    if no_floor:
        return

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.0, 4.5))
        km = r / 1e3
        ax.plot(km, f_np[:n], '-', lw=2.4, alpha=0.5, label='NumPy')
        ax.plot(km, f_jax[:n], '--', lw=1.2, label='JAX')
        ax.set(xlabel='Radius [km]', ylabel='$dS/dt$ [J kg$^{-1}$ K$^{-1}$ yr$^{-1}$]')
        ax.set_yscale('symlog', linthresh=1e-7)  # interior rates near 1e-6, surface near -7
        ax.set_yticks([1e-6, 0.0, -1e-6, -1e-3, -1.0])
        legend = fig.legend(
            loc='center left', bbox_to_anchor=(0.76, 0.5), fontsize=8, frameon=False
        )
        fig.tight_layout(rect=(0.0, 0.0, 0.75, 1.0))
        fig.canvas.draw()  # the legend stays outside the axes, so it crosses no line
        assert not legend.get_window_extent().overlaps(ax.get_window_extent())
        for corner in ax.yaxis.label.get_window_extent().get_points():
            assert fig.bbox.contains(*corner)
        return fig

    request.getfixturevalue('validation_plot')(figure, f'mlt_switch_numpy_jax_rhs_{w / W:.0f}w')
