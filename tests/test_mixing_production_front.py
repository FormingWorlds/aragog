"""Mixing heat flux under the mixing-length chemical eddy diffusivity at a moving melting
front: no flux between pure-melt cells and no step in the flux.

The case sweeps a near-adiabatic column through the liquidus and compares the flux of the code
with the bracket form dS/dr - [phi dS_liq/dP + (1 - phi) dS_sol/dP] dP/dr times the tanh
smoothing of the face, and with that form under a hard switch at the face, all evaluated in the
test on the same state. The file imports no name that only the cell-fraction form defines,
so it also runs against a source with the bracket form.

Module under test: ``aragog.solver.entropy_state`` (mixing block). Physics context:
../docs/Explanations/two_phase_flow.md, ../docs/Validation/mixing_flux.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from aragog.solver.entropy_state import _spider_get_smoothing
from tests.conftest import (
    EOS_DIR,
    assert_legend_clear,
    entropy_eos_copy,
    needs_eos,
    opaque_legend,
)
from tests.test_entropy_solver_core_module_smoke import _build

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(60)]


def _bracket_jmix(st):
    """Mixing flux of the bracket form with the SPIDER tanh smoothing (width 0.01) at the face,
    from the quantities of the state's last update [W/m^2]."""
    eos = st.phase_basic._eos
    p = np.asarray(st.phase_basic.pressure).ravel()
    phi = np.asarray(st.phase_basic.melt_fraction()).ravel()
    slope = phi * eos.liquidus_entropy_dP(p) + (1.0 - phi) * eos.solidus_entropy_dP(p)
    bracket = st._dSdr - slope * st._dP_dr_basic
    g_face = (st._entropy_basic - st._S_sol_basic) / st._dS_phase_basic
    rho = np.asarray(st._rho_basic_diag)
    j = -st._kappac * rho * st._T_fus_basic * bracket * _spider_get_smoothing(g_face, 0.01)
    j[0] = j[-1] = 0.0
    return j


DSDR_ADIABAT = -1.0e-6  # entropy gradient of the near-adiabatic column [J/kg/K/m]


def _production_sweep(n_steps):
    """A 19-cell column with dS/dr = DSDR_ADIABAT and the mixing-length kappa_c
    (eddy_diffusivity_chemical = 1), shifted in entropy so that the middle cell goes from
    gphi 1.05 to 0.95 in ``n_steps`` equal steps. Returns gphi of the cells, the flux of the
    code, the bracket form and the bracket form with a hard switch at face gphi = 1, and
    kappa_c, each per state."""
    s = _build('quasi_steady', entropy_eos_copy(EOS_DIR), n_nodes=20)
    s.parameters.energy.mixing = True
    s.parameters.energy.eddy_diffusivity_chemical = 1.0
    s.initialize()
    st = s.state
    eos = st.phase_staggered._eos
    p = np.ravel(np.asarray(st.phase_staggered.pressure, dtype=float))
    s_sol, s_liq = np.ravel(eos.solidus_entropy(p)), np.ravel(eos.liquidus_entropy(p))
    r = np.ravel(st._evaluator.mesh.staggered.radii)
    shape = DSDR_ADIABAT * (r - r[0])
    k = p.size // 2
    mid, width = s_liq[k] - shape[k], s_liq[k] - s_sol[k]
    out = {key: [] for key in ('g', 'new', 'old', 'hard', 'kappac')}
    for s0 in np.linspace(mid + 0.05 * width, mid - 0.05 * width, n_steps + 1):
        y = s0 + shape
        s.dSdt(0.0, y)
        old = _bracket_jmix(st)
        g_face = (st._entropy_basic - st._S_sol_basic) / st._dS_phase_basic
        smth = _spider_get_smoothing(g_face, 0.01)
        hard = np.divide(old, smth, out=np.zeros_like(old), where=smth > 0) * (g_face < 1.0)
        out['g'].append((y - s_sol) / (s_liq - s_sol))
        out['new'].append(np.ravel(st._jmix_heat).copy())
        out['old'].append(old)
        out['hard'].append(hard)
        out['kappac'].append(np.ravel(st._kappac).copy())
    return {key: np.array(v) for key, v in out.items()}


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_production_kappa_c_front_has_no_flux_in_pure_melt_and_no_step(validation_plot):
    """With the mixing-length kappa_c on a near-adiabatic column (dS/dr = -1e-6 J/kg/K/m)
    swept through the liquidus, every face between 2 cells at gphi 1.02 or more carries
    exactly 0, where the bracket form keeps its tanh tail; this check separates the bracket
    form. The largest step of the flux falls 10 times when the sweep step falls 10 times (8 to
    12), as for a flux continuous in the entropy, which the bracket form also is; a hard switch
    at face gphi = 1 keeps its step at every sweep step, and the step ratio separates it."""
    sweeps = {n: _production_sweep(n) for n in (20, 200, 2000)}
    fine = sweeps[2000]
    assert np.all(fine['kappac'][:, 1:-1] > 0.0)
    melt = np.zeros(fine['new'].shape, bool)
    melt[:, 1:-1] = (fine['g'][:, :-1] >= 1.02) & (fine['g'][:, 1:] >= 1.02)
    assert melt.sum() > melt.shape[0]
    assert np.all(fine['new'][melt] == 0.0)
    assert np.abs(fine['old'][melt]).max() > 1.0e6
    step = {
        key: np.array([np.abs(np.diff(sw[key], axis=0)).max() for sw in sweeps.values()])
        for key in ('new', 'old', 'hard')
    }
    ratio_new = step['new'][:-1] / step['new'][1:]
    assert np.all((ratio_new > 8.0) & (ratio_new < 12.0)), ratio_new
    assert np.all(step['hard'][1:] > 0.5 * step['hard'][:-1]), step['hard']
    assert step['hard'][-1] > 100.0 * step['new'][-1]
    mid = sweeps[200]
    i = int(np.argmin(np.abs(mid['g'][:, mid['g'].shape[1] // 2] - 1.0)))
    g_face = np.full(mid['new'].shape[1], np.nan)
    g_face[1:-1] = 0.5 * (mid['g'][i, :-1] + mid['g'][i, 1:])
    dg = 0.1 / np.array(list(sweeps))

    def column():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.semilogy(g_face, np.abs(mid['old'][i]) + 1.0, '--', color='C1', label='bracket form')
        ax.semilogy(
            g_face, np.abs(mid['new'][i]) + 1.0, 'o-', color='C0', ms=3, label='cell fractions'
        )
        ax.axvline(1.02, color=plt.rcParams['text.color'], lw=0.8, alpha=0.5)
        ax.set_xlabel(r'$g$ at the face (mean of the 2 cells)')
        ax.set_ylabel(r'$|J_\mathrm{mix}| + 1$ [W/m$^2$]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    def steps():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        ax.loglog(dg, step['new'], 'o-', color='C0', lw=2.5, label='cell fractions')
        ax.loglog(dg, step['old'], '^:', color='C1', label='bracket form')
        ax.loglog(dg, step['hard'], 's--', color='C2', label='hard face switch')
        ax.minorticks_off()
        ax.set_xlabel(r'sweep step in $g$')
        ax.set_ylabel(r'largest step of $J_\mathrm{mix}$ [W/m$^2$]')
        opaque_legend(ax, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(column, 'mixing_production_column')
    validation_plot(steps, 'mixing_production_steps')
