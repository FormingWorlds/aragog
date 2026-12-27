"""Calls of the entropy solver that end at a melt level of the lowest cell, on the real tables.

All heat flow between the cells is off and every cell loses the same power per mass, so the lowest
cell cools with ``T dS/dt = H`` and the time of each level is an integral over its own entropy.
"""

from __future__ import annotations

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from tests.conftest import entropy_eos_copy

from .test_entropy_solver_core_module_smoke import _build
from .test_phi_step_cap_armed_smoke import needs_eos

pytestmark = [
    pytest.mark.smoke,
    needs_eos,
    pytest.mark.skipif(not es._CVODE_AVAILABLE, reason='sundials4py CVODE not installed'),
]

COOLING = -2.0e-4  # heat source of every cell [W/kg]


@pytest.fixture(scope='module')
def shared_eos():
    """The entropy tables, read once for this file."""
    return entropy_eos_copy()


def _cooling_mantle(eos, start, end, levels=32, method='cvode', **energy):
    """Solver of a mantle that loses ``COOLING`` in every cell, with no heat flow between cells.

    Parameters
    ----------
    eos : EntropyEOS
        Tables.
    start : float
        Melt fraction of the lowest cell at time 0, linear in entropy; every cell has its entropy.
    end : float
        End of the call [yr].
    levels : int
        ``energy.cmb_transition_levels``.
    method : str
        ``energy.solver_method``.
    **energy
        Other fields of the energy parameters.

    Returns
    -------
    solver : EntropySolver
        Ready to solve from 0 to ``end``.
    S_sol, S_liq : float
        Solidus and liquidus entropy at the pressure of the lowest cell [J/kg/K].
    """
    s = _build(
        'quasi_steady', eos, None, solver_method=method, n_nodes=8, end_time=end,
        tidal_array=np.full(7, COOLING),
    )  # fmt: skip
    fields = dict(conduction=False, convection=False, cmb_transition_levels=levels, **energy)
    for name, value in fields.items():
        setattr(s.parameters.energy, name, value)
    bc = s.parameters.boundary_conditions
    bc.outer_boundary_condition, bc.outer_boundary_value = 4, 0.0
    bc.inner_boundary_condition, bc.inner_boundary_value = 2, 0.0
    s.initialize()
    P = s._P_stag_flat[:1]
    S_sol, S_liq = (float(f(P)[0]) for f in (eos.solidus_entropy, eos.liquidus_entropy))
    s.set_initial_entropy(np.full(s._n_stag, S_sol + start * (S_liq - S_sol)))
    return s, S_sol, S_liq


@pytest.mark.parametrize(
    ('start', 'level', 'end'), [(1.03, 1.0, 60.0), (0.80, 25 / 32, 60.0), (0.02, 0.0, 30.0)]
)
def test_a_call_ends_where_the_lowest_cell_reaches_its_next_melt_level(
    shared_eos, start, level, end
):
    """From above the liquidus, inside the transition and just above the solidus, the call ends
    early, at the first of the 33 levels below its start and nowhere else."""
    s, S_sol, S_liq = _cooling_mantle(shared_eos, start, end)
    s.solve()
    out = s.get_state()
    assert out.status == 0 and 0.0 < out.dt_actual < 0.9 * end
    assert (out.S_final[0] - S_sol) / (S_liq - S_sol) == pytest.approx(level, abs=1e-6)
