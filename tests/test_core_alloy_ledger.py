"""Validation page, section 21: the per-call core ledger of an alloy core with an enriching outer core.

A call that crosses no table node follows the rule of the core ledger closure
(``docs/Validation/core.md``): below 2e-6 of its CMB heat at the default tolerances, falling at
least 20 times at 1000 times tighter tolerances. The Fe-O tables are linear between nodes, so the
boundary capacity steps where the boundary pressure crosses a node, and CVODE integrates across the
step without a stop there: such a call stays below 1e-5 and falls at least 5 times (on the
tabulated core it only stays below 1e-5), and a call across the onset of the alloy core below
1e-5, falling at least 5 times (2 times on the tabulated core). The alloy (O 0.01,
C 0.005, Si 0.04, H 0.002) nucleates its inner core at 4361 K on the test core, below the solidus
temperature of the test mantle at the CMB, so the mantle base starts 300 K below the onset and
below its solidus, and the core cools by about 2e-8 K per yr. The same alloy also runs on the
tabulated core of the PALEOS ledger tests (onset 3924.2 K); with all D = 1 that core is snow and then
fully frozen below its onset, so only the enriched alloy runs there.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from tests.conftest import PALEOS_CUT as CUT
from tests.conftest import entropy_eos_copy, needs_eos, write_core
from tests.test_entropy_solver_core_module_smoke import (
    UNENRICHED_PARAMS,
    _build,
    needs_cvode,
)

pytestmark = [pytest.mark.smoke, needs_eos, needs_cvode]

ALLOY = {'melting_curve': 'alloy', 'w_O': 0.01, 'w_C': 0.005, 'w_Si': 0.04, 'w_H': 0.002}
# Expansivities: the linear entries of the Zalmoxis core alloy law (core_alloy.py, LINEAR_BETA)
ENRICHED = ALLOY | {
    'D_O': 0.0,
    'D_C': 0.33,
    'D_H': 0.7,
    'beta_O': 7.0 / 8.65,
    'beta_C': 1.3,
    'beta_Si': 7.0 / 9.55,
    'beta_H': 7.0 / 0.975,
}
CALL_YR = 1.0e5  # cools the core by about 2e-3 K
NODE_STEP = 5e9  # [Pa] node spacing of the Fe-O tables


@pytest.fixture(scope='module')
def shared_eos():
    return entropy_eos_copy()


@pytest.fixture(scope='module')
def table(tmp_path_factory):
    """The PALEOS settings of the tabulated core ledger tests (Gaussian Earth core on 201 nodes)."""
    core, _ = write_core(tmp_path_factory.mktemp('core') / 'core.npz', n=201)
    return dict(
        profile_source='paleos',
        core_liquid_table=str(CUT),
        core_profile_file=str(core),
        ds_fusion=172.8,
        icn_width=10.0,
        q_radio=0.0,
        ra_crit_cmb=450.0,
    )


def _params(request, path, alloy):
    """The alloy settings on the solver core ('gaussian') or on the tabulated core ('table')."""
    return alloy if path == 'gaussian' else {**request.getfixturevalue('table'), **alloy}


def _mantle_entropy(eos, solver):
    """Mantle entropy whose CMB temperature is 300 K below the onset."""
    p_cmb = solver._P_basic_flat[:1]
    target = solver._core_module_budget.t_onset - 300.0
    solidus = float(eos.solidus_entropy(p_cmb)[0])
    return brentq(
        lambda s: float(eos.temperature(p_cmb, np.array([s]))[0]) - target, 0.0, solidus
    )


def _call(eos, params, t_start, s_mantle, sf):
    """Residual of one call over its CMB heat, and the end temperature."""
    solver = _build(
        'core_module',
        eos,
        {**UNENRICHED_PARAMS, **params},
        end_time=CALL_YR,
        solver_method='cvode',
    )
    solver.set_initial_core_temperature(t_start)
    solver.set_initial_entropy(np.full(solver._n_stag, s_mantle))
    solver._atol_sf = sf
    solver.parameters.solver.rtol *= sf
    solver.solve()
    out = solver.get_state()
    cmb = out.step_dE_F_cmb_J
    return (out.step_dE_core_J + cmb) / cmb, float(solver._solution.y[solver._n_stag + 1, -1])


def _residuals(eos, params, t_start, s_mantle, scales=(1.0, 1.0e-3)):
    """The residual at each tolerance scale (default: the default and 1000 times tighter
    tolerances), and the end temperatures."""
    runs = [_call(eos, params, t_start, s_mantle, sf) for sf in scales]
    return [r for r, _ in runs], [t for _, t in runs]


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('path', 'fall'), [('gaussian', 5.0), ('table', 2.0)])
def test_an_enriched_call_across_the_onset_converges_with_the_tolerance(
    shared_eos, request, path, fall
):
    """A call from 1e-3 K above the onset crosses it; its residual is below 1e-5 and falls at
    least ``fall`` times at 1000 times tighter tolerances (over 5 starts 0 to 4 float spacings
    apart: 9.6 to 67 times on the solver core, 4.6 to 16 times on the tabulated core)."""
    params = _params(request, path, ENRICHED)
    probe = _build('core_module', shared_eos, {**UNENRICHED_PARAMS, **params})
    s_mantle, t_onset = _mantle_entropy(shared_eos, probe), probe._core_module_budget.t_onset
    (loose, tight), ends = _residuals(shared_eos, params, t_onset + 1e-3, s_mantle)
    assert max(ends) < t_onset
    assert abs(loose) < 1e-5 and abs(loose) > fall * abs(tight), (loose, tight)


def _node_temperature(budget, node, below_onset):
    def pressure(t):
        return float(budget.profiles.pressure(budget.r_icb(t)))

    return brentq(
        lambda t: pressure(t) - node, budget.t_freeze, budget.t_onset - below_onset, xtol=1e-13
    )


def _closes(loose, tight, bound, fall, floor=0.0):
    """True when the residual is below ``bound`` at the default tolerances and falls ``fall``
    times at the tight ones, or the tight residual is below the round-off ``floor``."""
    return abs(loose) < bound and (abs(loose) > fall * abs(tight) or abs(tight) < floor)


def test_the_round_off_floor_admits_only_a_residual_below_it():
    """Canary of the floor branch: a tight residual at 10 times the floor that falls less than
    20 times fails, the same residual at a tenth of the floor passes."""
    floor = 4.6e-10
    assert not _closes(1e-8, 10.0 * floor, 2e-6, 20.0, floor)
    assert _closes(1e-9, 0.1 * floor, 2e-6, 20.0, floor)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('path', 'alloy', 'below_onset', 'offset', 'bound', 'fall'),
    [
        ('gaussian', ENRICHED, 55.0, 1e-3, 1e-5, 5.0),
        ('gaussian', ALLOY, 55.0, 1e-3, 1e-5, 5.0),
        ('gaussian', ENRICHED, 55.0, 1e-2, 2e-6, 20.0),
        ('gaussian', ALLOY, 55.0, 1e-2, 2e-6, 20.0),
        ('table', ENRICHED, 50.0, 2e-4, 1e-5, None),
        ('table', ENRICHED, 50.0, 1e-2, 2e-6, 20.0),
    ],
    ids=[
        'enriched',
        'fixed',
        'enriched-no-node',
        'fixed-no-node',
        'table-enriched',
        'table-enriched-no-node',
    ],
)
def test_a_call_near_a_liquidus_table_node_closes_its_ledger(
    shared_eos, request, path, alloy, below_onset, offset, bound, fall
):
    """A call from ``offset`` K above the temperature where the boundary pressure falls to a
    liquidus table node (55 K below the onset on the solver core, 50 K on the tabulated core).
    Across the node a call closes to 1e-5 and falls at least 5 times at 1000 times tighter
    tolerances (over 5 starts 0 to 4 float spacings apart: 12.6 to 13.4 times enriched, 78 to
    135 times fixed). On the tabulated core (235 GPa node) the residual has no measurable fall
    (0.6 to 3.4 times over the same starts), so the call only closes to 1e-5 at both tolerances
    (measured at most 5.0e-7). Above the node a call closes to 2e-6 and falls 20 times or to below 1
    float spacing of T_core over its change (measured -4.3e-9 to -1.9e-10 enriched, -3.7e-9
    to -2.0e-10 fixed, -2.8e-9 to -1.7e-10 tabulated, against floors near 4.6e-10 and 7.8e-10)."""
    params = _params(request, path, alloy)
    probe = _build('core_module', shared_eos, {**UNENRICHED_PARAMS, **params})
    budget = probe._core_module_budget
    t0 = budget.t_onset - below_onset
    node = NODE_STEP * math.floor(float(budget.profiles.pressure(budget.r_icb(t0))) / NODE_STEP)
    t_node = _node_temperature(budget, node, below_onset)
    s_mantle = _mantle_entropy(shared_eos, probe)
    t_start = t_node + offset
    (loose, tight), ends = _residuals(shared_eos, params, t_start, s_mantle)
    assert all((t < t_node) == (offset < 2e-3) for t in ends), ends
    if fall is None:  # no measurable fall over 5 perturbed starts: a bound at both tolerances
        assert abs(loose) < bound and abs(tight) < bound, (loose, tight)
        return
    floor = float(np.spacing(t_start)) / abs(ends[1] - t_start)
    assert _closes(loose, tight, bound, fall, floor if offset > 2e-3 else 0.0), (loose, tight)
