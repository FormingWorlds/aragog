"""Validation page, section 21: the per-call core ledger of an alloy core with an enriching outer core.

A call that crosses no table node follows the rule of the core ledger closure
(``docs/Validation/core.md``): below 2e-6 of its CMB heat at the default tolerances, falling at
least 20 times at 1000 times tighter tolerances or to below the round-off floor. The Fe-O tables
are linear between nodes, so the boundary capacity steps where the boundary pressure crosses a
node, and CVODE integrates across the step without a stop there: such a call stays below 1e-5 and
falls at least 2 times on the solver core (at least 20 times at 1e4 times tighter tolerances, a
slow test) and 5 times on the tabulated core. A call across the onset stays below 1e-5 and falls at
least 5 times on the solver core; on the tabulated core it stays below 1e-6 at both tolerances.
The alloy (O 0.01, Si 0.04, H 0.002) nucleates its inner core at 4671.9 K on the solver core,
above the solidus temperature of the test mantle at the CMB (4571.4 K); the mantle base starts
300 K below the onset, below its solidus. The same alloy runs enriched on the tabulated core of the
PALEOS ledger tests (onset 4197.9 K).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from aragog.core.regime import refuse_unmodelled_regime
from tests.conftest import PALEOS_CUT as CUT
from tests.conftest import entropy_eos_copy, needs_eos, write_core
from tests.test_entropy_solver_core_module_smoke import (
    UNENRICHED_PARAMS,
    _build,
    needs_cvode,
)

pytestmark = [pytest.mark.smoke, needs_eos, needs_cvode]

ALLOY = {'melting_curve': 'alloy', 'w_O': 0.01, 'w_Si': 0.04, 'w_H': 0.002}
# Expansivities: the linear entries of the Zalmoxis core alloy law (core_alloy.py, LINEAR_BETA)
ENRICHED = ALLOY | {
    'D_O': 0.0,
    'D_H': 0.7,
    'beta_O': 7.0 / 8.65,
    'beta_Si': 7.0 / 9.55,
    'beta_H': 7.0 / 0.975,
}
CALL_YR = 1.0e5  # cools the core by 4e-4 to 8e-3 K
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
@pytest.mark.parametrize(('path', 'fall'), [('gaussian', 5.0), ('table', None)])
def test_an_enriched_call_across_the_onset_converges_with_the_tolerance(
    shared_eos, request, path, fall
):
    """A call from 1e-3 K above the onset crosses it. On the solver core its residual is below
    1e-5 and falls at least 5 times at 1000 times tighter tolerances (over 5 starts 0 to 4 float
    spacings apart: 9.7 to 89 times). On the tabulated core the fall is not measurable (0.61 to
    18.7 times over the same starts), so the residual stays below 1e-6 at both tolerances
    (measured at most 3.9e-8)."""
    params = _params(request, path, ENRICHED)
    probe = _build('core_module', shared_eos, {**UNENRICHED_PARAMS, **params})
    s_mantle, t_onset = _mantle_entropy(shared_eos, probe), probe._core_module_budget.t_onset
    (loose, tight), ends = _residuals(shared_eos, params, t_onset + 1e-3, s_mantle)
    assert max(ends) < t_onset
    if fall is None:
        assert abs(loose) < 1e-6 and abs(tight) < 1e-6, (loose, tight)
        return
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


def _node_call(eos, request, path, alloy, below_onset):
    """The settings, mantle entropy and node temperature of a call near the liquidus table node
    that the boundary pressure reaches about ``below_onset`` K below the onset."""
    params = _params(request, path, alloy)
    probe = _build('core_module', eos, {**UNENRICHED_PARAMS, **params})
    budget = probe._core_module_budget
    t0 = budget.t_onset - below_onset
    node = NODE_STEP * math.floor(float(budget.profiles.pressure(budget.r_icb(t0))) / NODE_STEP)
    return params, _mantle_entropy(eos, probe), _node_temperature(budget, node, below_onset)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('path', 'alloy', 'below_onset', 'offset', 'bound', 'fall'),
    [
        ('gaussian', ENRICHED, 55.0, 1e-3, 1e-5, 2.0),
        ('gaussian', ALLOY, 55.0, 1e-3, 1e-5, 2.0),
        ('gaussian', ENRICHED, 55.0, 1e-2, 2e-6, 20.0),
        ('gaussian', ALLOY, 55.0, 1e-2, 2e-6, 20.0),
        ('table', ENRICHED, 50.0, 2e-4, 1e-5, 5.0),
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
    Across the node a call closes to 1e-5 and falls at least 2 times at 1000 times tighter
    tolerances on the solver core (over 5 starts 0 to 4 float spacings apart: 3.36 to 3.37 times
    enriched at 300 GPa, 2.49 times fixed at 285 GPa) and 5 times on the tabulated core (10.3 to
    10.8 times at 270 GPa). Above the node a call closes to 2e-6 and falls 20 times or to below 1
    float spacing of T_core over its change (tight residuals -1.9e-10 to -2.2e-10 enriched and
    fixed, -1.2e-10 to -1.4e-10 tabulated, against floors near 4.9e-10, 5.6e-10 and 2.6e-9)."""
    params, s_mantle, t_node = _node_call(shared_eos, request, path, alloy, below_onset)
    t_start = t_node + offset
    (loose, tight), ends = _residuals(shared_eos, params, t_start, s_mantle)
    assert all((t < t_node) == (offset < 2e-3) for t in ends), ends
    floor = float(np.spacing(t_start)) / abs(ends[1] - t_start)
    assert _closes(loose, tight, bound, fall, floor if offset > 2e-3 else 0.0), (loose, tight)


@pytest.mark.slow
@pytest.mark.timeout(2400)
@pytest.mark.physics_invariant
@pytest.mark.parametrize('alloy', [ENRICHED, ALLOY], ids=['enriched', 'fixed'])
def test_a_call_across_a_node_converges_at_tighter_tolerances(shared_eos, request, alloy):
    """The node calls of the solver core at the default and at 1e4 times tighter tolerances: the
    residual falls at least 20 times (over 5 starts 0 to 4 float spacings apart: 91 to 156 times
    enriched, 48 to 1150 times fixed), so the small fall at 1e3 times tighter tolerances does not
    stop the convergence."""
    params, s_mantle, t_node = _node_call(shared_eos, request, 'gaussian', alloy, 55.0)
    (loose, tightest), ends = _residuals(
        shared_eos, params, t_node + 1e-3, s_mantle, (1.0, 1e-4)
    )
    assert all(t < t_node for t in ends), ends
    assert abs(loose) < 1e-5 and abs(loose) > 20.0 * abs(tightest), (loose, tightest)


def test_an_enriched_core_at_its_freeze_out_with_liquid_left_is_refused(shared_eos):
    """The enriched core of the solver tests reaches its freeze-out temperature with 0.079 of its
    mass still liquid. At and below that temperature the budget books the solid capacity and no
    latent heat for that liquid, so the guard refuses the state; 1e-3 K above it the inner core
    grows from the centre and the state is accepted."""
    probe = _build('core_module', shared_eos, {**UNENRICHED_PARAMS, **ENRICHED})
    budget, p = probe._core_module_budget, probe._core_module_budget.profiles
    t_freeze = budget.t_freeze
    outer = 1.0 - float(p.enclosed_mass(budget.r_icb(t_freeze - 1e-3))) / float(
        p.enclosed_mass(p.r_cmb)
    )
    assert outer > 5.0 * budget.outer_floor, outer
    for t in (t_freeze, t_freeze - 1e-3):
        with pytest.raises(ValueError, match='freeze-out'):
            refuse_unmodelled_regime(budget, [t])
    refuse_unmodelled_regime(budget, [t_freeze + 1e-3])
