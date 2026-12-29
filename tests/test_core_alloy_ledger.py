"""Validation page, section 21: the per-call core ledger of an alloy core with an enriching outer core.

A call that crosses no table node follows the rule of the core ledger closure
(``docs/Validation/core.md``): below 2e-6 of its CMB heat at the default tolerances, falling at
least 20 times at 1000 times tighter tolerances or to below the round-off floor. The Fe-O tables
are linear between nodes, so the boundary capacity steps where the boundary pressure crosses a
node, and CVODE integrates across the step without a stop there. The residual of such a call then
depends on where inside a solver step the crossing lies, so its ratio between two tolerances says
little: it stays below 1e-5 at the default tolerances, below 2e-6 at 1000 times and below 2e-7 at
1e4 times tighter ones (tests/test_core_alloy_ledger_slow.py). A call across the onset stays below
1e-6 at both tolerances.
The alloy (O 0.01, Si 0.04, H 0.002) nucleates its inner core at 4671.9 K on the solver core,
above the solidus temperature of the test mantle at the CMB (4571.4 K); the mantle base starts
300 K below the onset, below its solidus. The same alloy runs enriched on the tabulated core of the
PALEOS ledger tests (onset 4197.9 K).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from aragog.core.regime import refuse_unmodelled_regime
from tests.conftest import PALEOS_CUT as CUT
from tests.conftest import entropy_eos_copy, needs_eos, write_core
from tests.test_core_alloy_enrichment import _node_crossing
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
@pytest.mark.parametrize('path', ['gaussian', 'table'])
def test_an_enriched_call_across_the_onset_converges_with_the_tolerance(
    shared_eos, request, path
):
    """A call from 1e-3 K above the onset crosses it, and its residual stays below 1e-6 at the
    default and at 1000 times tighter tolerances (measured at most 7.9e-8 on the solver core and
    3.2e-7 on the tabulated core). The slope of the capacity steps at the onset, so the ratio of
    the two depends on the place of the crossing in a solver step."""
    params = _params(request, path, ENRICHED)
    probe = _build('core_module', shared_eos, {**UNENRICHED_PARAMS, **params})
    s_mantle, t_onset = _mantle_entropy(shared_eos, probe), probe._core_module_budget.t_onset
    (loose, tight), ends = _residuals(shared_eos, params, t_onset + 1e-3, s_mantle)
    assert max(ends) < t_onset
    assert abs(loose) < 1e-6 and abs(tight) < 1e-6, (loose, tight)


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
    _, t_node = _node_crossing(probe._core_module_budget, below_onset)
    return params, _mantle_entropy(eos, probe), t_node


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    ('path', 'alloy', 'below_onset', 'offset'),
    [
        ('gaussian', ENRICHED, 55.0, 1e-3),
        ('gaussian', ALLOY, 55.0, 1e-3),
        ('gaussian', ENRICHED, 55.0, 1e-2),
        ('gaussian', ALLOY, 55.0, 1e-2),
        ('table', ENRICHED, 50.0, 2e-4),
        ('table', ENRICHED, 50.0, 1e-2),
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
    shared_eos, request, path, alloy, below_onset, offset
):
    """A call from ``offset`` K above the temperature where the boundary pressure falls to a
    liquidus table node (55 K below the onset on the solver core, 50 K on the tabulated core).
    Across the node a call closes to 1e-5 at the default and to 2e-6 at 1000 times tighter
    tolerances. The capacity steps by 0.16 to 0.44 % there, so the residual has either sign and
    moves with the place of the crossing in a solver step (measured over starts 5 to 10 % of
    ``offset`` apart: at most 1.21e-6 and 4.6e-7). Above the node a call closes to 2e-6 and
    falls 20 times or to below 1 float spacing of T_core over its change (tight residuals at most
    1.6e-10)."""
    params, s_mantle, t_node = _node_call(shared_eos, request, path, alloy, below_onset)
    t_start = t_node + offset
    (loose, tight), ends = _residuals(shared_eos, params, t_start, s_mantle)
    crosses = offset < 2e-3
    assert all((t < t_node) == crosses for t in ends), ends
    if crosses:
        assert abs(loose) < 1e-5 and abs(tight) < 2e-6, (loose, tight)
        return
    floor = float(np.spacing(t_start)) / abs(ends[1] - t_start)
    assert _closes(loose, tight, 2e-6, 20.0, floor), (loose, tight)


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
