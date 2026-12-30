"""The Jacobian from a few forward products equals the dense one, and its check finds misfits.

Module under test: ``aragog.solver.cvode_jax``. Invariants: with the rates of a run without a lid
or a stratified core, the callback of the factory writes the matrix of ``jax.jacrev`` of the same
nondimensional rates and never compiles the reverse form; a rate that depends on a distant state
gives the dense matrix from the call that shows it on, with 1 warning; a state that is not finite
gives the dense matrix for that call only.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import logging

import pytest

jax = pytest.importorskip('jax')

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from aragog.jax.nondim import NonDimScales  # noqa: E402
from aragog.jax.phase import PhaseParams, entropy_at_basic_nodes, evaluate_phase  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from aragog.solver import cvode_jax as cj  # noqa: E402
from tests.conftest import entropy_eos_jax, make_mesh, needs_eos  # noqa: E402
from tests.test_cvode_jax_cache import _make_bc, _make_radio_tuple  # noqa: E402
from tests.test_cvode_jax_programs import _budget  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300), needs_eos]

EXTRA = {'quasi_steady': (), 'energy_balance': (1e-6,), 'core_module': (1e-6, 4000.0)}
S_REF = 3e3  # reference entropy [J/kg/K]
TOL = 1e-12  # of the largest entry of the row
# Independent phase fractions can amplify round-off in the derivative of thermal expansivity.
ROUGH_TOL = 1e-7
PROFILE_TOL = {
    'independent phases': ROUGH_TOL,
    # On the liquidus the slope of the smoothed clamp of the thermal expansivity cancels.
    'liquidus': 1e-10,
    'above the liquidus': 1e-10,
    # The tables are flat at the highest entropies, where the slope of their interpolation cancels.
    'table range': 1e-6,
}
LOCAL_CREEP = SolidRheologyParams(enabled=True, stress_closure_mode='local')
SINKING = dict(grav_sep=True, viscosity_liquid=0.1)
PHASES = {
    'convection': dict(viscosity_liquid=0.1),
    'melt drag': dict(SINKING, separation_viscosity='melt'),
    'mixture drag': dict(SINKING, separation_viscosity='mixture'),
    # The floor keeps the rows of cells without convection far above the round-off of their terms.
    'sub-cell faces': dict(
        SINKING, separation_viscosity='mixture', separation_subcell=True, kappah_floor=10.0
    ),
    'mixing': dict(SINKING, mixing=True, kappah_floor=10.0),
    'creep': dict(SINKING, mixing=True, rheology=LOCAL_CREEP),
}


JACOBIAN_FORM = cj._jacobian_form


def _recorded_form(run, local, dense, size, info):
    """``_jacobian_form`` that adds the kind of each program that it runs to ``info['programs']``."""
    info['programs'] = []

    def observe(kind, *call):
        info['programs'].append(kind)
        return run(kind, *call)

    return JACOBIAN_FORM(observe, local, dense, size, info)


def _state_scale(mode, n):
    """Scales of the entropies [J/kg/K], the CMB slope [J/kg/K/m] and the core temperature [K]."""
    return np.array([S_REF] * n + [*EXTRA[mode]])


def _build(mode, params, n=10, heat=0.0, radio=(), **kw):
    """RHS, Jacobian and info of a factory without a lid on ``n`` cells, with the CMB flux law of
    core_module that takes the critical Rayleigh number from the top cell."""
    mesh = kw.pop('mesh', None) or make_mesh(N=n)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cj, '_jacobian_form', _recorded_form)
        return cj.build_jax_rhs_and_jacobian(
            eos_jax=entropy_eos_jax(),
            phase_params=params,
            mesh_arrays=mesh,
            boundary_params=kw.pop('bc', _make_bc(mesh, 1, 2 if mode == 'quasi_steady' else 1)),
            heating_array=np.full(n, heat),
            scales=NonDimScales(state_scale=_state_scale(mode, n), t_ref=3e-3),
            core_bc_mode=mode,
            radio_isotope_params=radio,
            core_module_budget=_budget() if mode == 'core_module' else None,
            **kw,
        )


def _strong_radio():
    """2 isotopes that heat by about 1 W/kg, so that the derivative of heat / T shows in a row."""
    heat_production, *rest = _make_radio_tuple()
    return (1e14 * heat_production, *rest)


def _columns(n):
    """Entropy profiles [J/kg/K] by name, with the melt fraction of each cell before clipping."""
    eos, mesh = entropy_eos_jax(), make_mesh(N=n)
    solid = np.asarray(eos.solidus_entropy(mesh.P_stag))
    liquid = np.asarray(eos.liquidus_entropy(mesh.P_stag))
    x, cell = np.linspace(0.0, 1.0, n), np.arange(n)
    noise = 0.02 * np.random.default_rng(3).standard_normal(n)
    melt = {
        'molten': 1.2 - 0.1 * x,
        'front': np.select([cell < 3, cell == 3], [0.58, 0.8], 1.03) - 0.01 * x,
        'half molten': 0.8 - 0.5 * x,
        'solid': -0.05 - 0.3 * x,
        'disturbed': 0.8 - 0.5 * x + noise,
        'all phases': 1.3 - 1.7 * x + noise,
    }
    return {name: (solid + f * (liquid - solid), f) for name, f in melt.items()}


def _states(mode, n=10):
    """Nondimensional states of ``mode`` on the profiles of ``_columns``, with a hot core."""
    core = {'quasi_steady': [], 'energy_balance': [-1e-4], 'core_module': [-1e-4, 6000.0]}[mode]
    scale = _state_scale(mode, n)
    return {k: np.array([*s, *core]) / scale for k, (s, _) in _columns(n).items()}


def _dense(mode, rhs, radio=False, derivative=jax.jacrev):
    """The full ``derivative`` of the nondimensional rates with the inputs of the factory of
    ``rhs``, as a function of the state and the nondimensional time."""
    data, consts = rhs.program_args

    def rates(y, t, data):
        return cj._eval_core(mode, radio, t, y, data, consts)

    program = jax.jit(derivative(rates))
    return lambda y, t=0.5: np.asarray(program(y, t, data))


def _call(jac, y):
    """The matrix that the CVODE callback ``jac`` writes for the state ``y``."""
    J = np.full((y.size, y.size), np.nan)
    assert jac(0.5, y, None, J) == 0
    return J


def _row_error(J, reference):
    """Largest error of each row over the largest reference entry of the row, 0 for equal rows."""
    miss = np.abs(J - reference).max(axis=1)
    return np.divide(miss, np.abs(reference).max(axis=1), out=miss, where=miss > 0)


@pytest.fixture
def distant(monkeypatch):
    """Multiply the nondimensional rate ``row`` by ``own`` and add ``size`` times the state ``far``,
    in every program traced after the call, from the nondimensional time ``start`` on."""
    rates = cj._eval_core

    def plant(row, far, size, start=0.0, own=1.0):
        def changed(mode, radio, t, y, data, consts):
            f, on = rates(mode, radio, t, y, data, consts), t >= start
            return f.at[row].multiply(jnp.where(on, own, 1.0)).at[row].add(on * size * y[far])

        monkeypatch.setattr(cj, '_eval_core', changed)
        cj.clear_jit_cache()

    yield plant
    cj.clear_jit_cache()


def test_the_profiles_hold_the_phases_of_their_names():
    """The profiles cover melt, solid and mush: 1 cell of the front lies between the bed and the
    melt, and 'all phases' holds all 3."""
    eos, mesh = entropy_eos_jax(), make_mesh(N=10)
    melt = {}
    for name, (entropy, expected) in _columns(10).items():
        melt[name] = np.asarray(eos.melt_fraction(mesh.P_stag, jnp.asarray(entropy)))
        np.testing.assert_allclose(melt[name], np.clip(expected, 0, 1), atol=1e-14, rtol=0)
    assert np.all((melt['half molten'] > 0) & (melt['half molten'] < 1))
    assert np.all(melt['molten'] == 1) and np.all(melt['solid'] == 0)
    assert np.sum((melt['front'] > 0.6) & (melt['front'] < 1)) == 1
    assert np.all((melt['disturbed'] > 0) & (melt['disturbed'] < 1))
    assert {0.0, 1.0} < set(melt['all phases'])


def test_each_setting_changes_the_rates():
    """Between any 2 settings of ``PHASES`` and the 2 heat sources at least 1 rate changes by more
    than 0.1 %, so each case of the test against the dense matrix is a case of its own. Rates
    below 1e-9 of the largest one of their profile do not count."""
    cases = [(PhaseParams(**p), {}) for p in PHASES.values()]
    cases += [(cases[0][0], dict(heat=1.0)), (cases[0][0], dict(radio=_strong_radio()))]
    states, rates = np.stack([*_states('energy_balance').values()]), []
    for params, sources in cases:
        rhs, f = _build('energy_balance', params, **sources)[0], np.zeros_like(states)
        for y, out in zip(states, f, strict=True):
            assert rhs(0.5, y, out) == 0
        rates.append(f)
    for a, b in itertools.combinations(rates, 2):
        size = np.abs(a).clip(1e-9 * np.abs(a).max(axis=1, keepdims=True))
        assert (np.abs(a - b) / size).max() > 1e-3


@pytest.mark.parametrize('phase', PHASES)
@pytest.mark.parametrize('mode', ['energy_balance', 'core_module'])
def test_the_callback_writes_the_dense_jacobian(mode, phase):
    """With and without separation and mixing, with both drags, with the melt fractions of the
    profile inside the cells and with local creep, on molten, mushy, solid and mixed profiles,
    heated by tides [W/kg] and radionuclides."""
    rhs, jac, info = _build(mode, PhaseParams(**PHASES[phase]), heat=1.0, radio=_strong_radio())
    dense = _dense(mode, rhs, radio=True)
    for name, y in _states(mode).items():
        reference = dense(y)
        assert np.isfinite(reference).all() and np.abs(reference).max() > 0
        assert _row_error(_call(jac, y), reference).max() <= TOL, name
    assert set(info['programs']) == {'jac'}


@pytest.mark.parametrize('phase', ['mixing', 'sub-cell faces'])
@pytest.mark.parametrize(
    'mode, n',
    [*[('quasi_steady', n) for n in (3, 9, 11)], ('energy_balance', 320), ('core_module', 320)],
)
def test_the_callback_writes_the_dense_jacobian_on_other_meshes(mode, n, phase):
    """The same without a core state, on the smallest mesh and the other remainders by 3, and on
    the 320 cells of a planet run."""
    rhs, jac, info = _build(mode, PhaseParams(**PHASES[phase]), n=n)
    dense = _dense(mode, rhs)
    for y in _states(mode, n).values():
        assert _row_error(_call(jac, y), dense(y)).max() <= TOL
    assert set(info['programs']) == {'jac'}


def _surface_mesh():
    """The mesh of 10 cells whose surface node takes its entropy from the upper 2 cells."""
    mesh = make_mesh(N=10)
    to_basic = mesh.quantity_matrix.at[-1, -2:].set(jnp.array([-0.5, 1.5]))
    return dataclasses.replace(mesh, quantity_matrix=to_basic)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('phase', ['mixture drag', 'sub-cell faces'])
@pytest.mark.parametrize('mode', ['energy_balance', 'core_module'])
def test_a_surface_flux_that_follows_sets_the_rate_of_the_top_cell(mode, phase):
    """With the slope s and the reference temperature T_ref the surface loses F + s (T - T_ref) at
    the temperature T of its node. The rates of each profile are those of a held flux of this
    size, over a range of T of more than 500 K, and the grouped Jacobian is the dense one. A larger
    flux lowers the entropy of the top cell. Against a held flux F only the entries of the cells that set T change, in the row of the top cell: the
    upper 2 cells, or the top cell alone where its entropy is above that of the cell below."""
    mesh, params = _surface_mesh(), PhaseParams(**PHASES[phase])
    flux, slope, T_ref = 1e5, 700.0, 1500.0

    def build(value, **law):
        # The boundary layer correction of the grey-body flux is on and must not act here
        bc = _make_bc(mesh, 4, 1, value, param_utbl=True, param_utbl_const=1e-7, **law)
        return _build(mode, params, bc=bc, mesh=mesh)[:2]

    def rates(rhs, y):
        out = np.zeros_like(y)
        assert rhs(0.5, y, out) == 0
        return out

    def surface_temperature(entropy):
        nodes = entropy_at_basic_nodes(mesh, entropy)
        at = evaluate_phase(
            entropy_eos_jax(), params, mesh.P_basic, nodes, include_rheology=False
        )
        return at.temperature[-1]

    rhs, jac = build(flux, surface_flux_slope=slope, surface_flux_reference_temperature=T_ref)
    dense, (held_rhs, held_jac) = _dense(mode, rhs), build(flux)
    temperatures, set_by = [], set()
    for y in _states(mode).values():
        T, dT = jax.value_and_grad(surface_temperature)(jnp.asarray(y[:10] * S_REF))
        held = build(flux + slope * (float(T) - T_ref))[0]
        rate = rates(rhs, y)
        np.testing.assert_allclose(rate, rates(held, y), rtol=1e-12)
        assert np.sign(rate[9] - rates(held_rhs, y)[9]) == np.sign(T_ref - float(T))
        J, held_J = _call(jac, y), _call(held_jac, y)
        assert _row_error(J, dense(y)).max() <= TOL
        rows, columns = np.nonzero(J != held_J)
        assert set(rows) == {9} and columns.tolist() == np.flatnonzero(dT).tolist()
        temperatures.append(float(T))
        set_by.add(tuple(columns))
    assert np.ptp(temperatures) > 500.0 and set_by == {(8, 9), (9,)}


@pytest.mark.parametrize('law', [None, 'phase', 450.0])
def test_the_core_rate_keeps_the_column_of_the_top_cell(law):
    """The CMB flux takes the critical Rayleigh number from the top cell, unless it is a number:
    then the entries of the top cell are 0 and the matrix is still the dense one."""
    rhs, jac, info = _build(
        'core_module', PhaseParams(**PHASES['convection']), core_module_ra_crit_cmb=law
    )
    y = _states('core_module')['solid']  # a molten lowest cell takes 450 in the law by phase
    J, reference = _call(jac, y), _dense('core_module', rhs)(y)
    assert _row_error(J, reference).max() <= TOL and info['programs'] == ['jac']
    assert np.all((J[[0, 10, 11], 9] == 0) == (law == 450.0))


@pytest.mark.parametrize('start', [0.0, 1.0], ids=['first call', 'second call'])
def test_a_distant_dependence_gives_the_dense_jacobian_once_and_for_all(distant, caplog, start):
    """A rate that takes a distant state gives the dense matrix in the same call and after it,
    with 1 warning that names the rate; a new factory checks again."""
    params = PhaseParams(**PHASES['convection'])
    distant(row=2, far=8, size=1.0, start=start)
    rhs, jac, info = _build('energy_balance', params)
    y = _states('energy_balance')['half molten']
    dense, J = _dense('energy_balance', rhs), np.zeros((y.size, y.size))
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        for t in (0.5, 1.5, 1.5):
            local = t < start
            assert jac(t, y, None, J) == 0
            assert info['local_jac'] == local
            assert J[2, 8] == (0.0 if local else 1.0)
            assert _row_error(J, dense(y, t)).max() <= TOL
    messages = [r.getMessage() for r in caplog.records if 'distant state' in r.getMessage()]
    assert len(messages) == 1 and 'rate 2 of 11' in messages[0]
    assert _build('energy_balance', params)[2]['local_jac']


@pytest.mark.parametrize(
    'own, share, found', [(1, 1e-5, True), (1, 1e-7, False), (0, 1e-7, True), (0, 0, False)]
)
def test_the_check_compares_with_the_row(distant, own, share, found):
    """A distant dependence of 1e-5 of the largest entry of the row is found and one of 1e-7 is not.
    In a row that has no other entry the same small number is found, and a row of zeros passes."""
    params = PhaseParams(**PHASES['convection'])
    y = _states('energy_balance')['half molten']
    J = _call(_build('energy_balance', params)[1], y)
    distant(row=2, far=8, size=share * np.abs(J[2]).max(), own=own)
    _, jac, info = _build('energy_balance', params)
    J = _call(jac, y)
    assert info['local_jac'] != found
    assert np.any(J[2, 1:4]) == (own == 1) and np.any(J[2, 8]) == found


def test_a_dependence_inside_a_kept_column_is_found_too(distant):
    """A distant state of the group of a neighbour adds to the entry of the neighbour. The matrix
    then has a wrong entry inside its support, and the check still sees it."""
    group = cj._local_support('energy_balance', 11)[2]
    assert group[7] == group[1]
    distant(row=2, far=7, size=1.0)
    _, jac, info = _build('energy_balance', PhaseParams(**PHASES['convection']))
    J = _call(jac, _states('energy_balance')['half molten'])
    assert not info['local_jac']
    assert J[2, 7] == 1.0


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_a_state_that_is_not_finite_keeps_the_local_form(bad, caplog):
    """A state with NaN or inf gives the matrix of the dense form for this call, without a
    warning; the next finite state gets the local form again."""
    rhs, jac, info = _build('energy_balance', PhaseParams(**PHASES['convection']))
    good = _states('energy_balance')['half molten']
    y = good.copy()
    y[4] = bad
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        J = _call(jac, y)
    np.testing.assert_array_equal(J, _dense('energy_balance', rhs)(y))
    assert not np.isfinite(J).all()
    assert info['local_jac'] and not caplog.records
    assert np.isfinite(_call(jac, good)).all()
    assert info['programs'] == ['dense_jac', 'jac']


@functools.cache
def _shared_jacobian(n, phase='mixing'):
    """Jacobian callback, info and dense reference of 1 factory on ``n`` cells, shared by the tests
    on generated and smooth profiles."""
    rhs, jac, info = _build('energy_balance', PhaseParams(**PHASES[phase]), n=n)
    return jac, info, _dense('energy_balance', rhs)


def test_a_rate_reads_the_second_cell_with_the_profile_inside_the_cells():
    """The rate of a cell with a front in it reads the second cell above or below it with the
    setting, by more than 10 % of the largest entry of its row, and not without it. So the groups
    of the cell means would give a wrong row there."""
    y, share = _states('energy_balance')['front'], {}
    for phase in ('mixture drag', 'sub-cell faces'):
        J = np.abs(_shared_jacobian(10, phase)[2](y)[:10, :10])
        assert not np.any(np.triu(J, 3)) and not np.any(np.tril(J, -3))
        second = [J[3, 1], J[3, 5]]  # cell 3 holds the front
        share[phase] = max(second) / J[3].max()
    assert share['mixture drag'] == 0.0 and share['sub-cell faces'] > 0.1


@settings(max_examples=40, deadline=None, derandomize=True)
@pytest.mark.parametrize('phase', ['mixing', 'sub-cell faces'])
@given(
    melt=st.lists(st.floats(-0.4, 1.4), min_size=10, max_size=10),
    slope=st.floats(-1e-2, 1e-2),
)
def test_any_profile_passes_the_check(phase, melt, slope):
    """Every profile between cold solid and hot melt, with any CMB slope, passes the check of the
    local form, and the matrix is finite."""
    profiles = _columns(10)
    solid, liquid = profiles['solid'][0], profiles['molten'][0]
    entropy = solid + (np.array(melt) + 0.4) / 1.8 * (liquid - solid)
    jac, info, dense = _shared_jacobian(10, phase)
    y = np.array([*entropy, slope]) / _state_scale('energy_balance', 10)
    J = _call(jac, y)
    assert _row_error(J, dense(y)).max() <= ROUGH_TOL
    assert set(info['programs']) == {'jac'} and np.isfinite(J).all()


@pytest.mark.parametrize('phase', ['mixing', 'sub-cell faces'])
@pytest.mark.parametrize('profile', PROFILE_TOL)
def test_profiles_on_a_fine_mesh(profile, phase):
    """Across abrupt phase changes, on the liquidus and on a ramp over all entropies of the tables,
    the rows agree within the round-off of the derivatives of the equation of state, and the
    local form stays on."""
    n = 320
    jac, info, dense = _shared_jacobian(n, phase)
    eos, pressure = entropy_eos_jax(), make_mesh(N=n).P_stag
    solidus = np.asarray(eos.solidus_entropy(pressure))
    liquidus = np.asarray(eos.liquidus_entropy(pressure))
    melt = np.random.default_rng(42).uniform(-0.4, 1.4, n)
    y = _states('energy_balance', n)['solid']
    y[:n] = {
        'independent phases': solidus + melt * (liquidus - solidus),
        'liquidus': liquidus,
        'above the liquidus': np.nextafter(liquidus, np.inf),
        'table range': np.linspace(eos.S_min, eos.S_max, n),
    }[profile] / S_REF
    reference = dense(y)
    assert np.isfinite(reference).all() and np.any(reference)
    assert _row_error(_call(jac, y), reference).max() <= PROFILE_TOL[profile]
    assert set(info['programs']) == {'jac'}


@pytest.mark.parametrize('case', ['lid', 'lid stress', 'shell'])
def test_nonlocal_factory_selects_dense_before_the_first_call(case, caplog):
    """The factory selects the dense program before a distant derivative can trigger a warning."""
    if case == 'lid':
        from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _lid_solver

        solver = _lid_solver()
        _, jac, info = _factory_rhs(solver, solver.jax_lid_params())
        scales = solver._build_nondim_scales()
        y = (np.asarray(solver._S0) - scales.state_offset) / scales.state_scale
    elif case == 'shell':
        from tests.conftest import entropy_eos_copy
        from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS
        from tests.test_entropy_solver_core_module_smoke import _build as build_solver
        from tests.test_jax_dsdt_core_module import _build_jax_pieces

        params = dict(CORE_MODULE_PARAMS, stratification=True, k_core=130.0)
        solver = build_solver(
            'core_module', entropy_eos_copy(identity_alpha=True), params, s_init='driven'
        )
        args = _build_jax_pieces(solver)
        y = np.asarray(solver._S0, dtype=float)
        _, jac, info = cj.build_jax_rhs_and_jacobian(
            *args[:5],
            NonDimScales(state_scale=np.ones(y.size), t_ref=1.0),
            'core_module',
            core_module_budget=solver._core_module_budget,
            core_module_q_radio=args[7],
        )
    else:
        law = SolidRheologyParams(enabled=True, stress_closure_mode='lid')
        creep = PhaseParams(rheology=law)
        fixed = PhaseParams(rheology=dataclasses.replace(law, lid_base_mode='fixed'))
        assert not _build('quasi_steady', creep)[2]['local_jac']
        assert not _build('core_module', fixed)[2]['local_jac']
        _, jac, info = _build('energy_balance', creep)
        y = _states('energy_balance')['solid']
    assert not info['local_jac']
    before = cj._TRACE_COUNTERS['jac']
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        assert np.isfinite(_call(jac, y)).all()
    assert cj._TRACE_COUNTERS['jac'] == before
    assert not any('dense Jacobian' in r.getMessage() for r in caplog.records)


def _merged_groups(mode, reference):
    """The matrix that the products of ``reference`` give when groups 0 and 2 are 1 group."""
    rates, states, group = cj._local_support(mode, len(reference))
    merged = np.where(group == 2, 0, group)
    J = np.zeros_like(reference)
    J[rates, states] = (reference @ np.eye(5)[merged])[rates, merged[states]]
    return J


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_grouped_mantle_rates_against_reverse_mode(validation_plot):
    """For each mantle profile the grouped matrix differs from the reference, ``jax.jacrev`` of the
    same nondimensional rates, by at most 1e-12 of the largest reference entry in each row. With
    groups 0 and 2 merged, the largest entry of a row adds to its neighbour: the error is 1."""
    from tests.conftest import assert_figure_legend_below

    errors = {}
    for mode in ('energy_balance', 'core_module'):
        rhs, jac, info = _build(
            mode, PhaseParams(**PHASES['mixture drag']), n=320, heat=1.0, radio=_strong_radio()
        )
        dense = _dense(mode, rhs, radio=True)
        profiles = _states(mode, 320)
        errors[mode] = []
        for name, y in profiles.items():
            reference = dense(y)
            assert np.isfinite(reference).all() and np.any(reference)
            error = _row_error(_call(jac, y), reference).max()
            merged = _row_error(_merged_groups(mode, reference), reference).max()
            assert error <= TOL and merged == pytest.approx(1.0), (mode, name, error, merged)
            errors[mode].append((error, merged))
        assert set(info['programs']) == {'jac'}

    def figure():
        """Worst row error for each profile and core boundary, relative to the row maximum.
        Round-off differs between processors, so an error below 1e-13 is drawn at 1e-13."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
        rows = np.arange(len(profiles))
        for (mode, values), offset, marker in zip(
            errors.items(), (-0.2, 0.2), ('o', 's'), strict=True
        ):
            error, merged = np.transpose(values)
            points = ax.plot(np.maximum(error, 1e-13), rows + offset, marker, label=mode)
            style = dict(color=points[0].get_color(), fillstyle='none')
            ax.plot(merged, rows + offset, marker, label=f'{mode}, 2 groups merged', **style)
        ax.axvline(TOL, linestyle='--', color=plt.rcParams['text.color'], label='Limit')
        ax.set_yticks(rows, labels=list(profiles))
        ax.set_xscale('log')
        ax.set_xlim(3e-14, 10)
        ax.set_xlabel(r'Largest relative row error (drawn at $10^{-13}$ if smaller)')
        fig.legend(loc='outside lower center', ncol=2)
        return fig

    validation_plot(figure, 'cvode_mantle_jacobian')
    assert_figure_legend_below(figure())
