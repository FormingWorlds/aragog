"""The Jacobian with the lid stress law and a sub-grid lid is the full one without its cost.

Module under test: ``aragog.solver.cvode_jax``. The thickness and the heat of the lid couple to the
top cells, and the crust weights (:func:`aragog.surface_lid.crust_weights`) couple a face inside a
solid crust to every cell above it. Invariants: in each regime of the lid the callback of the
factory writes the derivative of the same nondimensional rates and never runs the dense program,
and a solve that changes the form of the matrix at a restart keeps its result. The reference is
forward differentiation by each state (``jax.jacfwd``).
"""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

import pytest

jax = pytest.importorskip('jax')

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from aragog import surface_lid as sl  # noqa: E402
from aragog.parser import SolidRheologyParams  # noqa: E402
from aragog.rheology_lid import LID_SHARED  # noqa: E402
from aragog.solver import cvode_jax as cj  # noqa: E402
from aragog.solver.entropy_solver import EntropySolver  # noqa: E402
from tests.conftest import entropy_eos_copy, needs_cvode, needs_eos  # noqa: E402
from tests.test_cvode_jax_lid_stress import _error_figure  # noqa: E402
from tests.test_cvode_jax_local import ROUGH_TOL, _row_error  # noqa: E402
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build  # noqa: E402
from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS  # noqa: E402
from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.timeout(1800), needs_eos]

MODE = 'core_module'
TOL = 1e-9  # of the largest entry of the row
JACOBIAN_FORM = cj._jacobian_form
N = 10  # cells
# Rows and columns of the states: the 3 top cells from below, the lid thickness and the lid heat.
C, A, B, DELTA, ENERGY = N - 3, N - 2, N - 1, N + 2, N + 3
SKIN = 50.0  # conductance of the open surface [W/m^2/K]


class Regime(NamedTuple):
    """A state of the lid on the column of ``_column(fine)``."""

    fine: bool
    melt: float  # melt fraction of the top cell
    thickness: float  # [m]
    T_lid: float = 1200.0  # surface temperature of the stored heat [K]
    flux: float = 5e3  # of the atmosphere [W/m^2] at the temperature T_atm
    slope: float = 20.0  # of this flux [W/m^2/K]
    T_atm: float = 900.0  # [K]
    crust: tuple = ()  # entropies above the solidus from the top cell down [J/kg/K]
    mush: bool = True  # whether the lid base is at the solidus, above a mush


REGIMES = {
    'open': Regime(False, 0.6, 30.0),
    'partial cover': Regime(True, 0.9, 1.0, 1300.0, flux=3.6e4, slope=450.0, T_atm=1300.0),
    'least drop': Regime(True, 0.002, 0.019, 1438.9, flux=50.0, T_atm=1439.4),
    'growth by melt': Regime(False, 0.02, 30.0),
    'growth with crystals': Regime(False, 0.2, 30.0),
    'melt back': Regime(False, 0.4, 3e3, 1000.0),
    'thickness limit': Regime(True, 0.02, 790.0, 700.0),
    'partly solid crust': Regime(False, 0.02, 30.0, crust=(-1.0, 0.1, 0.4, 0.25)),
    'handed over': Regime(False, 0.1, 0.0, crust=(-1.0, 0.1, 0.4, 0.25)),
}
# Without the supply law the lid rates read the flux below the top cell. Over partly solid cells
# they then depend on the third cell from the top and on the weight of the top face, and without
# the mush base on the isotherm ``T_lid_iso``.
ALL_REGIMES = REGIMES | {
    'partly solid top cells': Regime(True, 0.02, 750.0, 900.0, crust=(0.25, 0.75, 2.0)),
    'base at the isotherm': Regime(False, 0.02, 300.0, mush=False),
}


def _solver(fine, supply=True, mush=True, cells=N):
    """Solver of a column with a sub-grid lid on ``cells`` cells, each hundreds of km wide or with
    ``fine`` from 250 m at the core to 1 km at the surface. ``supply`` switches on the supply law
    of the lid base. Without the ``mush`` base the surface radiates as a grey body, and a large
    temperature drop over the stagnant lid puts ``T_lid_iso`` below the top cell."""
    p = _build(core_bc=MODE, outer_bc=4 if mush else 1, inner_bc=1, n_nodes=cells + 1)
    bc = p.boundary_conditions
    bc.core_module_params = CORE_MODULE_PARAMS
    bc.subgrid_lid, bc.lid_mush_base = True, mush
    bc.lid_base_supply, bc.lid_crystal_retention = supply, 1.0
    bc.lid_handover_cells = min(3, cells - 1)
    if mush:
        bc.surface_temperature, bc.open_surface_slope = 900.0, 20.0
        bc.open_skin_conductance, bc.open_lid_flux, bc.open_lid_conductance = SKIN, 0.0, 0.0
    bc.normalize()
    if fine:
        p.mesh.cmb_cell_thickness, p.mesh.surface_cell_thickness = 250.0, 1000.0
    p.energy.gravitational_separation = True
    p.energy.kappah_floor = 1e-6
    p.phase_liquid.viscosity = 0.1
    contrast = SolidRheologyParams.lid_contrast_coeff if mush else 10.0
    p.phase_solid.rheology = SolidRheologyParams(enabled=True, lid_contrast_coeff=contrast)
    s = EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR, identity_alpha=True))
    s.initialize()
    s.set_initial_entropy(3050.0)
    return s


_column = functools.cache(_solver)


def _state(name, supply=True, s=None):
    """Solver with the atmosphere and the side of the cover of a regime, and its state. As at the
    start of a solve, 1 evaluation of the NumPy rates from half a cover selects this side."""
    r = ALL_REGIMES[name]
    s = s or _column(r.fine, supply, r.mush)
    if r.mush:
        bc = s.parameters.boundary_conditions
        bc.outer_boundary_value = s._outer_bc_value = r.flux
        bc.open_surface_slope, bc.surface_temperature = r.slope, r.T_atm
    solidus = np.asarray(s.entropy_eos.solidus_entropy(s._P_stag_flat))
    y, n = s._S0.copy(), s._n_stag
    y[:n] = solidus + r.melt * (s._lid_S_liq - s._lid_S_sol) + np.linspace(30.0, 0.0, n)
    for depth, excess in enumerate(r.crust[:n], 1):
        y[n - depth] = solidus[n - depth] + excess
    y[n : n + 2] = -1e-4, 5000.0
    heat = s._lid_hv.profile_heat(0.0, r.T_lid, s._lid_T_sol)
    y[n + 2 :] = r.thickness, r.thickness * heat
    s._lid_side, s._lid_seed, s._lid_start_cover, s._lid_last = 0, 0.5, 0.5, None
    s._set_lid_open_reference(y)
    s._dSdt_single(0.0, y)
    return s, y


class Factory(NamedTuple):
    """Callbacks at the nondimensional state ``x`` and the forward derivative of their rates."""

    x: np.ndarray
    rhs: object
    jac: object
    info: dict
    full: object


def _observed_form(run, local, dense, size, info):
    """``_jacobian_form`` that keeps the kind of each program in ``info['programs']``, its last
    matrix in ``info[kind]`` and the rows that the check of the run refused in ``info['refused']``."""
    info['programs'] = []

    def observe(kind, *call):
        out = run(kind, *call)
        info['programs'].append(kind)
        info[kind] = np.asarray(out[0] if kind == 'jac' else out)
        if kind == 'jac':
            miss, limit = map(np.asarray, out[1:])
            assert np.isfinite(miss).all() and np.isfinite(limit).all(), (
                'Nonfinite lid diagnostic'
            )
            info['refused'] = np.flatnonzero(miss > limit)
        return out

    return JACOBIAN_FORM(observe, local, dense, size, info)


@functools.cache
def _derivative(s):
    """Jitted ``jax.jacfwd`` of the rates of a column, as a function of the state and the inputs."""
    _, consts = _factory_rhs(s, s.jax_lid_params())[0].program_args
    return jax.jit(jax.jacfwd(lambda x, data: cj._eval_core(MODE, False, 0.0, x, data, consts)))


def _factory(name, supply=True, s=None, *, form=None):
    """The factory of PROTEUS at the state of a regime, with the records of ``_observed_form``."""
    s, y = _state(name, supply, s)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cj, '_jacobian_form', form or _observed_form)
        rhs, jac, info = _factory_rhs(s, s.jax_lid_params())
    scales = s._build_nondim_scales()
    derivative, data = _derivative(s), rhs.program_args[0]
    x = (y - scales.state_offset) / scales.state_scale
    return Factory(x, rhs, jac, info, lambda x: np.asarray(derivative(x, data)))


def _matrix(jac, x, t=0.0):
    """The matrix that the CVODE callback writes at the nondimensional time and state."""
    J = np.full((x.size, x.size), np.nan)
    assert jac(t, x, None, J) == 0
    return J


def _weights(s, y):
    """The weights of the crust at the faces 2 to n - 1 of the n cells of a state."""
    return sl.crust_weights(y[: s._n_stag] - s.jax_lid_params().S_sol_cells)


@pytest.mark.physics_invariant
def test_each_regime_reaches_its_branch_of_the_lid():
    """The NumPy lid at each state is in the regime of its name, and the rates of the JAX factory
    follow the same branch: the 2 lid rates agree to 1e-5. So the comparisons of the matrix cover
    an open surface, a partial cover, each branch of the front speed and each limit."""
    lid = {}
    for name in ALL_REGIMES:
        supply = name in REGIMES
        f, (s, y) = _factory(name, supply), _state(name, supply)
        lid[name] = s._lid_last
        rates = _physical(f.rhs, s._build_nondim_scales())(y)
        expected = s._dSdt_single(0.0, y)
        assert np.isfinite(rates).all()
        np.testing.assert_allclose(rates[DELTA:], expected[DELTA:], rtol=1e-5, err_msg=name)
        if name in ('growth by melt', 'growth with crystals'):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(s, '_lid_supply', s._lid_supply._replace(retention=0.0))
                by_melt = _state(name)[0]._lid_last.rates.ddelta
            growth = lid[name].rates.ddelta
            assert growth > 0 and lid[name].rates.stop > 0
            assert by_melt == (growth if name == 'growth by melt' else 0.0)
        if name in ('partly solid crust', 'handed over'):
            weights = _weights(s, y)
            assert weights[-1] == 1 and np.count_nonzero((weights > 0) & (weights < 1)) == 3
        if name == 'partial cover':
            assert y[A] > y[B] and lid[name].law.excess > 100.0
        if name == 'thickness limit':
            assert np.diff(s._r_basic_flat)[0] == pytest.approx(250.0)
        if name == 'handed over':
            assert y[DELTA] == 0 and not s._lid_active and not rates[DELTA:].any()
    assert lid['open'].rates.w < 1e-6 and 0.4 < lid['partial cover'].rates.w < 0.6
    assert (
        0 < lid['least drop'].surface.drop < 1 and 4.0 / REGIMES['least drop'].thickness > SKIN
    )
    assert lid['melt back'].rates.ddelta < 0 and lid['melt back'].rates.w == 1
    assert 0 < lid['thickness limit'].rates.stop < 1
    isotherm = lid['base at the isotherm']
    assert isotherm.S_b < isotherm.S_f - 1.0 and isotherm.T_b < s._lid_T_sol - 10.0


def _error(f):
    """Largest row error of the matrix of the callback, which must come from the grouped form."""
    J, reference = _matrix(f.jac, f.x), f.full(f.x)
    assert f.info['programs'][-1] == 'jac' and f.info['local_jac']
    assert np.isfinite(J).all() and np.isfinite(reference).all()
    return _row_error(J, reference).max()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('name', ALL_REGIMES)
def test_the_matrix_without_the_supply_law(name):
    """Without the supply law the lid rates read the flux at the lower face of the top cell, and so
    the 2 cells below it, and without the mush base also the isotherm of the whole profile: the
    callback still writes the forward derivative of its rates."""
    f = _factory(name, supply=False)
    assert _error(f) <= TOL
    growth = np.abs(f.full(f.x)[DELTA])
    if name == 'partly solid top cells':
        assert growth[C] > 1e-5 * growth.max()
    if name == 'base at the isotherm':
        assert growth[:C].max() > 1e-3 * growth.max()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cells', [3, 4])
def test_the_matrix_on_the_smallest_meshes(cells):
    """Below a partly solid cell, 3 cells have no held weight of the crust and 4 cells have 1: the
    callback writes the forward derivative of its rates on both meshes."""
    s = _solver(fine=False, cells=cells)
    assert _error(_factory('partly solid crust', s=s)) <= TOL
    held = _weights(*_state('partly solid crust', s=s))[:-1]
    assert held.size == cells - 3 and ((held > 0) & (held < 1)).all()


@pytest.mark.physics_invariant
def test_the_growth_follows_the_weight_of_the_top_face(monkeypatch):
    """Over partly solid top cells the derivative of the growth rate by the entropy of the top
    cell is the central difference of the NumPy rates, also through the weight of the top interior
    face. With this weight held, the difference lies outside the tolerance."""
    s, y = _state('partly solid top cells', supply=False)
    f, scales = _factory('partly solid top cells', supply=False), s._build_nondim_scales()
    step = 1e-3 * np.eye(y.size)[B]  # [J/kg/K]

    def slope():
        up, down = (s._dSdt_single(0.0, y + d)[DELTA] for d in (step, -step))
        return (up - down) / (2 * step[B])

    derivative = f.full(f.x)[DELTA, B] / scales.state_scale[B] / scales.rhs_scale[DELTA]
    assert slope() == pytest.approx(derivative, rel=1e-6)
    weights = _weights(s, y)
    monkeypatch.setattr(sl, 'crust_weights', lambda X, xp=np: weights)
    assert slope() != pytest.approx(derivative, rel=1e-5)


@functools.cache
def _crust_part():
    """The part of the matrix that the crust weights give, as a function of state and inputs."""
    _, consts = _factory('partly solid crust').rhs.program_args

    @jax.jit
    def part(x, data):
        def rates(x, shift):
            numbers = jnp.zeros(len(LID_SHARED))
            return cj._eval_core(MODE, False, 0.0, x, data, consts, numbers, shift)[0]

        def held(x):
            S = (x * data[4] + data[7])[:N]
            return sl.crust_weights(S - data[1].lid.S_sol_cells, jnp)[:-1]

        return jax.jacfwd(rates, 1)(x, jnp.zeros(N - 3)) @ jax.jacfwd(held)(x)

    return part


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_lid_matrix_against_the_full_derivative(validation_plot):
    """In each regime the grouped matrix differs from ``jax.jacfwd`` of the same rates by at most
    1e-9 of the largest reference entry in each row. Without the crust weights the error in the
    partly solid crust is above 1e-3, and below 1e-9 after the handover."""
    from tests.conftest import assert_figure_legend_below

    errors = {}
    for name in REGIMES:
        f = _factory(name)
        part = np.asarray(_crust_part()(f.x, f.rhs.program_args[0]))
        errors[name] = [_error(f), _row_error(f.full(f.x) - part, f.full(f.x)).max()]
    assert max(grouped for grouped, _ in errors.values()) <= TOL, errors
    assert errors['partly solid crust'][1] > 1e-3 > TOL >= errors['handed over'][1], errors

    figure = functools.partial(_error_figure, errors, 'Without the crust weights')
    validation_plot(figure, 'cvode_lid_matrix')
    assert_figure_legend_below(figure())


# Below this largest entry of a row the limit is absolute: TOL * SMALL, times the 1.3e6 reference
# times in 4000 years, is less than 2e-7 of the 1 on the diagonal of the Newton matrix.
SMALL = 1e-4


def _check_rows(matrix, reference, tol=TOL):
    """Check each row against its forward derivative and return the row scales."""
    assert np.isfinite(reference).all()
    scale = np.maximum(np.abs(reference).max(axis=1), SMALL)
    assert (np.abs(matrix - reference).max(axis=1) <= tol * scale).all()
    return scale


def test_finite_lid_states_require_finite_diagnostics():
    """Neither a NaN discrepancy nor an infinite limit is a finite refusal of a lid row."""
    size = N + 4
    matrix = np.eye(size)

    def run(kind, *_):
        """Supply the diagnostic arrays of the grouped program."""
        return (matrix, miss, limit) if kind == 'jac' else matrix

    for bad_miss, bad_limit in ((np.nan, 1.0), (0.0, np.inf)):
        miss, limit = np.zeros(size), np.ones(size)
        miss[DELTA], limit[DELTA] = bad_miss, bad_limit
        info = {'local_jac': True}
        choose = _observed_form(run, None, None, size, info)
        with pytest.raises(AssertionError, match='Nonfinite lid diagnostic'):
            choose(0.0, np.ones(size))
        assert info['programs'] == ['jac'] and info['local_jac']


@pytest.mark.physics_invariant
def test_dense_matrix_after_a_finite_lid_refusal():
    """A refusal in the thickness row must preserve the mantle derivatives.
    Compare reverse and forward differentiation at partial cover on the fine mesh.
    """

    def force_refusal(run, *args):
        """Exceed the limit in the thickness row without changing either matrix."""

        def forced(kind, *call):
            """Change only the finite discrepancy for the lid thickness."""
            out = run(kind, *call)
            if kind == 'dense_jac':
                return out
            matrix, miss, limit = map(np.asarray, out)
            miss = miss.copy()
            miss[DELTA] = limit[DELTA] + 1.0
            return matrix, miss, limit

        return _observed_form(forced, *args)

    f = _factory('partial cover', form=force_refusal)
    J, reference = _matrix(f.jac, f.x), f.full(f.x)
    assert f.info['programs'] == ['jac', 'dense_jac'] and not f.info['local_jac']
    assert list(f.info['refused']) == [DELTA]
    scale = _check_rows(J, reference)
    row = np.argmax(scale[:N])
    assert scale[row] > SMALL
    J[row, row] += 5e-8 * scale[row]
    with pytest.raises(AssertionError):
        _check_rows(J, reference)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    name=st.sampled_from(['growth by melt', 'partial cover', 'open']),
    top=st.lists(st.floats(-3.0, 2500.0), min_size=4, max_size=4),
    thickness=st.floats(0.01, 900.0),
    T_lid=st.floats(300.0, 1430.0),
)
@example('growth by melt', [-1.0, 0.1, 0.4, 0.25], 30.0, 900.0)
@example('partial cover', [5.0] * 4, 23.046618186979128, 1395.3648856773689)
@example('partial cover', [0.0, 0.0, 0.0, 1.0], 4.0, 1430.0)
@example('partial cover', [1639.0, 1743.0, 1402.0, 3.7], 2.66, 1430.0)
def test_any_lid_gives_the_full_matrix(name, top, thickness, T_lid):
    """Under the atmosphere of a regime, entropies from 3 below to 2500 J/kg/K above the solidus
    in the 4 top cells, a thickness of 0.01 to 900 m and the heat of a surface at 300 to 1430 K
    give the full matrix. A small offset per cell avoids the kinks at equal entropies and at the
    solidus. Under a steep profile the flux at the lid base is the difference of 2 almost equal
    terms, and a lid row can hold only their round-off. The check of the run may refuse only such
    a row. The dense form, by reverse differentiation, then has a round-off of its own."""
    f, (s, y) = _factory(name), _state(name)
    solidus, scales = np.asarray(s.jax_lid_params().S_sol_cells), s._build_nondim_scales()
    y[N - 4 : N] = solidus[N - 4 :] + np.array(top) + 1e-3 * np.sqrt(np.arange(1, 5))
    y[DELTA:] = thickness, thickness * s._lid_hv.profile_heat(0.0, T_lid, s._lid_T_sol)
    x = (y - scales.state_offset) / scales.state_scale
    J, reference = _matrix(f.jac, x), f.full(x)
    np.testing.assert_array_equal(J, f.info[f.info['programs'][-1]])
    scale = _check_rows(f.info['jac'], reference)
    _check_rows(J, reference, ROUGH_TOL)
    refused = f.info['refused']
    assert f.info['local_jac'] == (refused.size == 0)
    assert f.info['programs'] == ['jac', 'dense_jac'][: 1 + (refused.size > 0)]
    assert (refused >= DELTA).all() and (scale[refused] == SMALL).all()


# Per fault the regime, the entry (row, column) that the grouped matrix loses, and whether the
# check of the run finds it.
FAULTS = {
    'no fault': ('growth by melt', None, False),
    'thickness by thickness': ('growth by melt', (DELTA, DELTA), True),
    'thickness by heat': ('growth by melt', (DELTA, ENERGY), True),
    'thickness by the top cell': ('growth by melt', (DELTA, B), True),
    'heat by thickness': ('growth by melt', (ENERGY, DELTA), True),
    'heat by heat': ('growth by melt', (ENERGY, ENERGY), True),
    'cell below by thickness': ('partly solid crust', (A, DELTA), True),
    'crust weights': ('partly solid crust', 'all', True),
    'thickness by the surface node': ('partial cover', (DELTA, A), False),
    'heat by the surface node': ('partial cover', (ENERGY, A), False),
}


@pytest.fixture
def faults(monkeypatch):
    """Put ``FAULTS`` in the grouped program and give the references of their regimes. The whole
    part k of the nondimensional time selects the fault, so 1 compiled program serves all of them:
    ``lost[k]`` holds the lost entry, or the crust weights have no effect on the rates."""
    regimes = {name: _factory(name) for name in dict.fromkeys(r for r, *_ in FAULTS.values())}
    references = {name: f.full(f.x) for name, f in regimes.items()}
    lost = np.zeros((len(FAULTS), N + 4, N + 4))
    for k, (name, entry, _) in enumerate(FAULTS.values()):
        if isinstance(entry, tuple):
            lost[k][entry] = references[name][entry]
    rates, crust_fault = cj._eval_core, list(FAULTS).index('crust weights')

    def changed(mode, radio, t, y, data, consts, *shifts):
        if not shifts:
            return rates(mode, radio, t, y, data, consts)
        k, (numbers, crust) = jnp.floor(t).astype(int), shifts
        crust = jnp.where(k == crust_fault, 0.0, 1.0) * crust
        f, shared = rates(mode, radio, t, y, data, consts, numbers, crust)
        return f - jnp.asarray(lost)[k] @ (y - jax.lax.stop_gradient(y)), shared

    monkeypatch.setattr(cj, '_eval_core', changed)
    cj.clear_jit_cache()
    yield references
    cj.clear_jit_cache()


@pytest.mark.physics_invariant
def test_a_lost_entry_gives_the_dense_jacobian_or_fails_the_comparison(faults, caplog):
    """Each lost entry puts only its own row of the grouped matrix outside the limit of this file.
    The check of the run names this row and writes the dense matrix in this call and the next,
    apart from the 2 entries of the surface node at partial cover: they are below the limit of
    this check, and only the comparison guards them."""
    for k, (fault, (name, entry, found)) in enumerate(FAULTS.items()):
        f, reference = _factory(name), faults[name]
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
            J = _matrix(f.jac, f.x, k + 0.5)
            again = _matrix(f.jac, f.x, k + 0.5)
        wrong = np.flatnonzero(~(_row_error(f.info['jac'], reference) <= TOL))
        if isinstance(entry, tuple):
            assert list(wrong) == [entry[0]], fault
        else:
            assert (wrong.size > 0) == (entry == 'all') and (wrong < N).all(), fault
        rows = [r.args[0] for r in caplog.records if 'dense Jacobian' in r.getMessage()]
        programs = ['jac', 'dense_jac', 'dense_jac'] if found else ['jac', 'jac']
        assert f.info['programs'] == programs and np.array_equal(J, again), fault
        assert len(rows) == found and set(rows) <= set(wrong), fault
        expected = reference if found else f.info['jac']
        assert _row_error(J, expected).max() <= TOL, fault


def _solve(monkeypatch, form, state, years=1.0):
    """End state and cover of a CVODE solve from ``state`` and ``cover`` with the ``form`` of the
    matrix, on a new solver."""
    s = _solver(fine=False)
    _state('growth by melt', s=s)
    s.parameters.energy.solver_method, s.parameters.energy.use_jax_jacobian = 'cvode', True
    s.parameters.solver.end_time = years
    y, cover = state
    s.set_initial_lid(*y[DELTA:], cover=cover)
    s.set_initial_dSdr_cmb(y[N])
    s.set_initial_core_temperature(y[N + 1])
    s.set_initial_entropy(y[:N])
    infos = []

    def factory(scales, mode):
        *callbacks, info = _factory_rhs(s, s.jax_lid_params())
        infos.append(info)
        return callbacks

    s.set_jax_cvode_factory(factory)
    with monkeypatch.context() as patch:
        if form == 'dense':
            patch.setattr(cj, '_is_local', lambda *_: False)
        s.solve()
    assert s._solution.status == 0 and s._solution.t[-1] == pytest.approx(years)
    assert infos and all(i['local_jac'] == (form == 'grouped') for i in infos)
    assert all(i['jac_calls'] > 0 and i['rhs_calls'] > 0 for i in infos)
    y = s._solution.y[:, -1]
    s._dSdt_single(years, y)
    return (y, float(s._lid_last.rates.w)), sum(i['rhs_calls'] for i in infos)


@needs_cvode
def test_a_restart_can_change_the_form_of_the_matrix(monkeypatch):
    """A state written by a solve on the dense matrix starts a solve on the grouped one. The end
    state is the one of a second solve on the dense matrix within the relative tolerance of the
    solver, and the 2 solves need the same number of rate calls to 20%."""
    y = _state('growth by melt')[1]
    stored, _ = _solve(monkeypatch, 'dense', (y, 1.0))
    (end, _), calls = _solve(monkeypatch, 'grouped', stored)
    (reference, _), dense_calls = _solve(monkeypatch, 'dense', stored)
    assert np.abs(reference - stored[0])[DELTA] > 1e-3 * reference[DELTA]
    np.testing.assert_allclose(end, reference, rtol=1e-6)
    assert calls <= 1.2 * dense_calls
