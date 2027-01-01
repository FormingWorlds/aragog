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
from tests.test_cvode_jax_local import _recorded_form, _row_error  # noqa: E402
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build  # noqa: E402
from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS  # noqa: E402
from tests.test_subgrid_lid_jax_rhs import _factory_rhs  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.timeout(1800), needs_eos]

MODE = 'core_module'
TOL = 1e-9  # of the largest entry of the row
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


REGIMES = {
    'open': Regime(False, 0.6, 30.0),
    'partial cover': Regime(True, 0.9, 1.0, 1300.0, flux=3.6e4, slope=450.0, T_atm=1300.0),
    'least drop': Regime(True, 0.002, 0.019, 1438.9, flux=50.0, T_atm=1439.4),
    'growth by melt': Regime(False, 0.02, 30.0),
    'growth with crystals': Regime(False, 0.2, 30.0),
    'melt back': Regime(False, 0.4, 3e3, 1000.0),
    'thickness limit': Regime(True, 0.02, 790.0, 700.0),
    'partly solid crust': Regime(False, 0.02, 30.0, crust=(-1.0, 0.1, 0.4, 0.25)),
    'handed over': Regime(False, 0.1, 0.0),
}


def _solver(fine, laws=True):
    """Solver of a column with a sub-grid lid on ``N`` cells of equal width, or with ``fine`` on
    cells from 250 m at the core to 1 km at the surface. ``laws`` switches on the supply law of
    the lid base and the contact limit of the separation flux."""
    p = _build(core_bc=MODE, outer_bc=4, inner_bc=1, n_nodes=N + 1)
    bc = p.boundary_conditions
    bc.core_module_params = CORE_MODULE_PARAMS
    bc.subgrid_lid = bc.lid_mush_base = True
    bc.lid_base_supply, bc.lid_crystal_retention = laws, 1.0
    bc.surface_temperature, bc.open_surface_slope, bc.open_skin_conductance = 900.0, 20.0, SKIN
    bc.open_lid_flux = bc.open_lid_conductance = 0.0
    bc.normalize()
    if fine:
        p.mesh.cmb_cell_thickness, p.mesh.surface_cell_thickness = 250.0, 1000.0
    p.energy.gravitational_separation = True
    p.energy.separation_temperature_limit = laws
    p.energy.kappah_floor = 1e-6
    p.phase_liquid.viscosity = 0.1
    p.phase_solid.rheology = SolidRheologyParams(enabled=True)
    s = EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR, identity_alpha=True))
    s.initialize()
    s.set_initial_entropy(3050.0)
    return s


_column = functools.cache(_solver)


def _state(name, laws=True, s=None):
    """Solver with the atmosphere of a regime, and the state of this regime."""
    r = REGIMES[name]
    s = s or _column(r.fine, laws)
    bc = s.parameters.boundary_conditions
    bc.outer_boundary_value = s._outer_bc_value = r.flux
    bc.open_surface_slope, bc.surface_temperature = r.slope, r.T_atm
    solidus, span = np.asarray(s.jax_lid_params().S_sol_cells), s._lid_S_liq - s._lid_S_sol
    y = s._S0.copy()
    y[:N] = solidus + r.melt * span + np.linspace(30.0, 0.0, N)
    for depth, excess in enumerate(r.crust, 1):
        y[N - depth] = solidus[N - depth] + excess
    y[N : N + 2] = -1e-4, 5000.0
    heat = s._lid_hv.profile_heat(0.0, r.T_lid, s._lid_T_sol)
    y[DELTA:] = r.thickness, r.thickness * heat
    s._lid_side, s._lid_seed, s._lid_start_cover = 0, 0.5, 0.5
    s._set_lid_open_reference(y)
    return s, y


class Factory(NamedTuple):
    """Callbacks at the nondimensional state ``x`` and the forward derivative of their rates."""

    x: np.ndarray
    rhs: object
    jac: object
    info: dict
    full: object


@functools.cache
def _derivative(fine, laws):
    """Jitted ``jax.jacfwd`` of the rates of a column, as a function of the state and the inputs."""
    s = _column(fine, laws)
    _, consts = _factory_rhs(s, s.jax_lid_params())[0].program_args
    return jax.jit(jax.jacfwd(lambda x, data: cj._eval_core(MODE, False, 0.0, x, data, consts)))


def _factory(name, laws=True):
    """The factory of PROTEUS at the state of a regime; ``info['programs']`` lists its programs."""
    s, y = _state(name, laws)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cj, '_jacobian_form', _recorded_form)
        rhs, jac, info = _factory_rhs(s, s.jax_lid_params())
    scales = s._build_nondim_scales()
    derivative, data = _derivative(REGIMES[name].fine, laws), rhs.program_args[0]
    x = (y - scales.state_offset) / scales.state_scale
    return Factory(x, rhs, jac, info, lambda x: np.asarray(derivative(x, data)))


def _matrix(jac, x, t=0.0):
    """The matrix that the CVODE callback writes at the nondimensional time and state."""
    J = np.full((x.size, x.size), np.nan)
    assert jac(t, x, None, J) == 0
    return J


def test_each_regime_reaches_its_branch_of_the_lid():
    """The NumPy lid at each state is in the regime of its name, so the comparisons of the matrix
    cover an open surface, a partial cover, each branch of the front speed and each limit."""
    lid = {}
    for name in REGIMES:
        s, y = _state(name)
        s._dSdt_single(0.0, y)
        lid[name] = s._lid_last
        melt = np.interp(y[B], s._lid_supply.entropy, s._lid_supply.melt_flux)
        drive = lid[name].surf.q_b - lid[name].law.basal
        if name in ('growth by melt', 'growth with crystals'):
            assert lid[name].rates.ddelta > 0 and (melt < drive) == (name == 'growth by melt')
        if name == 'partly solid crust':
            weights = sl.crust_weights(y[:N] - np.asarray(s.jax_lid_params().S_sol_cells))
            assert weights[-1] == 1 and np.count_nonzero((weights > 0) & (weights < 1)) == 3
        if name == 'partial cover':
            assert y[A] > y[B] and lid[name].law.excess > 100.0
        if name == 'thickness limit':
            assert np.diff(s._r_basic_flat)[0] == pytest.approx(250.0)
        if name == 'handed over':
            assert y[DELTA] == 0 and not s._lid_active
    assert lid['open'].rates.w < 1e-6 and 0.4 < lid['partial cover'].rates.w < 0.6
    assert (
        0 < lid['least drop'].surface.drop < 1 and 4.0 / REGIMES['least drop'].thickness > SKIN
    )
    assert lid['melt back'].rates.ddelta < 0 and lid['melt back'].rates.w == 1
    assert 0 < lid['thickness limit'].rates.stop < 1


def _error(f):
    """Largest row error of the matrix of the callback, which must come from the grouped form."""
    J, reference = _matrix(f.jac, f.x), f.full(f.x)
    assert f.info['programs'][-1] == 'jac' and f.info['local_jac']
    assert np.isfinite(reference).all()
    return _row_error(J, reference).max()


@pytest.mark.parametrize('name', REGIMES)
def test_the_matrix_without_the_supply_law_and_the_contact_limit(name):
    """Without these 2 laws the lid rates read the flux at the lower face of the top cell, and so
    the 2 cells below it: the callback still writes the forward derivative of its rates."""
    assert _error(_factory(name, laws=False)) <= TOL


@functools.cache
def _crust_part():
    """The part of the matrix that the crust weights give, as a function of state and inputs."""
    _, consts = _factory('partly solid crust').rhs.program_args

    @jax.jit
    def part(x, data):
        def rates(x, shift):
            numbers = jnp.zeros(len(LID_SHARED))
            return cj._eval_core(MODE, False, 0.0, x, data, consts, numbers, shift)

        held = jnp.zeros(N - 3)
        by_weight = jax.jacfwd(lambda shift: rates(x, shift)[0])(held)
        return by_weight @ jax.jacfwd(lambda x: rates(x, held)[2][:-1])(x)

    return part


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_lid_matrix_against_the_full_derivative(validation_plot):
    """In each regime the grouped matrix differs from ``jax.jacfwd`` of the same rates by at most
    1e-9 of the largest reference entry in each row. Without the crust weights the error in the
    partly solid crust is above 1e-3."""
    from tests.conftest import assert_figure_legend_below

    errors = {}
    for name in REGIMES:
        f = _factory(name)
        part = np.asarray(_crust_part()(f.x, f.rhs.program_args[0]))
        errors[name] = [_error(f), _row_error(f.full(f.x) - part, f.full(f.x)).max()]
    assert max(grouped for grouped, _ in errors.values()) <= TOL, errors
    assert errors['partly solid crust'][1] > 1e-3, errors

    def figure():
        """Worst row error for each regime, relative to the row maximum. An error below 1e-10 is
        drawn at 1e-10, so that no round-off is in the plot."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
        rows = np.arange(len(errors))
        grouped, held = np.maximum(np.transpose(list(errors.values())), 1e-10)
        points = ax.plot(grouped, rows, 'o', label='Grouped matrix')
        style = dict(color=points[0].get_color(), fillstyle='none')
        ax.plot(held, rows, 'o', markersize=11, label='Without the crust weights', **style)
        ax.axvline(TOL, linestyle='--', color=plt.rcParams['text.color'], label='Limit')
        ax.set_yticks(rows, labels=list(errors))
        ax.set_xscale('log')
        ax.set_xlim(3e-11, 10)
        ax.set_xlabel(r'Largest relative row error (drawn at $10^{-10}$ if smaller)')
        fig.legend(loc='outside lower center', ncol=3)
        return fig

    validation_plot(figure, 'cvode_lid_matrix')
    assert_figure_legend_below(figure())


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    name=st.sampled_from(['growth by melt', 'partial cover']),
    top=st.lists(st.floats(-3.0, 900.0), min_size=4, max_size=4),
    thickness=st.floats(0.01, 900.0),
    T_lid=st.floats(300.0, 1430.0),
)
@example('growth by melt', [-1.0, 0.1, 0.4, 0.25], 30.0, 900.0)
def test_any_lid_passes_the_check(name, top, thickness, T_lid):
    """Any entropies above the solidus [J/kg/K] in the 4 top cells, any thickness [m] and any
    surface temperature [K] of the stored heat keep the grouped form and give the full matrix. A
    small offset per cell avoids the kinks at equal entropies and at the solidus."""
    f, (s, y) = _factory(name), _state(name)
    solidus, scales = np.asarray(s.jax_lid_params().S_sol_cells), s._build_nondim_scales()
    y[N - 4 : N] = solidus[N - 4 :] + np.array(top) + 1e-3 * np.sqrt(np.arange(1, 5))
    y[DELTA:] = thickness, thickness * s._lid_hv.profile_heat(0.0, T_lid, s._lid_T_sol)
    x = (y - scales.state_offset) / scales.state_scale
    assert _row_error(_matrix(f.jac, x), f.full(x)).max() <= TOL
    assert set(f.info['programs']) == {'jac'}


# Per fault the regime, the entries (row, column) that the grouped matrix loses, and whether the
# check of the run finds it. None stands for the crust weights.
FAULTS = {
    'no fault': ('growth by melt', [], False),
    'thickness row': ('growth by melt', [(DELTA, DELTA), (DELTA, ENERGY)], True),
    'energy row': ('growth by melt', [(ENERGY, DELTA), (ENERGY, ENERGY)], True),
    'lid row by the top cell': ('growth by melt', [(DELTA, B)], True),
    'cell below by the thickness': ('partly solid crust', [(A, DELTA)], True),
    'crust weights': ('partly solid crust', None, True),
    'surface node at partial cover': ('partial cover', [(ENERGY, A)], False),
}


@pytest.fixture
def faults(monkeypatch):
    """Put ``FAULTS`` in the grouped program. The whole part k of the nondimensional time selects
    the fault, so 1 compiled program serves all of them: ``lost[k]`` holds the lost entries."""
    references = {name: f.full(f.x) for name in REGIMES for f in [_factory(name)]}
    lost = np.zeros((len(FAULTS), N + 4, N + 4))
    for k, (name, entries, _) in enumerate(FAULTS.values()):
        for entry in entries or []:
            lost[k][entry] = references[name][entry]
    rates, held = cj._eval_core, jax.lax.stop_gradient
    no_weights = jnp.array([entries is None for _, entries, _ in FAULTS.values()])

    def changed(mode, radio, t, y, data, consts, *shifts):
        out = rates(mode, radio, t, y, data, consts, *shifts)
        if not shifts:
            return out
        k = jnp.floor(t).astype(int)
        crust = jnp.where(no_weights[k], held(out[2]), out[2])
        return out[0] - jnp.asarray(lost)[k] @ (y - held(y)), out[1], crust

    monkeypatch.setattr(cj, '_eval_core', changed)
    cj.clear_jit_cache()
    yield references
    cj.clear_jit_cache()


def test_a_lost_entry_gives_the_dense_jacobian_or_fails_the_comparison(faults, caplog):
    """Each lost entry fails the comparison of this file. The check of the run finds it and writes
    the dense matrix in the same call, apart from the entry of the surface node at partial cover:
    it is below the limit of this check, and only the comparison guards it."""
    for k, (fault, (name, entries, found)) in enumerate(FAULTS.items()):
        f = _factory(name)
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
            error = _row_error(_matrix(f.jac, f.x, k + 0.5), faults[name]).max()
        warned = any('dense Jacobian' in r.getMessage() for r in caplog.records)
        assert (f.info['programs'], warned) == (['jac', 'dense_jac'][: 1 + found], found), fault
        assert (error > TOL) == (entries != [] and not found), fault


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
    assert all(i['local_jac'] == (form == 'grouped') and i['jac_calls'] > 0 for i in infos)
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
