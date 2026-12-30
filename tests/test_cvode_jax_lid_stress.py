"""The Jacobian of core_module with the lid stress law is the full one without its cost.

Module under test: ``aragog.solver.cvode_jax``. The lid stress law couples every rate to the whole
profile, but only through the numbers of ``aragog.rheology_lid.LID_SHARED``. Invariants: the
callback of the factory writes the derivative of the same nondimensional rates and never runs the
dense program; a missing number or a distant term gives the dense matrix in the same call and after
it, with 1 warning. The reference is forward differentiation by each state (``jax.jacfwd``): for
some profiles the round-off of ``jax.jacrev`` in the rate of the top cell is above 1e-9 of the row
maximum.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
from collections import namedtuple

import pytest

jax = pytest.importorskip('jax')

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from aragog.jax.phase import PhaseParams  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from aragog.rheology_lid import LID_SHARED  # noqa: E402
from aragog.solver import cvode_jax as cj  # noqa: E402
from tests.conftest import entropy_eos_jax, make_mesh, needs_eos  # noqa: E402
from tests.test_cvode_jax_cache import _make_bc, _make_radio_tuple  # noqa: E402
from tests.test_cvode_jax_local import (  # noqa: E402
    S_REF,
    SINKING,
    _build,
    _call,
    _dense,
    _row_error,
    _state_scale,
    _states,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(900), needs_eos]

MODE = 'core_module'
TOL = 1e-9  # of the largest entry of the row
# Rate and distant state of the planted term. The first direction of the check has 0.77 at FAR.
ROW, FAR = 2, 6
Factory = namedtuple('Factory', 'rhs jac info full')
# A lid that yields at the stresses of the 'yielding' profile, 1 kPa plus 1e-7 of the pressure.
WEAK = SolidRheologyParams(enabled=True, yield_stress_c=1e3, yield_stress_mu=1e-7)
ALL_FLUXES = dict(SINKING, mixing=True, separation_viscosity='melt')
SETTINGS = {
    'strong lid': dict(ALL_FLUXES, separation_subcell=True, rheology=SolidRheologyParams(True)),
    'weak lid': dict(ALL_FLUXES, separation_subcell=True, rheology=WEAK),
    'mixture drag': dict(ALL_FLUXES, separation_viscosity='mixture', rheology=WEAK),
}


def _lid_states(n=10):
    """The states of ``_states`` and 2 columns with a cold top: the solid mantle of 'yielding'
    convects below a lid that yields, and the lid of 'hot' lies on a mushy mantle."""
    x = np.linspace(0.0, 1.0, n)
    states = _states(MODE, n)
    yielding, hot = -0.139 + 0.157 * x - 0.747 * x**8, 0.2 - 0.5 * x - 0.4 * x**6
    for name, f in {'yielding': yielding, 'hot': hot}.items():
        states[name] = np.array([*_column(f), -1e-4, 6000.0]) / _state_scale(MODE, n)
    return states


def _column(f):
    """Entropy [J/kg/K] of each cell from its melt fraction ``f``. A negative ``f`` leads from the
    solidus to the lowest entropy of the table, at -1."""
    eos, P = entropy_eos_jax(), make_mesh(N=len(f)).P_stag
    solid, liquid = np.asarray(eos.solidus_entropy(P)), np.asarray(eos.liquidus_entropy(P))
    return solid + f * np.where(f < 0, solid - eos.S_min, liquid - solid)


@functools.cache
def _factory(setting='weak lid', n=10):
    """The callbacks of 1 setting on ``n`` cells, with ``full``, the forward derivative of the rates
    by each state in turn."""
    rhs, jac, info = _build(MODE, PhaseParams(**SETTINGS[setting]), n=n)
    return Factory(rhs, jac, info, _dense(MODE, rhs, derivative=jax.jacfwd))


def _error(jac, info, full, y):
    """Largest row error of the matrix of the callback, which must come from the grouped form."""
    J, reference = _call(jac, y), full(y)
    assert info['programs'][-1] == 'jac'
    assert np.isfinite(reference).all() and np.any(reference)
    return _row_error(J, reference).max()


@functools.cache
def _terms(n=10):
    """Per number of ``LID_SHARED`` its part of the matrix, as a function of the state: the
    derivative of the rates by the number times the derivative of the number by the state."""
    data, consts = _factory('weak lid', n).rhs.program_args

    def rates(y, shift):
        return cj._eval_core(MODE, False, 0.5, y, data, consts, shift)

    @jax.jit
    def derivatives(y, shift):
        by_number = jax.jacfwd(lambda shift: rates(y, shift)[0])(shift)
        return by_number, jax.jacrev(lambda y: rates(y, shift)[1])(y)

    def terms(y):
        df_dz, dz_dy = map(np.asarray, derivatives(y, jnp.zeros(len(LID_SHARED))))
        return {k: np.outer(df_dz[:, i], dz_dy[i]) for i, k in enumerate(LID_SHARED)}

    return terms


def test_the_columns_stay_inside_the_table():
    """The solver refuses a state outside the range of the table: no cell of a column leaves it.
    The top of 'yielding' is colder than half its base, and the temperature of both cold tops
    follows the entropy, which the coldest part of the table does not give."""
    eos = entropy_eos_jax()
    for n in (3, 9, 10, 80):
        for name, y in _lid_states(n).items():
            entropy = y[:n] * S_REF
            assert eos.S_min < entropy.min() and entropy.max() < eos.S_max, (name, n)
        P, tops = make_mesh(N=n).P_stag, {}
        for name in ('yielding', 'hot'):
            S = _lid_states(n)[name][:n] * S_REF
            T, warmer = eos.temperature(P, S), eos.temperature(P, S + 1.0)
            assert warmer[-1] > T[-1] > 0.0, (name, n)
            tops[name] = T[-1] / T[0]
        assert tops['yielding'] < 0.5


@pytest.mark.parametrize('setting, n', [*[(name, 10) for name in SETTINGS], ('weak lid', 3)])
def test_the_callback_writes_the_full_jacobian(setting, n):
    """With a lid that yields and one that does not, with both forms and both viscosities of the
    separation and on the smallest mesh, the grouped matrix is the full one."""
    _, jac, info, full = _factory(setting, n)
    for name, y in _lid_states(n).items():
        assert _error(jac, info, full, y) <= TOL, name


@pytest.mark.parametrize('law', ['flux', 'temperature'])
def test_other_surface_laws_keep_the_grouped_jacobian(law):
    """The grouped matrix is the full one with a surface flux that follows the surface temperature
    and with a given surface temperature, both with the critical Rayleigh number by phase."""
    mesh, params = make_mesh(N=10), PhaseParams(**SETTINGS['weak lid'])
    if law == 'flux':
        follows = dict(surface_flux_slope=700.0, surface_flux_reference_temperature=1500.0)
        bc = _make_bc(mesh, 4, 1, 1e5, **follows)
    else:
        length = mesh.mixing_length.at[-1].set(0.0)
        lengths = dict(mixing_length_sq=length**2, mixing_length_cu=length**3)
        mesh = dataclasses.replace(mesh, mixing_length=length, **lengths)
        S = -1000.0  # of the surface node [J/kg/K], a solid
        T = entropy_eos_jax().temperature(mesh.P_basic[-1], S)
        bc = _make_bc(mesh, 5, 1, float(T), S_surf=S, surf_dr_half=1e5)
    rhs, jac, info = _build(MODE, params, bc=bc, mesh=mesh, core_module_ra_crit_cmb='phase')
    full = _dense(MODE, rhs, derivative=jax.jacfwd)
    for name, y in _lid_states().items():
        assert _error(jac, info, full, y) <= TOL, name


def test_internal_heating_keeps_the_full_jacobian():
    """With tides and radionuclides of about 1e-11 W/kg each, the size of the radiogenic heating of
    a rocky mantle, the grouped matrix is the full one. In the yielding mantle the largest share of
    each source and of both in a row is between 1 % and 50 %, so no source and no flux is hidden."""
    production, *rest = _make_radio_tuple()
    params, tides = PhaseParams(**SETTINGS['weak lid']), 1e-11
    radio = (2e-4 * production, *rest)  # the 5e-8 W/kg of the tuple, scaled to 1e-11
    rhs, jac, info = _build(MODE, params, heat=tides, radio=radio)
    full = _dense(MODE, rhs, radio=True, derivative=jax.jacfwd)
    for name, y in _lid_states().items():
        assert _error(jac, info, full, y) <= TOL, name
    y = _lid_states()['yielding']
    no_radio = (0.0 * production, *rest)
    for heat, source in ((0.0, radio), (tides, no_radio), (0.0, no_radio)):
        without = _call(_build(MODE, params, heat=heat, radio=source)[1], y)
        share = _row_error(without, full(y)).max()
        assert 0.01 < share < 0.5, share


def test_each_shared_number_moves_the_rates_of_the_yielding_state():
    """Without the part of any 1 number, some row of the full matrix misses more than 1 % of its
    largest entry, so the comparisons on this state see each number."""
    y = _lid_states()['yielding']
    reference, terms = _factory().full(y), _terms()(y)
    missing = {k: _row_error(reference - term, reference).max() for k, term in terms.items()}
    assert set(missing) == set(LID_SHARED) and min(missing.values()) > 0.01, missing


def test_the_comparison_rejects_a_wrong_matrix():
    """The limit rejects a matrix without the direct effect of theta, one without an entry beside
    the diagonal, one with the opposite sign of the core rate and that of another state."""
    y = _lid_states()['yielding']
    reference, terms = _factory().full(y), _terms()(y)
    neighbour, sign = reference.copy(), reference.copy()
    neighbour[4, 5] = 0.0
    sign[-1, -1] *= -1.0
    other = _factory().full(_lid_states()['hot'])
    faults = {'theta': reference - terms['theta'], 'neighbour': neighbour, 'sign': sign}
    for name, wrong in {**faults, 'other state': other}.items():
        assert _row_error(wrong, reference).max() > 1e6 * TOL, name
    assert _row_error(_call(_factory().jac, y), reference).max() <= TOL


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_lid_stress_jacobian_against_the_full_derivative(validation_plot):
    """On 80 cells the grouped matrix of each profile differs from the reference, ``jax.jacfwd`` of
    the same rates, by at most 1e-9 of the largest reference entry in each row. Without the part of
    the shared numbers the error of the profile with a yielding lid is above 0.1."""
    from tests.conftest import assert_figure_legend_below

    _, jac, info, full = _factory('weak lid', 80)
    errors = {}
    for name, y in _lid_states(80).items():
        reference = full(y)
        local = reference - sum(_terms(80)(y).values())
        errors[name] = [_error(jac, info, full, y), _row_error(local, reference).max()]
        assert errors[name][0] <= TOL, errors
    assert errors['yielding'][1] > 0.1, errors

    def figure():
        """Worst row error for each profile, relative to the row maximum. An error below 1e-10 is
        drawn at 1e-10, so that no round-off is in the plot."""
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
        rows = np.arange(len(errors))
        grouped, local = np.maximum(np.transpose(list(errors.values())), 1e-10)
        points = ax.plot(grouped, rows, 'o', label='Grouped matrix')
        style = dict(color=points[0].get_color(), fillstyle='none')
        ax.plot(local, rows, 'o', markersize=11, label='Without the 7 shared numbers', **style)
        ax.axvline(TOL, linestyle='--', color=plt.rcParams['text.color'], label='Limit')
        ax.set_yticks(rows, labels=list(errors))
        ax.set_xscale('log')
        ax.set_xlim(3e-11, 10)
        ax.set_xlabel(r'Largest relative row error (drawn at $10^{-10}$ if smaller)')
        fig.legend(loc='outside lower center', ncol=3)
        return fig

    validation_plot(figure, 'cvode_lid_stress_jacobian')
    assert_figure_legend_below(figure())


def test_a_state_that_is_not_finite_keeps_the_grouped_form(caplog):
    """A NaN entropy gives the matrix of the dense form, with NaN, for this call and no warning. The
    next finite state gets the grouped form again."""
    rhs, jac, info, full = _factory()
    good = _lid_states()['yielding']
    bad = good.copy()
    bad[4] = np.nan
    before = len(info['programs'])
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        J = _call(jac, bad)
        assert _row_error(_call(jac, good), full(good)).max() <= TOL
    assert info['programs'][before:] == ['dense_jac', 'jac'] and not caplog.records
    assert np.isnan(J).any()
    np.testing.assert_allclose(J, _dense(MODE, rhs)(bad), rtol=1e-12)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    melt=st.lists(st.floats(-1.0, 1.4), min_size=10, max_size=10),
    slope=st.floats(-1e-2, 1e-2),
    core=st.floats(1500.0, 9000.0),
)
def test_any_profile_passes_the_check(melt, slope, core):
    """A profile between the coldest solid of the table and hot melt, with any CMB slope [J/kg/K/m]
    and core temperature [K], keeps the grouped form and gives the full matrix. A small offset per
    cell avoids equal melt fractions and 0 and 1: the rates have a kink there and no derivative."""
    f = np.array(melt) + 1e-3 * np.sqrt(np.arange(1, 11))
    y = np.array([*_column(f), slope, core]) / _state_scale(MODE, 10)
    assert _error(*_factory()[1:], y) <= TOL


@pytest.fixture
def plant(monkeypatch):
    """Return ``plant(sizes)``, which puts 1 fault in each program traced after it. The whole part k
    of the nondimensional time selects the fault, so 1 compiled program serves all of them. The
    grouped matrix loses the derivative of number k of ``LID_SHARED`` by the state, none from k = 7
    on, and the full rates of the check gain ``sizes[k]`` times the state ``FAR`` in rate ``ROW``."""
    rates = cj._eval_core

    def plant(sizes):
        def changed(mode, radio, t, y, data, consts, *lid_shift):
            out = rates(mode, radio, t, y, data, consts, *lid_shift)
            k = jnp.floor(t).astype(int)
            if not lid_shift:
                return out.at[ROW].add(jnp.asarray(sizes)[k] * y[FAR])
            dropped = jnp.arange(len(LID_SHARED)) == k
            return out[0], jnp.where(dropped, jax.lax.stop_gradient(out[1]), out[1])

        monkeypatch.setattr(cj, '_eval_core', changed)
        cj.clear_jit_cache()

    yield plant
    cj.clear_jit_cache()


def test_a_missing_dependence_gives_the_dense_jacobian_once_and_for_all(plant, caplog):
    """The check finds each missing number, and a distant term of 1e-5 of the largest entry of its
    row: the same call and the next one return the dense matrix, with 1 warning, and the grouped
    program does not run again. With no fault or a distant term of 1e-7 it stays on."""
    y = _lid_states()['yielding']
    reference, J = _factory().full(y), np.empty((y.size, y.size))
    cases = {**dict.fromkeys(LID_SHARED, (0.0, True)), 'no fault': (0.0, False)}
    cases |= {'distant 1e-5': (1e-5, True), 'distant 1e-7': (1e-7, False)}
    sizes = [share * np.abs(reference[ROW]).max() for share, _ in cases.values()]
    plant(sizes)
    for k, (name, (_, found)) in enumerate(cases.items()):
        _, jac, info = _build(MODE, PhaseParams(**SETTINGS['weak lid']))
        expected = reference.copy()
        expected[ROW, FAR] += found * sizes[k]
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
            for _ in range(2):
                assert jac(k + 0.5, y, None, J) == 0
                assert _row_error(J, expected).max() <= TOL, name
        warnings = sum('dense Jacobian' in r.getMessage() for r in caplog.records)
        programs = ['jac', 'dense_jac', 'dense_jac'] if found else ['jac', 'jac']
        assert (info['programs'], warnings) == (programs, int(found)), name
