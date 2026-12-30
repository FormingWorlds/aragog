"""The Jacobian of core_module with the lid stress law equals the dense one without its cost.

Module under test: ``aragog.solver.cvode_jax``. The lid stress law couples every rate to the whole
profile, but only through the numbers of ``aragog.rheology_lid.LID_SHARED``. Invariants: the
callback of the factory writes the matrix of ``jax.jacrev`` of the same nondimensional rates and
never runs the dense program; a missing number gives the dense matrix in the same call and after
it, with 1 warning.
"""

from __future__ import annotations

import functools
import logging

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
from tests.conftest import needs_eos  # noqa: E402
from tests.test_cvode_jax_local import (  # noqa: E402
    ROUGH_TOL,
    SINKING,
    _build,
    _call,
    _columns,
    _dense,
    _row_error,
    _state_scale,
    _states,
)

pytestmark = [pytest.mark.integration, pytest.mark.timeout(300), needs_eos]

MODE = 'core_module'
TOL = 1e-9  # of the largest entry of the row
# A lid that yields at the stresses of the 'yielding' profile, 1 kPa plus 1e-7 of the pressure.
WEAK = SolidRheologyParams(enabled=True, yield_stress_c=1e3, yield_stress_mu=1e-7)
ALL_FLUXES = dict(SINKING, mixing=True, separation_viscosity='melt')
SETTINGS = {
    'strong lid': dict(ALL_FLUXES, separation_subcell=True, rheology=SolidRheologyParams(True)),
    'weak lid': dict(ALL_FLUXES, separation_subcell=True, rheology=WEAK),
    'cell means': dict(ALL_FLUXES, rheology=WEAK),
}


def _lid_states(n=10):
    """The states of ``_states`` and 2 columns with a cold top: 'yielding' convects just enough for
    a lid (activity between 0 and 1), and the lid of 'hot' lies on a mushy mantle."""
    x = np.linspace(0.0, 1.0, n)
    solid, liquid = _entropy_limits(n)
    melt = {'yielding': -0.039 + 0.026 * x - 0.973 * x**6, 'hot': 0.2 - 0.5 * x - 0.4 * x**6}
    states = _states(MODE, n)
    for name, f in melt.items():
        column = solid + f * (liquid - solid)
        states[name] = np.array([*column, -1e-4, 6000.0]) / _state_scale(MODE, n)
    return states


def _entropy_limits(n):
    """Entropy of the solidus and the liquidus in each cell [J/kg/K]."""
    (first, f), (second, g) = (_columns(n)[name] for name in ('solid', 'molten'))
    width = (second - first) / (g - f)
    return first - f * width, first + (1.0 - f) * width


@functools.cache
def _factory(setting='weak lid', n=10):
    """Jacobian callback, info, dense reference and program inputs of 1 factory."""
    rhs, jac, info = _build(MODE, PhaseParams(**SETTINGS[setting]), n=n)
    return jac, info, _dense(MODE, rhs), rhs.program_args


@functools.cache
def _terms(name='yielding'):
    """Per number of ``LID_SHARED`` its part of the dense matrix of a state: the derivative of the
    rates by the number times the derivative of the number by the state."""
    _, _, dense, (data, consts) = _factory()
    y = jnp.asarray(_lid_states()[name])

    def rates(y, shift):
        return cj._eval_core(MODE, False, 0.5, y, data, consts, shift)

    @jax.jit
    def derivatives(y, shift):
        by_number = jax.jacfwd(lambda shift: rates(y, shift)[0])(shift)
        return by_number, jax.jacrev(lambda y: rates(y, shift)[1])(y)

    df_dz, dz_dy = map(np.asarray, derivatives(y, jnp.zeros(len(LID_SHARED))))
    return dense(y), {k: np.outer(df_dz[:, i], dz_dy[i]) for i, k in enumerate(LID_SHARED)}


@pytest.mark.parametrize(
    'setting, n', [*[(name, 10) for name in SETTINGS], ('weak lid', 3), ('weak lid', 80)]
)
def test_the_callback_writes_the_dense_jacobian(setting, n):
    """With a lid that yields and one that does not, with both forms of the separation, on the
    smallest mesh and on 80 cells, the grouped matrix is the dense one."""
    jac, info, dense, _ = _factory(setting, n)
    for name, y in _lid_states(n).items():
        reference = dense(y)
        assert np.isfinite(reference).all() and np.any(reference)
        assert _row_error(_call(jac, y), reference).max() <= TOL, name
    assert set(info['programs']) == {'jac'}


def test_each_shared_number_moves_the_rates_of_the_yielding_state():
    """Without the part of any 1 number, some row of the dense matrix misses more than 1 % of its
    largest entry, so the comparisons on this state see each number."""
    reference, terms = _terms()
    missing = {k: _row_error(reference - term, reference).max() for k, term in terms.items()}
    assert set(missing) == set(LID_SHARED) and min(missing.values()) > 0.01, missing


def test_the_comparison_rejects_a_wrong_matrix():
    """The limit rejects a matrix without the direct effect of theta, one without an entry beside
    the diagonal, one with the opposite sign of the core rate and that of another state."""
    reference, terms = _terms()
    neighbour, sign = reference.copy(), reference.copy()
    neighbour[4, 5] = 0.0
    sign[-1, -1] *= -1.0
    other = _factory()[2](_lid_states()['hot'])
    faults = {'theta': reference - terms['theta'], 'neighbour': neighbour, 'sign': sign}
    for name, wrong in {**faults, 'other state': other}.items():
        assert _row_error(wrong, reference).max() > 1e6 * TOL, name
    assert _row_error(_call(_factory()[0], _lid_states()['yielding']), reference).max() <= TOL


@pytest.fixture
def without_one_number(monkeypatch):
    """Drop the derivative of 1 shared number by the state from the grouped matrix, not from the
    full rates of the check. The whole part of the nondimensional time is its place in
    ``LID_SHARED``, so 1 compiled program serves each number, and time 7 drops none."""
    rates = cj._eval_core

    def changed(mode, radio, t, y, data, consts, *lid_shift):
        out = rates(mode, radio, t, y, data, consts, *lid_shift)
        if not lid_shift:
            return out
        dropped = jnp.arange(len(LID_SHARED)) == jnp.floor(t)
        return out[0], jnp.where(dropped, jax.lax.stop_gradient(out[1]), out[1])

    monkeypatch.setattr(cj, '_eval_core', changed)
    cj.clear_jit_cache()
    yield
    cj.clear_jit_cache()


def test_a_missing_number_gives_the_dense_jacobian_once_and_for_all(without_one_number, caplog):
    """The check finds each missing number: the same call and the next one return the dense matrix,
    with 1 warning, and the grouped program does not run again. With all numbers it stays on."""
    y = _lid_states()['yielding']
    reference, J = _terms()[0], np.empty((y.size, y.size))
    for k, name in enumerate([*LID_SHARED, 'none']):
        _, jac, info = _build(MODE, PhaseParams(**SETTINGS['weak lid']))
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
            for _ in range(2):
                assert jac(k + 0.5, y, None, J) == 0
                assert _row_error(J, reference).max() <= TOL, name
        warnings = sum('dense Jacobian' in r.getMessage() for r in caplog.records)
        programs = ['jac', 'jac'] if name == 'none' else ['jac', 'dense_jac', 'dense_jac']
        assert (info['programs'], warnings) == (programs, int(name != 'none')), name


def test_a_state_that_is_not_finite_keeps_the_grouped_form(caplog):
    """A NaN entropy gives the matrix of the dense form for this call, without a warning; the next
    finite state gets the grouped form again."""
    jac, info, dense, _ = _factory()
    good = _lid_states()['yielding']
    bad = good.copy()
    bad[4] = np.nan
    before = len(info['programs'])
    with caplog.at_level(logging.WARNING, logger='fwl.aragog'):
        np.testing.assert_allclose(_call(jac, bad), dense(bad), rtol=1e-12)
        assert _row_error(_call(jac, good), dense(good)).max() <= TOL
    assert info['programs'][before:] == ['dense_jac', 'jac'] and not caplog.records


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    melt=st.lists(st.floats(-1.2, 1.4), min_size=10, max_size=10),
    slope=st.floats(-1e-2, 1e-2),
    core=st.floats(1500.0, 9000.0),
)
def test_any_profile_passes_the_check(melt, slope, core):
    """Every profile between cold solid and hot melt, with any CMB slope [J/kg/K/m] and core
    temperature [K], keeps the grouped form, and its matrix is the dense one."""
    solid, liquid = _entropy_limits(10)
    entropy = solid + np.array(melt) * (liquid - solid)
    jac, info, dense, _ = _factory()
    y = np.array([*entropy, slope, core]) / _state_scale(MODE, 10)
    J = _call(jac, y)
    assert np.isfinite(J).all() and info['programs'][-1] == 'jac'
    assert _row_error(J, dense(y)).max() <= ROUGH_TOL
