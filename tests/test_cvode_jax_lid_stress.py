"""The Jacobian of core_module with the lid stress law equals the dense one without its cost.

Module under test: ``aragog.solver.cvode_jax``. The lid stress law couples every rate to the whole
profile, but only through a few numbers. Invariant: the callback of the factory writes the matrix
of ``jax.jacrev`` of the same nondimensional rates and never runs the dense program.
"""

from __future__ import annotations

import functools

import pytest

jax = pytest.importorskip('jax')

import numpy as np  # noqa: E402

from aragog.jax.phase import PhaseParams  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from tests.conftest import needs_eos  # noqa: E402
from tests.test_cvode_jax_local import (  # noqa: E402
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
