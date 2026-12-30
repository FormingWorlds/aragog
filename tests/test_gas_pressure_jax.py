"""The JAX right-hand side takes the mantle pressures that follow the surface pressure.

Module under test: ``aragog.jax.phase.MeshArrays`` on a mesh with ``mesh.gas_pressure_now``.
Invariants: every rate of the JAX path equals that of the NumPy path at the moved pressures, and
that of a mantle whose structure file holds these pressures.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import EOS_DIR, entropy_eos_copy, needs_eos
from tests.test_cell_mass_structure import write_structure
from tests.test_gas_pressure import P_REF, next_row, solver_of, write_solve

pytest.importorskip('jax')
from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos]


def rates(s):
    """The rates of the JAX path at the state of ``s``, checked against those of the NumPy path."""
    rhs, _, _ = _factory_rhs(s, None)
    state = s._S0.copy()
    if s._core_bc == 'core_module':
        state[-1] = 5000.0  # [K]; the start value, that of the lowest cell, gives a rate of 0
    got = _physical(rhs, s._build_nondim_scales())(state)
    want = np.asarray(s._dSdt_single(0.0, state))
    for part in (slice(s._n_stag), *range(s._n_stag, s._S0.size)):
        atol = 1e-13 * np.abs(want[part]).max()
        np.testing.assert_allclose(got[part], want[part], rtol=1e-10, atol=atol)
    return got[: s._n_stag]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core_bc', ['quasi_steady', 'core_module', 'energy_balance'])
def test_the_jax_rates_equal_the_numpy_rates_at_the_moved_pressure(tmp_path, core_bc):
    """With 2 kbar more gas since the solve every rate of the JAX path agrees with the NumPy path
    to 1e-10, and the cells cool as with a file that a solve wrote under this gas, to 1e-6. At the
    pressure of the old solve they cool at another rate, 10 times that limit away or more."""
    bare, now = write_structure(tmp_path / 'bare.dat'), P_REF + 2.0e8
    path = write_solve(tmp_path / 'structure.dat', bare)
    tables = entropy_eos_copy(EOS_DIR, identity_alpha=core_bc == 'core_module')
    s = solver_of(path, tables, P_REF, core_bc, n_nodes=12)
    before = rates(s)
    next_row(s, now)
    moved = rates(s)
    write_solve(path, bare, now)
    np.testing.assert_allclose(moved, rates(solver_of(path, tables, None, core_bc, 12)), 1e-6)
    assert np.max(np.abs(moved / before - 1.0)) > 1e-5
