"""The JAX right-hand side takes the mantle pressures that follow the surface pressure.

Module under test: ``aragog.jax.phase.MeshArrays`` on a mesh with ``mesh.gas_pressure_now``.
Invariant: every rate of the JAX path equals that of the NumPy path at the moved pressures.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import EOS_DIR, entropy_eos_copy, needs_eos
from tests.test_cell_mass_structure import write_structure
from tests.test_gas_pressure import P_REF, next_row, set_surface_pressure, solver_of

pytest.importorskip('jax')
from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical  # noqa: E402

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('core_bc', ['quasi_steady', 'core_module'])
def test_the_jax_rates_equal_the_numpy_rates_at_the_moved_pressure(tmp_path, core_bc):
    """With 2 kbar more gas since the solve every rate agrees to 1e-10, and the rates differ from
    those at the pressure of the solve by more than 1,000 times that limit."""
    path = set_surface_pressure(write_structure(tmp_path / 'structure.dat'), P_REF)
    tables = entropy_eos_copy(EOS_DIR, identity_alpha=core_bc == 'core_module')
    s, rates = solver_of(path, tables, P_REF, core_bc, n_nodes=12), []
    for now in (P_REF, P_REF + 2.0e8):
        next_row(s, now)
        rhs, _, _ = _factory_rhs(s, None)
        got = _physical(rhs, s._build_nondim_scales())(s._S0)
        want = np.asarray(s._dSdt_single(0.0, s._S0))
        for part in (slice(s._n_stag), *range(s._n_stag, s._S0.size)):
            atol = 1e-13 * np.abs(want[part]).max()
            np.testing.assert_allclose(got[part], want[part], rtol=1e-10, atol=atol)
        rates.append(got[: s._n_stag])
    assert np.max(np.abs(rates[1] / rates[0] - 1.0)) > 1e-7
