"""With the sub-grid lid off, the solve path equals the stored run of the code without the lid.

The reference (``tests/reference/subgrid_lid_v0_reference.npz``) is the off-path probe of
``tests/reference/subgrid_lid_v0_probe.py`` on the commit in its ``base_commit`` key: the mesh,
one right-hand side and a 2-yr solve, without and with the solid rheology ('lid' closure), on
CVODE with the finite-difference Jacobian and with a JAX factory (built with
``lid_params=None``). The mesh and the right-hand side must match to rtol 1e-10 and the solve to
rtol 1e-9, above the round-off between the macOS and Linux builds; a JAX case must have called
the JAX right-hand side. The runs take the cell mass from the table density, as the stored code
did (``mass_from_tables``). On the quasi_steady and core_module modes a 5-yr NumPy solve also
matches its end state and its boundary heat to rtol 1e-8, its heat sources to 1e-5 and its state
heat to 1e-4, with tidal and radiogenic heating; the core_module entries come from the commit in
``mode_core_module/commit``, which holds the current CMB boundary-layer law. The solver residual
and the core energy are differences of large terms, so they match to 1e-7 and 1e-12 of the
surface energy (measured: 1.3e-8 and, between macOS and Linux, 2.2e-14).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.reference.subgrid_lid_v0_probe import CASES, MODES, case_name, mode_probe, probe
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos]

OFF_PATH_RTOL = 1e-8
REFERENCE = Path(__file__).resolve().parent / 'reference' / 'subgrid_lid_v0_reference.npz'


@pytest.fixture(scope='module')
def reference():
    with np.load(REFERENCE) as ref:
        return {k: ref[k] for k in ref.files}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(('rheology', 'jax'), CASES, ids=[case_name(*c) for c in CASES])
def test_lid_off_path_equals_the_base(mass_from_tables, reference, rheology, jax):
    """Off by default, the lid leaves the mesh, the right-hand side and a short solve as they
    were on the base commit, without and with the solid rheology, on both Jacobian paths."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    if jax:
        pytest.importorskip('jax')
        pytest.importorskip('equinox')
    got = probe(rheology, jax, EOS_DIR, {'lid_params': None} if jax else None)
    name = case_name(rheology, jax)

    def ref(key):
        return reference[f'{name}/{key}']

    for key in ('r_basic', 'r_stag', 'volume', 'rhs'):
        np.testing.assert_allclose(got[key], ref(key), rtol=1e-10, atol=0)
    assert int(got['status'][0]) == int(ref('status')[0]) == 0
    assert got['t'][-1] == pytest.approx(float(ref('t')[-1]), rel=1e-12)
    np.testing.assert_allclose(got['y_end'], ref('y_end'), rtol=1e-9, atol=0)
    if jax:
        assert int(got['jax_rhs_calls'][0]) > 0
        assert int(ref('jax_rhs_calls')[0]) > 0
    else:
        assert int(got['jax_rhs_calls'][0]) == 0
    assert got['y_end'].size == got['r_stag'].size  # no lid states with the lid off


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('mode', MODES)
def test_lid_off_core_mode_equals_the_base(mass_from_tables, reference, mode):
    """Off by default, the lid leaves the end state and every energy integral of a 5-yr solve
    as they were on the base commit, on the quasi_steady and core_module modes."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    got = mode_probe(mode, EOS_DIR)
    stored = {
        k.split('/', 1)[1]: reference[k] for k in reference if k.startswith(f'mode_{mode}/')
    }
    assert int(got['status'][0]) == int(stored['status'][0]) == 0
    assert got['t_end'][0] == pytest.approx(float(stored['t_end'][0]), rel=1e-12)
    np.testing.assert_allclose(got['y_end'], stored['y_end'], rtol=OFF_PATH_RTOL, atol=0)
    integrals = {k for k in stored if k.startswith('ei/')}
    assert len(integrals) > 3
    assert all(float(stored[k][0]) != 0.0 for k in ('ei/F_int', 'ei/Q_radio', 'ei/Q_tidal'))
    assert integrals <= set(got)
    heat = abs(float(stored['ei/F_int'][0]))
    # The state heat and its residual take the table mass of the last call for the whole path.
    limits = {'ei/solver_residual': 1e-7 * heat, 'ei/core': 1e-12 * heat}
    # The stored source heat reads the table density without the phase blend.
    rtol = {'ei/Q_radio': 1e-5, 'ei/Q_tidal': 1e-5, 'ei/state_heat': 1e-4}
    for key in integrals - set(limits) - {'ei/Q_radio_cons', 'ei/Q_tidal_cons'}:
        np.testing.assert_allclose(
            got[key], stored[key], rtol=rtol.get(key, OFF_PATH_RTOL), atol=0, err_msg=key
        )
    for key, limit in limits.items():
        assert abs(got[key][0] - stored[key][0]) <= limit, key
    assert not np.isclose(
        float(stored['ei/Q_radio'][0]), float(stored['ei/Q_tidal'][0]), rtol=0.1
    )
