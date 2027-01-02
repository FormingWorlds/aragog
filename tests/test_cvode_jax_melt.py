"""Grouped Jacobian of the core and mantle with heat transport by melt separation.

Module under test: ``aragog.solver.cvode_jax``. Subcell separation uses the cells on both
sides of a face and their neighbours. The lid stress also couples distant cells.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip('jax')

from aragog.jax.eos import EntropyEOS_JAX  # noqa: E402
from aragog.jax.phase import PhaseParams  # noqa: E402
from aragog.rheology import SolidRheologyParams  # noqa: E402
from tests import test_cvode_jax_local as local  # noqa: E402
from tests.test_separation_columns import store  # noqa: E402

__all__ = ['store']
pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]


@pytest.mark.physics_invariant
def test_grouped_core_jacobian_with_melt_separation(store, monkeypatch):
    """Match the full forward derivative at a melt front and in mush. Each entry above ``TOL`` of
    its row maximum in one matrix is nonzero in the other; smaller entries can be round-off."""
    eos = EntropyEOS_JAX(store['eos_dir'])
    # Use the same small P-S tables for the factory and the two entropy profiles.
    monkeypatch.setattr(local, 'entropy_eos_jax', lambda: eos)
    mode, cells = 'core_module', 159
    params = PhaseParams(
        grav_sep=True,
        separation_heat='phase',
        separation_follows_temperature=True,
        separation_subcell=True,
        separation_buoyancy='mixture',
        separation_viscosity='melt',
        mush_buoyancy='local',
        melt_viscosity='mgsio3',
        kappah_floor=10.0,
        k_liquid=4.0,
        phi_rheo=0.36,
        phi_width=0.05,
        rheology=SolidRheologyParams(enabled=True, stress_closure_mode='lid'),
    )
    rhs, jac, info = local._build(mode, params, n=cells)
    full = local._dense(mode, rhs, derivative=jax.jacfwd)
    states = local._states(mode, cells)
    for call, name in enumerate(('front', 'disturbed'), start=1):
        y = states[name]
        grouped = local._call(jac, y)
        assert info['programs'] == ['jac'] * call, name
        reference = full(y)
        assert np.isfinite(reference).all() and np.any(reference), name
        assert np.isfinite(grouped).all(), name
        floor = local.TOL * np.abs(reference).max(axis=1, keepdims=True)
        assert np.all(reference[np.abs(grouped) > floor] != 0), name
        assert np.all(grouped[np.abs(reference) > floor] != 0), name
        assert local._row_error(grouped, reference).max() <= 1e-6, name
