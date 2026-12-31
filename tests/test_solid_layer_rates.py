"""The entropy solver uses the solid iron layer: both forms of the rates and the output."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('sundials4py')
pytest.importorskip('jax')
pytest.importorskip('equinox')
from scipy.optimize import OptimizeResult  # noqa: E402

from tests.conftest import needs_eos  # noqa: E402
from tests.test_solid_layer_solver import LAWS, Planet, _callbacks  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120), needs_eos]


@pytest.mark.physics_invariant
def test_the_solver_slows_a_frozen_core_and_reports_its_iron_surface():
    """20 K below the melting point each law slows the cooling of the core more than 10 times,
    in NumPy and in JAX alike, and ``core_T_top`` lies between the mantle and the core."""
    planet = Planet()
    t_core = planet.t_melt - 20.0
    cooling, top = {}, {}
    for law in LAWS:
        s = planet.solver(law, t_core)
        n = s._n_stag
        y = np.r_[s._S0[:n], 0.0, t_core]
        cooling[law] = s._dSdt_single(0.0, y)[n + 1]
        s._solution = OptimizeResult(y=y[:, None], t=np.zeros(1), status=0, message='')
        top[law] = s.get_state().core_T_top
    assert cooling['none'] < 0.0 and np.isnan(top['none'])
    for law in ('constant', 'nishihara2023'):
        assert 0.0 < cooling[law] / cooling['none'] < 0.1
        assert t_core - 300.0 < top[law] < t_core - 100.0

    s = planet.solver('nishihara2023', t_core)
    scales = s._build_nondim_scales()
    rate = np.zeros(n + 2)
    assert (
        _callbacks(s, scales, 'core_module')[0](
            0.0, (y - scales.state_offset) / scales.state_scale, rate
        )
        == 0
    )
    jax_cooling = rate[n + 1] / np.broadcast_to(scales.rhs_scale, n + 2)[n + 1]
    assert jax_cooling == pytest.approx(cooling['nishihara2023'], rel=1e-8)


def test_the_melting_point_is_the_reference_only_for_a_core_that_starts_near_it():
    """Within 2 K on both sides the core temperature is offset by the melting point; farther away
    and without a law it is offset by its start value."""
    planet = Planet()
    for law, above, near in (
        ('constant', 1.99, True),
        ('nishihara2023', -1.99, True),
        ('constant', 2.01, False),
        ('nishihara2023', -2.01, False),
        ('none', 0.0, False),
    ):
        s = planet.solver(law, planet.t_melt + above, jax=False)
        reference = s._core_reference(s._S0)
        offset = s._build_nondim_scales(reference).state_offset[s._n_stag + 1]
        assert reference == (planet.t_melt if near else None)
        assert offset == (planet.t_melt if near else planet.t_melt + above)
