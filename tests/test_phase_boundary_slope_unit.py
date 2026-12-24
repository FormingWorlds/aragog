"""Slopes in entropy exactly on the solidus and the liquidus, on small synthetic tables.

The pure tables, ``T/c_p`` and the mixture have three different slopes there, so each rule has its
own expected value: the lookups take the slope of the pure table, ``temperature_slope`` takes
``T/(2 c_p)`` of the pure phase, and with a zero smoothing width the blend is the mixture.
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
pytest.importorskip('equinox')

from aragog.eos.entropy import EntropyEOS  # noqa: E402
from aragog.eos.entropy_phase import EntropyPhaseEvaluator  # noqa: E402
from tests.test_cmb_closure_slope import (  # noqa: E402
    K_SLOPE,
    _g_to_S,
    _jax_slope_and_jvp,
    write_tables,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

P = 1.0e11  # [Pa]
CP_SLOPE = 0.3  # [K kg K/J] T/c_p of both phases; the tables rise with K_SLOPE = 0.2
MUSH_SLOPE = K_SLOPE + 1000.0 / 3000.0  # the melt is 1000 K hotter, the interval 3000 J/kg/K


@pytest.fixture(scope='module')
def eos_pair(tmp_path_factory):
    """The NumPy and the JAX equation of state on the synthetic tables."""
    from aragog.jax.eos import EntropyEOS_JAX

    d = write_tables(tmp_path_factory.mktemp('eos'), CP_SLOPE, melt_offset=1000.0)
    return EntropyEOS(d), EntropyEOS_JAX(d)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('derivative', [jax.grad, jax.jacfwd], ids=['reverse', 'forward'])
@pytest.mark.parametrize('g', [-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.2])
def test_the_jax_lookup_has_the_slope_of_the_pure_table_on_a_phase_boundary(
    eos_pair, g, derivative
):
    """The JAX derivative of the temperature and of the melt fraction is that of the mixture inside
    the mush and that of the pure phase outside it and on both boundaries (``g`` 0 and 1). With a
    plain clip the melt fraction has half its mush slope there, and dT/dS is off by T/6000."""
    eos, mush = eos_pair[1], 0.0 < g < 1.0
    S = _g_to_S(eos, P, g)
    assert float(eos.melt_fraction(P, S).squeeze()) == pytest.approx(
        np.clip(g, 0, 1), rel=1e-12
    )
    dT, dphi = (
        float(derivative(lambda s: jnp.squeeze(f(P, s)))(S))
        for f in (eos.temperature, eos.melt_fraction)
    )
    assert dT == pytest.approx(MUSH_SLOPE if mush else K_SLOPE, rel=1.0e-9)
    assert dphi == pytest.approx(1.0 / 3000.0 if mush else 0.0, rel=1.0e-9, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('width', [0.0, 0.01])
@pytest.mark.parametrize('g', [0.0, 1.0], ids=['solidus', 'liquidus'])
def test_the_blend_has_one_slope_on_a_phase_boundary(eos_pair, g, width):
    """``temperature_slope`` is ``T/(2 c_p)`` in both codes and the JAX derivative of the blended
    temperature half the slope of the pure table; at zero width all three are the slope of the
    mixture. The sum of both sides (with smoothing) and a plain clip (both widths) fail."""
    eos, eos_jax = eos_pair
    S = _g_to_S(eos, P, g)
    ev = EntropyPhaseEvaluator(eos, 10.0, matprop_smooth_width=width)
    ev.set_pressure(np.array([P]))
    ev.set_entropy(np.array([S]))
    ev.update()
    slope, dT = _jax_slope_and_jvp(eos_jax, P, S, width)
    assert ev.temperature_slope()[0] == pytest.approx(slope, rel=1.0e-12)
    assert slope == pytest.approx(0.5 * CP_SLOPE if width else MUSH_SLOPE, rel=1.0e-9)
    assert dT == pytest.approx(0.5 * K_SLOPE if width else MUSH_SLOPE, rel=1.0e-9)
