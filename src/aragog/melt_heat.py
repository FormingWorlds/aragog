"""Heat per kg that melt carries against the crystals: 3 closures of a prototype, for comparison.

The heat flux of the separation and of the mixing is ``J * heat``, with the mass flux ``J`` of the
melt against the crystals. :func:`heat_ratio` gives ``heat`` as a multiple of
``T_m * (S_liq - S_sol)``, with ``T_m`` the mean of the solidus and liquidus temperature:

- ``endpoints``: 1, the heat of a melting from the solidus to the liquidus;
- ``local``: ``T(P, x) / T_m``, the heat of a small step along the curve of the bulk;
- ``phases``: ``(h_liq(P, T) - h_sol(P, T)) / (T_m (S_liq - S_sol))``, melt and crystals at the
  common temperature of the face, from ``melt_heat_phases.npz`` (MgSiO3, solidus 0.8 x liquidus);
- ``mush``: the same difference from the run tables alone, in the separation only (the mixing keeps
  1), see :func:`mush_ratio`.

The environment selects them for the whole process: ``ARAGOG_MELT_HEAT`` (above) and
``ARAGOG_MUSH_CP`` (``endpoints`` or ``local``), the temperature in the heat capacity of the mush.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger('fwl.' + __name__)

CLOSURES = ('endpoints', 'local', 'phases', 'mush')
CLOSURE = os.environ.get('ARAGOG_MELT_HEAT', 'endpoints')
MUSH_CP = os.environ.get('ARAGOG_MUSH_CP', 'endpoints')
if CLOSURE not in CLOSURES or MUSH_CP not in CLOSURES[:2]:
    raise ValueError(f'ARAGOG_MELT_HEAT={CLOSURE!r}, ARAGOG_MUSH_CP={MUSH_CP!r}')
logger.warning('PROTOTYPE heat of melting: %s, heat capacity of the mush: %s', CLOSURE, MUSH_CP)

with np.load(Path(__file__).with_name('melt_heat_phases.npz')) as _table:
    _LOG10_P, _RATIO = _table['log10_P'], _table['ratio']


def heat_ratio(pressure: Any, melt: Any, temperature: Any, mean: Any, xp: Any = np) -> Any:
    """Heat per kg of melt that moves, over ``T_m (S_liq - S_sol)`` [1].

    Parameters
    ----------
    pressure : array
        Pressure of the faces [Pa], which must lie in the table for ``phases``.
    melt : array
        Melt fraction [1].
    temperature, mean : array
        Temperature at ``(pressure, melt)`` and the mean of solidus and liquidus [K].
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    array
        1 for ``endpoints``, else the ratio, linear in log10 P and in the melt fraction.
    """
    if CLOSURE in ('endpoints', 'mush'):
        return xp.ones(())
    if CLOSURE == 'local':
        return temperature / mean
    table = xp.asarray(_RATIO)
    n_p, n_x = table.shape
    u = (xp.log10(xp.maximum(pressure, 1.0)) - _LOG10_P[0]) / (_LOG10_P[1] - _LOG10_P[0])
    v = xp.clip(melt, 0.0, 1.0) * (n_x - 1)
    u = xp.clip(u, 0.0, n_p - 1.0)
    i = xp.clip(xp.floor(u), 0, n_p - 2).astype(int)
    k = xp.clip(xp.floor(v), 0, n_x - 2).astype(int)
    a, b = u - i, v - k
    low = (1.0 - b) * table[i, k] + b * table[i, k + 1]
    high = (1.0 - b) * table[i + 1, k] + b * table[i + 1, k + 1]
    return (1.0 - a) * low + a * high


def mush_ratio(eos: Any, pressure: Any) -> Any:
    """Phase heat of the linear mush over ``T_m (S_liq - S_sol)``, as a function of the melt fraction.

    With ``T = T_s + x D`` and ``S = S_s + x A`` at fixed pressure, a step ``dx`` of the bulk takes
    ``T A dx``. This is the heat of the phase change plus the heat that warms both phases by
    ``D dx``, so ``h_liq - h_sol = T A - D (x c_liq + (1 - x) c_sol)``. The heat capacity of each
    phase is that of its table at its own end of the melting interval, where the phase is stable.

    Parameters
    ----------
    eos : EntropyEOS or EntropyEOS_JAX
        Tables of the run.
    pressure : array
        Pressure of the faces [Pa].

    Returns
    -------
    callable
        ``ratio(x)`` [1] for melt fractions ``x``; 1 for the other closures.
    """
    if CLOSURE != 'mush':
        return lambda x: 1.0
    at_end = eos._lookup_at_phase_boundary
    cold, hot = (
        at_end('temperature', pressure, 'solid'),
        at_end('temperature', pressure, 'melt'),
    )
    cp_solid = at_end('heat_capacity', pressure, 'solid')
    cp_melt = at_end('heat_capacity', pressure, 'melt')
    gap, width = eos.liquidus_entropy(pressure) - eos.solidus_entropy(pressure), hot - cold

    def ratio(x):
        bulk = (cold + x * width) * gap
        warming = width * (x * cp_melt + (1.0 - x) * cp_solid)
        return (bulk - warming) / (0.5 * (cold + hot) * gap)

    return ratio


def mush_cp_temperature(mean: Any, temperature: Any) -> Any:
    """Temperature in the heat capacity of the mush, ``T dS/dT`` [K]."""
    return temperature if MUSH_CP == 'local' else mean
