"""Heat per kg that melt carries against the crystals: 3 closures of a prototype, for comparison.

The heat flux of the separation and of the mixing is ``J * heat``, with the mass flux ``J`` of the
melt against the crystals. :func:`heat_ratio` gives ``heat`` as a multiple of
``T_m * (S_liq - S_sol)``, with ``T_m`` the mean of the solidus and liquidus temperature:

- ``endpoints``: 1, the heat of a melting from the solidus to the liquidus;
- ``local``: ``T(P, x) / T_m``, the heat of a small step along the curve of the bulk;
- ``phases``: ``(h_liq(P, T) - h_sol(P, T)) / (T_m (S_liq - S_sol))``, melt and crystals at the
  common temperature of the face, from ``melt_heat_phases.npz`` (MgSiO3, solidus 0.8 x liquidus).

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

CLOSURES = ('endpoints', 'local', 'phases')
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
    if CLOSURE == 'endpoints':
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


def mush_cp_temperature(mean: Any, temperature: Any) -> Any:
    """Temperature in the heat capacity of the mush, ``T dS/dT`` [K]."""
    return temperature if MUSH_CP == 'local' else mean
