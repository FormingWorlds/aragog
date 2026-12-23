"""Flux of gravitational separation between 2 cells: melt that rises and crystals that sink.

At the pressure of a face the flux depends only on the melt fraction ``x``: the law ``j(x)`` is 0
in a solid (``x = 0``) and in a clear melt (``x = 1``) and has 1 peak in between (Kynch 1952). The
flux between 2 cells is the smallest ``j`` between their melt fractions where the melt fraction
rises upward, and the largest where it falls (Buerger et al. 2012, Eq. 9). So a cell gives away
only a phase that it holds, and it takes in no more than it can pass on.

The numpy path (:mod:`aragog.solver.entropy_state`) and the JAX path (:mod:`aragog.jax.phase`) call
the same functions. A law takes melt fractions of shape ``(m, n_faces)`` and returns the mass
flux of the melt against the crystals [kg/m^2/s], positive upward, in the same shape.

References
----------
- Kynch (1952), Trans. Faraday Soc. 48, 166, https://doi.org/10.1039/TF9524800166
- Buerger et al. (2012), Comput. Chem. Eng. 41, 93,
  https://doi.org/10.1016/j.compchemeng.2012.02.016
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

GRID, ROUNDS = 17, 5  # melt fractions per round, rounds: the last spacing is 1.5e-5
CHECK_GRID = 257  # melt fractions of the single-peak check
DIP = 1.0e-6  # largest accepted dip on a side of the peak, relative to the peak [1]
PEAK_HEAT_FLOOR = 1.0e-3  # peak heat flux below which the shape is not checked [W/m^2]


def peak_melt_fraction(law: Callable, n_faces: int, xp: Any = np) -> Any:
    """Melt fraction at which ``|law|`` is largest on each face, for a law with 1 peak.

    Each round takes 17 melt fractions and keeps the 2 neighbours of the best one, so the peak
    is found to 1.5e-5 and the flux there to about 1e-9 of its value.

    Parameters
    ----------
    law : callable
        Flux law, see the module docstring.
    n_faces : int
        Number of faces.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    array, shape (n_faces,)
        Melt fraction of the peak [1].
    """
    grid = xp.linspace(0.0, 1.0, GRID)[:, None]
    lo, hi = xp.zeros(n_faces), xp.ones(n_faces)
    for _ in range(ROUNDS):
        step = (hi - lo) / (GRID - 1)
        peak = lo + step * xp.argmax(xp.abs(law(lo + grid * (hi - lo))), axis=0)
        lo, hi = xp.maximum(peak - step, 0.0), xp.minimum(peak + step, 1.0)
    return peak


def face_flux(law: Callable, below: Any, above: Any, peak: Any, xp: Any = np) -> Any:
    """Mass flux between 2 cells: the smallest ``law`` between their melt fractions where the
    upper cell holds more melt, the largest where it holds less.

    Parameters
    ----------
    law : callable
        Flux law, see the module docstring.
    below, above : array, shape (n_faces,)
        Melt fraction of the cell below and above each face, in [0, 1].
    peak : array, shape (n_faces,)
        Melt fraction of the peak of the law, from :func:`peak_melt_fraction`.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    array, shape (n_faces,)
        Mass flux [kg/m^2/s], positive for rising melt; NaN where a melt fraction is NaN.
    """
    middle = xp.clip(peak, xp.minimum(below, above), xp.maximum(below, above))
    flux = law(xp.stack([below, above, middle]))
    return xp.where(below <= above, flux.min(axis=0), flux.max(axis=0))


def check_single_peak(
    law: Callable, pressure: npt.NDArray, latent_heat: npt.NDArray, setting: str = ''
) -> None:
    """Raise when ``|law|`` has a second peak at a face, which :func:`face_flux` cannot treat.

    Faces whose largest heat flux is below 1e-3 W/m^2 are not checked: where the melt is denser
    than the crystals the porosity is close to 0 and the flux is about 1e-9 W/m^2.

    Parameters
    ----------
    law : callable
        Flux law, see the module docstring.
    pressure, latent_heat : ndarray, shape (n_faces,)
        Pressure [Pa] and latent heat [J/kg] at the faces.
    setting : str
        Text for the message that names the setting under test.

    Raises
    ------
    ValueError
        If ``|law|`` falls by more than 1e-6 of its peak before the peak, rises after it, or is
        not finite.
    """
    x = np.broadcast_to(np.linspace(0.0, 1.0, CHECK_GRID)[:, None], (CHECK_GRID, pressure.size))
    flux = np.abs(law(x))
    peak, at = flux.max(axis=0), flux.argmax(axis=0)
    rows = np.arange(CHECK_GRID)[:, None]
    rising = np.maximum.accumulate(np.where(rows <= at, flux, 0.0)) - flux
    falling = np.maximum.accumulate(np.where(rows >= at, flux, 0.0)[::-1])[::-1] - flux
    dip = np.where(rows <= at, rising, falling).max(axis=0)
    # Written so that a NaN of the tables counts as bad.
    bad = np.flatnonzero(~(dip <= DIP * peak) & ~(peak * latent_heat <= PEAK_HEAT_FLOOR))
    if bad.size:
        k = bad[0]
        raise ValueError(
            f'the separation flux has more than 1 peak or is not finite over the melt fraction '
            f'at {bad.size} face(s), first at {pressure[k] / 1e9:.4g} GPa: a dip of '
            f'{dip[k] / peak[k]:.3g} of the peak{setting}. The flux between 2 cells needs 1 '
            'peak; check the density and phase-boundary tables, or set '
            'gravitational_separation = false'
        )


def check_no_missing_phase(mass_flux: npt.NDArray, melt_fraction: npt.NDArray) -> None:
    """Raise when a face takes out of a cell a phase that the cell does not hold, or when mass
    crosses the CMB or the surface.

    Rising melt (positive flux) needs melt in the cell below and crystals in the cell above;
    sinking melt needs the reverse. The check is exact, with no tolerance.

    Parameters
    ----------
    mass_flux : ndarray, shape (n + 1,)
        Separation mass flux at the basic nodes [kg/m^2/s], positive upward.
    melt_fraction : ndarray, shape (n,)
        Melt fraction of the cells, in [0, 1].

    Raises
    ------
    RuntimeError
        If a face breaks the rule or a wall carries a flux.
    """
    flux, below, above = mass_flux[1:-1], melt_fraction[:-1], melt_fraction[1:]
    bad = np.flatnonzero(
        ((flux > 0.0) & ((below == 0.0) | (above == 1.0)))
        | ((flux < 0.0) & ((below == 1.0) | (above == 0.0)))
    )
    if bad.size:
        k = bad[0]
        raise RuntimeError(
            f'separation flux {flux[k]:.6e} kg/m^2/s at basic node {k + 1} takes out of a cell '
            f'a phase that it does not hold: melt fraction {below[k]:.6g} below, '
            f'{above[k]:.6g} above ({bad.size} such faces)'
        )
    if mass_flux[0] != 0.0 or mass_flux[-1] != 0.0:
        raise RuntimeError(
            f'separation flux at the walls is not 0: {mass_flux[0]:.6e} kg/m^2/s at the CMB, '
            f'{mass_flux[-1]:.6e} at the surface'
        )
