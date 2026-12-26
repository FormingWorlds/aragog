"""Flux of gravitational separation between 2 cells: melt that rises and crystals that sink.

At the pressure of a face the flux depends only on the melt fraction ``x``: the law ``j(x)`` is 0
in a solid (``x = 0``) and in a clear melt (``x = 1``) and has 1 peak in between (Kynch 1952). The
flux between 2 cells is the smallest ``j`` between their melt fractions where the melt fraction
rises upward, and the largest where it falls (Buerger et al. 2012, Eq. 9). For a law with 1 peak
this is the smaller of 2 amounts: the melt that one cell can supply, and the melt that the other
cell lets in as its crystals leave. So a cell gives away only a phase that it holds.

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
CHECK_GRID = 1025  # evenly spaced melt fractions of the single-peak check
PEAK_ERROR = 1.0e-6  # accepted error of the flux at the peak, relative to the peak [1]
HEAT_ERROR = 1.0e-3  # accepted error of the heat flux from the shape of the law [W/m^2]


def peak_melt_fraction(
    law: Callable,
    n_faces: int,
    xp: Any = np,
    lo: Any = 0.0,
    hi: Any = 1.0,
    rounds: int = ROUNDS,
) -> Any:
    """Melt fraction at which ``|law|`` is largest on each face, for a law with 1 peak.

    Each round takes 17 melt fractions and keeps the 2 neighbours of the best one, so 5 rounds
    from 0 to 1 find the peak to 1.5e-5 and the flux there to about 1e-9 of its value.

    Parameters
    ----------
    law : callable
        Flux law, see the module docstring.
    n_faces : int
        Number of faces.
    xp : module
        ``numpy`` or ``jax.numpy``.
    lo, hi : float or array, shape (n_faces,)
        Melt fractions between which the peak lies [1].
    rounds : int
        Number of rounds.

    Returns
    -------
    array, shape (n_faces,)
        Melt fraction of the peak [1].
    """
    grid = xp.linspace(0.0, 1.0, GRID)[:, None]
    lo, hi = lo * xp.ones(n_faces), hi * xp.ones(n_faces)
    for _ in range(rounds):
        step = (hi - lo) / (GRID - 1)
        samples = lo + grid * (hi - lo)
        peak = lo + step * xp.argmax(xp.abs(law(samples)), axis=0)
        lo, hi = xp.maximum(peak - step, 0.0), xp.minimum(peak + step, 1.0)
    return peak


def face_flux(law: Callable, below: Any, above: Any, peak: Any, xp: Any = np) -> Any:
    """Mass flux between 2 cells: the melt that one cell supplies, as far as the other takes it.

    Where the melt is lighter than the crystals the cell below supplies melt and the cell above
    takes it; where the melt is denser the roles change. The supply is the law at the melt
    fraction of the supplier, and the peak value once the supplier holds more melt than at the
    peak. The intake is the peak value until the taker holds more melt than at the peak, and the
    law after that. The smaller of the 2 is the extremum of Buerger et al. (2012), Eq. 9. Within
    the error of ``peak`` around the peak the flux is the value at ``peak``.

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
    rises = law(peak[None])[0] >= 0.0
    supplier, taker = xp.where(rises, below, above), xp.where(rises, above, below)
    supply, intake = law(xp.stack([xp.minimum(supplier, peak), xp.maximum(taker, peak)]))
    return xp.where(rises, xp.minimum(supply, intake), xp.maximum(supply, intake))


def check_single_peak(law: Callable, pressure: npt.NDArray, latent_heat: npt.NDArray) -> None:
    """Raise when :func:`face_flux` gives a wrong heat flux at a face, because ``|law|`` has a
    second peak or because :func:`peak_melt_fraction` does not find its peak.

    A dip between 2 peaks is the largest error of the flux between 2 cells. The check takes 1025
    evenly spaced melt fractions and more next to the solid and to the clear melt. Both errors
    below are those at these melt fractions; a peak or a dip between 2 of them is not seen.

    Parameters
    ----------
    law : callable
        Flux law, see the module docstring.
    pressure, latent_heat : ndarray, shape (n_faces,)
        Pressure [Pa] and latent heat [J/kg] at the faces.

    Raises
    ------
    ValueError
        If a dip changes the heat flux by more than 1e-3 W/m^2, if the search misses the peak by
        more than 1e-6 of its heat flux plus 1e-3 W/m^2, or if the law is not finite.
    """
    ends = 0.5 ** np.arange(11, 25)  # distances from the solid and from the clear melt
    x = np.sort(np.concatenate([np.linspace(0.0, 1.0, CHECK_GRID), ends, 1.0 - ends]))
    flux = np.abs(law(np.broadcast_to(x[:, None], (x.size, pressure.size))))
    found = np.abs(law(peak_melt_fraction(law, pressure.size)[None]))[0]
    highest_before = np.maximum.accumulate(flux)
    highest_after = np.maximum.accumulate(flux[::-1])[::-1]
    peak = np.maximum(highest_before[-1], found)
    dip = (np.minimum(highest_before, highest_after) - flux).max(axis=0)
    with np.errstate(invalid='ignore'):
        peak_shortfall = (1.0 - PEAK_ERROR) * peak - found
        error = latent_heat * np.maximum(dip, peak_shortfall)
    bad = np.flatnonzero(~(error <= HEAT_ERROR))  # NaN counts as bad
    if bad.size:
        k = bad[0]
        raise ValueError(
            f'the separation flux has more than 1 peak, a peak that is too narrow or a value '
            f'that is not finite over the melt fraction at {bad.size} face(s), first at '
            f'{pressure[k] / 1e9:.4g} GPa: an error of {error[k]:.3g} W/m^2. '
            'The flux between 2 cells needs 1 peak; check the density and phase-boundary tables '
            'and the width of the rheological transition, or set gravitational_separation = false'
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
