"""Flux of gravitational separation between 2 cells: melt that rises and crystals that sink.

At the pressure of a face the flux depends only on the melt fraction ``x``: the law ``j(x)`` is 0
in a solid (``x = 0``) and in a clear melt (``x = 1``) and has 1 peak in between (Kynch 1952). The
flux between 2 cells is the smallest ``j`` between their melt fractions where the melt fraction
rises upward, and the largest where it falls (Buerger et al. 2012, Eq. 9). For a law with 1 peak
this is the smaller of 2 amounts: the melt that one cell can supply, and the melt that the other
cell lets in as its crystals leave. So a cell gives away only a phase that it holds.

The numpy path (:mod:`aragog.solver.entropy_state`) and the JAX path (:mod:`aragog.jax.phase`) call
the same functions. The melt fractions are the cell means, or with ``energy.separation_subcell``
those of the profile inside the cells (:func:`face_melt_fractions`). A law takes melt fractions of
shape ``(m, n_faces)`` and returns the mass flux of the melt against the crystals [kg/m^2/s],
positive upward, in the same shape. A second argument moves it from the faces to other places in
the column, as node numbers: 7.3 lies 0.3 of a cell above node 7. The heat flux
[W/m^2] has its own law, :func:`heat_flux_law`, and its own peak: only the heat flux changes the
entropy of a cell, so its flux between 2 cells must be the extremum of its own law. The heat per
kg of ``energy.separation_heat = 'interval'`` is constant at a face, so there both paths take the
extremum of the mass flux and multiply it afterwards.

References
----------
- Kynch (1952), Trans. Faraday Soc. 48, 166, https://doi.org/10.1039/TF9524800166
- Buerger et al. (2012), Comput. Chem. Eng. 41, 93,
  https://doi.org/10.1016/j.compchemeng.2012.02.016
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

SEPARATION_HEAT_MODES: tuple[str, str] = ('phase', 'interval')
SEPARATION_HEAT_DEFAULT: str = 'phase'
GRID, ROUNDS = 17, 5  # melt fractions per round, rounds: the last spacing is 1.5e-5
CHECK_GRID = 1025  # evenly spaced melt fractions of the single-peak check
PEAK_ERROR = 1.0e-6  # accepted error of the flux at the peak, relative to the peak [1]
HEAT_ERROR = 1.0e-3  # accepted error of the heat flux from the shape of the law [W/m^2]
# Weight of the front u^2 (3 - 2u), u = clip(c_b / CLEAR - 1, 0, 1): 0 up to CLEAR, 1 from 2 CLEAR.
# A moved liquidus amplifies differences most where crystals are few; a bed holds about 50 %.
CLEAR = 0.01  # crystal fraction [1]


def check_separation_heat(value: Any) -> None:
    """Raise ``ValueError`` unless ``value`` is one of ``SEPARATION_HEAT_MODES``."""
    if not (isinstance(value, str) and value in SEPARATION_HEAT_MODES):
        raise ValueError(
            f'separation_heat must be one of {SEPARATION_HEAT_MODES}, got {value!r}'
        )


def heat_of_moving_melt(eos: Any, pressure: Any, mode: str) -> tuple[Any, Any]:
    """Heat that 1 kg of melt carries as it moves against crystals, at both ends of the mush.

    At constant pressure a mush has the temperature ``T = T_s + x D`` and the entropy
    ``S = S_s + x A`` at the melt fraction ``x``, with ``D = T_l - T_s`` and ``A = S_l - S_s``.
    To raise ``x`` by ``dx`` takes the heat ``T A dx``. A part of it, ``D dx`` times the heat
    capacity ``x c_l + (1 - x) c_s``, only warms the melt and the crystals. The rest changes the
    phase, and this is the heat that moving melt carries::

        L(x) = T(x) A - D (x c_l + (1 - x) c_s) = (1 - x) L(0) + x L(1)

    The enthalpy of a phase is taken as independent of its composition, and ``c_s`` and ``c_l``
    are those of crystals at the solidus and of melt at the liquidus.

    Parameters
    ----------
    eos : EntropyEOS or EntropyEOS_JAX
        Tables of the solid and of the melt.
    pressure : array, shape (n_faces,)
        Pressure [Pa].
    mode : str
        ``'phase'`` for ``L(x)``, ``'interval'`` for the heat ``latent_heat(P)`` that melts the
        whole interval, at every melt fraction, as SPIDER.

    Returns
    -------
    first, last : array, shape (n_faces,)
        ``L(0)`` and ``L(1)`` [J/kg]: the heat of the first melt and of the last crystals.

    Raises
    ------
    ValueError
        If ``mode`` is not one of ``SEPARATION_HEAT_MODES``.
    """
    check_separation_heat(mode)
    if mode == 'interval':
        whole = eos.latent_heat(pressure)
        return whole, whole
    at = eos._lookup_at_phase_boundary
    cold, hot = at('temperature', pressure, 'solid'), at('temperature', pressure, 'melt')
    gap = eos.liquidus_entropy(pressure) - eos.solidus_entropy(pressure)
    first = cold * gap - (hot - cold) * at('heat_capacity', pressure, 'solid')
    last = hot * gap - (hot - cold) * at('heat_capacity', pressure, 'melt')
    return first, last


def heat_flux_law(law: Callable, first: Any, last: Any) -> Callable:
    """Law of the heat flux that the moving melt carries: ``law(x) L(x)`` [W/m^2].

    Parameters
    ----------
    law : callable
        Law of the mass flux, see the module docstring.
    first, last : array, shape (n_faces,)
        The 2 heats of :func:`heat_of_moving_melt` [J/kg].

    Returns
    -------
    callable
        The law of the heat flux, for the same melt fractions as ``law``. It has the sign of
        ``law``, because the heat is positive. Its peak lies on the side of the larger heat.
        The heat is that of the face, also where ``law`` moves to another place.
    """
    return lambda x, *at: law(x, *at) * (first + x * (last - first))


def check_moving_melt_heat(
    pressure: npt.NDArray, first: npt.NDArray, last: npt.NDArray
) -> None:
    """Raise when the tables leave no heat for the phase change at some melt fraction.

    The heat is linear in the melt fraction, so it is positive in the whole mush exactly when its
    2 end values are.

    Parameters
    ----------
    pressure, first, last : ndarray, shape (n_faces,)
        Pressure [Pa] and the 2 heats of :func:`heat_of_moving_melt` [J/kg].

    Raises
    ------
    ValueError
        If a heat is 0, negative or not finite.
    """
    bad = np.flatnonzero(
        ~((np.minimum(first, last) > 0.0) & (np.maximum(first, last) < np.inf))
    )
    if bad.size:
        k = bad[0]
        raise ValueError(
            f'the heat of moving melt must be positive and finite, got {first[k]:.4g} J/kg at the '
            f'solidus and {last[k]:.4g} J/kg at the liquidus at {pressure[k] / 1e9:.4g} GPa '
            f'({bad.size} such faces); check the temperature, heat capacity and phase-boundary '
            'tables'
        )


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


def face_flux(
    law: Callable, below: Any, above: Any, peak: Any, *places: Any, xp: Any = np
) -> Any:
    """Flux between 2 cells: the melt that one cell supplies, as far as the other takes it.

    Where the melt is lighter than the crystals the cell below supplies melt and the cell above
    takes it; where the melt is denser the roles change. The supply is the law at the melt
    fraction of the supplier, and the peak value once the supplier holds more melt than at the
    peak. The intake is the peak value until the taker holds more melt than at the peak, and the
    law after that. The smaller of the 2 is the extremum of Buerger et al. (2012), Eq. 9. Within
    the error of ``peak`` around the peak the flux is the value at ``peak``.

    Parameters
    ----------
    law : callable
        Law of the mass flux or of the heat flux, see the module docstring.
    below, above : array, shape (n_faces,)
        Melt fraction of the cell below and above each face, in [0, 1].
    peak : array, shape (n_faces,)
        Melt fraction of the peak of the law, from :func:`peak_melt_fraction`.
    *places : array, shape (n_faces,)
        Node numbers at which the law takes ``below`` and ``above``; none, or both. The peak
        there is linear between the faces. A side whose law has the other sign gives no flux.
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    array, shape (n_faces,)
        Flux in the unit of ``law``, positive for rising melt; NaN where a melt fraction is NaN.
    """
    rises = law(peak[None])[0] >= 0.0
    supplier, taker = xp.where(rises, below, above), xp.where(rises, above, below)
    at, peaks = [], (peak, peak)
    if places:
        at = [xp.stack([xp.where(rises, *p) for p in (places, places[::-1])])]
        peaks = xp.interp(at[0], xp.arange(1, peak.size + 1), peak)
    ends = xp.stack([xp.minimum(supplier, peaks[0]), xp.maximum(taker, peaks[1])])
    supply, intake = law(ends, *at)
    flux = xp.where(rises, xp.minimum(supply, intake), xp.maximum(supply, intake))
    return xp.where(xp.where(rises, flux < 0.0, flux > 0.0), 0.0, flux) if places else flux


def temperature_limited_flux(
    flux: Any, temperature: Any, melt: Any, solidus: Any, liquidus: Any, *, xp: Any = np
) -> Any:
    """Limit the separation flux by the temperature drop along the melt flow.

    Parameters
    ----------
    flux : array, shape (n-1,)
        Flux from supply and intake, positive outwards. Use W/m^2 for the phase heat
        or kg/m^2/s for the mass flux with the interval heat.
    temperature, melt : array, shape (n,)
        Cell temperature [K] and melt mass fraction [0, 1], from the core outwards.
    solidus, liquidus : array, shape (n,)
        Temperatures [K] at the two phase boundaries at each cell pressure.
    xp : module
        NumPy or jax.numpy.

    Returns
    -------
    array, shape (n-1,)
        Signed flux in the input units. A nonfinite input gives a nonfinite flux.

    Notes
    -----
    At the mean melt fraction of each pair the difference of the two linear
    melting curves gives the reference drop. The ratio reaches one at its
    magnitude. With no reference drop, any positive drive gives full flux.
    """
    mean = 0.5 * (melt[:-1] + melt[1:])
    reference = -(1 - mean) * xp.diff(solidus) - mean * xp.diff(liquidus)
    drive = xp.sign(flux) * -xp.diff(temperature)
    magnitude = xp.abs(reference)
    # The derivative of a quotient squares the denominator. Scale both drops by
    # the same power of two where that square would be smaller than a normal float.
    small = np.sqrt(np.finfo(reference.dtype).tiny)
    scale = xp.where(magnitude < small, 1.0 / small, 1.0)
    # The value is 0 without a reference drop; the outer where also removes its slope.
    positive = xp.where(magnitude > 0, xp.minimum(xp.maximum(drive, 0.0), magnitude), 0.0)
    ratio = (positive * scale) / xp.where(magnitude > 0, magnitude * scale, 1.0)
    factor = xp.where(drive > magnitude, 1.0, ratio)
    finite = xp.isfinite(reference) & xp.isfinite(drive) & xp.isfinite(flux)
    return xp.where(finite, flux * factor, xp.nan)


def warn_temperature_reversal(
    pressure: npt.NDArray,
    solidus: npt.NDArray,
    liquidus: npt.NDArray,
    contrast: npt.NDArray,
    *,
    warn: Callable[[str], None] = logging.getLogger('fwl.' + __name__).warning,
) -> None:
    """Report the pressure range where buoyancy opposes the drop at half melt.

    Parameters
    ----------
    pressure, solidus, liquidus : ndarray
        Cell pressures [Pa] and phase temperatures [K], from the core outwards.
    contrast : ndarray
        Solid density minus liquid density [kg/m^3] at each internal face.
    warn : callable
        Receives the message once if any face has an adverse contrast.
    """
    adverse = -np.diff((solidus + liquidus) / 2) * contrast < 0
    if np.any(adverse):
        low = pressure[1:][adverse].min() / 1e9
        high = pressure[:-1][adverse].max() / 1e9
        warn(
            'At half melt the temperature limit stops separation at faces between '
            f'{low:.3f} and {high:.3f} GPa where buoyancy drives heat towards hotter rock.'
        )


def check_separation_heat_direction(heat: npt.NDArray, temperature: npt.NDArray) -> None:
    """Check face heat [W/m^2] against cell temperatures [K] and the two closed ends."""
    if (
        heat.ndim != 1
        or temperature.ndim != 1
        or heat.size != temperature.size + 1
        or not temperature.size
    ):
        raise ValueError('Expected heat and cell temperature arrays of shape (n+1,) and (n,)')
    if not np.all(np.isfinite(heat)) or not np.all(
        np.isfinite(temperature) & (temperature > 0)
    ):
        raise ValueError('Separation needs finite heat fluxes and finite positive temperatures')
    if heat[0] != 0 or heat[-1] != 0:
        raise ValueError('Separation heat crosses a boundary')
    if np.any(np.sign(heat[1:-1]) * np.diff(temperature) > 0):
        raise ValueError('Separation heats a hotter cell')


def face_melt_fractions(
    melt: Any, entropy: Any, boundaries: Callable, radii: Any, xp: Any = np
) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
    """Melt fraction just below and just above each interior face, from the profile in the cells.

    Cell means leave an error of first order in the cell size. Here the entropy of a cell has the
    van Leer slope, and its value at a face lies between those of the 2 cells. A freezing front can
    lie inside a cell: with the crystal fraction ``c`` over a cell with ``c_b``, the cell holds a
    bed up to the share ``c / c_b`` of its height, less a term for crystals ``c_m`` in the melt of
    the next cell. The melt above and the bed below both end at the front, so both sides take
    their melt fraction at its height: the melt at the face above the front, the bed at the face
    below it. For ``c_b`` up to ``CLEAR`` both heights stay at the faces. A cubic with zero end
    slopes moves them to the front from ``CLEAR`` to 2 ``CLEAR``. The flux law uses the same
    heights. The bed is mixed or its entropy falls upwards. In a smooth mush the heights agree
    with those of the faces to first order. A solid cell gives no melt. A cell of clear melt
    gives the crystals that form where it meets a bed, even if its mean lies above the liquidus.

    Parameters
    ----------
    melt, entropy : array, shape (n,)
        Melt fraction in [0, 1] and entropy [J/kg/K] of the cells, from the CMB upward.
    boundaries : callable
        ``boundaries(place)``: solidus and liquidus entropy [J/kg/K] at the node numbers ``place``.
    radii : array, shape (n + 1,)
        Radii of the basic nodes [m].
    xp : module
        ``numpy`` or ``jax.numpy``.

    Returns
    -------
    melt_fractions : tuple of 2 arrays, shape (n - 1,)
        Melt fraction below and above each interior face, in [0, 1].
    places : tuple of 2 arrays, shape (n - 1,)
        Node numbers at which they hold, for the law in :func:`face_flux`.
    """
    lower, upper, half = melt[:-1], melt[1:], 0.5 * (radii[1:] - radii[:-1])
    zero, one = xp.zeros(1), xp.ones(1)
    jump = entropy[1:] - entropy[:-1]
    rise = jump / (half[1:] + half[:-1])
    same_sign = rise[1:] * rise[:-1] > 0.0
    total = xp.where(same_sign, rise[1:] + rise[:-1], 1.0)
    # change of the entropy from the middle of a cell to its top, at most that to the next cell
    step = xp.where(same_sign, 2.0 * rise[1:] * rise[:-1] / total, 0.0) * half[1:-1]
    most_step = xp.minimum(xp.abs(jump[1:]), xp.abs(jump[:-1]))
    step = xp.clip(step, -most_step, most_step)
    # crystals of a cell and of the melt above it, relative to the bed below it, if it is one
    solid = 1.0 - melt
    u = xp.clip(solid[:-2] / CLEAR - 1.0, 0.0, 1.0)
    weight = u**2 * (3.0 - 2.0 * u)
    under = xp.where(solid[:-2] > 0.0, solid[:-2], 1.0)
    cell = xp.clip(solid[1:-1] / under, 0.0, 1.0)
    over = xp.clip(solid[2:] / under, 0.0, cell)
    front_below = xp.concatenate([one, 1.0 - weight * (1.0 - cell) * (1.0 + over)])
    front_above = xp.concatenate([weight * (cell - over) * (1.0 + over), zero])

    cells = xp.arange(lower.size)
    places = cells + 1.0 + front_above, cells + front_below

    def melt_at(cell_entropy, place):
        solidus, liquidus = boundaries(place)
        share = (cell_entropy - solidus) / xp.maximum(liquidus - solidus, 1e-10)
        return xp.clip(share, 0.0, 1.0)

    # entropy that falls upward in the bed goes on falling up to the front
    fall = xp.minimum(xp.concatenate([zero, rise[:-1]]), 0.0)
    fall = fall * (half[:-1] + 2.0 * front_above * half[1:])
    gain = xp.maximum(xp.concatenate([zero, step]), 0.0)
    below = melt_at(entropy[:-1] + fall + gain, places[0])
    above = melt_at(entropy[1:] - xp.concatenate([step, zero]), places[1])
    least, most = xp.minimum(lower, upper), xp.maximum(lower, upper)
    below = xp.clip(below, least, xp.minimum(most, 2.0 * lower))
    above = xp.minimum(above, xp.minimum(most, 2.0 * upper))
    return (below, above), places


def check_single_peak(law: Callable, pressure: npt.NDArray) -> None:
    """Raise when :func:`face_flux` gives a wrong heat flux at a face, because ``|law|`` has a
    second peak or because :func:`peak_melt_fraction` does not find its peak.

    A dip between 2 peaks is the largest error of the flux between 2 cells. The check takes 1025
    evenly spaced melt fractions and more next to the solid and to the clear melt. Both errors
    below are those at these melt fractions; a peak or a dip between 2 of them is not seen.

    Parameters
    ----------
    law : callable
        Law of the heat flux [W/m^2], from :func:`heat_flux_law`.
    pressure : ndarray, shape (n_faces,)
        Pressure at the faces [Pa].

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
        error = np.maximum(dip, peak_shortfall)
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


def check_no_missing_phase(
    heat_flux: npt.NDArray, below: npt.NDArray, above: npt.NDArray
) -> None:
    """Raise when a face takes out of a cell a phase that the cell does not hold, or when a flux
    crosses the CMB or the surface.

    Rising melt (positive flux) needs melt in the cell below and crystals in the cell above;
    sinking melt needs the reverse. The check is exact, with no tolerance.

    Parameters
    ----------
    heat_flux : ndarray, shape (n + 1,)
        Heat flux of separation at the basic nodes [W/m^2], positive for rising melt.
    below, above : ndarray, shape (n - 1,)
        Melt fractions below and above the interior faces that gave the flux, in [0, 1].

    Raises
    ------
    RuntimeError
        If a face breaks the rule or a wall carries a flux.
    """
    flux = heat_flux[1:-1]
    bad = np.flatnonzero(
        ((flux > 0.0) & ((below == 0.0) | (above == 1.0)))
        | ((flux < 0.0) & ((below == 1.0) | (above == 0.0)))
    )
    if bad.size:
        k = bad[0]
        raise RuntimeError(
            f'separation flux {flux[k]:.6e} W/m^2 at basic node {k + 1} takes out of a cell '
            f'a phase that it does not hold: melt fraction {below[k]:.6g} below, '
            f'{above[k]:.6g} above ({bad.size} such faces)'
        )
    if heat_flux[0] != 0.0 or heat_flux[-1] != 0.0:
        raise RuntimeError(
            f'separation flux at the walls is not 0: {heat_flux[0]:.6e} W/m^2 at the CMB, '
            f'{heat_flux[-1]:.6e} at the surface'
        )
