"""Convection and melt supply at the base of a solid lid.

Heat flux is positive upwards and the front speed is positive into the mantle.
Both array libraries interpolate the same tables at the pressure of the top cell.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from typing import NamedTuple

import numpy as np

from aragog.separation import (
    check_moving_melt_heat,
    check_single_peak,
    face_flux,
    heat_flux_law,
    heat_of_moving_melt,
    peak_melt_fraction,
)

WIDTH = 0.002
VISCOUS_COEFFICIENT = 0.47  # Davaille and Jaupart (1993), equation 21b
BUDGET_RTOL = 1.0e-6  # accepted relative excess of the melt that a growing lid needs [1]


class LidSupply(NamedTuple):
    """Properties at the pressure of the lid base.

    Attributes
    ----------
    entropy : ndarray
        Specific entropy from the solidus through the liquidus blend [J/kg/K].
    slope : ndarray
        Negative derivative of log dynamic viscosity with temperature [1/K].
    melt_flux : ndarray
        Heat supplied by melt to a solid receiver [W/m²].
    heat : float
        Specific enthalpy difference from solidus to liquidus [J/kg].
    conduction : float
        Heat flux along the solidus [W/m²].
    retention : float
        Fraction of the crystals that remain on the lid [0, 1].
    moved_heat : ndarray or None
        Heat of :func:`heat_moved_by_melt` [J/kg]. None with ``separation_heat = 'interval'``.
    """

    entropy: np.ndarray
    slope: np.ndarray
    melt_flux: np.ndarray
    heat: float
    conduction: float
    retention: float
    moved_heat: np.ndarray | None = None


class MeltBudget(NamedTuple):
    """Law of the melt below a growing lid, for :func:`check_melt_budget`.

    Attributes
    ----------
    law : callable
        Mass flux of the melt against the crystals at the lid base [kg/m²/s].
    peak : ndarray, shape (1,)
        Melt fraction at the peak of the heat flux of ``law`` [1].
    first, last : ndarray, shape (1,)
        Heat of the moving melt at the solidus and at the liquidus [J/kg].
    """

    law: Callable
    peak: np.ndarray
    first: np.ndarray
    last: np.ndarray


def melt_budget(solver):
    """Return the :class:`MeltBudget` at the pressure of the top cell of ``solver``.

    Raises
    ------
    ValueError
        If the heat of the moving melt is not positive or the heat flux has a second peak.
    """
    pressure = np.array([solver._lid_P])
    first, last = heat_of_moving_melt(
        solver.entropy_eos, pressure, solver.state._separation_heat
    )
    check_moving_melt_heat(pressure, first, last)
    law = solver.state.separation_law(lid=True)
    heat_flux = heat_flux_law(law, first, last)
    check_single_peak(heat_flux, pressure)
    return MeltBudget(law, peak_melt_fraction(heat_flux, 1), first, last)


def heat_moved_by_melt(fraction, first, last, retention):
    """Return the heat that the rest of the cell loses for 1 kg of arriving melt [J/kg].

    Of 1 kg of melt that freezes on the lid, the share ``retention`` of the crystals stays. The
    lid takes ``retention`` kg of the cell, and that mass brings ``retention * fraction`` kg of
    the melt. The rest, ``1 - retention * fraction`` kg, moves against the crystals and carries
    the heat ``L(x)`` of :func:`aragog.separation.heat_of_moving_melt`.

    Parameters
    ----------
    fraction : float or ndarray
        Melt fraction ``x`` of the cell [1].
    first, last : float or ndarray
        ``L(0)`` and ``L(1)`` [J/kg].
    retention : float
        Fraction of crystals retained on the lid [0, 1].
    """
    return (1.0 - retention * fraction) * (first + fraction * (last - first))


def build_supply(solver, retention):
    """Tabulate the separation flux and viscosity slope at the top-cell pressure.

    Evaluate the full viscosity along the phase curve so that its derivative includes
    both the thermal dependence and the change in melt fraction. The hydrostatic
    solidus gradient is rho g dT_sol/dP.

    Parameters
    ----------
    solver : EntropySolver
        Column with a mush base and gravitational separation.
    retention : float
        Fraction of crystals retained on the lid [0, 1].

    Returns
    -------
    LidSupply
        Properties shared by the heat balance and the Jacobian.
    """
    pressure, eos = solver._lid_P, solver.entropy_eos
    phase = copy(solver.state.phase_staggered)
    gravity = abs(float(np.ravel(phase.gravitational_acceleration())[-1]))
    span = solver._lid_S_liq - solver._lid_S_sol
    entropy = np.linspace(solver._lid_S_sol, solver._lid_S_liq, 16385)
    # The phase blend reaches pure liquid within 20 tanh widths in double precision.
    width = max(phase._matprop_smooth_width, 1.0 / 16384)
    end = min(float(eos.S_max), solver._lid_S_liq + 20.0 * width * span)
    if end > solver._lid_S_liq:
        entropy = np.r_[entropy, np.linspace(solver._lid_S_liq, end, 4097)[1:]]
    phase.set_pressure(np.full_like(entropy, pressure))
    phase.set_entropy(entropy)
    phase.update()
    temperature = np.ravel(phase.temperature())
    fraction = np.ravel(phase.melt_fraction())
    viscosity = np.ravel(phase.viscosity())
    # Both properties can be constant at an edge of the temperature table.
    delta_t = np.gradient(temperature)
    slope = np.divide(
        -np.gradient(np.log(viscosity)), delta_t, out=np.zeros_like(delta_t), where=delta_t != 0
    )
    heat = float(np.asarray(eos.latent_heat(pressure)).item())
    law, peak, first, last = melt_budget(solver)
    melt_flux = face_flux(
        heat_flux_law(law, first, last), fraction, np.zeros_like(fraction), peak
    )
    moved_heat = None
    if solver.state._separation_heat == 'phase':
        moved_heat = heat_moved_by_melt(fraction, first, last, retention)
    p = pressure * np.array([0.9, 1.1])
    solidus = np.ravel(eos.temperature(p, np.ravel(eos.solidus_entropy(p))))
    gradient = solver._lid_rho * gravity * (solidus[1] - solidus[0]) / (p[1] - p[0])
    conduction = solver._lid_k_crust * gradient
    if not (
        heat > 0
        and np.isfinite([heat, conduction]).all()
        and np.isfinite(slope).all()
        and np.isfinite(melt_flux).all()
        and (melt_flux >= 0).all()
    ):
        raise ValueError('Invalid heat, separation flux or viscosity slope at the lid base')
    return LidSupply(entropy, slope, melt_flux, heat, conduction, retention, moved_heat)


def viscous_temperature(slope, xp=np):
    """Return the viscous temperature scale [K] for -d ln eta/dT [1/K].

    Davaille and Jaupart (1993), equation 19. A constant viscosity leaves the
    full temperature drop as the limit on convection.
    """
    return 1.0 / xp.maximum(slope, 1.0e-12)


def viscous_base_flux(slope, k, rho, cp, alpha, g, eta, xp=np):
    """Upward limit on convection [W/m²] for a strongly temperature-dependent viscosity.

    Davaille and Jaupart (1993), equation 21b, doi:10.1017/S0022112093001740.

    Parameters
    ----------
    slope : float
        Negative logarithmic viscosity derivative at constant pressure [1/K].
    k, rho, cp : float
        Conductivity [W/m/K], density [kg/m³] and heat capacity [J/kg/K].
    alpha, g, eta : float
        Expansivity [1/K], gravity [m/s²] and dynamic viscosity [Pa s].
    xp : module
        NumPy or JAX array functions.
    """
    scale = viscous_temperature(slope, xp)
    kappa = k / (rho * cp)
    return (
        VISCOUS_COEFFICIENT
        * k
        * scale ** (4.0 / 3.0)
        * (alpha * rho * g / (kappa * eta)) ** (1.0 / 3.0)
    )


def base_heat_supply(table, entropy, full, k, rho, cp, alpha, g, eta, xp=np):
    """Return conduction plus convection [W/m²] and the melt supply for :func:`lid_growth_rate`.

    Interpolate at the cell entropy [J/kg/K]. The smaller of the flux from
    the full temperature drop and the viscous flux limits convection.
    The material properties have the units of :func:`viscous_base_flux`.
    The melt supply is the tuple ``(melt, heat, retention, moved_heat)``.
    """
    slope = xp.interp(entropy, table.entropy, table.slope)
    limit = viscous_base_flux(slope, k, rho, cp, alpha, g, eta, xp)
    melt = xp.interp(entropy, table.entropy, table.melt_flux)
    moved_heat = table.moved_heat
    if moved_heat is not None:
        moved_heat = xp.interp(entropy, table.entropy, moved_heat)
    supply = melt, table.heat, table.retention, moved_heat
    return table.conduction + xp.minimum(full, limit), supply


def lid_growth_rate(
    q_b,
    F_c,
    melt,
    rho,
    dh,
    heat,
    dh_melt,
    retention,
    moved_heat=None,
    *,
    front=1.0,
    stop=1.0,
    xp=np,
):
    """Return the front speed [m/s], heat lost by the cell [W/m²] and active stop [1].

    Parameters
    ----------
    q_b, F_c, melt : float
        Conduction into the lid, heat from conduction and convection below it,
        and the available heat of rising melt [W/m²].
    rho : float
        Density used in the volume balance of the top cell [kg/m³].
    dh, heat, dh_melt : float
        Specific heat jumps [J/kg] to the cell, the liquidus and the minimum
        melt fraction on retreat. Only the speed uses the last of these.
    retention : float
        Fraction of crystals retained on the lid [0, 1].
    moved_heat : float or None
        Heat that the rest of the cell loses for 1 kg of arriving melt [J/kg], see
        :class:`LidSupply`. The melt that arrives then gives ``retention * dh + moved_heat``.
        With None it gives the heat of the whole melting interval, or ``dh`` above the liquidus.
    front, stop : float
        Weights of the remaining melt and the thickness limit [1].
    xp : module
        NumPy or JAX array functions.
    """
    drive = q_b - F_c
    width = xp.hypot(dh, WIDTH * heat)
    arriving = xp.maximum(heat, dh) if moved_heat is None else retention * dh + moved_heat
    growth = xp.maximum((drive - melt) / width, retention * drive / arriving)
    retreat = drive / xp.maximum(dh, dh_melt)
    speed = front * stop * xp.where(drive > 0.0, growth, retreat) / rho
    # Melt can supply all the heat even without a thickness limit.
    active_stop = xp.where((drive > 0) & (growth == 0), 1.0, stop)
    return speed, q_b - rho * speed * dh, active_stop


def check_melt_budget(budget, table, x, *, rho, dh, q_b, F_c, F_base, speed):
    """Raise when a growing lid needs more melt than can rise or keeps too few crystals.

    The heat ``F_base - F_c`` leaves the rest of the cell with the melt that moves against the
    crystals, ``J = (F_base - F_c) / L(x)``. Seen from the front ``a = J + x rho V`` of melt
    arrives. The separation law allows ``J <= j(x)``, and ``rho V >= s a`` keeps the share ``s``
    of the crystals. The heat of the melt comes from ``budget`` and not from ``table``, so a
    wrong heat in the growth law fails here. Do not call it where a stop reduces the speed.

    Parameters
    ----------
    budget : MeltBudget
        Law of the melt with ``separation_heat = 'phase'``.
    table : LidSupply
        Retention and heat of the interval.
    x : float
        Melt fraction of the top cell [1].
    rho, dh : float
        Density [kg/m³] and excess enthalpy of the cell above the solidus [J/kg].
    q_b, F_c, F_base : float
        Conduction into the lid, conduction and convection below it, heat lost by the cell [W/m²].
    speed : float
        Speed of the front [m/s], positive for growth.

    Raises
    ------
    RuntimeError
        If ``J`` or the lost crystals exceed their limit by more than 1e-6 of the heat flux.
    """
    moving = float(budget.first[0] + x * (budget.last[0] - budget.first[0]))
    supplier = np.minimum(x, budget.peak)
    allowed = heat_flux_law(budget.law, budget.first, budget.last)(supplier[None]).item()
    # The width of the change to solid rock slows the front, and the cell loses this heat too.
    drive = q_b - F_c
    rounded = max(drive - allowed, 0.0) * (1.0 - dh / np.hypot(dh, WIDTH * table.heat))
    moved = F_base - F_c
    if moved > allowed + rounded + BUDGET_RTOL * drive:
        raise RuntimeError(
            f'the lid needs melt with {moved:.6g} W/m² at a melt fraction of {x:.4g}, but the '
            f'separation brings at most {allowed:.6g} W/m²'
        )
    arriving = moved / moving + x * rho * speed
    if rho * speed < table.retention * arriving * (1.0 - BUDGET_RTOL):
        raise RuntimeError(
            f'the lid keeps {rho * speed / arriving:.4g} of the crystals that freeze at its base, '
            f'less than lid_crystal_retention = {table.retention:.4g}'
        )


def growth_limited_with_melt(delta, h_top, melt, stop):
    """Return whether the upper stop acts while the top cell still has melt.

    The lid and cell thicknesses are in m. The melt fraction and the stop
    factor are dimensionless.
    """
    from aragog.surface_lid import LID_CAP_FRAC, LID_CAP_WIDTH

    return (delta > (LID_CAP_FRAC - LID_CAP_WIDTH) * h_top) & (melt > 0.0) & (stop < 1.0)
