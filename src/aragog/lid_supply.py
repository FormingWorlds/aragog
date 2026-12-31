"""Convection and melt supply at the base of a solid lid.

Heat flux is positive upwards and the front speed is positive into the mantle.
Both array libraries interpolate the same tables at the pressure of the top cell.
"""

from __future__ import annotations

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
BUDGET_RTOL = 1.0e-6  # accepted error of check_melt_budget over the heat of freezing [1]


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
    counterflow : ndarray or None
        Heat of :func:`counterflow_heat` [J/kg]. None with ``separation_heat = 'interval'``.
    """

    entropy: np.ndarray
    slope: np.ndarray
    melt_flux: np.ndarray
    heat: float
    conduction: float
    retention: float
    counterflow: np.ndarray | None


class MeltBudget(NamedTuple):
    """Melt that can rise to a growing lid and its heat, for :func:`check_melt_budget`.

    Attributes
    ----------
    entropy : ndarray
        Specific entropy of the top cell [J/kg/K].
    fraction : ndarray
        Melt fraction at ``entropy`` [1].
    supply : ndarray
        Largest heat flux of the melt that moves against the crystals to the lid base [W/m²].
    first, last : float
        Heat of the moving melt at the solidus and at the liquidus [J/kg].
    heat : float
        Heat from solidus to liquidus [J/kg].
    retention : float
        Fraction of the crystals that remain on the lid [0, 1].
    """

    entropy: np.ndarray
    fraction: np.ndarray
    supply: np.ndarray
    first: float
    last: float
    heat: float
    retention: float


def melt_budget(eos, pressure, mass_law, entropy, fraction, heat, retention):
    """Return the :class:`MeltBudget` of a lid at the pressure [Pa] of its base.

    It takes the heat of the moving melt from ``eos`` itself. A :class:`LidSupply` that was built
    with a larger heat then fails in :func:`check_melt_budget`. ``mass_law`` is that of
    :meth:`aragog.solver.entropy_state.EntropyState.separation_law` [kg/m²/s].
    """
    first, last = heat_of_moving_melt(eos, pressure, 'phase')
    heat_law = heat_flux_law(mass_law, first, last)
    peak = peak_melt_fraction(heat_law, 1)
    supply = face_flux(heat_law, fraction, np.zeros_like(fraction), peak)
    return MeltBudget(entropy, fraction, supply, first.item(), last.item(), heat, retention)


def counterflow_heat(fraction, first, last, retention):
    """Return the heat that moves against the crystals for 1 kg of melt that arrives [J/kg].

    Of 1 kg of melt that freezes on the lid, the share ``retention`` of the crystals stays. The
    lid takes ``retention`` kg of the cell, and that mass brings ``retention * fraction`` kg of
    the melt. The rest, ``1 - retention * fraction`` kg, moves against the crystals and carries
    the heat ``L(x)`` of :func:`aragog.separation.heat_of_moving_melt` out of the cell.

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


def smoothed_heat_jump(dh, heat, xp=np):
    """Return the heat jump of the front [J/kg], which stays above zero as the last melt freezes.

    ``dh`` and ``heat`` are the heats from the solidus to the cell and to the liquidus [J/kg].
    """
    return xp.hypot(dh, WIDTH * heat)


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
    table : LidSupply
        Properties shared by the heat balance and the Jacobian.
    budget : MeltBudget or None
        Melt that can rise, for :func:`check_melt_budget`. None with ``separation_heat = 'interval'``.

    Raises
    ------
    ValueError
        If the heat of the moving melt is not positive, the heat flux has a second peak or a
        value of the table is not valid.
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
    lid_base = np.array([pressure])
    first, last = heat_of_moving_melt(eos, lid_base, solver.state._separation_heat)
    check_moving_melt_heat(lid_base, first, last)
    mass_law = solver.state.separation_law(lid=True)
    heat_law = heat_flux_law(mass_law, first, last)
    check_single_peak(heat_law, lid_base)
    peak = peak_melt_fraction(heat_law, 1)
    melt_flux = face_flux(heat_law, fraction, np.zeros_like(fraction), peak)
    counterflow = budget = None
    if solver.state._separation_heat == 'phase':
        counterflow = counterflow_heat(fraction, first, last, retention)
        budget = melt_budget(eos, lid_base, mass_law, entropy, fraction, heat, retention)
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
    table = LidSupply(entropy, slope, melt_flux, heat, conduction, retention, counterflow)
    return table, budget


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
    The melt supply is the tuple ``(melt, heat, retention, counterflow)``.
    """
    slope = xp.interp(entropy, table.entropy, table.slope)
    limit = viscous_base_flux(slope, k, rho, cp, alpha, g, eta, xp)
    melt = xp.interp(entropy, table.entropy, table.melt_flux)
    counterflow = table.counterflow
    if counterflow is not None:
        counterflow = xp.interp(entropy, table.entropy, counterflow)
    supply = melt, table.heat, table.retention, counterflow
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
    counterflow=None,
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
    counterflow : float or None
        Heat of :func:`counterflow_heat` [J/kg]. 1 kg of arriving melt then gives
        ``retention * dh + counterflow``. With None it gives the heat of the whole melting
        interval, or ``dh`` above the liquidus.
    front, stop : float
        Weights of the remaining melt and the thickness limit [1].
    xp : module
        NumPy or JAX array functions.
    """
    drive = q_b - F_c
    if counterflow is None:
        arriving_heat = xp.maximum(heat, dh)
    else:
        arriving_heat = retention * dh + counterflow
    growth = xp.maximum(
        (drive - melt) / smoothed_heat_jump(dh, heat, xp), retention * drive / arriving_heat
    )
    retreat = drive / xp.maximum(dh, dh_melt)
    speed = front * stop * xp.where(drive > 0.0, growth, retreat) / rho
    # Melt can supply all the heat even without a thickness limit.
    active_stop = xp.where((drive > 0) & (growth == 0), 1.0, stop)
    return speed, q_b - rho * speed * dh, active_stop


def check_melt_budget(budget, entropy, *, rho, dh, q_b, F_c, F_base, speed):
    """Raise when a growing lid needs more melt than can rise or keeps too few crystals.

    The heat ``F_base - F_c`` leaves the rest of the cell with melt that moves against the
    crystals at the rate ``J = (F_base - F_c) / L(x)``. The heat flux may not exceed the largest
    one of the separation law at a melt fraction up to ``x``, plus what
    :func:`smoothed_heat_jump` adds close to the solidus. Seen from the front
    ``a = J + x rho V`` of melt arrives, and ``rho V >= s a`` keeps the share ``s`` of the
    crystals.

    The heat of the melt comes from ``budget``, so a table or a growth law fails here when it takes
    more heat than :func:`aragog.separation.heat_of_moving_melt` gives, as that of the whole
    melting interval. A smaller heat gives a front that is too fast, which breaks neither limit and
    passes. An error in that function or in the separation law passes too. Do not call the check
    where a stop reduces the speed.

    Parameters
    ----------
    budget : MeltBudget
        Melt that can rise and its heat, with ``separation_heat = 'phase'``.
    entropy : float
        Specific entropy of the top cell [J/kg/K].
    rho, dh : float
        Density [kg/m³] and excess enthalpy of the cell above the solidus [J/kg].
    q_b, F_c, F_base : float
        Conduction into the lid, conduction and convection below it, heat lost by the cell [W/m²].
    speed : float
        Speed of the front [m/s], positive for growth.

    Raises
    ------
    RuntimeError
        If the melt or the crystals miss their limit by more than ``BUDGET_RTOL`` of the heat
        ``q_b - F_c`` and the rounding error of the fluxes. For the crystals this is a part of the
        melt that arrives, so the limit holds for a small ``lid_crystal_retention`` too, down to
        about 1e-300.
    """
    x = np.interp(entropy, budget.entropy, budget.fraction)
    # The growth law interpolates its table at the same nodes.
    supply = np.interp(entropy, budget.entropy, budget.supply)
    drive = q_b - F_c
    limit = supply + max(drive - supply, 0.0) * (1.0 - dh / smoothed_heat_jump(dh, budget.heat))
    allowance = BUDGET_RTOL * drive + 8.0 * np.finfo(float).eps * (abs(q_b) + abs(F_c))
    carried = F_base - F_c
    if carried > limit + allowance:
        raise RuntimeError(
            f'the lid needs melt that carries {carried:.9g} W/m² at a melt fraction of {x:.4g}, '
            f'but the separation brings at most {limit:.9g} W/m²'
        )
    moving_heat = budget.first + x * (budget.last - budget.first)
    growth, arriving = rho * speed, carried / moving_heat + x * rho * speed
    required = budget.retention * (arriving - allowance / moving_heat)
    if growth < required - np.finfo(float).tiny:
        raise RuntimeError(
            f'the lid keeps the share {growth / arriving:.9g} of the crystals that freeze at its '
            f'base, less than lid_crystal_retention = {budget.retention:.9g}'
        )


def growth_limited_with_melt(delta, h_top, melt, stop):
    """Return whether the upper stop acts while the top cell still has melt.

    The lid and cell thicknesses are in m. The melt fraction and the stop
    factor are dimensionless.
    """
    from aragog.surface_lid import LID_CAP_FRAC, LID_CAP_WIDTH

    return (delta > (LID_CAP_FRAC - LID_CAP_WIDTH) * h_top) & (melt > 0.0) & (stop < 1.0)
