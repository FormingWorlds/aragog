"""Convection and melt supply at the base of a solid lid.

Heat flux is positive upwards and the front speed is positive into the mantle.
Both array libraries interpolate the same tables at the pressure of the top cell.
"""

from __future__ import annotations

from copy import copy
from typing import NamedTuple

import numpy as np

from aragog.separation import check_single_peak, face_flux, peak_melt_fraction

WIDTH = 0.002
VISCOUS_COEFFICIENT = 0.47  # Davaille and Jaupart (1993), equation 21b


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
    """

    entropy: np.ndarray
    slope: np.ndarray
    melt_flux: np.ndarray
    heat: float
    conduction: float
    retention: float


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
    law = solver.state.separation_law(lid=True)
    check_single_peak(law, np.array([pressure]), np.array([heat]))
    peak = peak_melt_fraction(law, 1)
    melt_flux = heat * face_flux(law, fraction, np.zeros_like(fraction), peak)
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
    return LidSupply(entropy, slope, melt_flux, heat, conduction, retention)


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
    """Return conduction plus convection and the melt supply [W/m²].

    Interpolate at the cell entropy [J/kg/K]. The smaller of the flux from
    the full temperature drop and the viscous flux limits convection.
    The material properties have the units of :func:`viscous_base_flux`.
    """
    slope = xp.interp(entropy, table.entropy, table.slope)
    limit = viscous_base_flux(slope, k, rho, cp, alpha, g, eta, xp)
    melt = xp.interp(entropy, table.entropy, table.melt_flux)
    return table.conduction + xp.minimum(full, limit), (melt, table.heat, table.retention)


def lid_growth_rate(
    q_b, F_c, melt, rho, dh, heat, dh_melt, retention, *, front=1.0, stop=1.0, xp=np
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
    front, stop : float
        Weights of the remaining melt and the thickness limit [1].
    xp : module
        NumPy or JAX array functions.
    """
    drive = q_b - F_c
    width = xp.hypot(dh, WIDTH * heat)
    growth = xp.maximum((drive - melt) / width, retention * drive / xp.maximum(heat, dh))
    retreat = drive / xp.maximum(dh, dh_melt)
    speed = front * stop * xp.where(drive > 0.0, growth, retreat) / rho
    # Melt can supply all the heat even without a thickness limit.
    active_stop = xp.where((drive > 0) & (growth == 0), 1.0, stop)
    return speed, q_b - rho * speed * dh, active_stop


def growth_limited_with_melt(delta, h_top, melt, stop, drive):
    """Return whether the upper stop acts while the top cell still has melt.

    The lid and cell thicknesses are in m. The melt indicator is the
    entropy above the solidus [J/kg/K]. The stop factor is dimensionless.
    The drive is the basal flux minus the conductive and convective
    supply [W/m²] before either stop acts.
    """
    from aragog.surface_lid import LID_CAP_FRAC, LID_CAP_WIDTH

    return (
        (drive > 0.0)
        & (delta > (LID_CAP_FRAC - LID_CAP_WIDTH) * h_top)
        & (melt > 0.0)
        & (stop < 1.0)
    )
