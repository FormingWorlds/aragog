"""Buoyancy at fixed pressure in a mixture with additive specific volumes."""

from __future__ import annotations

import numpy as np


def local_buoyancy(
    alpha, temperature, rho, solid, liquid, delta_s, delta_t, *, xp, weight=1.0, pressure=None
):
    """Return expansivity [1/K] and heat capacity for flow [J/kg/K] before blending.

    Parameters
    ----------
    alpha, temperature
        Expansivity from the linear density contrast [1/K] and mixture temperature [K].
    rho, solid, liquid
        Mixture, solidus and liquidus densities [kg/m^3].
    delta_s, delta_t
        Entropy [J/kg/K] and temperature [K] intervals across the mush.
    weight
        Weight of the mixture in the phase blend, from 0 to 1.
    pressure
        Pressure [Pa] for the error message, if known.
    xp
        NumPy or JAX array namespace.

    Raises
    ------
    ValueError
        A mixture with nonzero weight violates the volume identity or requires a
        heat capacity below 100 J/kg/K in NumPy. JAX marks these cells as non-finite.

    Notes
    -----
    Specific volume and entropy are affine in melt mass fraction. At fixed pressure
    their slope gives alpha T / Cp = rho d(1/rho)/dS (Zhang & Rogers (2022), B21, B27).
    Scale the round-off bound by both volumes since their difference can vanish.
    At zero mixture weight only the single phase contributes.
    """
    alpha = alpha * (rho**2 / (solid * liquid))
    cp = delta_s / xp.maximum(delta_t, 1e-10) * temperature
    bounded = xp.maximum(cp, 100.0)
    product = alpha * temperature / bounded
    span = xp.where(delta_s > 0, delta_s, 1.0)
    derivative = rho * (1.0 / liquid - 1.0 / solid) / span
    tolerance = 64 * xp.finfo(product.dtype).eps * rho * (1.0 / liquid + 1.0 / solid) / span
    valid = (weight == 0) | (
        (delta_s > 0)
        & (delta_t >= 1e-10)
        & (cp >= 100.0)
        & xp.isfinite(cp)
        & xp.isfinite(product)
        & xp.isfinite(derivative)
        & (xp.abs(product - derivative) <= tolerance)
    )
    if xp is np:
        if not np.all(valid):
            i = np.flatnonzero(~valid)[0]
            p = None if pressure is None else np.broadcast_to(pressure, valid.shape).flat[i]
            raise ValueError(
                f'mush_buoyancy: invalid fractional volume derivative at node {i} '
                f'(P={p} Pa, alpha T/Cp={np.broadcast_to(product, valid.shape).flat[i]} kg K/J, '
                f'dS={np.broadcast_to(delta_s, valid.shape).flat[i]} J/kg/K)'
            )
        return alpha, bounded
    return xp.where(valid, alpha, xp.nan), xp.where(valid, bounded, xp.nan)
