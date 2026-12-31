"""Buoyancy at fixed pressure in a mixture with additive specific volumes."""

from __future__ import annotations

import numpy as np


def local_buoyancy(alpha, temperature, rho, solid, liquid, delta_s, delta_t, *, xp):
    """Return expansivity [1/K] and heat capacity for flow [J/kg/K] before blending.

    Parameters
    ----------
    alpha, temperature
        Expansivity from the linear density contrast [1/K] and mixture temperature [K].
    rho, solid, liquid
        Mixture, solidus and liquidus densities [kg/m^3].
    delta_s, delta_t
        Entropy [J/kg/K] and temperature [K] intervals across the mush.
    xp
        NumPy or JAX array namespace.

    Notes
    -----
    Specific volume and entropy are affine in melt mass fraction. At fixed pressure
    their slope gives alpha T / Cp = rho d(1/rho)/dS (Zhang & Rogers 2022, B21, B27).
    Scale the round-off bound by both volumes since their difference can vanish.
    NumPy raises on a broken identity. JAX marks only the affected cells as non-finite.
    """
    alpha = alpha * (rho**2 / (solid * liquid))
    cp = xp.maximum(delta_s / delta_t * temperature, 100.0)
    product = alpha * temperature / cp
    derivative = rho * (1.0 / liquid - 1.0 / solid) / delta_s
    tolerance = 64 * xp.finfo(product.dtype).eps * rho * (1.0 / liquid + 1.0 / solid) / delta_s
    valid = xp.isfinite(product) & (
        (liquid >= solid) | (xp.abs(product - derivative) <= tolerance)
    )
    if xp is np:
        if not np.all(valid):
            raise ValueError(
                'mush_buoyancy: invalid fractional volume derivative at fixed pressure'
            )
        return alpha, cp
    return xp.where(valid, alpha, xp.nan), xp.where(valid, cp, xp.nan)
