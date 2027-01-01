"""Buoyancy at fixed pressure in a mixture with additive specific volumes."""

from __future__ import annotations

import numpy as np

MIN_MUSH_DS = 1e-10  # J/kg/K
MIN_MUSH_DT = 1e-10  # K
MIN_MUSH_CP = 100.0  # J/kg/K
MIN_MUSH_DENSITY = 1.0  # kg/m^3


def check_mush_table(eos, pressure, nodes):
    """Check the local law over the full melt interval at each mesh pressure.

    Parameters
    ----------
    eos : EntropyEOS
        Phase boundaries and end member tables.
    pressure : ndarray
        Node pressures [Pa] in mesh order.
    nodes : str
        Name of the grid, basic or staggered.

    Raises
    ------
    ValueError
        A phase interval, density or heat capacity is non-finite or below its limit.

    Notes
    -----
    At fixed pressure the specific volume and temperature are linear in melt
    fraction. The end member densities bound the mixture density. For positive
    intervals, the minimum of T dS/dT occurs at the solidus.
    """
    if eos is None:
        raise ValueError('mush_buoyancy=local requires entropy tables')
    pressure = np.asarray(pressure).ravel()
    lookup = eos._lookup_at_phase_boundary
    ts = lookup('temperature', pressure, 'solid')
    tl = lookup('temperature', pressure, 'melt')
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ds = eos.liquidus_entropy(pressure) - eos.solidus_entropy(pressure)
        dt = tl - ts
        slope = ds / dt
        cp_s, cp_l = slope * ts, slope * tl
    for name, values, units, limit in (
        ('dS', ds, 'J/kg/K', MIN_MUSH_DS),
        ('dT', dt, 'K', MIN_MUSH_DT),
        ('solid density', lookup('density', pressure, 'solid'), 'kg/m^3', MIN_MUSH_DENSITY),
        ('melt density', lookup('density', pressure, 'melt'), 'kg/m^3', MIN_MUSH_DENSITY),
        ('solidus flow Cp', cp_s, 'J/kg/K', MIN_MUSH_CP),
        ('liquidus flow Cp', cp_l, 'J/kg/K', MIN_MUSH_CP),
    ):
        bad = np.flatnonzero(~np.isfinite(values) | (values < limit))
        if bad.size:
            i = bad[0]
            raise ValueError(
                f'mush_buoyancy=local: {nodes} node {i} at P={pressure[i]} Pa has '
                f'{name}={values[i]} {units}, expected a finite value >= {limit} {units}'
            )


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
        NumPy rejects a non-finite or inconsistent volume derivative wherever the
        mixture contributes. The minimum intervals are 1e-10 J/kg/K and 1e-10 K.
        Densities must reach 1 kg/m^3 and the heat capacity for flow 100 J/kg/K.
        JAX returns NaN at a node that fails any of these checks.

    Notes
    -----
    Specific volume and entropy are affine in melt mass fraction. At fixed pressure
    their slope gives alpha T / Cp = rho d(1/rho)/dS (Zhang & Rogers (2022), B21, B27).
    Scale the round-off bound by both volumes since their difference can vanish.
    At zero mixture weight the blend ignores the mixture. Return zero expansivity
    and the minimum heat capacity there so neither product contains zero times infinity.
    """
    densities_ok = (
        (rho >= MIN_MUSH_DENSITY)
        & (solid >= MIN_MUSH_DENSITY)
        & (liquid >= MIN_MUSH_DENSITY)
        & xp.isfinite(rho)
        & xp.isfinite(solid)
        & xp.isfinite(liquid)
    )
    # Both phase terms are evaluated even at zero weight. Test the results before blending.
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        rho_safe = xp.where(densities_ok, rho, 1.0)
        solid_safe = xp.where(densities_ok, solid, 1.0)
        liquid_safe = xp.where(densities_ok, liquid, 1.0)
        alpha = alpha * (rho_safe**2 / (solid_safe * liquid_safe))
        cp_mush = delta_s / xp.maximum(delta_t, MIN_MUSH_DT) * temperature
        cp_floored = xp.maximum(cp_mush, MIN_MUSH_CP)
        product = alpha * temperature / cp_floored
        span = xp.maximum(delta_s, MIN_MUSH_DS)
        derivative = rho_safe * (1.0 / liquid_safe - 1.0 / solid_safe) / span
        scale = rho_safe * (1.0 / liquid_safe + 1.0 / solid_safe) / span
        valid = (weight == 0) | (
            densities_ok
            & (delta_s >= MIN_MUSH_DS)
            & (delta_t >= MIN_MUSH_DT)
            & xp.isfinite(delta_t)
            & (cp_mush >= MIN_MUSH_CP)
            & xp.isfinite(cp_mush)
            & xp.isfinite(product)
            & xp.isfinite(derivative)
            & (xp.abs(product - derivative) <= 64 * xp.finfo(product.dtype).eps * scale)
        )
    if xp is np and not np.all(valid):
        mask, *fields = np.broadcast_arrays(
            valid, pressure, delta_s, delta_t, cp_mush, rho, solid, liquid, weight, product
        )
        i = np.flatnonzero(~mask)[0]
        p, ds, dt, cp, density, rs, rl, w, a = (v.flat[i] for v in fields)
        reason = 'inconsistent or non-finite terms'
        if not (
            np.isfinite(ds) and np.isfinite(dt) and ds >= MIN_MUSH_DS and dt >= MIN_MUSH_DT
        ):
            reason = 'invalid melting interval'
        elif not np.broadcast_to(densities_ok, mask.shape).flat[i]:
            reason = 'invalid phase or mixture density'
        elif cp < MIN_MUSH_CP:
            reason = f'heat capacity below {MIN_MUSH_CP} J/kg/K'
        raise ValueError(
            f'mush_buoyancy=local: invalid fractional volume derivative at node {i} ({reason}, '
            f'P={p} Pa, dS={ds} J/kg/K, dT={dt} K, Cp={cp} J/kg/K, '
            f'mixture/solid/melt densities={density}/{rs}/{rl} kg/m^3, '
            f'weight={w}, alpha T/Cp={a} kg K/J)'
        )
    alpha = xp.where(weight == 0, 0.0, alpha)
    cp_floored = xp.where(weight == 0, MIN_MUSH_CP, cp_floored)
    if xp is np:
        return alpha, cp_floored
    return xp.where(valid, alpha, xp.nan), xp.where(valid, cp_floored, xp.nan)
