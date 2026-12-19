"""Solute transfer between retained crystals and a common liquid reservoir."""

from __future__ import annotations

import numpy as np


def advance(mass, solid, frozen, growth, bulk, partition, beta, psi):
    """Distribute the Rayleigh loss between fronts in proportion to their growth.

    Parameters
    ----------
    mass, solid, growth : ndarray
        Shell masses, initial solid masses and new solid masses [kg].
    frozen : ndarray
        Frozen solute mass [kg] by element and shell before the increment.
    bulk, partition, beta : ndarray
        Initial mass fractions, partition ratios and compositional expansivities
        per unit mass fraction, one value per element.
    psi : ndarray
        Gravitational potential [J/kg] in each shell.

    Returns
    -------
    ndarray, float
        Frozen inventory [kg] and gravitational heat released [J].
    """
    total = mass.sum()
    liquid = mass - solid
    if not (total > 0 and np.all((solid >= 0) & (growth >= 0) & (growth <= liquid))):
        raise ValueError('invalid phase masses in inventory')
    before = liquid.sum()
    added = growth.sum()
    if not before > added:
        raise ValueError('isolate the last liquid before complete freezing')
    f = before / total
    c = bulk * f ** (partition - 1)
    loss = -before * c * np.expm1(partition * np.log1p(-added / before))
    updated = frozen + np.outer(loss, growth / added) if added else frozen.copy()
    after = liquid - growth
    enriched = bulk * (after.sum() / total) ** (partition - 1)
    old = frozen + np.outer(c, liquid)
    new = updated + np.outer(enriched, after)
    for inventory in (old, new):
        if not (
            np.all(inventory >= 0)
            and np.all(inventory.sum(axis=0) <= mass + 1e-10 * total)
            and np.all(np.abs(inventory.sum(axis=1) - total * bulk) <= 1e-10 * total)
        ):
            raise ValueError('element inventory does not close')
    return updated, float(beta @ (new - old) @ (psi - psi[-1]))


def contact_fraction(bulk, partition, weights):
    """Liquid fraction at the first composition limit, or zero if none.

    Parameters
    ----------
    bulk, partition : array_like
        Mass fraction and partition ratio of each element.
    weights : array_like
        Inverse limiting mass fractions by element, optionally by shell.
        H and N have unit weight in the eutectic condition after dilution.
    """
    c, d, w = map(lambda x: np.asarray(x, dtype=float), (bulk, partition, weights))
    if not (
        np.all(np.isfinite(c))
        and np.all(c >= 0)
        and np.all((d >= 0) & (d <= 1))
        and np.all(np.isfinite(w) & (w >= 0))
    ):
        raise ValueError('invalid composition limit or partition ratio')
    lo, hi = np.full(w.shape[1:], np.log(np.finfo(float).tiny)), np.zeros(w.shape[1:])
    for _ in range(64):
        mid = (lo + hi) / 2
        value = sum(
            weight * x * np.exp((ratio - 1) * mid)
            for x, ratio, weight in zip(c, d, w, strict=True)
        )
        lo, hi = np.where(value >= 1, mid, lo), np.where(value >= 1, hi, mid)
    return np.where(lo == np.log(np.finfo(float).tiny), 0.0, np.exp(hi))
