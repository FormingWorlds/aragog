"""Crystallization-regime diagnostics of the core.

Where a core crystallizes is set by where the adiabat sits against the
melting curve: solid at the centre only (bottom-up, the Earth case), solid
against the CMB with liquid below (top-down), or one or more interior
solid shells (snow zones). Published evolution models hard-code one
scenario per body from the local slope comparison (the taxonomy of Breuer,
Rueckriemen & Spohn 2015); here the regime is read off the superheat
profile. The single-front budget assumes bottom-up growth. For retained
solid, extrema of the radial contact curve separate monotone intervals.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from aragog.core.alloy import AlloyLiquidus
from aragog.core.budget import OUTER_SUM_MAX, CoreEnergyBudget
from aragog.core.melting import IronMeltingCurve, QuadraticMeltingCurve

jax.config.update('jax_enable_x64', True)

# Regime codes: plain ints so the flag is trace-safe and storable in
# output tables. Names are for logs and docs.
REGIME_FULLY_LIQUID = 0
REGIME_BOTTOM_UP = 1
REGIME_TOP_DOWN = 2
REGIME_SNOW = 3
REGIME_FULLY_FROZEN = 4

REGIME_NAMES = {
    REGIME_FULLY_LIQUID: 'fully_liquid',
    REGIME_BOTTOM_UP: 'bottom_up',
    REGIME_TOP_DOWN: 'top_down',
    REGIME_SNOW: 'snow',
    REGIME_FULLY_FROZEN: 'fully_frozen',
}

_N_GRID = 512  # fixed sampling of the superheat profile; jit-safe
# Smallest outer-core mass fraction for which the fixed light-element fraction is kept: below
# it the gravitational term is more than 10 % low and the depressed melting point too high.
M_OC_FRACTION_MIN = 0.9
# Smallest outer-core density factor 1 - sum_i beta_i c_i of an alloy, the bound of the core
# alloy density law of Zalmoxis, which refuses a structure below it.
LIN_FACTOR_MIN = 0.8


def crystallization_regime(budget: CoreEnergyBudget, t_cmb):
    """Regime code (see ``REGIME_NAMES``) at ``t_cmb``.

    The superheat ``T_a - T_m`` is sampled on a fixed radial grid; its
    sign at the centre and the CMB plus the number of sign changes
    classify the state:

    * no solid anywhere: ``fully_liquid``
    * no liquid anywhere: ``fully_frozen``
    * one interface, solid centre: ``bottom_up``
    * one interface, solid top: ``top_down``
    * more than one interface: ``snow`` (at least one interior solid or
      liquid shell)

    The grid resolves shells wider than ``r_cmb / 511``; a thinner shell
    than that reads as its surrounding regime.

    With enrichment the superheat of the budget is a trial function of the
    boundary search (the liquidus at radius r is that of the outer core an
    inner core of radius r would leave), not the state of the liquid above
    the boundary. That liquid holds the composition the inner core has left
    (without an inner core, the bulk); where it sits below its liquidus the
    state is ``snow``. Below the boundary the trial function is read as
    above.
    """
    if budget.fronts is not None:
        f = budget.fronts
        if budget.fractionating:
            m = budget.profiles.enclosed_mass
            return jnp.select(
                [
                    t_cmb >= f.temp[-1],
                    ~budget._liquid_remains(t_cmb),
                    f.solid_mass(t_cmb)
                    > m(f.central_radius(t_cmb)) + 1e-10 * m(budget.profiles.r_cmb),
                ],
                [REGIME_FULLY_LIQUID, REGIME_FULLY_FROZEN, REGIME_SNOW],
                REGIME_BOTTOM_UP,
            )
        contact = f.contact[f.edges]
        # At a minimum both neighbouring pieces are solid. A maximum has no solid yet.
        minimum = contact < jnp.maximum(jnp.roll(contact, 1), jnp.roll(contact, -1))
        minimum = minimum.at[0].set(contact[0] < contact[1])
        minimum = minimum.at[-1].set(contact[-1] < contact[-2])
        return _classify((contact > t_cmb) | ((contact == t_cmb) & minimum), jnp.asarray(False))
    r = jnp.linspace(0.0, budget.profiles.r_cmb, _N_GRID)
    if budget.enriched:
        p = budget.profiles
        radius = budget.r_icb(t_cmb)
        liquid = budget.composition(p.enclosed_mass(radius))
        superheat = p.adiabat(r, t_cmb) - budget.melting_curve.t_melt(p.pressure(r), liquid)
        below = r <= radius
        solid = jnp.where(below, budget.superheat(r, t_cmb) < 0.0, superheat < 0.0)
        frozen_liquid = (radius > 0.0) & jnp.any(~below & (superheat < 0.0))
    else:
        solid = budget.superheat(r, t_cmb) < 0.0
        frozen_liquid = jnp.asarray(False)
    return _classify(solid, frozen_liquid)


def _classify(solid, frozen_liquid):
    """Classify a radial sequence by phase changes and central phase."""
    changes = jnp.sum(jnp.abs(jnp.diff(solid.astype(jnp.int32))))
    # jnp.select takes the first true condition, the order of the nested checks.
    return jnp.select(
        [
            ~jnp.any(solid),
            jnp.all(solid) & ~frozen_liquid,
            (changes > 1) | frozen_liquid,
            solid[0],
        ],
        [REGIME_FULLY_LIQUID, REGIME_FULLY_FROZEN, REGIME_SNOW, REGIME_BOTTOM_UP],
        REGIME_TOP_DOWN,
    )


def refuse_unmodelled_regime(budget: CoreEnergyBudget, t_cmb) -> None:
    """Refuse core states whose latent and gravitational heat the budget does not book.

    Retained solid permits all geometries at fixed composition.
    The single-front budget books them only for an inner core that grows from the centre and for its
    freeze-out, so every regime other than fully liquid and bottom-up is refused, and so is a
    fully frozen core whose CMB freezes before its centre. The light-element fraction of an iron
    curve is fixed, not enriched as the inner core grows, so with a gravitational term or a
    light-element depression an inner core holding more than ``1 - M_OC_FRACTION_MIN`` of the
    core mass is refused too. An alloy's outer core follows the enrichment law
    (:meth:`CoreEnergyBudget.composition`) and has no mass bound; the state of a call with the
    largest inner core is refused when the outer-core light elements sum to ``OUTER_SUM_MAX`` or
    more, or when the density factor ``1 - sum_i beta_i c_i`` falls below ``LIN_FACTOR_MIN``, or
    when its gravitational capacity there is negative or NaN. An enriched core at or below
    ``t_freeze`` is refused: its outer core can still hold liquid there, whose latent heat the
    budget does not book. A legacy-mode budget books no inner core, so it refuses no state.

    Parameters
    ----------
    budget : CoreEnergyBudget
        The core budget; its ``capacity_mode``, ``regime_batch``, ``t_onset`` and ``t_freeze``
        are used.
    t_cmb : float or array_like
        CMB temperatures [K] of the states to check.

    Raises
    ------
    ValueError
        At the first state in a refused regime, naming the regime and its temperature, or
        when the coldest state of the call leaves an outer-core mass fraction below the
        bound, naming that fraction and temperature, or an alloy outer core past its sum bound,
        naming the enriched elements, or past its density bound, naming each beta_i c_i, or one
        with a negative gravitational capacity, or an enriched core at or below its freeze-out
        temperature, for a tabulated profile at a temperature outside its tabulated isentropes,
        or for a melting curve of a class it does not know.
    """
    if budget.capacity_mode == 'legacy':  # no inner core, latent or gravitational heat
        return
    curve = budget.melting_curve
    alloy = isinstance(curve, AlloyLiquidus)
    if isinstance(curve, IronMeltingCurve):
        depressed = curve.light_element_fraction * curve.depression > 0.0
    elif alloy or isinstance(curve, QuadraticMeltingCurve):
        depressed = False  # an alloy enriches; a quadratic depression is folded into t_m0
    else:
        raise ValueError(f'core_module: unknown melting curve class {type(curve).__name__}')
    t_cmb = np.atleast_1d(np.asarray(t_cmb, dtype=float))
    if budget.fronts is not None:
        if not np.all(np.isfinite(t_cmb)):
            raise ValueError('retained freezing needs finite CMB temperatures')
        mass = float(budget.profiles.enclosed_mass(budget.profiles.r_cmb))
        frozen = _mass_fraction(budget, t_cmb, mass)
        if not np.all((frozen >= -1e-10) & (frozen <= 1 + 1e-10)):
            raise ValueError('retained solid mass outside the core mass bounds')
        if alloy and not budget.fractionating:
            _refuse_outer_core_composition(budget, float(t_cmb.min()), 0.0)
        return
    if budget.tabulated:
        budget.profiles.check_t_cmb(t_cmb)
    # Pad to a power of two (at least 8) so the batch compiles once per length bucket.
    size = max(8, 1 << (t_cmb.size - 1).bit_length())
    codes = np.asarray(budget.regime_batch(np.resize(t_cmb, size)))[: t_cmb.size]
    frozen_ok = budget.t_freeze <= budget.t_onset
    bad = (codes > REGIME_BOTTOM_UP) & ((codes != REGIME_FULLY_FROZEN) | (not frozen_ok))
    if bad.any():
        i = int(np.argmax(bad))
        raise ValueError(
            f'core_module: the core crystallizes {regime_name(codes[i])} at T_core = '
            f'{t_cmb[i]:.1f} K; only bottom-up growth is modelled, and the budget books no '
            'latent or gravitational heat in this regime'
        )
    if budget.alpha_c * budget.c_light > 0.0 or depressed:
        p, coldest = budget.profiles, float(np.min(t_cmb))  # the inner core is largest there
        inner = float(p.enclosed_mass(budget.r_icb(coldest)))
        outer = 1.0 - inner / float(p.enclosed_mass(p.r_cmb))
        if outer < M_OC_FRACTION_MIN:
            raise ValueError(
                f'core_module: the outer core holds {outer:.3f} of the core mass at T_core = '
                f'{coldest:.1f} K, below {M_OC_FRACTION_MIN}; the light-element fraction is '
                'fixed, not enriched as the inner core grows'
            )
    if alloy:  # the row with the largest inner core holds the most enriched outer core
        radii = np.asarray(budget.r_icb_batch(np.resize(t_cmb, size)))[: t_cmb.size]
        i = int(np.argmax(radii))
        _refuse_outer_core_composition(budget, float(t_cmb[i]), float(radii[i]))
        coldest = float(np.min(t_cmb))
        if budget.enriched and coldest <= budget.t_freeze:  # liquid left above the floor
            raise ValueError(
                f'core_module: the enriched core reaches its freeze-out temperature '
                f'{budget.t_freeze:.1f} K at T_core = {coldest:.1f} K with liquid left; the '
                'budget books no latent heat for that liquid'
            )


@jax.jit
def _mass_fraction(budget, t, mass):
    """Return solid fractions for the accepted temperatures [K]."""
    return jax.vmap(budget.solid_mass)(t) / mass


def _refuse_outer_core_composition(budget: CoreEnergyBudget, t_cmb: float, radius: float):
    """Refuse the alloy outer core at ``t_cmb`` (boundary ``radius``) past its sum or density
    bound, or with a negative gravitational capacity (see :func:`refuse_unmodelled_regime`)."""
    p, beta = budget.profiles, budget.expansivity
    outer = 1.0 - float(p.enclosed_mass(radius)) / float(p.enclosed_mass(p.r_cmb))
    bulk = budget.melting_curve.composition
    law = budget.outer_composition(outer) if outer > 0.0 else dict.fromkeys(bulk, np.inf)
    c = {el: float(law[el]) if el in budget.enriched else bulk[el] for el in bulk}
    total = sum(c.values())
    if budget.enriched and (outer < budget.outer_floor or total >= OUTER_SUM_MAX):
        raise ValueError(
            f'core_module: the outer-core light-element mass fractions sum to {total:.3f} at '
            f'T_core = {t_cmb:.1f} K (outer core {outer:.3f} of the core mass), at or above '
            f'{OUTER_SUM_MAX}; enriched elements: {list(budget.enriched)}'
        )
    terms = {el: float(f'{beta[el] * c[el]:.3g}') for el in c if beta[el] * c[el] > 0.0}
    lin = 1.0 - sum(beta[el] * c[el] for el in c)
    if lin < LIN_FACTOR_MIN:
        raise ValueError(
            f'core_module: the outer-core density factor 1 - sum beta_i c_i is {lin:.3f} at '
            f'T_core = {t_cmb:.1f} K, below {LIN_FACTOR_MIN}, the bound of the core alloy '
            f'density law; beta_i c_i: {terms}'
        )
    capacity = float(np.asarray(budget.gravitational_batch(np.full(8, t_cmb)))[0])
    if not capacity >= 0.0:  # also refuses a NaN
        raise ValueError(
            f'core_module: negative gravitational capacity at T_core = {t_cmb:.1f} K'
        )


def regime_name(code) -> str:
    """Human-readable name for a regime code (eager helper for logs)."""
    return REGIME_NAMES[int(code)]
