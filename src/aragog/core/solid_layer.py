"""Thermal boundary layer in the solid iron below the core-mantle boundary.

Liquid iron brings heat to the core-mantle boundary (CMB) without a contrast of its own, so the
mantle layer sees the core temperature. Solid iron moves by slow creep: a cold layer forms at
the top of the core, and the heat must pass it before it reaches the mantle layer. The 2 layers
carry the same heat, which fixes the temperature ``T_s`` of the iron surface,

    q_iron(T_core - T_s) = w^p q_mantle(T_s),

with ``w`` from 0 (liquid left) to 1 (frozen) over ``RAMP_WIDTH`` above the melting point. The
heat into the mantle is ``q_mantle(T_s)`` at each ``w``: the factor makes the iron look thinner.

The layer of thickness ``d`` and contrast ``x`` stands at the limit of convection,
``a x d^3 / (kappa eta) = Ra_c`` with ``a = alpha rho g``. Its stress is ``s = a x d`` and its
viscosity ``eta = s / rate`` for the creep law ``rate = B s^n``, with the stress and the rate of a
laboratory test in compression, so

    q_iron = k x / d = c x^p,   p = (2 n + 2) / (n + 2),
    c = k (B / (Ra_c kappa))^(1 / (n + 2)) a^(n / (n + 2)).

``Ra_c = 20`` gives the mean temperature of an internally heated sphere of constant viscosity
(Deguen et al. (2013)[^cite-deguen2013], Fig. 11a). Two laws set ``B`` and ``n``:

- ``'nishihara2023'``: dislocation creep of hexagonal close-packed iron, Nishihara et al.
  (2023)[^cite-nishihara2023], Eq. 5 and Table 2: ``n = 4`` and
  ``B = A exp(-15.8 T_melt / T)`` with ``log10 A = 12.50`` (1/s, GPa), at the mean temperature of
  the layer. At a large contrast its cold part is too stiff to move. The flux then keeps its
  largest value, reached where ``15.8 T_melt x / T^2 = 4 (n + 1)`` (the idea of Solomatov
  (1995)[^cite-solomatov1995], Eqs. 48 to 50).
- ``'constant'``: ``n = 1`` and ``B = 1 / viscosity``.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aragog.core._pytree import register_pytree
from aragog.core.profiles_tabulated import is_positive_number

jax.config.update('jax_enable_x64', True)

SOLID_CREEP_LAWS = ('none', 'nishihara2023', 'constant')
RA_CRIT_SOLID = 20.0  # critical Rayleigh number of the layer [-]
RAMP_WIDTH = 0.01  # [K] above the melting point over which the resistance of the layer grows
# Nishihara et al. (2023), Table 2 and Eq. 5: n, A [1/s/Pa^n] and H* / (R T_melt)
CREEP_EXPONENT = 4.0
CREEP_PREFACTOR = 10.0 ** (12.50 - 9.0 * CREEP_EXPONENT)
CREEP_ENTHALPY = 15.8
_BISECTIONS = 45  # the bracket of the contrast ends at 3e-14 of its start [-]
_ROOT_TOL = 1e-8  # allowed relative miss of the balance
_ROOT_SPACING = 1e-14  # the same as a part of T_core, for a contrast of a few float spacings
_JUMP = 1e-4  # relative change of the mantle flux at the root that counts as a jump


def check_solid_creep(law, viscosity) -> None:
    """Refuse a law or a viscosity [Pa s] that the solid iron layer cannot use.

    Raises
    ------
    ValueError
        For a ``law`` outside ``SOLID_CREEP_LAWS``, a ``viscosity`` without ``'constant'``, and
        ``'constant'`` with a viscosity that is missing, a boolean, not a real number, not
        finite or not above 0.
    """
    if not isinstance(law, str) or law not in SOLID_CREEP_LAWS:
        raise ValueError(f'solid_creep must be one of {SOLID_CREEP_LAWS}, got {law!r}')
    if law != 'constant':
        if viscosity is not None:
            raise ValueError(
                f"solid_viscosity acts only with solid_creep = 'constant', not {law!r}"
            )
        return
    if not is_positive_number(viscosity):
        raise ValueError(
            "solid_creep = 'constant' needs a positive, finite solid_viscosity [Pa s], got "
            f'{viscosity!r}'
        )


def creep_rate(stress, temperature, t_melt, xp=jnp):
    """Strain rate [1/s] of solid iron in compression at ``stress`` [Pa] and ``temperature`` [K]
    with the melting point ``t_melt`` [K] at its pressure: Nishihara et al. (2023), Eq. 5."""
    return (
        CREEP_PREFACTOR
        * stress**CREEP_EXPONENT
        * xp.exp(-CREEP_ENTHALPY * t_melt / temperature)
    )


def layer_coefficient(
    exponent, rate_factor, *, buoyancy, diffusivity, conductivity, ra_crit=RA_CRIT_SOLID
):
    """Coefficient ``c`` [W/m^2/K^p] of the flux ``c x^p`` of a layer at marginal stability.

    Parameters
    ----------
    exponent : float
        Stress exponent ``n`` of the creep law ``rate = rate_factor * stress^n``.
    rate_factor : float
        Prefactor of that law [1/s/Pa^n].
    buoyancy : float
        ``alpha rho g`` [Pa/m/K].
    diffusivity : float
        Thermal diffusivity [m^2/s].
    conductivity : float
        Thermal conductivity [W/m/K].
    ra_crit : float
        Critical Rayleigh number of the layer.
    """
    m = exponent + 2.0
    return (
        conductivity
        * (rate_factor / (ra_crit * diffusivity)) ** (1.0 / m)
        * buoyancy ** (exponent / m)
    )


class LayerProperties(NamedTuple):
    """Properties of the iron at the CMB."""

    buoyancy: float  # alpha rho g [Pa/m/K]
    diffusivity: float  # [m^2/s]
    t_melt: float  # melting point [K]


@register_pytree
class SolidIronLayer:
    """The boundary layer at the top of a solid iron core.

    Parameters
    ----------
    law : str
        ``'nishihara2023'`` or ``'constant'``.
    conductivity : float
        Thermal conductivity of the iron [W/m/K], positive and finite.
    viscosity : float, optional
        Viscosity of the iron [Pa s] of the law ``'constant'``.

    Raises
    ------
    ValueError
        On a law, viscosity or conductivity outside these ranges.
    """

    def __init__(self, law: str, conductivity, viscosity=None) -> None:
        check_solid_creep(law, viscosity)
        if law == 'none':
            raise ValueError("solid_creep = 'none' has no solid iron layer")
        if not is_positive_number(conductivity):
            raise ValueError(
                f'the solid iron layer needs a positive, finite k_core, got {conductivity!r}'
            )
        self.law = law
        self.conductivity = float(conductivity)
        self.viscosity = None if viscosity is None else float(viscosity)

    @property
    def exponent(self) -> float:
        """Stress exponent ``n`` of the creep law."""
        return 1.0 if self.law == 'constant' else CREEP_EXPONENT

    @property
    def power(self) -> float:
        """Exponent ``p`` of the contrast in the flux."""
        return (2.0 * self.exponent + 2.0) / (self.exponent + 2.0)

    def properties(self, budget) -> LayerProperties:
        """Properties of the iron at the CMB of the core ``budget``; the expansivity is that of
        its adiabat, ``alpha = -(dT/dr) c_p / (g T)``."""
        p = budget.profiles
        heat = p.density(p.r_cmb) * p.c_p
        return LayerProperties(
            -p.adiabat_gradient(p.r_cmb, 1.0) * heat,
            self.conductivity / heat,
            budget.melting_curve.t_melt(p.p_cmb),
        )

    def weight(self, t_core, t_melt, xp=jnp):
        """Weight of the layer: 0 from ``RAMP_WIDTH`` above ``t_melt`` [K] on, 1 below it."""
        y = xp.clip((t_melt + RAMP_WIDTH - t_core) / RAMP_WIDTH, 0.0, 1.0)
        return y * y * (3.0 - 2.0 * y)

    def _coefficient(self, contrast, t_core, p, xp):
        """``c`` [W/m^2/K^p] of the flux ``c x^p`` at the contrast ``x`` [K]."""
        iron = dict(
            buoyancy=p.buoyancy, diffusivity=p.diffusivity, conductivity=self.conductivity
        )
        if self.law == 'constant':
            return layer_coefficient(1.0, 1.0 / self.viscosity, **iron)
        # contrast of the largest flux: 15.8 T_melt x = 4 (n + 1) (T_core - x / 2)^2
        f = 4.0 * (CREEP_EXPONENT + 1.0)
        b = f * t_core + CREEP_ENTHALPY * p.t_melt
        largest = 2.0 * f * t_core**2 / (b + xp.sqrt(b * b - (f * t_core) ** 2))
        rate = creep_rate(1.0, t_core - 0.5 * xp.minimum(contrast, largest), p.t_melt, xp)
        held = largest / xp.maximum(contrast, largest)
        return layer_coefficient(CREEP_EXPONENT, rate, **iron) * held**self.power

    def flux(self, contrast, t_core, p: LayerProperties, xp=jnp):
        """Flux [W/m^2] of the frozen layer with the contrast ``contrast`` [K]."""
        return self._coefficient(contrast, t_core, p, xp) * contrast**self.power

    def _contrast(self, flux, x, t_core, p, xp):
        """Contrast [K] of a frozen layer that carries ``flux`` [W/m^2], with the coefficient
        at the contrast ``x``; 0 for a flux of 0 or into the core."""
        none = flux <= 0.0
        ratio = xp.where(none, 1.0, flux) / self._coefficient(x, t_core, p, xp)
        return xp.where(none, 0.0, ratio ** (1.0 / self.power))

    def _held_flux(self, x, span, w, t_core, p, mantle_flux, xp):
        """Flux [W/m^2] at the contrast ``x`` of the root: that of the iron, held between the
        mantle fluxes at the 2 ends of the bracket of the root in ``span``. Also returns the
        difference of these 2, which is large only at a phase boundary, where the mantle flux
        jumps."""
        near = 2e-15 * t_core + 0.5**_BISECTIONS * span
        ends = (
            mantle_flux(t_core - xp.maximum(x - near, 0.0)),
            mantle_flux(t_core - xp.minimum(x + near, span)),
        )
        iron = self.flux(x, t_core, p, xp) / w**self.power
        return xp.clip(iron, xp.minimum(*ends), xp.maximum(*ends)), xp.abs(ends[0] - ends[1])

    def _balanced(self, x, flux, span, w, free_flux, t_core, p, xp):
        """Whether the contrast ``x`` and the ``flux`` meet the balance of the layers, relative
        to ``span``, the core less the mantle temperature [K], or to the ``free_flux`` without a
        layer (each is ill-conditioned at 1 end)."""
        of_contrast = xp.abs(x - w * self._contrast(flux, x, t_core, p, xp))
        of_flux = xp.abs(self.flux(x, t_core, p, xp) - w**self.power * flux)
        tol = _ROOT_TOL + _ROOT_SPACING * t_core / span
        return (of_contrast <= tol * span) | (of_flux <= tol * free_flux)

    def surface(self, p: LayerProperties, t_core, t_mantle, mantle_flux):
        """Temperature [K] of the iron surface and heat flux [W/m^2] into the mantle, in JAX.

        ``T_core`` and the flux of the mantle layer while liquid is left or the mantle is as hot
        as the core. Else the root of the balance of the 2 layers by bisection, with the
        derivative of the balance; NaN, which fails the step, when the balance is not met to
        1e-8. At a jump of the mantle flux the derivative is that of the iron over a surface
        that keeps the mean temperature with the mantle, where the phase boundary is.

        Parameters
        ----------
        p : LayerProperties
            The iron at the CMB (``properties``).
        t_core, t_mantle : jax.Array
            Core and mantle temperature at the CMB [K].
        mantle_flux : callable
            Flux [W/m^2] of the mantle layer below a surface temperature [K], rising with it.
        """
        w = self.weight(t_core, p.t_melt)
        fixed = jax.lax.stop_gradient
        span = fixed(t_core - t_mantle)
        # without a layer the balance keeps finite numbers, which the last lines drop
        absent = (w <= 0.0) | (span <= 0.0)
        w, span = jnp.where(absent, 1.0, w), jnp.where(absent, 1.0, span)

        def balance(x):
            return x - w * self._contrast(mantle_flux(t_core - x), x, t_core, p, jnp)

        def solve(g, x0):
            def halve(_, bracket):
                lo, hi = bracket
                x = 0.5 * (lo + hi)
                below = g(x) < 0.0
                return jnp.where(below, x, lo), jnp.where(below, hi, x)

            return jax.lax.fori_loop(0, _BISECTIONS, halve, (x0, span))[0]

        x = jax.lax.custom_root(
            balance, jnp.zeros_like(span), solve, lambda g, y: y / g(jnp.ones_like(y))
        )
        free = mantle_flux(t_core)
        carried, jump = self._held_flux(x, span, w, t_core, p, mantle_flux, jnp)
        carried = fixed(
            jnp.where(
                self._balanced(x, carried, span, w, free, t_core, p, jnp), carried, jnp.nan
            )
        )
        at_jump = fixed(jump) > _JUMP * carried
        total = t_core + t_mantle
        x_jump = fixed(x) + (total - fixed(total))
        iron = self.flux(x_jump, t_core, p) / w**self.power
        slope = jnp.where(at_jump, iron, mantle_flux(t_core - x))
        flux = carried + (slope - fixed(slope))
        t_s = t_core - jnp.where(at_jump, x_jump, x)
        return jnp.where(absent, t_core, t_s), jnp.where(absent, free, flux)

    def surface_np(
        self, p: LayerProperties, t_core, t_mantle, mantle_flux
    ) -> tuple[float, float]:
        """``surface`` for floats, with a bracketed root search of SciPy.

        Raises
        ------
        ValueError
            When the balance of the 2 layers is not met.
        """
        from scipy.optimize import brentq

        p = LayerProperties(*map(float, p))
        w, span = float(self.weight(t_core, p.t_melt, np)), t_core - t_mantle
        free = mantle_flux(t_core)
        if w <= 0.0 or span <= 0.0:
            return t_core, free
        x = brentq(
            lambda x: x - w * self._contrast(mantle_flux(t_core - x), x, t_core, p, np),
            0.0,
            span,
            xtol=1e-15 * t_core,
            rtol=8.9e-16,
        )
        flux = float(self._held_flux(x, span, w, t_core, p, mantle_flux, np)[0])
        if not self._balanced(x, flux, span, w, free, t_core, p, np):
            raise ValueError(
                'solid iron layer: the iron and the mantle do not carry the same flux at '
                f'T_core = {t_core:.6f} K, T_s = {t_core - x:.6f} K, T_mantle = {t_mantle:.6f} K'
            )
        return t_core - x, flux
