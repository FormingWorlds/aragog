"""Core energy balance: secular cooling and inner-core latent heat.

Given the CMB heat flow, the budget returns the CMB cooling rate through an
effective heat capacity: ``Q_cmb = -C_eff(T_cmb) dT_cmb/dt + Q_sources``.
``C_eff`` carries the secular term (the mass-weighted adiabat integral over
the Gaussian profiles) plus, once the centre adiabat reaches the melting
curve, the latent heat and light-element gravitational energy of inner-core
growth, governed by the inner-core boundary geometry. Radiogenic or tidal
powers enter as per-call source terms supplied by the caller.

The ``legacy`` capacity mode reproduces the isothermal-reservoir closure
(Bower et al. 2018, Eq. 37 constants: uniform core density and a fixed
core-temperature factor), which is the regression anchor the module is
cross-checked against with every feature off.
"""

from __future__ import annotations

import functools
import logging
import math
import numbers

import jax
import jax.numpy as jnp
import numpy as _np

from aragog.core._pytree import register_pytree
from aragog.core.alloy import (
    DEPRESSING,
    ELEMENTS,
    AlloyLiquidus,
    _without_h_n,
    eutectic,
    node_pressures,
)
from aragog.core.melting import IronMeltingCurve
from aragog.core.profiles import GaussianCoreProfiles
from aragog.core.stratification import _q_ad

logger = logging.getLogger('fwl.' + __name__)

jax.config.update('jax_enable_x64', True)

_GL_X, _GL_W = _np.polynomial.legendre.leggauss(48)
_GL_X = jnp.asarray(_GL_X)
_GL_W = jnp.asarray(_GL_W)

_BISECT_ITERS = 80  # steps of the kink bisection
_N_EUTECTIC_SCAN = 512  # radii scanned for an eutectic crossing of the outer core
_N_EUTECTIC_LIQUID = 65  # radii of the eutectic scan of the outer-core liquid
# Largest light-element sum of an outer core: trial compositions are capped at it, and the
# regime guard refuses an accepted state that reaches it.
OUTER_SUM_MAX = 1.0 - 1e-6
# ITP search of the boundary on u = r / r_cmb in [0, 1] (Oliveira & Takahashi 2020, Alg. 1):
# eps = 2^-54 is half the float spacing just below u = 1, so n_1/2 = 53; n0 = 5 is the slack.
_ITP_EPS, _ITP_STEPS, _ITP_K1, _ITP_K2 = 2.0**-54, 53 + 5, 0.2, 2.0


@register_pytree
class CoreEnergyBudget:
    """Energy budget of a well-mixed core with inner-core growth.

    Parameters
    ----------
    profiles : GaussianCoreProfiles
        Radial structure the budget integrates over.
    melting_curve : IronMeltingCurve, QuadraticMeltingCurve or AlloyLiquidus
        Melting curve of the core; sets the freezing point profile T_m(P).
    ds_fusion : float
        Entropy of fusion at the inner-core boundary [J kg-1 K-1]; sets the
        latent heat per unit mass as ``T_icb * ds_fusion``.
    icn_width : float
        Temperature width [K] of the nucleation diagnostic sigmoid. Positive;
        governs diagnostic regime indicators.
    latent_heat : float, optional
        Constant latent heat of fusion [J/kg]. When given it replaces the
        ``T_icb * ds_fusion`` form; parameterised models in the literature
        (Nimmo 2015 Table 2 uses 750 kJ/kg) prescribe the constant.
    alpha_c : float, optional
        Compositional expansivity of the outer-core alloy (fractional
        density decrease per unit light-element mass fraction), for the
        gravitational-energy term. Zero disables the term.
    c_light : float, optional
        Light-element mass fraction of the outer core, rejected entirely
        by the solid on freezing (the complete-rejection limit). Zero
        disables the gravitational term.
    partition : dict, optional
        Solid/liquid partition coefficient D_i in [0, 1] (mass basis) of each light element of an
        :class:`AlloyLiquidus`, keys from :data:`aragog.core.alloy.ELEMENTS`; a missing element
        has D = 1 (no fractionation). With D_i < 1 the well-mixed outer core enriches as the
        inner core grows (see :meth:`composition`).
    expansivity : dict, optional
        Compositional expansivity beta_i >= 0 of each light element of an alloy (fractional
        density decrease per unit mass fraction) for the gravitational term; missing = 0.
    freezing_mode : str
        With ``'retained'``, crystals stay at the radius of formation. The
        default ``'off'`` uses the single inner-core boundary.
    capacity_mode : str
        ``'profile'`` integrates the secular capacity over the Gaussian
        profiles; ``'legacy'`` uses the isothermal-reservoir constants
        below and disables nucleation, reproducing the boundary-condition
        closure this module replaces.
    legacy_rho_core : float, optional
        Uniform core density [kg m-3] of the legacy closure (required in
        legacy mode).
    legacy_tfac : float, optional
        Core-temperature factor of the legacy closure (required in legacy
        mode; 1.147 is the Earth-like default used across the ecosystem).
    stratification : bool
        When true, the outer core above the base of a resolved shell
        (:class:`aragog.core.layer.CoreShell`, on ``shell``) can stratify:
        its temperatures are state the caller evolves with
        :meth:`core_rates`, and the capacity integrals of the convecting core
        run to the shell base. Profile mode only.
    k_core : float, optional
        Core thermal conductivity [W m-1 K-1]; required when ``stratification`` is on.
    layer : dict, optional
        Keyword arguments of :class:`aragog.core.layer.CoreShell`.

    Raises
    ------
    ValueError
        On a non-positive ``ds_fusion`` or ``icn_width``, an unknown
        ``capacity_mode``, missing legacy constants in legacy mode, a partition coefficient
        outside [0, 1] or a negative or non-finite expansivity, either of them with a curve
        other than an alloy, and enrichment (a partition coefficient below 1) in a stratified
        core or in an alloy whose bulk light-element sum is not below ``OUTER_SUM_MAX``.
    """

    def __init__(
        self,
        profiles: GaussianCoreProfiles,
        melting_curve: IronMeltingCurve,
        *,
        ds_fusion: float,
        icn_width: float,
        latent_heat: float | None = None,
        alpha_c: float = 0.0,
        c_light: float = 0.0,
        capacity_mode: str = 'profile',
        freezing_mode: str = 'off',
        legacy_rho_core: float | None = None,
        legacy_tfac: float | None = None,
        stratification: bool = False,
        k_core: float | None = None,
        layer: dict | None = None,
        partition: dict | None = None,
        expansivity: dict | None = None,
    ) -> None:
        if not float(ds_fusion) > 0.0:
            raise ValueError(f'ds_fusion must be positive, got {ds_fusion}')
        if not float(icn_width) > 0.0:
            raise ValueError(f'icn_width must be positive, got {icn_width}')
        if latent_heat is not None and not float(latent_heat) > 0.0:
            raise ValueError(f'latent_heat must be positive, got {latent_heat}')
        if float(alpha_c) < 0.0 or float(c_light) < 0.0:
            raise ValueError('alpha_c and c_light must be non-negative')
        if capacity_mode not in ('profile', 'legacy'):
            raise ValueError(f'unknown capacity_mode {capacity_mode!r}')
        if capacity_mode == 'legacy' and (legacy_rho_core is None or legacy_tfac is None):
            raise ValueError('legacy mode needs legacy_rho_core and legacy_tfac')
        self.tabulated = getattr(profiles, 'adiabat_mode', None) == 'tabulated'
        if self.tabulated and (stratification or capacity_mode == 'legacy'):
            raise ValueError(
                'a tabulated core profile needs the profile capacity mode without '
                'stratification: its heat content is a function of T_cmb alone'
            )
        if stratification:
            if capacity_mode == 'legacy':
                raise ValueError(
                    'stratification needs the profile capacity mode; the '
                    'legacy reservoir has no volume to reduce'
                )
            if k_core is None or not float(k_core) > 0.0:
                raise ValueError(f'stratification needs a positive k_core, got {k_core}')
        self.profiles = profiles
        self.melting_curve = melting_curve
        self.ds_fusion = float(ds_fusion)
        self.icn_width = float(icn_width)
        self.latent_heat = None if latent_heat is None else float(latent_heat)
        self.alpha_c = float(alpha_c)
        self.c_light = float(c_light)
        self.capacity_mode = capacity_mode
        self.legacy_rho_core = None if legacy_rho_core is None else float(legacy_rho_core)
        self.legacy_tfac = None if legacy_tfac is None else float(legacy_tfac)
        self.stratification = bool(stratification)
        self.k_core = None if k_core is None else float(k_core)
        self.shell = None
        if stratification:
            from aragog.core.layer import CoreShell

            self.shell = CoreShell(profiles, self.k_core, **(layer or {}))
        self.r_convecting = self.shell.r_base if stratification else profiles.r_cmb
        part = _coefficients(partition, 'D', 1.0, upper=1.0)
        expn = _coefficients(expansivity, 'beta', 0.0, upper=None)
        bulk = getattr(melting_curve, 'composition', None)
        if not isinstance(melting_curve, AlloyLiquidus) and (
            any(v != 1.0 for v in part.values()) or any(v != 0.0 for v in expn.values())
        ):
            raise ValueError('partition and expansivity act only with an AlloyLiquidus curve')
        if isinstance(melting_curve, AlloyLiquidus) and (self.alpha_c or self.c_light):
            raise ValueError(
                'an AlloyLiquidus curve carries the light elements in its composition; alpha_c '
                'and c_light must be 0 (one gravitational model)'
            )
        # One float attribute per element, so that each leaf path names a field (the CVODE
        # factory holds these config leaves as program constants by name).
        for el in ELEMENTS:
            setattr(self, f'D_{el}', part[el])
            setattr(self, f'beta_{el}', expn[el])
        # The enriched elements as a string: static and compared by value in a program key.
        self._enriched = ' '.join(el for el in ELEMENTS if part[el] < 1.0 and bulk[el] > 0)
        if self.enriched and stratification:
            raise ValueError(
                f'partition coefficients below 1 ({[f"D_{el}" for el in self.enriched]}) need a '
                'well-mixed outer core; stratification = true holds a stable layer apart'
            )
        self.outer_floor = _outer_floor(bulk, part) if self.enriched else 0.0
        if not isinstance(freezing_mode, str) or freezing_mode not in ('off', 'retained'):
            raise ValueError(f'unknown freezing_mode {freezing_mode!r}')
        self.freezing_mode = freezing_mode
        self.fronts = None
        if freezing_mode == 'retained':
            from aragog.core.fronts import RetainedFronts

            if self.tabulated or stratification or capacity_mode != 'profile':
                raise ValueError('retained freezing needs an unstratified Gaussian profile')
            if self.enriched:
                from aragog.core.enrichment import EnrichedFronts

                self.fronts = EnrichedFronts(self)
            else:
                self.fronts = RetainedFronts(self)

    @property
    def partition(self) -> dict:
        """Solid/liquid partition coefficient D_i of each light element (1 = no fractionation)."""
        return {el: getattr(self, f'D_{el}') for el in ELEMENTS}

    @property
    def expansivity(self) -> dict:
        """Compositional expansivity beta_i of each light element."""
        return {el: getattr(self, f'beta_{el}') for el in ELEMENTS}

    @property
    def enriched(self) -> tuple:
        """Light elements of the alloy, present in it, whose partition coefficient is below 1."""
        return tuple(self._enriched.split())

    # -- static integrals ----------------------------------------------------

    def _quad_0_upper(self, upper, integrand):
        """Fixed 48-point Gauss-Legendre integral of ``integrand(r)`` on [0, upper]."""
        half = upper / 2.0
        r = half + half * _GL_X
        return half * jnp.sum(_GL_W * integrand(r))

    def conducted_adiabatic_flow(self, r, t_cmb):
        """Heat flow [W] conducted along the adiabat through radius ``r`` (needs ``k_core``)."""
        if self.k_core is None:
            raise ValueError('conducted_adiabatic_flow needs k_core (a stratified budget)')
        return _q_ad(self.profiles, self.k_core, r, t_cmb)

    def secular_capacity(self, upper=None, t_cmb=None):
        """Secular heat capacity dQ_s / d(dT_cmb/dt) [J/K].

        Profile mode: ``c_p int rho(r) f(r) 4 pi r^2 dr`` over the
        convecting volume (``upper`` defaults to the CMB radius), with
        ``f`` the adiabat shape ``T_a(r)/T_cmb``, i.e. ``c_p M
        tfac_eff``. Legacy mode: ``(4/3) pi r_cmb^3 rho c_p tfac``, the
        reservoir constant. A tabulated profile depends on ``t_cmb`` [K], which it
        then needs, and refuses an ``upper`` other than the CMB radius:
        :meth:`TabulatedCoreProfiles.secular_capacity`.
        """
        p = self.profiles
        if self.tabulated:
            if t_cmb is None:
                raise ValueError(
                    'a tabulated core profile needs t_cmb for its secular capacity'
                )
            if upper is not None and not float(upper) == p.r_cmb:
                raise ValueError(
                    f'a tabulated core profile has the capacity of the whole core; upper radius '
                    f'{upper!r} m is not the CMB radius {p.r_cmb!r} m'
                )
            return p.secular_capacity(t_cmb)
        if self.capacity_mode == 'legacy':
            volume = 4.0 / 3.0 * jnp.pi * p.r_cmb**3
            return volume * self.legacy_rho_core * p.c_p * self.legacy_tfac

        def integrand(r):
            shape = p.adiabat(r, 1.0)  # T_a / T_cmb: anchor-independent
            return p.density(r) * shape * 4.0 * jnp.pi * r**2

        top = p.r_cmb if upper is None else upper
        return p.c_p * self._quad_0_upper(top, integrand)

    def effective_tfac(self, t_cmb=None):
        """Mass-weighted mean of ``T_a/T_cmb`` over the core (profile mode); ``t_cmb`` [K] for
        a tabulated profile, whose mean is ``C_s / (c_p M)`` with its override ``c_p``."""
        p = self.profiles
        if self.tabulated:
            if p.c_p_override is None:
                raise ValueError('effective_tfac needs the constant c_p of an override')
            return self.secular_capacity(t_cmb=t_cmb) / (p.c_p_override * p.m_core)

        def mass_integrand(r):
            return p.density(r) * 4.0 * jnp.pi * r**2

        mass = self._quad_0_upper(p.r_cmb, mass_integrand)
        return self.secular_capacity() / (p.c_p * mass)

    # -- inner core ----------------------------------------------------------

    @functools.cached_property
    def t_onset(self) -> float:
        """CMB temperature [K] at first contact (at the centre in single-front mode); for a tabulated
        profile whose isentropes never meet the melting curve at the centre, the end of its
        grid (see ``_t_onset_tabulated``), which is then no nucleation temperature."""
        if self.fronts is not None:
            return float(self.fronts.events[-1])
        if self.tabulated:
            return self._t_onset_tabulated
        p = self.profiles
        p_cen = float(p.pressure(0.0))
        adiabat_factor = float(p.adiabat(0.0, 1.0))
        return float(self.melting_curve.t_melt(p_cen)) / adiabat_factor

    @functools.cached_property
    def _t_onset_tabulated(self) -> float:
        """Onset CMB temperature [K] of a tabulated profile: the isentrope that meets the
        melting curve at the centre, a root solve done once. A centre melting point below every
        tabulated centre (no inner core on the grid) gives the lowest grid temperature, one
        above every centre (frozen centre on the whole grid) the highest."""
        p = self.profiles
        t_m = float(self.melting_curve.t_melt(float(p.pressure(0.0))))
        lo, hi = float(p.t_grid[0]), float(p.t_grid[-1])
        if float(p.t_cen(lo)) >= t_m:
            return lo
        if float(p.t_cen(hi)) <= t_m:
            return hi
        return p.t_cmb_at_centre(t_m)

    @functools.cached_property
    def t_freeze(self) -> float:
        """CMB temperature [K] at the last contact, at any radius for retained solid. With enrichment, the melting
        point at the CMB of the outer-core composition at the full core mass, capped (see
        :meth:`composition`); the regime guard refuses an enriched state at or below it."""
        if self.fronts is not None:
            return float(self.fronts.events[0])
        if self.enriched:
            return float(self._enriched_liquidus(self.profiles.r_cmb))
        return float(self.melting_curve.t_melt(self.profiles.p_cmb))

    def composition(self, inner_mass):
        """Light-element mass fractions of the outer core at inner-core mass ``inner_mass`` [kg].

        Element mass balance of a well-mixed liquid over a solid that takes element i with the
        partition coefficient D_i: ``M_oc dc_i = (1 - D_i) c_i dM_ic``, so
        ``c_i = c_i,0 (M_c / M_oc)^(1 - D_i)`` (Nimmo 2015, eqn [50], p. 39, there for D = 0),
        with ``c_i,0`` the bulk composition of the alloy curve. The outer-core mass fraction is
        floored at ``outer_floor``, where the light elements sum to ``OUTER_SUM_MAX``: trial
        radii of the boundary search reach the CMB, where the law diverges for D_i < 1, and an
        accepted state with an outer core that small is refused
        (:func:`aragog.core.regime.refuse_unmodelled_regime`). An empty dict for a curve
        without a composition.
        """
        bulk = getattr(self.melting_curve, 'composition', None)
        if bulk is None:
            if self.fractionating:
                total = self.profiles.enclosed_mass(self.profiles.r_cmb)
                return {
                    'light': self.fronts.bulk
                    / jnp.maximum(1 - inner_mass / total, self.fronts.bulk / OUTER_SUM_MAX)
                }
            return {}
        if not self.enriched:
            return dict(bulk)
        p = self.profiles
        return self.outer_composition(
            jnp.maximum(1.0 - inner_mass / p.enclosed_mass(p.r_cmb), self.outer_floor)
        )

    def outer_composition(self, outer):
        """Light-element mass fractions of the outer core when it holds ``outer`` of the core
        mass: the law of :meth:`composition` without its floor (an alloy curve only)."""
        bulk = self.melting_curve.composition
        return {el: bulk[el] * outer ** (self.partition[el] - 1.0) for el in ELEMENTS}

    def _enriched_liquidus(self, r):
        """Melting point [K] at radius ``r`` of the outer-core composition left by an inner
        core of the mass enclosed by ``r``; an array of radii is mapped one by one."""
        p = self.profiles

        def one(radius):
            return self.melting_curve.t_melt(
                p.pressure(radius), self.composition(p.enclosed_mass(radius))
            )

        return jnp.vectorize(one)(jnp.asarray(r, dtype=float))

    def superheat(self, r, t_cmb):
        """Adiabat minus melting curve [K] at radius ``r``; positive = liquid. With enrichment
        the melting point is that of the outer core an inner core of radius ``r`` leaves."""
        p = self.profiles
        if self.enriched:
            return p.adiabat(r, t_cmb) - self._enriched_liquidus(r)
        return p.adiabat(r, t_cmb) - self.melting_curve.t_melt(p.pressure(r))

    @functools.cached_property
    def _root_steps(self):
        """Condition and step of the boundary root search, built once per budget so that the
        loop compiles once. An entry steps while its bracket is wider than 2 eps, as in
        Algorithm 1; an array of temperatures loops until its slowest entry stops, and the
        entries that have stopped are held."""
        r_cmb = self.profiles.r_cmb

        def cond(carry):
            k, a, b = carry[:3]
            return jnp.any(b - a > 2.0 * _ITP_EPS) & (k < _ITP_STEPS)

        def body(carry):
            k, a, b, f_a, f_b, kept, t_cmb = carry
            mid = (a + b) / 2.0
            # the secant needs a sign change; with a frozen b end (f_b < 0) the step bisects
            sign = (f_b >= 0.0) & (f_b > f_a)
            x_f = jnp.where(sign, (f_b * a - f_a * b) / jnp.where(sign, f_b - f_a, 1.0), mid)
            sigma = jnp.sign(mid - x_f)
            delta = _ITP_K1 * (b - a) ** _ITP_K2
            x_t = jnp.where(delta <= jnp.abs(mid - x_f), x_f + sigma * delta, mid)
            reach = jnp.maximum(_ITP_EPS * 2.0 ** (_ITP_STEPS - k) - (b - a) / 2.0, 0.0)
            x = jnp.where(jnp.abs(x_t - mid) <= reach, x_t, mid - sigma * reach)
            x = jnp.where((x > a) & (x < b), x, mid)
            f_x = self.superheat(x * r_cmb, t_cmb)
            frozen = f_x < 0.0
            new = (
                jnp.where(frozen, x, a),
                jnp.where(frozen, b, x),
                # Illinois: the stored superheat of an end kept twice in a row is halved
                jnp.where(frozen, f_x, jnp.where(kept == -1, f_a / 2.0, f_a)),
                jnp.where(frozen, jnp.where(kept == 1, f_b / 2.0, f_b), f_x),
                jnp.where(frozen, 1, -1).astype(kept.dtype),
            )
            go = b - a > 2.0 * _ITP_EPS
            held = (
                jnp.where(go, n, o) for n, o in zip(new, (a, b, f_a, f_b, kept), strict=True)
            )
            return (k + 1, *held, t_cmb)

        return cond, body

    def _r_icb_bracket(self, t_cmb):
        """Steps, final bracket [m] and end superheats [K] as the search stored them; the stored
        superheats bracket a sign change unless the centre is liquid or no point is liquid."""
        p = self.profiles
        # t_cmb rides in the carry: a value closed over would make a new loop at every call.
        t = t_cmb * 1.0
        f_0, f_c = self.superheat(0.0, t_cmb), self.superheat(p.r_cmb, t_cmb)
        b = jnp.where(f_0 > 0.0, 0.0, jnp.ones_like(t))  # a liquid centre: [0, 0], no step
        init = (0, jnp.zeros_like(t), b, f_0, f_c, jnp.zeros(jnp.shape(t), jnp.int32), t)
        k, a, b, f_a, f_b, *_ = jax.lax.while_loop(*self._root_steps, init)
        frozen = (b == 1.0) & (f_c < 0.0)  # no liquid bisection point: r_cmb
        return k, jnp.where(frozen, p.r_cmb, a * p.r_cmb), b * p.r_cmb, f_a, f_b

    def _r_icb_solve(self, t_cmb):
        """Boundary radius [m] of the root search, NaN for a NaN ``t_cmb``; see :meth:`r_icb`."""
        _, lo, hi, _, _ = self._r_icb_bracket(t_cmb)
        return jnp.where(jnp.isnan(t_cmb), jnp.nan, (lo + hi) / 2.0)

    def r_icb(self, t_cmb):
        """Inner-core boundary radius [m] at ``t_cmb``.

        For retained solid this is the outer radius of the connected central
        solid, zero for a liquid centre. The single-front mode uses an
        ITP root search of the superheat on u = r / r_cmb in [0, 1]
        (Oliveira & Takahashi 2020, Algorithm 1, p. 5:21,
        https://doi.org/10.1145/3423597) with k1 = 0.2, k2 = 2, n0 = 5 and
        eps = 2^-54: at most n_1/2 + n0 = 58 steps, and a final bracket of at
        most 2 eps r_cmb plus 1 ulp of r_cmb (8.5e-10 m for r_cmb = 3480 km).
        The interpolation step is modified: its regula falsi point uses the
        stored superheats, and the stored superheat of an end kept twice in a
        row is halved (the Illinois rule, Dowell & Jarratt 1971,
        https://doi.org/10.1007/BF01934364). Truncation and projection are
        those of Algorithm 1, so the evaluated point stays in the minmax
        interval of Theorem 2.1 (p. 5:6) and the bound holds.

        With a frozen CMB the bracket has no sign change, and the search
        bisects until it finds a liquid point. It then finds the inner-core
        crossing a bisection finds, and returns r_cmb when no bisection point
        is liquid (at most 58 steps): a core frozen throughout, or a liquid
        layer under the frozen CMB that lies between the points. With a frozen
        CMB the boundary terms are zero, so the radius reaches the diagnostics
        and the checks of accepted steps, not the right-hand side. A liquid centre
        returns zero with no step, whatever lies above it (a top-down or snow
        topology with a liquid centre has no inner core in the bottom-up
        sense); the boundary terms drop to zero there, and the solver refuses
        those states
        (``aragog.core.regime.refuse_unmodelled_regime``). A NaN temperature
        gives a NaN radius and derivative.

        The derivative is the implicit-function sensitivity attached as a
        custom JVP: a comparison-driven search carries no gradient of
        its own (autodiff sees only the converged constant trace), so
        without this rule anything differentiating through the boundary
        would silently read zero. The rule divides by the magnitude of
        dS/dr: a crossing from frozen below to liquid above has dS/dr >= 0,
        and a negative computed slope is round-off inside the onset band.
        """
        if self.fronts is not None:
            return self.fronts.central_radius(t_cmb)
        if isinstance(t_cmb, jax.core.Tracer) or isinstance(
            self.profiles.r_cmb, jax.core.Tracer
        ):
            return self._r_icb_root(t_cmb)
        return _r_icb_one(self, t_cmb)

    @functools.cached_property
    def r_icb_batch(self):
        """``r_icb`` vectorised, compiled once per budget form."""
        return functools.partial(_r_icb_batch, self)

    @functools.cached_property
    def regime_batch(self):
        """``crystallization_regime`` vectorised, compiled once per budget form."""
        return functools.partial(_regime_batch, self)

    @functools.cached_property
    def capacity_batch(self):
        """``effective_capacity`` vectorised, compiled once per budget form."""
        return functools.partial(_capacity_batch, self)

    @functools.cached_property
    def gravitational_batch(self):
        """``gravitational_capacity`` vectorised, compiled once per budget form."""
        return functools.partial(_gravitational_batch, self)

    @functools.cached_property
    def capacity_upper_batch(self):
        """``effective_capacity`` vectorised over CMB temperatures and light-element mixing
        tops ``gravitational_upper``, compiled once per budget form."""
        return functools.partial(_capacity_upper_batch, self)

    @functools.cached_property
    def rate(self):
        """``dtcmb_dt``, or ``core_rates`` of a stratified core, compiled once per budget form;
        the internal sources [W] are its last argument."""
        return functools.partial(_core_rates if self.stratification else _rate, self)

    @functools.cached_property
    def _r_icb_root(self):
        """The custom-JVP-wrapped boundary solve, built once per instance."""

        @jax.custom_jvp
        def root(t_cmb):
            return self._r_icb_solve(t_cmb)

        @root.defjvp
        def root_jvp(primals, tangents):
            (t_cmb,) = primals
            (t_dot,) = tangents
            radius = self._r_icb_solve(t_cmb)
            d_dr = jax.grad(self.superheat, argnums=0)(radius, t_cmb)
            d_dt = jax.grad(self.superheat, argnums=1)(radius, t_cmb)
            safe = jnp.where(jnp.abs(d_dr) > 0.0, jnp.abs(d_dr), 1.0)
            # Interior boundary: dr/dT from the implicit function theorem;
            # pinned at the domain ends where the root does not move; NaN for a NaN radius.
            interior = (radius > 0.0) & (radius < self.profiles.r_cmb)
            drdt = jnp.where(interior, -d_dt / safe, jnp.where(jnp.isnan(radius), jnp.nan, 0.0))
            return radius, drdt * t_dot

        return root

    def nucleation_factor(self, t_cmb):
        """Diagnostic activation in [0, 1]: sigmoid of centre subcooling."""
        return jax.nn.sigmoid(-self.superheat(0.0, t_cmb) / self.icn_width)

    def _boundary_sensitivity(self, t_cmb):
        """|dr_icb/dT_cmb| [m/K] from the implicit-function theorem.

        Written as the explicit ratio of superheat partials at the boundary
        rather than ``|grad(r_icb)|``: the same first-order value, but a
        smooth composition that higher-order autodiff (the capacity
        gradient the solver Jacobian needs) differentiates correctly,
        where nesting through the custom-JVP rule would not.
        """
        radius = self.r_icb(t_cmb)
        d_dr = jax.grad(self.superheat, argnums=0)(radius, t_cmb)
        d_dt = jax.grad(self.superheat, argnums=1)(radius, t_cmb)
        safe = jnp.where(jnp.abs(d_dr) > 0.0, d_dr, 1.0)
        interior = (radius > 0.0) & (radius < self.profiles.r_cmb) & self._liquid_remains(t_cmb)
        return jnp.where(interior, jnp.abs(-d_dt / safe), 0.0)

    @property
    def fractionating(self):
        """Whether the retained solid and liquid have different compositions."""
        return hasattr(self.fronts, 'gravity')

    def solid_mass(self, t_cmb):
        """Solid mass [kg] in all intervals at CMB temperature [K]."""
        mass = self.profiles.enclosed_mass
        if self.fronts is None:
            return mass(self.r_icb(t_cmb))
        if self.fractionating:
            return self.fronts.solid_mass(t_cmb)
        lo, hi = self.fronts.intervals(t_cmb)
        return jnp.sum(mass(hi) - mass(lo))

    def _liquid_remains(self, t_cmb):
        """False once the whole core freezes."""
        if self.fronts is not None:
            if self.fractionating and self.fronts.jump_temp is not None:
                return t_cmb >= self.fronts.temp[0]
            return t_cmb > self.fronts.events[0]
        return self.superheat(self.profiles.r_cmb, t_cmb) > 0.0

    def latent_capacity(self, t_cmb):
        """Latent contribution to the effective heat capacity [J/K].

        Retained crystals contribute at every front. At an exact stationary
        contact only the regular terms enter. The single-front expression is
        ``L rho(r_icb) 4 pi r_icb^2 |dr_icb/dT_cmb|`` with the latent heat
        per unit mass ``L`` either the prescribed constant or
        ``T_icb * ds_fusion``. Zero before nucleation onset and after
        freeze-out completion when the boundary is pinned.
        """
        if self.fronts is not None:
            return self.fronts.capacity(t_cmb)
        p = self.profiles
        radius = self.r_icb(t_cmb)
        if self.latent_heat is not None:
            heat = self.latent_heat
        else:
            heat = p.adiabat(radius, t_cmb) * self.ds_fusion
        area_mass = p.density(radius) * 4.0 * jnp.pi * radius**2
        return heat * area_mass * self._boundary_sensitivity(t_cmb)

    def gravitational_capacity(self, t_cmb, upper=None):
        """Gravitational contribution to the effective heat capacity [J/K].

        Light elements rejected by the growing inner core mix through the
        outer core and release gravitational energy. Per unit cooling:
        ``[int_oc rho psi dV - M_oc psi(r_icb)] * alpha_c * Cc *
        |dr_icb/dT_cmb|`` with ``Cc = 4 pi r_icb^2 rho(r_icb) c_light /
        M_oc`` the enrichment per unit boundary advance in the
        complete-rejection limit (Nimmo 2015, eqns [26], [50] and [63],
        pp. 36-40). For an alloy, ``alpha_c c_light`` becomes
        ``sum_i beta_i (1 - D_i) c_i(M_ic)``, the outer-core composition of
        :meth:`composition` (Greenwood et al. 2021, eq. (2), p. 3, per element).
        Zero when no element is rejected, before onset, and after freeze-out. The
        outer-core region runs to ``upper`` (default the CMB radius),
        which the stratified budget reduces to the convecting radius.
        """
        if self.fractionating:
            return self.fronts.gravity(t_cmb)
        if self.fronts is not None:
            return jnp.zeros_like(t_cmb)
        p = self.profiles
        radius = self.r_icb(t_cmb)
        top = p.r_cmb if upper is None else upper
        # A layer below the ICB leaves no convecting shell: clamp the top at the ICB so the
        # integral closes to zero rather than flipping sign (a negative half-width would
        # negate both moments and pass the mass guard with a wrong-sign capacity).
        top = jnp.maximum(top, radius)

        def integrand(r):
            return p.density(r) * p.potential(r) * 4.0 * jnp.pi * r**2

        # Outer-core integrals on [r_icb, upper] with the shared GL panel.
        half = (top - radius) / 2.0
        centre = (top + radius) / 2.0
        s = centre[..., None] + half[..., None] * _GL_X
        rho_psi = half * jnp.sum(_GL_W * integrand(s), axis=-1)
        mass_oc = half * jnp.sum(_GL_W * p.density(s) * 4.0 * jnp.pi * s**2, axis=-1)
        potential_moment = rho_psi - mass_oc * p.potential(radius)

        safe_mass = jnp.where(mass_oc > 0.0, mass_oc, 1.0)
        area_mass = 4.0 * jnp.pi * radius**2 * p.density(radius)
        weight, enrichment = self.alpha_c, area_mass * self.c_light
        if self.enriched:
            c = self.composition(p.enclosed_mass(radius))
            weight = sum(
                self.expansivity[el] * (1.0 - self.partition[el]) * c[el]
                for el in self.enriched
            )
            enrichment = area_mass
        return (
            potential_moment
            * weight
            * (enrichment / safe_mass)
            * self._boundary_sensitivity(t_cmb)
        )

    # -- assembled budget ----------------------------------------------------

    def effective_capacity(self, t_cmb, *, gravitational_upper=None):
        """Total dQ/d(dT_cmb/dt) [J/K] of the convecting core: secular plus
        latent plus gravitational (profile mode).

        The secular integral runs to the convecting radius, the CMB or the shell base; the
        light elements mix up to ``gravitational_upper`` (default the same radius), the base of
        the stable layer when a shell is resolved.
        """
        if self.capacity_mode == 'legacy':
            return self.secular_capacity()
        upper = self.r_convecting if self.stratification else None
        top = upper if gravitational_upper is None else gravitational_upper
        return (
            self.secular_capacity(upper=upper, t_cmb=t_cmb)
            + self.latent_capacity(t_cmb)
            + self.gravitational_capacity(t_cmb, upper=top)
        )

    def heat_content(self, t_cmb) -> float:
        """Core heat content [J] at CMB temperature ``t_cmb`` of the full, unstratified core.

        ``t_cmb * C_secular`` (for a tabulated profile, the integral of its secular capacity
        from the lowest tabulated temperature) minus the latent and gravitational energy
        released between nucleation onset and ``t_cmb`` (zero above onset), so that
        ``heat_content(T2) - heat_content(T1)`` is the integral of the effective
        capacity from ``T1`` to ``T2``. The substitution ``T = T_onset - u^2``
        turns the square-root cusp of the latent and gravitational terms at onset,
        ``C ~ (T_onset - T)^(1/2)``, into a smooth integrand.
        Evaluated eagerly (``t_onset`` is a Python float). On a tabulated profile the
        content is defined up to a constant that depends on the structure and the table
        (its lowest tabulated temperature): differences on one structure are exact, a
        difference between 2 structures is not a heat.

        Raises
        ------
        ValueError
            For a stratified budget, whose capacity covers only the convecting
            volume and depends on the CMB heat flow.
        """
        if self.stratification:
            raise ValueError(
                'heat_content is the full-core content; a stratified budget evolves '
                'only its convecting volume'
            )
        if self.capacity_mode == 'legacy' or float(t_cmb) >= self.t_onset:
            return self._secular_content(float(t_cmb))
        on_set = self._secular_content(self.t_onset)
        return on_set + self.heat_change(self.t_onset, float(t_cmb) - self.t_onset)

    def _secular_content(self, t_cmb: float) -> float:
        """Secular heat content [J]: ``t_cmb C_s``, or for a tabulated profile the integral of
        its capacity from the lowest tabulated temperature."""
        if self.tabulated:
            t_ref = float(self.profiles.t_grid[0])
            return self.profiles.secular_heat_change(t_ref, t_cmb - t_ref)
        return t_cmb * float(self.secular_capacity())

    def heat_change(self, t_cmb, d_t) -> float:
        """Core heat change [J] from CMB temperature ``t_cmb`` to ``t_cmb + d_t``.

        The integral of the effective capacity, equal to ``heat_content(t_cmb + d_t) -
        heat_content(t_cmb)`` but without that difference of 2 contents near 1e31 J, whose float
        spacing (near 1e15 J) can exceed the change of a short call: the secular term is
        ``d_t C_secular`` (for a tabulated profile, the exact integral of its secular capacity,
        :meth:`TabulatedCoreProfiles.secular_heat_change`) and the released energy is
        integrated over ``u = sqrt(T_onset - T)`` with the panel width ``-d_t / (u_0 + u_1)``,
        split at freeze-out by the exact change ``T_freeze - t_cmb`` and at the kinks and steps
        of the boundary capacity (``_kinks``).

        Parameters
        ----------
        t_cmb : float
            CMB temperature at the start [K].
        d_t : float
            Change of the CMB temperature [K].

        Returns
        -------
        float
            Heat change [J], negative when the core cools; NaN for a non-finite input.

        Raises
        ------
        ValueError
            For a stratified budget (see :meth:`heat_content`).
        """
        if self.stratification:
            raise ValueError(
                'heat_change is the full-core change; a stratified budget evolves '
                'only its convecting volume'
            )
        t0, dt = float(t_cmb), float(d_t)
        if not (_np.isfinite(t0) and _np.isfinite(dt)):
            return float('nan')
        if self.tabulated:
            secular = self.profiles.secular_heat_change(t0, dt)
        else:
            secular = dt * float(self.secular_capacity())
        if self.fronts is not None:
            # For short smooth increments, avoid subtracting two nearly equal integrals.
            distance = _np.min(_np.abs(self.fronts.events - t0))
            if abs(dt) < min(1e-3, 1e-4 * distance):
                return dt * float(self.effective_capacity(t0 + dt / 2))
            released = self.fronts.released
            return secular + float(released(t0, 0.0) - released(t0, dt))
        s0, s1 = max(self.t_onset - t0, 0.0), max(self.t_onset - t0 - dt, 0.0)
        if self.capacity_mode == 'legacy' or s0 == s1 == 0.0:
            return secular
        pieces = [(t0, dt)]
        d_freeze = self.t_freeze - t0  # exact for t0 within a factor 2 of T_freeze
        if min(0.0, dt) < d_freeze < max(0.0, dt):  # on the changes: the subcooling rounds
            pieces = [(t0, d_freeze), (self.t_freeze, dt - d_freeze)]
        if self._kinks.size:
            pieces = [q for piece in pieces for q in self._split_at_kinks(*piece)]
        released = 0.0
        for t_a, d_a in pieces:
            s_a, s_b = max(self.t_onset - t_a, 0.0), max(self.t_onset - t_a - d_a, 0.0)
            u_a, u_b = float(_np.sqrt(s_a)), float(_np.sqrt(s_b))
            if u_a + u_b > 0.0:
                width = (-d_a if s_a > 0.0 and s_b > 0.0 else s_b - s_a) / (u_a + u_b)
                above = t_a > self.t_freeze or (t_a == self.t_freeze and d_a > 0.0)
                released += self._released_panel(u_a, width, above)
        return secular - released

    @functools.cached_property
    def _kinks(self):
        """CMB temperatures [K] between freeze-out and onset where the boundary capacity has a
        kink or a step: where the inner-core boundary of a tabulated profile crosses a radial
        node (the Hermite surfaces are C1 in radius), and where the boundary pressure of an
        alloy core crosses a :func:`~aragog.core.alloy.node_pressures` pressure, at which the
        liquidus slope, and with it the boundary sensitivity, steps, and where the liquid at the
        boundary reaches the eutectic, past which the liquidus holds its composition there."""
        p = self.profiles
        if self.fronts is not None:
            return self.fronts.events[1:-1]
        radii = [_np.asarray(p.r_nodes)] if self.tabulated else []
        if isinstance(self.melting_curve, AlloyLiquidus):
            radii.append(self._radii_at(node_pressures(self.melting_curve.composition)))
            radii.append(self._eutectic_radii())
        if not any(r.size for r in radii):
            return _np.empty(0)
        nodes = jnp.asarray(_np.concatenate(radii))
        if not self.tabulated:  # the adiabat scales with T_cmb, as in t_onset
            t_k = _np.unique(_np.asarray(-self.superheat(nodes, 0.0) / p.adiabat(nodes, 1.0)))
            return t_k[(t_k > self.t_freeze) & (t_k < self.t_onset)]
        grid = _np.asarray(p.t_grid)
        lo, hi = jnp.full(nodes.shape, grid[0]), jnp.full(nodes.shape, grid[-1])
        crosses = _np.asarray(
            (self.superheat(nodes, lo) < 0.0) & (self.superheat(nodes, hi) > 0.0)
        )
        for _ in range(_BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            frozen = self.superheat(nodes, mid) < 0.0
            lo, hi = jnp.where(frozen, mid, lo), jnp.where(frozen, hi, mid)
        t_k = _np.unique(_np.asarray(0.5 * (lo + hi))[crosses])
        return t_k[(t_k > self.t_freeze) & (t_k < self.t_onset)]

    def _eutectic_excess(self, r, at=None):
        """``sum w_i / w_e,i - 1`` of the outer core that an inner core of radius ``at`` (default
        ``r``) leaves, at the pressure of ``r``, H and N removed as in the liquidus: positive
        past the eutectic."""
        p = self.profiles
        liquid = _without_h_n(self.composition(p.enclosed_mass(r if at is None else at)))
        pressure = p.pressure(r)
        return sum(liquid[el] / eutectic(el, pressure)[1] for el in DEPRESSING) - 1.0

    def liquid_eutectic_excess(self, t_cmb):
        """Largest ``sum w_i / w_e,i - 1`` of the outer-core liquid at ``t_cmb`` over
        ``_N_EUTECTIC_LIQUID`` radii from the inner-core boundary (the centre before onset) to
        the CMB, H and N removed as in the liquidus: positive where the liquid is past its
        eutectic anywhere. For S the excess is largest at the boundary, for O at the CMB."""
        r_icb = self.r_icb(t_cmb)
        r = r_icb + (self.profiles.r_cmb - r_icb) * jnp.linspace(0.0, 1.0, _N_EUTECTIC_LIQUID)
        return jnp.max(self._eutectic_excess(r, r_icb))

    def _eutectic_radii(self):
        """Radii [m] at which the outer core reaches the eutectic at the boundary: sign changes
        of :meth:`_eutectic_excess` on a grid of ``_N_EUTECTIC_SCAN`` radii, each bisected. An
        alloy without enrichment has them too, as the eutectic composition depends on pressure."""
        r = jnp.linspace(0.0, self.profiles.r_cmb, _N_EUTECTIC_SCAN)
        past = _np.asarray(_eutectic_excess_batch(self, r)) > 0.0
        i = _np.nonzero(past[1:] != past[:-1])[0]
        lo, hi = r[i], r[i + 1]
        lo_past = jnp.asarray(past[i])
        for _ in range(_BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            same = (_eutectic_excess_batch(self, mid) > 0.0) == lo_past
            lo, hi = jnp.where(same, mid, lo), jnp.where(same, hi, mid)
        return _np.asarray(0.5 * (lo + hi))

    def _radii_at(self, pressures):
        """Radii [m] inside the core at which the pressure equals each of ``pressures`` [Pa]
        between the CMB and the centre (bisection; the pressure falls outward)."""
        p = self.profiles
        pressures = _np.asarray(pressures, dtype=float)
        pressures = pressures[(pressures > p.p_cmb) & (pressures < float(p.pressure(0.0)))]
        lo, hi = jnp.zeros(pressures.shape), jnp.full(pressures.shape, p.r_cmb)
        for _ in range(_BISECT_ITERS):
            mid = 0.5 * (lo + hi)
            inside = p.pressure(mid) > pressures
            lo, hi = jnp.where(inside, mid, lo), jnp.where(inside, hi, mid)
        return _np.asarray(0.5 * (lo + hi))

    def _split_at_kinks(self, t_a, d_a):
        """The change ``d_a`` [K] from ``t_a``, cut at the kinks of the capacity, in order."""
        k = self._kinks
        cuts = k[(k > min(t_a, t_a + d_a)) & (k < max(t_a, t_a + d_a))]
        edges = [0.0, *_np.sort(_np.abs(cuts - t_a)).tolist(), abs(d_a)]  # exact widths
        sign = 1.0 if d_a > 0 else -1.0
        return [(t_a + sign * e0, sign * (e1 - e0)) for e0, e1 in zip(edges[:-1], edges[1:])]

    @functools.cached_property
    def _boundary(self):
        """Latent plus gravitational capacity [J/K] at CMB temperatures, compiled once per
        budget form."""
        return functools.partial(_boundary_batch, self)

    @functools.cached_property
    def _freeze_out_edges(self):
        """The last frozen and the first liquid float [K] of the capacity jump at freeze-out.

        The float sign test of the superheat puts the jump a few floats from ``t_freeze``, on
        either side; a scan of 16 floats each way finds it. Without one jump in the scan the
        edges are ``t_freeze`` and the next float, with a warning when the scan holds liquid
        capacity.
        """
        ts = [self.t_freeze]
        for _ in range(16):
            ts = [_np.nextafter(ts[0], -_np.inf), *ts, _np.nextafter(ts[-1], _np.inf)]
        liquid = _np.asarray(self._boundary(jnp.asarray(ts))) > 0.0
        k = int(_np.argmax(liquid))
        one_jump = k > 0 and bool(liquid[k:].all())
        if not one_jump and liquid.any():
            logger.warning('no single freeze-out capacity jump within 16 floats of T_freeze')
        i = k - 1 if one_jump else 16
        return float(ts[i]), float(ts[i + 1])

    def _released_panel(self, u_lo, width, above) -> float:
        """Released energy [J] over one Gauss-Legendre panel from ``u_lo`` of signed ``width``,
        its node temperatures clipped to the side of the freeze-out jump that ``above`` names,
        so that a node rounding across the jump keeps the capacity of its piece."""
        u = u_lo + 0.5 * width * (_GL_X + 1.0)
        lo, hi = self._freeze_out_edges
        t = self.t_onset - u**2
        t = jnp.maximum(t, hi) if above else jnp.minimum(t, lo)
        return 0.5 * width * float(jnp.sum(_GL_W * self._boundary(t) * 2.0 * u))

    def dtcmb_dt(self, t_cmb, q_cmb, q_sources=0.0):
        """CMB cooling rate [K/s] for heat flow ``q_cmb`` [W] out of an unstratified core.

        ``dT_cmb/dt = (q_sources - q_cmb) / C_eff(T_cmb)``; positive
        ``q_cmb`` cools the core, and internal sources (radiogenic, tidal)
        offset it. A stratified core has shell state: see :meth:`core_rates`.
        """
        if self.stratification:
            raise ValueError('a stratified core evolves its shell too: use core_rates')
        return (q_sources - q_cmb) / self.effective_capacity(t_cmb)

    def core_rates(self, t_cmb, t_shell, q_cmb, q_sources=0.0):
        """Rates of the convecting core [K/s] and of the shell cells [K/s] of a stratified core.

        The convecting core loses the flow into the shell base and keeps the mass share of the
        internal sources ``q_sources`` [W] below it; the shell gets the rest, cell by cell.
        """
        p, shell = self.profiles, self.shell
        heating = q_sources / p.enclosed_mass(p.r_cmb)
        d_shell, q_base = shell.rates(t_shell, t_cmb, q_cmb, heating)
        q_conv = heating * p.enclosed_mass(self.r_convecting)
        capacity = self.effective_capacity(
            t_cmb, gravitational_upper=shell.layer_base(t_shell, t_cmb)
        )
        return (q_conv - q_base) / capacity, d_shell


# Programs of the budget functions, compiled once per budget form and batch length class; the
# budget is a pytree argument, so a new budget of the same form reuses them. clear_jit_cache of
# cvode_jax does not clear them; a tabulated core with an r_cmb-dependent grid compiles again.
@jax.jit
def _r_icb_one(budget, t_cmb):
    return budget._r_icb_root(t_cmb)


@jax.jit
def _r_icb_batch(budget, t_cmb):
    return jax.vmap(budget.r_icb)(t_cmb)


@jax.jit
def _regime_batch(budget, t_cmb):
    from aragog.core.regime import crystallization_regime

    return jax.vmap(lambda t: crystallization_regime(budget, t))(t_cmb)


@jax.jit
def _boundary_batch(budget, t_cmb):
    return jax.vmap(lambda t: budget.latent_capacity(t) + budget.gravitational_capacity(t))(
        t_cmb
    )


@jax.jit
def _eutectic_excess_batch(budget, r):
    return budget._eutectic_excess(r)


@jax.jit
def _capacity_batch(budget, t_cmb):
    return jax.vmap(budget.effective_capacity)(t_cmb)


@jax.jit
def _gravitational_batch(budget, t_cmb):
    return jax.vmap(budget.gravitational_capacity)(t_cmb)


@jax.jit
def _capacity_upper_batch(budget, t_cmb, upper):
    return jax.vmap(lambda t, u: budget.effective_capacity(t, gravitational_upper=u))(
        t_cmb, upper
    )


@jax.jit
def _rate(budget, t_cmb, q_cmb, q_sources=0.0):
    return budget.dtcmb_dt(t_cmb, q_cmb, q_sources=q_sources)


@jax.jit
def _core_rates(budget, t_cmb, t_shell, q_cmb, q_sources=0.0):
    return budget.core_rates(t_cmb, t_shell, q_cmb, q_sources=q_sources)


def _coefficients(values, prefix: str, default: float, upper) -> dict:
    """Per-element coefficients over :data:`ELEMENTS` (missing = ``default``) as floats.

    Raises
    ------
    ValueError
        On an unknown element, or a value that is not a finite real number >= 0 (and at most
        ``upper`` when given), naming the key ``<prefix>_<el>``.
    """
    values = {} if values is None else dict(values)
    unknown = sorted(set(values) - set(ELEMENTS))
    if unknown:
        raise ValueError(f'unknown light elements {unknown} for {prefix}')
    out = {}
    for el in ELEMENTS:
        v = values.get(el, default)
        ok = isinstance(v, numbers.Real) and not isinstance(v, bool)
        ok = ok and math.isfinite(v) and v >= 0.0 and (upper is None or v <= upper)
        if not ok:
            span = f'in [0, {upper:g}]' if upper is not None else 'finite and >= 0'
            raise ValueError(f'{prefix}_{el} must be a number {span}, got {v!r}')
        out[el] = float(v)
    return out


def _outer_floor(bulk: dict, partition: dict) -> float:
    """Outer-core mass fraction at which the closed-form light-element sum reaches
    ``OUTER_SUM_MAX``: bisection on its logarithm, where the sum falls monotonically.

    Raises
    ------
    ValueError
        If the bulk sum is not below ``OUTER_SUM_MAX``.
    """

    def total(y):
        return sum(
            bulk[el] * math.exp(min((partition[el] - 1.0) * y, 700.0)) for el in ELEMENTS
        )

    if total(0.0) >= OUTER_SUM_MAX:
        raise ValueError(
            f'an enriching alloy needs a bulk light-element sum below {OUTER_SUM_MAX}, '
            f'got {total(0.0)}'
        )
    lo, hi = -1.0, 0.0
    while total(lo) <= OUTER_SUM_MAX and lo > -1e300:
        hi, lo = lo, 2.0 * lo
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if total(mid) > OUTER_SUM_MAX else (lo, mid)
    return max(math.exp(hi), float(_np.finfo(float).tiny))
