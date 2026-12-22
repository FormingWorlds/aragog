"""Core entropy budget, dynamo criterion, and field-strength scaling.

The entropy balance (Nimmo 2015, Treatise 9.08, Eq. 10) mirrors the energy
budget term for term: cooling, latent heat, and gravitational energy supply
entropy in proportion to the cooling rate, radiogenic heating supplies it
directly, and thermal conduction along the adiabat is the sink. The margin
``dE = Es + EL + Eg + ER - Ek`` is the entropy production rate available to
ohmic dissipation; a dynamo requires it positive. Term structures follow
the Leeds ``thermal_history`` implementation (Gubbins et al. 2003
formalism) evaluated on the Gaussian profiles.

The adiabatic conduction sink integrates ``k (d ln T_a/dr)^2`` over the
volume from the centre to ``upper`` (default ``r_cmb``), where ``T_a`` is the
adiabatic temperature. In a stratified model the integral ends at the
base of the numerical shell. The shell contributes its own conduction sink.

For the constant-alpha modes ``'exact'`` and ``'small_radius'``,
``-d ln T_a/dr = alpha g / c_p``.
The linear gravity in ``'small_radius'`` gives ``-d ln T_a/dr = 2 r / D^2``
and ``Ek = 16 pi k r_cmb^5 / (5 D^4)`` for the full core, with adiabatic
length scale ``D``. For ``adiabat_mode = 'power_law'`` the slope is
``-d ln T_a/dr = n_inf rho g / (P + P_h)`` with exponent ``n_inf`` and
pressure shift ``P_h``.

Field strength uses the energy-flux scaling of Christensen, Holzwarth &
Reiners (2009, Nature 457, 167, Eq. 2), ``<B>^2 / (2 mu0) = c f_ohm
<rho>^{1/3} (F q_o)^{2/3}`` with ``c = 0.63``. The constant-alpha modes use
their Earth-core efficiency factor ``F = c_F alpha g_cmb r_cmb / c_p``.
The coefficient ``c_F`` is 0.88 for constant total convected flux or 0.45
for flux that vanishes at the outer boundary. Both modes use the gravity
from the enclosed mass at the CMB, even when the adiabat uses linear
gravity. For ``'power_law'`` the model uses ``F = -c_F r_cmb d ln T_a/dr``
at the CMB.

The reference flux ``q_o`` here is the superadiabatic part of the CMB heat
flow spread over the CMB area; compositional enhancement of the effective
buoyancy flux is omitted, so subadiabatic compositionally-driven dynamos
get a conservative (low) field estimate while the criterion itself still
comes from the full entropy margin.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from scipy import constants as sp_constants

from aragog.core.budget import CoreEnergyBudget

jax.config.update('jax_enable_x64', True)

MU0 = sp_constants.mu_0
_CHR09_C = 0.63  # proportionality constant of CHR09 Eq. 2
_CHR09_F_GEOMETRY = {'const_flux': 0.88, 'zero_outer': 0.45}


class CoreEntropyBudget:
    """Entropy balance and dynamo diagnostics on top of the energy budget.

    Parameters
    ----------
    budget : CoreEnergyBudget
        The energy budget whose profiles, melting curve, and capacity terms
        this balance reuses; entropy efficiencies attach to its terms.
    k_core : float
        Thermal conductivity of the core [W m-1 K-1], treated as constant.
    f_ohm : float
        Fraction of dissipation that is ohmic, in (0, 1]; CHR09 adopt 1
        for planets.
    flux_geometry : str
        ``'const_flux'`` or ``'zero_outer'``: which of the two printed
        Earth-core efficiency factors converts thermodynamic properties
        into the CHR09 ``F``.

    Raises
    ------
    ValueError
        On non-positive ``k_core``, ``f_ohm`` outside (0, 1], or an
        unknown ``flux_geometry``.
    """

    def __init__(
        self,
        budget: CoreEnergyBudget,
        *,
        k_core: float,
        f_ohm: float = 1.0,
        flux_geometry: str = 'const_flux',
    ) -> None:
        if not float(k_core) > 0.0:
            raise ValueError(f'k_core must be positive, got {k_core}')
        if not 0.0 < float(f_ohm) <= 1.0:
            raise ValueError(f'f_ohm must be in (0, 1], got {f_ohm}')
        if flux_geometry not in _CHR09_F_GEOMETRY:
            raise ValueError(f'unknown flux_geometry {flux_geometry!r}')
        if getattr(budget, 'tabulated', False):
            raise ValueError(
                'the core entropy budget takes a constant alpha and c_p, which a tabulated '
                'core profile does not have; its dynamo diagnostics (entropy margin, field '
                'strength) are not computed'
            )
        if (
            getattr(budget, 'stratification', False)
            and budget.k_core is not None
            and float(budget.k_core) != float(k_core)
        ):
            raise ValueError(
                'one core, one conductivity: the stratified budget carries '
                f'k_core={budget.k_core} but the entropy budget was given '
                f'{k_core}; the layer depth and the conduction sink would '
                'disagree about the same physical quantity'
            )
        self.budget = budget
        self.k_core = float(k_core)
        self.f_ohm = float(f_ohm)
        self.flux_geometry = flux_geometry

    # -- entropy sink and sources --------------------------------------------

    def conduction_sink(self, upper=None):
        """Entropy sink of conduction along the adiabat, ``Ek`` [W/K].

        Integrate ``4 pi k r^2 (d ln T_a/dr)^2`` from the centre to ``upper`` [m]
        (default ``r_cmb``). The result is independent of ``T_cmb``. For
        ``'small_radius'``, ``-d ln T_a/dr = 2 r / D^2`` gives ``16 pi k upper^5 / (5 D^4)``.
        """
        p = self.budget.profiles
        top = p.r_cmb if upper is None else upper
        if p.adiabat_mode == 'small_radius':
            return 16.0 * jnp.pi * self.k_core * top**5 / (5.0 * p.d_scale**4)

        if p.adiabat_mode == 'power_law':

            def integrand(r):
                return p.dlnt_dr(r) ** 2 * r**2
        else:

            def integrand(r):  # d ln T / dr = -alpha g / c_p
                return (p.alpha * p.gravity(r) / p.c_p) ** 2 * r**2

        return 4.0 * jnp.pi * self.k_core * self.budget._quad_0_upper(top, integrand)

    def secular_entropy_capacity(self, t_cmb, upper=None, *, t_ref=None):
        """Entropy per unit cooling from secular cooling [J/K^2].

        ``int rho c_p (Ta/T_ref - 1) dV / T_cmb``: heat extracted at
        temperature ``Ta`` and delivered at ``T_ref`` (default ``T_cmb``) produces entropy in
        proportion to the temperature drop. Integrated over the
        convecting volume (``upper`` defaults to the CMB radius).
        """
        p = self.budget.profiles
        scale = 1.0 if t_ref is None else t_cmb / t_ref

        def integrand(r):
            shape = p.adiabat(r, 1.0)
            return p.density(r) * p.c_p * (scale * shape - 1.0) * 4.0 * jnp.pi * r**2

        top = p.r_cmb if upper is None else upper
        return self.budget._quad_0_upper(top, integrand) / t_cmb

    def latent_entropy_capacity(self, t_cmb, *, t_ref=None):
        """Entropy per unit cooling from latent heat [J/K^2].

        The latent capacity released at ``T_icb`` and delivered at
        ``T_ref`` (default ``T_cmb``): ``C_lat (T_icb - T_ref) / (T_icb T_ref)``.
        """
        b = self.budget
        radius = b.r_icb(t_cmb)
        t_icb = b.profiles.adiabat(radius, t_cmb)
        ref = t_cmb if t_ref is None else t_ref
        return b.latent_capacity(t_cmb) * (t_icb - ref) / (t_icb * ref)

    def gravitational_entropy_capacity(self, t_cmb, upper=None, *, t_ref=None):
        """Entropy per unit cooling from gravitational energy [J/K^2].

        Gravitational energy dissipates in full within the convecting
        core: ``C_grav / T_ref`` (default ``T_cmb``).
        """
        ref = t_cmb if t_ref is None else t_ref
        return self.budget.gravitational_capacity(t_cmb, upper=upper) / ref

    def radiogenic_entropy(self, t_cmb, q_radio, upper=None, *, t_ref=None):
        """Entropy rate from internal heating [W/K].

        ``int h rho (1/T_ref - 1/Ta) dV`` with the heating rate per unit
        mass ``h = q_radio / M_core`` uniform, integrated over the
        convecting volume (``upper`` defaults to the CMB radius, ``T_ref`` to ``T_cmb``).
        """
        p = self.budget.profiles
        mass = p.enclosed_mass(p.r_cmb)
        ref = t_cmb if t_ref is None else t_ref

        def integrand(r):
            inv_gap = 1.0 / ref - 1.0 / p.adiabat(r, t_cmb)
            return p.density(r) * inv_gap * 4.0 * jnp.pi * r**2

        top = p.r_cmb if upper is None else upper
        return (q_radio / mass) * self.budget._quad_0_upper(top, integrand)

    # -- dynamo criterion ----------------------------------------------------

    def entropy_margin(self, t_cmb, q_cmb, q_radio=0.0, *, t_shell=None):
        """Entropy production available to the dynamo, ``dE`` [W/K].

        The cooling rate follows from the energy budget for the given heat
        flow, the three cooling-proportional sources scale with it, and
        conduction subtracts. Positive margin sustains a dynamo. A stratified
        core needs its shell temperatures ``t_shell``: the convecting core and the shell
        each add their sources and sinks, all delivered at the temperature of the top shell
        cell (Greenwood et al. 2021, eq. 4). With falling crystals it raises: its latent and
        gravitational terms belong to the inner core at the centre.
        """
        b = self.budget
        b._refuse_fall('entropy_margin')
        if not b.stratification:
            cooling = -b.dtcmb_dt(t_cmb, q_cmb, q_sources=q_radio)
            capacity = (
                self.secular_entropy_capacity(t_cmb)
                + self.latent_entropy_capacity(t_cmb)
                + self.gravitational_entropy_capacity(t_cmb)
            )
            return (
                capacity * cooling
                + self.radiogenic_entropy(t_cmb, q_radio)
                - self.conduction_sink()
            )
        shell, upper = b.shell, b.r_convecting
        d_core, d_shell = b.core_rates(t_cmb, t_shell, q_cmb, q_radio)
        t_top = shell.top_temperature(t_shell)
        capacity = (
            self.secular_entropy_capacity(t_cmb, upper=upper, t_ref=t_top)
            + self.latent_entropy_capacity(t_cmb, t_ref=t_top)
            + self.gravitational_entropy_capacity(
                t_cmb, upper=shell.layer_base(t_shell, t_cmb), t_ref=t_top
            )
        )
        heating = q_radio / b.profiles.enclosed_mass(b.profiles.r_cmb)
        return (
            -capacity * d_core
            + self.radiogenic_entropy(t_cmb, q_radio, upper=upper, t_ref=t_top)
            - self.conduction_sink(upper=upper)
            + shell.entropy_rate(t_shell, d_shell, t_cmb, heating, t_top)
        )

    # -- field strength ------------------------------------------------------

    def adiabatic_heat_flow(self, t_cmb):
        """Heat conducted down the adiabat at the CMB, ``Qk`` [W]."""
        p = self.budget.profiles
        return -4.0 * jnp.pi * p.r_cmb**2 * self.k_core * p.adiabat_gradient(p.r_cmb, t_cmb)

    def chr09_efficiency_factor(self):
        """Dimensionless Earth-core efficiency factor ``F``.

        For ``'exact'`` and ``'small_radius'``, ``F = c_F alpha g_cmb r_cmb / c_p``
        with ``g_cmb`` from the enclosed mass. For ``'power_law'``,
        ``F = -c_F r_cmb d ln T_a/dr`` at the CMB. The coefficient ``c_F`` is
        0.88 for ``'const_flux'`` and 0.45 for ``'zero_outer'``.
        """
        p = self.budget.profiles
        if p.adiabat_mode == 'power_law':
            return -_CHR09_F_GEOMETRY[self.flux_geometry] * p.r_cmb * p.dlnt_dr(p.r_cmb)
        g_cmb = p.gravity(p.r_cmb)
        return _CHR09_F_GEOMETRY[self.flux_geometry] * p.alpha * g_cmb * p.r_cmb / p.c_p

    def b_rms_core(self, t_cmb, q_cmb):
        """Volume-averaged core field strength [T] from CHR09 Eq. 2.

        The reference flux is the superadiabatic part of the CMB heat flow
        over the CMB area; with nothing superadiabatic the field estimate
        is zero even where compositional convection keeps the entropy
        margin positive (a conservative floor, see the module docstring).
        """
        p = self.budget.profiles
        area = 4.0 * jnp.pi * p.r_cmb**2
        q_o = jnp.maximum(q_cmb - self.adiabatic_heat_flow(t_cmb), 0.0) / area
        mean_rho = p.enclosed_mass(p.r_cmb) / (4.0 / 3.0 * jnp.pi * p.r_cmb**3)
        energy_density = (
            _CHR09_C
            * self.f_ohm
            * mean_rho ** (1.0 / 3.0)
            * (self.chr09_efficiency_factor() * q_o) ** (2.0 / 3.0)
        )
        return jnp.sqrt(2.0 * MU0 * energy_density)

    def b_dipole_cmb(self, t_cmb, q_cmb, dipolarity: float = 1.0):
        """Dipole field at the CMB [T]: the core rms field times a
        dipolarity fraction; a potential-field continuation to the planet
        surface is the caller's ``(r_cmb / r_planet)^3`` factor."""
        return dipolarity * self.b_rms_core(t_cmb, q_cmb)
