"""Pressure EOS classes for mesh density and pressure profiles."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator, PPoly

from aragog.config.mesh import checked_gas_pressure
from aragog.parser import _MeshParameters
from aragog.utilities import FloatOrArray, positive_gravity

_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(16)


class EOS(ABC):
    """Generic EOS class"""

    # Pressure [Pa] of the structure solve at the core-mantle boundary where the current one
    # differs from it, else None.
    solved_pressure_cmb: float | None = None

    @abstractmethod
    def staggered_effective_density(self) -> npt.NDArray: ...

    @abstractmethod
    def basic_density(self) -> npt.NDArray: ...

    @abstractmethod
    def basic_pressure(self) -> npt.NDArray: ...

    @abstractmethod
    def staggered_pressure(self) -> npt.NDArray: ...

    @abstractmethod
    def set_staggered_pressure(
        self,
        staggered_radii: npt.NDArray,
    ) -> None: ...

    @abstractmethod
    def set_basic_pressure(
        self,
        basic_radii: npt.NDArray,
    ) -> None: ...

    @abstractmethod
    def set_basic_density(
        self,
        basic_radii: npt.NDArray,
    ) -> None: ...

    @abstractmethod
    def get_mass_within_radii(self, radii: FloatOrArray) -> npt.NDArray:
        """Cumulative mass [kg] inside ``radii`` from a class-specific zero point.

        The result has the same shape as ``radii``.
        """

    def get_cell_mass(self, basic_radii: npt.NDArray) -> npt.NDArray:
        """Mass [kg] between neighbouring ``basic_radii`` [m]."""
        return np.diff(self.get_mass_within_radii(basic_radii), axis=0)

    @abstractmethod
    def get_density_from_radii(self, radii: FloatOrArray) -> FloatOrArray:
        """Density [kg/m^3] of the structure at ``radii`` [m]."""

    def get_silicate_fraction(self, basic_radii: npt.NDArray) -> npt.NDArray:
        """Silicate mass fraction of each cell between the ``basic_radii`` [m]: 1 here."""
        return np.ones_like(basic_radii[1:])

    def set_staggered_effective_density(self, basic_radii: npt.NDArray) -> None:
        """Set each cell's effective density to its mass over its volume.

        Parameters
        ----------
        basic_radii : npt.NDArray
            Basic-node radii [m], shape (n, 1), the faces of the cells.

        Raises
        ------
        ValueError
            When a cell mass is not positive, or the cell masses do not sum to the mantle mass
            to 0.1 %. The mantle mass here is a midpoint sum of the density over 4000 shells.
        """
        mass = self.get_cell_mass(basic_radii)
        shells, dr = np.linspace(*np.ravel(basic_radii[[0, -1]]), 4001, retstep=True)
        r = shells[:-1] + 0.5 * dr
        mantle = float(np.sum(4.0 * np.pi * r**2 * self.get_density_from_radii(r)) * dr)
        if not (np.all(mass > 0.0) and abs(mass.sum() - mantle) <= 1.0e-3 * mantle):
            raise ValueError(
                f'cell masses from {mass.min():.6g} to {mass.max():.6g} kg with the sum '
                f'{mass.sum():.6g} kg do not fill the mantle mass {mantle:.6g} kg'
            )
        volume = 4.0 / 3.0 * np.pi * np.diff(np.power(basic_radii, 3.0), axis=0)
        self._staggered_effective_density = mass / volume


class AdamsWilliamsonEOS(EOS):
    r"""Adams-Williamson equation of state (EOS).

    Matches SPIDER's eos_adamswilliamson.c: exponential density profile

        rho(z) = rhos * exp(beta * z)

    where z = R_surf - r is depth. The parameter beta [1/m] is passed
    directly from the config (adams_williamson_beta), NOT derived from
    the adiabatic bulk modulus K_S. This ensures the density profile
    is identical to SPIDER's when both codes use the same beta.

    The previous implementation used a rational (hyperbolic) form
    rho = rhos * K_S / (K_S - rhos*g*depth) derived from K_S,
    which differs from SPIDER's exponential by up to 6% at CMB depth,
    causing a 3% R_int mismatch for the same target planet mass.
    """

    def __init__(
        self,
        settings: _MeshParameters,
        basic_radii: npt.NDArray,
    ):
        self._settings: _MeshParameters = settings
        self._basic_radii: npt.NDArray = basic_radii
        self._outer_boundary = np.max(basic_radii)
        self._inner_boundary = np.min(basic_radii)
        self._surface_density: float = self._settings.surface_density
        self._gravitational_acceleration: float = float(
            positive_gravity(
                self._settings.gravitational_acceleration, 'scalar gravitational_acceleration'
            )
        )
        self._adiabatic_bulk_modulus: float = self._settings.adiabatic_bulk_modulus
        self._surface_pressure: float = self._settings.surface_pressure
        # Use beta from config if set (> 0); fall back to K_S-derived value
        beta_cfg = float(getattr(self._settings, 'adams_williamson_beta', 0.0))
        if beta_cfg > 0:
            self._beta = beta_cfg
        else:
            self._beta = (
                self._surface_density
                * self._gravitational_acceleration
                / self._adiabatic_bulk_modulus
            )
        self._basic_pressure = self.get_pressure_from_radii(basic_radii)
        self._basic_density = self.get_density_from_radii(basic_radii)
        self.set_staggered_effective_density(basic_radii)

    @property
    def basic_pressure(self) -> npt.NDArray:
        """Pressure at basic nodes"""
        return self._basic_pressure

    @property
    def staggered_pressure(self) -> npt.NDArray:
        """Pressure at staggered nodes"""
        return self._staggered_pressure

    @property
    def basic_density(self) -> npt.NDArray:
        """Density at basic nodes"""
        return self._basic_density

    @property
    def staggered_effective_density(self) -> npt.NDArray:
        """Effective density at staggered nodes"""
        return self._staggered_effective_density

    def set_staggered_pressure(
        self,
        staggered_radii: npt.NDArray,
    ) -> None:
        """Set staggered pressure based on staggered radii."""
        self._staggered_pressure = self.get_pressure_from_radii(staggered_radii)

    def set_basic_pressure(
        self,
        basic_radii: npt.NDArray,
    ) -> None:
        """Set basic pressure based on basic radii."""
        self._basic_pressure = self.get_pressure_from_radii(basic_radii)

    def set_basic_density(
        self,
        basic_radii: npt.NDArray,
    ) -> None:
        """Set basic-node density based on basic radii.

        Refreshing basic_density from the post-mass-coordinate radii keeps
        get_dxidr_basic consistent with the solved mesh.
        """
        self._basic_density = self.get_density_from_radii(basic_radii)

    def get_density(self, pressure: FloatOrArray) -> npt.NDArray:
        r"""Computes density from pressure (SPIDER parity):

        $$
        \rho(P) = \rho_s + P \beta / g
        $$

        Matches SPIDER's eos_adamswilliamson.c:GetRho (line 116):
        ``rho = rhos - P * beta / gravity`` where gravity is negative.

        Args:
            pressure: Pressure

        Returns:
            Density
        """
        density: npt.NDArray = (
            self._surface_density + pressure * self._beta / self._gravitational_acceleration
        )

        return density

    def get_density_from_radii(self, radii: FloatOrArray) -> FloatOrArray:
        r"""Computes density from radii using SPIDER-parity exponential form:

        $$
            \rho(r) = \rho_s \exp(\beta (R_s - r))
        $$

        where $\rho_s$ is surface density, $\beta$ is the Adams-Williamson
        parameter [1/m], and $R_s$ is the surface radius. Matches SPIDER's
        eos_adamswilliamson.c via the chain rho(P(r)).

        Args:
            radii: Radii

        Returns
            Density
        """
        depth = self._outer_boundary - radii
        density: FloatOrArray = self._surface_density * np.exp(self._beta * depth)

        return density

    def get_mass_element(self, radii: FloatOrArray) -> npt.NDArray:
        r"""Computes the mass element:

        $$
        \frac{\delta m}{\delta r} = 4 \pi r^2 \rho
        $$

        where $\delta m$ is the mass element, $r$ is radius, and $\rho$ is
        density.

        Args:
            radii: Radii

        Returns:
            The mass element at radii
        """
        mass_element: npt.NDArray = (
            4 * np.pi * np.square(radii) * self.get_density_from_radii(radii)
        )

        return mass_element

    def get_mass_within_radii(self, radii: FloatOrArray) -> npt.NDArray:
        r"""Computes mass within radii using SPIDER-parity exponential form:

        $$
        m(r) = 4\pi \int r^2 \rho_s \exp(\beta (R_s - r)) dr
        $$

        by 16-point Gauss-Legendre quadrature, exact to round-off. The antiderivative that
        SPIDER uses (eos_adamswilliamson.c:191) has terms in $1/\beta^3$ that cancel, and
        returns round-off when the density hardly changes with depth.

        Args:
            radii: Radii

        Returns:
            Mass within radii (from inner_boundary to radii)
        """
        return self._mass_between(self._inner_boundary, np.asarray(radii))

    def get_cell_mass(self, basic_radii: npt.NDArray) -> npt.NDArray:
        """Mass [kg] between neighbouring ``basic_radii`` [m], integrated over each cell."""
        return self._mass_between(basic_radii[:-1], basic_radii[1:])

    def _mass_between(self, lower: FloatOrArray, upper: npt.NDArray) -> npt.NDArray:
        """Mass [kg] from ``lower`` to ``upper`` [m] by Gauss-Legendre quadrature."""
        half = 0.5 * (upper - lower)[..., None]
        element = self.get_mass_element(upper[..., None] - half * (1.0 - _GAUSS_NODES))
        return np.sum(half * _GAUSS_WEIGHTS * element, axis=-1)

    def get_pressure_from_radii(self, radii: FloatOrArray) -> npt.NDArray:
        r"""Computes pressure from radii using SPIDER-parity exponential form:

        $$
        P(r) = \frac{\rho_s g}{\beta} \left( \exp(\beta (R_s - r)) - 1 \right)
              + P_{surf}
        $$

        Matches SPIDER's eos_adamswilliamson.c:GetPressureFromRadius.
        Note: g is positive here (unlike SPIDER where gravity is negative).

        Parameters
        ----------
        radii : FloatOrArray
            Radii at which to compute pressure.

        Returns
        -------
        npt.NDArray
            Pressure at the given radii.
        """
        depth = self._outer_boundary - radii
        pressure: npt.NDArray = (
            self._surface_density
            * self._gravitational_acceleration
            / self._beta
            * (np.exp(self._beta * depth) - 1.0)
            + self._surface_pressure
        )

        return pressure

    def get_pressure_gradient(self, pressure: FloatOrArray) -> npt.NDArray:
        r"""Computes the pressure gradient:

        $$
        \frac{dP}{dr} = -g \rho
        $$

        where $\rho$ is density, $P$ is pressure, and  $g$ is gravitational
        acceleration.

        Args:
            pressure: Pressure

        Returns:
            Pressure gradient
        """
        dPdr: npt.NDArray = -self._gravitational_acceleration * self.get_density(pressure)

        return dPdr

    def get_radii_from_pressure(self, pressure: FloatOrArray) -> npt.NDArray:
        r"""Computes radii from pressure (SPIDER parity):

        $$
        r(P) = R_s - \frac{1}{\beta} \ln\left(1 + \frac{P \beta}{\rho_s g}\right)
        $$

        Inverse of get_pressure_from_radii.

        Args:
            pressure: Pressure

        Returns:
            Radii
        """
        radii: npt.NDArray = (
            self._outer_boundary
            - np.log(
                1.0
                + (pressure - self._surface_pressure)
                * self._beta
                / (self._surface_density * self._gravitational_acceleration)
            )
            / self._beta
        )

        return radii


def _shell_mass(radii: npt.NDArray, density: npt.NDArray) -> PPoly:
    r"""Mass $4\pi\int r^2 \rho\,dr$ [kg] of a density that is linear between ``radii``.

    The integral is exact: with $t = r - r_i$ and the slope $b$ of row $i$ the integrand is
    $(r_i + t)^2 (\rho_i + b t)$.
    """
    r, rho, slope = radii[:-1], density[:-1], np.diff(density) / np.diff(radii)
    powers = [slope, rho + 2.0 * r * slope, r * (2.0 * rho + r * slope), r**2 * rho]
    return PPoly(4.0 * np.pi * np.array(powers), radii).antiderivative()


class UserDefinedEOS(EOS):
    r"""User defined equation of state (EOS).

    Pressure field and effective density field on staggered nodes provided by the user. The mass
    of a cell is the exact integral of a density that is linear between the rows of the file.
    Below the first row and above the last one each profile continues its end interval.

    Where ``settings.gas_pressure_now`` [Pa] differs from the surface pressure of the solve of the
    file, ``P(r) = max(P_file(r) + P_now - P_solve, P_now)``. In hydrostatic balance the weight
    above a node changes by ``P_now - P_solve`` at fixed cell masses and radii (Seager et al.
    2007, Eqs. 1 and 2, doi:10.1086/521346).
    """

    def __init__(
        self,
        settings: _MeshParameters,
        basic_radii: npt.NDArray,
    ):
        self._interp_pressure = PchipInterpolator(settings.eos_radius, settings.eos_pressure)
        self._interp_density = PchipInterpolator(settings.eos_radius, settings.eos_density)
        self._gas_pressure_change = settings.gas_pressure_change
        self._gas_pressure_now = checked_gas_pressure(settings.gas_pressure_now)
        self.set_basic_pressure(basic_radii)
        self.set_basic_density(basic_radii)

        r_eos, density = np.asarray(settings.eos_radius), np.asarray(settings.eos_density)
        integrand = 4.0 * np.pi * r_eos**2 * density
        cum_mass = cumulative_trapezoid(integrand, r_eos, initial=0.0)
        self._interp_mass = PchipInterpolator(r_eos, cum_mass)
        self._density = PPoly([np.diff(density) / np.diff(r_eos), density[:-1]], r_eos)
        self._mass = _shell_mass(r_eos, density)
        self._silicate_mass = None
        fraction = getattr(settings, 'eos_silicate_fraction', None)
        if fraction is not None:
            self._silicate_mass = _shell_mass(r_eos, density * fraction)
        self.set_staggered_effective_density(basic_radii)

    @property
    def basic_pressure(self) -> npt.NDArray:
        """Pressure at basic nodes"""
        return self._basic_pressure

    @property
    def staggered_pressure(self) -> npt.NDArray:
        """Pressure at staggered nodes"""
        return self._staggered_pressure

    @property
    def basic_density(self) -> npt.NDArray:
        """Effective density at basic nodes"""
        return self._basic_density

    @property
    def staggered_effective_density(self) -> npt.NDArray:
        """Effective density at staggered nodes"""
        return self._staggered_effective_density

    def set_staggered_pressure(
        self,
        staggered_radii: npt.NDArray,
    ) -> None:
        """Set staggered pressure based on staggered radii."""
        self._staggered_pressure = self.get_pressure_from_radii(staggered_radii)

    def get_pressure_from_radii(self, radii: FloatOrArray) -> npt.NDArray:
        """Pressure [Pa] at ``radii`` [m], interpolated from the file. A change of the surface
        pressure since its solve moves it, but not below the current surface pressure.

        Args:
            radii: Radii at which to compute pressure.

        Returns:
            Pressure at the given radii.
        """
        pressure: npt.NDArray = self._interp_pressure(radii).reshape(-1, 1)
        if self._gas_pressure_change != 0.0:
            pressure = np.maximum(pressure + self._gas_pressure_change, self._gas_pressure_now)

        return pressure

    def set_basic_pressure(
        self,
        basic_radii: npt.NDArray,
    ) -> None:
        """Set basic pressure based on basic radii."""
        self._basic_pressure = self.get_pressure_from_radii(basic_radii)
        if self._gas_pressure_change != 0.0:
            self.solved_pressure_cmb = self._interp_pressure(basic_radii[0]).item()

    def set_basic_density(
        self,
        basic_radii: npt.NDArray,
    ) -> None:
        """Set basic-node density based on basic radii.

        Interpolate the user density table at the post-mass-coordinate basic
        radii so get_dxidr_basic reads density on the solved mesh.
        """
        self._basic_density = self._interp_density(basic_radii).reshape(-1, 1)

    def get_density_from_radii(self, radii: FloatOrArray) -> npt.NDArray:
        """Density [kg/m^3] at ``radii`` [m], linear between the rows of the file."""
        return self._density(radii)

    def get_mass_within_radii(self, radii: FloatOrArray) -> npt.NDArray:
        r"""Mass [kg] below ``radii`` [m] that places the nodes in the mass coordinate.

        It interpolates a trapezoid sum over the rows of the file, zero at the first row. For
        the exact mass between two faces use ``get_cell_mass``.
        """
        return np.asarray(self._interp_mass(np.asarray(radii)))

    def get_cell_mass(self, basic_radii: npt.NDArray) -> npt.NDArray:
        """Mass [kg] between neighbouring ``basic_radii`` [m], exact for the linear density."""
        return np.diff(self._mass(basic_radii), axis=0)

    def get_silicate_fraction(self, basic_radii: npt.NDArray) -> npt.NDArray:
        """Silicate mass over total mass of each cell between the ``basic_radii`` [m].

        Raises ``ValueError`` when the column, continued into a gap at an end of the mantle,
        leaves its range of (0, 1.01].
        """
        if self._silicate_mass is None:
            return super().get_silicate_fraction(basic_radii)
        silicate = np.diff(self._silicate_mass(basic_radii), axis=0)
        fraction = silicate / self.get_cell_mass(basic_radii)
        if not np.all((fraction > 0.0) & (fraction < 1.01 + 1e-6)):
            raise ValueError(
                'the silicate mass fraction of the cells must lie in (0, 1.01] up to the ends '
                f'of the mantle, got {fraction.min():.6g} to {fraction.max():.6g}'
            )
        return fraction
