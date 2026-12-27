"""Boundary conditions for the interior solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy import constants as sp_constants

from aragog.mesh import Mesh
from aragog.parser import Parameters, _BoundaryConditionsParameters

# ``State`` is the T-based solver state type used by the
# apply_temperature_boundary_conditions / apply_flux_* methods below.
# The entropy solver does not call these (it handles BCs internally
# via _PhiCapRootFunction and the dSdt closures).
if TYPE_CHECKING:
    State = Any


@dataclass
class BoundaryConditions:
    """Boundary conditions

    Args:
        parameters: Parameters
        mesh: Mesh
    """

    _parameters: Parameters
    _mesh: Mesh

    def __post_init__(self):
        self._settings: _BoundaryConditionsParameters = self._parameters.boundary_conditions

    def apply_temperature_boundary_conditions(
        self, temperature: npt.NDArray, temperature_basic: npt.NDArray, dTdr: npt.NDArray
    ) -> None:
        """Conforms the temperature and dTdr at the basic nodes to temperature boundary conditions.

        Args:
            temperature: Temperature at the staggered nodes
            temperature_basic: Temperature at the basic nodes
            dTdr: Temperature gradient at the basic nodes
        """
        # Core-mantle boundary
        if self._settings.inner_boundary_condition == 3:
            temperature_basic[0, :] = self._settings.inner_boundary_value
            dTdr[0, :] = (
                2
                * (temperature[0, :] - temperature_basic[0, :])
                / self._mesh.basic.delta_mesh[0]
                * self._mesh.dxidr[0]
            )
        # Surface
        if self._settings.outer_boundary_condition == 5:
            temperature_basic[-1, :] = self._settings.outer_boundary_value
            dTdr[-1, :] = (
                2
                * (temperature_basic[-1, :] - temperature[-1, :])
                / self._mesh.basic.delta_mesh[-1]
                * self._mesh.dxidr[-1]
            )

    def apply_temperature_boundary_conditions_melt(
        self, melt_fraction: npt.NDArray, melt_fraction_basic: npt.NDArray, dphidr: npt.NDArray
    ) -> None:
        """Conforms the melt fraction gradient dphidr at the basic nodes
           to temperature boundary conditions.

        Args:
            melt_fraction: Melt fraction at the staggered nodes
            melt_fraction_basic: Melt fraction at the basic nodes
            dphidr: Melt fraction gradient at the basic nodes
        """
        # Core-mantle boundary
        if self._settings.inner_boundary_condition == 3:
            dphidr[0, :] = (
                2
                * (melt_fraction[0, :] - melt_fraction_basic[0, :])
                / self._mesh.basic.delta_mesh[0]
                * self._mesh.dxidr[0]
            )
        # Surface
        if self._settings.outer_boundary_condition == 5:
            dphidr[-1, :] = (
                2
                * (melt_fraction_basic[-1, :] - melt_fraction[-1, :])
                / self._mesh.basic.delta_mesh[-1]
                * self._mesh.dxidr[-1]
            )

    def apply_flux_boundary_conditions(self, state: State) -> None:
        """Applies the boundary conditions to the state.

        Args:
            state: The state to apply the boundary conditions to
        """
        self.apply_flux_inner_boundary_condition(state)
        self.apply_flux_outer_boundary_condition(state)

    def apply_flux_outer_boundary_condition(self, state: State) -> None:
        """Applies the flux boundary condition to the state at the outer boundary.

        Args:
            state: The state to apply the boundary conditions to

        Equivalent to SURFACE_BC in C code.
            1: Grey-body atmosphere
            2: Zahnle steam atmosphere (not implemented)
            4: Prescribed surface heat flux (atmosphere coupling)
            5: Prescribed surface temperature

        Raises
        ------
        ValueError
            For an unknown condition, and for a flux with ``surface_flux_slope``, which only the
            entropy solver applies.
        """
        if self._settings.outer_boundary_condition == 1:
            self.grey_body(state)
        elif self._settings.outer_boundary_condition == 2:
            raise NotImplementedError
        elif self._settings.outer_boundary_condition == 4:
            if self._settings.surface_flux_slope is not None:
                raise ValueError('surface_flux_slope is applied by EntropySolver, not here')
            state.heat_flux[-1, :] = self._settings.outer_boundary_value
        elif self._settings.outer_boundary_condition == 5:
            pass
        else:
            msg: str = f'outer_boundary_condition = {self._settings.outer_boundary_condition} is unknown'
            raise ValueError(msg)

    def grey_body(self, state: State) -> None:
        """Applies a grey body flux at the surface.

        When param_utbl is enabled, the surface radiating temperature is reduced
        to account for the ultra-thin thermal boundary layer at the magma ocean
        surface. The temperature drop across this unresolved boundary layer is
        parameterized as dT = b * T_surf^3 (Bower et al. 2018, Eq. 18), giving
        the cubic relation T_interior = T_surf + b * T_surf^3. The analytical
        solution (Cardano's formula) gives T_surf < T_interior.

        Parameters
        ----------
        state : State
            The state to apply the boundary conditions to.
        """
        t_top = state.top_temperature
        if self._settings.param_utbl:
            t_surf = self._utbl_tsurf(t_top)
        else:
            t_surf = t_top
        state.heat_flux[-1, :] = (
            self._settings.emissivity
            * sp_constants.Stefan_Boltzmann
            * (np.power(t_surf, 4) - self._settings.equilibrium_temperature**4)
        )

    def _utbl_tsurf(self, t_interior: npt.NDArray) -> npt.NDArray:
        """Compute surface radiating temperature accounting for the UTBL.

        Solves: b * x^3 + x - T = 0, where x = T_surf, T = T_interior, b = param_utbl_const.
        Standard cubic form: x^3 + (1/b)*x - T/b = 0.
        Cardano's formula gives the real root.

        Parameters
        ----------
        t_interior : npt.NDArray
            Interior temperature at the surface node [K].

        Returns
        -------
        npt.NDArray
            Surface radiating temperature [K].
        """
        b = self._settings.param_utbl_const
        p = 1.0 / b
        q = -t_interior / b
        discriminant = q**2 / 4.0 + p**3 / 27.0
        sqrt_disc = np.sqrt(discriminant)
        return np.cbrt(-q / 2.0 + sqrt_disc) + np.cbrt(-q / 2.0 - sqrt_disc)

    def apply_flux_inner_boundary_condition(self, state: State) -> None:
        """Applies the flux boundary condition to the state at the inner boundary.

        Args:
            state: The state to apply the boundary conditions to

        Equivalent to CORE_BC in C code.
            1: Core cooling (EntropySolver only; raises here)
            2: Prescribed heat flux
            3: Prescribed temperature
        """
        if self._settings.inner_boundary_condition == 1:
            msg = 'inner_boundary_condition = 1 (core cooling) is applied by EntropySolver'
            raise NotImplementedError(msg)
        elif self._settings.inner_boundary_condition == 2:
            state.heat_flux[0, :] = self._settings.inner_boundary_value
        elif self._settings.inner_boundary_condition == 3:
            pass
            # raise NotImplementedError
        else:
            msg: str = f'inner_boundary_condition = {self._settings.inner_boundary_condition} is unknown'
            raise ValueError(msg)
