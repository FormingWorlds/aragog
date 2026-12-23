"""Mesh subpackage: staggered mesh, fixed mesh, and pressure EOS classes."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import field
from functools import cached_property

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq

from aragog.config.boundary import check_top_node
from aragog.config.mesh import UNIFORM_CELL, check_cell_thickness
from aragog.mesh.fixed_mesh import FixedMesh
from aragog.mesh.pressure_eos import (
    EOS,
    AdamsWilliamsonEOS,
    UserDefinedEOS,
)
from aragog.mesh.stretching import stretched_unit_grid
from aragog.parser import Parameters, _MeshParameters

__all__ = [
    'Mesh',
    'FixedMesh',
    'EOS',
    'AdamsWilliamsonEOS',
    'UserDefinedEOS',
    'derive_core_density_from_mesh',
]

logger: logging.Logger = logging.getLogger('fwl.' + __name__)


def derive_core_density_from_mesh(mesh_file: str, M_core: float) -> float:
    """Derive the self-consistent average core density from a mantle mesh file.

    Reads the CMB radius from a 5-column ascending-r mantle mesh file
    (``r``, ``P``, ``rho``, ``g``, ``T``) and returns
    :math:`\\rho_\\mathrm{core} = M_\\mathrm{core} / (\\tfrac{4}{3} \\pi R_\\mathrm{cmb}^3)`.

    The first row of the file is the bottom of the mantle (CMB), matching
    the format Zalmoxis writes to ``zalmoxis_output.dat``. This is the
    Aragog-side analogue of the SPIDER wrapper's ``-rho_core`` echo-back:
    the on-disk mesh's :math:`R_\\mathrm{cmb}` and the latest
    ``hf_row['M_core']`` give a self-consistent average density that
    survives mesh-blending fall-backs and stale-cache cases where
    ``hf_row['core_density']`` has drifted from the mesh state.

    Parameters
    ----------
    mesh_file : str
        Path to the Zalmoxis-format mantle mesh file. The first row is
        treated as the CMB; only the first column (``r``) is read.
    M_core : float
        Core mass [kg]. Must be positive.

    Returns
    -------
    float
        Self-consistent average core density [kg m^-3].

    Raises
    ------
    FileNotFoundError
        If ``mesh_file`` does not exist.
    ValueError
        If ``M_core <= 0``, the mesh file is empty, or the parsed
        :math:`R_\\mathrm{cmb}` is non-positive.
    """
    if M_core <= 0.0:
        raise ValueError(f'M_core must be positive, got {M_core}')

    with open(mesh_file) as f:
        first_line = f.readline().strip()
        if not first_line:
            raise ValueError(f'Mesh file {mesh_file} is empty')
        try:
            R_cmb = float(first_line.split()[0])
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f'Could not parse R_cmb from first row of {mesh_file}: {first_line!r}'
            ) from exc

    if R_cmb <= 0.0:
        raise ValueError(f'Parsed R_cmb must be positive, got {R_cmb}')

    return float(M_core / (4.0 / 3.0 * np.pi * R_cmb**3))


# brentq tolerance [m] of a mass-coordinate radius: the default, and the basic nodes of a
# refined mesh, whose end cells must hold their set thickness.
RADIUS_XTOL = 1.0
REFINED_XTOL = 1e-3
# Bulk modulus [Pa] above which the closed-form Adams-Williamson mass integral cancels to round-off.
AW_CANCELLATION_K_S = 1e14
# The stretched-grid solves do not converge for an end cell up to about 2.2e-6 relative below
# the uniform cell (measured); a CMB cell that close to it falls back.
CMB_FALLBACK_RTOL = 1.0e-5


def _radius_for_mass_coordinate(
    xi_of_r: Callable[[float], float],
    xi_target: float,
    r_lo: float,
    r_hi: float,
    node: int | str | None = None,
    xtol: float = RADIUS_XTOL,
) -> float:
    """Solve ``xi_of_r(r) == xi_target`` for ``r`` in ``[r_lo, r_hi]``.

    ``xi_of_r`` is the mass coordinate, monotonically increasing in radius.
    When the bracket straddles the root the result is the ``brentq`` root, so
    the forward initial-condition build (which always brackets) is unchanged.

    When the bracket does not straddle, ``xi_target`` lies outside
    ``[xi_of_r(r_lo), xi_of_r(r_hi)]`` and the node is clamped to the nearest
    endpoint instead of letting ``brentq`` raise. This guards against rounding
    at the 1 m bracket insets next to the core-mantle boundary and the surface.

    Parameters
    ----------
    xi_of_r : Callable[[float], float]
        Mass coordinate as a function of radius. Must be monotonically
        increasing on ``[r_lo, r_hi]``.
    xi_target : float
        Target mass coordinate for this node.
    r_lo, r_hi : float
        Bracket endpoints [m], ``r_lo < r_hi``.
    node : int or str, optional
        Node index or label, used only in the clamp warning message.
    xtol : float, optional
        Absolute radius tolerance of the root [m].

    Returns
    -------
    float
        Radius [m] of the node, in ``[r_lo, r_hi]``.
    """

    def _f(r: float) -> float:
        return xi_of_r(r) - xi_target

    f_lo = _f(r_lo)
    f_hi = _f(r_hi)

    if f_lo == 0.0:
        return r_lo
    if f_hi == 0.0:
        return r_hi
    if f_lo * f_hi < 0.0:
        return float(brentq(_f, r_lo, r_hi, xtol=xtol, rtol=1e-12))

    clamped = r_lo if f_lo > 0.0 else r_hi
    logger.warning(
        'Mesh mass-coordinate bracket failed for node %s '
        '(xi_target=%.6e outside [%.6e, %.6e]); clamping radius to %.3f m.',
        'unknown' if node is None else node,
        xi_target,
        xi_of_r(r_lo),
        xi_of_r(r_hi),
        clamped,
    )
    return clamped


TOP_NODE_SCALE, TOP_NODE_POWER = 0.5, 4  # c and p of the limited top node


def top_node_entropy(
    S, ratio: float, S_min: float = -np.inf, S_max: float = np.inf, xp=np, linear=None
):
    """Limited entropy of the top basic node from the top 2 cell entropies.

    The linear node is ``S_N + D`` with the half step ``D = (ratio/2)(S_N - S_N-1)``. The limited
    node is ``S_N + sign(D) M(|D|, b)``, with ``b = c (S_N - S_min)`` for ``D < 0`` and
    ``b = c (S_max - S_N)`` for ``D > 0`` (0 outside the table), and the smooth minimum
    ``M(a, b) = a b / (a^p + b^p)^(1/p)``, ``c = TOP_NODE_SCALE``, ``p = TOP_NODE_POWER``.

    With the top cell in the table the node keeps at least ``1 - c`` of the top cell's distance
    to each edge and lies between the top cell and the linear node (to rounding: where the limiter
    acts, a few ulp outside a ``linear`` from the matrix row). ``d node / d S_N`` lies in
    ``[1 - c, 1 + ratio/2]`` and ``d node / d S_N-1`` in ``[-ratio/2, 0]``, so a cooling top cell
    lowers the node. With the top cell in the table the node is C^p across ``D = 0`` and leaves
    the linear node by the fraction ``1 - (1 + (|D|/b)^p)^(-1/p)`` of ``|D|``, below 1e-3 for
    ``b >= 4|D|`` at ``p = 4``. A top cell outside the table whose half step points away from it
    is its own node; one whose half step points into it takes ``b`` from the far edge. At the
    edge the half step points to, the node is continuous with slope 1 outside and ``1 - c``
    inside. An unbounded table gives the linear node. A non-finite cell among the top 2 gives
    NaN. Where the limiter does not act (step ``D``, factor ``k`` exactly 1) the node is
    ``linear`` bit for bit, so the statements above hold to its rounding: a flat top on or next
    to an edge can lie up to 2 ulp outside the table for ``ratio < 2``, and where ``k`` leaves 1
    the node fell by at most 1 ulp in the sweeps measured (the tests allow 2). Every ``Mesh``
    gives ``ratio < 2``: its staggered nodes are the cell midpoints in the mesh coordinate, so
    ``ratio = 2 h_N / (h_N-1 + h_N)`` with ``h`` the cell widths.

    Parameters
    ----------
    S : array
        Cell entropies, innermost first along axis 0; the last 2 are used [J/kg/K].
    ratio : float
        Basic over staggered spacing of the outer cell (the outer row of the quantity transform).
    S_min, S_max : float
        Entropy range of the table [J/kg/K].
    xp : module
        ``numpy`` or ``jax.numpy``.
    linear : float or array, optional
        The linear node as the caller computes it (the outer row of the quantity transform);
        ``S_N + D`` by default.

    Returns
    -------
    float or array
        Top basic-node entropy [J/kg/K].

    Raises
    ------
    ValueError
        With fewer than 2 cells.
    """
    if S.shape[0] < 2:
        raise ValueError(f'the limited top node needs at least 2 cells, got {S.shape[0]}')
    D = 0.5 * ratio * (S[-1] - S[-2])
    a = xp.abs(D)
    x = xp.where(D < 0, S[-1] - S_min, S_max - S[-1])
    b = TOP_NODE_SCALE * xp.where(x < 0, 0.0, x)  # inside slope at x = 0; NaN stays
    # min(a, b) / max(a, b) by branch: autodiff takes a one-sided slope at a = b and at D = 0
    le = a <= b
    q = xp.where(le, a / xp.where(le & (b > 0), b, 1.0), b / xp.where(le, 1.0, a))
    step = xp.where(le, D, xp.where(D < 0, -b, b))
    k = (1.0 + q**TOP_NODE_POWER) ** (-1.0 / TOP_NODE_POWER)
    linear = S[-1] + D if linear is None else linear
    node = xp.where((step == D) & (k == 1.0), linear, S[-1] + step * k)
    return xp.where(xp.isfinite(S[-1] + S[-2]), node, xp.nan)


class Mesh:
    """A staggered mesh.

    The basic mesh is used for the flux calculations and the staggered mesh is used for the volume
    calculations.

    Args:
        parameters: Parameters
    """

    eos: EOS = field(init=False)

    def __init__(self, parameters: Parameters):

        # STEP 1: Set up the basic mesh
        self.settings: _MeshParameters = parameters.mesh
        check_cell_thickness(self.settings)
        self._cmb_cell = float(self.settings.cmb_cell_thickness)
        # Start with uniform spatial spacing to initialize EOS/density
        initial_spatial: npt.NDArray = self.get_constant_spacing()
        if self.settings.eos_method == 1:
            # Analytic Adams-Williamson: rho(P) = rho_top * exp(P/K_S)
            # under constant gravity; the density anchor is configured
            # via ``surface_density``. Standalone-only; PROTEUS production
            # runs go through ``eos_method = 2``.
            self.eos = AdamsWilliamsonEOS(self.settings, initial_spatial)
        elif self.settings.eos_method == 2:
            # User-defined EOS = lookup table loaded from
            # ``mesh.eos_file`` (a four-column ``r, P, rho, g`` profile).
            # In the PROTEUS-coupled path this file is written by the
            # structure solver: Zalmoxis (PALEOS-driven) writes
            # ``zalmoxis_output.dat``; the dummy-static and SPIDER paths
            # write ``spider_mesh.dat``. The four columns also drive a
            # per-node gravity profile (overrides the scalar
            # ``gravitational_acceleration``).
            self.eos = UserDefinedEOS(self.settings, initial_spatial)
        else:
            msg: str = 'Unknown method to initialize Equation of State'
            raise ValueError(msg)

        if parameters.mesh.mass_coordinates:
            self._planet_density: float = self.get_planet_density(initial_spatial)
            r_core = float(initial_spatial[0, 0])
            r_surf = float(initial_spatial[-1, 0])
            # xi runs from r_core to r_surf exactly, by construction of the mean density.
            basic_mass_coordinates = np.linspace(
                r_core, r_surf, self.settings.number_of_nodes
            ).reshape(-1, 1)

            # Each node radius solves xi(r) = xi_target with brentq, as SPIDER's
            # GetRadiusFromMassCoordinate does with Newton (eos_adamswilliamson.c:296-311).
            rho_avg = self._planet_density
            M_core = self.eos.get_mass_within_radii(np.array([r_core])).item()

            def _xi_of_r(r: float) -> float:
                """Mass coordinate xi(r) matching SPIDER's definition.

                SPIDER's mass integral is WITHOUT 4pi (eos_adamswilliamson.c:185);
                get_mass_within_radii includes it, so divide by 4pi to match rho_avg.
                """
                M_shell_4pi = self.eos.get_mass_within_radii(np.array([r])).item() - M_core
                M_shell = M_shell_4pi / (4.0 * np.pi)
                return (r_core**3 + 3.0 * M_shell / rho_avg) ** (1.0 / 3.0)

            def _uniform_node(i: int, node) -> float:
                """Radius [m] of node ``i`` of the uniform mass-coordinate mesh."""
                xi = float(basic_mass_coordinates[i, 0])
                return _radius_for_mass_coordinate(
                    _xi_of_r, xi, r_core + 1.0, r_surf - 1.0, node=node, xtol=REFINED_XTOL
                )

            span = r_surf - r_core
            if c := self._cmb_cell:
                self._cmb_fallback(
                    (_xi_of_r(r_core + c) - r_core) / span if c < span else math.inf,
                    lambda: _uniform_node(1, 1) - r_core,
                )
            if self._refined:
                c, t = self._cmb_cell, self.settings.surface_cell_thickness
                first = (_xi_of_r(r_core + c) - r_core) / span if c else 0.0
                if self._uniform_top:
                    last = 1.0 / (self.settings.number_of_nodes - 1)
                    # Independent target for the radii check: node n-2 of the uniform mesh.
                    self._top_cell_target = r_surf - _uniform_node(-2, 'uniform top')
                else:
                    last = (r_surf - _xi_of_r(r_surf - t)) / span if t else 0.0
                grid = self._refined_unit_grid(first, last)
                basic_mass_coordinates = (r_core + span * grid).reshape(-1, 1)

            basic_coordinates = np.empty_like(basic_mass_coordinates)
            basic_coordinates[0, 0] = r_core  # CMB: exact
            basic_coordinates[-1, 0] = r_surf  # surface: exact
            # Bracket inset 1 m inside the boundaries to avoid floating-point
            # edge cases right at r_core / r_surf.
            r_lo = r_core + 1.0
            r_hi = r_surf - 1.0
            for j in range(1, self.settings.number_of_nodes - 1):
                xi_target = float(basic_mass_coordinates[j, 0])
                basic_coordinates[j, 0] = _radius_for_mass_coordinate(
                    _xi_of_r,
                    xi_target,
                    r_lo,
                    r_hi,
                    node=j,
                    xtol=REFINED_XTOL if self._refined else RADIUS_XTOL,
                )
            # Zero-width cells divide by zero in the gradient operators, so two
            # nodes clamped to the same endpoint must fail here.
            if np.any(np.diff(basic_coordinates[:, 0]) <= 0.0):
                raise ValueError(
                    'Non-monotonic basic mesh after mass-coordinate solve '
                    '(duplicate node radii): nodes clamped to the same bracket end, '
                    'or an EOS mass integral that does not increase with radius; '
                    'check the structure profile.'
                )
            logger.debug('Basic mass coordinates (uniform) = %s', basic_mass_coordinates)
            logger.debug('Basic spatial coordinates (non-uniform) = %s', basic_coordinates)
        else:
            r_in, r_out = self.settings.inner_radius, self.settings.outer_radius
            if self._cmb_cell:
                self._cmb_fallback(
                    self._cmb_cell / (r_out - r_in),
                    lambda: float(initial_spatial[1, 0] - initial_spatial[0, 0]),
                )
            if self._refined:
                n = self.settings.number_of_nodes
                if self._uniform_top:
                    last = 1.0 / (n - 1)
                    self._top_cell_target = (r_out - r_in) / (n - 1)
                else:
                    last = self.settings.surface_cell_thickness / (r_out - r_in)
                initial_spatial = r_in + (r_out - r_in) * self._refined_unit_grid(
                    self._cmb_cell / (r_out - r_in), last
                ).reshape(-1, 1)
                initial_spatial[[0, -1], 0] = r_in, r_out
            basic_coordinates = initial_spatial
            basic_mass_coordinates = initial_spatial

        if self._refined:
            self._check_refined_radii(basic_coordinates[:, 0])

        self.basic: FixedMesh = FixedMesh(
            self.settings,
            basic_coordinates,
            basic_mass_coordinates,
            np.max(basic_coordinates),
            np.min(basic_coordinates),
        )
        # Refresh basic pressure and density from the final basic radii, which
        # differ from initial_spatial once the mass-coordinate solve has run.
        # The density refresh keeps get_dxidr_basic consistent with the mesh.
        self.eos.set_basic_pressure(self.basic.radii)
        self.eos.set_basic_density(self.basic.radii)

        # STEP 2: Set up the staggered mesh
        staggered_mass_coordinates: npt.NDArray = (
            self.basic.mass_radii[:-1] + 0.5 * self.basic.delta_mesh
        )
        if parameters.mesh.mass_coordinates or self._refined:
            self.eos.set_staggered_effective_density(self.basic.radii)
        mixed = parameters.phase_mixed
        self._const_rho: float | None = mixed.const_rho if mixed.const_properties else None
        self.silicate_fraction: npt.NDArray = self.eos.get_silicate_fraction(self.basic.radii)
        if parameters.mesh.mass_coordinates:
            rb = self.basic.radii[:, 0]
            staggered_coordinates = np.array(
                [
                    _radius_for_mass_coordinate(
                        _xi_of_r, float(xi), rb[i], rb[i + 1], node=f'staggered {i}'
                    )
                    for i, xi in enumerate(staggered_mass_coordinates[:, 0])
                ]
            ).reshape(-1, 1)
        else:
            staggered_coordinates = staggered_mass_coordinates
        self.staggered: FixedMesh = FixedMesh(
            self.settings,
            staggered_coordinates,
            staggered_mass_coordinates,
            self.basic.outer_boundary,
            self.basic.inner_boundary,
        )
        self.eos.set_staggered_pressure(self.staggered.radii)

        # STEP 3: Set up the transform matrices
        if parameters.mesh.mass_coordinates:
            self._dxidr: npt.NDArray = self.get_dxidr_basic()
        else:
            self._dxidr: npt.NDArray = np.ones_like(self.basic.radii)
        self._d_dr_transform: npt.NDArray = self._get_d_dr_transform_matrix()
        self._quantity_transform: npt.NDArray = self._get_quantity_transform_matrix()
        bc = getattr(parameters, 'boundary_conditions', None)
        self.top_node = getattr(bc, 'top_node', 'linear')
        check_top_node(self.top_node, getattr(bc, 'core_bc', None))
        self.top_bounds = (-np.inf, np.inf)

    @property
    def dxidr(self) -> npt.NDArray:
        """dxi/dr at basic nodes"""
        return self._dxidr

    @property
    def staggered_effective_density(self) -> npt.NDArray:
        """Mass over volume of each cell [kg/m^3], from the structure density profile; with
        ``phase_mixed.const_properties`` it is ``const_rho``."""
        density = self.eos.staggered_effective_density
        return density if self._const_rho is None else np.full_like(density, self._const_rho)

    @cached_property
    def basic_pressure(self) -> npt.NDArray:
        return self.eos.basic_pressure

    @cached_property
    def staggered_pressure(self) -> npt.NDArray:
        return self.eos.staggered_pressure

    def get_planet_density(self, basic_coordinates: npt.NDArray) -> float:
        """Computes the mantle average density for mass-coordinate mapping.

        Matches SPIDER's ``EOSAdamsWilliamson_GetMassCoordinateAverageRho``
        (eos_adamswilliamson.c:249-267): the average density is computed
        over the mantle shell only (r_core to r_surface), NOT including
        the core. This ensures the mass-coordinate xi grid maps to the
        same physical radii as SPIDER's Newton-solved mesh.

        The previous implementation used whole-planet density (core +
        mantle) / r_surface^3, which produced ~3% node position offsets
        and cascading 12% pressure / 20% density / 17% flux differences.

        Args:
            Basic spatial coordinates

        Returns:
            Mantle average density (for mass-coordinate normalization)
        """
        r_core = basic_coordinates[0, 0]
        r_surf = basic_coordinates[-1, 0]
        # Use the analytic A-W mass integral (without 4pi, SPIDER
        # convention) for the average density. The discrete sum
        # (rho * delta_r^3) is inconsistent because the 4pi/3
        # factors don't cancel between the volume elements and
        # the effective density definition.
        M_4pi = (
            self.eos.get_mass_within_radii(np.array([[r_surf]]))
            - self.eos.get_mass_within_radii(np.array([[r_core]]))
        ).item()
        M_no4pi = M_4pi / (4.0 * np.pi)
        mantle_volume_no4pi = (np.power(r_surf, 3.0) - np.power(r_core, 3.0)) / 3.0
        mantle_avg_density = M_no4pi / mantle_volume_no4pi
        return float(mantle_avg_density)

    def get_dxidr_basic(self) -> npt.NDArray:
        """Computes dxidr at basic nodes."""

        dxidr = (
            self.eos.basic_density
            / self._planet_density
            * np.power(self.basic.radii, 2.0)
            / np.power(self.basic.mass_radii, 2.0)
        )

        return dxidr

    @property
    def _uniform_top(self) -> bool:
        return self.settings.surface_cell_thickness == UNIFORM_CELL

    @property
    def _refined(self) -> bool:
        """True unless both ends are uniform: a CMB cell of 0 and a surface cell of 0 or
        ``'uniform'``."""
        return bool(self._cmb_cell) or not (
            self._uniform_top or self.settings.surface_cell_thickness == 0
        )

    def _cmb_fallback(self, first: float, uniform_bottom: Callable[[], float]) -> None:
        """Set the CMB cell to 0 (no CMB refinement) when it is at or above the bottom cell of
        the uniform mesh of the mode to ``CMB_FALLBACK_RTOL`` relative: ``first``, the CMB cell
        as a fraction of the coordinate span, against 1/(n - 1) (the test of the stretched
        grid), or the CMB cell against ``uniform_bottom()`` [m]; log that at INFO level. Raise
        ``ValueError`` when a CMB cell that refines the mesh has fewer than 4 nodes."""
        n = self.settings.number_of_nodes
        bottom = uniform_bottom() if n >= 2 else math.inf  # 1 node: no uniform bottom cell
        keep = 1.0 - CMB_FALLBACK_RTOL
        if n >= 2 and (first >= keep / (n - 1) or self._cmb_cell >= keep * bottom):
            logger.info(
                'mesh.cmb_cell_thickness = %.6g m is not below the bottom cell of the uniform '
                'mesh, %.6g m, by more than %g of it: no CMB refinement',
                self._cmb_cell,
                bottom,
                CMB_FALLBACK_RTOL,
            )
            self._cmb_cell = 0.0
        elif n < 4:
            raise ValueError(
                f'mesh.cmb_cell_thickness = {self._cmb_cell} m refines the mesh, which needs '
                f'number_of_nodes >= 4, got {self.settings.number_of_nodes}'
            )

    def _check_refined_radii(self, r) -> None:
        """Raise ``ValueError`` unless the refined basic radii ``r`` [m] increase strictly,
        start and end at the shell radii exactly, and each set end cell has its thickness to
        1e-6 relative, or to 2 ``REFINED_XTOL`` in mass-coordinate mode if that is larger. The
        target of a ``'uniform'`` surface cell is the top cell of the uniform mesh of the mode."""
        r_inner, r_outer = self.settings.inner_radius, self.settings.outer_radius
        # brentq places a solved node to REFINED_XTOL; an end cell holds twice that.
        atol = 2 * REFINED_XTOL if self.settings.mass_coordinates else 0.0
        d = np.diff(r)
        bad = [] if np.all(d > 0.0) else ['the radii are not strictly increasing']
        if (r[0], r[-1]) != (r_inner, r_outer):
            bad.append(
                f'the end radii {r[0]!r}, {r[-1]!r} m are not {r_inner!r}, {r_outer!r} m'
            )
        for name, cell in (('cmb_cell_thickness', d[0]), ('surface_cell_thickness', d[-1])):
            target = (
                self._cmb_cell if name == 'cmb_cell_thickness' else getattr(self.settings, name)
            )
            label = f'{target} m'
            if target == UNIFORM_CELL:
                target = self._top_cell_target
                label = f'{UNIFORM_CELL} ({target} m)'
            if target and not abs(cell - target) <= max(atol, 1e-6 * target):
                bad.append(f'mesh.{name} = {label} gives an end cell of {cell} m')
        k_s, st = self.settings.adiabatic_bulk_modulus, self.settings
        if bad and st.mass_coordinates and st.eos_method == 1 and k_s >= AW_CANCELLATION_K_S:
            bad.append(
                f'likely cause: adiabatic_bulk_modulus = {k_s:.3g} Pa is at or above '
                f'{AW_CANCELLATION_K_S:.0e} Pa, where the Adams-Williamson mass integral '
                'cancels to round-off and moves the solved nodes'
            )
        if bad:
            raise ValueError(
                'refined mesh: '
                + '; '.join(bad)
                + '; mesh.cmb_cell_thickness = 0 and mesh.surface_cell_thickness = 0 give the '
                'uniform mesh of the mode'
            )

    def _refined_unit_grid(self, first: float, last: float) -> npt.NDArray:
        """Stretched unit grid for ``mesh.cmb_cell_thickness`` and
        ``mesh.surface_cell_thickness``, as fractions of the coordinate span."""
        try:
            return stretched_unit_grid(self.settings.number_of_nodes, first, last)
        except (ValueError, RuntimeError) as exc:  # RuntimeError: a brentq without convergence
            top = self.settings.surface_cell_thickness
            top = top if top == UNIFORM_CELL else f'{top} m'
            raise ValueError(
                f'mesh.cmb_cell_thickness = {self._cmb_cell} m and '
                f'mesh.surface_cell_thickness = {top} '
                f'give no refined grid of {self.settings.number_of_nodes} nodes: {exc}'
            ) from exc

    def get_constant_spacing(self) -> npt.NDArray:
        """Constant radius spacing across the mantle

        Returns:
            Radii with constant spacing as a column vector
        """
        radii: npt.NDArray = np.linspace(
            self.settings.inner_radius,
            self.settings.outer_radius,
            self.settings.number_of_nodes,
        )
        radii = np.atleast_2d(radii).T

        return radii

    def _get_d_dr_transform_matrix(self) -> npt.NDArray:
        """Transform matrix for determining d/dr of a staggered quantity on the basic mesh.

        An end row extrapolates linearly the two nearest interior differences, each sampled at
        the midpoint of its two staggered nodes, so it is exact for a quadratic quantity.

        Returns:
            The transform matrix
        """
        transform: npt.NDArray = np.zeros(
            (self.basic.number_of_nodes, self.staggered.number_of_nodes)
        )
        transform[1:-1, :-1] += np.diagflat(-1 / self.staggered.delta_mesh)  # k=0 diagonal
        transform[1:-1:, 1:] += np.diagflat(1 / self.staggered.delta_mesh)  # k=1 diagonal

        # End rows set the initial end values of dS/dr in gradient mode; the flux computations
        # replace them with the adjacent interior gradient or a boundary state variable. The
        # ratio is (end node to first midpoint) over (first to second midpoint).
        db = np.ravel(self.basic.delta_mesh)
        inner_delta_ratio = (3 * db[0] + db[1]) / (db[0] + 2 * db[1] + db[2])
        transform[0, 0] = -(inner_delta_ratio + 1) / self.staggered.delta_mesh[0].item()
        transform[0, 1] = (inner_delta_ratio + 1) / self.staggered.delta_mesh[0].item()
        transform[0, 1] += inner_delta_ratio / self.staggered.delta_mesh[1].item()
        transform[0, 2] = -inner_delta_ratio / self.staggered.delta_mesh[1].item()
        outer_delta_ratio = (3 * db[-1] + db[-2]) / (db[-1] + 2 * db[-2] + db[-3])
        transform[-1, -1] = (outer_delta_ratio + 1) / self.staggered.delta_mesh[-1].item()
        transform[-1, -2] = -(outer_delta_ratio + 1) / self.staggered.delta_mesh[-1].item()
        transform[-1, -2] -= outer_delta_ratio / self.staggered.delta_mesh[-2].item()
        transform[-1, -3] = outer_delta_ratio / self.staggered.delta_mesh[-2].item()

        # Scale the transform matrix by dxi/dr at basic nodes
        for i in range(self.settings.number_of_nodes - 1):
            transform[:, i] *= self._dxidr[:, 0]
        logger.debug('_d_dr_transform_matrix = %s', transform)

        return transform

    def d_dr_at_basic_nodes(self, staggered_quantity: npt.NDArray) -> npt.NDArray:
        """Determines d/dr at the basic nodes of a quantity defined at the staggered nodes.

        Args:
            staggered_quantity: A quantity defined at the staggered nodes.

        Returns:
            d/dr at the basic nodes
        """
        return self._d_dr_transform.dot(staggered_quantity)

    def _get_quantity_transform_matrix(self) -> npt.NDArray:
        """A transform matrix for mapping quantities on the staggered mesh to the basic mesh.

        Uses backward and forward differences at the inner and outer radius, respectively, to
        obtain the quantity values of the basic nodes at the innermost and outermost nodes.
        When using temperature boundary conditions, values at outer boundaries will be overwritten.
        When using flux boundary conditions, values at outer boundaries will be used to provide
        estimate of individual components of heat fluxes though the total heat flux is imposed.

        Returns:
            The transform matrix
        """
        transform: npt.NDArray = np.zeros(
            (self.basic.number_of_nodes, self.staggered.number_of_nodes)
        )
        mesh_ratio: npt.NDArray = self.basic.delta_mesh[:-1] / self.staggered.delta_mesh
        transform[1:-1, :-1] += np.diagflat(1 - 0.5 * mesh_ratio)  # k=0 diagonal
        transform[1:-1:, 1:] += np.diagflat(0.5 * mesh_ratio)  # k=1 diagonal
        # Backward difference at inner radius
        transform[0, :2] = np.array([1 + 0.5 * mesh_ratio[0], -0.5 * mesh_ratio[0]]).flatten()
        # Forward difference at outer radius
        mesh_ratio_outer: npt.NDArray = (
            self.basic.delta_mesh[-1] / self.staggered.delta_mesh[-1]
        )
        transform[-1, -2:] = np.array(
            [-0.5 * mesh_ratio_outer, 1 + 0.5 * mesh_ratio_outer]
        ).flatten()
        logger.debug('_quantity_transform_matrix = %s', transform)

        return transform

    def quantity_at_basic_nodes(self, staggered_quantity: npt.NDArray) -> npt.NDArray:
        """Determines a quantity at the basic nodes that is defined at the staggered nodes.

        Uses backward and forward differences at the inner and outer radius, respectively, to
        obtain the quantity values of the basic nodes at the innermost and outermost nodes.
        When using temperature boundary conditions, values at outer boundaries will be overwritten.
        When using flux boundary conditions, values at outer boundaries will be used to provide
        estimate of individual components of heat fluxes though the total heat flux is imposed.

        Args:
            staggered_quantity: A quantity defined at the staggered nodes

        Returns:
            The quantity at the basic nodes
        """
        return self._quantity_transform.dot(staggered_quantity)

    @property
    def top_ratio(self) -> float:
        """Basic over staggered spacing of the outer cell (the outer row of the transform)."""
        return float(-2.0 * self._quantity_transform[-1, -2])

    def entropy_at_basic_nodes(self, S: npt.NDArray) -> npt.NDArray:
        """Entropy at the basic nodes, with the top node from ``top_node_entropy`` when limited.

        Raises
        ------
        RuntimeError
            When a limited node with finite cells is not between the top cell and the linear
            node, or leaves the table with the top cell in it and is not the linear node within
            4 ulp of the table.
        """
        S = np.ravel(S)
        S_basic = self.quantity_at_basic_nodes(S)
        if self.top_node == 'limited':
            lo, hi = self.top_bounds
            node = float(top_node_entropy(S, self.top_ratio, lo, hi, linear=S_basic[-1]))
            ends = sorted((S[-1], S_basic[-1]))
            tol = 1e-12 * max(abs(ends[0]), abs(ends[1]), 1.0)
            # the linear row may lie outside by rounding: 4 ulp, 2 measured at ratio < 2
            near = min(node - lo, hi - node) >= -4 * np.spacing(abs(node))
            if np.isfinite(S_basic[-1]) and not (
                ends[0] - tol <= node <= ends[1] + tol
                and (
                    not lo <= S[-1] <= hi or lo <= node <= hi or (node == S_basic[-1] and near)
                )
            ):
                raise RuntimeError(
                    f'limited top node {node!r} is outside [{ends[0]!r}, {ends[1]!r}] (top cell, '
                    f'linear node) or the table [{lo!r}, {hi!r}] that holds the top cell'
                )
            S_basic[-1] = node
        return S_basic

    def quantity_at_staggered_nodes(self, basic_quantity: npt.NDArray) -> npt.NDArray:
        """Determines a quantity at the staggered nodes that is defined at the basic nodes.

        Staggered nodes are always located at cell centers, whatever the mesh.

        Args:
            basic_quantity: A quantity defined at the basic nodes

        Returns:
            The quantity at the staggered nodes
        """
        return 0.5 * (basic_quantity[:-1, ...] + basic_quantity[1:, ...])

    def volume_average(self, staggered_quantity: npt.NDArray) -> float:
        return np.dot(staggered_quantity.T, self.basic.volume).item() / self.basic.total_volume
