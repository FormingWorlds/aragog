"""Boundary condition configuration."""

from __future__ import annotations

import logging
import math
import numbers

import attrs

from aragog.surface_lid import LID_DELTA_FLOOR

logger: logging.Logger = logging.getLogger('fwl.' + __name__)

CORE_BC_MODES = ('quasi_steady', 'energy_balance', 'gradient', 'bower2018', 'core_module')
TOP_NODE_MODES = ('linear', 'limited')


def check_top_node(top_node, core_bc: str | None = None) -> None:
    """Refuse a ``top_node`` that is not one of ``TOP_NODE_MODES``, and ``'limited'`` on the
    ``'gradient'`` core, whose basic entropies come from its own state.

    Raises
    ------
    ValueError
        Naming the value and the modes.
    """
    if not isinstance(top_node, str) or top_node not in TOP_NODE_MODES:
        raise ValueError(f'unknown top_node {top_node!r}; the modes are {TOP_NODE_MODES}')
    if top_node == 'limited' and core_bc == 'gradient':
        raise ValueError("top_node = 'limited' is not available on core_bc = 'gradient'")


def _check_top_node_pair(instance, attribute, value) -> None:
    """Check ``top_node`` against ``core_bc`` at construction and on assignment of either."""
    if attribute.name == 'top_node':
        check_top_node(value, instance.core_bc)
    else:
        check_top_node(instance.top_node, value)


def _is_real(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def check_lid_supply(enabled, retention, mush) -> None:
    """Check the lid supply switch and the fraction of crystals retained on the lid.

    Raises
    ------
    ValueError
        For a non-Boolean switch, a fraction outside [0, 1] or a missing mush base.
    """
    if not isinstance(enabled, bool):
        raise ValueError(f'lid_base_supply must be true or false, got {enabled!r}')
    if not _is_real(retention) or not 0 <= retention <= 1:
        raise ValueError(f'lid_crystal_retention must be a number in [0, 1], got {retention!r}')
    if enabled and not mush:
        raise ValueError('lid_base_supply needs lid_mush_base = true')


def check_lid_mush_base(lid_mush_base, subgrid_lid) -> None:
    """Refuse a ``lid_mush_base`` that is not a bool, or that is on without the lid.

    Raises
    ------
    ValueError
        For another type, or for ``lid_mush_base`` without ``subgrid_lid``.
    """
    if not isinstance(lid_mush_base, bool):
        raise ValueError(f'lid_mush_base must be true or false, got {lid_mush_base!r}')
    if lid_mush_base and not subgrid_lid:
        raise ValueError('lid_mush_base needs subgrid_lid = true')


OPEN_PART_FIELDS = (
    'open_lid_flux',
    'open_surface_slope',
    'open_skin_conductance',
    'open_lid_conductance',
)
# the bound of each field: None any sign, '>= 0' or '> 0'
_OPEN_PART_BOUNDS = (None, '>= 0', '> 0', '>= 0')


def check_open_part(open_part, outer_boundary_condition, lid_mush_base) -> None:
    """Refuse the open-part fields of a live lid unless they are all None, or all finite in
    their range and on the prescribed flux boundary with the mush base.

    Parameters
    ----------
    open_part : tuple
        ``(open_lid_flux, open_surface_slope, open_skin_conductance, open_lid_conductance)``:
        the lid flux ``L`` of the call balance [W/m^2] (any sign), the slope ``F'`` of the
        atmosphere flux with the surface temperature [W/m^2/K] (0 or above), the skin
        conductance ``G`` of the open surface [W/m^2/K] (above 0) and the lid conductance
        ``G_l`` [W/m^2/K] (0 or above).
    outer_boundary_condition : int
        The outer boundary mode; the fields need 4.
    lid_mush_base : bool
        The fields need the mush base.

    Raises
    ------
    ValueError
        Naming the field and its value, the missing fields of a partial set, or the boundary.
    """
    for name, bound, value in zip(OPEN_PART_FIELDS, _OPEN_PART_BOUNDS, open_part, strict=True):
        if value is None:
            continue
        ok = _is_real(value) and math.isfinite(value)
        ok = ok and (bound is None or (value >= 0 if bound == '>= 0' else value > 0))
        if not ok:
            rule = 'a finite number' + ('' if bound is None else f' {bound}')
            raise ValueError(f'{name} must be {rule}, got {value!r}')
    unset = [n for n, v in zip(OPEN_PART_FIELDS, open_part, strict=True) if v is None]
    if len(unset) == len(OPEN_PART_FIELDS):
        return
    if unset:
        raise ValueError(
            f'the open-part fields {", ".join(OPEN_PART_FIELDS)} are set together; '
            f'missing {", ".join(unset)}'
        )
    if outer_boundary_condition != 4 or not lid_mush_base:
        raise ValueError(
            f'{", ".join(OPEN_PART_FIELDS)} need outer_boundary_condition = 4 and '
            f'lid_mush_base = true, got {outer_boundary_condition} and {lid_mush_base}'
        )


def open_part_of(settings) -> tuple:
    """The open-part fields ``(L, F', G, G_l)`` of a boundary settings object, in the order
    of ``OPEN_PART_FIELDS``; a field the object lacks reads None."""
    return tuple(getattr(settings, name, None) for name in OPEN_PART_FIELDS)


def held_lid_surface(outer_boundary_condition, lid_mush_base, surface_temperature):
    """Surface temperature [K] at which the lid is held through a call, or None: the
    ``surface_temperature`` with the prescribed flux boundary and the mush base."""
    if outer_boundary_condition == 4 and lid_mush_base:
        return surface_temperature
    return None


def check_lid_surface_flux_cap(value, outer_boundary_condition, lid_mush_base, T_held) -> None:
    """Refuse a ``lid_surface_flux_cap`` that is not None or a finite number above 0, or one
    without the held lid surface.

    Raises
    ------
    ValueError
        For another value, or for a cap without ``outer_boundary_condition = 4``,
        ``lid_mush_base`` and ``surface_temperature``.
    """
    if value is None:
        return
    if not _is_real(value) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'lid_surface_flux_cap must be a finite number > 0, got {value!r}')
    if outer_boundary_condition != 4 or not lid_mush_base or T_held is None:
        raise ValueError(
            'lid_surface_flux_cap needs outer_boundary_condition = 4, lid_mush_base = true and '
            f'surface_temperature, got {outer_boundary_condition}, {lid_mush_base} and '
            f'{T_held}'
        )


def check_lid_surface_flux_slope(value, cap) -> None:
    """Refuse a ``lid_surface_flux_slope`` that is not None or a finite number of 0 or above,
    or one without ``lid_surface_flux_cap``.

    Raises
    ------
    ValueError
        For another value, or for a slope without a cap.
    """
    if value is None:
        return
    if not _is_real(value) or not math.isfinite(value) or value < 0:
        raise ValueError(f'lid_surface_flux_slope must be a finite number >= 0, got {value!r}')
    if cap is None:
        raise ValueError('lid_surface_flux_slope needs lid_surface_flux_cap')


def check_surface_temperature(value) -> None:
    """Refuse a ``surface_temperature`` that is not None or a finite number above 0.

    Raises
    ------
    ValueError
        Naming the field and the value.
    """
    if value is None:
        return
    if not _is_real(value) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'surface_temperature must be a finite number > 0, got {value!r}')


def check_atmosphere_reference(slope, temperature) -> None:
    """Require the atmosphere reference [K] for a positive flux slope [W/m²/K]."""
    if slope is not None and slope > 0 and temperature is None:
        raise ValueError('A positive open_surface_slope requires surface_temperature')


def check_open_surface_range(value, open_part) -> None:
    """Refuse an ``open_surface_range`` that is not None or a pair of finite numbers above 0,
    the first below 1, or one without the open-part fields and the reference temperature
    (``open_part`` false).

    Raises
    ------
    ValueError
        Naming the field and the value, or the missing fields.
    """
    if value is None:
        return
    pair = isinstance(value, (tuple, list)) and len(value) == 2
    if not pair or not all(_is_real(v) and 0.0 < v < math.inf for v in value) or value[0] >= 1:
        raise ValueError(
            'open_surface_range must be 2 finite numbers > 0, the largest cooling (below 1) and '
            f'warming relative to surface_temperature, got {value!r}'
        )
    if not open_part:
        raise ValueError(
            'open_surface_range needs the open-part fields and surface_temperature'
        )


def check_lid_surface(
    outer_boundary_condition,
    lid_mush_base,
    surface_temperature,
    cap,
    slope,
    open_part=(None, None, None, None),
    surface_range=None,
) -> None:
    """Run the checks of the held lid surface (flux cap and flux slope) and of the open-part
    fields (:func:`check_open_part`, :func:`check_open_surface_range`); the held surface is
    :func:`held_lid_surface`."""
    T_held = held_lid_surface(outer_boundary_condition, lid_mush_base, surface_temperature)
    check_lid_surface_flux_cap(cap, outer_boundary_condition, lid_mush_base, T_held)
    check_lid_surface_flux_slope(slope, cap)
    check_open_part(open_part, outer_boundary_condition, lid_mush_base)
    check_atmosphere_reference(open_part[1], T_held)
    check_open_surface_range(surface_range, open_part[0] is not None and T_held is not None)


def check_subgrid_lid(
    subgrid_lid,
    lid_delta_on,
    lid_delta_lo,
    lid_handover_cells,
    lid_ra_crit,
    outer_boundary_condition: int,
    core_bc: str,
    param_utbl: bool,
    lid_mush_base: bool = False,
) -> None:
    """Refuse invalid sub-grid lid settings, and the lid on an unsupported boundary setup.

    ``subgrid_lid`` must be a bool; ``lid_delta_on`` [m] and ``lid_ra_crit`` finite and
    positive; ``lid_delta_lo`` [m] None or finite with ``0 < lid_delta_lo < lid_delta_on``;
    ``lid_handover_cells`` an integer of at least 1. With the lid on, the outer boundary must
    be the grey body (1) or the fixed surface temperature (5), or the prescribed flux (4) with
    ``lid_mush_base``, the core boundary neither
    ``'gradient'`` nor ``'bower2018'``, and ``param_utbl`` off, because the lid replaces the
    surface flux the correction acts on. The check against the top-cell width needs the mesh
    and runs at solver setup.

    Raises
    ------
    ValueError
        Naming the field and the value.
    """
    if not isinstance(subgrid_lid, bool):
        raise ValueError(f'subgrid_lid must be true or false, got {subgrid_lid!r}')
    for name, value in (('lid_delta_on', lid_delta_on), ('lid_ra_crit', lid_ra_crit)):
        if not _is_real(value) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be a finite number > 0, got {value!r}')
    if lid_delta_lo is not None and (
        not _is_real(lid_delta_lo)
        or not math.isfinite(lid_delta_lo)
        or not 0 < lid_delta_lo < lid_delta_on
    ):
        raise ValueError(
            f'lid_delta_lo must be a finite number in (0, lid_delta_on = {lid_delta_on!r}), '
            f'got {lid_delta_lo!r}'
        )
    lo = 0.5 * lid_delta_on if lid_delta_lo is None else lid_delta_lo
    if subgrid_lid and lo < LID_DELTA_FLOOR:
        raise ValueError(
            f'lid_delta_lo must be at least {LID_DELTA_FLOOR:g} m, the floor of the lid '
            f'conduction, got {lo:.6g} m (default lid_delta_on / 2)'
        )
    if not isinstance(lid_handover_cells, numbers.Integral) or isinstance(
        lid_handover_cells, bool
    ):
        raise ValueError(f'lid_handover_cells must be an integer, got {lid_handover_cells!r}')
    if lid_handover_cells < 1:
        raise ValueError(f'lid_handover_cells must be >= 1, got {lid_handover_cells!r}')
    if (
        subgrid_lid
        and outer_boundary_condition not in (1, 5)
        and not (lid_mush_base and outer_boundary_condition == 4)
    ):
        raise ValueError(
            'subgrid_lid needs outer_boundary_condition = 1 or 5, or 4 with lid_mush_base = true, '
            f'got {outer_boundary_condition}'
        )
    if subgrid_lid and core_bc in ('gradient', 'bower2018'):
        raise ValueError(f'subgrid_lid is not available on core_bc = {core_bc!r}')
    if subgrid_lid and param_utbl:
        raise ValueError('subgrid_lid replaces the surface flux that param_utbl corrects')


def check_core_bc(core_bc: str, inner_boundary_condition: int, core_module_params) -> None:
    """Refuse an unknown ``core_bc``, and for ``'core_module'`` an inner boundary condition
    other than core cooling (1) or ``core_module_params`` the core module refuses.

    Raises
    ------
    ValueError
        Naming the unknown mode, the inner boundary condition, or the refused parameter.
    """
    if core_bc not in CORE_BC_MODES:
        raise ValueError(f'unknown core_bc {core_bc!r}; the modes are {CORE_BC_MODES}')
    if core_bc == 'core_module':
        if inner_boundary_condition != 1:
            raise ValueError(
                "core_bc = 'core_module' needs inner_boundary_condition = 1, got "
                f'{inner_boundary_condition}'
            )
        from aragog.core.module import split_core_module_params

        split_core_module_params(core_module_params)


@attrs.define
class BoundaryConfig:
    """Boundary condition parameters.

    Attributes
    ----------
    outer_boundary_condition : int
        1: Grey-body, 2: Zahnle, 3: Atmodeller, 4: Prescribed flux, 5: Prescribed T
    outer_boundary_value : float
        Value for outer BC (flux in W/m^2 or T in K, depending on type).
    inner_boundary_condition : int
        1: Core cooling, 2: Prescribed flux, 3: Prescribed T
    inner_boundary_value : float
        Value for inner BC.
    emissivity : float
        Surface emissivity for grey-body BC.
    equilibrium_temperature : float
        Equilibrium temperature for grey-body BC [K].
    core_heat_capacity : float
        Core heat capacity [J/(kg K)]. Not used with ``core_bc = 'core_module'``.
    tfac_core_avg : float
        Core adiabat correction factor (Bower+2018).
    param_utbl : bool
        Enable upper thermal boundary layer parameterization.
    param_utbl_const : float
        UTBL constant.
    core_bc : str
        Core boundary formulation for ``inner_boundary_condition = 1``:
        'quasi_steady' (alpha-factor heat-flux partition between the bottom
        cell and the core by heat-capacity ratio; state length N; stable but
        underestimates the CMB heat loss against a SPIDER-parity reference),
        'energy_balance' (default, the PROTEUS production path: SPIDER-parity
        BC with the CMB entropy gradient as an extra state, integrated by
        the balance of SPIDER's ``bc.c:76-131`` in Aragog's radius (dr > 0, the spacing of
        the 2 lowest basic nodes; dSdt_s[0] the entropy rate of the bottom cell)
        d/dt(dSdr_cmb) = (2/dr) (dSdt_s[0] + (F_cmb area_cmb - E_core) fac_cmb), E_core = 0,
        fac_cmb = cp_cmb / (cp_core T_cmb tfac M_core), cp_cmb = T_cmb (dS/dT)_P of the
        node's phase blend; state length N+1),
        'gradient' (entropy gradient as the primary state, S rebuilt by
        integration from the surface; state length N+2),
        'bower2018' (T_core as a state with F_cmb from conduction across the
        bottom half cell, orders of magnitude below the true heat loss;
        parity testing only) or 'core_module' (the aragog.core evolution
        budget with dSdr_cmb and T_core as states; state length N+2).
        Standalone callers that want the alpha-factor behaviour set
        'quasi_steady' explicitly.
    top_node : str
        Entropy of the top basic node: 'linear' (default) extrapolates the top 2 cells; 'limited'
        reduces that half step smoothly near the lower table edge, so the node rises with the top
        cell and stays in the table (``aragog.mesh.top_node_entropy``; not on the 'gradient' core,
        checked also on assignment). In both modes a top cell above the entropy of the cell below
        it is its own top node.
    subgrid_lid : bool
        Carry a conductive lid thinner than the top cell as two extra states (thickness and
        energy per area); ``aragog.surface_lid``. Off by default.
    lid_delta_on : float
        Quasi-steady crust thickness [m] above which the lid acts; a thinner crust is left to
        the mesh. Must stay below 0.8 of the top-cell width (checked at solver setup).
    lid_delta_lo : float or None
        Thickness [m] of the hidden (phantom) lid and of the melt-back stop; None gives
        ``lid_delta_on / 2``.
    lid_handover_cells : int
        With ``phase_solid.rheology`` on and ``stress_closure_mode = 'lid'``, the lid hands
        over to the mesh when the lid-base isotherm reaches the face below this many top cells.
        Without the rheology the lid hands over when the top cell cools to its solidus, and the
        hand-over does not use this field; with another closure or with ``lid_mush_base`` the lid
        never hands over.
    lid_ra_crit : float
        Critical Rayleigh number of the boundary-layer flux under the lid [-].
    lid_mush_base : bool
        With solid rheology the base lies at the solidus over melt. The lid occupies at most
        0.8 of the top cell. Solid cells below it conduct heat to the crystallisation front.
        By default the mush supplies the floor flux plus the boundary-layer flux.
        Requires entropy EOS tables and, unless the supply law is on, ``kappah_floor > 0``.
        Off by default.
    lid_base_supply : bool
        Use conduction along the solidus, convection and the supply of rising melt.
        Requires ``lid_mush_base``, gravitational separation and melt viscosity for drag.
    lid_crystal_retention : float
        Fraction in [0, 1] of the crystals that stay on the lid. The default is 1.
    lid_surface_flux_cap : float or None
        With the held lid surface (``surface_temperature`` below): the largest surface flux of the lid [W/m^2], the flux
        that the atmosphere gave the lid at that surface; the caller sets it between calls.
        Above it the lid carries the cap, at a surface warmer than the held one. None: no cap.
    lid_surface_flux_slope : float or None
        With ``lid_surface_flux_cap``: the slope ``F'`` [W/m^2/K] of the atmosphere flux with the
        surface temperature. Above the cap the lid then carries ``C + F' (T_s - T_held)``, the flux
        the atmosphere gives at the warmer surface to first order. None or 0: the cap alone.
    open_lid_flux, open_surface_slope, open_skin_conductance, open_lid_conductance : float or None
        Set all four fields together for a flux boundary with a mush base. The row
        gives the lid flux [W/m²], the atmosphere slope [W/m²/K], the skin conductance
        [W/m²/K] and the lid conductance [W/m²/K]. The slope and lid conductance are
        nonnegative. The skin conductance is positive. Each evaluation computes the
        current lid flux and conductance from its profile. The exposed melt supplies
        ``(1 - w) G (max(T_node, T_b) - T_s)`` per total area at the common surface
        temperature. Without these fields its share is ``(1 - w)`` times the flux value.
    open_surface_range : tuple of float or None
        With the four fields: the largest cooling and warming of the surface in a call, relative
        to ``surface_temperature`` [1]. The call ends early at the first of the two, because the
        atmosphere flux is a straight line in the temperature only near its reference. None: no
        limit.
    surface_temperature : float or None
        Reference temperature [K] for the atmosphere flux. A positive slope requires
        this temperature. Without the four fields a mush lid under a flux boundary
        conducts to this temperature when given.
        ``core_bc = 'core_module'`` takes the contrast across the shell of Thiriet et
        al. (2019) eq. 3 from the core to this surface, in any outer boundary mode except 5,
        which has its own surface temperature. None: the top cell's temperature stands in.
    """

    outer_boundary_condition: int
    outer_boundary_value: float
    inner_boundary_condition: int
    inner_boundary_value: float
    emissivity: float
    equilibrium_temperature: float
    core_heat_capacity: float
    tfac_core_avg: float = 1.147
    param_utbl: bool = False
    param_utbl_const: float = 1.0e-7
    # Core boundary mode for inner_boundary_condition = 1 (see the class docstring).
    core_bc: str = attrs.field(default='energy_balance', validator=_check_top_node_pair)
    # Flat parameter dict for core_bc='core_module'; keys documented in
    # aragog.core.module.build_core_module_budget (plus 'q_radio' [W] and 'ra_crit_cmb').
    core_module_params: dict | None = None
    top_node: str = attrs.field(default='linear', validator=_check_top_node_pair)
    subgrid_lid: bool = False
    lid_delta_on: float = 1.0
    lid_delta_lo: float | None = None
    lid_handover_cells: int = 3
    lid_ra_crit: float = 450.0
    lid_mush_base: bool = False
    lid_base_supply: bool = False
    lid_crystal_retention: float = 1.0
    lid_surface_flux_cap: float | None = None
    lid_surface_flux_slope: float | None = None
    surface_temperature: float | None = None
    open_lid_flux: float | None = None
    open_surface_slope: float | None = None
    open_skin_conductance: float | None = None
    open_lid_conductance: float | None = None
    open_surface_range: tuple[float, float] | None = None

    def __attrs_post_init__(self) -> None:
        check_core_bc(self.core_bc, self.inner_boundary_condition, self.core_module_params)
        check_surface_temperature(self.surface_temperature)
        check_lid_mush_base(self.lid_mush_base, self.subgrid_lid)
        check_lid_supply(self.lid_base_supply, self.lid_crystal_retention, self.lid_mush_base)
        check_lid_surface(
            self.outer_boundary_condition,
            self.lid_mush_base,
            self.surface_temperature,
            self.lid_surface_flux_cap,
            self.lid_surface_flux_slope,
            open_part_of(self),
            self.open_surface_range,
        )
        check_subgrid_lid(
            self.subgrid_lid,
            self.lid_delta_on,
            self.lid_delta_lo,
            self.lid_handover_cells,
            self.lid_ra_crit,
            self.outer_boundary_condition,
            self.core_bc,
            self.param_utbl,
            lid_mush_base=self.lid_mush_base,
        )
