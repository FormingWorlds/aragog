"""Parses the configuration file and stores the parameters.

All quantities are stored in SI units (with time in years where the
field name carries a ``_years`` suffix). Aragog's solver applies its
own internal nondimensionalisation around the integrator (see
``aragog.jax.nondim`` and ``EntropySolver._S_ref``/``_t_ref_yr``);
nothing in the config layer rescales user-supplied values.

Configuration files containing a ``[scalings]`` section are
strict-rejected at load time. Remove the section.
"""

from __future__ import annotations

import logging
import os
import re
import tomllib  # noqa: F401
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from numbers import Real
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from typed_configparser import ConfigParser

from aragog.config.boundary import (
    check_core_bc,
    check_lid_mush_base,
    check_lid_surface,
    check_subgrid_lid,
    check_surface_flux_slope,
    check_surface_temperature,
    check_top_node,
    open_part_of,
)
from aragog.config.energy import (
    CONVECTIVE_THRESHOLD_DEFAULT,
    EOS_FLOOR_MARGIN_DEFAULT,
    MLT_SWITCH_WIDTH_DEFAULT,
    PHASE_BOUNDARY_MAX_STEP_YR,
    check_cmb_transition_levels,
    check_convective_threshold,
    check_eos_floor_margin,
    check_mlt_switch_width,
    check_phase_boundary_max_step_yr,
    check_separation_follows_temperature,
    check_surface_temperature_step_cap,
)
from aragog.config.mesh import UNIFORM_CELL, check_cell_thickness, checked_gas_pressure
from aragog.config.phases import (
    MATPROP_SMOOTH_WIDTH_DEFAULT,
    MUSH_BUOYANCY_DEFAULT,
    SEPARATION_BUOYANCY_DEFAULT,
    SEPARATION_BUOYANCY_MODES,
    SEPARATION_VISCOSITY_DEFAULT,
    SEPARATION_VISCOSITY_MODES,
    check_matprop_smooth_width,
    check_mush_buoyancy,
)
from aragog.config.solver import check_eos_domain_mode, check_eos_domain_tolerance
from aragog.rheology import (
    SolidRheologyParams,
    check_viscosity_ceiling,
    delegate_rheology,
    merge_rheology,
)
from aragog.rheology_melt import MELT_VISCOSITY_DEFAULT, check_melt_viscosity
from aragog.separation import SEPARATION_HEAT_DEFAULT, check_separation_heat

logger: logging.Logger = logging.getLogger('fwl.' + __name__)


# The data file fields the solver loads, as (section, key).
DATA_PATH_FIELDS = (('mesh', 'eos_file'), ('initial_condition', 'init_file'))


def _resolve_data_paths(config_dir, mesh, initial_condition) -> None:
    """Resolve relative ``eos_file`` and ``init_file`` against ``config_dir``, then the CWD.

    A relative path that names a file in ``config_dir`` or else in the working
    directory becomes that absolute path; otherwise it is left as given.
    Absolute paths are unchanged.
    """
    sections = {'mesh': mesh, 'initial_condition': initial_condition}
    for section, name in DATA_PATH_FIELDS:
        path = getattr(sections[section], name)
        if path and not Path(path).is_absolute():
            for d in (Path(config_dir), Path.cwd()):
                if (d / path).is_file():
                    resolved = str((d / path).resolve())
                    setattr(sections[section], name, resolved)
                    logger.info('%s.%s %s resolved to %s', section, name, path, resolved)
                    break


def _get_dataclass_from_section_name() -> dict[str, Any]:
    """Maps the section names in the configuration data to the dataclasses that stores the data."""
    mapping: dict[str, Any] = {
        'solver': _SolverParameters,
        'boundary_conditions': _BoundaryConditionsParameters,
        'mesh': _MeshParameters,
        'energy': _EnergyParameters,
        'initial_condition': _InitialConditionParameters,
        'phase_liquid': _PhaseParameters,
        'phase_solid': _PhaseParameters,
        'phase_mixed': _PhaseMixedParameters,
        # radionuclides are dealt with separately
    }

    return mapping


_LID_SURFACE_RENAMED = (
    'lid_surface_temperature is now surface_temperature; the old name goes in the next release'
)


# the text None values of the INI field parser (typed_configparser), in any case
_INI_NONE = ('none', 'null')


def _ini_none(value):
    """An INI value, or None for a missing value or a text None (:data:`_INI_NONE`)."""
    return None if value is None or value.strip().lower() in _INI_NONE else value


def _old_lid_surface(old, new):
    """``surface_temperature`` of a boundary section that sets the old key
    ``lid_surface_temperature`` to ``old``, with ``new`` the value of ``surface_temperature`` in
    the section or None; an old key of None counts as unset. It warns with a FutureWarning, which
    the default warning filters show once per call site (once for TOML and dict configs, once
    for INI configs), and refuses the 2 names at 2 values."""
    warnings.warn(_LID_SURFACE_RENAMED, FutureWarning, stacklevel=2)
    if old is None:
        return new
    if new is not None and float(new) != float(old):
        raise ValueError(
            f'boundary_conditions sets lid_surface_temperature {old} and surface_temperature '
            f'{new}: set surface_temperature only'
        )
    return old


def _boundary_section(section: dict[str, Any]) -> dict[str, Any]:
    """The boundary section of a TOML file or a dict config, with the old key
    ``lid_surface_temperature`` given as ``surface_temperature`` (:func:`_old_lid_surface`)."""
    if 'lid_surface_temperature' not in section:
        return section
    section = dict(section)
    old = section.pop('lid_surface_temperature')
    section['surface_temperature'] = _old_lid_surface(old, section.get('surface_temperature'))
    return section


@dataclass
class _BoundaryConditionsParameters:
    """Stores parameters in the boundary_conditions section in the configuration data."""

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
    # Core BC mode, threaded from config/boundary.py (modes and state lengths in the
    # BoundaryConfig docstring); 'energy_balance' matches the PROTEUS production path.
    core_bc: str = 'energy_balance'
    # Flat parameter dict for core_bc='core_module'; keys documented in
    # aragog.core.module.build_core_module_budget (plus 'q_radio' [W] and 'ra_crit_cmb').
    core_module_params: dict | None = None
    # Top basic-node entropy, 'linear' or 'limited' (see the BoundaryConfig docstring).
    top_node: str = 'linear'
    # Sub-grid surface lid (see the BoundaryConfig docstring); off by default.
    subgrid_lid: bool = False
    lid_delta_on: float = 1.0
    lid_delta_lo: float | None = None
    lid_handover_cells: int = 3
    lid_ra_crit: float = 450.0
    lid_mush_base: bool = False
    lid_surface_flux_cap: float | None = None
    lid_surface_flux_slope: float | None = None
    # Slope [W/m^2/K] and reference temperature [K] of the surface flux (BoundaryConfig).
    surface_flux_slope: float | None = None
    surface_flux_reference_temperature: float | None = None
    # Surface temperature [K]: core_module shell contrast, and the held lid (BoundaryConfig).
    surface_temperature: float | None = None
    # Open part of the lid on the flux boundary, set together (units in BoundaryConfig).
    open_lid_flux: float | None = None
    open_surface_slope: float | None = None
    open_skin_conductance: float | None = None
    open_lid_conductance: float | None = None

    @property
    def lid_surface_temperature(self) -> float | None:
        """Deprecated name of ``surface_temperature``; it warns. It covers the attribute and the
        key of a config file or a dict config (:func:`_boundary_section`), not a constructor
        keyword."""
        warnings.warn(_LID_SURFACE_RENAMED, DeprecationWarning, stacklevel=2)
        return self.surface_temperature

    @lid_surface_temperature.setter
    def lid_surface_temperature(self, value: float | None) -> None:
        warnings.warn(_LID_SURFACE_RENAMED, DeprecationWarning, stacklevel=2)
        self.surface_temperature = value

    def normalize(self) -> None:
        """Normalise BC values that need post-parse adjustment.

        Replaces what used to be ``scale_attributes`` once
        non-dimensionalisation was removed: the inner/outer dispatch
        still has to zero IBC=1 and zero ``param_utbl_const`` when
        the UTBL correction is disabled, and reject unknown BC codes.

        Must remain idempotent: ``Parameters.__post_init__`` calls
        this method once, but a future caller could legitimately
        invoke it on a bare ``_BoundaryConditionsParameters`` before
        passing it to ``Parameters``. Re-normalising must produce the
        same state. Any future logic added here that mutates a value
        non-idempotently (e.g. multiplying by a factor) needs an
        explicit "already normalised" sentinel to be safe.
        """
        if self.param_utbl:
            # The constant carries dimension [K^2]; with no
            # nondimensionalisation it is left at the user value.
            pass
        else:
            self.param_utbl_const = 0.0
        self._normalize_inner_boundary_condition()
        self._normalize_outer_boundary_condition()
        check_core_bc(self.core_bc, self.inner_boundary_condition, self.core_module_params)
        check_top_node(self.top_node, self.core_bc)
        check_lid_mush_base(self.lid_mush_base, self.subgrid_lid)
        check_surface_temperature(self.surface_temperature)
        check_surface_flux_slope(
            self.surface_flux_slope,
            self.surface_flux_reference_temperature,
            self.outer_boundary_condition,
            self.subgrid_lid,
        )
        check_lid_surface(
            self.outer_boundary_condition,
            self.lid_mush_base,
            self.surface_temperature,
            self.lid_surface_flux_cap,
            self.lid_surface_flux_slope,
            open_part_of(self),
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

    def _normalize_inner_boundary_condition(self) -> None:
        """Normalise the inner boundary value.

        Equivalent to CORE_BC in C code.
            1: Simple core cooling
            2: Prescribed heat flux
            3: Prescribed temperature
        """
        if self.inner_boundary_condition == 1:
            self.inner_boundary_value = 0
        elif self.inner_boundary_condition in (2, 3):
            pass
        else:
            msg: str = f'inner_boundary_condition = {self.inner_boundary_condition} is unknown'
            raise ValueError(msg)

    def _normalize_outer_boundary_condition(self) -> None:
        """Normalise the outer boundary value.

        Equivalent to SURFACE_BC in C code.
            1: Grey-body atmosphere
            2: Zahnle steam atmosphere (not implemented)
            4: Prescribed surface heat flux (atmosphere coupling)
            5: Prescribed surface temperature
        """
        if self.outer_boundary_condition in (1, 2, 4, 5):
            pass
        else:
            msg: str = f'outer_boundary_condition = {self.outer_boundary_condition} is unknown'
            raise ValueError(msg)


@dataclass
class _EnergyParameters:
    """Stores parameters in the energy section"""

    conduction: bool
    convection: bool
    gravitational_separation: bool
    mixing: bool
    radionuclides: bool
    tidal: bool
    eddy_diffusivity_chemical: float = 1.0
    # Multiplier on the raw thermal eddy diffusivity kappa_h before the
    # floor is applied. Negative values pin kappa_h to the absolute
    # value (SPIDER convention). Default 1.0 passes the MLT-derived
    # value through unchanged. Mirrors EnergyConfig.eddy_diffusivity_thermal
    # so a TOML override on the [energy] block reaches the solver
    # through Config.from_dict; without this field the loader would
    # TypeError on any user setting eddy_diffusivity_thermal != 1.0.
    eddy_diffusivity_thermal: float = 1.0
    # Phase-dependent eddy diffusivity floor [m^2/s]. When > 0 the
    # eddy diffusivity is clamped from below by ``floor * f(phi)``,
    # where ``f`` falls from 1 (liquid) to 0 (solid) across the
    # rheological transition. Default 10.0 matches the PROTEUS
    # production value; set to 0.0 for textbook MLT.
    kappah_floor: float = 10.0
    # Minimum drive gradient on unstable nodes and floor band [J/kg/K/m]; 0.0 gives
    # the dS/dr < 0 switch. See EnergyConfig.convective_threshold.
    convective_threshold: float = CONVECTIVE_THRESHOLD_DEFAULT
    # Width of the mixing-length switch at dS/dr = 0 [J/kg/K/m]; 0 gives the hard switch.
    # See EnergyConfig.mlt_switch_width.
    mlt_switch_width: float = MLT_SWITCH_WIDTH_DEFAULT

    # Jgrav smoothing: 'tanh' (default), the SPIDER tanh of width matprop_smooth_width (0.01
    # unset); 'cubic_hermite', the weight 16 x^2 (1 - x)^2 at the melt fraction x of the law.
    phase_smoothing: str = 'tanh'
    # Jgrav from the melt fractions of the profile inside the cells, not from the cell means
    separation_subcell: bool = False
    # 'cvode' (SUNDIALS CVODE via sundials4py, default), 'radau' or 'bdf' (scipy);
    # without sundials4py, 'cvode' falls back to Radau with a warning.
    solver_method: str = 'cvode'

    # Option Z: when True and solver_method == 'cvode', the ODE integrator
    # uses a JAX-derived analytic Jacobian (built by PROTEUS via
    # EntropySolver.set_jax_cvode_factory) in place of CVODE's default
    # finite-difference Jacobian. Requires JAX and the aragog.jax module.
    # Default True (matches the production configuration). Has
    # no effect unless a factory is registered before solve(); silently
    # falls back to FD Jacobian when no factory is available.
    use_jax_jacobian: bool = True

    # Per-call cap on mass-weighted |ΔΦ_global| near the mushy band: the call ends early (status 0
    # under CVODE, 1 under scipy, both successful) so PROTEUS can shorten dt before the
    # rheological transition. 0.05 suits 1 M⊕ runs; None or a non-positive value disables it.
    phi_step_cap: float | None = None
    # Per-cell temperature and entropy step caps [K] and [J/kg/K]. Like the
    # melt-fraction cap, but the root function fires on the maximum
    # single-cell |ΔT| or |ΔS|. These bound the reported temperature drop on
    # the solid adiabat just below the solidus, where the melt-fraction cap
    # goes blind (its derivative saturates at phi=0). None (the default)
    # disables each.
    temperature_step_cap: float | None = None
    entropy_step_cap: float | None = None
    # Cap on the change of the surface temperature in 1 call [K], in every phase state.
    surface_temperature_step_cap: float | None = None
    eos_floor_margin: float | None = EOS_FLOOR_MARGIN_DEFAULT
    # Equal melt intervals of the lowest cell that end a call while it freezes; 0 is off.
    # See EnergyConfig.cmb_transition_levels.
    cmb_transition_levels: int = 0
    # Proximity band [J/kg/K] within which a cell counts as near a phase boundary.
    # Tightens max_step to resolve stiff RHS across the solidus/liquidus; a 'rate' call on
    # CVODE also arms its segments within the stiff zone when that is wider.
    phase_boundary_entropy_margin: float = 200.0
    # Step-size cap near phase boundaries: 'fixed' (1 yr) or 'rate' (event-driven segments);
    # None, the default, runs 'rate' and logs its fallbacks at INFO.
    phase_boundary_cap: str | None = None

    tidal_array: npt.NDArray = field(default_factory=lambda: np.array([0.0], dtype=float))
    phase_boundary_max_step_yr: float = PHASE_BOUNDARY_MAX_STEP_YR

    # Heat of 1 kg of moving melt: 'phase' or 'interval'. See EnergyConfig.separation_heat.
    separation_heat: str = SEPARATION_HEAT_DEFAULT
    separation_follows_temperature: bool = False

    def __post_init__(self):
        check_separation_follows_temperature(self.separation_follows_temperature)
        check_convective_threshold(self.convective_threshold)
        check_mlt_switch_width(self.mlt_switch_width, self.convective_threshold)
        check_separation_heat(self.separation_heat)
        if self.phase_boundary_cap not in (None, 'fixed', 'rate'):
            raise ValueError(
                f'phase_boundary_cap must be fixed or rate, got {self.phase_boundary_cap!r}'
            )
        check_eos_floor_margin(self.eos_floor_margin)
        check_surface_temperature_step_cap(self.surface_temperature_step_cap)
        check_cmb_transition_levels(self.cmb_transition_levels)
        check_phase_boundary_max_step_yr(self.phase_boundary_max_step_yr)


@dataclass
class _InitialConditionParameters:
    """Stores the settings in the initial_condition section in the configuration data."""

    initial_condition: int = 1
    surface_temperature: float = 4000
    basal_temperature: float = 4000
    init_file: str = ''


@dataclass
class _MeshParameters:
    """Stores parameters in the mesh section in the configuration data."""

    outer_radius: float
    inner_radius: float
    number_of_nodes: int
    mixing_length_profile: str
    core_density: float
    # Static pressure profile is derived from the Adams-Williamson equation of state.
    eos_method: int = 1  # 1: Adams-Williamson / 2: User defined
    # Surface mantle density [kg/m^3]. Default 4078.95095544 matches
    # the SPIDER -adams_williamson_rhos value used in PROTEUS
    # production runs.
    surface_density: float = 4078.95095544
    gravitational_acceleration: float = 9.81
    adiabatic_bulk_modulus: float = 260e9
    adams_williamson_beta: float = 0.0  # 0 = derive from K_S
    surface_pressure: float = 0.0
    # Use uniform spacing in mass coordinate space instead of radius;
    # gives larger cells at the surface where density is lower and
    # matches SPIDER's mesh layout. Default True matches the PROTEUS
    # production path.
    mass_coordinates: bool = True
    eos_file: str = ''
    # Fraction of mantle thickness used as the mixing length when
    # ``mixing_length_profile = 'constant'``. Ignored otherwise.
    mixing_length_constant_fraction: float = 0.25
    # Thickness [m] of the outermost and innermost basic cell, at least 2 m; 0 leaves that end
    # unset. 'uniform' sets the outer cell to the top cell of the uniform mesh. See MeshConfig.
    surface_cell_thickness: float | str = UNIFORM_CELL
    cmb_cell_thickness: float = 3000.0
    # Current surface pressure [Pa], which the pressures of ``eos_file`` follow; None keeps the
    # pressures of the file. See MeshConfig.
    gas_pressure_now: float | None = None
    # Surface pressure [Pa] that the solve of ``eos_file`` used, from ``read_structure_file``.
    eos_surface_pressure: float | None = field(default=None, init=False)

    def __post_init__(self):
        check_cell_thickness(self)
        checked_gas_pressure(self.gas_pressure_now)

    @property
    def gas_pressure_change(self) -> float:
        """Change of the surface pressure since the structure solve [Pa], 0 where one of the 2
        pressures is not known."""
        now = checked_gas_pressure(self.gas_pressure_now)
        if now is None or self.eos_surface_pressure is None:
            return 0.0
        return now - self.eos_surface_pressure


def _solved_surface_pressure(eos_file: str, last_line: str) -> float | None:
    """Surface pressure [Pa] in ``# surface_pressure_Pa = <value>``, the last line of
    ``eos_file``; None for a line of another name, ``ValueError`` for one without a pressure."""
    if not re.search(r'#\s*surface_pressure_Pa(?![\w.-])', last_line):
        return None
    line = re.fullmatch(r'\s*#\s*surface_pressure_Pa\s*=\s*(\S+)\s*', last_line)
    try:
        pressure = float(line[1]) if line else np.nan
    except ValueError:
        pressure = np.nan
    if not 0.0 <= pressure < np.inf:
        raise ValueError(
            f'{eos_file}: the last line must be "# surface_pressure_Pa = <pressure in Pa>", '
            f'got {last_line!r}'
        )
    return pressure


def read_structure_file(mesh: _MeshParameters) -> None:
    """Read the structure profile ``mesh.eos_file`` into the ``eos_*`` arrays of ``mesh``.

    The columns are radius [m], pressure [Pa], density [kg/m^3], gravity [m/s^2], an unread
    fifth one (temperature) and, optionally, the silicate mass fraction of that density:
    ``eos_silicate_fraction`` is None without it. ``eos_surface_pressure`` is the surface pressure
    [Pa] of the solve from the last line, ``# surface_pressure_Pa = <value>``, and None without
    that line.

    Raises
    ------
    ValueError
        When the file has fewer than 4 columns or 2 rows, its radii are not finite or do not
        rise from row to row, or it stops more than 1 of its row spacings before an end of the
        mantle (rows at the cell centres leave a part of 1 spacing). Also for a density that is
        not positive and finite, and a silicate mass fraction outside (0, 1.01], a bound that
        leaves room for a column scaled to a given silicate mass, and for a
        ``surface_pressure_Pa`` that is no pressure. ``mesh`` then keeps its arrays.
    """
    with np.lib.npyio.DataSource().open(os.fspath(mesh.eos_file), 'rt') as f:  # reads .gz too
        lines = f.read().rstrip().split('\n')
    columns = np.loadtxt(lines, ndmin=2).T
    if len(columns) < 4:
        raise ValueError(f'{mesh.eos_file} needs at least 4 columns, got {len(columns)}')
    radius, density, fraction = columns[0], columns[2], columns[5] if len(columns) > 5 else None
    spacing = np.diff(radius)
    if not (spacing.size and np.all(np.isfinite(radius)) and np.all(spacing > 0.0)):
        raise ValueError(
            f'{mesh.eos_file}: the radii (column 1) must be finite and rise over at least 2 rows'
        )
    limit = (1.0 + 1e-6) * spacing  # a file that lacks its last row misses 1 spacing
    if radius[0] - mesh.inner_radius > limit[0] or mesh.outer_radius - radius[-1] > limit[-1]:
        raise ValueError(
            f'{mesh.eos_file} from {radius[0]:.9g} m to {radius[-1]:.9g} m does not reach the '
            f'ends of the mantle, {mesh.inner_radius:.9g} m and {mesh.outer_radius:.9g} m, to '
            f'1 row spacing ({spacing[0]:.6g} m and {spacing[-1]:.6g} m)'
        )
    if not np.all((density > 0.0) & (density < np.inf)):
        raise ValueError(
            f'{mesh.eos_file}: the density (column 3) must be positive and finite, '
            f'got {density.min()} to {density.max()} kg/m^3'
        )
    if fraction is not None and not np.all((fraction > 0.0) & (fraction <= 1.01)):
        raise ValueError(
            f'{mesh.eos_file}: the silicate mass fraction (column 6) must lie in (0, 1.01], '
            f'got {fraction.min()} to {fraction.max()}'
        )
    mesh.eos_surface_pressure = _solved_surface_pressure(mesh.eos_file, lines[-1])
    mesh.eos_radius, mesh.eos_pressure, mesh.eos_density, mesh.eos_gravity = columns[:4]
    mesh.eos_silicate_fraction = fraction


@dataclass
class _PhaseMixedParameters:
    """Stores settings in the phase_mixed section in the configuration data."""

    latent_heat_of_fusion: float
    rheological_transition_melt_fraction: float
    rheological_transition_width: float
    solidus: str
    liquidus: str
    phase: str
    phase_transition_width: float
    grain_size: float
    matprop_smooth_width: float = MATPROP_SMOOTH_WIDTH_DEFAULT
    # Separation-drag viscosity source: "melt" (SPIDER-parity single-
    # phase liquid viscosity, default) or "mixture" (the rheological-
    # transition-blended bulk viscosity). Consumed by
    # EntropyPhaseEvaluator.relative_velocity via getattr fall-back.
    separation_viscosity: str = SEPARATION_VISCOSITY_DEFAULT
    # Buoyancy of the separation velocity: "mixture" (default) or "solid".
    separation_buoyancy: str = SEPARATION_BUOYANCY_DEFAULT
    # Mushy-zone Cp blending mode: "latent" (SPIDER parity, default) or
    # "linear". Consumed by EntropyPhaseEvaluator via getattr fall-back,
    # but accepting it here lets the documented [phase_mixed] cp_blend
    # key in TOML / dict configs round-trip without a TypeError.
    cp_blend: str = 'latent'
    # Constant-properties mode (matches SPIDER -use_const_properties)
    const_properties: bool = False
    const_rho: float = 4000.0
    const_Cp: float = 1000.0
    const_alpha: float = 1e-5
    const_cond: float = 4.0
    const_log10visc: float = 2.0
    const_T_ref: float = 3500.0
    const_S_ref: float = 3000.0
    # Viscosity of the melt: "constant" (phase_liquid.viscosity, default) or "mgsio3".
    melt_viscosity: str = MELT_VISCOSITY_DEFAULT
    mush_buoyancy: str = MUSH_BUOYANCY_DEFAULT

    def __post_init__(self):
        check_matprop_smooth_width(self.matprop_smooth_width)
        if self.separation_viscosity not in SEPARATION_VISCOSITY_MODES:
            raise ValueError(
                'separation_viscosity must be one of '
                f'{SEPARATION_VISCOSITY_MODES}, got {self.separation_viscosity!r}'
            )
        if self.separation_buoyancy not in SEPARATION_BUOYANCY_MODES:
            raise ValueError(
                'separation_buoyancy must be one of '
                f'{SEPARATION_BUOYANCY_MODES}, got {self.separation_buoyancy!r}'
            )
        check_melt_viscosity(self.melt_viscosity, self.const_properties)
        check_mush_buoyancy(self.mush_buoyancy, self.cp_blend, self.const_properties)
        rho = self.const_rho  # density of every cell in the constant-property mode
        number = isinstance(rho, Real) and not isinstance(rho, bool)
        if self.const_properties and not (number and 0.0 < rho < np.inf):
            raise ValueError(f'const_rho must be a positive finite number, got {rho!r}')


_RHEOLOGY_FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(SolidRheologyParams))


def _reject_flat_rheology(section_name: str, keys: Any, source: str = '') -> None:
    """Raise ``ValueError`` when a phase section holds a rheology key outside its subtable."""
    flat_rheo = [k for k in keys if k in _RHEOLOGY_FIELD_NAMES]
    if flat_rheo:
        raise ValueError(
            f'Configuration error in [{section_name}]{source}: '
            f'rheology key {flat_rheo[0]!r} must be in [{section_name}.rheology], '
            f'not flat in [{section_name}]'
        )


def _reject_removed_energy_keys(keys: Any, source: str = '') -> None:
    """Raise ``ValueError`` when the energy section holds ``bottom_up_grav_sep`` or is a single
    value."""
    if not isinstance(keys, Mapping | list):
        raise ValueError(f'Configuration error in [energy]{source}: not a section: {keys!r}')
    if 'bottom_up_grav_sep' in keys:
        raise ValueError(
            f'Configuration error in [energy]{source}: bottom_up_grav_sep is not a setting; the '
            'separation flux reads the melt fraction of the cells on both sides of a face, so '
            'no cell gives away a phase that it does not hold. Remove the key.'
        )


@delegate_rheology
@dataclass
class _PhaseParameters:
    """Stores settings in a phase section in the configuration data.

    This is used to store settings from phase_liquid and phase_solid.
    Float-valued fields are stored verbatim; string-valued fields are
    interpreted as paths to lookup tables by ``EntropyPhaseEvaluator``.
    """

    density: float | str
    heat_capacity: float | str
    melt_fraction: float
    thermal_conductivity: float | str
    thermal_expansivity: float | str
    viscosity: float | str
    entropy: float | str = ''
    rheology: SolidRheologyParams = field(default_factory=SolidRheologyParams)

    def __init__(
        self,
        density: float | str,
        heat_capacity: float | str,
        melt_fraction: float,
        thermal_conductivity: float | str,
        thermal_expansivity: float | str,
        viscosity: float | str,
        entropy: float | str = '',
        rheology: SolidRheologyParams | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        for key in kwargs:
            if key not in _RHEOLOGY_FIELD_NAMES:
                raise TypeError(
                    f'_PhaseParameters.__init__() got an unexpected keyword argument {key!r}'
                )
        self.density = density
        self.heat_capacity = heat_capacity
        self.melt_fraction = melt_fraction
        self.thermal_conductivity = thermal_conductivity
        self.thermal_expansivity = thermal_expansivity
        self.viscosity = viscosity
        self.entropy = entropy
        self.rheology = merge_rheology(rheology, kwargs)
        check_viscosity_ceiling(viscosity, self.rheology)


_PPM = 1e-6  # radionuclide concentration unit (ppm) as a mass fraction


def radionuclide_heating(
    time: npt.NDArray | float,
    amplitude: float,
    t0_years: float,
    half_life_years: float,
) -> npt.NDArray | float:
    """Decay-law heating ``amplitude * exp(log(2) * (t0 - t) / half_life)`` [W/kg].

    The numpy form of the law; ``aragog.jax.solver.make_radio_heating_fn`` is the JAX
    form. A zero amplitude gives 0 without evaluating the exponent, so a zero or NaN
    half-life of an unused isotope neither warns nor overflows.
    """
    if amplitude == 0.0:
        return np.zeros_like(time, dtype=float) if np.ndim(time) else 0.0
    arg: npt.NDArray | float = np.log(2) * (t0_years - time) / half_life_years
    return amplitude * np.exp(arg)


def validate_radionuclide(
    name: str,
    heat_production: float,
    abundance: float,
    concentration: float,
    t0_years: float,
    half_life_years: float,
    start_time: float | None = None,
    ppm: bool = True,
) -> tuple[float, float, float, float, float]:
    """Reject radionuclide inputs the decay law cannot evaluate.

    Args:
        name: Isotope label used in the error messages.
        heat_production, abundance, concentration, t0_years, half_life_years: Isotope
            settings; ``concentration`` in ppm if ``ppm``, otherwise a mass fraction.
        start_time: Time [yr] at which the heating must be finite; not checked if None.
        ppm: Whether ``concentration`` is in ppm.

    Returns:
        The 5 settings as the floats the checks used, in the order of the arguments.

    Raises:
        ValueError: for an input that does not convert to a float (an integer above the
            float range, a complex), that is a bool, a string or None, or that is an array or
            NumPy scalar of a type other than integer or float (0-d arrays and JAX scalars of
            those types pass), a half-life below the smallest normal float (about 2.2e-308 yr,
            which keeps the time derivative of a zero-amplitude isotope finite) or not a
            number, a heat production, abundance or concentration that is negative, a heat
            production, abundance, concentration or t0_years that is not finite, or a heating
            that is not finite at ``start_time``.
    """
    values = (heat_production, abundance, concentration, t0_years, half_life_years)
    try:
        # A bool, a string or a non-numeric array would pass float(); refuse those first.
        if any(
            v is None
            or isinstance(v, (bool, str, bytes))
            or getattr(getattr(v, 'dtype', None), 'kind', 'f') not in 'iuf'
            for v in values
        ):
            raise TypeError
        heat_production, abundance, concentration, t0_years, half_life_years = map(
            float, values
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f'Radionuclide {name}: heat_production, abundance, concentration, t0_years and '
            f'half_life_years must be numbers, got {values}'
        ) from exc
    if not half_life_years >= np.finfo(float).tiny:
        raise ValueError(
            f'Radionuclide {name}: half_life_years must be positive and at least '
            f'{np.finfo(float).tiny:.3g} yr, got {half_life_years}'
        )
    if not np.all(np.isfinite([heat_production, abundance, concentration, t0_years])):
        raise ValueError(
            f'Radionuclide {name}: heat_production ({heat_production}), abundance ({abundance}), '
            f'concentration ({concentration}) and t0_years ({t0_years}) must be finite'
        )
    unit = ' ppm' if ppm else ''
    # On the input value: ppm scaling can round a tiny negative value to -0.0.
    if min(heat_production, abundance, concentration) < 0.0:
        raise ValueError(
            f'Radionuclide {name}: heat_production ({heat_production}), '
            f'abundance ({abundance}) and concentration '
            f'({concentration}{unit}) must not be negative'
        )
    checked = (heat_production, abundance, concentration, t0_years, half_life_years)
    if start_time is None:
        return checked
    amplitude = heat_production * abundance * (concentration * _PPM if ppm else concentration)
    with np.errstate(over='ignore'):
        heating = radionuclide_heating(start_time, amplitude, t0_years, half_life_years)
    if not np.isfinite(heating):
        raise ValueError(
            f'Radionuclide {name}: heating is not finite at the start time '
            f'{start_time} yr (t0_years = {t0_years}, half_life_years = '
            f'{half_life_years}); check the amplitude and t0_years'
        )
    return checked


def _check_parsed_radionuclides(radionuclides: list[_Radionuclide]) -> list[_Radionuclide]:
    """Reject a configuration section that sets ``_ppm``, which only the ppm conversion sets."""
    for r in radionuclides:
        if r._ppm is not None:
            raise ValueError(f'Radionuclide {r.name}: _ppm is not a configuration key')
    return radionuclides


@dataclass
class _Radionuclide:
    """Stores the settings in a radionuclide section in the configuration data.

    ``concentration`` is read in ppm and becomes a mass fraction in
    ``Parameters.__post_init__``. ``_ppm`` keeps the ppm value it came from and is copied by
    ``dataclasses.replace``, so a concentration still equal to ``_ppm * 1e-6`` is not scaled
    again, and any other value (a new ppm value, by replace or by assignment) is converted.
    Write a new concentration in ppm: an edited mass fraction is read as ppm, and a ppm value
    equal to the old ``_ppm * 1e-6`` is read as converted.
    """

    name: str
    t0_years: float
    abundance: float
    concentration: float
    heat_production: float
    half_life_years: float
    _ppm: float | None = field(default=None, repr=False, compare=False)

    def _is_mass_fraction(self) -> bool:
        """Whether ``concentration`` is converted: it equals ``_ppm * 1e-6`` [mass fraction]."""
        return self._ppm is not None and self.concentration == self._ppm * _PPM

    def get_heating(self, time: npt.NDArray | float) -> npt.NDArray | float:
        """Radiogenic heating

        Args:
            time: Time

        Returns:
            Radiogenic heat production (power per unit mass) as a float if time is a float,
                otherwise a numpy row array where each entry in the row is associated
                with a single time in the time array.
        """
        amplitude = self.heat_production * self.abundance * self.concentration
        return radionuclide_heating(time, amplitude, self.t0_years, self.half_life_years)


@dataclass
class _SolverParameters:
    """Stores settings in the solver section in the configuration data."""

    start_time: float
    end_time: float
    atol: float = 1e-8
    rtol: float = 1e-8
    tsurf_poststep_change: float = 30.0
    # Points on the CVODE output grid per macro-step. It feeds back weakly into
    # CVODE stepping and adds nodes to the energy integrals.
    cvode_output_points: int = 65
    # Maximum internal CVODE steps per output interval (SUNDIALS mxstep); CVODE
    # returns CV_TOO_MUCH_WORK once one interval reaches it.
    max_steps: int = 100000
    # Maximum CVODE steps of one call over all its output intervals and segments; a call
    # that takes one step more raises AragogStepBoundError.
    max_steps_per_call: int = 500000
    # Optional per-solve core-temperature change limit [K]. When set, the
    # solver flags a solve whose core temperature moves by more than this
    # from the solve-entry value at any point on the returned grid. The
    # flag is also set, independent of this limit, whenever any sampled
    # core temperature is non-finite; the measured change is always reported.
    tcore_change_limit: float | None = None
    # Check global cell limits and, with masks, local limits and missing windows on both
    # meshes. A flux lid can shield a cold top node unused by the stress closure.
    strict_accepted_range: bool = False
    # EOS lookup points of a call outside the valid window of the tables (valid_mask files) by
    # more than the tolerance in table S cells: 'off', 'warn' or 'raise' (EOSDomainError).
    eos_domain_check: str = 'warn'
    eos_domain_tolerance_cells: float = 5.0

    def __post_init__(self):
        check_eos_domain_mode(self.eos_domain_check)
        self.eos_domain_tolerance_cells = check_eos_domain_tolerance(
            self.eos_domain_tolerance_cells
        )
        if not isinstance(self.strict_accepted_range, bool):
            raise TypeError(
                f'strict_accepted_range must be true or false, got {self.strict_accepted_range!r}'
            )
        if not isinstance(self.cvode_output_points, int):
            raise TypeError(
                f'cvode_output_points must be an integer, '
                f'got {type(self.cvode_output_points).__name__}'
            )
        if self.cvode_output_points < 2:
            raise ValueError(
                f'cvode_output_points must be >= 2, got {self.cvode_output_points!r}'
            )
        for name in ('max_steps', 'max_steps_per_call'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f'{name} must be an integer, got {type(value).__name__}')
            if value < 1:
                raise ValueError(f'{name} must be >= 1, got {value!r}')
        if self.tcore_change_limit is not None:
            if isinstance(self.tcore_change_limit, bool) or not isinstance(
                self.tcore_change_limit, (int, float)
            ):
                raise TypeError(
                    f'tcore_change_limit must be a number or None, '
                    f'got {type(self.tcore_change_limit).__name__}'
                )
            # ``not (x > 0)`` rejects NaN as well as zero and negatives,
            # matching the SolverConfig ``gt(0.0)`` validator; a plain
            # ``x <= 0`` is False for NaN and would let it disarm the limit.
            if not self.tcore_change_limit > 0:
                raise ValueError(
                    f'tcore_change_limit must be > 0 or None, got {self.tcore_change_limit!r}'
                )


@dataclass(kw_only=True)
class Parameters:
    """Assembles all the parameters.

    All quantities are stored in SI units (time in years).
    """

    boundary_conditions: _BoundaryConditionsParameters
    energy: _EnergyParameters
    initial_condition: _InitialConditionParameters
    mesh: _MeshParameters
    phase_solid: _PhaseParameters
    phase_liquid: _PhaseParameters
    phase_mixed: _PhaseMixedParameters
    radionuclides: list[_Radionuclide]
    solver: _SolverParameters

    def __post_init__(self):
        # Boundary-condition normalisation (zero param_utbl_const when
        # disabled, dispatch IBC/OBC, reject unknown codes).
        self.boundary_conditions.normalize()

        # Initial-condition file load for IC method 2 (user-defined T).
        if self.initial_condition.initial_condition == 2:
            if self.initial_condition.init_file == '':
                raise ValueError('you must provide an initial temperature file')
            self.initial_condition.init_temperature = np.loadtxt(
                self.initial_condition.init_file
            )

        # External EOS file load for mesh.eos_method = 2.
        if self.mesh.eos_method == 2:
            if self.mesh.eos_file == '':
                raise ValueError('you must provide a file for setting up equation of state')
            read_structure_file(self.mesh)
            # Validate EOS file radii against mesh bounds with 5% tolerance.
            # Small mismatches arise from Zalmoxis grid vs PROTEUS-passed radii.
            D = self.mesh.outer_radius - self.mesh.inner_radius
            tol = 0.05 * D if D > 0 else 1e3  # 5% of shell thickness
            if (self.mesh.eos_radius[0] < self.mesh.inner_radius - tol) or (
                self.mesh.eos_radius[-1] > self.mesh.outer_radius + tol
            ):
                raise ValueError(
                    f'Radius array in EOS file: Values out of range. '
                    f'EOS: [{self.mesh.eos_radius[0]:.3e}, {self.mesh.eos_radius[-1]:.3e}], '
                    f'Mesh: [{self.mesh.inner_radius:.3e}, {self.mesh.outer_radius:.3e}]'
                )

        # Validate every isotope before converting any, so a rejected call leaves the
        # caller's objects unchanged; an isotope already converted is not scaled again.
        checked = []
        if self.energy.radionuclides:
            for r in self.radionuclides:
                checked.append(
                    validate_radionuclide(
                        r.name,
                        r.heat_production,
                        r.abundance,
                        r.concentration,
                        r.t0_years,
                        r.half_life_years,
                        start_time=self.solver.start_time,
                        ppm=not r._is_mass_fraction(),
                    )
                )
        if self.phase_liquid.rheology != SolidRheologyParams():
            raise ValueError(
                'Solid-state rheology is only supported on phase_solid; '
                'phase_liquid.rheology must keep default values (enabled=False).'
            )
        check_viscosity_ceiling(self.phase_solid.viscosity, self.phase_solid.rheology)
        check_viscosity_ceiling(self.phase_liquid.viscosity, self.phase_liquid.rheology)
        fields = 'heat_production abundance concentration t0_years half_life_years'.split()
        for r, values in zip(self.radionuclides, checked):  # empty with radionuclides off
            for f, v in zip(fields, values):
                setattr(r, f, v)  # the floats the check used
        for r in self.radionuclides:
            if not r._is_mass_fraction():
                r._ppm = r.concentration
                # A new object: in place, an array would also scale the _ppm record it shares.
                r.concentration = r.concentration * _PPM

    @classmethod
    def from_file(cls, *filenames) -> Self:
        """Parse the parameters from a configuration file.

        Dispatches on the file extension of the FIRST argument:

        * ``.toml`` (recommended): parsed with the standard-library
          ``tomllib`` loader. TOML semantics apply, so quoted strings
          come back unquoted (``mixing_length_profile =
          "nearest_boundary"`` lands as the Python string
          ``'nearest_boundary'``) and ``# ...`` inline comments are
          stripped before type coercion.
        * ``.cfg`` / ``.ini`` / no extension: parsed with
          ``typed_configparser`` (INI semantics: no quote stripping,
          no inline comments). Multi-file load is supported on this
          path for backwards compatibility with legacy callers that
          merge a base config with overrides.

        The ``[scalings]`` section is strict-rejected on both paths.
        """
        if not filenames:
            raise ValueError(
                'Parameters.from_file requires at least one configuration filename'
            )

        first = Path(filenames[0])
        if first.suffix.lower() == '.toml':
            if len(filenames) > 1:
                raise ValueError(
                    'Multi-file load is supported only for INI / .cfg configs; '
                    f'.toml dispatch received {len(filenames)} files. Merge them '
                    'into a single TOML or convert to .cfg.'
                )
            return cls._from_toml(first)
        return cls._from_ini(*filenames)

    # ------------------------------------------------------------------
    # Per-format loaders
    # ------------------------------------------------------------------

    @classmethod
    def _from_toml(cls, path: Path) -> Self:
        """Load Parameters from a real TOML file via ``tomllib``.

        Strings come back unquoted, inline ``# ...`` comments are
        stripped before type coercion, and types are TOML-native
        (``integer`` / ``float`` / ``boolean`` / ``string`` / ``array``)
        so the dataclass constructors can accept them directly.
        """
        with path.open('rb') as f:
            data: dict[str, Any] = tomllib.load(f)

        # Strict-reject [scalings] (case-insensitive).
        for section in data:
            if section.lower() == 'scalings':
                raise ValueError(_SCALINGS_REMOVED_MSG)

        init_dict: dict[str, Any] = {}
        for section_name, dataclass_ in _get_dataclass_from_section_name().items():
            section = data.get(section_name)
            if section is None:
                raise ValueError(
                    f'Configuration error: missing required section [{section_name}] '
                    f'in {path.name}'
                )
            if dataclass_ is _PhaseParameters:
                _reject_flat_rheology(section_name, section, f' of {path.name}')
            if dataclass_ is _EnergyParameters:
                _reject_removed_energy_keys(section, f' of {path.name}')
            try:
                if dataclass_ is _BoundaryConditionsParameters:
                    section = _boundary_section(section)
                init_dict[section_name] = dataclass_(**section)
            except (TypeError, ValueError) as exc:
                is_rheo_err = (
                    dataclass_ is _PhaseParameters
                    and 'rheology' in section
                    and '_PhaseParameters.__init__()' not in str(exc)
                )
                err_sec = (
                    f'{section_name}.rheology] of [{section_name}'
                    if is_rheo_err
                    else section_name
                )
                raise ValueError(
                    f'Configuration error in [{err_sec}] of {path.name}: {exc}'
                ) from exc

        radionuclides: list[_Radionuclide] = []
        for section_name, section in data.items():
            if section_name.startswith('radionuclide_'):
                if not isinstance(section, dict):
                    raise ValueError(
                        f'Configuration error: [{section_name}] must be a TOML table'
                    )
                try:
                    radionuclides.append(_Radionuclide(**section))
                except TypeError as exc:
                    raise ValueError(
                        f'Configuration error in [{section_name}] of {path.name}: {exc}'
                    ) from exc

        init_dict['radionuclides'] = _check_parsed_radionuclides(radionuclides)
        _resolve_data_paths(
            path.resolve().parent, init_dict['mesh'], init_dict['initial_condition']
        )
        return cls(**init_dict)  # pylint: disable=E1125

    @classmethod
    def _from_ini(cls, *filenames) -> Self:
        """Load Parameters from a legacy INI / .cfg configuration via
        ``typed_configparser``.
        """
        parser: ConfigParser = ConfigParser()
        parser.read(*filenames)

        for section in parser.sections():
            if section.lower() == 'scalings':
                raise ValueError(_SCALINGS_REMOVED_MSG)

        init_dict: dict[str, Any] = {}
        for section_name, dataclass_ in _get_dataclass_from_section_name().items():
            if dataclass_ is _PhaseParameters and parser.has_section(section_name):
                _reject_flat_rheology(
                    section_name,
                    (k for k, _ in parser.items(section_name)),
                    f' of {Path(filenames[0]).name}',
                )
            if dataclass_ is _EnergyParameters and parser.has_section(section_name):
                keys = parser.options(section_name)
                _reject_removed_energy_keys(keys, f' of {Path(filenames[0]).name}')
            if dataclass_ is _BoundaryConditionsParameters and parser.has_option(
                section_name, 'lid_surface_temperature'
            ):
                new = _ini_none(parser.get(section_name, 'surface_temperature', fallback=None))
                old = _ini_none(parser.get(section_name, 'lid_surface_temperature'))
                try:
                    held = _old_lid_surface(old, new)
                except ValueError as exc:
                    raise ValueError(
                        f'Configuration error in [{section_name}] of '
                        f'{Path(filenames[0]).name}: {exc}'
                    ) from exc
                parser.set(
                    section_name, 'surface_temperature', 'none' if held is None else held
                )
                parser.remove_option(section_name, 'lid_surface_temperature')
            init_dict[section_name] = parser.parse_section(
                using_dataclass=dataclass_, section_name=section_name
            )
            rheology_section = f'{section_name}.rheology'
            if dataclass_ is _PhaseParameters and parser.has_section(rheology_section):
                if parser.has_option(rheology_section, 'enabled'):
                    raw_enabled = parser.get(rheology_section, 'enabled').strip().lower()
                    if raw_enabled not in ('true', 'false'):
                        raise ValueError(
                            f'Configuration error in [{rheology_section}]: enabled must be '
                            f"a bool ('true' or 'false'), got "
                            f'{parser.get(rheology_section, "enabled")!r}'
                        )
                try:
                    init_dict[section_name].rheology = parser.parse_section(
                        using_dataclass=SolidRheologyParams,
                        section_name=rheology_section,
                        extra='error',
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f'Configuration error in [{rheology_section}] of [{section_name}] '
                        f'of {Path(filenames[0]).name}: {exc}'
                    ) from exc
        radionuclides: list[_Radionuclide] = []
        for radionuclide_section in cls.radionuclide_sections(parser):
            radionuclide = parser.parse_section(
                using_dataclass=_Radionuclide, section_name=radionuclide_section
            )
            radionuclides.append(radionuclide)
        init_dict['radionuclides'] = _check_parsed_radionuclides(radionuclides)
        _resolve_data_paths(
            Path(filenames[0]).resolve().parent,
            init_dict['mesh'],
            init_dict['initial_condition'],
        )
        return cls(**init_dict)  # pylint: disable=E1125

    @staticmethod
    def radionuclide_sections(parser: ConfigParser) -> list[str]:
        """Section names relating to radionuclides

        Sections relating to radionuclides must have the prefix radionuclide_
        """
        return [
            parser[section].name
            for section in parser.sections()
            if section.startswith('radionuclide_')
        ]


_SCALINGS_REMOVED_MSG = (
    'Configuration contains a [scalings] section, which is no longer '
    'accepted. Aragog applies its internal nondimensionalisation around '
    'the integrator only; remove the [scalings] block from the '
    'configuration file.'
)
