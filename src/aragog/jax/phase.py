"""JAX phase evaluator and flux computation for the entropy solver.

Pure-functional replacements for ``entropy_phase.py`` (phase properties)
and ``entropy_state.py`` (MLT convection, heat/mass fluxes). All functions
are JIT-compilable and differentiable.

The numpy versions mutate state arrays in-place. The JAX versions take
arrays in and return NamedTuples out, with no side effects.

Dependencies: jax, equinox (already in PROTEUS ecosystem via atmodeller).
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero
from scipy.interpolate import PchipInterpolator

from aragog.config.energy import (
    CONVECTIVE_THRESHOLD_DEFAULT,
    MLT_SWITCH_WIDTH_DEFAULT,
    check_convective_threshold,
    check_mlt_switch_width,
    check_separation_follows_temperature,
)
from aragog.config.phases import (
    LID_SHARED,
    MATPROP_SMOOTH_WIDTH_WARN_MAX,
    MUSH_BUOYANCY_DEFAULT,
    R_GAS,
    SEPARATION_BUOYANCY_DEFAULT,
    SEPARATION_BUOYANCY_MODES,
    SEPARATION_VISCOSITY_DEFAULT,
    SEPARATION_VISCOSITY_MODES,
    SolidRheologyParams,
    _compute_arrhenius_viscosity_core,
    _compute_effective_viscosity_core,
    _compute_stagnant_lid_state_core,
    _compute_yield_stress_core,
    _interior_and_lid_weights,
    _viscous_mixing_length_factor_core,
    check_mush_buoyancy,
    check_viscosity_ceiling,
    merge_rheology,
)
from aragog.jax.eos import EntropyEOS_JAX
from aragog.mesh import top_node_entropy
from aragog.rheology_melt import (
    MELT_VISCOSITY_DEFAULT,
    MELT_VISCOSITY_LAWS,
    check_melt_viscosity,
)
from aragog.separation import (
    GRID,
    ROUNDS,
    SEPARATION_HEAT_DEFAULT,
    check_moving_melt_heat,
    check_separation_heat,
    face_flux,
    face_melt_fractions,
    heat_flux_law,
    heat_of_moving_melt,
    peak_melt_fraction,
    temperature_limited_flux,
)
from aragog.utilities import (
    mixing_melt_fraction,
    onset_ramp,
    positive_gravity,
    zero_anchored_weight,
)

# Enable float64
jax.config.update('jax_enable_x64', True)

# Critical Reynolds number, Abe (1995) via Bower et al. (2018) section 2.1
RE_CRIT = 9.0 / 8.0


# ---------------------------------------------------------------------------
# Output containers (NamedTuples are JAX pytrees by default)
# ---------------------------------------------------------------------------


class PhaseProperties(NamedTuple):
    """Material properties at a set of mesh nodes."""

    temperature: jax.Array  # [K]
    density: jax.Array  # [kg/m^3]
    heat_capacity: jax.Array  # [J/kg/K]
    thermal_expansivity: jax.Array  # [1/K]
    dTdPs: jax.Array  # [K/Pa]
    melt_fraction: jax.Array  # [-]
    viscosity: jax.Array  # [Pa s]
    kinematic_viscosity: jax.Array  # [m^2/s]
    thermal_conductivity: jax.Array  # [W/m/K]
    latent_heat: jax.Array  # [J/kg]
    solidus_temperature: jax.Array | None = None  # [K]
    eta_diff: jax.Array | None = None  # [Pa s]
    tau_y: jax.Array | None = None  # [Pa]
    smth: jax.Array | None = None  # [-]
    visc_solid_weight: jax.Array | None = None  # [-]
    temperature_slope: jax.Array | None = None  # (dT/dS)_P [K^2 kg/J]
    log10_visc_melt: jax.Array | None = None  # log10 of the melt viscosity [Pa s]
    flow_heat_capacity: jax.Array | None = None  # [J/kg/K]


class FluxOutput(NamedTuple):
    """Output from the flux computation at basic nodes."""

    heat_flux: jax.Array  # total heat flux [W/m^2]
    jgrav_heat: jax.Array  # heat flux of gravitational separation, a part of heat_flux [W/m^2]
    eddy_diffusivity: jax.Array  # [m^2/s]
    heating: jax.Array  # internal heating at staggered nodes [W/kg]
    # (radio + tidal). The volumetric-work
    # piece of segregation heating is
    # implicit in the divergence of the
    # Δh-weighted mass-flux contributions
    # to ``heat_flux`` and is not added
    # separately.
    jmix_heat: jax.Array  # phase-mixing heat flux at basic nodes
    # [W/m^2] -- the SPIDER-parity convective
    # heat flux carried by the chemical mass
    # flux ``jmix`` (NOT the same as the MLT
    # convective flux F_conv, which lives in
    # ``heat_flux`` already). Returned raw,
    # NOT gated by ``params.mixing``; exposed
    # separately so diagnostic post-processing
    # can inspect the phase-mixing
    # contribution independently of whether
    # the integrator's RHS includes it.
    T_lid_iso: jax.Array | None = None  # lid-base isotherm [K] of the 'lid' stress closure
    lid_shared: jax.Array | None = None  # the numbers of ``LID_SHARED``, with ``lid_shift``


# ---------------------------------------------------------------------------
# Static parameters (equinox Module, JAX pytree)
# ---------------------------------------------------------------------------


class PhaseParams(eqx.Module):
    """Static parameters for phase evaluation and flux computation.

    Constructed once from config, passed as ``args`` to JIT-compiled
    functions. All fields are scalars or 1D JAX arrays. ``from_parameters`` sets
    ``cmb_from_node_1`` from the inner boundary condition; a direct construction for inner
    boundary condition 2 or 3 must set it, since no right-hand side reads the rule from
    ``BoundaryParams``.
    """

    # Rheology
    phi_rheo: float
    phi_width: float
    log10_visc_solid: float
    log10_visc_liquid: float
    grain_size: float

    # Thermal conductivity
    k_solid: float
    k_liquid: float

    # SPIDER -matprop_smooth_width: tanh blend width for the
    # mixed-vs-single phase blend. 0.0 = sharp (smth=1 inside [0,1]),
    # 0.01 = production setting.
    matprop_smooth_width: float = eqx.field(static=True)

    # Transport flags (stored as float for JAX tracing: 1.0 = on, 0.0 = off)
    conduction: float
    convection: float
    grav_sep: float
    mixing: float

    # Eddy diffusivity
    eddy_diff_thermal: float
    eddy_diff_chemical: float
    kappah_floor: float
    # Minimum drive gradient on unstable nodes and floor band [J/kg/K/m].
    convective_threshold: float
    # Width of the mixing-length switch at dS/dr = 0 [J/kg/K/m]; static: it picks the law.
    mlt_switch_width: float = eqx.field(static=True)

    # Jgrav smoothing (none on Jmix): phase_smoothing_tanh 1.0 is the SPIDER tanh of width
    # phase_smoothing_width in the melt fraction x, 0.0 the cubic Hermite 16 x^2 (1 - x)^2.
    phase_smoothing_tanh: float
    phase_smoothing_width: float

    # separation_viscosity_mixture: above 0.5 -> separation drag with the blended mixture
    # viscosity; otherwise the liquid viscosity (SPIDER's GetGravitationalHeatFlux).
    separation_viscosity_mixture: float
    # separation_buoyancy_mixture: above 0.5 -> 1 - phi on the BKC and RG mobility
    # (McKenzie 1984); otherwise buoyancy against the solid (Abe 1995, SPIDER).
    separation_buoyancy_mixture: float
    # Heat of the moving melt (aragog.separation.heat_of_moving_melt); static: it picks the program.
    separation_heat: str = eqx.field(static=True)
    rheology: SolidRheologyParams = eqx.field(static=True, default=SolidRheologyParams())
    # True with inner boundary conditions 2 and 3: kappa_h[0] = max(kappa_h_mlt[1], floor[0]).
    cmb_from_node_1: bool = eqx.field(static=True, default=False)
    # Melt fractions of Jgrav from the profile inside the cells; static: it picks the program.
    separation_subcell: bool = eqx.field(static=True, default=False)
    separation_follows_temperature: bool = eqx.field(static=True, default=False)
    mush_buoyancy: str = eqx.field(static=True, default=MUSH_BUOYANCY_DEFAULT)
    # 'constant': log10_visc_liquid at every node; 'mgsio3': the law at the P and T of the node.
    melt_viscosity: str = eqx.field(static=True, default=MELT_VISCOSITY_DEFAULT)

    def __init__(
        self,
        phi_rheo: float = 0.4,
        phi_width: float = 0.15,
        viscosity_solid: float = 1e21,
        viscosity_liquid: float = 1e-1,
        grain_size: float = 1e-3,
        k_solid: float = 4.0,
        k_liquid: float = 2.0,
        matprop_smooth_width: float = 0.0,
        conduction: bool = True,
        convection: bool = True,
        grav_sep: bool = False,
        mixing: bool = False,
        eddy_diff_thermal: float = 1.0,
        eddy_diff_chemical: float = 1.0,
        kappah_floor: float = 0.0,
        phase_smoothing: str = 'tanh',
        phase_smoothing_width: float = 0.01,
        separation_viscosity: str = SEPARATION_VISCOSITY_DEFAULT,
        convective_threshold: float = CONVECTIVE_THRESHOLD_DEFAULT,
        separation_buoyancy: str = SEPARATION_BUOYANCY_DEFAULT,
        rheology: SolidRheologyParams | None = None,
        mlt_switch_width: float = MLT_SWITCH_WIDTH_DEFAULT,
        cmb_from_node_1: bool = False,
        separation_subcell: bool = False,
        melt_viscosity: str = MELT_VISCOSITY_DEFAULT,
        separation_heat: str = SEPARATION_HEAT_DEFAULT,
        separation_follows_temperature: bool = False,
        mush_buoyancy: str = MUSH_BUOYANCY_DEFAULT,
    ):
        self.phi_rheo = phi_rheo
        self.phi_width = phi_width
        self.log10_visc_solid = jnp.log10(viscosity_solid)
        self.log10_visc_liquid = jnp.log10(viscosity_liquid)
        self.grain_size = grain_size
        self.k_solid = k_solid
        self.k_liquid = k_liquid
        self.matprop_smooth_width = matprop_smooth_width
        self.conduction = float(conduction)
        self.convection = float(convection)
        self.grav_sep = float(grav_sep)
        self.mixing = float(mixing)
        self.eddy_diff_thermal = eddy_diff_thermal
        self.eddy_diff_chemical = eddy_diff_chemical
        self.kappah_floor = kappah_floor
        check_convective_threshold(convective_threshold)
        self.convective_threshold = float(convective_threshold)
        check_mlt_switch_width(mlt_switch_width, self.convective_threshold)
        self.mlt_switch_width = float(mlt_switch_width)
        if phase_smoothing not in ('cubic_hermite', 'tanh'):
            raise ValueError(
                f"phase_smoothing must be 'cubic_hermite' or 'tanh', got {phase_smoothing!r}"
            )
        self.phase_smoothing_tanh = 1.0 if phase_smoothing == 'tanh' else 0.0
        self.phase_smoothing_width = float(phase_smoothing_width)
        if separation_viscosity not in SEPARATION_VISCOSITY_MODES:
            raise ValueError(
                f'separation_viscosity must be one of {SEPARATION_VISCOSITY_MODES}, '
                f'got {separation_viscosity!r}'
            )
        # Explicit dispatch: a third mode added to SEPARATION_VISCOSITY_MODES
        # must fail here rather than silently fall back to 'melt'.
        if separation_viscosity == 'mixture':
            self.separation_viscosity_mixture = 1.0
        elif separation_viscosity == 'melt':
            self.separation_viscosity_mixture = 0.0
        else:
            raise ValueError(f'unhandled separation_viscosity {separation_viscosity!r}')
        if separation_buoyancy not in SEPARATION_BUOYANCY_MODES:
            raise ValueError(
                f'separation_buoyancy must be one of {SEPARATION_BUOYANCY_MODES}, '
                f'got {separation_buoyancy!r}'
            )
        self.separation_buoyancy_mixture = {'mixture': 1.0, 'solid': 0.0}[separation_buoyancy]
        check_separation_heat(separation_heat)
        self.separation_heat = separation_heat
        rheo_obj = merge_rheology(rheology, {})
        rheo_obj.__post_init__()
        check_viscosity_ceiling(viscosity_solid, rheo_obj)
        if rheo_obj.enabled:
            if not np.isfinite(viscosity_solid) or viscosity_solid <= 0.0:
                raise ValueError('viscosity_solid must be finite and positive')
            if not np.isfinite(phi_rheo) or not (0.0 <= float(phi_rheo) <= 1.0):
                raise ValueError('phi_rheo must lie in [0, 1]')
            if not np.isfinite(phi_width) or float(phi_width) <= 0.0:
                raise ValueError('phi_width must be finite and positive')
        self.rheology = rheo_obj
        self.cmb_from_node_1 = bool(cmb_from_node_1)
        self.separation_subcell = bool(separation_subcell)
        check_separation_follows_temperature(separation_follows_temperature)
        self.separation_follows_temperature = separation_follows_temperature
        check_mush_buoyancy(mush_buoyancy)
        self.mush_buoyancy = mush_buoyancy
        check_melt_viscosity(melt_viscosity)
        self.melt_viscosity = melt_viscosity

    @classmethod
    def from_parameters(cls, parameters: Any, **overrides: Any) -> 'PhaseParams':
        """Construct ``PhaseParams`` from a ``Parameters`` object, with optional keyword overrides.

        Parameters
        ----------
        parameters : Parameters
            Parsed Aragog runtime parameter container holding ``phase_solid``,
            ``phase_liquid``, ``phase_mixed``, ``energy`` and ``boundary_conditions``
            sub-containers.
        **overrides : Any
            Optional keyword arguments overriding individual :class:`PhaseParams`
            constructor fields within their valid domains.

        Returns
        -------
        PhaseParams
            Validated static material and transport parameter bundle.

        Raises
        ------
        TypeError, ValueError
            If any extracted or overridden parameter violates the domain or
            rheology ceiling checks of :class:`PhaseParams`.
        """
        kwargs: dict[str, Any] = {
            'phi_rheo': float(parameters.phase_mixed.rheological_transition_melt_fraction),
            'phi_width': float(parameters.phase_mixed.rheological_transition_width),
            'viscosity_solid': float(parameters.phase_solid.viscosity),
            'viscosity_liquid': float(parameters.phase_liquid.viscosity),
            'grain_size': float(parameters.phase_mixed.grain_size),
            'k_solid': float(parameters.phase_solid.thermal_conductivity),
            'k_liquid': float(parameters.phase_liquid.thermal_conductivity),
            'matprop_smooth_width': float(parameters.phase_mixed.matprop_smooth_width),
            'conduction': bool(parameters.energy.conduction),
            'convection': bool(parameters.energy.convection),
            'grav_sep': bool(parameters.energy.gravitational_separation),
            'mixing': bool(parameters.energy.mixing),
            'eddy_diff_thermal': float(parameters.energy.eddy_diffusivity_thermal),
            'eddy_diff_chemical': float(parameters.energy.eddy_diffusivity_chemical),
            'kappah_floor': float(parameters.energy.kappah_floor),
            'phase_smoothing': str(parameters.energy.phase_smoothing),
            'phase_smoothing_width': (
                float(parameters.phase_mixed.matprop_smooth_width) or 1.0e-2
            ),
            'separation_viscosity': str(parameters.phase_mixed.separation_viscosity),
            'convective_threshold': float(parameters.energy.convective_threshold),
            'mlt_switch_width': float(parameters.energy.mlt_switch_width),
            'separation_heat': parameters.energy.separation_heat,
            'separation_buoyancy': str(
                getattr(
                    parameters.phase_mixed, 'separation_buoyancy', SEPARATION_BUOYANCY_DEFAULT
                )
            ),
            'separation_subcell': bool(parameters.energy.separation_subcell),
            'separation_follows_temperature': parameters.energy.separation_follows_temperature,
            'rheology': getattr(parameters.phase_solid, 'rheology', None),
            'cmb_from_node_1': parameters.boundary_conditions.inner_boundary_condition
            in (2, 3),
            'melt_viscosity': parameters.phase_mixed.melt_viscosity,
            'mush_buoyancy': parameters.phase_mixed.mush_buoyancy,
        }
        kwargs.update(overrides)
        check_melt_viscosity(kwargs['melt_viscosity'], parameters.phase_mixed.const_properties)
        check_mush_buoyancy(
            kwargs['mush_buoyancy'],
            parameters.phase_mixed.cp_blend,
            parameters.phase_mixed.const_properties,
        )
        return cls(**kwargs)


class MeshArrays(eqx.Module):
    """Static mesh geometry arrays, converted from numpy Mesh once.

    All arrays are 1D JAX arrays. The transform matrices are 2D.
    """

    # Transform matrices (basic_nodes x staggered_nodes)
    d_dr_matrix: jax.Array  # d/dr transform
    quantity_matrix: jax.Array  # staggered-to-basic interpolation

    area: jax.Array  # [m^2], at basic nodes
    # Cells (N_staggered,)
    volume: jax.Array  # [m^3]
    cell_density: jax.Array  # [kg/m^3], mass over volume of each cell
    silicate_fraction: jax.Array  # [-], silicate mass over total mass of each cell
    # Geometry at basic nodes (N_basic,)
    radii_basic: jax.Array  # [m]
    mixing_length: jax.Array  # [m]
    mixing_length_sq: jax.Array  # [m^2]
    mixing_length_cu: jax.Array  # [m^3]

    # Radii at staggered nodes
    radii_stag: jax.Array  # [m]

    # Pressure profiles (1D, pre-flattened)
    P_stag: jax.Array  # [Pa] at staggered nodes
    P_basic: jax.Array  # [Pa] at basic nodes

    # dP/dr at basic nodes from Adams-Williamson EOS profile
    # (np.gradient(P_basic, r_basic) in numpy state). Stored on the mesh
    # because it only depends on the structural pressure profile, not on
    # the entropy state.
    dP_dr_basic: jax.Array  # [Pa/m] at basic nodes

    # Gravity at basic nodes
    gravity: jax.Array  # [m/s^2]

    # Gravity at staggered nodes (cell centres). Mirrors numpy's
    # ``EntropyPhaseEvaluator(gravitational_acceleration=g_stag)`` for
    # the staggered phase evaluator. Built from the external EOS
    # gravity column at staggered radii (UserDefinedEOS / Zalmoxis) or
    # scalar broadcast when the column is unavailable
    # (AdamsWilliamsonEOS).
    gravity_stag: jax.Array  # [m/s^2]

    # Top basic node: limited (mesh.top_node == 'limited'), outer-cell spacing ratio, table range
    top_limited: bool = eqx.field(static=True)
    top_ratio: float
    top_bounds: jax.Array  # [J/kg/K], (S_min, S_max)

    # Peak of _upwind_law at the interior faces, or that law (stored_separation_law) where
    # it follows the state; both None: a full search in each evaluation of the fluxes
    separation_peak: jax.Array | None = eqx.field(init=False)
    separation_table: jax.Array | None = eqx.field(init=False)
    # (separation_heat, rheology.enabled) of the stored peak, from with_separation_peak. None on
    # any other mesh, where a peak set by hand is taken as it is.
    separation_peak_law: tuple[str, bool] | None = eqx.field(
        static=True, init=False, default=None
    )

    def __init__(
        self,
        d_dr_matrix,
        quantity_matrix,
        area,
        volume,
        radii_basic,
        mixing_length,
        mixing_length_sq,
        mixing_length_cu,
        radii_stag,
        P_stag,
        P_basic,
        gravity,
        dP_dr_basic=None,
        gravity_stag=None,
        top_limited=False,
        top_ratio=1.0,
        top_bounds=(-jnp.inf, jnp.inf),
        *,
        cell_density,
        silicate_fraction=None,
        validate_rheology: bool = False,
    ):
        """Custom init so callers that predate the dP_dr_basic field
        keep working. When ``dP_dr_basic`` is not supplied we derive it
        from ``P_basic`` and ``radii_basic`` via numpy gradient (matches
        ``entropy_state._dP_dr_basic = np.gradient(P_basic, r_basic)``).
        """
        self.d_dr_matrix = d_dr_matrix
        self.quantity_matrix = quantity_matrix
        self.area = area
        self.volume = volume
        self.cell_density = jnp.asarray(cell_density)
        self.silicate_fraction = (
            jnp.ones_like(self.cell_density)
            if silicate_fraction is None
            else jnp.asarray(silicate_fraction)
        )
        self.radii_basic = radii_basic
        self.mixing_length = mixing_length
        self.mixing_length_sq = mixing_length_sq
        self.mixing_length_cu = mixing_length_cu
        self.radii_stag = radii_stag
        self.P_stag = P_stag
        cells = (jnp.size(radii_basic) - 1,)
        for name in ('radii_stag', 'P_stag', 'volume', 'cell_density', 'silicate_fraction'):
            if jnp.shape(getattr(self, name)) != cells:
                raise ValueError(f'{name} must have one value per cell, shape {cells}')
        self.P_basic = P_basic
        self.gravity = gravity
        if dP_dr_basic is None:
            import numpy as _np

            dP_dr_basic = jnp.asarray(
                _np.gradient(_np.asarray(P_basic), _np.asarray(radii_basic))
            )
        self.dP_dr_basic = dP_dr_basic
        # Default ``gravity_stag`` to a midpoint average of ``gravity``
        # so callers that don't supply a per-staggered profile still
        # see a reasonable approximation. ``from_numpy_mesh`` overrides
        # this with the EOS-interpolated value at staggered radii
        # whenever the column is available.
        if gravity_stag is None:
            g_arr = jnp.asarray(gravity)
            gravity_stag = 0.5 * (g_arr[:-1] + g_arr[1:])
        self.gravity_stag = jnp.asarray(gravity_stag)
        self.top_limited, self.top_ratio = bool(top_limited), float(top_ratio)
        self.top_bounds = jnp.asarray(top_bounds, dtype=float)
        self.separation_peak = self.separation_table = None
        if validate_rheology:
            self.validate_for_rheology()

    def validate_for_rheology(self) -> None:
        """Validate static mesh invariants required when solid-state rheology is enabled.

        Returns
        -------
        None
            Returns ``None`` when all mesh invariants hold.

        Raises
        ------
        ValueError
            If eager ``radii_basic`` [m] has fewer than 3 nodes or is not finite,
            strictly positive, and strictly increasing; if ``mixing_length`` [m]
            is non-finite or negative; if ``P_basic`` or ``P_stag`` [Pa] is
            non-finite or below ``-1.0`` Pa; or if ``gravity`` [m/s^2] is
            non-finite or non-positive.
        """
        if not isinstance(self.radii_basic, jax.core.Tracer):
            r_b = np.asarray(self.radii_basic, dtype=float).ravel()
            if (
                r_b.size < 3
                or not np.all(np.isfinite(r_b))
                or r_b[0] <= 0.0
                or not np.all(np.diff(r_b) > 0.0)
            ):
                raise ValueError(
                    'basic-node radii must be finite, positive, and strictly increasing with >= 3 nodes'
                )
        if not isinstance(self.mixing_length, jax.core.Tracer):
            ml = np.asarray(self.mixing_length, dtype=float).ravel()
            if not np.all(np.isfinite(ml)) or np.any(ml < 0.0):
                raise ValueError('basic-node mixing_length must be finite and non-negative')
        if not isinstance(self.P_basic, jax.core.Tracer):
            p_b = np.asarray(self.P_basic, dtype=float).ravel()
            if not np.all(np.isfinite(p_b)) or np.any(p_b < -1.0):
                raise ValueError(
                    'pressure at basic and staggered nodes must be finite and >= -1.0 Pa'
                )
        if not isinstance(self.P_stag, jax.core.Tracer):
            p_s = np.asarray(self.P_stag, dtype=float).ravel()
            if not np.all(np.isfinite(p_s)) or np.any(p_s < -1.0):
                raise ValueError(
                    'pressure at basic and staggered nodes must be finite and >= -1.0 Pa'
                )
        if not isinstance(self.gravity, jax.core.Tracer):
            g_b = np.asarray(self.gravity, dtype=float).ravel()
            if not np.all(np.isfinite(g_b)) or np.any(g_b <= 0.0):
                raise ValueError('gravity at basic nodes must be finite and positive')

    @staticmethod
    def from_numpy_mesh(mesh, *, validate_rheology: bool = False) -> 'MeshArrays':
        """Build from a numpy Aragog Mesh object."""
        P_basic_arr = np.asarray(mesh.basic_pressure).ravel()
        r_basic_arr = np.asarray(mesh.basic.radii).ravel()
        r_stag_arr = np.asarray(mesh.staggered.radii).ravel()
        return MeshArrays(
            d_dr_matrix=jnp.asarray(mesh._d_dr_transform),
            quantity_matrix=jnp.asarray(mesh._quantity_transform),
            area=jnp.asarray(np.asarray(mesh.basic.area).ravel()),
            volume=jnp.asarray(np.asarray(mesh.basic.volume).ravel()),
            cell_density=np.ravel(mesh.staggered_effective_density),
            silicate_fraction=np.ravel(mesh.silicate_fraction),
            radii_basic=jnp.asarray(r_basic_arr),
            radii_stag=jnp.asarray(r_stag_arr),
            mixing_length=jnp.asarray(np.asarray(mesh.basic.mixing_length).ravel()),
            mixing_length_sq=jnp.asarray(np.asarray(mesh.basic.mixing_length_squared).ravel()),
            mixing_length_cu=jnp.asarray(np.asarray(mesh.basic.mixing_length_cubed).ravel()),
            P_stag=jnp.asarray(np.asarray(mesh.staggered_pressure).ravel()),
            P_basic=jnp.asarray(P_basic_arr),
            # SPIDER-parity dP/dr at basic nodes via numpy gradient (matches
            # entropy_state._dP_dr_basic = np.gradient(P_basic, r_basic)).
            dP_dr_basic=jnp.asarray(np.gradient(P_basic_arr, r_basic_arr)),
            # Per-node gravity profile when the external mesh file
            # carries eos_gravity (UserDefinedEOS / Zalmoxis path),
            # else scalar broadcast. The per-node array is aligned to
            # the same basic-node grid as area / volume / mixing_length,
            # so the MLT buoyancy cascade in compute_mlt picks up the
            # radial dependence without any downstream broadcasting
            # change. Scalar fallback chain:
            # mesh.eos._gravitational_acceleration (AdamsWilliamsonEOS),
            # mesh.settings.gravitational_acceleration (external EOS
            # without the private attribute), then 9.81 m/s^2.
            gravity=_build_gravity_array(mesh, r_stag=False),
            # Same construction at the staggered radii. Mirrors numpy's
            # entropy_solver.py ``g_stag = np.interp(r_stag, eos_radius,
            # eos_gravity)`` (with scalar fallback). Aligned to the
            # staggered grid.
            gravity_stag=_build_gravity_array(mesh, r_stag=True),
            top_limited=getattr(mesh, 'top_node', 'linear') == 'limited',
            top_ratio=getattr(mesh, 'top_ratio', 1.0),
            top_bounds=getattr(mesh, 'top_bounds', (-np.inf, np.inf)),
            validate_rheology=validate_rheology,
        )


def entropy_at_basic_nodes(mesh: MeshArrays, S: jax.Array) -> jax.Array:
    """Entropy at the basic nodes [J/kg/K], with the surface node of ``aragog.mesh``."""
    S_basic = mesh.quantity_matrix @ S
    if mesh.top_limited:
        S_min = mesh.top_bounds[0]
        node = top_node_entropy(S, mesh.top_ratio, S_min, xp=jnp, linear=S_basic[-1])
    else:
        node = jnp.where(S[-1] > S[-2], S[-1], S_basic[-1])
    return S_basic.at[-1].set(node)


# ---------------------------------------------------------------------------
# Per-basic-node gravity array builder (used by MeshArrays.from_numpy_mesh)
# ---------------------------------------------------------------------------


def _build_gravity_array(mesh, r_stag: bool = False) -> 'jax.Array':
    """Return the per-node gravity array for a numpy Aragog mesh.

    Per-node profile is preferred when the external mesh file (eos_method=2,
    UserDefinedEOS / Zalmoxis path) carries an eos_gravity column aligned
    with an eos_radius grid. Interpolates that column onto the aragog
    target radii using numpy linear interpolation. Falls back to a
    scalar broadcast from the pressure-EOS attribute or the mesh.settings
    default when the external profile is not available (AdamsWilliamsonEOS,
    dummy structure, or a short-circuited setup path).

    Parameters
    ----------
    r_stag : bool, default False
        Target grid: False -> basic-node radii (default), True ->
        staggered-node radii.
    """
    if r_stag:
        r_target = np.asarray(mesh.staggered.radii).ravel()
    else:
        r_target = np.asarray(mesh.basic.radii).ravel()
    # ``r_basic`` aliases the requested target grid (basic by default,
    # staggered when r_stag=True) to keep the diagnostic logging below
    # readable.
    r_basic = r_target
    # Real Aragog Mesh objects expose the loaded EOS columns on
    # mesh.settings (which aliases Parameters.mesh) after
    # Parameters.__post_init__ has run np.loadtxt on the eos_file. Test
    # stubs supply mesh.parameters directly. Tolerate both layouts.
    _eos_src = None
    for attr in ('settings', 'parameters'):
        _candidate = getattr(mesh, attr, None)
        if _candidate is not None and hasattr(_candidate, 'eos_gravity'):
            _eos_src = _candidate
            break
    if _eos_src is None:
        _eos_src = mesh
    eos_gravity_arr = np.asarray(getattr(_eos_src, 'eos_gravity', []), dtype=float).ravel()
    eos_radius_arr = np.asarray(getattr(_eos_src, 'eos_radius', []), dtype=float).ravel()
    if eos_gravity_arr.size > 1 and eos_radius_arr.size == eos_gravity_arr.size:
        # Monotonicity guard: PchipInterpolator silently produces
        # wrong results if x is not monotonically increasing. Zalmoxis
        # writes radius CMB-outward, but an external EOS file could in
        # principle be reversed; catch that rather than silently
        # corrupting gravity.
        if not np.all(np.diff(eos_radius_arr) > 0):
            raise ValueError(
                'eos_radius is not monotonically increasing; '
                'PchipInterpolator would silently corrupt the gravity '
                'profile. Sort columns 0 and 3 of the external EOS '
                'file so radius is monotonic.'
            )
        # PchipInterpolator (C^1 monotone cubic Hermite) for parity
        # with the pressure and density interpolations in
        # mesh.pressure_eos. Gravity is smooth wherever density is
        # smooth, so the cubic Hermite has no overshoot risk like the
        # solidus/liquidus 1-D entropy curves (where PCHIP was
        # rejected; see eos.entropy._load_spider_phase_boundary).
        if not np.all(np.isfinite(eos_gravity_arr)):
            raise ValueError('gravity profile eos_gravity must be finite on every row')
        g_basic = PchipInterpolator(eos_radius_arr, eos_gravity_arr)(r_basic)
        return jnp.asarray(positive_gravity(g_basic, 'interpolated mesh nodes'))
    # Scalar fallback chain. Mirrors the numpy reference in
    # entropy_solver.py::_initialize_internals: try the pressure-EOS
    # attribute first, then mesh.settings, then mesh.parameters. Both
    # ``settings`` and ``parameters`` are consulted because configs
    # populated via the attrs facade live on mesh.parameters and configs
    # built via the dataclass parser live on mesh.settings; reading only
    # one would silently fall through. If neither carries the field we
    # raise instead of defaulting to Earth gravity, since silently using
    # 9.81 m/s^2 on a non-Earth planet produces wrong physics.
    settings_src = getattr(mesh, 'settings', None) or getattr(mesh, 'parameters', None) or mesh
    _eos_g = getattr(mesh.eos, '_gravitational_acceleration', None)
    if _eos_g is None:
        _eos_g = getattr(settings_src, 'gravitational_acceleration', None)
    if _eos_g is None:
        raise ValueError(
            'No gravitational_acceleration available on mesh.eos, mesh.settings, '
            'or mesh.parameters and no per-node eos_gravity profile present. '
            'Set ``gravitational_acceleration`` on the mesh config (or supply '
            'an external EOS file with a gravity column) before constructing '
            'the JAX phase parameters.'
        )
    return jnp.asarray(positive_gravity(np.full(r_basic.size, float(_eos_g)), 'mesh nodes'))


# ---------------------------------------------------------------------------
# JAX tanh_weight (replaces aragog.utilities.tanh_weight)
# ---------------------------------------------------------------------------


def tanh_weight(x: jax.Array, threshold: float, width: float) -> jax.Array:
    """Smooth step function: 0.5 * (1 + tanh((x - threshold) / width))."""
    return 0.5 * (1.0 + jnp.tanh((x - threshold) / width))


def spider_get_smoothing(gphi: jax.Array, smooth_width: float) -> jax.Array:
    """SPIDER two-branch tanh phase smoothing (port of ``util.c:245-270``).

    For ``gphi > 0.5`` ramps down to zero near gphi=1; for ``gphi <= 0.5``
    ramps up from zero near gphi=0. The branches meet continuously at
    gphi=0.5. Matches numpy ``_spider_get_smoothing`` in
    ``entropy_state.py`` used when ``phase_smoothing='tanh'``.

    ``smooth_width`` is the tanh transition width in gphi units (SPIDER
    ``matprop_smooth_width``, default 0.01).
    """
    w_safe = jnp.maximum(smooth_width, 1.0e-30)
    upper = 0.5 * (1.0 - jnp.tanh((gphi - 1.0) / w_safe))
    lower = 0.5 * (1.0 + jnp.tanh(gphi / w_safe))
    return jnp.where(gphi > 0.5, upper, lower)


def phase_boundary_smoothing(
    gphi: jax.Array,
    params: PhaseParams,
) -> jax.Array:
    """Blend of cubic-Hermite and SPIDER tanh smoothing selected by
    ``params.phase_smoothing_tanh`` (0.0 or 1.0). Keeps the trace static.

    Cubic Hermite: ``16 * g_clip^2 * (1 - g_clip)^2`` with hard clip to
    [0,1]. Provides intermediate-phi damping (smth=0.32 at gphi=0.83).

    SPIDER tanh: two-branch tanh with width ``params.phase_smoothing_width``
    (default 0.01). smth ≈ 1 across [0.05, 0.95].
    """
    gphi_clip = jnp.clip(gphi, 0.0, 1.0)
    smth_cubic = 16.0 * gphi_clip**2 * (1.0 - gphi_clip) ** 2
    smth_tanh = spider_get_smoothing(gphi, params.phase_smoothing_width)
    w = params.phase_smoothing_tanh
    return w * smth_tanh + (1.0 - w) * smth_cubic


# ---------------------------------------------------------------------------
# Phase evaluation (replaces EntropyPhaseEvaluator.update)
# ---------------------------------------------------------------------------


def blend_viscosity_with_solid_jax(
    phi: jax.Array,
    smth: jax.Array,
    log10_eta_solid: jax.Array | float,
    log10_eta_melt: jax.Array | float,
    params: PhaseParams,
) -> jax.Array:
    """Blend solid and liquid dynamic viscosities across the mushy zone.

    Parameters
    ----------
    phi : jax.Array
        Mass melt fraction (dimensionless, in ``[0, 1]``).
    smth : jax.Array
        Two-phase boundary smoothing weight (dimensionless, in ``[0, 1]``).
    log10_eta_solid : jax.Array or float
        Base-10 logarithm of the solid-branch dynamic viscosity ``log10(eta_solid [Pa s])``,
        finite real scalar or array.
    log10_eta_melt : jax.Array or float
        The same for the melt, finite real scalar or array.
    params : PhaseParams
        Static phase parameters providing ``phi_rheo``, ``phi_width`` and
        ``rheology.visc_single_threshold``.

    Returns
    -------
    jax.Array
        Blended dynamic viscosity [Pa s], strictly positive in ``(0, +inf)``.
    """
    w = tanh_weight(phi, params.phi_rheo, params.phi_width)
    log_visc_mixed = (1.0 - w) * log10_eta_solid + w * log10_eta_melt
    log_visc_single = jnp.where(
        phi > params.rheology.visc_single_threshold, log10_eta_melt, log10_eta_solid
    )
    log_visc = smth * log_visc_mixed + (1.0 - smth) * log_visc_single
    return 10.0**log_visc


def evaluate_phase(
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    P: jax.Array,
    S: jax.Array,
    *,
    include_rheology: bool = True,
) -> PhaseProperties:
    """Compute all material properties at (P, S) nodes.

    Parameters
    ----------
    eos : EntropyEOS_JAX
        JAX EOS tables.
    params : PhaseParams
        Static material parameters.
    P : jax.Array
        Pressure [Pa], 1D.
    S : jax.Array
        Entropy [J/kg/K], 1D.
    include_rheology : bool, default True
        When True and ``params.rheology.enabled`` is True, evaluate
        Arrhenius diffusion-creep viscosity and Byerlee yield stress
        for the solid branch.

    Returns
    -------
    PhaseProperties
        All material properties at the given nodes.
    """
    # SPIDER-parity single-pass evaluation: T, rho, Cp, alpha, dTdPs, k
    # all derived from one shared (S_sol, S_liq, gphi, smth, phase-boundary)
    # cache, with the smth-blend mixed<->single matching numpy
    # EntropyPhaseEvaluator._update_eos.
    state = eos.compute_phase_state(
        P,
        S,
        k_solid=params.k_solid,
        k_liquid=params.k_liquid,
        matprop_smooth_width=params.matprop_smooth_width,
        mush_buoyancy=params.mush_buoyancy,
    )
    phi = state.melt_fraction
    log10_visc_melt = params.log10_visc_liquid
    if params.melt_viscosity != 'constant':
        law = MELT_VISCOSITY_LAWS[params.melt_viscosity]
        log10_visc_melt = law(state.temperature, P, xp=jnp)

    eta_diff = None
    tau_y = None
    w_blend = tanh_weight(phi, params.phi_rheo, params.phi_width)
    visc_solid_weight = state.smth * (1.0 - w_blend) + (1.0 - state.smth) * jnp.where(
        phi > params.rheology.visc_single_threshold, 0.0, 1.0
    )
    if params.rheology.enabled and include_rheology:
        visc_solid = 10.0**params.log10_visc_solid
        p_pos = jnp.maximum(P, 0.0)
        eta_diff = _compute_arrhenius_viscosity_core(
            state.temperature,
            p_pos,
            viscosity_solid=visc_solid,
            g_homologous=params.rheology.g_homologous,
            solidus_temperature=state.solidus_temperature,
            t_sol_0=params.rheology.t_sol_0,
            dt_sol_dp=params.rheology.dt_sol_dp,
            arrhenius_t_ref=params.rheology.arrhenius_t_ref,
            r_gas=R_GAS,
            viscosity_max_log10=params.rheology.viscosity_max_log10,
            water_prefactor=params.rheology.water_prefactor,
            xp=jnp,
            activation_energy=params.rheology.activation_energy,
            activation_volume=params.rheology.activation_volume,
            activation_volume_decay_pressure=params.rheology.activation_volume_decay_pressure,
        )
        tau_y = _compute_yield_stress_core(
            p_pos,
            yield_stress_c=params.rheology.yield_stress_c,
            yield_stress_mu=params.rheology.yield_stress_mu,
            yield_stress_max=params.rheology.yield_stress_max,
            xp=jnp,
        )
        log10_eta_solid = jnp.log10(jnp.maximum(eta_diff, jnp.finfo(float).tiny))
    else:
        log10_eta_solid = params.log10_visc_solid
    viscosity = blend_viscosity_with_solid_jax(
        phi, state.smth, log10_eta_solid, log10_visc_melt, params
    )
    kinematic_viscosity = viscosity / state.density

    return PhaseProperties(
        temperature=state.temperature,
        density=state.density,
        heat_capacity=state.heat_capacity,
        flow_heat_capacity=state.flow_heat_capacity,
        thermal_expansivity=state.thermal_expansivity,
        dTdPs=state.dTdPs,
        melt_fraction=phi,
        viscosity=viscosity,
        kinematic_viscosity=kinematic_viscosity,
        thermal_conductivity=state.thermal_conductivity,
        latent_heat=state.latent_heat,
        solidus_temperature=state.solidus_temperature,
        eta_diff=eta_diff,
        tau_y=tau_y,
        smth=state.smth,
        temperature_slope=state.temperature_slope,
        visc_solid_weight=visc_solid_weight,
        log10_visc_melt=log10_visc_melt,
    )


# ---------------------------------------------------------------------------
# Relative velocity (gravitational separation, Abe 1995)
# ---------------------------------------------------------------------------


VISCOSITY_FLOOR = 1e-10  # smallest drag viscosity in the settling speed [Pa s]


def relative_velocity(
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    P: jax.Array,
    density: jax.Array,
    melt_fraction: jax.Array,
    gravity: jax.Array,
    viscosity: jax.Array,
    log10_visc_melt: jax.Array | None = None,
) -> jax.Array:
    """Melt-solid relative velocity for gravitational separation [m/s].

    Three-regime mobility model, the permeability over porosity that
    multiplies (rho_s - rho_l) g / eta (Abe 1995, Bower et al. 2018 section 2.1;
    SPIDER convention): Blake-Kozeny-Carman -> Rumpf-Gupte -> Stokes settling.
    The contrast is signed: the velocity is negative where the melt is denser.
    ``params.separation_buoyancy_mixture`` above 0.5 puts ``1 - phi`` on the BKC and RG
    terms (McKenzie 1984); otherwise the buoyancy is against the solid (Abe 1995).

    The drag viscosity is set by ``params.separation_viscosity_mixture``:
    0.0 uses the viscosity of the melt, ``10**log10_visc_melt`` (with
    ``melt_viscosity = 'constant'`` it can be left out), as SPIDER's
    ``GetGravitationalHeatFlux``; 1.0 uses the rheological-transition-blended
    mixture ``viscosity`` argument, so settling locks up through the same
    phi_rheo transition that sets the bulk rheology.
    """
    rho_s = eos._lookup_at_phase_boundary('density', P, 'solid')
    rho_l = eos._lookup_at_phase_boundary('density', P, 'melt')
    d = params.grain_size
    if log10_visc_melt is None:
        if params.melt_viscosity != 'constant':
            raise ValueError(
                f'melt_viscosity = {params.melt_viscosity!r} needs log10_visc_melt at the nodes'
            )
        log10_visc_melt = params.log10_visc_liquid
    eta_melt = 10.0**log10_visc_melt
    eta_l = jnp.where(params.separation_viscosity_mixture > 0.5, viscosity, eta_melt)

    # Porosity (volume fraction of melt) from densities. Smoothed with
    # sqrt-based soft clip + soft max so the CVODE BDF predictor sees a
    # C^infty RHS (mirrors entropy_phase.py:421-438 and the solver-order
    # regression it avoids).
    drho = rho_s - rho_l
    eps = 1.0e-3
    drho_smoothmax = 0.5 * (drho + 1.0 + jnp.sqrt((drho - 1.0) ** 2 + eps * eps))
    porosity_raw = (rho_s - density) / drho_smoothmax
    eps_p = 1.0e-3
    p_lo = 0.5 * (porosity_raw + jnp.sqrt(porosity_raw * porosity_raw + eps_p * eps_p))
    hi_u = 1.0 - p_lo
    porosity = 1.0 - 0.5 * (hi_u + jnp.sqrt(hi_u * hi_u + eps_p * eps_p))

    por = jnp.maximum(porosity, 1e-20)
    one_m_por = jnp.maximum(1.0 - porosity, 1e-20)

    # Three mobility regimes (permeability / porosity)
    F_bkc = d**2 * por**2 / (one_m_por**2 * 1000.0)
    F_rg = d**2 * por**4.5 * (5.0 / 7.0)
    F_stokes = d**2 * 2.0 / 9.0

    # Smooth regime switching at the equal-density-ratio crossings:
    # BKC -> RG at zeta_1 = 0.0769452 (1.7e-5 below the exact BKC-RG
    # crossing), RG -> Stokes at zeta_2 = 0.771462 (exact).
    w_rg = tanh_weight(porosity, 0.0769452, 0.02)
    w_stokes = tanh_weight(porosity, 0.771462, 0.05)
    F_matrix = (1.0 - w_rg) * F_bkc + (w_rg - w_stokes) * F_rg
    F_matrix = (
        jnp.where(params.separation_buoyancy_mixture > 0.5, 1.0 - porosity, 1.0) * F_matrix
    )
    F = jnp.maximum(F_matrix + w_stokes * F_stokes, 0.0)

    # Signed contrast, positive outward (melt rising), as the numpy path.
    return drho * gravity * F / jnp.maximum(eta_l, VISCOSITY_FLOOR)


# Intervals of the stored law, 1024: the first 3 rounds of the search end on its melt fractions.
STORED_INTERVALS = (GRID - 1) * ((GRID - 1) // 2) ** 2


def phase_boundaries_at(
    eos: EntropyEOS_JAX, mesh: MeshArrays, place: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pressure [Pa], solidus and liquidus entropy [J/kg/K] at the node numbers ``place``; the
    pressure is linear between the basic nodes."""
    P = jnp.interp(place, jnp.arange(mesh.P_basic.size), mesh.P_basic)
    return P, eos.solidus_entropy(P), eos.liquidus_entropy(P)


def separation_law(
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    mesh: MeshArrays,
    log10_eta_solid: jax.Array | None = None,
) -> Callable:
    """Flux law of gravitational separation at the pressures of the interior faces.

    Mirrors ``EntropyState.separation_law``: ``law(x)`` is the mass flux of the melt against the
    crystals [kg/m^2/s], positive upward, for melt fractions ``x`` in [0, 1] of shape
    ``(m, n_faces)``; ``law(x, place)`` is that at the pressures of the node numbers ``place``.
    ``log10_eta_solid`` is the log10 viscosity of the solid [Pa s] at each face; the configured
    one if None.
    """
    P, gravity = mesh.P_basic[1:-1], mesh.gravity[1:-1]
    faces = P, eos.solidus_entropy(P), eos.liquidus_entropy(P)
    log10_eta = params.log10_visc_solid if log10_eta_solid is None else log10_eta_solid

    def law(x, place=None):
        P, solidus, liquidus = faces if place is None else phase_boundaries_at(eos, mesh, place)
        phase = evaluate_phase(
            eos, params, P, solidus + x * (liquidus - solidus), include_rheology=False
        )
        log10_melt = phase.log10_visc_melt
        eta = blend_viscosity_with_solid_jax(
            phase.melt_fraction, phase.smth, log10_eta, log10_melt, params
        )
        speed = relative_velocity(eos, params, P, phase.density, x, gravity, eta, log10_melt)
        weight = phase_boundary_smoothing(x, params)
        return phase.density * x * (1.0 - x) * speed * weight

    return jax.vmap(law)


def separation_heat_law(
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    mesh: MeshArrays,
    log10_eta_solid: jax.Array | None = None,
) -> Callable:
    """Law of the heat flux of separation [W/m^2] that belongs to :func:`separation_law`."""
    heat = heat_of_moving_melt(eos, mesh.P_basic[1:-1], params.separation_heat)
    return heat_flux_law(separation_law(eos, params, mesh, log10_eta_solid), *heat)


def _upwind_law(eos, params, mesh, log10_eta_solid=None) -> Callable:
    """Flux law for the extremum at a face.

    The interval heat per kg is constant at a face. Its extremum occurs at
    the mass flux extremum, so the mass flux [kg/m²/s] sets the transport.
    Phase heat depends on melt fraction and requires the heat flux [W/m²].
    """
    law = separation_law if params.separation_heat == 'interval' else separation_heat_law
    return law(eos, params, mesh, log10_eta_solid)


def _as_heat(transfer, params, latent_heat):
    """Return heat flux [W/m²] with the interval heat [J/kg] applied to mass flux only."""
    return transfer * latent_heat if params.separation_heat == 'interval' else transfer


@jax.jit
def _flux_between_cells(cells, peak, eos, params, mesh) -> jax.Array:
    """Flux of :func:`_upwind_law` at interior faces, zero with separation off. ``cells``
    holds the melt fraction below and above each face, with ``params.separation_subcell`` the
    places of the 2 values and, where the law follows the state, log10 of the solid viscosity."""
    below, above, *solid = cells
    places, solid = (solid[:2], solid[2:]) if params.separation_subcell else ((), solid)

    def flux():
        law = _upwind_law(eos, params, mesh, *solid)
        return face_flux(law, below, above, peak, *places, xp=jnp)

    return jax.lax.cond(params.grav_sep > 0.0, flux, lambda: jnp.zeros(peak.shape))


_separation_flux = jax.custom_jvp(_flux_between_cells)


@functools.partial(_separation_flux.defjvp, symbolic_zeros=True)
def _slopes_between_cells(at, change):
    """The slopes in ``cells``, taken once per face, because a face depends on its own values
    alone. A Jacobian by rows then multiplies them and does not run the transposed law, with its
    table lookups, for each row. The other arguments are differentiated only if they change."""

    def is_zero(x):
        return isinstance(x, SymbolicZero)

    cells, fixed = at[0], at[1:]
    flux, linear = jax.linearize(lambda c: _flux_between_cells(c, *fixed), cells)
    total = jnp.zeros_like(flux)
    for i, dx in enumerate(change[0]):
        if not is_zero(dx):
            total = total + linear([jnp.full_like(x, j == i) for j, x in enumerate(cells)]) * dx
    if not all(is_zero(x) for x in jax.tree.leaves(change[1:])):
        filled = jax.tree.map(
            lambda x: np.zeros(x.shape, x.dtype) if is_zero(x) else x, change[1:]
        )
        total = total + jax.jvp(lambda *f: _flux_between_cells(cells, *f), fixed, filled)[1]
    return flux, total


@jax.jit
def stored_separation_law(
    eos: EntropyEOS_JAX, params: PhaseParams, mesh: MeshArrays
) -> jax.Array:
    """The upwind flux law with the drag of the mixture, for every viscosity of the solid.

    The viscosity blend is linear in log10 of the solid viscosity ``eta``, so at each melt
    fraction ``x`` is ``ln(|law| / (x (1 - x))) = a + b log10(eta)`` with ``a`` and ``b`` that do
    not depend on the state.

    Returns
    -------
    jax.Array, shape (1025, n_faces, 2)
        ``a`` and ``b`` for ``eta`` in Pa s and ``law`` in W/m² for phase heat
        or kg/m²/s for interval heat, at evenly spaced melt fractions from 0 to 1.
    """
    # the ratio has a finite limit at x = 0 and 1, taken 1e-9 inside
    x = jnp.clip(jnp.linspace(0.0, 1.0, STORED_INTERVALS + 1), 1e-9, 1.0 - 1e-9)[:, None]
    x = x * jnp.ones(mesh.area.size - 2)

    def log_ratio(log10_eta):
        flux = _upwind_law(eos, params, mesh, jnp.full(x.shape[1], log10_eta))(x)
        return jnp.log(jnp.maximum(jnp.abs(flux) / (x * (1.0 - x)), jnp.finfo(float).tiny))

    at_1_pa_s = log_ratio(0.0)
    return jnp.stack([at_1_pa_s, log_ratio(1.0) - at_1_pa_s], axis=-1)


def peak_of_stored_law(stored: jax.Array, log10_eta_solid: jax.Array) -> jax.Array:
    """Peak of the upwind flux law for the solid viscosities ``log10_eta_solid`` [log10 Pa s].

    The search of :func:`aragog.separation.peak_melt_fraction` on the law of
    :func:`stored_separation_law`: the first 3 rounds take melt fractions that are stored, the
    last 2 rounds take the polynomial of degree 4 through the 5 stored values around the best
    one (Newton's forward differences). For dense melt with a very small
    separation flux, the search can locate the peak less accurately.
    """
    intervals, faces = stored.shape[0] - 1, jnp.arange(stored.shape[1])

    def log_ratio(node):
        return stored[node, faces, 0] + stored[node, faces, 1] * log10_eta_solid

    def stored_law(x):
        return x * (1.0 - x) * jnp.exp(log_ratio(jnp.round(x * intervals).astype(int)))

    best = peak_melt_fraction(stored_law, faces.size, xp=jnp, rounds=3)
    first = jnp.clip(jnp.round(best * intervals).astype(int) - 2, 0, intervals - 4)
    differences = [log_ratio(first + jnp.arange(5)[:, None])]
    for _ in range(4):
        differences.append(jnp.diff(differences[-1], axis=0))

    def law_between(x):
        step, ratio = x * intervals - first, 0.0
        for k in reversed(range(5)):
            ratio = differences[k][0] + ratio * (step - k) / (k + 1)
        return x * (1.0 - x) * jnp.exp(ratio)

    lo, hi = jnp.maximum(best - 1.0 / intervals, 0.0), jnp.minimum(best + 1.0 / intervals, 1.0)
    return peak_melt_fraction(law_between, faces.size, jnp, lo, hi, rounds=ROUNDS - 3)


@jax.jit
def _find_peak(
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    mesh: MeshArrays,
    log10_eta_solid: jax.Array | None = None,
) -> jax.Array:
    """Peak of :func:`_upwind_law`; 0 with separation off."""
    n_faces = mesh.area.size - 2
    return jax.lax.cond(
        params.grav_sep > 0.0,
        lambda: peak_melt_fraction(
            _upwind_law(eos, params, mesh, log10_eta_solid), n_faces, xp=jnp
        ),
        lambda: jnp.zeros(n_faces),
    )


# compiled once per shape of the inputs; cvode_jax.clear_jit_cache drops them
SEPARATION_PROGRAMS = (_find_peak, stored_separation_law, _flux_between_cells)


def with_separation_peak(
    mesh: MeshArrays, eos: EntropyEOS_JAX, params: PhaseParams
) -> MeshArrays:
    """``mesh`` with the peak of :func:`_upwind_law`, so that 1 search serves a whole solve.

    Where the law follows the state (solid rheology with the drag viscosity of the mixture) the
    mesh gets the stored law instead, and each evaluation searches its peak. Both are None with
    separation off, also if ``mesh`` holds those of another law, and where the stored form does
    not hold: a melt below ``VISCOSITY_FLOOR``, a solid that can exceed 1e50 Pa s (its peak can be
    too narrow for the stored values), or a viscosity that can step at the peak, from a switch
    above a melt fraction of 0.5 or a smoothing so broad that the 2 sides of 0.5 differ (above
    ``MATPROP_SMOOTH_WIDTH_WARN_MAX``). ``EntropySolver`` checks that the law has 1 peak; the JAX
    path does not, so ``params`` and ``eos`` must hold the settings and the tables that the solver
    has accepted. Tables that leave no heat for the phase change raise ``ValueError``
    (:func:`aragog.separation.check_moving_melt_heat`). This check reads plain values, so call the
    function outside ``jax.jit``.
    """

    def with_values(peak, table):
        """Mark the new mesh with the heat law and the solid rheology used by the search."""
        result = eqx.tree_at(
            lambda m: (m.separation_peak, m.separation_table),
            mesh,
            (peak, table),
            is_leaf=lambda x: x is None,
        )

        # Static fields lie outside the leaves that tree_at replaces.
        key = (params.separation_heat, params.rheology.enabled)
        object.__setattr__(result, 'separation_peak_law', key)
        return result

    mesh = with_values(None, None)
    if not params.grav_sep > 0.0:
        return mesh
    pressure = mesh.P_basic[1:-1]
    ends = heat_of_moving_melt(eos, pressure, params.separation_heat)
    checked = jax.lax.stop_gradient((pressure, *ends))  # plain values also under jax.grad
    check_moving_melt_heat(*(np.asarray(value) for value in checked))
    if params.rheology.enabled and params.separation_viscosity_mixture > 0.5:
        holds = (
            (
                params.melt_viscosity != 'constant'
                or 10.0**params.log10_visc_liquid >= VISCOSITY_FLOOR
            )
            and params.rheology.viscosity_max_log10 <= 50.0
            and params.rheology.visc_single_threshold <= 0.5
            and params.matprop_smooth_width <= MATPROP_SMOOTH_WIDTH_WARN_MAX
        )
        return with_values(None, stored_separation_law(eos, params, mesh)) if holds else mesh
    return with_values(_find_peak(eos, params, mesh), None)


# ---------------------------------------------------------------------------
# MLT eddy diffusivity (replaces the MLT block in EntropyState.update)
# ---------------------------------------------------------------------------


def _mlt_factor_powers(q_mlt: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ``(q**0.25, q**0.75)`` with a finite derivative at ``q = 0``.

    Parameters
    ----------
    q_mlt : jax.Array
        Viscous mixing-length factor [-], ``>= 0``; it is 0 where the viscous length vanishes.

    Returns
    -------
    tuple of jax.Array
        ``q**0.25`` and ``q**0.75``; equal to the plain powers for ``q > 0`` and 0 at ``q = 0``,
        where the derivative is 0 instead of the NaN of ``inf * 0``.
    """
    q_pos = q_mlt > 0.0
    q_safe = jnp.where(q_pos, q_mlt, 1.0)
    return jnp.where(q_pos, q_safe**0.25, 0.0), jnp.where(q_pos, q_safe**0.75, 0.0)


def compute_mlt(
    dSdr: jax.Array,
    phase_basic: PhaseProperties,
    mesh: MeshArrays,
    params: PhaseParams,
    theta: jax.Array | float | None = None,
    return_aux: bool = False,
    return_q_025: bool = False,
    surface_floor: bool = True,
) -> tuple[jax.Array, ...]:
    """Compute MLT eddy diffusivity from the entropy gradient.

    Parameters
    ----------
    dSdr : jax.Array
        Entropy gradient at basic nodes [J/kg/K/m].
    phase_basic : PhaseProperties
        Material properties at basic nodes.
    mesh : MeshArrays
        Mesh geometry.
    params : PhaseParams
        Static parameters.
    theta : jax.Array or float, optional
        Frank-Kamenetskii contrast for viscous mixing-length rescaling.
    return_aux : bool, default False
        When True, also return ``(reynolds, viscous_velocity)`` as the
        third and fourth elements of the returned tuple.
    return_q_025 : bool, default False
        When True together with ``return_aux``, also append ``q_mlt**0.25``
        as the fifth element of the returned tuple.
    surface_floor : bool
        False under a prescribed surface temperature (outer BC 5): the kappa_h floor does
        not act at the surface node.

    Returns
    -------
    tuple of jax.Array
        ``(kappa_h, kappa_c)`` when ``return_aux`` is False;
        ``(kappa_h, kappa_c, reynolds, viscous_velocity)`` when True
        (or 5-tuple with ``q_025`` when ``return_q_025`` is True).
    """
    alpha = phase_basic.thermal_expansivity
    T = phase_basic.temperature
    Cp = (
        phase_basic.flow_heat_capacity
        if params.mush_buoyancy == 'local'
        else phase_basic.heat_capacity
    )
    if Cp is None:
        raise ValueError("mush_buoyancy='local' requires flow_heat_capacity on the phase state")
    nu = phase_basic.kinematic_viscosity

    w = params.mlt_switch_width
    conv_mask = jnp.where(dSdr < 0.0, 1.0, 0.0)
    if w > 0.0:  # onset law, x = -dS/dr: drive x^2 / (x + w), ramp r(x) on floor and kappa_c
        x_pos = jnp.maximum(-dSdr, 0.0)
        drive = x_pos * x_pos / (x_pos + w)
        floor_mask = onset_ramp(dSdr, w, jnp)
        kc_weight = floor_mask
    else:
        kc_weight = 1.0
        # |dS/dr| as 0.5*(|x| + sqrt(x^2 + eps^2)): equal to |x| for |x| >> eps, with a
        # finite gradient at x = 0, where the backward pass of jnp.abs can give NaN.
        eps_abs = 1.0e-30
        abs_dSdr_safe = 0.5 * (jnp.abs(dSdr) + jnp.sqrt(dSdr * dSdr + eps_abs * eps_abs))
        # An unstable node is driven by at least the gradient D (convective_threshold).
        drive = jnp.maximum(abs_dSdr_safe, params.convective_threshold)
        # Hard mask matching the numpy reference: the floor acts where dS/dr < D.
        floor_mask = jnp.where(dSdr < params.convective_threshold, 1.0, 0.0)
    effective_superadiabatic = alpha * T * drive / jnp.maximum(Cp, 1.0)
    velocity_prefactor = jnp.abs(mesh.gravity) * effective_superadiabatic
    if not surface_floor:  # a surface held at its temperature (outer BC 5) gets no floor
        floor_mask = floor_mask.at[-1].set(0.0)

    eps_sqrt = 1.0e-20
    inviscid_velocity_sq = (velocity_prefactor * mesh.mixing_length_sq / 16.0) * conv_mask
    inviscid_velocity = jnp.sqrt(inviscid_velocity_sq + eps_sqrt)

    blend_width = 0.01 * RE_CRIT
    if params.rheology.enabled:
        q_mlt = _viscous_mixing_length_factor_core(
            radii=mesh.radii_basic,
            r_in=mesh.radii_basic[0],
            r_out=mesh.radii_basic[-1],
            mixing_length=mesh.mixing_length,
            bottom_slope=params.rheology.mlt_bottom_slope,
            theta=theta,
            s_top_inf=params.rheology.s_top_inf,
            c_theta=params.rheology.c_theta,
            xp=jnp,
        )
        q_025, q_075 = _mlt_factor_powers(q_mlt)
    else:
        q_025 = q_075 = jnp.ones_like(dSdr)
    viscous_velocity = (
        velocity_prefactor * mesh.mixing_length_cu * q_075 / (18.0 * nu)
    ) * conv_mask
    reynolds = viscous_velocity * mesh.mixing_length * q_025 / nu
    inviscid_weight = 0.5 * (
        1.0 + jnp.tanh((reynolds - RE_CRIT) / jnp.maximum(blend_width, 1e-30))
    )
    kh_raw = (
        (1.0 - inviscid_weight) * (viscous_velocity * q_025)
        + inviscid_weight * inviscid_velocity
    ) * mesh.mixing_length

    # Thermal eddy diffusivity (SPIDER convention: positive=scale, negative=constant)
    kappa_h = jnp.where(
        params.eddy_diff_thermal > 0,
        params.eddy_diff_thermal * kh_raw,
        jnp.full_like(kh_raw, -params.eddy_diff_thermal),
    )

    # Chemical eddy diffusivity from raw kh (before floor); the ramp r(x) acts on the scaled branch
    kappa_c = jnp.where(
        params.eddy_diff_chemical > 0,
        params.eddy_diff_chemical * kh_raw * kc_weight,
        jnp.full_like(kh_raw, -params.eddy_diff_chemical),
    )

    # Melt-fraction-modulated kappa_h floor on cells with dS/dr < D only; see
    # solver/entropy_state.py:apply_kappah_floor for why cells with
    # dS/dr >= D keep their raw value.
    phi_basic = phase_basic.melt_fraction
    if params.rheology.enabled:
        f_floor = zero_anchored_weight(
            tanh_weight, phi_basic, params.phi_rheo, params.phi_width, jnp
        )
    else:
        f_floor = tanh_weight(phi_basic, params.phi_rheo, params.phi_width)
    kh_floor = params.kappah_floor * f_floor * floor_mask
    # The CMB node takes the law of its own face gradient, or with params.cmb_from_node_1 (inner
    # BC 2 and 3) the mixing-length value of node 1; its own floor acts on both.
    if params.cmb_from_node_1:
        kappa_h = kappa_h.at[0].set(kappa_h[1])
    kappa_h = jnp.maximum(kappa_h, kh_floor)

    if return_aux:
        if return_q_025:
            return kappa_h, kappa_c, reynolds, viscous_velocity, q_025
        return kappa_h, kappa_c, reynolds, viscous_velocity
    return kappa_h, kappa_c


# ---------------------------------------------------------------------------
# Full flux computation (replaces EntropyState.update flux section)
# ---------------------------------------------------------------------------


def _matched_surface_gradient(dSdr, half_cell, t_top_cell, phase_basic, mesh):
    """dS/dr at the surface node from the half-cell temperature gradient (outer BC 5).

    Mirrors ``EntropyState._match_surface_gradient``: ``(Cp_safe / T) (dT/dr - dT/dP|_S dP/dr)``
    with ``dT/dr = (T_node - t_top_cell) / half_cell``. ``T_node``, the temperature at
    ``S_surf``, stands for the surface temperature, so a stale ``outer_bc_value`` is unused.
    """
    t_node = phase_basic.temperature[-1]
    cp = jnp.maximum(phase_basic.heat_capacity[-1], 100.0)
    dtdr = (t_node - t_top_cell) / half_cell
    dtdr_ad = phase_basic.dTdPs[-1] * mesh.dP_dr_basic[-1]
    return dSdr.at[-1].set(cp / t_node * (dtdr - dtdr_ad))


def _held_lid(lid_state, shift, T, phase, params):
    """The lid state at held numbers of ``LID_SHARED``.

    Parameters
    ----------
    lid_state : dict
        From :func:`~aragog.rheology_lid._compute_stagnant_lid_state_core`.
    shift : Array, shape (7,)
        Added to the held numbers. At 0 the state keeps its values, but its derivative by the
        profile leaves out the path through these numbers.
    T : Array
        Temperature of the basic nodes [K].
    phase : PhaseProperties
        Properties of the basic nodes.
    params : PhaseParams
        Phase parameters with ``lid_base_mode = 'rheological'``.

    Returns
    -------
    held : dict
        The numbers of ``LID_SHARED`` and the lid mask ``w_lid``, which also follows from the
        temperature and melt of each node.
    shared : Array, shape (7,)
        The numbers of ``LID_SHARED``, not held.
    """
    shared = jnp.stack([lid_state[name] for name in LID_SHARED])
    held = dict(zip(LID_SHARED, jax.lax.stop_gradient(shared) + shift, strict=True))
    _, held['w_lid'] = _interior_and_lid_weights(
        T,
        phase.melt_fraction,
        phase.solidus_temperature,
        held['dT_rh'],
        held['T_lid_iso'],
        held['w_active'],
        params.rheology,
        params.phi_rheo,
        params.phi_width,
        jnp,
    )
    return held, shared


def compute_fluxes(
    S_stag: jax.Array,
    time: float,
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    mesh: MeshArrays,
    heating_rate: jax.Array,
    S_basic_cmb_override=None,
    dSdr_cmb_override=None,
    surface_temperature=None,
    lid_shift=None,
) -> FluxOutput:
    """Compute the heat fluxes from the entropy profile.

    Lid stress depends on a temperature contrast, so it takes the blended expansivity of the cell.
    Thermal diffusivity uses the same heat capacity as conduction.

    This is the physics kernel called by the ODE RHS. It is a pure
    function: no mutation, no side effects, fully JIT-compilable.

    Parameters
    ----------
    S_stag : jax.Array
        Entropy at staggered nodes [J/kg/K].
    time : float
        Current time [yr] (used for radionuclide heating).
    eos : EntropyEOS_JAX
        JAX EOS tables.
    params : PhaseParams
        Static material parameters and transport flags.
    mesh : MeshArrays
        Mesh geometry and transform matrices. A stored peak or table is not used when it
        was found for the other heat law, or with the solid rheology off where it is on now,
        or the reverse. No other change is noticed: call :func:`with_separation_peak` again
        after a change of the material properties, the drag law or the EOS tables.
    heating_rate : jax.Array
        Internal heating rate at staggered nodes [W/kg]
        (radionuclide + tidal, pre-computed by caller).
    S_basic_cmb_override : float or None
        Optional override for the entropy at the CMB basic node
        (basic-node index 0). Used by the energy_balance and
        core_module core BCs, which reconstruct S_basic[0] from the state-tracked
        dSdr_cmb via S[0] + dSdr_cmb * (r_basic[0] - r_stag[0]).
        When None, the standard quantity_matrix mapping is used.
    dSdr_cmb_override : float or None
        Optional override for the entropy gradient at the CMB
        basic node (dSdr[0]). Used by the energy_balance and
        core_module core BCs, where dSdr_cmb is a state-tracked variable. When None,
        the standard d_dr_matrix mapping is used.
    surface_temperature : tuple or None
        ``(S_surf, dr_half)`` of a prescribed surface temperature (outer BC 5): the surface
        node takes ``S_surf`` [J/kg/K], which sets its temperature, and the gradient of
        :func:`_matched_surface_gradient`. When None, the surface copy convention is used.
    lid_shift : jax.Array or None
        Shift of the held numbers of ``LID_SHARED`` in :func:`_held_lid`, only for the 'lid'
        stress closure with ``lid_base_mode = 'rheological'``.

    Returns
    -------
    FluxOutput
        Total, separation and mixing heat fluxes [W/m²], eddy diffusivity [m²/s],
        heating [W/kg] and optional lid data, including the isotherm [K].
    """
    # Interpolate entropy to basic nodes and compute gradient
    S_basic = entropy_at_basic_nodes(mesh, S_stag)
    dSdr = mesh.d_dr_matrix @ S_stag

    # SPIDER ic.c:450 boundary-copy convention for dSdr at the surface
    # (mirrors numpy entropy_state.py:390 ``dSdxi[-1] = dSdxi[-2]``).
    # The d_dr_matrix gives a linear-extrapolation gradient at the top
    # basic node, but the SPIDER convention is to copy the adjacent
    # interior value. Without this, the surface dSdr can flip sign
    # relative to numpy, blowing up kappa_h and dS/dt at the second-
    # to-last staggered cell. The CMB side has its own override path
    # via ``dSdr_cmb_override``, so the surface copy here is the only
    # one needed at this layer.
    dSdr = dSdr.at[-1].set(dSdr[-2])

    # Apply energy_balance overrides at the CMB basic node.
    # Done as separate jax.lax.cond branches so the function remains
    # JIT-compatible regardless of whether the overrides are None or
    # JAX scalars. We use jnp.where with a static bool flag passed
    # through from the caller via the optional argument.
    if S_basic_cmb_override is not None:
        S_basic = S_basic.at[0].set(S_basic_cmb_override)
    if dSdr_cmb_override is not None:
        dSdr = dSdr.at[0].set(dSdr_cmb_override)
    else:
        # Mirror numpy entropy_state.py:389 ``dSdxi[0] = dSdxi[1]`` for the modes without a
        # boundary-state override; energy_balance and core_module pass one above.
        dSdr = dSdr.at[0].set(dSdr[1])

    if surface_temperature is not None:
        S_basic = S_basic.at[-1].set(surface_temperature[0])

    phase_basic = evaluate_phase(eos, params, mesh.P_basic, S_basic)
    if surface_temperature is not None:
        t_top_cell = evaluate_phase(eos, params, mesh.P_stag[-1:], S_stag[-1:]).temperature[0]
        dSdr = _matched_surface_gradient(
            dSdr, surface_temperature[1], t_top_cell, phase_basic, mesh
        )

    # MLT eddy diffusivity
    kappa_h, kappa_c, _, u_visc_1, q_025_1 = compute_mlt(
        dSdr,
        phase_basic,
        mesh,
        params,
        theta=None,
        return_aux=True,
        return_q_025=True,
        surface_floor=surface_temperature is None,
    )

    # Basic node properties
    rho = phase_basic.density
    T = phase_basic.temperature
    Cp = phase_basic.heat_capacity
    k = phase_basic.thermal_conductivity
    dTdPs_basic = phase_basic.dTdPs

    # Heat flux components (multiply by flag to enable/disable)
    heat_flux = jnp.zeros_like(S_basic)

    # Conduction (SPIDER decomposition matching numpy entropy_state):
    #   F_cond = -k * [(T/Cp) * dS/dr + dT/dr|_adiabat]
    # where the adiabatic gradient is dT/dr|_ad = dTdPs * dPdr_basic
    # (EOS-table dT/dP|_S times the structural Adams-Williamson dP/dr).
    # This avoids the noise from finite-differencing T_stag and matches
    # SPIDER's eos-consistent conduction at phase boundaries.
    # Cp floor (100 J/kg/K) parity with numpy entropy_state.update. A
    # logger.warning inside this jit-compiled RHS would only fire
    # during tracing, not on actual data; the equivalent diagnostic
    # is emitted at load time by EntropySolver._check_eos_floors,
    # plus a once-per-instance runtime warning on the numpy path.
    Cp_safe = jnp.maximum(Cp, 100.0)
    superadiabatic = (T / Cp_safe) * dSdr
    dT_dr_adiabat = dTdPs_basic * mesh.dP_dr_basic
    jcond = params.conduction * (-k * (superadiabatic + dT_dr_adiabat))
    jconv = params.convection * (rho * T * kappa_h * (-dSdr))

    lid_state = lid_shared = None
    if params.rheology.enabled:
        kappa_th_b = k / (rho * Cp_safe)
        visc_solid = 10.0**params.log10_visc_solid
        eta_diff_b = (
            phase_basic.eta_diff
            if phase_basic.eta_diff is not None
            else jnp.full_like(T, visc_solid)
        )
        tau_y_b = (
            phase_basic.tau_y if phase_basic.tau_y is not None else jnp.full_like(T, jnp.inf)
        )
        if params.rheology.stress_closure_mode == 'local':
            lid_state = None
            eta_eff_b = _compute_effective_viscosity_core(
                eta_diff=eta_diff_b,
                stress_closure_mode='local',
                unyielded_velocity=u_visc_1,
                mixing_length=q_025_1 * mesh.mixing_length,
                tau_y=tau_y_b,
                xp=jnp,
            )
        else:
            lid_state = _compute_stagnant_lid_state_core(
                radii=mesh.radii_basic,
                temperature=T,
                pressure=jnp.maximum(mesh.P_basic, 0.0),
                convective_flux=jconv,
                total_flux=jcond + jconv,
                solidus_temperature=phase_basic.solidus_temperature,
                melt_fraction=phase_basic.melt_fraction,
                params=params.rheology,
                viscosity_solid=visc_solid,
                phi_rheo=params.phi_rheo,
                phi_width=params.phi_width,
                unyielded_velocity=u_visc_1,
                viscosity_mixture=phase_basic.viscosity,
                density=rho,
                gravity=jnp.abs(mesh.gravity),
                thermal_expansivity=phase_basic.thermal_expansivity,
                thermal_diffusivity=kappa_th_b,
                xp=jnp,
            )
            if lid_shift is not None:
                lid_state, lid_shared = _held_lid(lid_state, lid_shift, T, phase_basic, params)
            eta_eff_b = _compute_effective_viscosity_core(
                eta_diff=eta_diff_b,
                tau_d=lid_state['tau_d_lid'],
                tau_y_lid=lid_state['tau_y_lid'],
                stress_closure_mode='lid',
                w_lid=lid_state['w_lid'],
                eta_i=lid_state['eta_i'],
                xp=jnp,
            )
        log10_eta_eff = jnp.log10(jnp.maximum(eta_eff_b, jnp.finfo(float).tiny))
        mu_pass2 = blend_viscosity_with_solid_jax(
            phase_basic.melt_fraction,
            phase_basic.smth,
            log10_eta_eff,
            phase_basic.log10_visc_melt,
            params,
        )
        phase_basic = phase_basic._replace(
            viscosity=mu_pass2, kinematic_viscosity=mu_pass2 / rho
        )
        theta_pass2 = (
            None if params.rheology.stress_closure_mode == 'local' else lid_state['theta']
        )
        kappa_h, kappa_c = compute_mlt(
            dSdr,
            phase_basic,
            mesh,
            params,
            theta=theta_pass2,
            surface_floor=surface_temperature is None,
        )
        jconv = params.convection * (rho * T * kappa_h * (-dSdr))

    heat_flux = heat_flux + jcond
    heat_flux = heat_flux + jconv

    # Gravitational separation (aragog.separation); no mass crosses the CMB or the surface.
    S_sol_stag = eos.solidus_entropy(mesh.P_stag)
    dS_stag = jnp.maximum(eos.liquidus_entropy(mesh.P_stag) - S_sol_stag, 1.0)
    gphi_stag = (S_stag - S_sol_stag) / dS_stag
    solid = (log10_eta_eff[1:-1],) if params.rheology.enabled else ()  # follows the state
    peak, table = mesh.separation_peak, mesh.separation_table
    key = (params.separation_heat, params.rheology.enabled)
    if mesh.separation_peak_law not in (None, key):
        peak = table = None  # found for another law
    if table is not None:
        peak = peak_of_stored_law(table, *solid)
    elif peak is None:
        peak = _find_peak(eos, params, mesh, *solid)
    melt = eos.melt_fraction(mesh.P_stag, S_stag)
    # indices, not slices: the transpose of a slice keeps the Jacobian loop from vector code
    cell_below = jnp.arange(melt.size - 1)
    faces, places = (melt[cell_below], melt[cell_below + 1]), ()
    if params.separation_subcell:
        faces, places = face_melt_fractions(
            melt,
            S_stag,
            lambda place: phase_boundaries_at(eos, mesh, place)[1:],
            mesh.radii_basic,
            xp=jnp,
        )
    cells = [*faces, *places, *solid]
    # [W/m^2] with the phase heat, [kg/m^2/s] with the interval heat (_as_heat). The law is flat
    # at its peak, so a peak that moves with the state adds no slope.
    jgrav = _separation_flux(cells, jax.lax.stop_gradient(peak), eos, params, mesh)
    if params.separation_follows_temperature:
        temperature = evaluate_phase(
            eos, params, mesh.P_stag, S_stag, include_rheology=False
        ).temperature
        limited = temperature_limited_flux(
            jgrav,
            temperature,
            melt,
            eos._lookup_at_phase_boundary('temperature', mesh.P_stag, 'solid'),
            eos._lookup_at_phase_boundary('temperature', mesh.P_stag, 'melt'),
            xp=jnp,
        )
        jgrav = jnp.where(params.grav_sep > 0, limited, jgrav)
    transfer = jnp.zeros_like(S_basic).at[1:-1].set(jgrav)
    jgrav_heat = _as_heat(transfer, params, phase_basic.latent_heat)
    heat_flux = heat_flux + jgrav_heat

    # Mixing heat flux, Bower et al. (2018) Eq. 9 with T_fus: Jmix = -kappa_c rho L dphi/dr,
    # L = T_fus dS_fus (numpy forms the product, equal to round-off), dphi/dr from cell fractions.
    dphidr = mesh.d_dr_matrix @ mixing_melt_fraction(gphi_stag, xp=jnp)
    jmix_heat = -kappa_c * rho * phase_basic.latent_heat * dphidr
    # Zero at CMB and surface (no mass/heat transfer across those boundaries)
    jmix_heat = jmix_heat.at[0].set(0.0)
    jmix_heat = jmix_heat.at[-1].set(0.0)
    heat_flux = heat_flux + params.mixing * jmix_heat

    return FluxOutput(
        heat_flux=heat_flux,
        jgrav_heat=jgrav_heat,
        eddy_diffusivity=kappa_h,
        heating=heating_rate,
        jmix_heat=jmix_heat,
        T_lid_iso=lid_state['T_lid_iso'] if lid_state is not None else None,
        lid_shared=lid_shared,
    )
