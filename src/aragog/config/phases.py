"""Phase property configuration."""

from __future__ import annotations

import logging
import numbers
from typing import Any

import attrs

from aragog.rheology import (
    PRESSURE_ROUNDOFF_TOLERANCE as PRESSURE_ROUNDOFF_TOLERANCE,
)
from aragog.rheology import (
    R_GAS as R_GAS,
)
from aragog.rheology import (
    SolidRheologyParams as SolidRheologyParams,
)
from aragog.rheology import (
    _compute_arrhenius_enthalpy_core as _compute_arrhenius_enthalpy_core,
)
from aragog.rheology import (
    _compute_arrhenius_viscosity_core as _compute_arrhenius_viscosity_core,
)
from aragog.rheology import (
    _compute_mlt_top_slope_core as _compute_mlt_top_slope_core,
)
from aragog.rheology import (
    _compute_strain_rate_local_core as _compute_strain_rate_local_core,
)
from aragog.rheology import (
    _compute_yield_stress_core as _compute_yield_stress_core,
)
from aragog.rheology import (
    _viscous_mixing_length_factor_core as _viscous_mixing_length_factor_core,
)
from aragog.rheology import (
    check_viscosity_ceiling as check_viscosity_ceiling,
)
from aragog.rheology import (
    delegate_rheology as delegate_rheology,
)
from aragog.rheology import (
    merge_rheology as merge_rheology,
)
from aragog.rheology_lid import (
    LID_SHARED as LID_SHARED,
)
from aragog.rheology_lid import (
    _compute_effective_viscosity_core as _compute_effective_viscosity_core,
)
from aragog.rheology_lid import (
    _compute_stagnant_lid_state_core as _compute_stagnant_lid_state_core,
)
from aragog.rheology_lid import (
    _interior_and_lid_weights as _interior_and_lid_weights,
)
from aragog.rheology_melt import MELT_VISCOSITY_DEFAULT, check_melt_viscosity

logger: logging.Logger = logging.getLogger('fwl.' + __name__)

# Allowed separation_viscosity modes and default, single-sourced here and
# imported by every site that parses, validates, or consumes the option.
SEPARATION_VISCOSITY_MODES: tuple[str, str] = ('melt', 'mixture')
SEPARATION_VISCOSITY_DEFAULT: str = 'melt'
# Separation buoyancy: against the mixture (McKenzie 1984) or the solid (Abe 1995).
SEPARATION_BUOYANCY_MODES: tuple[str, str] = ('mixture', 'solid')
SEPARATION_BUOYANCY_DEFAULT: str = 'mixture'
# Width of the tanh blend at the solidus and liquidus, in melt-fraction units (PROTEUS default).
MATPROP_SMOOTH_WIDTH_DEFAULT: float = 0.01
# Widths that warn. Test tables: Cp changes over S_sol +- 1e-3 J/kg/K by 6e-4 at 1e-3, by 22x at
# 1e-12 (as at 0); mid-band Cp starts to jump from about 0.03 (2e-9 at 0.05, 4e-5 at 0.1).
MATPROP_SMOOTH_WIDTH_WARN_MIN: float = 1e-3
MATPROP_SMOOTH_WIDTH_WARN_MAX: float = 0.05
# Smallest kept width: the JAX gradient of the blended Cp stays finite for a Cp jump up to 3.6e8.
MATPROP_SMOOTH_WIDTH_MIN: float = 1e-300


MUSH_BUOYANCY_DEFAULT = 'mean'
MUSH_BUOYANCY_MODES = (MUSH_BUOYANCY_DEFAULT, 'local')


def check_mush_buoyancy(
    value: str, cp_blend: str = 'latent', const_properties: bool = False
) -> None:
    """Check the buoyancy law and its thermodynamic assumptions."""
    if not isinstance(value, str):
        raise TypeError(f'mush_buoyancy must be a string, got {value!r}')
    if value not in MUSH_BUOYANCY_MODES:
        raise ValueError(f"mush_buoyancy must be 'mean' or 'local', got {value!r}")
    if value == 'local' and (cp_blend != 'latent' or const_properties):
        raise ValueError(
            "mush_buoyancy='local' requires cp_blend='latent' and const_properties=false. "
            "Use mush_buoyancy='mean' for other properties."
        )


def check_matprop_smooth_width(value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is a real scalar in [``MATPROP_SMOOTH_WIDTH_MIN``, 1).

    At 0 the properties switch between the two-phase and the single-phase branch exactly at
    the solidus and the liquidus; from 1 the blend spans the whole melting interval. The JAX
    gradient in S of the blended heat capacity on both boundaries passes through
    0.5 * (Cp_mixed - Cp_single) / width, which overflows the largest float below about
    8e-305 for the Cp jump of up to 3.0e4 J/kg/K on the SPIDER test tables; at 1e-300 it
    stays finite for a jump up to 3.6e8 J/kg/K. A subnormal width also makes the blend
    weight NaN. A width outside [``MATPROP_SMOOTH_WIDTH_WARN_MIN``,
    ``MATPROP_SMOOTH_WIDTH_WARN_MAX``] is kept and logs a warning.
    """
    # The range comparison first, so float() of a huge int never overflows; a bool is 0 or 1.
    if not (isinstance(value, numbers.Real) and 0 < value < 1 and 0.0 < float(value) < 1.0):
        raise ValueError(f'matprop_smooth_width must lie in (0, 1), got {value!r}')
    if float(value) < MATPROP_SMOOTH_WIDTH_MIN:
        raise ValueError(
            f'matprop_smooth_width must lie in [{MATPROP_SMOOTH_WIDTH_MIN!r}, 1): below it the '
            f'JAX gradient of the blended heat capacity overflows, got {value!r}'
        )
    if not MATPROP_SMOOTH_WIDTH_WARN_MIN <= value <= MATPROP_SMOOTH_WIDTH_WARN_MAX:
        logger.warning(
            'matprop_smooth_width = %r lies outside [%g, %g]: below it the blend at the solidus '
            'and the liquidus is narrow and approaches the switch at 0, above it the properties '
            'start to jump in the middle of the melting interval',
            float(value),
            MATPROP_SMOOTH_WIDTH_WARN_MIN,
            MATPROP_SMOOTH_WIDTH_WARN_MAX,
        )


@delegate_rheology
@attrs.define(init=False)
class PhaseConfig:
    """Single-phase (solid or liquid) material properties.

    Each property can be a float (constant value) or a str (path to
    a lookup table file). Rheology parameters are owned by ``SolidRheologyParams``.

    Parameters
    ----------
    density : float or str
        Reference density [kg/m^3] or path to lookup table.
    heat_capacity : float or str
        Specific heat capacity [J/kg/K] or path to lookup table.
    melt_fraction : float
        Melt fraction (0 for solid, 1 for liquid).
    thermal_conductivity : float or str
        Thermal conductivity [W/m/K] or path to lookup table.
    thermal_expansivity : float or str
        Thermal expansivity [1/K] or path to lookup table.
    viscosity : float or str
        Dynamic viscosity [Pa s] or path to lookup table.
    entropy : float or str, optional
        Reference entropy [J/kg/K] or path to lookup table. Empty string means unused.
    rheology : SolidRheologyParams, optional
        Solid-state rheology parameters container. Each ``SolidRheologyParams``
        field is also exposed as a read-only property on ``PhaseConfig`` via
        ``delegate_rheology``.
    **flat_rheo : Any
        Flat rheology attributes forwarded to rheology container.
    """

    density: float | str
    heat_capacity: float | str
    melt_fraction: float
    thermal_conductivity: float | str
    thermal_expansivity: float | str
    viscosity: float | str
    entropy: float | str = ''
    rheology: SolidRheologyParams = attrs.field(factory=SolidRheologyParams)

    def __init__(
        self,
        density: float | str,
        heat_capacity: float | str,
        melt_fraction: float,
        thermal_conductivity: float | str,
        thermal_expansivity: float | str,
        viscosity: float | str,
        entropy: float | str = '',
        rheology: SolidRheologyParams | None = None,
        **flat_rheo: Any,
    ):
        if viscosity is None:
            raise ValueError('viscosity must not be None')
        self.density = density
        self.heat_capacity = heat_capacity
        self.melt_fraction = melt_fraction
        self.thermal_conductivity = thermal_conductivity
        self.thermal_expansivity = thermal_expansivity
        self.viscosity = viscosity
        self.entropy = entropy
        self.rheology = merge_rheology(rheology, flat_rheo)
        check_viscosity_ceiling(viscosity, self.rheology)


@attrs.define
class MixedPhaseConfig:
    r"""Mixed-phase (mushy zone) parameters.

    Parameters
    ----------
    latent_heat_of_fusion : float
        Latent heat [J/kg].
    rheological_transition_melt_fraction : float
        Melt fraction at rheological transition.
    rheological_transition_width : float
        Width of the tanh smoothing around the transition.
    solidus : str
        Path to solidus lookup file.
    liquidus : str
        Path to liquidus lookup file.
    phase : str
        Active phase mode: 'solid', 'liquid', 'mixed', or 'composite'.
    phase_transition_width : float
        Width of smoothing at phase boundaries.
    grain_size : float
        Grain size [m] for permeability calculations.
    separation_viscosity : str
        Drag viscosity source for gravitational separation:
        ``'melt'`` (single-phase liquid viscosity, matches SPIDER's
        ``GetGravitationalHeatFlux``) or ``'mixture'`` (the
        rheological-transition-blended bulk viscosity). Default
        ``'melt'``.
    separation_buoyancy : str
        Buoyancy of the separation velocity: ``'mixture'`` (against the
        mixture, McKenzie 1984 Eq. 3.7: a factor ``1 - phi`` on the
        Blake-Kozeny-Carman and Rumpf-Gupte terms) or ``'solid'`` (against
        the solid, Abe 1995 Eq. 40, as SPIDER). Default ``'mixture'``.
    mush_buoyancy : str
        With ``'local'``, the flow law and adiabat use the derivative of specific volume
        at constant pressure in the unblended mush. The default ``'mean'`` uses the
        mean melting temperature and the density contrast of the two phases.
    cp_blend : str
        Mushy-zone Cp blending mode: ``'latent'`` (SPIDER-parity,
        latent-heat-augmented) or ``'linear'`` (linear blend of
        pure-phase Cp without the latent term). Default ``'latent'``.
    matprop_smooth_width : float
        Width of the tanh blend between the two-phase and the
        single-phase properties at the solidus and the liquidus, in
        melt-fraction units, strictly between 0 and 1. Default 0.01,
        as in PROTEUS.
    const_properties : bool
        Replace the EOS-tabulated $(\rho, c_p, \alpha, k)$ and
        $\log_{10}\eta$ with the seven constant-property values
        below. Mirrors SPIDER's ``-use_const_properties``. Default
        False (use the EOS tables).
    const_rho : float
        Constant density [kg/m^3] when ``const_properties`` is True.
    const_Cp : float
        Constant heat capacity [J/(kg K)] when ``const_properties``
        is True.
    const_alpha : float
        Constant thermal expansivity [1/K] when ``const_properties``
        is True.
    const_cond : float
        Constant thermal conductivity [W/(m K)] when
        ``const_properties`` is True.
    const_log10visc : float
        Constant $\log_{10}$ dynamic viscosity [log10(Pa s)] when
        ``const_properties`` is True.
    const_T_ref : float
        Reference temperature [K] for the constant-properties EOS,
        used to anchor $T(P, S)$ on the analytic isentrope.
    const_S_ref : float
        Reference entropy [J/(kg K)] for the constant-properties
        EOS, paired with ``const_T_ref``.
    melt_viscosity : str
        Viscosity of the melt: ``'constant'`` (default) takes
        ``phase_liquid.viscosity``; ``'mgsio3'`` takes the law of
        :func:`aragog.rheology_melt.log10_melt_viscosity` at the pressure and
        temperature of each node. The law is refused with ``const_properties``.
    """

    latent_heat_of_fusion: float
    rheological_transition_melt_fraction: float
    rheological_transition_width: float
    solidus: str
    liquidus: str
    phase: str
    phase_transition_width: float
    grain_size: float
    separation_viscosity: str = attrs.field(
        default=SEPARATION_VISCOSITY_DEFAULT,
        validator=attrs.validators.in_(SEPARATION_VISCOSITY_MODES),
    )
    separation_buoyancy: str = attrs.field(
        default=SEPARATION_BUOYANCY_DEFAULT,
        validator=attrs.validators.in_(SEPARATION_BUOYANCY_MODES),
    )
    cp_blend: str = attrs.field(
        default='latent',
        validator=lambda inst, _attr, value: check_mush_buoyancy(
            inst.mush_buoyancy, value, inst.const_properties
        ),
    )
    matprop_smooth_width: float = attrs.field(
        default=MATPROP_SMOOTH_WIDTH_DEFAULT,
        validator=lambda _inst, _attr, value: check_matprop_smooth_width(value),
    )
    const_properties: bool = attrs.field(
        default=False,
        validator=lambda inst, _attr, value: check_mush_buoyancy(
            inst.mush_buoyancy, inst.cp_blend, value
        ),
    )
    const_rho: float = 4000.0
    const_Cp: float = 1000.0
    const_alpha: float = 1e-5
    const_cond: float = 4.0
    const_log10visc: float = 2.0
    const_T_ref: float = 3500.0
    const_S_ref: float = 3000.0
    melt_viscosity: str = attrs.field(
        default=MELT_VISCOSITY_DEFAULT,
        validator=lambda inst, _attr, value: check_melt_viscosity(value, inst.const_properties),
    )
    mush_buoyancy: str = attrs.field(
        default=MUSH_BUOYANCY_DEFAULT,
        validator=lambda inst, _attr, value: check_mush_buoyancy(
            value, inst.cp_blend, inst.const_properties
        ),
    )
