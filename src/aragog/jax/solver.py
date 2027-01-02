"""JAX ODE solver for the entropy equation (research-only).

Direct-JAX integration of the entropy equation via diffrax Kvaerno5
(5th-order ESDIRK, A-L stable). The RHS applies boundary conditions,
computes flux divergence, and adds internal heating, all in pure JAX.

Not production-ready: the diffrax ESDIRK solvers (kvaerno3, kvaerno5)
stall at the first crystallisation step on the cubic-Hermite J_grav
smoothing in coupled Earth-mantle runs. Kept for autodiff development. The
production JAX integration path is the CVODE Option-Z path in
``aragog/solver/cvode_jax.py``, selected by setting
``EnergyParams.use_jax_jacobian = True`` (PROTEUS-side
``backend="jax"``), which uses CVODE for time stepping and JAX only
for the analytic Jacobian.

Dependencies: jax, equinox, diffrax, lineax (transitive via diffrax).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import Stefan_Boltzmann

from aragog.config.boundary import check_surface_flux_slope
from aragog.jax.eos import EntropyEOS_JAX
from aragog.jax.phase import (
    MeshArrays,
    PhaseParams,
    PhaseProperties,
    compute_fluxes,
    entropy_at_basic_nodes,
    evaluate_phase,
    with_separation_peak,
)

# diffrax is imported lazily inside `solve_entropy` so that the rest
# of this module (dSdt, BoundaryParams, BC helpers) can be used by
# downstream code (e.g. CVODE wrappers, parity tests) without
# requiring diffrax to be installed.

jax.config.update('jax_enable_x64', True)

logger = logging.getLogger('fwl.' + __name__)

# Seconds per Julian year (matches scipy.constants.Julian_year)
SECS_PER_YEAR: float = 31557600.0

# Stefan-Boltzmann constant [W/m^2/K^4], the value of the numpy solver
SIGMA_SB: float = Stefan_Boltzmann

# log(2) constant used by the radiogenic decay term. Cached as a
# module-level Python float so the JAX trace bakes it in cleanly.
LOG_TWO: float = 0.6931471805599453


def _no_radio(_t_yr):
    """Default radio heating callable: returns 0.0 W/kg, JAX-traceable.

    Used as the args-tuple entry by ``solve_entropy`` and other call
    sites that don't have radionuclide tables. The production
    PROTEUS path (``build_jax_rhs_and_jacobian``) replaces this with a closure
    that evaluates the per-cell radio heating at the live integrator
    time.
    """
    return jnp.asarray(0.0)


def compute_radio_heating(t_yr, radio_arrays):
    """Evaluate radiogenic heating [W/kg] at time t_yr.

    Parameters
    ----------
    t_yr : float or Array
        Integrator time in years.
    radio_arrays : tuple of 5 Arrays
        (heat_prod, abundance, concentration, t0_years, half_life_years).

    Returns
    -------
    Array
        Radiogenic heating scalar [W/kg].

    Notes
    -----
    No input is checked here: the arrays must pass :func:`check_radio_arrays`, which the two
    builders call on concrete inputs, and the caller keeps the heating finite at the times it
    evaluates (``aragog.parser.Parameters`` checks it at the start time).
    """
    hp, ab, cn, t0, hl = radio_arrays
    amp = hp * ab * cn
    arg = LOG_TWO * (t0 - t_yr) / hl
    # Mask the argument, so a zero-amplitude isotope and its Jacobian are 0, not 0*inf.
    per_iso = amp * jnp.exp(jnp.where(amp != 0.0, arg, 0.0))
    return jnp.sum(per_iso)


def make_radio_heating_fn(heat_prod, abundance, concentration, t0_years, half_life_years):
    """Return a JAX-traceable radio heating per kg of silicate, ``H_radio(t_yr)``.

    Implements ``H_radio(t) = sum_i (heat_prod_i · abundance_i ·
    concentration_i · exp(log(2) · (t0_i − t) / half_life_i))``, the JAX form of
    aragog.parser.radionuclide_heating, vectorised across
    isotopes. The caller multiplies the returned scalar by the silicate
    mass fraction of each cell.

    Parameters
    ----------
    heat_prod, abundance, concentration : array_like, shape (n_iso,), (1,) or ()
        Per-isotope power production scales [W/kg per (mass-fraction)],
        natural abundance [-], and concentration [mass fraction].
    t0_years, half_life_years : array_like, shape (n_iso,), (1,) or ()
        Per-isotope reference time [yr] and half life [yr]. The 5 inputs broadcast to
        shape (n_iso,); an input given once holds for every isotope.

    Returns
    -------
    callable
        Function of t_yr returning radiogenic heating [W/kg].

    Raises
    ------
    ValueError
        For a concrete input that is not a number in its own type (a bool, a string, an
        integer above the float range, an array of another dtype), a half-life that is not a
        positive normal float, a negative or non-finite amplitude factor, or a non-finite t0
        (aragog.parser.validate_radionuclide without a start time); for shapes that do not
        broadcast to 1 dimension, an empty input next to a non-empty one, a ragged list or a
        list of traced values. A traced array is not checked; a mixed list such as
        [True, 0.5] is one float64 array and passes.
    """
    radio = check_radio_arrays(heat_prod, abundance, concentration, t0_years, half_life_years)
    return lambda t_yr: compute_radio_heating(t_yr, radio)


def check_radio_arrays(*arrays, start_time=None):
    """Check the 5 per-isotope arrays of compute_radio_heating; return them as JAX arrays.

    Raises ``ValueError`` as :func:`make_radio_heating_fn` documents, and, with ``start_time``
    [yr] and concrete inputs only, for an isotope whose heating is not finite at that time.
    """
    from aragog.parser import validate_radionuclide

    # A traced input is checked with a valid stand-in, so the concrete inputs are still checked;
    # each keeps its own dtype, so a bool, a string or an object array reaches the type check.
    try:
        concrete = [
            np.ones(a.shape) if isinstance(a, jax.core.Tracer) else np.asarray(a)
            for a in arrays
        ]
        full = np.broadcast_arrays(*map(np.atleast_1d, concrete))
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f'Radionuclide arrays: no 5 arrays of numbers that broadcast ({exc})'
        ) from exc
    shapes = [c.shape for c in concrete]
    if full[0].ndim > 1:
        raise ValueError(
            f'Radionuclide arrays: shapes {shapes} broadcast to more than 1 dimension'
        )
    if full[0].size == 0 and any(c.size for c in concrete):
        raise ValueError(f'Radionuclide arrays: shapes {shapes} leave no isotope to check')
    # A stand-in has no time dependence to check, so a traced set skips the start time.
    if any(isinstance(a, jax.core.Tracer) for a in arrays):
        start_time = None
    for i, iso in enumerate(zip(*full)):
        validate_radionuclide(f'#{i}', *iso, ppm=False, start_time=start_time)
    return tuple(
        jnp.asarray(a if isinstance(a, jax.core.Tracer) else c.astype(np.float64), jnp.float64)
        for a, c in zip(arrays, concrete)
    )


# ---------------------------------------------------------------------------
# Boundary condition parameters
# ---------------------------------------------------------------------------


def _number(value):
    """The Python number of a real scalar or 0-d array; any other value as it is."""
    if np.ndim(value):
        return value
    array = np.asarray(value)
    real = array.dtype.kind in 'iu' or jnp.issubdtype(array.dtype, jnp.floating)
    return array.item() if real else value


class BoundaryParams(eqx.Module):
    """Boundary condition configuration as a JAX pytree.

    Surface BC types:
        1 = grey-body (F = emissivity * sigma * (T^4 - T_eq^4))
        4 = prescribed flux (from atmosphere module); with ``surface_flux_slope`` ``s``
            [W/m^2/K] the flux is ``outer_bc_value + s (T_node - T_ref)``, ``T_node`` the
            temperature of the top basic node and ``T_ref`` [K] the
            ``surface_flux_reference_temperature``
        5 = prescribed temperature: the surface node takes the entropy ``S_surf``, which sets
            the surface temperature, and the face flux is the kernel flux at the half-cell
            gradient over ``surf_dr_half``; ``outer_bc_value`` [K] is only compared with the
            temperature of ``S_surf`` (:func:`check_surface_temperature`), so a new
            temperature needs a new ``S_surf`` (``EntropySolver.surface_temperature_bc``)

    CMB BC types:
        0 = insulating (F = 0)
        1 = core cooling (Bower+2018 Eq. 37)
        2 = prescribed flux
        3 = prescribed temperature (preserve conduction-derived flux)
        5 = energy_balance (SPIDER bc.c formula with (dS/dT)_P): F_cmb derived from
            the boundary entropy gradient (state-tracked dSdr_cmb).
            Used by ``dSdt_energy_balance``.

    All float fields are stored as JAX arrays (not Python floats) to
    avoid JIT recompilation when values change between coupling steps.

    Energy-balance constants are optional (default 0); only used when
    inner_bc_type == 5 via ``dSdt_energy_balance``.
    """

    # Surface
    outer_bc_type: int = eqx.field(static=True)
    outer_bc_value: jax.Array  # prescribed flux [W/m^2] (type 4); type 5: [K], checked only
    S_surf: jax.Array  # [J/kg/K], entropy of the prescribed temperature (type 5)
    surf_dr_half: jax.Array  # [m], surface face to top cell, delta_mesh / dxidr / 2 (type 5)
    emissivity: jax.Array
    T_eq: jax.Array  # equilibrium temperature [K] (type 1)
    # UTBL (ultra-thin thermal boundary layer) Cardano correction
    # (Bower+2018 Eq. 18). When param_utbl is True (static, so the
    # branch is constant-folded) the surface radiating temperature
    # is replaced with the real cubic root of
    #     param_utbl_const * T_surf^3 + T_surf - T_interior = 0.
    # Off in current production configs (param_utbl=False);
    # used by SPIDER-parity test runs.
    param_utbl: bool = eqx.field(static=True)
    param_utbl_const: jax.Array

    # CMB
    inner_bc_type: int = eqx.field(static=True)
    inner_bc_value: jax.Array  # prescribed flux [W/m^2] (type 2)
    core_density: jax.Array  # [kg/m^3]
    core_heat_capacity: jax.Array  # [J/kg/K]
    tfac_core_avg: jax.Array  # T_avg/T_cmb ratio

    # Energy_balance constants (CMB BC type 5).
    # Cached from the numpy solver's _cache_bc_constants():
    #   cmb_area: 4*pi*r_cmb^2  [m^2]
    #   core_M:   (4/3)*pi*r_cmb^3*core_density  [kg]
    #   cmb_dr_cmb: r_basic[1] - r_basic[0]      [m] (half-cell)
    cmb_area: jax.Array
    core_M: jax.Array
    cmb_dr_cmb: jax.Array

    # Sub-grid lid (aragog.jax.surface_lid.LidParams), or None without the lid; with it the
    # state ends with the lid thickness [m] and energy [J/m^2].
    lid: Any

    # Slope [W/m^2/K] and reference temperature [K] of the type 4 flux; None holds the flux.
    surface_flux_slope: Any
    surface_flux_reference_temperature: Any

    def __init__(
        self,
        *,
        outer_bc_type,
        outer_bc_value,
        emissivity,
        T_eq,
        inner_bc_type,
        inner_bc_value,
        core_density,
        core_heat_capacity,
        tfac_core_avg,
        cmb_area=0.0,
        core_M=0.0,
        cmb_dr_cmb=0.0,
        param_utbl=False,
        param_utbl_const=0.0,
        S_surf=None,
        surf_dr_half=0.0,
        lid=None,
        surface_flux_slope=None,
        surface_flux_reference_temperature=None,
    ):
        law = (surface_flux_slope, surface_flux_reference_temperature)
        law = tuple(_number(value) for value in law)
        check_surface_flux_slope(*law, outer_bc_type, lid is not None)
        if outer_bc_type == 5 and not (
            S_surf is not None
            and np.isfinite(float(S_surf))
            and 0.0 < float(outer_bc_value) < np.inf
            and 0.0 < float(surf_dr_half) < np.inf
        ):
            raise ValueError(
                'outer_bc_type 5 needs a finite S_surf, an outer_bc_value > 0 K and a '
                'surf_dr_half > 0 m, all finite (EntropySolver.surface_temperature_bc), got '
                f'{S_surf}, {outer_bc_value}, {surf_dr_half}'
            )
        if outer_bc_type == 5 and param_utbl:
            raise ValueError('param_utbl is a grey-body correction; set it false with type 5')
        self.outer_bc_type = outer_bc_type
        self.outer_bc_value = jnp.asarray(outer_bc_value, dtype=jnp.float64)
        self.S_surf = jnp.asarray(0.0 if S_surf is None else S_surf, dtype=jnp.float64)
        self.surf_dr_half = jnp.asarray(surf_dr_half, dtype=jnp.float64)
        self.emissivity = jnp.asarray(emissivity, dtype=jnp.float64)
        self.T_eq = jnp.asarray(T_eq, dtype=jnp.float64)
        self.inner_bc_type = inner_bc_type
        self.inner_bc_value = jnp.asarray(inner_bc_value, dtype=jnp.float64)
        self.core_density = jnp.asarray(core_density, dtype=jnp.float64)
        self.core_heat_capacity = jnp.asarray(core_heat_capacity, dtype=jnp.float64)
        self.tfac_core_avg = jnp.asarray(tfac_core_avg, dtype=jnp.float64)
        self.cmb_area = jnp.asarray(cmb_area, dtype=jnp.float64)
        self.core_M = jnp.asarray(core_M, dtype=jnp.float64)
        self.cmb_dr_cmb = jnp.asarray(cmb_dr_cmb, dtype=jnp.float64)
        self.param_utbl = bool(param_utbl)
        self.param_utbl_const = jnp.asarray(param_utbl_const, dtype=jnp.float64)
        self.lid = lid
        self.surface_flux_slope, self.surface_flux_reference_temperature = (
            None if x is None else jnp.asarray(x, dtype=jnp.float64) for x in law
        )


# ---------------------------------------------------------------------------
# Solver output
# ---------------------------------------------------------------------------


class SolveResult(NamedTuple):
    """Output from solve_entropy."""

    S_final: jax.Array  # entropy at staggered nodes [J/kg/K]
    t_final: float  # final time [yr]
    n_steps: int  # number of solver steps
    success: bool  # solver converged


class RhsParts(NamedTuple):
    """Components computed during JAX RHS assembly.

    Parameters
    ----------
    rate : jax.Array
        State time derivative [J/kg/K/yr] (and [J/kg/K/m/yr] if extended).
    heat_flux : jax.Array
        Heat flux after both boundary conditions [W/m^2].
    phase_stag : PhaseProperties
        Thermodynamic and phase properties at staggered nodes.
    """

    rate: jax.Array
    heat_flux: jax.Array
    phase_stag: PhaseProperties
    lid: tuple | None = None  # (V_fluid, ddelta, dE, H_f, m_lid, w) with the lid [SI]
    lid_shared: jax.Array | None = None  # of ``FluxOutput``


class StepPowersAux(NamedTuple):
    """Boundary areas for step powers.

    Parameters
    ----------
    A_int : float or jax.Array
        Surface area at basic outer node [m^2].
    A_cmb : float or jax.Array
        Core-mantle boundary area at basic inner node [m^2].
    """

    A_int: float | jax.Array
    A_cmb: float | jax.Array


# ---------------------------------------------------------------------------
# RHS function
# ---------------------------------------------------------------------------


def _utbl_tsurf_jax(T_interior: jax.Array, b: jax.Array) -> jax.Array:
    """JAX-traceable Cardano cubic root for the UTBL correction.

    Solves ``b * x^3 + x - T_interior = 0`` for the real root x = T_surf
    (Bower+2018 Eq. 18). Mirrors solver.boundary._utbl_tsurf, with
    np.cbrt -> jnp.cbrt and np.sqrt -> jnp.sqrt. JAX-traceable so the
    analytic Jacobian sees the closure correctly.
    """
    p = 1.0 / b
    q = -T_interior / b
    discriminant = q**2 / 4.0 + p**3 / 27.0
    sqrt_disc = jnp.sqrt(discriminant)
    return jnp.cbrt(-q / 2.0 + sqrt_disc) + jnp.cbrt(-q / 2.0 - sqrt_disc)


def _apply_surface_bc(
    heat_flux: jax.Array,
    bc: BoundaryParams,
    phase_basic_T: jax.Array,
) -> jax.Array:
    """Apply the surface boundary condition to the heat flux array.

    Uses jnp.where for JAX traceability (no Python if-statements).
    """
    T_interior = phase_basic_T[-1]

    # UTBL Cardano correction (Bower+2018 Eq. 18). Off in current
    # production configs; gated on the static `param_utbl` flag
    # so the branch is constant-folded by JIT. Mirrors the numpy path
    # in solver/boundary.py:_utbl_tsurf.
    if bc.param_utbl:
        T_surf = _utbl_tsurf_jax(T_interior, bc.param_utbl_const)
    else:
        T_surf = T_interior

    # Grey-body: F = emissivity * sigma * (T^4 - T_eq^4)
    F_grey = bc.emissivity * SIGMA_SB * (T_surf**4 - bc.T_eq**4)

    # Prescribed flux
    F_prescribed = bc.outer_bc_value

    # Select based on BC type (static, so this traces correctly)
    if bc.outer_bc_type == 5:  # the kernel flux at the matched surface gradient
        return heat_flux
    if bc.outer_bc_type == 1:
        F_surf = F_grey
    else:  # type 4 (prescribed)
        F_surf = F_prescribed
        if bc.surface_flux_slope is not None:
            dT = T_interior - bc.surface_flux_reference_temperature
            F_surf = F_surf + bc.surface_flux_slope * dT

    return heat_flux.at[-1].set(F_surf)


def _surface_overrides(bc: BoundaryParams) -> dict:
    """``compute_fluxes`` arguments of a prescribed surface temperature (type 5), else none."""
    if bc.outer_bc_type != 5:
        return {}
    return {'surface_temperature': (bc.S_surf, bc.surf_dr_half)}


def check_surface_temperature(
    eos: EntropyEOS_JAX, params: PhaseParams, mesh: MeshArrays, bc: BoundaryParams
) -> None:
    """Refuse a type 5 setup without conduction, with an eddy flux through the surface face (a
    mixing length that is not 0 at the surface node, an eddy_diffusivity_thermal that is negative
    or not finite), or whose ``S_surf`` gives a temperature at the surface pressure more than
    1e-6 relative off ``outer_bc_value``; a no-op for the other types.

    ``solve_entropy`` and ``build_jax_rhs_and_jacobian`` call it; the right-hand sides
    (``dSdt``, ``dSdt_energy_balance``, ``dSdt_core_module``) and ``step_powers`` do not.

    Raises
    ------
    ValueError
        For each of the refused setups above.
    """
    if getattr(bc, 'outer_bc_type', None) != 5:
        return
    if not params.conduction:
        raise ValueError('outer_bc_type 5 needs phase_params.conduction on')
    if float(mesh.mixing_length[-1]) != 0.0:  # 'constant' profile
        raise ValueError('outer_bc_type 5 needs mixing length 0 at the surface node')
    if not 0.0 <= float(params.eddy_diff_thermal) < np.inf:
        raise ValueError('outer_bc_type 5 needs a finite eddy_diffusivity_thermal >= 0')
    t_surf = float(bc.outer_bc_value)
    t_node = float(
        evaluate_phase(
            eos, params, mesh.P_basic[-1:], jnp.reshape(bc.S_surf, (1,))
        ).temperature[0]
    )
    if not abs(t_node - t_surf) <= 1e-6 * t_surf:
        raise ValueError(
            f'outer_bc_type 5: S_surf gives {t_node} K at the surface pressure, outer_bc_value '
            f'{t_surf} K; take both from EntropySolver.surface_temperature_bc'
        )


def _apply_cmb_bc(
    heat_flux: jax.Array,
    bc: BoundaryParams,
    mesh: MeshArrays,
    phase_stag_Cp: jax.Array,
    heating_first: jax.Array | float,
) -> jax.Array:
    """Apply the CMB boundary condition to the heat flux array.

    ``heating_first`` is the internal heating [W/kg] of the bottom mantle cell; the
    core-cooling BC (type 1) removes it from the power it splits with the core.
    """
    if bc.inner_bc_type == 1:
        # Core cooling (Bower+2018 Eq. 37): the bottom cell and the core share one T, so
        # the cell's net power (outflow minus its heating) is split by capacity.
        r_cmb = mesh.radii_basic[0]
        core_cap = 4.0 / 3.0 * jnp.pi * r_cmb**3 * bc.core_density * bc.core_heat_capacity
        mass_first = mesh.cell_density[0] * mesh.volume[0]
        cell_cap = mass_first * phase_stag_Cp[0]
        r_above = mesh.radii_basic[1]
        radius_ratio = r_above / r_cmb
        alpha = radius_ratio**2 / (cell_cap / (core_cap * bc.tfac_core_avg) + 1.0)
        F_cmb = alpha * (heat_flux[1] - heating_first * mass_first / mesh.area[1])
    elif bc.inner_bc_type == 2:
        # Prescribed flux
        F_cmb = bc.inner_bc_value
    elif bc.inner_bc_type == 3:
        # Prescribed T: keep conduction-derived flux from compute_fluxes
        F_cmb = heat_flux[0]
    else:
        # Insulating (type 0)
        F_cmb = 0.0

    return heat_flux.at[0].set(F_cmb)


def _lid_split(state: jax.Array, bc: BoundaryParams) -> tuple:
    """The state without the lid and the lid states ``(delta, E_lid)``, or None without it."""
    if bc.lid is None:
        return state, None
    return state[:-2], state[-2:]


def _lid_apply(eos, params, mesh, bc, y_lid, S, phase_stag, heat_flux, flux_out, T_node):
    """The lid at the top cell, as the NumPy RHS: the surface loss in ``heat_flux[-1]``, and
    the top-face energy flux [W] and top-cell capacitance volume [m^3] of the fluid under the
    lid. ``T_node`` is the top basic node [K] of the open-part response. A handed-over lid
    (thickness 0) leaves the mesh as it is and has zero rates. For one column it
    does not evaluate ``lid_top``; under ``vmap`` the cond is a select and both branches run.

    The base flux uses a temperature drop, so buoyancy takes the blended expansivity of the cell.
    Thermal diffusivity uses the same heat capacity as conduction.

    Returns ``(heat_flux, top_energy_flux, top_volume, lid_terms)``.
    """
    from aragog.jax import surface_lid as jl

    F_grid = heat_flux[-1]

    def live():
        top = dict(
            T=phase_stag.temperature[-1],
            rho=phase_stag.density[-1],
            cp=phase_stag.heat_capacity[-1],
            k=phase_stag.thermal_conductivity[-1],
            alpha=phase_stag.thermal_expansivity[-1],
            g=mesh.gravity_stag[-1],
            eta=phase_stag.viscosity[-1],
            phi=phase_stag.melt_fraction[-1],
        )
        if params.rheology.enabled:  # the creep-law viscosity, as the NumPy staggered phase
            top['eta'] = evaluate_phase(eos, params, mesh.P_stag[-1:], S[-1:]).viscosity[0]
        T_iso = flux_out.T_lid_iso if flux_out.T_lid_iso is not None else jnp.nan
        F_top, F_fluid, V, ddelta, dE, (H_f, m_lid), w = jl.lid_top(
            bc.lid,
            eos,
            y_lid,
            S[-1],
            top,
            heat_flux[-2],
            F_grid,
            T_iso,
            flux_out.heating[-1],
            T_node=T_node,
        )
        return F_top, F_fluid, V, ddelta, dE, H_f, m_lid, w

    def handed_over():
        zero = jnp.zeros_like(F_grid)
        return F_grid, F_grid, mesh.volume[-1], zero, zero, zero, zero, zero

    F_top, F_fluid, V, *terms = jax.lax.cond(y_lid[0] != 0.0, live, handed_over)
    heat_flux = heat_flux.at[-1].set(F_top)
    return heat_flux, F_fluid * mesh.area[-1], V, (V, *terms)


def _lid_divergence(heat_flux, mesh, cap, lid_fix):
    """Flux divergence and capacitance, with the top cell under the lid when ``lid_fix`` is
    ``(top_energy_flux, top_volume)``."""
    energy_flux = heat_flux * mesh.area
    capacitance = cap * mesh.volume
    if lid_fix is not None:
        energy_flux = energy_flux.at[-1].set(lid_fix[0])
        capacitance = capacitance.at[-1].set(cap[-1] * lid_fix[1])
    return jnp.diff(energy_flux), capacitance


def _lid_rates(rate, lid_terms):
    """The rate with the lid rates [m/yr, W/m^2/yr] appended, or the rate without the lid."""
    if lid_terms is None:
        return rate
    return jnp.concatenate([rate, jnp.stack([lid_terms[1], lid_terms[2]]) * SECS_PER_YEAR])


def _dSdt_parts(
    t: float,
    S: jax.Array,
    args: tuple,
) -> RhsParts:
    """Evaluate RHS rate and intermediate components at staggered nodes.

    Parameters
    ----------
    t : float
        Current time [yr].
    S : jax.Array
        Entropy at staggered nodes [J/kg/K], shape (N_stag,); with ``bc.lid`` followed by
        the lid thickness [m] and energy [J/m^2].
    args : tuple
        (eos, params, mesh, bc, heating_static, H_radio_fn) where:
        - eos: EntropyEOS_JAX
        - params: PhaseParams; its ``cmb_from_node_1`` sets the CMB rule, not
          ``bc.inner_bc_type``
        - mesh: MeshArrays
        - bc: BoundaryParams
        - heating_static: jax.Array, time-independent heating [W/kg]
          at staggered nodes (tidal + any other constant source).
        - H_radio_fn: callable(t_yr) -> scalar JAX array [W/kg].
          Returns the radiogenic heating per kg of silicate at the
          live integrator time. Use ``_no_radio`` as the
          callable when the run has no radionuclides.

    Returns
    -------
    RhsParts
        NamedTuple with rate, heat_flux, and phase_stag.
    """
    eos, params, mesh, bc, heating_static, H_radio_fn = args
    S, y_lid = _lid_split(S, bc)

    # Time-dependent radio heating evaluated at the live integrator time.
    heating = heating_static + H_radio_fn(t) * mesh.silicate_fraction

    # Compute fluxes (conduction, convection, grav sep, mixing).
    flux_out = compute_fluxes(S, t, eos, params, mesh, heating, **_surface_overrides(bc))
    heat_flux = flux_out.heat_flux

    # Phase properties needed for BCs
    phase_stag = evaluate_phase(eos, params, mesh.P_stag, S, include_rheology=False)
    phase_basic_T = evaluate_phase(
        eos,
        params,
        mesh.P_basic,
        entropy_at_basic_nodes(mesh, S),
        include_rheology=False,
    ).temperature

    # Apply boundary conditions
    heat_flux = _apply_surface_bc(heat_flux, bc, phase_basic_T)
    heat_flux = _apply_cmb_bc(
        heat_flux,
        bc,
        mesh,
        phase_stag.heat_capacity,
        flux_out.heating[0],
    )
    lid_fix = lid_terms = None
    if y_lid is not None:
        heat_flux, *lid_fix, lid_terms = _lid_apply(
            eos, params, mesh, bc, y_lid, S, phase_stag, heat_flux, flux_out, phase_basic_T[-1]
        )

    # Flux divergence at staggered nodes; the capacitance is the cell mass times T
    cap = mesh.cell_density * phase_stag.temperature
    delta_energy_flux, capacitance = _lid_divergence(heat_flux, mesh, cap, lid_fix)

    # dS/dt from flux divergence [J/kg/K/s]
    dsdt = -delta_energy_flux / capacitance

    # RHS takes heating from flux_out.heating; step_powers rebuilds it from
    # heating_static and H_radio_fn(t), so its residual column flags any
    # other source that compute_fluxes adds.
    T_stag = phase_stag.temperature
    dsdt = dsdt + flux_out.heating / jnp.maximum(T_stag, 1.0)

    # Convert to J/kg/K/yr
    rate = dsdt * SECS_PER_YEAR

    return RhsParts(
        rate=_lid_rates(rate, lid_terms),
        heat_flux=heat_flux,
        phase_stag=phase_stag,
        lid=lid_terms,
    )


def dSdt(
    t: float,
    S: jax.Array,
    args: tuple,
) -> jax.Array:
    """ODE right-hand side: dS/dt at staggered nodes [J/kg/K/yr].

    Parameters
    ----------
    t : float
        Current time [yr].
    S : jax.Array
        Entropy at staggered nodes [J/kg/K], shape (N_stag,); with ``bc.lid`` followed by
        the lid thickness [m] and energy [J/m^2].
    args : tuple
        (eos, params, mesh, bc, heating_static, H_radio_fn) where:
        - eos: EntropyEOS_JAX
        - params: PhaseParams
        - mesh: MeshArrays
        - bc: BoundaryParams
        - heating_static: jax.Array, time-independent heating [W/kg]
          at staggered nodes (tidal + any other constant source).
        - H_radio_fn: callable(t_yr) -> scalar JAX array [W/kg].
          Returns the radiogenic heating per kg of silicate at the
          live integrator time. Use ``_no_radio`` as the
          callable when the run has no radionuclides.

    Returns
    -------
    jax.Array
        dS/dt at staggered nodes [J/kg/K/yr], shape (N_stag,).
    """
    return _dSdt_parts(t, S, args).rate


# ---------------------------------------------------------------------------
# Energy_balance core BC RHS (state vector = [S, dSdr_cmb], length N+1)
# ---------------------------------------------------------------------------


def _dSdt_energy_balance_parts(
    t: float,
    state_ext: jax.Array,
    args: tuple,
) -> RhsParts:
    """Evaluate energy-balance RHS rate and intermediate components.

    Mirrors the numpy ``EntropySolver._dSdt_single`` for
    ``core_bc='energy_balance'``. State layout:

        state_ext[0:N] = S at staggered nodes [J/kg/K]
        state_ext[N]   = dSdr_cmb at the CMB basic node [J/kg/K/m]
        With ``bc.lid`` the state ends with the lid thickness [m] and energy [J/m^2].

    Parameters
    ----------
    t : float
        Current time [yr].
    state_ext : jax.Array, shape (N+1,)
        Extended state vector (entropy + dSdr_cmb).
    args : tuple
        ``(eos, params, mesh, bc, heating_static, H_radio_fn)``: same
        as ``dSdt``. ``bc`` must have inner_bc_type = 5 and the
        energy_balance constants (cmb_area, core_M, cmb_dr_cmb) populated.

    Returns
    -------
    RhsParts
        NamedTuple with rate, heat_flux, and phase_stag.
    """
    eos, params, mesh, bc, heating_static, H_radio_fn = args
    if bc.inner_bc_type == 2:
        raise ValueError('JAX energy_balance does not support a prescribed CMB flux')
    # Time-dependent radio heating evaluated at the live integrator time.
    heating = heating_static + H_radio_fn(t) * mesh.silicate_fraction
    state_ext, y_lid = _lid_split(state_ext, bc)
    n_stag = mesh.P_stag.shape[0]
    S = state_ext[:n_stag]
    dSdr_cmb = state_ext[n_stag]

    # Reconstruct entropy at the CMB basic node using the boundary gradient.
    r_basic = mesh.radii_basic
    r_stag_0 = 0.5 * (r_basic[0] + r_basic[1])
    dr_offset = r_basic[0] - r_stag_0
    S_basic_cmb = S[0] + dSdr_cmb * dr_offset

    # Compute fluxes using compute_fluxes with the energy_balance overrides.
    flux_out = compute_fluxes(
        S,
        t,
        eos,
        params,
        mesh,
        heating,
        S_basic_cmb_override=S_basic_cmb,
        dSdr_cmb_override=dSdr_cmb,
        **_surface_overrides(bc),
    )
    heat_flux = flux_out.heat_flux

    # Phase properties at staggered nodes
    phase_stag = evaluate_phase(eos, params, mesh.P_stag, S, include_rheology=False)

    # Phase properties at basic nodes (with corrected CMB entropy)
    S_basic_default = entropy_at_basic_nodes(mesh, S)
    S_basic = S_basic_default.at[0].set(S_basic_cmb)
    phase_basic = evaluate_phase(eos, params, mesh.P_basic, S_basic, include_rheology=False)

    # Surface BC
    heat_flux = _apply_surface_bc(heat_flux, bc, phase_basic.temperature)

    # CMB BC: heat_flux[0] is already computed by compute_fluxes.
    dTdS_cmb = phase_basic.temperature_slope[0]
    F_cmb_from_dSdr = heat_flux[0]
    lid_fix = lid_terms = None
    if y_lid is not None:
        heat_flux, *lid_fix, lid_terms = _lid_apply(
            eos,
            params,
            mesh,
            bc,
            y_lid,
            S,
            phase_stag,
            heat_flux,
            flux_out,
            phase_basic.temperature[-1],
        )

    # Flux divergence (entropy derivatives, same as dSdt).
    cap = mesh.cell_density * phase_stag.temperature
    delta_energy_flux, capacitance = _lid_divergence(heat_flux, mesh, cap, lid_fix)
    dSdt_per_s = -delta_energy_flux / capacitance
    dSdt_per_s = dSdt_per_s + flux_out.heating / jnp.maximum(phase_stag.temperature, 1.0)
    dSdt_per_yr = dSdt_per_s * SECS_PER_YEAR

    # dSdr_cmb closure (SPIDER bc.c:76-131), with (dS/dT)_P of the node's blend in place of cp/T
    E_tot_cmb = F_cmb_from_dSdr * bc.cmb_area
    fac_cmb = 1.0 / (
        bc.core_heat_capacity * dTdS_cmb * bc.tfac_core_avg * jnp.maximum(bc.core_M, 1.0)
    )
    dSdt_basic_cmb_per_s = -E_tot_cmb * fac_cmb
    d_dSdr_cmb_dt_per_s = (dSdt_per_s[0] - dSdt_basic_cmb_per_s) * 2.0 / bc.cmb_dr_cmb
    d_dSdr_cmb_dt_per_yr = d_dSdr_cmb_dt_per_s * SECS_PER_YEAR

    # Assemble extended-state derivative
    rate = jnp.concatenate(
        [
            dSdt_per_yr,
            jnp.array([d_dSdr_cmb_dt_per_yr]),
        ]
    )

    return RhsParts(
        rate=_lid_rates(rate, lid_terms),
        heat_flux=heat_flux,
        phase_stag=phase_stag,
        lid=lid_terms,
    )


def dSdt_energy_balance(
    t: float,
    state_ext: jax.Array,
    args: tuple,
) -> jax.Array:
    """RHS for the energy_balance core BC mode (extended state, N+1).

    Mirrors the numpy ``EntropySolver._dSdt_single`` for
    ``core_bc='energy_balance'``. State layout:

        state_ext[0:N] = S at staggered nodes [J/kg/K]
        state_ext[N]   = dSdr_cmb at the CMB basic node [J/kg/K/m]
        With ``bc.lid`` the state ends with the lid thickness [m] and energy [J/m^2].

    Returns d/dt of the same layout. The dSdr_cmb evolution is the
    SPIDER bc.c:76-131 closure equation (also in numpy as
    ``EntropySolver._energy_balance_rhs_per_s``).

    Parameters
    ----------
    t : float
        Current time [yr].
    state_ext : jax.Array, shape (N+1,)
        Extended state vector (entropy + dSdr_cmb).
    args : tuple
        ``(eos, params, mesh, bc, heating_static, H_radio_fn)``: same
        as ``dSdt``. ``bc`` must have inner_bc_type = 5 and the
        energy_balance constants (cmb_area, core_M, cmb_dr_cmb) populated.

    Returns
    -------
    jax.Array
        d(state_ext)/dt at the same layout, [J/kg/K/yr] for entropy,
        [J/kg/K/m/yr] for dSdr_cmb.
    """
    return _dSdt_energy_balance_parts(t, state_ext, args).rate


def step_powers(
    t: float,
    y: jax.Array,
    args: tuple,
    mode: str,
    aux: StepPowersAux,
) -> jax.Array:
    """Powers [W] at one solver state for per-call energy integrals.

    Calls the mode's parts function once and returns the boundary, source,
    and residual powers in the order of the numpy ``_step_powers``:
    ``[-F_int*A_int, F_cmb*A_cmb, Q_radio, Q_tidal, Q_radio_cons,
    Q_tidal_cons, residual]``.

    Parameters
    ----------
    t : float
        Node time [yr].
    y : jax.Array
        Node state vector in physical units (entropy [J/kg/K], plus
        dSdr_cmb for energy_balance, and dSdr_cmb, T_core and the shell for core_module).
    args : tuple
        RHS argument tuple: (eos, params, mesh, bc, heating_static, H_radio_fn, ...).
    mode : str
        Solver mode ('quasi_steady', 'energy_balance' or 'core_module').
    aux : StepPowersAux
        Boundary areas.

    Returns
    -------
    jax.Array, shape (7,)
        Boundary heat flows, source powers, and entropy balance residual [W].
    """
    eos, params, mesh, bc, heating_static, H_radio_fn = args[:6]
    parts_fn = _PARTS_REGISTRY.get(mode)
    if parts_fn is None:
        raise ValueError(
            f'mode={mode!r} is not supported by step_powers; expected '
            f'one of {list(_PARTS_REGISTRY.keys())}.'
        )
    parts = parts_fn(t, y, args)
    mass = mesh.cell_density * mesh.volume
    n_stag = mass.shape[0]
    dSdt_stag = parts.rate[:n_stag] / SECS_PER_YEAR

    p_int = -parts.heat_flux[-1] * aux.A_int
    p_cmb = parts.heat_flux[0] * aux.A_cmb

    heating_radio = H_radio_fn(t) * mesh.silicate_fraction
    Q_radio = jnp.dot(heating_radio, mass)
    Q_tidal = jnp.dot(heating_static, mass)

    T_phase = parts.phase_stag.temperature
    vol, lid_power = mesh.volume, 0.0
    if parts.lid is not None:
        # the fluid part of the top cell and the lid energy net of the fluid it takes
        V, ddelta, dE, H_f, *_ = parts.lid
        vol = vol.at[-1].set(V)
        lid_power = aux.A_int * (dE - H_f * ddelta)
    lhs = jnp.sum(mesh.cell_density * T_phase * dSdt_stag * vol) + lid_power
    heat_mass = mass * (T_phase / jnp.maximum(T_phase, 1.0))
    rhs = p_int + p_cmb + jnp.dot(heating_radio + heating_static, heat_mass)

    return jnp.array([p_int, p_cmb, Q_radio, Q_tidal, Q_radio, Q_tidal, lhs - rhs])


def lid_weight(t: float, y: jax.Array, args: tuple, mode: str) -> jax.Array:
    """Lid weight at one solver state of a right-hand side with the lid; 0 for a handed-over lid.

    Raises
    ------
    ValueError
        For a mode without a parts function, or a right-hand side without the lid.
    """
    parts_fn = _PARTS_REGISTRY.get(mode)
    if parts_fn is None:
        raise ValueError(f'mode={mode!r} is not supported by lid_weight')
    parts = parts_fn(t, y, args)
    if parts.lid is None:
        raise ValueError('lid_weight needs a right-hand side with the lid')
    return parts.lid[5]


# ---------------------------------------------------------------------------
# core_module core BC RHS (state vector = [S, dSdr_cmb, T_core, shell temperatures])
# ---------------------------------------------------------------------------


def dSdt_core_module(
    t: float,
    state_ext: jax.Array,
    args: tuple,
) -> jax.Array:
    """RHS for the core_module core BC mode (extended state, N+2 plus the shell).

    Mirrors the numpy ``EntropySolver._core_module_rhs_per_s`` closure.
    The CMB flux is ``aragog.core.cmb_boundary_layer_flux`` of T_core and
    the bottom cell, shared by the bottom cell and the core, and T_core
    integrates the core budget's cooling rate under it. The boundary
    entropy gradient evolves by the ``dSdt_energy_balance`` balance with
    the budget's effective capacity, so the CMB basic node rides on the
    core; the slot sets no flux and does not enter the reported CMB node,
    which is the bottom cell carried to the CMB pressure, and the CMB
    temperature is T_core. State layout:

        state_ext[0:N] = S at staggered nodes [J/kg/K]
        state_ext[N]   = dSdr_cmb at the CMB basic node [J/kg/K/m]
        state_ext[N+1] = T_core, the integrated CMB temperature [K]
        state_ext[N+2:] = shell cell temperatures [K] of a stratified budget
        With ``bc.lid`` the state ends with the lid thickness [m] and energy [J/m^2].

    Parameters
    ----------
    t : float
        Current time [yr].
    state_ext : jax.Array, shape (N+2,) or (N+2+n_shell,)
        Extended state vector (entropy, dSdr_cmb, T_core, shell temperatures).
    args : tuple
        ``(eos, params, mesh, bc, heating_static, H_radio_fn,
        core_budget, q_radio_core, ra_crit[, t_surf[, phase_law]])``: the ``dSdt`` six
        plus the ``aragog.core.CoreEnergyBudget`` whose rates close the
        boundary, the constant core internal source power [W], the critical
        Rayleigh number of the CMB boundary layer (NaN selects Thiriet et al. 2019 eq. 16,
        with the mantle thickness, the contrast across the shell and the bottom cell's
        viscosity at the CMB pressure) and the surface temperature [K] of that contrast
        (NaN or absent: the top cell's temperature). ``phase_law`` 1.0 blends ``ra_crit`` 450
        and eq. 16 by the melt weight of the two-stage viscosity blend of that bottom-cell
        state (``ra_crit_cmb = 'phase'``), and a weight that is not finite gives a NaN CMB
        flux; 0.0 or absent keeps ``ra_crit``.
        A stratified budget's CMB flux sees the top shell cell, and the CMB basic node rides
        on it.
        A budget with a ``solid_layer`` puts the resistance of frozen iron in series with the
        CMB boundary layer (``aragog.core.solid_layer``).

    Returns
    -------
    jax.Array
        d(state_ext)/dt at the same layout, [J/kg/K/yr] for entropy,
        [J/kg/K/m/yr] for dSdr_cmb, [K/yr] for T_core and the shell.
    """
    return _dSdt_core_module_parts(t, state_ext, args).rate


def _dSdt_core_module_parts(
    t: float, state_ext: jax.Array, args: tuple, lid_shift=None
) -> RhsParts:
    """Rate, heat flux and staggered phase of ``dSdt_core_module``; ``heat_flux[0]`` is the
    boundary-layer flux. ``lid_shift`` goes to :func:`~aragog.jax.phase.compute_fluxes`."""
    from aragog.core.boundary_layer import cmb_boundary_layer_flux

    eos, params, mesh, bc, heating_static, H_radio_fn = args[:6]
    core_budget, q_radio_core, ra_crit = args[6:9]
    t_surf = args[9] if len(args) > 9 else jnp.nan
    # 1.0 selects the CMB law by phase (ra_crit_cmb = 'phase', ra_crit NaN as its eq. 16 base).
    phase_law = args[10] if len(args) > 10 else 0.0
    shell = core_budget.stratification
    heating = heating_static + H_radio_fn(t) * mesh.silicate_fraction
    state_ext, y_lid = _lid_split(state_ext, bc)
    n_stag = mesh.P_stag.shape[0]
    S = state_ext[:n_stag]
    dSdr_cmb = state_ext[n_stag]
    t_core = state_ext[n_stag + 1]
    t_shell = state_ext[n_stag + 2 :]

    # The interior flux assembly is the energy_balance one, with the gradient slot setting the
    # CMB basic-node entropy; the CMB flux itself is replaced below by the boundary-layer law.
    r_basic = mesh.radii_basic
    r_stag_0 = 0.5 * (r_basic[0] + r_basic[1])
    dr_offset = r_basic[0] - r_stag_0
    S_basic_cmb = S[0] + dSdr_cmb * dr_offset

    flux_out = compute_fluxes(
        S,
        t,
        eos,
        params,
        mesh,
        heating,
        S_basic_cmb_override=S_basic_cmb,
        dSdr_cmb_override=dSdr_cmb,
        lid_shift=lid_shift,
        **_surface_overrides(bc),
    )
    heat_flux = flux_out.heat_flux

    phase_stag = evaluate_phase(eos, params, mesh.P_stag, S, include_rheology=False)
    S_basic_default = entropy_at_basic_nodes(mesh, S)
    S_basic = S_basic_default.at[0].set(S_basic_cmb)
    phase_basic = evaluate_phase(eos, params, mesh.P_basic, S_basic, include_rheology=False)

    heat_flux = _apply_surface_bc(heat_flux, bc, phase_basic.temperature)
    # The CMB flux is set by T_core against the bottom cell's entropy at the CMB pressure, with
    # the layer's properties at the mean of the two temperatures (Thiriet et al. 2019).
    t_hot = jnp.maximum(t_shell[-1] if shell else t_core, 1.0)
    t_m = eos.temperature(mesh.P_basic[0], S[0])
    # Ra_i of eq. 16 takes the interior viscosity: the bottom cell's own state, at T_m.
    interior = evaluate_phase(eos, params, mesh.P_basic[:1], S[:1])
    w_liq, law_on = 1.0 - interior.visc_solid_weight[0], phase_law > 0.0

    def mantle_flux(t_s):
        """Flux [W/m^2] of the mantle layer below iron with the surface temperature [K]."""
        s_bl = eos.entropy_at_temperature(mesh.P_basic[0], 0.5 * (t_s + t_m))
        bl = evaluate_phase(eos, params, mesh.P_basic[:1], jnp.reshape(s_bl, (1,)))
        return cmb_boundary_layer_flux(
            t_s,
            t_m,
            conductivity=bl.thermal_conductivity[0],
            density=bl.density[0],
            heat_capacity=eos.heat_capacity(mesh.P_basic[0], s_bl),
            expansivity=eos.material_expansivity(mesh.P_basic[0], s_bl),
            viscosity=bl.viscosity[0],
            gravity=mesh.gravity[0],
            dr_half=r_stag_0 - r_basic[0],
            ra_crit=ra_crit,
            shell_thickness=r_basic[-1] - r_basic[0],
            shell_contrast=t_s
            - jnp.where(jnp.isnan(t_surf), eos.temperature(mesh.P_stag[-1], S[-1]), t_surf),
            interior_viscosity=interior.viscosity[0],
            liquid_weight=jnp.where(law_on, w_liq, jnp.nan),
        )

    if (iron := core_budget.solid_layer) is None:
        flux_cmb = mantle_flux(t_hot)
    else:
        _, flux_cmb = iron.surface(iron.properties(core_budget), t_hot, t_m, mantle_flux)
    heat_flux = heat_flux.at[0].set(flux_cmb)
    # NaN is the off value of the weight: a weight that is not finite under the law gives NaN.
    heat_flux = heat_flux.at[0].set(
        jnp.where(law_on & ~jnp.isfinite(w_liq), jnp.nan, heat_flux[0])
    )

    dTdS_cmb = phase_basic.temperature_slope[0]
    lid_fix = lid_terms = None
    if y_lid is not None:
        heat_flux, *lid_fix, lid_terms = _lid_apply(
            eos,
            params,
            mesh,
            bc,
            y_lid,
            S,
            phase_stag,
            heat_flux,
            flux_out,
            phase_basic.temperature[-1],
        )

    cap = mesh.cell_density * phase_stag.temperature
    delta_energy_flux, capacitance = _lid_divergence(heat_flux, mesh, cap, lid_fix)
    dSdt_per_s = -delta_energy_flux / capacitance
    dSdt_per_s = dSdt_per_s + flux_out.heating / jnp.maximum(phase_stag.temperature, 1.0)
    dSdt_per_yr = dSdt_per_s * SECS_PER_YEAR

    # dT_core/dt = (q_radio - F_cmb A_cmb) / C_eff(T_core); the 1 K floor mirrors the numpy
    # path, since the melting curve and adiabat are undefined at non-positive temperature.
    E_tot_cmb = heat_flux[0] * bc.cmb_area
    if shell:
        dT_core_dt_per_s, d_shell = core_budget.core_rates(
            jnp.maximum(t_core, 1.0), jnp.maximum(t_shell, 1.0), E_tot_cmb, q_radio_core
        )
        dT_top = d_shell[-1]
    else:
        dT_core_dt_per_s = core_budget.dtcmb_dt(
            jnp.maximum(t_core, 1.0), E_tot_cmb, q_sources=q_radio_core
        )
        d_shell, dT_top = jnp.zeros(0), dT_core_dt_per_s
    # The CMB basic node rides on the core (its top shell cell): its temperature changes at
    # that rate, converted through (dS/dT)_P of the node's blend.
    dSdt_basic_cmb_per_s = dT_top / dTdS_cmb
    d_dSdr_cmb_dt_per_s = (dSdt_per_s[0] - dSdt_basic_cmb_per_s) * 2.0 / bc.cmb_dr_cmb

    rate = jnp.concatenate(
        [
            dSdt_per_yr,
            jnp.array([d_dSdr_cmb_dt_per_s * SECS_PER_YEAR]),
            jnp.array([dT_core_dt_per_s * SECS_PER_YEAR]),
            d_shell * SECS_PER_YEAR,
        ]
    )
    return RhsParts(
        rate=_lid_rates(rate, lid_terms),
        heat_flux=heat_flux,
        phase_stag=phase_stag,
        lid=lid_terms,
        lid_shared=flux_out.lid_shared,
    )


_PARTS_REGISTRY: dict[str, Callable] = {
    'quasi_steady': _dSdt_parts,
    'energy_balance': _dSdt_energy_balance_parts,
    'core_module': _dSdt_core_module_parts,
}


# ---------------------------------------------------------------------------
# Solver wrapper
# ---------------------------------------------------------------------------


def solve_entropy(
    S0: jax.Array,
    t_start: float,
    t_end: float,
    eos: EntropyEOS_JAX,
    params: PhaseParams,
    mesh: MeshArrays,
    bc: BoundaryParams,
    heating: jax.Array,
    atol: float = 0.01,
    rtol: float = 1e-4,
    max_steps: int = 100_000,
    method: str = 'implicit_euler',
) -> SolveResult:
    """Integrate the entropy equation from t_start to t_end.

    Parameters
    ----------
    S0 : jax.Array
        Initial entropy at staggered nodes [J/kg/K].
    t_start, t_end : float
        Integration interval [yr].
    eos : EntropyEOS_JAX
        JAX EOS tables.
    params : PhaseParams
        Material parameters.
    mesh : MeshArrays
        Mesh geometry. The peak of the separation flux is found anew for ``eos`` and ``params``.
    bc : BoundaryParams
        Boundary conditions.
    heating : jax.Array
        Internal heating [W/kg] at staggered nodes.
    atol, rtol : float
        Solver tolerances.
    max_steps : int
        Maximum number of solver steps.

    Returns
    -------
    SolveResult
        Final entropy, time, step count, success flag.

    Raises
    ------
    ValueError
        For a type 5 setup that :func:`check_surface_temperature` refuses, for tables that
        ``with_separation_peak`` refuses, and for an unknown ``method``.
    """
    check_surface_temperature(eos, params, mesh, bc)
    mesh = with_separation_peak(mesh, eos, params)

    # Lazy import: keeps the rest of this module importable when
    # diffrax is not installed. Callers using only dSdt /
    # BoundaryParams / phase helpers do not need diffrax.
    import diffrax

    # Build a closure that captures the static args (eos, params, mesh, bc).
    # diffrax traces through `args` as a pytree, but RegularGridInterpolator
    # closures inside the EOS don't survive pytree operations. By capturing
    # them in a closure and passing only the dynamic state (S) + heating
    # through args, we avoid this issue.
    def _rhs(t, S, dynamic_args):
        h = dynamic_args
        # Standalone test path: no radionuclides table is exposed,
        # so radio heating defaults to zero.
        return dSdt(t, S, (eos, params, mesh, bc, h, _no_radio))

    term = diffrax.ODETerm(_rhs)
    _solvers = {
        'tsit5': diffrax.Tsit5,  # explicit RK5, fast JIT (~5s)
        'implicit_euler': diffrax.ImplicitEuler,  # 1-stage implicit, moderate JIT (~14s)
        'kvaerno3': diffrax.Kvaerno3,  # 4-stage ESDIRK, slow JIT (~minutes)
        'kvaerno5': diffrax.Kvaerno5,  # 7-stage ESDIRK, very slow JIT
    }
    if method not in _solvers:
        raise ValueError(f'Unknown solver method: {method}. Choose from {list(_solvers)}')
    solver = _solvers[method]()
    controller = diffrax.PIDController(
        atol=atol,
        rtol=rtol,
    )

    # Initial step size: small fraction of the time interval.
    # Guard against zero or negative intervals.
    dt0 = max((t_end - t_start) * 1e-6, 1e-10)

    sol = diffrax.diffeqsolve(
        term,
        solver,
        t0=t_start,
        t1=t_end,
        dt0=dt0,
        y0=S0,
        args=heating,
        stepsize_controller=controller,
        saveat=diffrax.SaveAt(t1=True),
        max_steps=max_steps,
    )

    S_final = sol.ys[0]  # SaveAt(t1=True) saves one snapshot at t1
    t_final = float(np.asarray(sol.ts[0]).item())
    n_steps = int(np.asarray(sol.stats['num_steps']).item())
    success = bool(np.asarray(sol.result == diffrax.RESULTS.successful).item())

    return SolveResult(
        S_final=S_final,
        t_final=t_final,
        n_steps=n_steps,
        success=success,
    )
