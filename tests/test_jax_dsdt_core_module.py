"""Tests for ``aragog.jax.solver.dSdt_core_module`` and its factory branch.

The core_module JAX RHS (extended state ``[S, dSdr_cmb, T_core]`` of
length N+2) mirrors the numpy ``EntropySolver._dSdt_single`` closure for
``core_bc='core_module'``: the energy_balance boundary-gradient balance
with the staged core-evolution budget's effective heat capacity in place
of the isothermal-reservoir factor. The contract clauses exercised here:

- the factory refuses the mode without a budget and enforces the N+2
  nondim-scale shape;
- the JAX RHS reproduces the numpy RHS on a real-EOS driven state to
  integrator precision, component by component, including both boundary
  slots (the check that keeps CVODE's Newton iteration consistent);
- the analytic Jacobian is finite and carries the boundary couplings
  the FD path resolves (the custom JVP through the inner-core root search
  must survive ``jacrev``).
"""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
pytest.importorskip('equinox')

jax.config.update('jax_enable_x64', True)

from aragog.jax.solver import _dSdt_core_module_parts, dSdt_core_module  # noqa: E402
from tests.conftest import entropy_eos_copy, entropy_eos_jax, needs_eos  # noqa: E402
from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build  # noqa: E402

# Module tier: the real-EOS parity and Jacobian solves are smoke and slow;
# the two factory-contract tests carry the unit marker so the PR lane still runs them.
pytestmark = [pytest.mark.timeout(300)]


def _tiny_budget(r_cmb: float = 3.48e6):
    from aragog.core import build_core_module_budget

    return build_core_module_budget(
        {'melting_curve': 'iron', 'light_element_fraction': 0.1, 'depression': 1.2},
        r_cmb=r_cmb,
        p_cmb_fallback=135e9,
    )


@pytest.mark.unit
def test_factory_requires_budget_for_core_module():
    """The factory refuses core_bc_mode='core_module' without a budget:
    a silent None would surface later as an AttributeError inside the
    first jitted RHS call, after CVODE is already wired up."""
    from aragog.jax.nondim import NonDimScales
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    n = 4
    scales = NonDimScales(state_scale=np.full(n + 2, 1.0), t_ref=1.0)
    with pytest.raises(ValueError, match='requires core_module_budget'):
        build_jax_rhs_and_jacobian(
            eos_jax=None,
            phase_params=None,
            mesh_arrays=None,
            boundary_params=None,
            heating_array=np.zeros(n),
            scales=scales,
            core_bc_mode='core_module',
        )


@pytest.mark.unit
def test_factory_shape_contract_core_module():
    """core_module expects N+2 nondim scales: N+1 (the energy_balance
    length, the most plausible off-by-one) raises the incompatibility
    error, and N+2 with a budget builds callable rhs/jac functions."""
    from aragog.jax.nondim import NonDimScales
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    n = 4
    budget = _tiny_budget()
    bad_scales = NonDimScales(state_scale=np.full(n + 1, 1.0), t_ref=1.0)
    with pytest.raises(ValueError, match='incompatible'):
        build_jax_rhs_and_jacobian(
            eos_jax=None,
            phase_params=None,
            mesh_arrays=None,
            boundary_params=None,
            heating_array=np.zeros(n),
            scales=bad_scales,
            core_bc_mode='core_module',
            core_module_budget=budget,
        )

    good_scales = NonDimScales(state_scale=np.full(n + 2, 1.0), t_ref=1.0)
    kwargs = dict(
        eos_jax=None,
        phase_params=None,
        mesh_arrays=None,
        boundary_params=None,
        heating_array=np.zeros(n),
        scales=good_scales,
        core_bc_mode='core_module',
        core_module_budget=budget,
    )
    rhs_fn, jac_fn, info = build_jax_rhs_and_jacobian(**kwargs, core_module_ra_crit_cmb=450.0)
    assert callable(rhs_fn) and callable(jac_fn)
    assert info['rhs_calls'] == 0
    # The critical Rayleigh number comes from the caller (the solver's value): None selects
    # Thiriet eq. 16; a number must be positive and finite.
    build_jax_rhs_and_jacobian(**kwargs, core_module_ra_crit_cmb=None)
    for bad in (0.0, -450.0, float('nan'), float('inf')):
        with pytest.raises(ValueError, match='ra_crit_cmb must be positive and finite'):
            build_jax_rhs_and_jacobian(**kwargs, core_module_ra_crit_cmb=bad)
    # A stratified budget builds: its shell temperatures are state after T_core.
    kwargs['core_module_budget'] = budget.__class__(
        budget.profiles,
        budget.melting_curve,
        ds_fusion=170.0,
        icn_width=10.0,
        stratification=True,
        k_core=130.0,
        layer={'n_cells': 8},
    )
    with pytest.raises(ValueError, match='incompatible'):
        build_jax_rhs_and_jacobian(**kwargs, core_module_ra_crit_cmb=450.0)
    size = kwargs['scales'].n + 8
    kwargs['scales'] = NonDimScales(state_scale=np.ones(size), t_ref=1.0)
    build_jax_rhs_and_jacobian(**kwargs, core_module_ra_crit_cmb=450.0)


def _build_numpy_solver(shared_eos):
    """The driven core_module solver from the smoke harness, radau-free.

    Kept in sync with tests/test_entropy_solver_core_module_smoke.py's
    ``_build`` so the parity state matches a configuration the solve
    tests actually integrate.
    """
    return _build('core_module', shared_eos, CORE_MODULE_PARAMS, s_init='driven')


def _build_jax_pieces(solver):
    """JAX pytrees mirroring the numpy solver's mesh, phases, BC and mantle heating."""
    from aragog.jax.phase import MeshArrays, PhaseParams
    from aragog.jax.solver import BoundaryParams, _no_radio, make_radio_heating_fn

    eos_jax = entropy_eos_jax()
    mesh_jax = MeshArrays.from_numpy_mesh(solver.evaluator.mesh)
    pm = solver.parameters.phase_mixed
    pl = solver.parameters.phase_liquid
    ps = solver.parameters.phase_solid
    en = solver.parameters.energy
    params_jax = PhaseParams(
        phi_rheo=float(pm.rheological_transition_melt_fraction),
        phi_width=float(pm.rheological_transition_width),
        viscosity_solid=float(ps.viscosity),
        viscosity_liquid=float(pl.viscosity),
        grain_size=float(pm.grain_size),
        k_solid=float(ps.thermal_conductivity),
        k_liquid=float(pl.thermal_conductivity),
        matprop_smooth_width=float(pm.matprop_smooth_width),
        conduction=bool(en.conduction),
        convection=bool(en.convection),
        grav_sep=bool(en.gravitational_separation),
        mixing=bool(en.mixing),
        eddy_diff_thermal=float(en.eddy_diffusivity_thermal),
        eddy_diff_chemical=float(en.eddy_diffusivity_chemical),
        kappah_floor=float(en.kappah_floor),
        mlt_switch_width=float(en.mlt_switch_width),
        convective_threshold=float(en.convective_threshold),
        phase_smoothing=str(en.phase_smoothing),
        phase_smoothing_width=float(pm.matprop_smooth_width) or 1.0e-2,
        rheology=ps.rheology,
        cmb_from_node_1=solver.parameters.boundary_conditions.inner_boundary_condition
        in (2, 3),
    )
    bc_cfg = solver.parameters.boundary_conditions
    bc_jax = BoundaryParams(
        outer_bc_type=1,  # grey body, as in the numpy harness
        outer_bc_value=0.0,
        emissivity=float(bc_cfg.emissivity),
        T_eq=float(bc_cfg.equilibrium_temperature),
        inner_bc_type=1,  # unused by dSdt_core_module, whose CMB flux is the boundary-layer law
        inner_bc_value=0.0,
        core_density=float(solver._core_density),
        core_heat_capacity=float(solver._core_cp),
        tfac_core_avg=float(solver._core_tfac),
        cmb_area=float(solver._cmb_area),
        core_M=float(solver._core_M),
        cmb_dr_cmb=float(solver._cmb_dr_cmb),
    )
    n_stag, radio = solver._n_stag, solver.parameters.radionuclides if en.radionuclides else []
    keys = ('heat_production', 'abundance', 'concentration', 't0_years', 'half_life_years')
    args = (
        eos_jax,
        params_jax,
        mesh_jax,
        bc_jax,
        jnp.asarray(en.tidal_array, dtype=float) if en.tidal else jnp.zeros(n_stag),
        make_radio_heating_fn(*([getattr(r, k) for r in radio] for k in keys))
        if radio
        else _no_radio,
        solver._core_module_budget,
        float(solver._core_module_q_radio),
        float('nan')
        if solver._core_module_ra_crit_cmb is None
        else float(solver._core_module_ra_crit_cmb),
    )
    return args


@pytest.mark.smoke
@needs_eos
def test_the_rhs_gives_the_same_rates_without_jit():
    """With jit off (jax.disable_jit, JAX_DISABLE_JIT) the core_module RHS runs eagerly on the
    driven state and gives the rates of the default call, the core cooling slot included."""
    solver = _build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    args = _build_jax_pieces(solver)
    y = np.asarray(solver._S0, dtype=float)
    y[solver._n_stag + 1] += 50.0
    f_on = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), args))
    try:
        with jax.disable_jit():
            f_off = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), args))
    except RecursionError as exc:
        pytest.fail(f'the core_module RHS recursed with jit off: {exc}')
    assert np.all(np.isfinite(f_on)) and f_on[solver._n_stag + 1] < 0.0
    np.testing.assert_allclose(f_off, f_on, rtol=1e-12, atol=0.0)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_dsdt_core_module_direct_call_bounds_and_transient_excursion():
    """Direct evaluation of dSdt_core_module asserts shape, bounds, and excursion safety.

    Exercises:
    1. Shape contract: d(state_ext)/dt has shape (N+2,).
    2. Cooling direction: when CMB heat flux is positive and radioactive
       heating is absent, the core cooling rate dT_core/dt is strictly negative.
    3. Transient excursion protection: when an integrator excursion drives
       T_core non-positive (e.g. -50 K), the 1.0 K floor inside dSdt_core_module
       prevents passing non-positive temperatures to the budget, ensuring the
       RHS evaluates at the 1 K floor value and remains finite.
    4. Flux law: the gradient slot does not change the core or the bottom
       cell, and the sign of the core rate follows T_core against the
       mantle (a colder core is heated).
    """

    solver = _build_numpy_solver(entropy_eos_copy())
    args = _build_jax_pieces(solver)
    n_stag = solver._n_stag
    y0 = np.asarray(solver._S0, dtype=float)
    y0[n_stag + 1] += 50.0  # a core 50 K above the mantle

    # Base evaluation
    f0 = np.asarray(dSdt_core_module(0.0, jnp.asarray(y0), args)).ravel()
    assert f0.shape == (n_stag + 2,)
    assert np.all(np.isfinite(f0))
    # Core cooling rate must be negative under positive CMB heat flow
    assert f0[n_stag + 1] < 0.0

    # Excursion test: stub budget returns NaN for T < 1 K to verify the floor guard
    class GuardedBudget:
        stratification = False
        solid_layer = None

        def __init__(self, inner):
            self.inner = inner

        def dtcmb_dt(self, t_cmb, q_cmb, q_sources=0.0):
            return jnp.where(
                t_cmb < 1.0,
                jnp.nan,
                self.inner.dtcmb_dt(t_cmb, q_cmb, q_sources=q_sources),
            )

    args_guarded = (*args[:6], GuardedBudget(args[6]), *args[7:])
    y_floor = y0.copy()
    y_floor[n_stag + 1] = 1.0
    f_floor = np.asarray(dSdt_core_module(0.0, jnp.asarray(y_floor), args_guarded)).ravel()
    assert np.all(np.isfinite(f_floor))

    y_excursion = y0.copy()
    y_excursion[n_stag + 1] = -50.0
    f_exc = np.asarray(dSdt_core_module(0.0, jnp.asarray(y_excursion), args_guarded)).ravel()
    assert f_exc.shape == (n_stag + 2,)
    assert np.all(np.isfinite(f_exc))
    np.testing.assert_allclose(np.asarray(f_exc), np.asarray(f_floor), rtol=1e-12)

    # The gradient slot does not set the flux: perturbing it leaves the core and the
    # bottom cell unchanged.
    y_slot = y0.copy()
    y_slot[n_stag] += 1e-5
    f_slot = np.asarray(dSdt_core_module(0.0, jnp.asarray(y_slot), args)).ravel()
    assert f_slot[n_stag + 1] == f0[n_stag + 1]
    assert f_slot[0] == f0[0]

    # A hotter core loses heat faster and heats the bottom cell; a core colder than the
    # mantle is heated and cools the bottom cell (second law at the CMB).
    for d_core, core_sign in ((10.0, -1.0), (-1000.0, 1.0)):
        y_core = y0.copy()
        y_core[n_stag + 1] += d_core
        f_core = np.asarray(dSdt_core_module(0.0, jnp.asarray(y_core), args)).ravel()
        assert np.sign(f_core[n_stag + 1]) == core_sign
        assert np.sign(f_core[0] - f0[0]) == -core_sign


@pytest.mark.slow
@pytest.mark.reference_pinned
@needs_eos
def test_rhs_parity_with_numpy_on_driven_state(monkeypatch):
    """The JAX RHS matches the numpy RHS with the identity expansivity component-by-component
    on the driven real-EOS state, including the dSdr_cmb and T_core slots.

    This is the contract that keeps CVODE's Newton iteration coherent
    when the analytic Jacobian is active. The comparison runs at the
    cold-start state AND at a perturbed state (dSdr_cmb doubled, T_core
    +150 K into the nucleation band) so agreement is not an artifact of
    the FD cold start's near-zero gradient; the perturbed T_core also
    drags C_eff away from its secular value, exercising the capacity
    swap on both sides.
    """

    solver = _build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    args = _build_jax_pieces(solver)
    n_stag = solver._n_stag

    y0 = np.asarray(solver._S0, dtype=float)
    y0[n_stag + 1] += 50.0  # a core 50 K above the mantle, so the CMB carries heat
    states = [y0]
    y1 = y0.copy()
    y1[n_stag] *= 2.0
    y1[n_stag + 1] += 150.0
    states.append(y1)

    for k, y in enumerate(states):
        f_np = np.asarray(solver.dSdt(0.0, y)).ravel()
        f_jax = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), args)).ravel()
        assert f_np.shape == f_jax.shape == (n_stag + 2,)
        denom = np.maximum(np.maximum(np.abs(f_np), np.abs(f_jax)), 1e-12)
        rel = np.abs(f_np - f_jax) / denom
        # With the same expansivity on both sides every component matches, the boundary
        # slots included.
        assert rel.max() < 1e-10, (
            f'state {k}: max rel err {rel.max():.3e} at component {rel.argmax()} '
            f'(numpy {f_np[rel.argmax()]:.6e} vs jax {f_jax[rel.argmax()]:.6e})'
        )
        # The boundary slots must be active, not vacuously matching zeros:
        # the driven profile cools the core through a real flux.
        assert f_np[n_stag + 1] < 0.0

    # q_radio path: with the same nonzero core source both sides agree on the boundary
    # slots, and a source comparable to the CMB heat flow warms the cooling rate.
    f_jax_base = np.asarray(dSdt_core_module(0.0, jnp.asarray(y0), args)).ravel()
    q_radio = 5.0e12
    solver._core_module_q_radio = q_radio
    args_r = args[:7] + (q_radio,) + args[8:]
    try:
        f_np_r = np.asarray(solver.dSdt(0.0, y0)).ravel()
    finally:
        solver._core_module_q_radio = 0.0
    f_jax_r = np.asarray(dSdt_core_module(0.0, jnp.asarray(y0), args_r)).ravel()
    for slot in (n_stag, n_stag + 1):
        denom = max(abs(f_np_r[slot]), abs(f_jax_r[slot]), 1e-12)
        assert abs(f_np_r[slot] - f_jax_r[slot]) / denom < 1e-8
    assert f_jax_r[n_stag + 1] > f_jax_base[n_stag + 1], (
        'a positive core source must warm the cooling rate'
    )

    # ra_crit_cmb reaches both RHS: with a core 1000 K above the base the flux is on the
    # boundary-layer branch, so a 4x larger fixed Ra_crit thickens the layer and slows the
    # cooling (the eq. 16 default here is larger than both).
    y_hot = y0.copy()
    y_hot[n_stag + 1] += 1000.0
    monkeypatch.setattr(solver, '_core_module_ra_crit_cmb', 450.0)
    f_hot = np.asarray(solver.dSdt(0.0, y_hot)).ravel()
    monkeypatch.setattr(solver, '_core_module_ra_crit_cmb', 1800.0)
    f_np_c = np.asarray(solver.dSdt(0.0, y_hot)).ravel()
    f_jax_c = np.asarray(
        dSdt_core_module(0.0, jnp.asarray(y_hot), args[:8] + (1800.0,))
    ).ravel()
    np.testing.assert_allclose(f_np_c[n_stag:], f_jax_c[n_stag:], rtol=1e-8)
    assert f_hot[n_stag + 1] < f_np_c[n_stag + 1] < 0.0


@pytest.mark.slow
@needs_eos
def test_jacobian_carries_boundary_couplings():
    """``jacrev`` through the RHS (budget custom-JVP included) yields a
    finite Jacobian whose T_core row and column carry the couplings the
    sparsity pattern promises: dT_core_dt responds to the bottom cell and
    to T_core (through the boundary-layer flux), and the bottom cell
    responds to T_core (it receives the same flux). A zero cross-coupling
    here means the custom JVP was lost and CVODE's Newton would iterate on
    wrong derivatives.
    """
    solver = _build_numpy_solver(entropy_eos_copy())
    args = _build_jax_pieces(solver)
    n_stag = solver._n_stag
    y0 = np.asarray(solver._S0, dtype=float)

    # Pin T_core inside the nucleation-active band (scanned from the budget): outside it
    # d(C_eff)/dT_core is exactly zero and the self-coupling assertion would fail for any
    # JVP rule; the default T_core depends on the EOS tables in use.
    budget = solver._core_module_budget
    secular = float(budget.secular_capacity())
    scan = np.linspace(3200.0, 6000.0, 281)
    active = [t for t in scan if float(budget.latent_capacity(t)) > 0.01 * secular]
    assert active, 'no nucleation-active band in scan range; params drifted'
    y0[n_stag + 1] = float(np.median(active))
    y0 = jnp.asarray(y0)

    J = np.asarray(jax.jacrev(lambda y: dSdt_core_module(0.0, y, args))(y0))
    assert J.shape == (n_stag + 2, n_stag + 2)
    assert np.all(np.isfinite(J))
    # dT_core/dt depends on the flux, which depends on T_core and on the bottom cell's
    # entropy, but not on the gradient slot.
    assert abs(J[n_stag + 1, 0]) > 0.0
    assert J[n_stag + 1, n_stag] == 0.0
    # dT_core/dt depends on T_core through the flux and C_eff(T_core); the C_eff part
    # survives only because reverse-mode keeps the budget's custom JVP.
    assert abs(J[n_stag + 1, n_stag + 1]) > 0.0
    # The gradient slot rides on the cooling rate.
    assert abs(J[n_stag, n_stag + 1]) > 0.0
    # The bottom cell receives the CMB flux directly, so it couples to T_core and no
    # longer to the gradient slot.
    assert abs(J[0, n_stag + 1]) > 0.0
    # The gradient slot is inert: its column is zero outside its own row.
    np.testing.assert_array_equal(np.delete(J[:, n_stag], n_stag), 0.0)


@pytest.mark.unit
@pytest.mark.physics_invariant
@needs_eos
def test_boundary_slots_match_numpy_on_a_five_node_mesh():
    """The production JAX RHS and the numpy RHS agree on every component, both boundary
    slots included, on a 5-node mesh with the core 50 K above the mantle."""
    solver = _build(
        'core_module',
        entropy_eos_copy(identity_alpha=True),
        CORE_MODULE_PARAMS,
        s_init='driven',
        n_nodes=5,
    )
    n_stag = solver._n_stag
    y = np.asarray(solver._S0, dtype=float)
    y[n_stag + 1] += 50.0
    f_np = np.asarray(solver.dSdt(0.0, y)).ravel()
    f_jax = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), _build_jax_pieces(solver))).ravel()
    assert f_np.shape == f_jax.shape == (n_stag + 2,)
    np.testing.assert_allclose(f_jax, f_np, rtol=1e-10)
    assert f_np[n_stag + 1] < 0.0


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_the_heated_rhs_matches_numpy_after_the_start():
    """With radiogenic and tidal heating, the JAX RHS from the helper's heating matches the
    numpy RHS 0.75 yr after the radiogenic reference time, at the source the decay law gives."""
    from aragog.parser import _Radionuclide

    al = _Radionuclide(  # 4e6 ppm is a mass fraction of 4: 1e-6 W/kg at t0
        name='Al26',
        t0_years=0.25,
        abundance=0.5,
        concentration=4e6,
        heat_production=5e-7,
        half_life_years=1.0,
    )
    solver = _build(
        'core_module',
        entropy_eos_copy(identity_alpha=True),
        CORE_MODULE_PARAMS,
        s_init='driven',
        core_offset=50.0,
        radionuclides=[al],
        tidal_array=np.linspace(1e-12, 5e-12, 9),
    )
    args, y, n = _build_jax_pieces(solver), np.asarray(solver._S0, dtype=float), solver._n_stag
    f_jax = np.asarray(dSdt_core_module(1.0, jnp.asarray(y), args))
    f_np = np.asarray(solver.dSdt(1.0, y), dtype=float)
    assert np.asarray(solver.state.heating_radio) == pytest.approx(1e-6 * 2**-0.75, rel=1e-12)
    np.testing.assert_allclose(f_jax[:n], f_np[:n], rtol=1e-10)
    np.testing.assert_allclose(f_jax[n : n + 2], f_np[n : n + 2], rtol=1e-8)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_the_rhs_matches_jax_with_and_without_the_thermal_exp_tables():
    """Over a mantle above its liquidus at every node, where the single-phase expansivity enters,
    the JAX RHS equals the numpy RHS to 1e-10 with and without the thermal_exp tables: both
    paths take the expansivity from the identity rho cp dT/dP_S / T."""
    diffs = []
    for identity in (True, False):
        eos = entropy_eos_copy(identity_alpha=identity)
        solver = _build('core_module', eos, CORE_MODULE_PARAMS)
        n = solver._n_stag
        y = np.asarray(solver._S0, dtype=float)
        y[:n] = np.asarray(eos.liquidus_entropy(solver._P_stag_flat)) + 300.0
        y[n + 1] = (
            float(np.asarray(eos.temperature(solver._P_basic_flat[0], y[0])).flat[0]) + 50.0
        )
        assert np.all(np.asarray(eos.melt_fraction(solver._P_stag_flat, y[:n])) == 1.0)
        f_np = np.asarray(solver.dSdt(0.0, y)).ravel()
        f_jax = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), _build_jax_pieces(solver)))
        diffs.append(np.max(np.abs(f_jax - f_np) / np.maximum(np.abs(f_np), 1e-300)))
    assert max(diffs) < 1e-10


@pytest.mark.unit
@pytest.mark.physics_invariant
@needs_eos
def test_the_material_expansivity_is_volume_weighted_continuous_and_matches_jax():
    """At the CMB pressure the material expansivity is the volume-weighted mean
    ``sum_i x_i alpha_i / rho_i / sum_i x_i / rho_i`` of the coexisting phases, with the identity
    alpha per phase whether or not the thermal_exp tables are loaded; NumPy equals JAX to rounding
    in both cases; it and the heat capacity have no jump at the solidus or the liquidus."""
    tables, eos_jax = entropy_eos_copy(), entropy_eos_jax()
    identity = entropy_eos_copy(identity_alpha=True)
    P = float(_build_numpy_solver(tables)._P_basic_flat[0])
    s_sol, s_liq = float(tables.solidus_entropy(P)), float(tables.liquidus_entropy(P))

    def raw(name, phase, s):
        return float(tables._tables[f'{name}_{phase}']['interp']([[P, s]])[0])

    for eos in (tables, identity):
        for phi in (0.25, 0.5, 0.75):
            ends = {}
            for phase, s, x in (('solid', s_sol, 1.0 - phi), ('melt', s_liq, phi)):
                rho = raw('density', phase, s)
                cp, dtdp, t = (
                    raw(q, phase, s) for q in ('heat_capacity', 'dTdPs', 'temperature')
                )
                alpha = rho * cp * abs(dtdp) / t
                ends[phase] = (x / rho, alpha)
            want = sum(v * a for v, a in ends.values()) / sum(v for v, _ in ends.values())
            got = eos.material_expansivity(P, s_sol + phi * (s_liq - s_sol))
            assert float(got) == pytest.approx(want, rel=1e-12)
    S = np.linspace(s_sol - 400.0, s_liq + 400.0, 201)
    a_jax = np.asarray(jax.vmap(eos_jax.material_expansivity)(jnp.full_like(S, P), S))
    for eos in (tables, identity):
        np.testing.assert_allclose(
            eos.material_expansivity(np.full_like(S, P), S), a_jax, rtol=1e-13
        )
    for edge in (s_sol, s_liq):
        sides = np.array([edge - 1e-6, edge + 1e-6])
        for eos in (tables, eos_jax):
            for q in (
                eos.material_expansivity(np.full(2, P), sides),
                eos.heat_capacity(np.full(2, P), sides),
            ):
                assert float(q[1] / q[0]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
def test_the_boundary_layer_flux_steps_only_with_the_viscosity_at_the_phase_boundaries():
    """Where the layer's mean temperature crosses the solidus or the liquidus by 1e-7 K (5e-7
    J/kg/K in the mush; the tables' pure-phase T(S) is flat next to both edges), the NumPy and
    the JAX CMB fluxes step only with the layer viscosity: Ra_crit of Thiriet eq. 16 takes the
    interior viscosity of the solid bottom cell, which stays fixed, so q ~ eta^(-1/3)."""
    solver = _build_numpy_solver(entropy_eos_copy())
    eos, bl, n = solver.entropy_eos, solver._bl_phase, solver._n_stag
    P = float(solver._P_basic_flat[0])
    args, y = _build_jax_pieces(solver), np.asarray(solver._S0, dtype=float)
    y[0] = 1100.0  # a solid bottom cell, about 600 K below the solidus at the CMB
    t_m = eos.temperature_scalar(P, y[0])
    for s_edge in (float(eos.solidus_entropy(P)), float(eos.liquidus_entropy(P))):
        t_edge, flux, eta = eos.temperature_scalar(P, s_edge), [], []
        for t_mean in (t_edge - 1e-7, t_edge + 1e-7):
            y[n + 1] = 2.0 * t_mean - t_m
            f_np = solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])
            f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
            assert f_jax == pytest.approx(f_np, rel=1e-5)
            bl.set_entropy(np.array([eos.entropy_at_temperature(P, t_mean)]))
            bl.update()
            flux.append(np.array([f_np, f_jax]))
            eta.append(float(np.asarray(bl.viscosity()).flat[0]))
        np.testing.assert_allclose(
            flux[1] / flux[0] * (eta[1] / eta[0]) ** (1 / 3), 1.0, atol=1e-6
        )


@pytest.mark.smoke
@needs_eos
def test_an_unconverged_inversion_gives_nan_and_stops_the_layer_flux(monkeypatch):
    """Where Brent's method stops before it converges, the NumPy inverse returns NaN, not its last
    iterate, and the boundary-layer flux then stops at the entropy-domain check, as it does for a
    NaN bottom entropy."""
    from scipy.optimize import brentq

    import aragog.eos.entropy as entropy_module

    solver = _build_numpy_solver(entropy_eos_copy())
    eos, P = solver.entropy_eos, float(solver._P_basic_flat[0])
    t_m = eos.temperature_scalar(P, 1100.0)
    t_mean = t_m + 300.0
    assert np.isfinite(eos.entropy_at_temperature(P, t_mean))
    assert solver._core_module_cmb_flux(2.0 * t_mean - t_m, 1100.0, 1100.0) > 0.0
    monkeypatch.setattr(
        entropy_module, 'brentq', lambda *a, **k: brentq(*a, **(k | {'maxiter': 2}))
    )
    assert np.isnan(eos.entropy_at_temperature(P, t_mean))
    with pytest.raises(RuntimeError, match='EOS table domain'):
        solver._core_module_cmb_flux(2.0 * t_mean - t_m, 1100.0, 1100.0)


@pytest.mark.slow
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('state', ['nucleating', 'above_onset', 'boundary_layer', 'stratified'])
def test_jacobian_core_column_matches_central_differences(state):
    """``jacrev`` of the core_module RHS agrees with a central difference in T_core for the
    gradient-slot and T_core rows, on the driven (non-uniform) profile: inside the
    growth band, above the onset, with the core 300 K above a base at melt fraction 0.66 (the
    boundary-layer flux), and with a stable layer in the shell, where JAX matches NumPy, the
    CVODE factory matches both, and the top shell cell's column matches too."""
    params = dict(CORE_MODULE_PARAMS)
    if state.startswith('stratified'):
        params |= {'stratification': True, 'k_core': 130.0}
    solver = _build(
        'core_module', entropy_eos_copy(identity_alpha=True), params, s_init='driven'
    )
    budget, n = solver._core_module_budget, solver._n_stag
    y = np.asarray(solver._S0, dtype=float)
    if state == 'nucleating':
        scan = np.linspace(3200.0, 6000.0, 281)
        secular = float(budget.secular_capacity())
        latent = np.asarray(jax.vmap(budget.latent_capacity)(jnp.asarray(scan)))
        y[n + 1] = np.median(scan[latent > 0.01 * secular])
    elif state == 'above_onset':
        y[n + 1] = float(budget.t_onset) + 100.0
    elif state == 'boundary_layer':
        eos, p = solver.entropy_eos, float(solver._P_basic_flat[0])
        y[0] = float(
            eos.solidus_entropy(p) + 0.66 * (eos.liquidus_entropy(p) - eos.solidus_entropy(p))
        )
        y[n + 1] = eos.temperature_scalar(p, y[0]) + 300.0
    else:
        y[n + 1] += 50.0
        depth = budget.profiles.r_cmb - np.asarray(budget.shell.r_cells)
        y[n + 2 :] = np.asarray(budget.shell.adiabatic_profile(y[n + 1]))
        y[n + 2 :] += 30.0 * np.clip(1.0 - depth / 200e3, 0.0, None) ** 2
        # The mixed region carries its flux on a slightly superadiabatic gradient, where the
        # mixing flux is smooth; on the exact adiabat its curvature is unbounded.
        y[n + 2 :] -= 1e-9 * (np.asarray(budget.shell.r_cells) - budget.shell.r_base)
        assert (
            float(budget.shell.layer_base(y[n + 2 :], y[n + 1])) < budget.profiles.r_cmb - 1e5
        )
    args = _build_jax_pieces(solver)
    if state == 'boundary_layer':  # conduction across the half cell would give 0.01 W/m^2
        assert float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0]) > 1e4

    def rhs(v):
        return np.asarray(dSdt_core_module(0.0, jnp.asarray(v), args))

    f_jax, f_np = rhs(y), np.asarray(solver.dSdt(0.0, y), dtype=float)
    np.testing.assert_allclose(f_jax[:n], f_np[:n], rtol=1e-10)
    # The stratified core rate moves by 1.5e-6 under a 1e-14 change of the shell temperatures.
    np.testing.assert_allclose(
        f_jax[n : n + 2], f_np[n : n + 2], rtol=1e-6 if state == 'stratified' else 1e-8
    )
    # A shell rate is the small difference of two face flows of ~1e13 W.
    shell_scale = np.max(np.abs(f_np[n + 2 :]), initial=0.0)
    np.testing.assert_allclose(f_jax[n + 2 :], f_np[n + 2 :], rtol=0, atol=1e-6 * shell_scale)
    J = np.asarray(jax.jacrev(lambda v: dSdt_core_module(0.0, v, args))(jnp.asarray(y)))
    jacobians = [J]
    if state in ('stratified', 'boundary_layer'):  # the CVODE factory, in physical units
        from aragog.jax.nondim import NonDimScales
        from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

        scales = NonDimScales(state_scale=np.ones(y.size), t_ref=1.0)
        kw = dict(core_module_budget=budget, core_module_q_radio=args[7])
        rhs_fn, jac_fn, _ = build_jax_rhs_and_jacobian(
            *args[:5],
            scales,
            'core_module',
            core_module_ra_crit_cmb=None if np.isnan(float(args[8])) else float(args[8]),
            **kw,
        )
        out, J_cvode = np.empty(y.size), np.empty((y.size, y.size))
        assert rhs_fn(0.0, y, out) == 0 and jac_fn(0.0, y, out, J_cvode) == 0
        np.testing.assert_allclose(out[:n], f_jax[:n], rtol=1e-8)
        np.testing.assert_allclose(
            out[n : n + 2], f_jax[n : n + 2], rtol=1e-6 if state == 'stratified' else 1e-8
        )
        np.testing.assert_allclose(
            out[n + 2 :], f_jax[n + 2 :], rtol=0, atol=1e-6 * shell_scale
        )
        jacobians.append(J_cvode)

    # The mixing flux curves strongly in the mixed region: there a central difference needs a
    # 1e-5 K step and agrees to 0.2 %, and the gradient slot barely depends on T_core.
    h, rows, rel = (1e-5, (n + 1,), 5e-3) if state == 'stratified' else (0.1, (n, n + 1), 1e-6)
    if state == 'boundary_layer':  # the gradient-slot entry is 8e-9: a 0.1 K step is round-off
        h = 1.0  # noisy at 3.7e-5, a 1 K step agrees to 6e-7 in both rows
    up, down = y.copy(), y.copy()
    up[n + 1] += h
    down[n + 1] -= h
    fd = (rhs(up) - rhs(down)) / (2.0 * h)
    for row in rows:
        assert fd[row] != 0.0
        # over the boundary layer the difference of the small gradient-slot rate is 2e-6 noisy
        loose = state == 'boundary_layer' and row == n
        for jac in jacobians:
            assert jac[row, n + 1] == pytest.approx(fd[row], rel=1e-5 if loose else rel, abs=0)
    # S[0] sets the mantle side of the CMB flux: its column, in the S[0] and T_core rows. With a
    # layer the top shell cell sets the core side: its column, in the S[0] and gradient rows.
    col, rows, rel = (-1, (0, n), 1e-6) if state == 'stratified' else (0, (0, n + 1), 1e-5)
    h, up, down = 1e-3, y.copy(), y.copy()
    up[col] += h
    down[col] -= h
    fd = (rhs(up) - rhs(down)) / (2.0 * h)
    for row in rows:
        assert fd[row] != 0.0
        for jac in jacobians:
            assert jac[row, col] == pytest.approx(fd[row], rel=rel, abs=0)
