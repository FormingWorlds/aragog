"""Smoke coverage for the ``core_bc='core_module'`` solver coupling.

The staged core-evolution budget joins the entropy solver as two appended
ODE states, ``[S, dSdr_cmb, T_core]``. The checks here are the coupling
contract: the state vector grows by two, the CMB flux is the boundary-layer
law of T_core against the bottom cell, the reported core temperature is the
integrated boundary state rather than the basal node's EOS read-off, and the
heat the core loses is the heat booked into the mantle and the budget's own
content change.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
from contextlib import nullcontext

import numpy as np
import pytest

import aragog.solver.entropy_solver as es
from aragog.solver.cvode_jax import UnsupportedCoreBCError
from tests.conftest import entropy_eos_copy, mixing_length_profile_for, needs_eos

pytestmark = [pytest.mark.smoke, needs_eos]

CORE_MODULE_PARAMS = {
    'rho_cen': 12500.0,
    'length_scale': 7200e3,
    'alpha': 1.35e-5,
    'c_p': 840.0,
    'melting_curve': 'iron',
    'light_element_fraction': 0.1,
    'depression': 1.2,
    'ds_fusion': 170.0,
    'icn_width': 10.0,
    'q_radio': 0.0,
}

UNENRICHED_PARAMS = {
    k: v
    for k, v in CORE_MODULE_PARAMS.items()
    if k not in ('light_element_fraction', 'depression')
}


@pytest.fixture(scope='module')
def shared_eos():
    return entropy_eos_copy()


def _driven_s_profile(n_stag: int):
    """Convectively unstable S(r) on the staggered nodes: hot below, cold above.

    A uniform isentrope gives dS/dr = 0 everywhere, so every boundary
    flux is near zero and any two flux closures agree trivially. The
    solve-level guards in this file need the CMB to actually carry
    heat, which requires a finite negative entropy gradient.
    """
    return np.linspace(2950.0, 2600.0, n_stag)


def _build(
    core_bc: str,
    shared_eos,
    core_module_params=None,
    n_nodes: int = 10,
    end_time: float = 1.0,
    solver_method: str = 'radau',
    s_init=None,
    use_jax_jacobian: bool = False,
    core_offset: float | None = None,
    radionuclides=(),
    tidal_array=None,
    cvode_output_points: int | None = None,
    core_heat_capacity: float = 880.0,
    core_density: float = 10500.0,
    cells: tuple = (0.0, 0.0),
):
    from aragog.parser import (
        Parameters,
        _BoundaryConditionsParameters,
        _EnergyParameters,
        _InitialConditionParameters,
        _MeshParameters,
        _PhaseMixedParameters,
        _PhaseParameters,
        _SolverParameters,
    )
    from aragog.solver import EntropySolver

    bc = _BoundaryConditionsParameters(
        outer_boundary_condition=1,
        outer_boundary_value=1500.0,
        inner_boundary_condition=1,
        inner_boundary_value=0.0,
        emissivity=1.0,
        equilibrium_temperature=255.0,
        core_heat_capacity=core_heat_capacity,
        core_bc=core_bc,
        core_module_params=core_module_params,
    )
    en = _EnergyParameters(
        conduction=True,
        convection=True,
        gravitational_separation=False,
        mixing=False,
        radionuclides=bool(radionuclides),
        tidal=tidal_array is not None,
        solver_method=solver_method,
        use_jax_jacobian=use_jax_jacobian,
    )
    if tidal_array is not None:
        en.tidal_array = np.asarray(tidal_array, dtype=float)
    ic = _InitialConditionParameters(
        initial_condition=1, surface_temperature=3500.0, basal_temperature=3500.0
    )
    mesh = _MeshParameters(
        outer_radius=6.371e6,
        inner_radius=3.480e6,
        number_of_nodes=n_nodes,
        mixing_length_profile=mixing_length_profile_for(core_bc),
        core_density=core_density,
        eos_method=1,
        # the uniform mesh by default: the reference numbers of the tests
        cmb_cell_thickness=cells[0],
        surface_cell_thickness=cells[1],
    )
    pl = _PhaseParameters(
        density=4000.0,
        heat_capacity=1000.0,
        melt_fraction=1.0,
        thermal_conductivity=4.0,
        thermal_expansivity=3e-5,
        viscosity=10.0,
    )
    ps = _PhaseParameters(
        density=4200.0,
        heat_capacity=1000.0,
        melt_fraction=0.0,
        thermal_conductivity=4.0,
        thermal_expansivity=3e-5,
        viscosity=1e21,
    )
    pm = _PhaseMixedParameters(
        latent_heat_of_fusion=4.0e5,
        rheological_transition_melt_fraction=0.4,
        rheological_transition_width=0.15,
        solidus='solidus.dat',
        liquidus='liquidus.dat',
        phase='mixed',
        phase_transition_width=0.01,
        grain_size=1.0e-3,
    )
    sv = _SolverParameters(
        start_time=0.0,
        end_time=end_time,
        # CVODE at the Aragog default 1e-8; a looser rtol can lock it at the convective switch.
        atol=1.0e-8 if solver_method == 'cvode' else 1.0e-6,
        rtol=1.0e-8 if solver_method == 'cvode' else 1.0e-6,
        tsurf_poststep_change=30.0,
        **({} if cvode_output_points is None else {'cvode_output_points': cvode_output_points}),
    )
    params = Parameters(
        boundary_conditions=bc,
        energy=en,
        initial_condition=ic,
        mesh=mesh,
        phase_solid=ps,
        phase_liquid=pl,
        phase_mixed=pm,
        radionuclides=list(radionuclides),
        solver=sv,
    )
    solver = EntropySolver(params, entropy_eos=shared_eos)
    solver.initialize()
    if s_init is None:
        solver.set_initial_entropy(2700.0)
    elif isinstance(s_init, str) and s_init == 'driven':
        solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    else:
        solver.set_initial_entropy(s_init)
    if core_offset is not None:
        # Start the core core_offset above the bottom cell at the CMB pressure.
        S = np.array(solver._S0[: solver._n_stag])
        t_m = float(np.asarray(shared_eos.temperature(solver._P_basic_flat[:1], S[:1])).item())
        solver.set_initial_core_temperature(t_m + core_offset)
        solver.set_initial_entropy(S)
    return solver


def test_core_module_state_extension_and_integrated_t_core(shared_eos):
    """The core_module solve carries the two extra states, reports the
    integrated T_core (finite, near the EOS-derived start), keeps the
    boundary-gradient state finite, and the budget object was built with
    the mesh's own CMB radius."""
    solver = _build('core_module', shared_eos, CORE_MODULE_PARAMS, s_init='driven')
    assert solver._state_is_extended
    n_stag = solver._n_stag
    assert len(solver._S0) == n_stag + 2  # entropy block, dSdr_cmb, T_cmb
    assert solver._core_module_budget.profiles.r_cmb == pytest.approx(3.480e6)
    solver.solve()
    out = solver.get_state()
    y = solver._solution.y
    assert y.shape[0] == n_stag + 2
    dsdr_path = y[n_stag]
    t_core_path = y[n_stag + 1]
    assert np.all(np.isfinite(dsdr_path))
    assert np.all(np.isfinite(t_core_path))
    # Reported T_core is the ODE state's endpoint, not the basal node.
    assert out.T_core == pytest.approx(float(t_core_path[-1]), rel=1e-12)
    # Physical bounds: positive, and within a few hundred K of the start
    # over one year of integration.
    assert 0.0 < out.T_core
    assert abs(float(t_core_path[-1]) - float(t_core_path[0])) < 300.0
    # Sub-step smoothness: no single internal jump exceeds 50 K over this
    # short, transient-free integration.
    if t_core_path.size > 2:
        assert np.max(np.abs(np.diff(t_core_path))) < 50.0


@pytest.mark.parametrize(
    ('d_core', 'regime'),
    [(1000.0, 'boundary_layer'), (-1000.0, 'conduction')],
    ids=['hot_core_boundary_layer', 'cold_core_conduction'],
)
def test_core_module_cmb_flux_follows_the_core_mantle_contrast(shared_eos, d_core, regime):
    """The solve applies the boundary-layer CMB flux of T_core against the mantle.

    1. Wiring: the end-of-step CMB flux equals ``cmb_boundary_layer_flux`` rebuilt
       from the end state alone (T_core, the bottom entropy at the CMB pressure, the
       layer's properties at the mean temperature), so the RHS, the output and the law agree; the hot
       core is in the boundary-layer branch (above conduction across the half cell),
       the cold core on the conduction branch. The mantle-gradient flux fails both.
    2. Second law over the solve: a core 1000 K hotter than the mantle loses heat
       (positive flux and booked CMB energy), a core 1000 K colder gains it.

    The driven profile's base is mushy (phi 0.19); over the hot core the layer's mean
    temperature is past the rheological transition (phi 0.51), so the flux is about 7.8e4 W/m^2
    (eq. 16 gives Ra_crit 37 with the viscosity of the base, 2.3 times the flux of Ra_crit 450),
    while below the cold core it is conduction of about 0.03 W/m^2.
    """
    from aragog.core import cmb_boundary_layer_flux

    # Pure iron: the cold core grows a large inner core, past the outer-core mass bound an
    # alloy core has.
    params = dict(CORE_MODULE_PARAMS, light_element_fraction=0.0)
    solver = _build('core_module', shared_eos, params, end_time=5.0)
    S = _driven_s_profile(solver._n_stag)
    p_cmb = float(solver._P_basic_flat[0])
    t_m0 = float(np.asarray(shared_eos.temperature(np.array([p_cmb]), S[:1])).item())
    solver.set_initial_core_temperature(t_m0 + d_core)
    solver.set_initial_entropy(S)
    solver.solve()
    out = solver.get_state()
    y_end = solver._solution.y[:, -1]
    n_stag = solver._n_stag

    solver.dSdt(float(solver._solution.t[-1]), y_end)

    def first(values):
        return float(np.asarray(values).flat[0])

    # The layer's properties at the CMB pressure and the mean of the two temperatures.
    t_core = float(y_end[n_stag + 1])
    t_m = first(shared_eos.temperature(np.array([p_cmb]), y_end[:1]))
    s_bl = shared_eos.entropy_at_temperature(p_cmb, 0.5 * (t_core + t_m))
    assert first(shared_eos.temperature(p_cmb, s_bl)) == pytest.approx(
        0.5 * (t_core + t_m), rel=1e-12
    )
    bl = solver._bl_phase
    bl.set_entropy(np.array([s_bl]))
    bl.update()
    k = first(bl.thermal_conductivity())
    rho = first(bl.density())
    eta_layer = first(bl.viscosity())
    # Ra_i of eq. 16 takes the interior viscosity: the bottom cell's own state, at T_m.
    bl.set_entropy(np.asarray(y_end[:1]))
    bl.update()
    eta_interior = first(bl.viscosity())
    dr_half = 0.5 * float(solver._r_basic_flat[1] - solver._r_basic_flat[0])
    expected = float(
        cmb_boundary_layer_flux(
            t_core,
            t_m,
            conductivity=k,
            density=rho,
            heat_capacity=first(shared_eos.heat_capacity(p_cmb, s_bl)),
            expansivity=first(shared_eos.material_expansivity(p_cmb, s_bl)),
            viscosity=eta_layer,
            interior_viscosity=eta_interior,
            gravity=first(solver.state.phase_basic.gravitational_acceleration()),
            dr_half=dr_half,
            ra_crit=solver._core_module_ra_crit_cmb,
            shell_thickness=float(solver._r_basic_flat[-1] - solver._r_basic_flat[0]),
            shell_contrast=t_core
            - first(shared_eos.temperature(float(solver._P_stag_flat[-1]), y_end[n_stag - 1])),
        )
    )
    assert float(out.heat_flux[0]) == pytest.approx(expected, rel=1e-10)
    q_cond = k * (t_core - t_m) / dr_half
    phi = float(shared_eos.melt_fraction(np.array([p_cmb]), y_end[:1])[0])
    assert phi == pytest.approx(0.19, abs=0.01)  # the mushy base that sets both branches
    if regime == 'conduction':
        assert expected == pytest.approx(q_cond, rel=1e-12)
    else:
        assert expected > 2.0 * q_cond
    # Node 0 of the output is the bottom cell at the CMB pressure, carrying the applied flux
    # as conduction; the gradient slot does not enter it.
    assert float(out.T_basic[0]) == pytest.approx(t_m, rel=1e-10)
    assert float(out.jcond_b[0]) == pytest.approx(expected, rel=1e-10)
    assert [out.jconv_b[0], out.jgrav_b[0], out.jmix_b[0]] == [0.0, 0.0, 0.0]
    solver._solution.y[n_stag, -1] = 1.5 * y_end[n_stag] + 1e-4
    again = solver.get_state()
    for name in ('T_basic', 'phi_basic', 'cp_basic', 'rho_basic', 'porosity_b', 'dSdr_b'):
        assert float(getattr(again, name)[0]) == pytest.approx(
            float(getattr(out, name)[0]), rel=1e-12
        )
    assert np.sign(out.F_cmb) == np.sign(d_core)
    assert np.sign(out.step_dE_F_cmb_J) == np.sign(d_core)
    if regime == 'boundary_layer':
        assert 7.688e4 < out.F_cmb < 7.844e4  # 7.766e4 +- 1 %
        # the layer's mean temperature lies past the rheological transition, the base below it
        assert first(shared_eos.melt_fraction(p_cmb, s_bl)) == pytest.approx(0.51, abs=0.01)


def test_energy_balance_output_keeps_the_gradient_node_diagnostics(shared_eos):
    """Outside core_module the CMB node of the output is the state's own diagnostic: the
    temperature of the gradient-extrapolated basic node and the flux components the
    state computed."""
    solver = _build('energy_balance', shared_eos, s_init='driven')
    solver.solve()
    out = solver.get_state()
    p_cmb = float(solver._P_basic_flat[0])
    t_m = float(np.asarray(shared_eos.temperature(np.array([p_cmb]), out.S_final[:1])).item())
    state = solver.state
    assert float(out.T_basic[0]) == pytest.approx(float(state.T_basic_diag[0]), rel=1e-15)
    components = ('jcond_b', 'jconv_b', 'jgrav_b', 'jmix_b')
    for name, attr in zip(components, ('jcond', 'jconv', 'jgrav_heat', 'jmix_heat')):
        assert float(getattr(out, name)[0]) == pytest.approx(
            float(getattr(state, attr)[0]), rel=1e-15
        )
    assert abs(float(out.T_basic[0]) - t_m) > 1.0e-3
    assert out.step_dE_core_J == 0.0  # no core integral outside core_module and bower2018


@pytest.mark.physics_invariant
def test_core_module_core_cools_through_the_boundary_layer_and_closes_its_energy(shared_eos):
    """A core 300 K above a partly molten base (phi 0.67 to 0.65) loses heat through the
    boundary layer fast enough to cool by about 0.16 K in 4 yr (eq. 16 gives Ra_crit 2.8e5 at
    this low viscosity). The heat it loses is the heat booked into the mantle (q_radio = 0), and
    it equals the budget's content change between the start and end core temperatures (secular
    only, the core stays above nucleation)."""
    solver = _build('core_module', shared_eos, CORE_MODULE_PARAMS, end_time=4.0)
    S = np.linspace(7000.0, 6700.0, solver._n_stag)
    p_cmb = float(solver._P_basic_flat[0])
    t_m0 = float(np.asarray(shared_eos.temperature(np.array([p_cmb]), S[:1])).item())
    solver.set_initial_core_temperature(t_m0 + 300.0)
    solver.set_initial_entropy(S)
    solver.solve()
    out = solver.get_state()
    t_core = solver._solution.y[solver._n_stag + 1]
    budget = solver._core_module_budget
    content = budget.heat_content(float(t_core[-1])) - budget.heat_content(float(t_core[0]))
    t_m = float(np.asarray(shared_eos.temperature(np.array([p_cmb]), out.S_final[:1])).item())
    phi = [
        float(shared_eos.melt_fraction(np.array([p_cmb]), x[:1])[0]) for x in (S, out.S_final)
    ]
    # The numbers core_bc.md quotes for this case, which hold on a base at these melt fractions.
    assert phi == pytest.approx([0.67, 0.65], abs=0.01)
    assert 0.03888 < float(t_core[0] - t_core[-1]) / 4.0 < 0.03966  # 0.03927 K/yr +- 1 %
    assert 1.4908e4 < out.F_cmb < 1.5210e4  # 1.5059e4 W/m^2 +- 1 %
    assert 320.0 < float(t_core[-1]) - t_m < 340.0
    assert out.step_dE_core_J == pytest.approx(-out.step_dE_F_cmb_J, rel=1e-6)
    assert out.step_dE_core_J == pytest.approx(content, rel=1e-6)


@pytest.mark.physics_invariant
def test_core_module_cvode_solve_crosses_the_inner_core_onset(shared_eos):
    """A core 2 K above the inner-core onset over a partly molten base cools through it in 16 yr
    under CVODE, to 0.53 K below it (a quadratic curve at 1.5 times Nimmo's t_m0 puts the onset
    above the base). The core heat change across the square-root cusp equals the heat_content
    difference and, at rtol 1e-10, the CMB heat to 1e-6 (measured 4.3e-7; 1.0e-6 at rtol 1e-8,
    4.1e-7 at 1e-12)."""
    params = dict(UNENRICHED_PARAMS)
    params.update(melting_curve='quadratic', t_m0=4015.5, t_m1=2.95e-12, t_m2=8.37e-25)
    solver = _build('core_module', shared_eos, params, end_time=16.0, solver_method='cvode')
    solver.parameters.solver.rtol = 1e-10
    budget = solver._core_module_budget
    S = np.linspace(7000.0, 6700.0, solver._n_stag)
    p_cmb = float(solver._P_basic_flat[0])
    t_m = float(np.asarray(shared_eos.temperature(np.array([p_cmb]), S[:1])).item())
    t_onset = float(budget.t_onset)
    assert t_onset > t_m + 500.0
    solver.set_initial_core_temperature(t_onset + 2.0)
    solver.set_initial_entropy(S)
    solver.solve()
    out = solver.get_state()
    t0, t1 = (float(x) for x in solver._solution.y[solver._n_stag + 1, [0, -1]])
    assert t0 > t_onset > t1
    assert float(budget.r_icb(t1)) > 0.0
    content = float(budget.heat_content(t1) - budget.heat_content(t0))
    assert out.step_dE_core_J == pytest.approx(content, rel=1e-9)
    assert out.step_dE_core_J == pytest.approx(-out.step_dE_F_cmb_J, rel=1e-6)


STRATIFIED_PARAMS = {**CORE_MODULE_PARAMS, 'stratification': True, 'k_core': 130.0}
needs_cvode = pytest.mark.skipif(
    importlib.util.find_spec('sundials4py') is None, reason='needs CVODE'
)


@needs_cvode
@pytest.mark.physics_invariant
def test_a_cvode_call_through_onset_and_freeze_out_closes_its_heat(shared_eos):
    """A core 0.5 K above the onset over a liquid base cools through the inner-core band and
    past freeze-out in one 2500 yr CVODE call, to 246 K below it: a linear curve puts freeze-out
    172 K below the onset with bottom-up growth in between, and a small entropy of fusion keeps
    the latent heat to a few K of cooling. The core heat equals the heat_content difference
    and, at rtol 1e-10, the CMB heat to 1e-6 (2.9e-8)."""
    params = dict(UNENRICHED_PARAMS)
    params |= dict(melting_curve='quadratic', t_m0=1.0, t_m1=2.55e-12, t_m2=0.0, ds_fusion=0.17)
    probe = _build('core_module', shared_eos, params)
    p_cmb = float(probe._P_basic_flat[0])
    S = np.full(probe._n_stag, float(shared_eos.liquidus_entropy(np.array([p_cmb]))[0]) + 300.0)
    t_m = float(np.asarray(shared_eos.temperature(np.array([p_cmb]), S[:1])).item())
    params['t_m0'] = (t_m + 300.0) / probe._core_module_budget.t_onset
    solver = _build('core_module', shared_eos, params, end_time=2500.0, solver_method='cvode')
    solver.parameters.solver.rtol = 1e-10
    budget = solver._core_module_budget
    solver.set_initial_core_temperature(budget.t_onset + 0.5)
    solver.set_initial_entropy(S)
    solver.solve()
    out = solver.get_state()
    t0, t1 = (float(x) for x in solver._solution.y[solver._n_stag + 1, [0, -1]])
    assert t0 > budget.t_onset > budget.t_freeze > t1
    content = float(budget.heat_content(t1) - budget.heat_content(t0))
    assert out.step_dE_core_J == pytest.approx(content, rel=1e-9)
    assert out.step_dE_core_J == pytest.approx(-out.step_dE_F_cmb_J, rel=1e-6)


def _zero_flux_start(shared_eos, start, end, state=None, atol_sf=1.0, rtol_sf=1.0):
    """A call of a core that starts at the temperature of a molten mantle base (zero CMB flux
    at the start, as in a coupled run), from ``state`` (T_core, S) or the start state."""
    solver = _build('core_module', shared_eos, CORE_MODULE_PARAMS, solver_method='cvode')
    n, p_cmb = solver._n_stag, solver._P_basic_flat[:1]
    if state is None:
        s0 = np.full(n, float(shared_eos.liquidus_entropy(p_cmb)[0]) + 300.0)
        state = (float(shared_eos.temperature(p_cmb, s0[:1])[0]), s0)
    solver.parameters.solver.start_time, solver.parameters.solver.end_time = start, end
    solver.set_initial_core_temperature(state[0])
    solver.set_initial_entropy(state[1])
    solver._atol_sf = atol_sf
    solver.parameters.solver.rtol *= rtol_sf
    solver.solve()
    y = np.asarray(solver._solution.y)
    return solver.get_state(), (float(y[n + 1, -1]), y[:n, -1])


@needs_cvode
@pytest.mark.physics_invariant
def test_the_core_ledger_residual_converges_with_the_tolerance(shared_eos):
    """The per-call core ledger of a zero-flux start. The first call starts on the slope change
    of the CMB law at T_core = T_m and closes to 5.2e-4 of its CMB heat at the default
    tolerances, within twice its tolerance scale (8.2e-3). With atol and rtol 1000 times tighter
    each of the first 3 calls closes to 1e-5, its residual falls at least 20 times (measured 121,
    155, 89) and step_core_tol_J falls with it and bounds it. From the fourth call on each call
    closes to 2e-6 at the default tolerances and its residual falls at least 20 times at 1000
    times tighter tolerances (calls 4 and 5: 7.6e-7 and 1.4e-6, falling 99 and 133 times)."""
    residuals, scales = {}, {}
    for sf in (1.0, 1.0e-3):
        state, residuals[sf], scales[sf] = None, [], []
        for start, end in itertools.pairwise((0.0, 1.0, 2.0, 12.0, 22.0, 122.0)):
            out, state = _zero_flux_start(shared_eos, start, end, state, atol_sf=sf, rtol_sf=sf)
            cmb = out.step_dE_F_cmb_J
            scales[sf].append(out.step_core_tol_J / cmb)
            residuals[sf].append((out.step_dE_core_J + cmb) / cmb)
    for loose, tight in zip(residuals[1.0][3:], residuals[1.0e-3][3:]):
        assert abs(loose) < 2e-6 and abs(loose) > 20.0 * abs(tight), residuals
    for values in zip(*[v[:3] for v in (*residuals.values(), *scales.values())]):
        _assert_converges(*values)


def _assert_converges(loose, tight, s_loose, s_tight):
    """A residual that falls at least 20 times to below 1e-5 at 1000 times tighter tolerances,
    and a tolerance scale that falls with it and bounds it."""
    assert abs(tight) < 1e-5 and abs(loose) > 20.0 * abs(tight), (loose, tight)
    assert s_loose > 20.0 * s_tight > 0.0, (s_loose, s_tight)
    for res, scale in ((loose, s_loose), (tight, s_tight)):
        assert abs(res) < 2.0 * scale < 2.0e3 * abs(res), (res, scale)


@needs_cvode
@pytest.mark.physics_invariant
@pytest.mark.parametrize('stratified', [False, True])
def test_a_call_across_the_onset_converges_with_the_tolerance(shared_eos, stratified):
    """Start the core 0.05 K above onset and integrate for 3 yr to about 0.039 K below it.

    The uniform mantle entropy exceeds the liquidus value at the CMB by 300 J/kg/K.
    Onset is 300 K above the initial mantle base temperature. Fusion entropy is 170 J/kg/K.
    With NumPy and CVODE finite differences, the signed residuals at the default and
    1000 times smaller tolerances are -1.32e-5 and -1.36e-7 without a layer (macOS)
    and -4.84e-6 and -4.81e-8 with a stratified layer (Linux).
    """
    params = UNENRICHED_PARAMS | dict(
        melting_curve='quadratic', t_m0=1.0, t_m1=2.55e-12, t_m2=0.0
    )
    if stratified:
        params |= dict(stratification=True, k_core=130.0, layer_base_fraction=0.7)
    probe = _build('core_module', shared_eos, params)
    p_cmb = probe._P_basic_flat[:1]
    S = np.full(probe._n_stag, float(shared_eos.liquidus_entropy(p_cmb)[0]) + 300.0)
    t_m = float(shared_eos.temperature(p_cmb, S[:1])[0])
    params['t_m0'] = (t_m + 300.0) / probe._core_module_budget.t_onset
    values = [[], []]
    for sf in (1.0, 1.0e-3):
        solver = _build('core_module', shared_eos, params, end_time=3.0, solver_method='cvode')
        budget = solver._core_module_budget
        solver.set_initial_core_temperature(budget.t_onset + 0.05)
        solver.set_initial_entropy(S)
        solver._atol_sf = sf
        solver.parameters.solver.rtol *= sf
        solver.solve()
        out = solver.get_state()
        assert float(solver._solution.y[solver._n_stag + 1, -1]) < budget.t_onset
        cmb = out.step_dE_F_cmb_J
        values[0].append((out.step_dE_core_J + cmb) / cmb)
        values[1].append(out.step_core_tol_J / cmb)
    _assert_converges(*values[0], *values[1])


@needs_cvode
@pytest.mark.parametrize(
    'params, callbacks, n_warned',
    [
        (CORE_MODULE_PARAMS, None, 0),
        (STRATIFIED_PARAMS, (np.sin, np.cos), 0),
        (STRATIFIED_PARAMS, (None, np.cos), 0),
        (STRATIFIED_PARAMS, (np.sin, None), 1),
        (STRATIFIED_PARAMS, UnsupportedCoreBCError(), 1),
        (STRATIFIED_PARAMS, None, 1),
    ],
    ids=['no layer', 'both', 'Jacobian only', 'rates only', 'failed factory', 'JAX off'],
)
@pytest.mark.parametrize('cap', ['fixed', 'rate'])
def test_a_finite_difference_jacobian_of_a_stratified_core_warns_once(
    shared_eos, caplog, monkeypatch, params, callbacks, n_warned, cap
):
    """The first integration of a stratified core with a finite-difference Jacobian reports the
    possible wrong end state; one with another start time and tolerance does not repeat it. A call
    of zero length reports nothing."""
    solver = _build(
        'core_module',
        shared_eos,
        params,
        solver_method='cvode',
        use_jax_jacobian=callbacks is not None,
    )
    solver.parameters.energy.phase_boundary_cap = cap

    def factory(scales, core_bc):
        if isinstance(callbacks, Exception):
            raise callbacks
        return callbacks

    solver.set_jax_cvode_factory(factory)
    analytic = isinstance(callbacks, tuple) and callbacks[1] is not None

    class Stop(Exception):
        """End the call where CVODE starts."""

    def stop(rhs, **options):
        assert ('jacfn' in options) is analytic
        raise Stop

    monkeypatch.setattr(es, '_cvode', stop)
    run, counts = solver.parameters.solver, []
    with caplog.at_level('WARNING', logger='fwl.aragog.solver.entropy_solver'):
        for run.start_time, run.end_time, run.rtol in (
            (0, 0, 1e-8),
            (0, 1, 1e-8),
            (0.5, 1, 1e-9),
        ):
            with pytest.raises(Stop) if run.end_time > run.start_time else nullcontext():
                solver.solve()
            hits = [
                r for r in caplog.records if 'wrong without an error flag' in r.getMessage()
            ]
            counts.append(len(hits))
    assert counts == [0, n_warned, n_warned]
    assert all(r.levelname == 'WARNING' for r in hits)


@needs_cvode
@pytest.mark.parametrize(
    'above_solidus, cap, atol_factor, atol_shell, coefficient',
    [
        (300.0, 'fixed', 1.0, 1e-8, 1e-3),
        (-50.0, 'fixed', 1.0, 1e-7, 1e-4),
        (-50.0, 'rate', 1.0, 1e-8, 1e-3),
        (300.0, 'fixed', 10.0, 1e-7, 1e-4),
        (300.0, 'fixed', 1e-3, 1e-11, 1e-2),
    ],
    ids=['melt', 'solid', 'solid with the rate cap', 'loose retry', 'tight'],
)
def test_the_newton_coefficient_of_a_stratified_core_follows_the_tolerance_of_cvode(
    shared_eos, monkeypatch, above_solidus, cap, atol_factor, atol_shell, coefficient
):
    """With an analytic Jacobian the coefficient times the absolute tolerance that CVODE gets for
    the shell cells, in K, is 1e-11 K, and the coefficient is at most 1e-2. A mantle without melt
    has a 10 times larger tolerance, and the rate cap takes this factor back below the solidus."""
    solver = _build(
        'core_module',
        shared_eos,
        STRATIFIED_PARAMS,
        solver_method='cvode',
        use_jax_jacobian=True,
    )
    solver.parameters.energy.phase_boundary_cap = cap
    solver.set_jax_cvode_factory(lambda scales, core_bc: (np.sin, np.cos))
    solidus = np.asarray(shared_eos.solidus_entropy(solver._P_stag_flat)).ravel()
    solver.set_initial_entropy(solidus + above_solidus)
    solver._atol_sf = atol_factor

    class Stop(Exception):
        """End the call where CVODE starts."""

    seen = {}

    def stop(rhs, **options):
        seen.update(options)
        raise Stop

    monkeypatch.setattr(es, '_cvode', stop)
    with pytest.raises(Stop):
        solver.solve()
    first = (
        solver._n_stag + 2
    )  # behind the entropies, the CMB gradient and the core temperature
    n_shell = solver._core_module_budget.shell.n_cells
    assert len(seen['atol']) == first + n_shell
    shell_atol = seen['atol'][first:] * 4034.0  # K per unit of the state (Bower et al. 2018)
    np.testing.assert_allclose(shell_atol, atol_shell, rtol=1e-12)
    assert seen['nonlin_conv_coef'] == pytest.approx(coefficient, rel=1e-12)


@needs_cvode
def test_an_atol_below_the_floor_is_reported_once(shared_eos, caplog):
    """The solve keeps the absolute tolerance at 1e-8 at least and says so once."""
    for atol, n_warned in ((1.0e-8, 0), (1.0e-11, 1)):
        caplog.clear()
        solver = _build('core_module', shared_eos, CORE_MODULE_PARAMS)
        solver.parameters.solver.atol = atol
        with caplog.at_level('WARNING', logger='fwl.aragog.solver.entropy_solver'):
            solver.solve()
            solver.solve()
        hits = [r for r in caplog.records if 'below the floor 1e-8' in r.getMessage()]
        assert len(hits) == n_warned
        assert solver._call_tol[0] == pytest.approx(1.0e-8, rel=1e-12)


@needs_cvode
@pytest.mark.physics_invariant
def test_chained_cvode_calls_close_the_core_ledger(shared_eos):
    """A core 300 K above a liquid base, hot-started through calls ending at 1, 2, 12, 22 and
    122 yr as a coupled run makes them, closes its heat against the CMB heat within twice the
    call's tolerance scale step_core_tol_J in each call and cumulatively (measured: per call
    1.2e-6 to 1.9e-6 of the CMB heat against scales of 1.9e-6 to 4.5e-5; at 1000 times tighter
    tolerances the residuals fall 93 to 350 times, so they are integration error)."""
    solver = _build('core_module', shared_eos, CORE_MODULE_PARAMS, solver_method='cvode')
    n, p_cmb = solver._n_stag, solver._P_basic_flat[:1]
    S = np.full(n, float(shared_eos.liquidus_entropy(p_cmb)[0]) + 300.0)
    solver.set_initial_core_temperature(float(shared_eos.temperature(p_cmb, S[:1])[0]) + 300.0)
    solver.set_initial_entropy(S)
    residual, cmb_heat, tol = 0.0, 0.0, 0.0
    for start, end in itertools.pairwise((0.0, 1.0, 2.0, 12.0, 22.0, 122.0)):
        solver.parameters.solver.start_time, solver.parameters.solver.end_time = start, end
        if start > 0.0:
            solver.set_initial_core_temperature(None)
            solver.set_initial_entropy(np.asarray(solver._solution.y)[:n, -1])
        solver.solve()
        out = solver.get_state()
        assert out.step_dE_F_cmb_J > 0.0
        residual += out.step_dE_core_J + out.step_dE_F_cmb_J
        cmb_heat += out.step_dE_F_cmb_J
        tol += out.step_core_tol_J
        assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 2.0 * out.step_core_tol_J
    assert abs(residual) < 2.0 * tol < 1e-4 * cmb_heat


def test_a_core_that_freezes_from_the_top_is_refused(shared_eos, monkeypatch):
    """A melting curve that the adiabat meets first at the CMB freezes the core from the top;
    the solve refuses it, since the budget books no latent or gravitational heat there. A
    failed call is not checked: it stops early and books no energy."""
    params = dict(UNENRICHED_PARAMS)
    params |= {'melting_curve': 'quadratic', 't_m0': 5200.0, 't_m1': -1.2e-12, 't_m2': 0.0}
    solver = _build('core_module', shared_eos, params)
    budget = solver._core_module_budget
    assert budget.t_freeze > budget.t_onset
    solver.set_initial_core_temperature(budget.t_freeze - 200.0)
    solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    with pytest.raises(ValueError, match='crystallizes top_down'):
        solver.solve()
    monkeypatch.setattr(es, '_status_failed', lambda status: True)
    solver.solve()
    assert solver.stop_early and math.isnan(solver._solution.energy_integrals['core'])
    assert all(math.isnan(value) for value in solver._solution.energy_integrals.values())


@needs_cvode
@pytest.mark.usefixtures('keep_energy_trace')
def test_the_regime_guard_sees_every_accepted_step(shared_eos, monkeypatch):
    """The regime guard receives T_core at every accepted CVODE step of the call, not only at
    the output points, so a refused regime entered between two outputs is caught."""
    import aragog.core.regime as regime

    seen = []
    guard = regime.refuse_unmodelled_regime
    monkeypatch.setattr(
        regime, 'refuse_unmodelled_regime', lambda b, t: seen.append(np.array(t)) or guard(b, t)
    )
    solver = _build(
        'core_module',
        shared_eos,
        CORE_MODULE_PARAMS,
        solver_method='cvode',
        s_init='driven',
        core_offset=50.0,
    )
    solver.parameters.solver.cvode_output_points = 2
    solver.solve()
    sol, n = solver._solution, solver._n_stag
    trace = sol.energy_trace[1][n + 1]
    assert len(seen) == 1 and trace.size > sol.t.size
    np.testing.assert_array_equal(seen[0], trace)


def test_a_stratified_core_refuses_radau(shared_eos):
    solver = _build('core_module', shared_eos, STRATIFIED_PARAMS, end_time=1.0)
    solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    with pytest.raises(ValueError, match="'cvode' or 'bdf'"):
        solver.solve()


def test_only_a_stratified_core_warns_that_the_layer_is_experimental(shared_eos, caplog):
    def records(params):
        caplog.clear()
        with caplog.at_level('WARNING', logger='fwl.aragog'):
            _build('core_module', shared_eos, params).reset()
        return [r for r in caplog.records if 'stratification is experimental' in r.message]

    assert [r.levelname for r in records(STRATIFIED_PARAMS)] == ['WARNING']
    assert records(CORE_MODULE_PARAMS) == []


@pytest.mark.parametrize(
    ('core_bc', 'params', 'expected'),
    [('core_module', CORE_MODULE_PARAMS, ['INFO'])]
    + [(m, None, []) for m in ('energy_balance', 'quasi_steady', 'gradient', 'bower2018')],
)
def test_only_core_module_logs_once_that_it_does_not_use_the_core_fields(
    shared_eos, caplog, core_bc, params, expected
):
    """With core_bc = 'core_module' a solver logs one INFO record over its build and 2
    resets, naming the configured core_heat_capacity and core_density (values off the
    defaults) each next to its own field; a second solver logs its own. The other
    modes use both fields and log nothing."""
    caplog.set_level('INFO', logger='fwl.aragog')
    for cp, rho in ((731.5, 11234.5), (802.25, 9876.5)):
        solver = _build(core_bc, shared_eos, params, core_heat_capacity=cp, core_density=rho)
        solver.reset()
        solver.reset()
        found = [r for r in caplog.records if 'core_heat_capacity' in r.getMessage()]
        caplog.clear()
        assert [r.levelname for r in found] == expected
        for r in found:
            assert (
                f"core_bc = 'core_module' does not use core_heat_capacity = {cp} "
                in r.getMessage()
            )
            assert f'core_density = {rho} kg/m^3' in r.getMessage()


@needs_cvode
@pytest.mark.physics_invariant
def test_a_hot_core_call_closes_its_heat_to_1e_minus_6(shared_eos):
    """A core 300 K above the mantle side of the CMB cools by about 1e-5 K in a 10-yr call on 80
    nodes, into a mushy base whose layer stays below the rheological transition; with its
    temperature integrated as its change in the call, the core heat matches the CMB heat to 1e-6
    of it (1.3e-8)."""
    solver = _build(
        'core_module',
        shared_eos,
        CORE_MODULE_PARAMS,
        n_nodes=80,
        end_time=10.0,
        solver_method='cvode',
        s_init='driven',
        core_offset=300.0,
    )
    solver.solve()
    out = solver.get_state()
    t_core = np.asarray(solver._solution.y)[solver._n_stag + 1]
    assert out.step_dE_F_cmb_J > 0.0 and t_core[-1] < t_core[0]  # the core loses heat
    assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 1e-6 * out.step_dE_F_cmb_J


@needs_cvode
@pytest.mark.physics_invariant
def test_a_stratified_default_start_keeps_the_core_and_closes_its_heat():
    """The default start puts the core at the mantle side of the CMB and the top shell cell on
    its adiabat, 0.8 K above (a small flux): the convecting core and the top of the shell stay
    put over 5 yr, the core heat matches the CMB heat to the integration error, and the shell
    holds no layer at its base."""
    solver = _build(
        'core_module',
        entropy_eos_copy(),
        STRATIFIED_PARAMS,
        end_time=5.0,
        solver_method='cvode',
    )
    solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    solver.solve()
    out, n = solver.get_state(), solver._n_stag
    t0, t1 = (float(x) for x in solver._solution.y[n + 1, [0, -1]])
    assert abs(t1 - t0) < 1e-3
    assert out.core_T_shell.shape == (solver._core_module_budget.shell.n_cells,)
    assert (
        abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 1e-2 * abs(out.step_dE_F_cmb_J) + 1e16
    )


@needs_cvode
@pytest.mark.physics_invariant
def test_a_stratified_call_books_the_core_heat_from_the_temperature_changes():
    """At tolerances 1e-5 of the default the 5 yr stratified call closes its core ledger to 1e-8
    of its CMB heat (9.35e17 J, measured 3.0e-10; 2.0e-8 at 1e-3, so the closure is integration
    error): the core and shell heat changes are booked from the integrated temperature changes,
    not from absolute temperatures, and the same booking from the stored states misses by
    1.7e-5. The case needs the uniform mesh; the next test covers a 3000 m CMB cell."""
    solver = _build(
        'core_module',
        entropy_eos_copy(),
        STRATIFIED_PARAMS,
        end_time=5.0,
        solver_method='cvode',
    )
    solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    solver._atol_sf = 1e-5
    solver.parameters.solver.rtol *= 1e-5
    solver.solve()
    out = solver.get_state()
    assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 1e-8 * abs(out.step_dE_F_cmb_J)
    sol = solver._solution
    sol.energy_trace = (sol.t[[0, -1]], np.asarray(sol.y)[:, [0, -1]])
    sol.pop('energy_change')  # booked from the stored (absolute) temperatures instead
    old = solver._compute_step_energy_integrals()['core']
    assert abs(old + out.step_dE_F_cmb_J) > 1e-8 * abs(out.step_dE_F_cmb_J)


@needs_cvode
@pytest.mark.physics_invariant
def test_a_stratified_call_on_a_3000_m_cmb_cell_closes_its_core_ledger():
    """On a 3000 m CMB cell at tolerances 1e-3 of the default, the 5 yr stratified call closes its
    core ledger to 5e-7 of its CMB heat (4.5e20 J). The closure is the integration error of the
    call: 1.33e-7 to 1.35e-7 over 3 round-off starts, 1.74e-7 with 10000 output points, and it
    falls as the tolerance tightens (8.9e-9 at 1e-5)."""
    solver = _build(
        'core_module',
        entropy_eos_copy(),
        STRATIFIED_PARAMS,
        end_time=5.0,
        solver_method='cvode',
        cells=(3000.0, 'uniform'),
    )
    solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    solver._atol_sf = 1e-3
    solver.parameters.solver.rtol *= 1e-3
    solver.solve()
    out = solver.get_state()
    r = np.asarray(solver._r_basic_flat)
    assert r[1] - r[0] == pytest.approx(3000.0, abs=1e-3)
    assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 5e-7 * abs(out.step_dE_F_cmb_J)


@needs_cvode
@pytest.mark.physics_invariant
def test_a_low_flux_call_books_the_core_heat_below_its_float_spacing():
    """A 5 yr call of an unstratified core 0.1 K above the bottom cell moves T_core by only
    3.2e-11 K and books 5.9e16 J of CMB heat, about 53 float spacings of the absolute core heat
    (8.95e30 J); at tolerances 1e-3 of the default its ledger closes to 1e-6 of that heat
    (measured 5.0e-7), which the difference heat_content(T1) - heat_content(T0) misses (by
    9.8e-3). The start lies off the slope change of the CMB law at T_core = T_m (see the next
    test)."""
    solver = _build(
        'core_module',
        entropy_eos_copy(),
        CORE_MODULE_PARAMS,
        end_time=5.0,
        solver_method='cvode',
    )
    S = _driven_s_profile(solver._n_stag)
    p_cmb = float(solver._P_basic_flat[0])
    t_m = float(np.asarray(solver.entropy_eos.temperature(np.array([p_cmb]), S[:1])).item())
    solver.set_initial_core_temperature(t_m + 0.1)
    solver.set_initial_entropy(S)
    solver._atol_sf = 1e-3
    solver.parameters.solver.rtol *= 1e-3
    solver.solve()
    out = solver.get_state()
    assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 1e-6 * abs(out.step_dE_F_cmb_J)
    t0, t1 = (float(x) for x in solver._solution.y[solver._n_stag + 1, [0, -1]])
    budget = solver._core_module_budget
    old = float(budget.heat_content(t1) - budget.heat_content(t0))
    assert abs(old + out.step_dE_F_cmb_J) > 1e-6 * abs(out.step_dE_F_cmb_J)


@needs_cvode
@pytest.mark.physics_invariant
def test_a_call_from_the_cmb_slope_change_closes_with_the_tolerance():
    """The CMB law conducts across the half cell for T_core <= T_m (slope k / dr_half) and takes
    the boundary-layer flux above it (slope 0 at T_core = T_m), so a call that starts at
    T_core = T_m starts on a slope change of its right-hand side. Its ledger error is set by the
    solver tolerance: at tolerances 1e-3 of the default it closes to 2.84e-4, at 1e-5 to 2.0e-5
    (measured), falling more than 10 times."""
    closure = {}
    for factor in (1e-3, 1e-5):
        solver = _build(
            'core_module',
            entropy_eos_copy(),
            CORE_MODULE_PARAMS,
            end_time=5.0,
            solver_method='cvode',
        )
        solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
        solver._atol_sf = factor
        solver.parameters.solver.rtol *= factor
        solver.solve()
        out = solver.get_state()
        closure[factor] = (out.step_dE_core_J + out.step_dE_F_cmb_J) / abs(out.step_dE_F_cmb_J)
    assert abs(closure[1e-3]) < 4e-4 and abs(closure[1e-5]) < 3e-5, closure
    assert abs(closure[1e-3]) > 10.0 * abs(closure[1e-5]), closure


@needs_cvode
@pytest.mark.physics_invariant
def test_a_core_heated_from_above_warms_its_top_and_closes_its_heat():
    """A core 300 K below the mantle gains heat through the CMB: the top shell cell warms toward
    the mantle while the convecting core below barely changes, and the heat the core gains is
    the heat booked out of the mantle to 1e-7 (measured 2.0e-8). On the uniform mesh of the
    builder: on a 3000 m CMB cell the call at the default tolerance closes only to 6.1e-7, its
    integration error, in 10 min, so the variant below runs that mesh at tolerances 1e-3."""
    solver = _build(
        'core_module',
        entropy_eos_copy(),
        STRATIFIED_PARAMS,
        end_time=5.0,
        solver_method='cvode',
    )
    S = _driven_s_profile(solver._n_stag)
    p_cmb = solver._P_basic_flat[:1]
    t_m = float(np.asarray(solver.entropy_eos.temperature(p_cmb, S[:1])).item())
    assert t_m - 300.0 > solver._core_module_budget.t_onset  # no inner core at the start
    solver.set_initial_core_temperature(t_m - 300.0)
    solver.set_initial_entropy(S)
    solver.solve()
    out, n = solver.get_state(), solver._n_stag
    y = np.asarray(solver._solution.y)
    assert out.step_dE_F_cmb_J < 0.0
    assert y[-1, -1] - y[-1, 0] > 10.0 * abs(y[n + 1, -1] - y[n + 1, 0])
    assert out.core_T_top == y[-1, -1]
    assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 1e-7 * abs(out.step_dE_F_cmb_J)


@needs_cvode
@pytest.mark.physics_invariant
def test_a_core_heated_from_above_on_a_3000_m_cmb_cell_closes_its_heat():
    """The core 300 K below the mantle on a 3000 m CMB cell, at tolerances 1e-3 of the default:
    the heat the core gains is the heat booked out of the mantle to 1e-8 (measured 3.2e-9; 1.6e-8
    at 1e-2 and 6.1e-7 at the default tolerance, the integration error of the call)."""
    solver = _build(
        'core_module',
        entropy_eos_copy(),
        STRATIFIED_PARAMS,
        end_time=5.0,
        solver_method='cvode',
        cells=(3000.0, 'uniform'),
    )
    S = _driven_s_profile(solver._n_stag)
    p_cmb = solver._P_basic_flat[:1]
    t_m = float(np.asarray(solver.entropy_eos.temperature(p_cmb, S[:1])).item())
    solver.set_initial_core_temperature(t_m - 300.0)
    solver.set_initial_entropy(S)
    solver._atol_sf = 1e-3
    solver.parameters.solver.rtol *= 1e-3
    solver.solve()
    out = solver.get_state()
    r = np.asarray(solver._r_basic_flat)
    assert r[1] - r[0] == pytest.approx(3000.0, abs=1e-3)
    assert out.step_dE_F_cmb_J < 0.0
    assert abs(out.step_dE_core_J + out.step_dE_F_cmb_J) < 1e-8 * abs(out.step_dE_F_cmb_J)


@pytest.mark.parametrize('ra_crit', [0.0, -450.0, float('nan'), float('inf')])
def test_core_module_refuses_a_non_physical_critical_rayleigh_number(shared_eos, ra_crit):
    """ra_crit_cmb must be positive and finite; the solver refuses anything else when it
    builds the core budget, before any RHS call."""
    with pytest.raises(ValueError, match='ra_crit_cmb must be positive and finite'):
        _build('core_module', shared_eos, dict(CORE_MODULE_PARAMS, ra_crit_cmb=ra_crit))


def test_core_module_against_quasi_steady_baseline(shared_eos):
    """Cross-mode sanity on the same driven setup: both core temperatures
    are finite, the module's core, started 50 K above the mantle, cools
    through the CMB, and its start sits within 5 K of the quasi_steady CMB
    basic node plus that offset. The
    quasi_steady T_core is read at the bottom staggered cell, half a cell
    above the CMB node, so the two differ by 86 K on this mesh plus the 50 K
    start offset; the 150 K bracket only catches catastrophic divergence
    (initialisation or unit errors), and the flux-law discrimination lives in
    the contrast test."""
    legacy = _build('quasi_steady', shared_eos, s_init='driven')
    legacy.solve()
    t_legacy = legacy.get_state().T_core

    module = _build(
        'core_module', shared_eos, CORE_MODULE_PARAMS, s_init='driven', core_offset=50.0
    )
    module.solve()
    out = module.get_state()
    y = module._solution.y
    n_stag = module._n_stag
    t_module = out.T_core

    assert np.isfinite(t_legacy) and np.isfinite(t_module)
    assert float(y[n_stag + 1, -1]) < float(y[n_stag + 1, 0])
    t_legacy_cmb = float(legacy.state.phase_basic.temperature()[0])
    assert abs(float(y[n_stag + 1, 0]) - 50.0 - t_legacy_cmb) < 5.0
    assert abs(t_module - t_legacy) < 150.0


def test_core_module_missing_params_still_builds_with_defaults(shared_eos):
    """An empty params dict builds the budget entirely from defaults plus
    the mesh geometry and the EOS-derived CMB pressure fallback; the
    solve still runs. A wrong key fails at solver construction with the
    factory's message."""
    solver = _build('core_module', shared_eos, {})
    assert float(solver._core_module_budget.profiles.p_cmb) > 0.0
    solver.solve()
    assert np.isfinite(solver.get_state().T_core)

    with pytest.raises(ValueError, match='unrecognised'):
        _build('core_module', shared_eos, {'not_a_key': 1.0})


def test_core_module_solves_through_cvode(shared_eos):
    """core_module completes a driven solve, core 50 K above the mantle, through the CVODE production
    integrator (FD Jacobian; no analytic-Jacobian factory is registered
    here) and lands on the Radau twin's answer. Guards the
    production path PROTEUS actually runs, which the scipy-only tests
    never touch, including the N+2 sparsity and nondim scales under
    CVODE."""
    pytest.importorskip('sundials4py')
    cv = _build(
        'core_module',
        shared_eos,
        CORE_MODULE_PARAMS,
        end_time=2.0,
        solver_method='cvode',
        s_init='driven',
        core_offset=50.0,
    )
    cv.solve()
    out_cv = cv.get_state()
    y_cv = cv._solution.y
    n_stag = cv._n_stag
    assert y_cv.shape[0] == n_stag + 2
    assert np.all(np.isfinite(y_cv))

    rd = _build(
        'core_module',
        shared_eos,
        CORE_MODULE_PARAMS,
        end_time=2.0,
        solver_method='radau',
        s_init='driven',
        core_offset=50.0,
    )
    rd.solve()
    out_rd = rd.get_state()
    # Same physics through both integrators: fluxes to 1%, the core
    # temperature drop to 10% (both integrate the same smooth ODE; the
    # bands absorb step-selection differences only).
    assert out_cv.F_cmb == pytest.approx(out_rd.F_cmb, rel=1e-2)
    dT_cv = float(y_cv[n_stag + 1, -1] - y_cv[n_stag + 1, 0])
    dT_rd = float(rd._solution.y[n_stag + 1, -1] - rd._solution.y[n_stag + 1, 0])
    assert dT_cv == pytest.approx(dT_rd, rel=0.10)
    assert dT_cv < 0.0


def test_core_module_solve_with_nucleation_active(shared_eos):
    """A driven solve started inside the inner-core nucleation band
    exercises the latent and gravitational capacity terms in the coupled
    ODE (not just on the standalone budget): C_eff exceeds the secular
    capacity at the initial state, the FD-Jacobian solve completes, and
    the T_core path stays finite and smooth through the band."""
    probe = _build('core_module', shared_eos, CORE_MODULE_PARAMS)
    budget = probe._core_module_budget
    secular = float(budget.secular_capacity())
    # 2 K below the onset the latent term dominates while the inner core is still small,
    # inside the outer-core mass bound of the regime guard.
    t_start = float(budget.t_onset) - 2.0

    solver = _build(
        'core_module', shared_eos, CORE_MODULE_PARAMS, end_time=2.0, s_init='driven'
    )
    solver.set_initial_core_temperature(t_start)
    solver.set_initial_entropy(_driven_s_profile(solver._n_stag))
    assert float(budget.effective_capacity(t_start)) > 1.01 * secular
    solver.solve()
    y = solver._solution.y
    n_stag = solver._n_stag
    t_path = y[n_stag + 1]
    assert np.all(np.isfinite(t_path))
    assert np.all(t_path > 0.0)
    if t_path.size > 2:
        # Latent buffering makes the effective capacity LARGER, so the
        # per-step motion must stay below the capacity-free estimate.
        assert np.max(np.abs(np.diff(t_path))) < 1.0


def test_core_module_solves_through_cvode_with_jax_jacobian(shared_eos):
    """Option Z end-to-end for core_module: the registered JAX factory is
    consumed (not silently bypassed for the FD fallback), the solve
    completes, and the trajectory lands on the FD twin's answer. This is
    the production path that removes the FD-Jacobian wall-clock penalty;
    a factory rejection would still pass a bare completes-check via the
    fallback, which is why the call counter is asserted."""
    pytest.importorskip('sundials4py')
    pytest.importorskip('equinox')
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_jax_dsdt_core_module import _build_jax_pieces

    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    eos = entropy_eos_copy(identity_alpha=True)
    zsolver = _build(
        'core_module',
        eos,
        CORE_MODULE_PARAMS,
        end_time=2.0,
        solver_method='cvode',
        s_init='driven',
        use_jax_jacobian=True,
        core_offset=50.0,
    )
    args = _build_jax_pieces(zsolver)
    calls = {'n': 0}

    def factory(scales, core_bc_mode):
        calls['n'] += 1
        rhs_fn, jac_fn, _info = build_jax_rhs_and_jacobian(
            eos_jax=args[0],
            phase_params=args[1],
            mesh_arrays=args[2],
            boundary_params=args[3],
            heating_array=np.zeros(zsolver._n_stag),
            scales=scales,
            core_bc_mode=core_bc_mode,
            core_module_budget=args[6],
            core_module_q_radio=args[7],
            core_module_ra_crit_cmb=zsolver._core_module_ra_crit_cmb,
        )
        return rhs_fn, jac_fn

    zsolver.set_jax_cvode_factory(factory)
    zsolver.solve()
    assert calls['n'] > 0, 'the JAX factory was never consumed; Option Z did not engage'
    sol = zsolver._solution
    assert sol.status == 0
    n_stag = zsolver._n_stag
    y_z = sol.y[:, -1]
    assert np.all(np.isfinite(y_z))

    fd = _build(
        'core_module',
        eos,
        CORE_MODULE_PARAMS,
        end_time=2.0,
        solver_method='cvode',
        s_init='driven',
        use_jax_jacobian=False,
        core_offset=50.0,
    )
    fd.solve()
    y_fd = fd._solution.y[:, -1]
    # Same RHS through both Jacobian paths, so the two land together to integrator precision.
    np.testing.assert_allclose(y_z[:n_stag], y_fd[:n_stag], rtol=1e-6)
    dT_z = float(y_z[n_stag + 1] - sol.y[n_stag + 1, 0])
    dT_fd = float(y_fd[n_stag + 1] - fd._solution.y[n_stag + 1, 0])
    assert dT_z < 0.0  # the core, 50 K above the mantle, cools
    assert dT_z == pytest.approx(dT_fd, rel=0.05)


def test_nucleation_temperature_independent_of_mesh_resolution(shared_eos):
    """Core profile and initial core temperature anchor at the CMB.

    Asserts that the core hydrostatic pressure and inner-core nucleation
    temperature do not vary with mantle mesh resolution, and that the default
    initial core temperature is the bottom cell at the CMB pressure, so a
    default start has no CMB flux.
    """
    s10 = _build('core_module', shared_eos, CORE_MODULE_PARAMS, n_nodes=10)
    s10.initialize()
    s60 = _build('core_module', shared_eos, CORE_MODULE_PARAMS, n_nodes=60)
    s60.initialize()

    b10 = s10._core_module_budget
    b60 = s60._core_module_budget

    p10 = b10.profiles
    p60 = b60.profiles

    t_nuc_10 = float(b10.melting_curve.t_melt(p10.pressure(0.0)) / p10.adiabat(0.0, 1.0))
    t_nuc_60 = float(b60.melting_curve.t_melt(p60.pressure(0.0)) / p60.adiabat(0.0, 1.0))

    assert abs(t_nuc_10 - t_nuc_60) < 1.0

    s_init_10 = np.linspace(2950.0, 2600.0, s10._n_stag)
    s_init_60 = np.linspace(2950.0, 2600.0, s60._n_stag)
    s10.set_initial_entropy(s_init_10)
    s60.set_initial_entropy(s_init_60)

    t_core_10 = float(s10._S0[s10._n_stag + 1])
    t_core_60 = float(s60._S0[s60._n_stag + 1])

    for solver, s_init, t_core in ((s10, s_init_10, t_core_10), (s60, s_init_60, t_core_60)):
        p_cmb = solver._P_basic_flat[:1]
        t_m = float(np.asarray(shared_eos.temperature(p_cmb, s_init[:1])).item())
        assert t_core == pytest.approx(t_m, rel=1e-12)
        solver.dSdt(0.0, solver._S0)
        assert float(solver.state.heat_flux[0]) == 0.0


@needs_cvode
def test_a_resume_restarts_the_shell_where_the_previous_solve_ended():
    """A new solver given the end state of a stratified solve starts its core and shell exactly
    there, and refuses a shell profile of the wrong length."""

    def heated():
        solver = _build(
            'core_module',
            entropy_eos_copy(),
            STRATIFIED_PARAMS,
            end_time=1.0,
            solver_method='cvode',
        )
        S = _driven_s_profile(solver._n_stag)
        p_cmb = solver._P_basic_flat[:1]
        t_m = float(np.asarray(solver.entropy_eos.temperature(p_cmb, S[:1])).item())
        assert t_m - 300.0 > solver._core_module_budget.t_onset  # no inner core at the start
        return solver, S, t_m - 300.0

    first, S, t_core = heated()
    first.set_initial_core_temperature(t_core)
    first.set_initial_entropy(S)
    first.solve()
    n, end = first._n_stag, np.asarray(first._solution.y)[:, -1]
    second, _, _ = heated()
    second.set_initial_core_temperature(float(end[n + 1]))
    second.set_initial_shell_temperature(end[n + 2 :])
    second.set_initial_entropy(end[:n])
    second.solve()
    start = np.asarray(second._solution.y)[:, 0]
    np.testing.assert_array_equal(start[:n], end[:n])
    np.testing.assert_array_equal(start[n + 1 :], end[n + 1 :])
    second.set_initial_shell_temperature(end[n + 3 :])
    with pytest.raises(ValueError, match='cells'):
        second.set_initial_entropy(end[:n])


@needs_cvode
def test_a_core_bc_without_the_core_module_reports_no_tolerance_scale(shared_eos):
    """A bower2018 call with the EOS tables books a core heat change but no tolerance scale."""
    solver = _build('bower2018', shared_eos, {}, solver_method='cvode')
    n, p_cmb = solver._n_stag, solver._P_basic_flat[:1]
    s0 = np.full(n, float(shared_eos.liquidus_entropy(p_cmb)[0]) + 300.0)
    solver.set_initial_core_temperature(float(shared_eos.temperature(p_cmb, s0[:1])[0]) + 300.0)
    solver.set_initial_entropy(s0)
    solver.parameters.solver.start_time, solver.parameters.solver.end_time = 0.0, 1.0
    solver.solve()
    out = solver.get_state()
    assert out.step_dE_core_J != 0.0
    assert math.isnan(out.step_core_tol_J)


@pytest.mark.parametrize('method', ['radau', 'bdf', pytest.param('cvode', marks=needs_cvode)])
def test_a_zero_span_call_reports_no_tolerance_scale(shared_eos, method):
    """A call with start time equal to end time does not advance: no core heat change and a NaN
    tolerance scale on every solver path, also where the trace holds 2 equal times."""
    solver = _build(
        'core_module', shared_eos, CORE_MODULE_PARAMS, end_time=0.0, solver_method=method
    )
    solver.solve()
    out = solver.get_state()
    assert out.step_dE_core_J == 0.0
    assert math.isnan(out.step_core_tol_J)


@pytest.mark.physics_invariant
def test_heat_capacity_is_the_mass_weighted_cell_mean(shared_eos):
    """The mass-weighted mean uses the latent heat blend in the mush."""
    solver = _build('energy_balance', shared_eos, s_init='driven')
    solver.solve()
    out = solver.get_state()
    assert out.status == 0
    assert solver.parameters.phase_mixed.cp_blend == 'latent'
    assert np.all((out.phi_stag > 0) & (out.phi_stag < 1))
    cp = np.asarray(solver.state.phase_staggered.heat_capacity()).ravel()
    mass = out.mass_stag.ravel()
    mean = np.average(cp, weights=mass)
    mesh_value = np.dot(mass, cp) / out.M_mantle
    assert abs(mesh_value / mean - 1.0) > 1e-3
    assert out.Cp_eff == pytest.approx(mean, rel=1e-12)
    assert cp.min() <= out.Cp_eff <= cp.max()
