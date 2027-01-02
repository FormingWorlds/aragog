"""Both smooth phase transitions and the Jacobian of the local buoyancy law."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import entropy_eos_copy, entropy_eos_jax, needs_eos
from tests.test_mixing_face_flux_smoke import _profile
from tests.test_separation_subcell import _front_solver

pytestmark = [pytest.mark.smoke, needs_eos, pytest.mark.timeout(120)]


@pytest.mark.physics_invariant
def test_local_phase_boundaries():
    """Compare the two phase blends on the solidus and liquidus and to both sides."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams, evaluate_phase

    solver, _ = _front_solver()
    p = solver.parameters
    p.phase_mixed.mush_buoyancy = 'local'
    p.phase_mixed.matprop_smooth_width = 0.01
    solver.initialize()
    phase = solver.state.phase_basic
    pressure = np.repeat([2e10, 7e10, 1.2e11], 6)
    fractions = np.tile([-0.01, 0, 0.01, 0.99, 1, 1.01], 3)
    eos = phase._eos
    solid, liquid = eos.solidus_entropy(pressure), eos.liquidus_entropy(pressure)
    entropy = solid + fractions * (liquid - solid)
    phase.set_pressure(pressure)
    phase.set_entropy(entropy)
    phase.update()
    compiled = evaluate_phase(
        entropy_eos_jax(), PhaseParams.from_parameters(p), pressure, entropy
    )
    for name in ('thermal_expansivity', 'heat_capacity', 'flow_heat_capacity', 'dTdPs'):
        expected = np.asarray(getattr(phase, name)()).ravel()
        assert np.all(np.isfinite(expected))
        np.testing.assert_allclose(getattr(compiled, name), expected, rtol=1e-10, atol=0)
    ratio = phase.flow_heat_capacity() / phase.heat_capacity()
    assert np.all(ratio[1::6] < 1) and np.all(ratio[4::6] > 1)


@pytest.mark.physics_invariant
def test_local_jacobian():
    """Check the compiled Jacobian on the solver scales by a central difference."""
    pytest.importorskip('jax')
    from aragog.jax.phase import PhaseParams
    from tests.test_cvode_jax_programs import _factory, _state

    mode = 'quasi_steady'
    rhs, jac = _factory(mode, entropy_eos_jax(), PhaseParams(mush_buoyancy='local'))
    state = _state(mode)
    matrix = np.zeros((state.size, state.size))
    assert jac(0.0, state, None, matrix) == 0

    def rates(y):
        """Read the dimensionless CVODE rates at one state."""
        values = np.empty_like(y)
        assert rhs(0.0, y, values) == 0
        return values

    step = 1e-7
    columns = []
    for delta in np.eye(state.size) * step:
        columns.append((rates(state + delta) - rates(state - delta)) / (2 * step))
    expected = np.column_stack(columns)
    assert np.all(np.isfinite(expected)) and np.any(expected)
    np.testing.assert_allclose(matrix, expected, rtol=1e-4, atol=1e-8 * np.abs(expected).max())


@pytest.mark.physics_invariant
def test_stagnant_lid_inputs(monkeypatch):
    """Check the expansivity and thermal diffusivity that enter both lid stress calculations."""
    pytest.importorskip('jax')
    from aragog.jax import phase as compiled
    from aragog.rheology import SolidRheologyParams
    from aragog.solver import entropy_state

    solver, _ = _front_solver()
    p = solver.parameters
    p.phase_solid.rheology = SolidRheologyParams(enabled=True, stress_closure_mode='lid')
    p.phase_mixed.mush_buoyancy = 'local'
    solver.initialize()
    mesh = compiled.MeshArrays.from_numpy_mesh(solver.evaluator.mesh, validate_rheology=True)
    params = compiled.PhaseParams.from_parameters(p)
    y = _profile(solver, np.linspace(0.85, 0.1, solver._n_stag))
    calls = []
    evaluate = entropy_state._compute_stagnant_lid_state_core

    def measure(**kwargs):
        """Record both inputs and evaluate the full stress law."""
        calls.append((kwargs['thermal_expansivity'], kwargs['thermal_diffusivity']))
        return evaluate(**kwargs)

    for mod in (compiled, entropy_state):
        monkeypatch.setattr(mod, '_compute_stagnant_lid_state_core', measure)
    solver.dSdt(0.0, y)
    assert len(calls) == 1
    compiled.compute_fluxes(y, 0.0, entropy_eos_jax(), params, mesh, np.zeros_like(y))
    assert len(calls) == 2
    phase = solver.state.phase_basic
    base = phase.thermal_conductivity() / phase.density()
    diffusivity = base / phase.heat_capacity()
    assert not np.allclose(diffusivity, base / phase.flow_heat_capacity(), rtol=0.01, atol=0)
    alpha = phase.thermal_expansivity().ravel()
    radial = (
        -phase.gravitational_acceleration() * phase.temperature() * phase.thermal_expansivity()
    )
    np.testing.assert_allclose(
        phase.dTdrs(), radial / phase.flow_heat_capacity(), rtol=1e-12, atol=0
    )
    assert not np.allclose(phase.dTdrs(), radial / phase.heat_capacity(), rtol=0.01, atol=0)
    p.phase_mixed.mush_buoyancy = 'mean'
    solver.initialize()
    solver.dSdt(0.0, y)
    assert not np.allclose(
        alpha, solver.state.phase_basic.thermal_expansivity().ravel(), rtol=0.01, atol=0
    )
    for expansion, kappa in calls[:2]:
        np.testing.assert_allclose(expansion, alpha, rtol=1e-10, atol=0)
        np.testing.assert_allclose(kappa, diffusivity.ravel(), rtol=1e-10, atol=0)


@pytest.mark.physics_invariant
def test_subgrid_lid_inputs():
    """Use the phase heat capacity and the local expansivity below a lid."""
    pytest.importorskip('jax')
    from aragog import surface_lid as lid
    from tests.test_lid_mush_base import _mush_states, _solver
    from tests.test_subgrid_lid_jax_rhs import _factory_rhs, _physical

    # Keep the floor flux below the convective contribution to the basal heat flux.
    s = _solver(entropy_eos_copy(), kappah_floor=1e-5)
    s.parameters.phase_mixed.mush_buoyancy = 'local'
    s.parameters.energy.convection = True
    s.initialize()
    s.set_initial_entropy(3050.0)
    rhs, _, info = _factory_rhs(s, s.jax_lid_params())
    assert info['lid'] and rhs.lid
    state = list(_mush_states(s))[3]
    phase = s.state.phase_staggered
    pressure = np.ravel(phase.pressure)[-1:]
    solid = phase._eos.solidus_entropy(pressure).item()
    liquid = phase._eos.liquidus_entropy(pressure).item()
    state[s._n_stag - 1] = solid + 0.3 * (liquid - solid)
    want = s._dSdt_single(0.0, state)
    got = _physical(rhs, s._build_nondim_scales())(state)
    np.testing.assert_allclose(got[-2:], want[-2:], rtol=1e-9, atol=1e-300)
    evaluation = s._lid_last

    def top(name):
        """Read the top fluid cell."""
        return np.ravel(getattr(phase, name)())[-1]

    def flux(cp, alpha):
        """Return the heat flux [W/m2] from the fluid into the base of the lid."""
        q = lid.convective_base_flux(
            top('temperature') - evaluation.T_b,
            top('thermal_conductivity'),
            top('density'),
            cp,
            alpha,
            abs(top('gravitational_acceleration')),
            top('viscosity'),
            s._lid_ra_crit,
        )
        return (
            lid.floor_flux(float(s._lid_Phi(evaluation.S_f)), s._lid_h_top, evaluation.delta)
            + q
        )

    assert top('melt_fraction') == pytest.approx(0.3, abs=1e-10)
    cp, alpha = top('heat_capacity'), top('thermal_expansivity')
    correct = flux(cp, alpha)
    assert evaluation.F_b == pytest.approx(correct, rel=1e-10, abs=0)
    assert flux(top('flow_heat_capacity'), alpha) != pytest.approx(correct, rel=1e-4, abs=0)
    s.parameters.phase_mixed.mush_buoyancy = 'mean'
    s.initialize()
    s.set_initial_entropy(3050.0)
    mean_rates = s._dSdt_single(0.0, state)
    assert not np.allclose(want[-2:], mean_rates[-2:], rtol=1e-4, atol=0)
    mean_alpha = np.ravel(s.state.phase_staggered.thermal_expansivity())[-1]
    assert flux(cp, mean_alpha) != pytest.approx(correct, rel=1e-4, abs=0)


def test_scalar_pressure_with_column_entropy():
    """Keep the scalar pressure output flat for a column of one entropy value."""
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    eos = entropy_eos_copy()
    pressure = 20e9
    solid = eos.solidus_entropy(np.array([pressure]))
    liquid = eos.liquidus_entropy(np.array([pressure]))
    phase = EntropyPhaseEvaluator(eos, 10.0, mush_buoyancy='local')
    phase.set_pressure(pressure)
    phase.set_entropy((0.7 * solid + 0.3 * liquid).reshape(1, 1))
    phase.update()
    assert phase.flow_heat_capacity().shape == phase.heat_capacity().shape == (1,)
    assert phase.dTdrs().shape == (1,)
    assert phase.flow_heat_capacity()[0] < phase.heat_capacity()[0]


@pytest.mark.parametrize('width', [0.0, 0.01])
def test_local_entropy_domain_error(width):
    """Report a NaN in the entropy profile before the volume identity."""
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    eos = entropy_eos_copy()
    pressure = np.full(2, 20e9)
    entropy = eos.solidus_entropy(pressure).copy()
    entropy[1] = np.nan
    assert np.isfinite(entropy[0])
    for mode in ('mean', 'local'):
        phase = EntropyPhaseEvaluator(eos, 10.0, mush_buoyancy=mode, matprop_smooth_width=width)
        phase.set_pressure(pressure)
        phase.set_entropy(entropy)
        with pytest.raises(RuntimeError, match='Entropy out of EOS table domain at 1 nodes'):
            phase.update()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('width', [0.0, 0.01])
def test_zero_mush_weight(monkeypatch, width):
    """A zero liquidus density must not affect either pure phase at zero weight."""
    pytest.importorskip('jax')
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    eos = entropy_eos_copy()
    compiled = entropy_eos_jax()
    pressure = np.full(2, 20e9)
    solid = eos.solidus_entropy(pressure)
    liquid = eos.liquidus_entropy(pressure)
    entropy = solid + np.array([-0.25, 1.25]) * (liquid - solid)
    reference = EntropyPhaseEvaluator(eos, 10.0, matprop_smooth_width=width)
    reference.set_pressure(pressure)
    reference.set_entropy(entropy)
    reference.update()
    _zero_melt_property(monkeypatch, eos, compiled, 'density')
    local = EntropyPhaseEvaluator(eos, 10.0, matprop_smooth_width=width, mush_buoyancy='local')
    local.set_pressure(pressure)
    local.set_entropy(entropy)
    with np.errstate(divide='raise', invalid='raise'):
        local.update()
    result = compiled.compute_phase_state(pressure, entropy, 4.0, 4.0, width, 'local')
    np.testing.assert_array_equal(result.smth, [0.0, 0.0])
    for name in ('thermal_expansivity', 'flow_heat_capacity', 'dTdPs'):
        expected = getattr(reference, name)()
        assert np.isfinite(expected).all()
        np.testing.assert_array_equal(getattr(local, name)(), expected)
        np.testing.assert_allclose(getattr(result, name), expected, rtol=1e-10, atol=0.0)


def _zero_melt_property(monkeypatch, eos, compiled, prop):
    """Set one property to zero only in the liquidus lookup."""
    for table in (eos, compiled):
        original = type(table)._lookup_at_phase_boundary

        def lookup(self, name, p, phase, original=original):
            """Leave both single-phase tables intact."""
            result = original(self, name, p, phase)
            return result * 0.0 if name == prop and phase == 'melt' else result

        monkeypatch.setattr(type(table), '_lookup_at_phase_boundary', lookup)
        assert table._lookup_at_phase_boundary(prop, np.array([20e9]), 'melt')[0] == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('fraction', [-0.1, 0.0, 0.5, 1.1])
def test_inverted_melting_range(monkeypatch, fraction):
    """Reject a reversed temperature interval even in the tails of the phase blend."""
    jax = pytest.importorskip('jax')
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator

    eos = entropy_eos_copy()
    compiled = entropy_eos_jax()
    pressure = np.array([20e9])
    solid = eos.solidus_entropy(pressure)
    entropy = solid + fraction * (eos.liquidus_entropy(pressure) - solid)
    _zero_melt_property(monkeypatch, eos, compiled, 'temperature')
    phase = EntropyPhaseEvaluator(eos, 10.0, matprop_smooth_width=0.01, mush_buoyancy='local')
    phase.set_pressure(pressure)
    phase.set_entropy(entropy)
    with pytest.raises(ValueError, match='mush_buoyancy.*dT=-'):
        phase.update()

    @jax.jit
    def evaluate(p, s):
        """Use the compiled evaluator on the altered table."""
        return compiled.compute_phase_state(p, s, 4.0, 4.0, 0.01, 'local')

    result = evaluate(pressure, entropy)
    assert 0.0 < result.smth[0] <= 1.0
    assert np.isnan(result.flow_heat_capacity[0]) and np.isnan(result.dTdPs[0])


def test_local_mantle_step():
    """Advance a partly molten mantle and check that the heat capacities differ."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters, _pick_mushy_S

    eos = entropy_eos_copy()
    params = _build_mushy_parameters(solver_method='bdf', n_nodes=12, end_time=2.0)
    params.phase_mixed.mush_buoyancy = 'local'
    solver = EntropySolver(params, entropy_eos=eos)
    solver.initialize()
    solver.set_initial_entropy(_pick_mushy_S(eos))
    solver.solve()
    result = solver._solution
    assert result.success and result.t[-1] > result.t[0]
    assert np.isfinite(result.y).all()
    phase = solver.state.phase_staggered
    assert not np.allclose(phase.heat_capacity(), phase.flow_heat_capacity(), rtol=1e-3)


@pytest.mark.physics_invariant
@pytest.mark.parametrize(
    'nodes, field, phase, value',
    [
        ('basic', 'density', 'solid', 0.0),
        ('staggered', 'density', 'melt', 0.5),
        ('basic', 'density', 'melt', np.inf),
        ('staggered', 'density', 'solid', np.nan),
        ('basic', 'temperature', 'melt', 0.0),
        ('basic', 'temperature', 'melt', 'narrow'),
        ('staggered', 'temperature', 'solid', np.nan),
        ('basic', 'entropy', 'melt', 0.0),
        ('staggered', 'temperature', 'melt', 'low_cp'),
    ],
)
@pytest.mark.parametrize('reset', [False, True])
def test_local_mesh_limits(monkeypatch, nodes, field, phase, value, reset):
    """Check both grids before a solve and when a new pressure enters the mesh."""
    from aragog.mesh import Mesh
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters

    eos = entropy_eos_copy()
    params = _build_mushy_parameters(solver_method='bdf', n_nodes=13)
    p = getattr(Mesh(params), nodes + '_pressure').ravel()[3]
    lookup = type(eos)._lookup_at_phase_boundary
    if value == 'narrow':
        ts = lookup(eos, 'temperature', np.array([p]), 'solid')[0]
        value = ts + 1e-11
        assert 0.0 < value - ts < 1e-10
    if value == 'low_cp':
        # The heat capacity at the solidus is 50 J/kg/K, but the mean exceeds 100.
        ts = lookup(eos, 'temperature', np.array([p]), 'solid')[0]
        ds = eos.liquidus_entropy(p) - eos.solidus_entropy(p)
        assert ds > 100.0
        value = ts + ts * ds / 50.0
        field_name = 'solidus flow Cp'
    else:
        field_name = {'density': phase + ' density', 'entropy': 'dS', 'temperature': 'dT'}[
            field
        ]

    if field == 'entropy':
        liquidus = type(eos).liquidus_entropy

        def narrow(self, pressure):
            """Collapse the entropy interval at one pressure."""
            return np.where(
                pressure == p, self.solidus_entropy(pressure), liquidus(self, pressure)
            )

        monkeypatch.setattr(type(eos), 'liquidus_entropy', narrow)
        assert eos.liquidus_entropy(p) == eos.solidus_entropy(p)
    else:

        def altered(self, name, pressure, side):
            """Change just one end member at one pressure."""
            result = lookup(self, name, pressure, side)
            if (name, side) == (field, phase):
                return np.where(pressure == p, value, result)
            return result

        monkeypatch.setattr(type(eos), '_lookup_at_phase_boundary', altered)
        np.testing.assert_equal(
            eos._lookup_at_phase_boundary(field, np.array([p]), phase)[0], value
        )

    mean = EntropySolver(params, entropy_eos=eos)
    mean.initialize()
    assert p in getattr(mean.evaluator.mesh, nodes + '_pressure')
    params.phase_mixed.mush_buoyancy = 'local'
    message = rf'mush_buoyancy.*local.*{nodes}.*node 3.*P=.*{field_name}='
    if not reset:
        with pytest.raises(ValueError, match=message):
            EntropySolver(params, entropy_eos=eos).initialize()
        return

    params.mesh.number_of_nodes = 12
    local = EntropySolver(params, entropy_eos=eos)
    local.initialize()
    assert p not in local._P_basic_flat and p not in local._P_stag_flat
    params.mesh.number_of_nodes = 13
    with pytest.raises(ValueError, match=message):
        local.reset()


def _entropy_profile(settings):
    """Return specific entropy [J/kg/K] linear in mass fraction between cell centres."""
    assert settings.mass_coordinates
    assert settings.cmb_cell_thickness == 0 and settings.surface_cell_thickness in (
        0,
        'uniform',
    )
    faces = np.linspace(settings.inner_radius, settings.outer_radius, settings.number_of_nodes)
    # The faces are uniform in mass radius xi [m]. Enclosed mass is affine in xi cubed.
    xi3 = ((faces[1:] + faces[:-1]) / 2.0) ** 3
    return 3100.0 - 400.0 * (xi3 - xi3[0]) / (xi3[-1] - xi3[0])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('replace_table', [False, True])
def test_refused_mesh_keeps_old_pressures_and_tables(monkeypatch, replace_table):
    """Reject the new structure, stop integration and accept a valid retry."""
    from aragog.mesh import Mesh
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters, _pick_mushy_S

    eos = entropy_eos_copy()
    params = _build_mushy_parameters(solver_method='bdf', n_nodes=12, end_time=2.0)
    params.phase_mixed.mush_buoyancy = 'local'
    solver = EntropySolver(params, entropy_eos=eos)
    solver.initialize()
    # The first reset leaves a remap pending when the next mesh fails its checks.
    first_profile = _entropy_profile(params.mesh)
    first_coordinates = solver.staggered_mass_coordinates.copy()
    params.mesh.outer_radius *= 1.02
    solver.reset()
    np.testing.assert_array_equal(solver._xi_pre_resolve, first_coordinates)
    mesh, state = solver.evaluator.mesh, solver.state
    old_radius = mesh.settings.inner_radius
    faces, centres = solver._P_basic_flat.copy(), solver._P_stag_flat.copy()
    second_profile = _entropy_profile(params.mesh)
    params.mesh.inner_radius += 4000.0
    candidate = Mesh(params).staggered_pressure.ravel()
    bad = candidate[3]
    assert bad not in faces and bad not in centres
    tables = entropy_eos_copy() if replace_table else eos
    solver.entropy_eos = tables
    lookup = type(eos)._lookup_at_phase_boundary

    def missing_density(self, name, pressure, side):
        """Set the melt density at one new cell pressure to zero."""
        data = lookup(self, name, pressure, side)
        if self is tables and (name, side) == ('density', 'melt'):
            return np.where(pressure == bad, 0.0, data)
        return data

    with monkeypatch.context() as change:
        change.setattr(type(eos), '_lookup_at_phase_boundary', missing_density)
        assert tables._lookup_at_phase_boundary('density', candidate, 'melt')[3] == 0.0
        with pytest.raises(ValueError, match='staggered node 3 at P=.*melt density'):
            solver.reset()
        assert solver.evaluator.mesh is mesh and solver.state is state
        assert mesh.settings.inner_radius == pytest.approx(old_radius, rel=0, abs=0)
        np.testing.assert_array_equal(solver._xi_pre_resolve, first_coordinates)
        np.testing.assert_array_equal(solver._P_basic_flat, faces)
        np.testing.assert_array_equal(solver._P_stag_flat, centres)
        np.testing.assert_array_equal(state.phase_staggered.pressure.ravel(), centres)
        assert solver.entropy_eos is state.phase_staggered._eos is eos
        solver.set_initial_entropy(first_profile)
        np.testing.assert_allclose(
            solver._S0, second_profile, rtol=8 * np.finfo(float).eps, atol=0
        )
        with pytest.raises(RuntimeError, match='reset'):
            solver.solve()

    solver.entropy_eos = tables
    solver.reset()
    np.testing.assert_array_equal(solver._P_stag_flat, candidate)
    assert solver.state.phase_staggered._eos is tables
    solver.set_initial_entropy(second_profile)
    np.testing.assert_allclose(
        solver._S0, _entropy_profile(params.mesh), rtol=8 * np.finfo(float).eps, atol=0
    )
    solver.set_initial_entropy(_pick_mushy_S(tables))
    solver.solve()
    assert solver._solution.success and solver._solution.t[-1] > 0.0


def test_local_mesh_requires_phase_tables():
    """Report a missing table before the first local pressure lookup."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters

    params = _build_mushy_parameters(solver_method='bdf')
    params.phase_mixed.mush_buoyancy = 'local'
    with pytest.raises(ValueError, match='mush_buoyancy.*local.*table'):
        EntropySolver(params).initialize()


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', ['mean', 'local'])
def test_reset_preserves_entropy_at_equal_mass_fraction(law):
    """Preserve entropy at equal mass fractions between centres on expansion and contraction."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_phi_step_cap_armed_smoke import _build_mushy_parameters

    params = _build_mushy_parameters(solver_method='bdf', n_nodes=12)
    params.phase_mixed.mush_buoyancy = law
    solver = EntropySolver(params, entropy_eos=entropy_eos_copy())
    solver.initialize()

    initial = _entropy_profile(params.mesh)
    solver.set_initial_entropy(initial)
    radius = params.mesh.outer_radius
    for outer_radius in (1.02 * radius, radius):
        carried = solver._S0.copy()
        params.mesh.outer_radius = outer_radius
        solver.reset()
        solver.set_initial_entropy(carried)
        expected = _entropy_profile(params.mesh)
        assert np.max(np.abs(expected - carried)) > 1.0
        np.testing.assert_allclose(solver._S0, expected, rtol=8 * np.finfo(float).eps, atol=0)

    # A second start on the same mesh must use the supplied entropy without another remap.
    restart = initial - 1.0
    solver.set_initial_entropy(restart)
    np.testing.assert_array_equal(solver._S0, restart)


def test_factory_uses_initialised_law():
    """A settings edit cannot change the active phase state before the next mesh build."""
    from types import SimpleNamespace

    solver, _ = _front_solver()
    solver.parameters.phase_mixed.mush_buoyancy = 'local'
    solver.initialize()
    solver.parameters.phase_mixed.mush_buoyancy = 'mean'
    assert solver.state.phase_basic._mush_buoyancy == 'local'
    with pytest.raises(ValueError, match='mush_buoyancy'):
        solver._check_jax_factory_width(SimpleNamespace(mush_buoyancy='mean'))
    solver._check_jax_factory_width(SimpleNamespace(mush_buoyancy='local'))


@pytest.mark.physics_invariant
def test_compiled_phase_input():
    """Check the law name and isolate non-finite entropy on a single pressure row."""
    jax = pytest.importorskip('jax')
    eos = entropy_eos_jax()
    pressure = np.full(4, 20e9)
    solid = eos.solidus_entropy(pressure)
    mush = solid + 0.25 * (eos.liquidus_entropy(pressure) - solid)
    entropy = np.array([mush[0], np.inf, -np.inf, np.nan])
    with pytest.raises(ValueError, match='mush_buoyancy'):
        eos.compute_phase_state(pressure, entropy, 4.0, 4.0, 0.01, 'Local')

    @jax.jit
    def evaluate(p, s):
        """Return the local phase state at pressure p [Pa] and entropy s [J/kg/K]."""
        return eos.compute_phase_state(p, s, 4.0, 4.0, 0.01, 'local')

    state = evaluate(pressure, entropy)
    # In the mush S is linear in T, so Cp = T (S - S_sol) / (T - T_sol).
    dT = state.temperature[0] - state.solidus_temperature[0]
    expected = state.temperature[0] * (entropy[0] - solid[0]) / dT
    assert float(state.flow_heat_capacity[0]) == pytest.approx(float(expected), rel=1e-10)
    assert state.flow_heat_capacity[0] < state.heat_capacity[0]
    for name, field in state._asdict().items():
        if name in ('latent_heat', 'solidus_temperature'):
            assert np.isfinite(field).all(), name
        else:
            assert np.isfinite(field[0]) and np.isnan(field[1:]).all(), name


def test_extra_pressure_after_last_cell(monkeypatch):
    """Exclude a trailing boundary pressure from the cell grid before the table check."""
    from aragog.mesh import Mesh

    solver, _ = _front_solver()
    solver.parameters.phase_mixed.mush_buoyancy = 'local'
    pressure = solver._P_stag_flat.copy()
    assert pressure.size == solver.staggered_mass_coordinates.size
    # Change one retained pressure by one ULP so the old grid cannot pass the comparison.
    pressure[1] = np.nextafter(pressure[1], pressure[0])
    monkeypatch.setattr(Mesh, 'staggered_pressure', np.append(pressure, np.nan))
    solver.reset()
    np.testing.assert_array_equal(solver._P_stag_flat, pressure)
    np.testing.assert_array_equal(solver.state.phase_staggered.pressure.ravel(), pressure)
    assert solver.evaluator.mesh.staggered_pressure.size == pressure.size + 1
