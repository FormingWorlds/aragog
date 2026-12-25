"""The top basic node above a stable layer: never above the top cell in entropy, in every mode."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from aragog.mesh import Mesh
from aragog.solver.entropy_solver import EntropySolver

from .conftest import needs_cvode
from .test_entropy_solver_const_properties_smoke import _build_const_properties_parameters
from .test_entropy_solver_helpers import _build_minimal_solver

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

MODES = ('linear', 'limited')
LO, HI = 100.0, 5000.0  # entropy range of the limited node [J/kg/K]
_CELL = st.floats(LO, HI)
_ULP = 4  # the linear row can lie this far above a flat top by rounding


def _mesh(mode):
    s = _build_minimal_solver()
    s.parameters.boundary_conditions.top_node = mode
    mesh = Mesh(s.parameters)
    if mode == 'limited':
        mesh.top_bounds = (LO, HI)
    return mesh


@pytest.fixture(scope='module')
def meshes():
    return {mode: _mesh(mode) for mode in MODES}


@pytest.fixture(scope='module')
def gradient_solver():
    s = _build_minimal_solver(core_bc='gradient')
    s.parameters.mesh.mass_coordinates = False  # cell centres midway between the faces
    s._initialize_internals()
    return s


def _column(mesh, below, top):
    S = np.full(mesh._quantity_transform.shape[1], 2500.0)
    S[-2:] = below, top
    return S


@pytest.mark.physics_invariant
@pytest.mark.parametrize('mode', MODES)
@given(below=_CELL, top=_CELL)
@example(below=2000.0, top=3000.0)
@example(below=2500.0, top=np.nextafter(2500.0, 3000.0))
@example(below=LO, top=HI)
def test_the_surface_is_never_above_the_top_cell(meshes, mode, below, top):
    """A colder cell below gives the entropy of the top cell itself; a warmer one a node below
    it. The linear extrapolation of the first example is 3500 J/kg/K, 500 above the cell."""
    S = _column(meshes[mode], below, top)
    node = meshes[mode].entropy_at_basic_nodes(S)[-1]
    assert node <= top + _ULP * np.spacing(top)
    if top > below:
        assert node == top


@pytest.mark.parametrize('mode', MODES)
@given(top=_CELL, drop=st.floats(0.0, 1.0))
@example(top=2345.678901, drop=0.0)
def test_a_falling_or_flat_top_keeps_the_linear_row_bit_for_bit(meshes, mode, top, drop):
    """With S_N <= S_N-1 the linear mode is the outer row of the quantity transform; the limited
    mode agrees where the table edge is far (half step at most 1e-5 of the edge distance)."""
    mesh = meshes[mode]
    if mode == 'limited':
        top, drop = max(top, LO + 1000.0), drop * 1e-5
    S = _column(mesh, top * (1.0 + drop), top)
    got, want = mesh.entropy_at_basic_nodes(S), mesh.quantity_at_basic_nodes(S)
    assert S[-1] <= S[-2] and np.array_equal(got, want)


@pytest.mark.parametrize('mode', MODES)
@pytest.mark.parametrize('cells', [(np.nan, 2500.0), (2500.0, np.nan), (np.nan, np.nan)])
def test_a_nan_cell_gives_a_nan_surface(meshes, mode, cells):
    """A NaN in either of the top 2 cells is not replaced by the value of the other cell."""
    node = meshes[mode].entropy_at_basic_nodes(_column(meshes[mode], *cells))[-1]
    assert np.isnan(node)
    assert np.isfinite(
        meshes[mode].entropy_at_basic_nodes(_column(meshes[mode], 3.0e3, 2.5e3))
    ).all()


@pytest.fixture(scope='module')
def jax_nodes(meshes):
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    from aragog.jax.phase import MeshArrays, entropy_at_basic_nodes

    out = {}
    for mode, mesh in meshes.items():
        arrays = MeshArrays.from_numpy_mesh(mesh)
        node = lambda S, a=arrays: entropy_at_basic_nodes(a, S)[-1]  # noqa: E731
        out[mode] = jax.jit(node), jax.jit(jax.jacrev(node))
        for f in out[mode]:
            f(_column(mesh, 2.5e3, 2.4e3))  # compiled here, outside the Hypothesis deadline
    return out


@pytest.mark.parametrize('mode', MODES)
@given(below=_CELL, top=_CELL)
@example(below=2000.0, top=3000.0)
@example(below=2500.0, top=2500.0)
def test_the_jax_node_equals_the_numpy_node(meshes, jax_nodes, mode, below, top):
    """Same value to rounding, and above a stable layer the node follows the top cell alone:
    its derivatives are 1 in the top cell and 0 in the cell below."""
    S = _column(meshes[mode], below, top)
    value, slope = (f(S) for f in jax_nodes[mode])
    assert float(value) == pytest.approx(meshes[mode].entropy_at_basic_nodes(S)[-1], rel=1e-13)
    if top > below:
        assert np.array(slope)[-2:].tolist() == [0.0, 1.0]
    else:
        assert np.array(slope)[-2] <= 0.0 < np.array(slope)[-1]


@pytest.mark.parametrize('mode', MODES)
def test_the_jax_node_keeps_a_nan(meshes, jax_nodes, mode):
    for cells in ((np.nan, 2500.0), (2500.0, np.nan)):
        assert np.isnan(float(jax_nodes[mode][0](_column(meshes[mode], *cells))))


@pytest.mark.physics_invariant
@given(below=_CELL, top=_CELL)
@example(below=2000.0, top=3000.0)
@example(below=3000.0, top=2000.0)
@example(below=2495.0, top=2500.0)
@example(below=2499.0, top=2498.0)
def test_the_gradient_core_has_the_rule_with_its_own_surface_gradient(
    gradient_solver, below, top
):
    """The state of the 'gradient' core holds a surface gradient of its own, from the top 3 cells
    at the start. The surface node follows it where it falls and is the top cell where it rises,
    so a node that moves through a flat top does not jump."""
    s, mesh = gradient_solver, gradient_solver.evaluator.mesh
    S = _column(mesh, below, top)
    dSdr = mesh.d_dr_at_basic_nodes(S).ravel()
    cells, nodes = s._reconstruct_entropy(dSdr, S[-1])
    assert cells == pytest.approx(S, rel=1e-12)
    half_step = dSdr[-1] * (s._r_basic_flat[-1] - s._r_stag_flat[-1])
    assert nodes[-1] == (top + half_step if half_step < 0 else top)
    assert nodes[-1] <= top


@given(drop=st.floats(0.0, 100.0))
def test_the_gradient_core_equals_the_other_cores_on_a_linear_profile(gradient_solver, drop):
    """Where the entropy falls linearly with the radius the 2 surface gradients agree."""
    mesh, r = gradient_solver.evaluator.mesh, gradient_solver._r_stag_flat
    S = 4000.0 - drop * (r - r[0]) / (r[-1] - r[-2])
    nodes = gradient_solver._reconstruct_entropy(mesh.d_dr_at_basic_nodes(S).ravel(), S[-1])[1]
    assert nodes[-1] == pytest.approx(mesh.entropy_at_basic_nodes(S)[-1], rel=1e-12)


@pytest.mark.parametrize('slope', [-1e-5, 0.0, 1e-5])
def test_the_gradient_core_keeps_a_nan_gradient(gradient_solver, slope):
    """A NaN surface gradient gives a NaN node, not the entropy of the top cell, for a top cell
    below, at and above its neighbour."""
    dSdr = np.zeros(gradient_solver._n_stag + 1)
    dSdr[-2] = slope  # [J/kg/K/m]
    assert gradient_solver._reconstruct_entropy(dSdr, 2500.0)[1][-1] == 2500.0
    dSdr[-1] = np.nan
    assert np.isnan(gradient_solver._reconstruct_entropy(dSdr, 2500.0)[1][-1])


@pytest.mark.physics_invariant
@pytest.mark.parametrize('method', ['radau', pytest.param('cvode', marks=needs_cvode)])
def test_the_gradient_core_solves_a_top_cell_near_its_neighbour(method):
    """A top cell 1 J/kg/K above its neighbour, a falling surface gradient in the state, and
    surroundings between the 2 temperatures these give: a surface node that jumped where the 2
    cells are equal would drive the cell back there from both sides and stop both solvers."""
    p = _build_const_properties_parameters(n_nodes=8, end_time=5)
    p.mesh.mass_coordinates, p.energy.convection = False, False
    p.energy.solver_method, p.solver.max_steps_per_call = method, 1000
    p.boundary_conditions.core_bc = 'gradient'
    p.boundary_conditions.equilibrium_temperature = 2990.0
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    s.set_initial_entropy(np.array([2980.0] * 5 + [3000.0, 3001.0]))
    s.solve()
    out, slope = s.get_state(), float(s.solution.y[-2, -1])
    assert s.solution.t[-1] == pytest.approx(5.0) and slope < 0.0
    assert (getattr(s.solution, 'cvode_nst', 0) > 0) == (method == 'cvode')
    node = out.S_final[-1] + slope * (s._r_basic_flat[-1] - s._r_stag_flat[-1])
    assert out.T_magma == pytest.approx(3000.0 * np.exp((node - 3000.0) / 1000.0), rel=1e-9)
    assert out.T_magma < 2990.0 < 3000.0 * np.exp((out.S_final[-1] - 3000.0) / 1000.0)


def _solved(bc, value):
    """A 1 yr call from a column whose top cell is 5 J/kg/K above the cells below."""
    p = _build_const_properties_parameters(n_nodes=8)
    p.boundary_conditions.outer_boundary_condition = bc
    p.boundary_conditions.outer_boundary_value = value
    p.solver.end_time = 1.0
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    S0 = np.full(s._n_stag, 3000.0)
    S0[-1] += 5.0
    s.set_initial_entropy(S0)
    s.solve()
    return s


def _accepted(solver):
    """The result of the solver, or None where get_state refuses it."""
    try:
        return solver.get_state()
    except RuntimeError:
        return None


@pytest.mark.physics_invariant
def test_an_accepted_result_with_a_surface_above_its_cell_is_refused(monkeypatch):
    """The surface of the result has the entropy of the top cell; a node 1e-6 J/kg/K above it
    stops get_state, 1 rounding step above it does not."""
    s = _solved(4, 0.0)
    out = s.get_state()
    top = float(np.asarray(out.S_final)[-1])
    assert out.T_magma == pytest.approx(3000.0 * np.exp((top - 3000.0) / 1000.0), rel=1e-12)
    plain = s.evaluator.mesh.entropy_at_basic_nodes
    shift = SimpleNamespace(value=1e-6)

    def raised(S):
        nodes = plain(S)
        nodes[-1] = S[-1] + shift.value
        return nodes

    monkeypatch.setattr(s.evaluator.mesh, 'entropy_at_basic_nodes', raised)
    with pytest.raises(RuntimeError, match='surface node'):
        s.get_state()
    shift.value = np.spacing(top)
    again = _accepted(s)
    assert again is not None
    assert again.T_magma == pytest.approx(out.T_magma, rel=1e-12)


def test_a_prescribed_surface_temperature_may_be_above_the_top_cell():
    """Boundary condition 5 sets the node, so a surface hotter than its cell is accepted."""
    out = _accepted(_solved(5, 3500.0))
    assert out is not None
    assert out.T_magma == pytest.approx(3500.0, rel=1e-9)
    assert np.asarray(out.S_final)[-1] < 3000.0 + 1000.0 * np.log(3500.0 / 3000.0)
