"""The mesh refinement off path against a stored reference of the code without the option.

Module under test: ``aragog.mesh.Mesh`` with ``mesh.surface_cell_thickness`` and
``mesh.cmb_cell_thickness`` at 0, through the abe_solid mesh, one NumPy RHS evaluation
and a 100-year solve on the NumPy RHS and on the JAX CVODE factory. The reference
``tests/reference/mesh_refinement_off_reference.npz`` holds the same arrays from a tree
without the option, with its commit and platform, written by
``tools/verification/generate_mesh_refinement_off_reference.py``.
Invariants: at ``mlt_switch_width = 0``, the switch of the stored tree, the mesh arrays and the
RHS equal to 1e-10 and the end states to 1e-6 relative, and the JAX solve calls the JAX RHS in
both the reference and the test.
"""

from __future__ import annotations

import importlib.util
import sys
import warnings
from operator import attrgetter
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import needs_eos

pytestmark = [pytest.mark.reference_pinned, pytest.mark.timeout(900)]

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'tests' / 'reference' / 'mesh_refinement_off_reference.npz'
GEN = ROOT / 'tools' / 'verification' / 'generate_mesh_refinement_off_reference.py'
# the margins cover the round-off of Linux against the macOS reference
MESH_RTOL, RHS_RTOL, SOLVE_RTOL = 1.0e-10, 1.0e-10, 1.0e-6


def _generator(monkeypatch):
    """The generator module, loaded from the repository root; its sys.path entries stay in
    this test."""
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    spec = importlib.util.spec_from_file_location('mesh_refinement_off_generator', GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hard_switch(gen, monkeypatch):
    """Give the generator case w = 0 on the NumPy and the JAX path."""
    parameters = gen._parameters

    def at_zero_width(mass_coordinates):
        p = parameters(mass_coordinates)
        p.energy.mlt_switch_width = 0.0
        return p

    monkeypatch.setattr(gen, '_parameters', at_zero_width)
    assert gen._make_phase_params(gen._parameters(True)).mlt_switch_width == 0.0


@pytest.fixture(scope='module')
def ref():
    return np.load(REF)


@pytest.mark.unit
def test_the_reference_names_a_commit_a_platform_and_a_jax_solve(ref):
    """The stored file records a 40-character commit, the platform that wrote it and a JAX
    solve with JAX RHS calls."""
    assert len(str(ref['source_commit'])) == 40
    assert str(ref['platform']) == 'Darwin arm64'
    for mode in ('mass', 'radius'):
        assert int(ref[f'{mode}/solve/jax/rhs_calls']) > 0


@pytest.mark.unit
@pytest.mark.parametrize('mode,mass_coordinates', [('mass', True), ('radius', False)])
def test_the_off_path_mesh_arrays_equal_the_reference(ref, mode, mass_coordinates, monkeypatch):
    """The mesh arrays with both cell thicknesses at 0, which need no EOS table, equal the
    stored reference to 1e-10 of the largest value of each array."""
    gen = _generator(monkeypatch)
    mesh = gen.Mesh(gen._parameters(mass_coordinates))
    for name in gen.MESH_ARRAYS:
        e = ref[f'{mode}/mesh/{name}']
        tol = MESH_RTOL * np.max(np.abs(e))
        np.testing.assert_allclose(
            attrgetter(name)(mesh), e, rtol=MESH_RTOL, atol=tol, err_msg=name
        )


@pytest.mark.integration
@needs_eos
@pytest.mark.parametrize('mode,mass_coordinates', [('mass', True), ('radius', False)])
@pytest.mark.timeout(2250)
def test_the_refinement_off_path_equals_the_stored_reference(
    ref, mode, mass_coordinates, monkeypatch
):
    """With both cell thicknesses at 0 and w = 0 the mesh arrays and the NumPy RHS equal the
    reference to 1e-10 and both end states equal it to 1e-6, relative to each value or to the
    largest value of the array; the margin over 0 is for the round-off of another platform."""
    gen = _generator(monkeypatch)
    _hard_switch(gen, monkeypatch)
    assert gen.CFG.is_file()
    out = gen._case(mass_coordinates)
    assert out['solve/jax/rhs_calls'] > 0
    expected = {
        k.removeprefix(f'{mode}/'): ref[k] for k in ref.files if k.startswith(f'{mode}/')
    }
    assert set(out) == set(expected)
    checks = (
        *((f'mesh/{name}', MESH_RTOL) for name in gen.MESH_ARRAYS),
        ('rhs/numpy', RHS_RTOL),
        ('solve/numpy/y_end', SOLVE_RTOL),
        ('solve/jax/y_end', SOLVE_RTOL),
    )
    scale = {key: np.max(np.abs(expected[key])) for key, _ in checks}
    dev = {key: np.max(np.abs(out[key] - expected[key])) / scale[key] for key, _ in checks}
    warnings.warn(
        f'{mode} off-path max |d| / max |ref|: '
        + ', '.join(f'{k} {v:.2e}' for k, v in dev.items())
    )
    for key, rtol in checks:
        e = expected[key]
        np.testing.assert_allclose(out[key], e, rtol=rtol, atol=rtol * scale[key], err_msg=key)


@pytest.mark.integration
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('mass_coordinates', [True, False], ids=['mass', 'radius'])
def test_the_generator_jax_rhs_takes_the_numpy_cmb_rule(mass_coordinates, monkeypatch):
    """abe_solid has inner boundary condition 3, so the CMB node takes the rule of node 1; the
    generator's JAX CVODE right-hand side equals the NumPy one to 1e-8 of the largest rate on the
    profile S = 6000 - 0.1 i J/kg/K, where the 2 CMB rules give cell 0 rates of opposite sign."""
    gen = _generator(monkeypatch)
    p = gen._parameters(mass_coordinates)
    assert p.boundary_conditions.inner_boundary_condition == 3
    s = gen._solver(p)
    y = np.asarray(s._S0, dtype=float).copy()
    y[: s._n_stag] = 6000.0 - 0.1 * np.arange(s._n_stag)
    f_np = np.ravel(s.dSdt(0.0, y))
    sc = s._build_nondim_scales()
    rhs, _ = gen._jax_factory(s, p, [0])(sc, s._core_bc)
    scale = np.asarray(sc.state_scale)
    off = 0.0 if sc.state_offset is None else np.asarray(sc.state_offset)
    y_dot = np.zeros_like(y)
    rhs(0.0, (y - off) / scale, y_dot)
    f_jax = y_dot * scale / float(sc.t_ref)
    np.testing.assert_allclose(f_jax, f_np, rtol=0.0, atol=1e-8 * np.max(np.abs(f_np)))
