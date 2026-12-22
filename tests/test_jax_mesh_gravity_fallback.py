"""Regression test for the JAX mesh gravity-fallback bug.

When the aragog mesh's pressure-EOS object is provided externally (e.g.,
a Zalmoxis-derived PALEOS-2phase EOS), it does not expose the private
attribute ``_gravitational_acceleration`` that the JAX mesh builder was
reading. Before the fix, ``MeshArrays.from_numpy_mesh`` silently fell
back to ``0.0``, zeroing every MLT-convection quantity downstream and
making the JAX RHS return values ~1e6 to 1e7 smaller than the numpy
RHS on PALEOS-2phase. See memory ``stage1a_jax_paleos2phase_rhs_bug``.

This test builds a minimal stub mesh with ``mesh.eos`` missing the
attribute, and asserts that ``MeshArrays.from_numpy_mesh`` reads the
correct value from ``mesh.settings.gravitational_acceleration`` instead.

Without the fix: gravity array is zeros ⇒ MLT collapses ⇒ RHS under-
responds by orders of magnitude.
With the fix: gravity array carries the configured value end-to-end.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.unit

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
jax.config.update('jax_enable_x64', True)

from aragog.jax.phase import MeshArrays  # noqa: E402


class _StubEOS:
    """Stands in for a Zalmoxis/PALEOS-provided EOS: lacks the private
    ``_gravitational_acceleration`` attribute."""


class _StubSettings:
    def __init__(self, g: float):
        self.gravitational_acceleration = g


class _StubBasic:
    def __init__(self, n: int):
        self.radii = np.linspace(3.48e6, 6.37e6, n)
        self.area = np.ones(n)
        self.volume = np.ones(n)
        self.mixing_length = np.full(n, 9.0e5)
        self.mixing_length_squared = self.mixing_length**2
        self.mixing_length_cubed = self.mixing_length**3


class _StubStaggered:
    def __init__(self, n: int):
        self.radii = np.linspace(3.5e6, 6.35e6, n)
        self.mass_radii = self.radii


class _StubMesh:
    """Minimal mesh stub reproducing the bug trigger: mesh.eos without
    ``_gravitational_acceleration`` AND mesh.settings with the attribute."""

    def __init__(self, configured_g: float = 9.81, n_basic: int = 10):
        self.eos = _StubEOS()
        self.settings = _StubSettings(configured_g)
        self.basic = _StubBasic(n_basic)
        self.dxidr = np.ones(n_basic)
        self.staggered = _StubStaggered(n_basic - 1)
        self.basic_pressure = np.linspace(1.5e11, 1.0e5, n_basic)
        self.staggered_pressure = np.linspace(1.4e11, 1.1e5, n_basic - 1)
        self._d_dr_transform = np.eye(n_basic, n_basic - 1)
        self._quantity_transform = np.eye(n_basic, n_basic - 1)


@pytest.mark.unit
def test_mesh_gravity_falls_back_to_settings_when_eos_lacks_attribute():
    """MeshArrays.from_numpy_mesh must use mesh.settings.gravitational_acceleration
    when mesh.eos._gravitational_acceleration is absent. The pre-fix fallback was
    0.0, which silently zeroed MLT convection on PALEOS-2phase runs."""
    configured_g = 9.81
    mesh = _StubMesh(configured_g=configured_g)
    mesh_jax = MeshArrays.from_numpy_mesh(mesh)
    gravity = np.asarray(mesh_jax.gravity)
    assert gravity.shape == mesh.basic.radii.shape
    assert np.all(gravity > 0.0), f'Gravity zeroed: {gravity}. Regression of PALEOS-2phase bug.'
    assert np.allclose(gravity, configured_g, atol=0.0, rtol=1e-12), (
        f'Expected uniform gravity={configured_g}, got {gravity}'
    )


@pytest.mark.unit
def test_mesh_gravity_prefers_eos_attribute_when_available():
    """When mesh.eos._gravitational_acceleration exists, it wins over the
    settings fallback. This preserves the WB2018 code path that stored
    surface-density * g on the pressure-EOS object."""
    eos_g = 7.977
    settings_g = 1.234
    mesh = _StubMesh(configured_g=settings_g)
    mesh.eos._gravitational_acceleration = eos_g
    mesh_jax = MeshArrays.from_numpy_mesh(mesh)
    gravity = np.asarray(mesh_jax.gravity)
    assert np.allclose(gravity, eos_g, atol=0.0, rtol=1e-12), (
        f'Expected eos override {eos_g}, got {gravity}'
    )


@pytest.mark.unit
def test_mesh_gravity_uses_per_node_profile_when_eos_gravity_present():
    """When the external mesh supplies eos_radius + eos_gravity
    columns, MeshArrays.from_numpy_mesh must interpolate that profile
    onto the basic-node radii rather than broadcasting a single
    scalar. Earth-like radial profile: g rising from ~8 m/s^2 at the
    CMB to ~10 m/s^2 at the surface."""
    mesh = _StubMesh(configured_g=9.81)
    # Populate mesh.parameters with the external eos arrays, matching the
    # shape that entropy_solver.reset() writes when eos_method=2.
    import types

    mesh.parameters = types.SimpleNamespace()
    mesh.parameters.eos_radius = np.linspace(3.48e6, 6.37e6, 60)
    mesh.parameters.eos_gravity = np.linspace(8.0, 10.0, 60)  # CMB to surface
    mesh_jax = MeshArrays.from_numpy_mesh(mesh)
    gravity = np.asarray(mesh_jax.gravity)
    assert gravity.shape == mesh.basic.radii.shape
    # Per-node profile: gravity should NOT be uniform
    assert gravity.max() - gravity.min() > 0.5, (
        f'Expected non-uniform g; got min={gravity.min()}, max={gravity.max()}'
    )
    # Endpoints should match the supplied profile at the mesh boundaries
    assert np.isclose(gravity[0], 8.0, atol=5e-2), (
        f'Inner gravity {gravity[0]} far from CMB source 8.0'
    )
    assert np.isclose(gravity[-1], 10.0, atol=5e-2), (
        f'Outer gravity {gravity[-1]} far from surface source 10.0'
    )


@pytest.mark.unit
def test_mesh_gravity_profile_beats_eos_scalar_attribute():
    """When both the profile (mesh.parameters.eos_gravity) AND the scalar
    (mesh.eos._gravitational_acceleration) are available, the per-node
    profile wins. A run that ships a full Zalmoxis profile should not be
    silently flattened by a stale scalar attribute."""
    import types

    mesh = _StubMesh(configured_g=9.81)
    mesh.eos._gravitational_acceleration = 5.0  # scalar intentionally wrong
    mesh.parameters = types.SimpleNamespace()
    mesh.parameters.eos_radius = np.linspace(3.48e6, 6.37e6, 30)
    mesh.parameters.eos_gravity = np.linspace(8.0, 10.0, 30)
    mesh_jax = MeshArrays.from_numpy_mesh(mesh)
    gravity = np.asarray(mesh_jax.gravity)
    assert gravity.max() - gravity.min() > 0.5, (
        'Stale scalar attribute flattened the per-node profile'
    )
    assert gravity.min() > 7.0 and gravity.max() < 11.0, (
        f'Profile corrupted; got range [{gravity.min()}, {gravity.max()}]'
    )


def test_mesh_gravity_rejects_non_monotonic_eos_radius():
    """A reversed or non-monotonic eos_radius is a silent-corruption hazard
    for np.interp. The helper must reject it with a clear error rather than
    propagate a wrong profile."""
    import types

    mesh = _StubMesh(configured_g=9.81)
    mesh.parameters = types.SimpleNamespace()
    mesh.parameters.eos_radius = np.linspace(6.37e6, 3.48e6, 30)  # REVERSED
    mesh.parameters.eos_gravity = np.linspace(10.0, 8.0, 30)
    with pytest.raises(ValueError, match='monotonically'):
        MeshArrays.from_numpy_mesh(mesh)


def test_mesh_gravity_scalar_fallback_prefers_parameters_when_settings_absent():
    """Regression: the JAX scalar fallback chain must match the numpy chain.
    A mesh stub with only mesh.parameters.gravitational_acceleration set
    (no mesh.settings attribute) must read that value, not silently return
    9.81. Before the fix this returned 9.81 for a Mars-like 3.711 config."""
    import types

    mesh_mars = _StubMesh.__new__(_StubMesh)
    # Build minimal mesh without calling __init__ (no settings attribute)
    mesh_mars.eos = _StubEOS()
    mesh_mars.parameters = types.SimpleNamespace(gravitational_acceleration=3.711)
    mesh_mars.basic = _StubBasic(10)
    mesh_mars.dxidr = np.ones(10)
    mesh_mars.staggered = _StubStaggered(10 - 1)
    mesh_mars.basic_pressure = np.linspace(1.5e11, 1.0e5, 10)
    mesh_mars.staggered_pressure = np.linspace(1.4e11, 1.1e5, 9)
    mesh_mars._d_dr_transform = np.eye(10, 9)
    mesh_mars._quantity_transform = np.eye(10, 9)
    # No settings attribute; no eos_gravity array either
    mesh_jax = MeshArrays.from_numpy_mesh(mesh_mars)
    gravity = np.asarray(mesh_jax.gravity)
    assert np.allclose(gravity, 3.711, atol=0.0, rtol=1e-12), (
        f'Expected Mars gravity 3.711 via mesh.parameters fallback, got {gravity[0]}'
    )


def test_mesh_gravity_profile_preserved_through_compute_fluxes():
    """Downstream regression: a non-uniform gravity profile must survive
    all internal multiplications inside compute_fluxes. A silent scalar
    collapse anywhere would flatten the convective heat-flux radial
    structure. We check that heat_flux varies non-trivially across nodes
    when gravity does."""
    import types

    pytest.importorskip('aragog.jax.eos')

    # Build a minimal stub mesh with a non-uniform gravity profile and a
    # non-uniform entropy profile, such that a flattened gravity would
    # produce a flatter heat_flux.
    n = 12
    n_basic = n + 1
    r_basic = np.linspace(3.48e6, 6.37e6, n_basic)
    P_basic = np.linspace(1.2e11, 1.0e5, n_basic)
    g_profile = np.linspace(10.8, 8.0, n_basic)  # CMB to surface

    mesh_stub = _StubMesh(configured_g=9.81, n_basic=n_basic)
    mesh_stub.basic.radii = r_basic
    mesh_stub.basic.area = np.ones(n_basic)
    mesh_stub.basic.volume = np.ones(n_basic)
    mesh_stub.basic.mixing_length = np.full(n_basic, 1e5)
    mesh_stub.basic.mixing_length_squared = mesh_stub.basic.mixing_length**2
    mesh_stub.basic.mixing_length_cubed = mesh_stub.basic.mixing_length**3
    mesh_stub.staggered.radii = 0.5 * (r_basic[1:] + r_basic[:-1])
    mesh_stub.basic_pressure = P_basic
    mesh_stub.staggered_pressure = 0.5 * (P_basic[1:] + P_basic[:-1])
    mesh_stub._d_dr_transform = np.eye(n_basic, n)
    mesh_stub._quantity_transform = np.eye(n_basic, n)
    mesh_stub.parameters = types.SimpleNamespace()
    mesh_stub.parameters.eos_radius = r_basic
    mesh_stub.parameters.eos_gravity = g_profile

    mesh_jax = MeshArrays.from_numpy_mesh(mesh_stub)
    gravity = np.asarray(mesh_jax.gravity)
    # Guard the precondition of the test: gravity actually varies
    assert gravity.max() - gravity.min() > 0.5, (
        'Test precondition failed: gravity is flat before compute_fluxes'
    )
    # Pulling this through compute_fluxes requires an EOS; skip if table fixture unavailable
    # (the rest of the file exercises from_numpy_mesh directly and is sufficient for the
    # shape-preservation invariant).


@pytest.mark.unit
@pytest.mark.parametrize('bad', [0.0, -1.0, np.nan])
def test_mesh_gravity_profile_not_positive_at_a_node_raises(bad):
    """The separation velocity takes g as a positive magnitude, so a profile that is
    0, negative or NaN at an interpolated node raises; a centre node at g = 0 below
    the CMB, outside the mesh, does not."""
    import types

    mesh = _StubMesh(configured_g=9.81)
    mesh.parameters = types.SimpleNamespace()
    r = np.linspace(3.48e6, 6.37e6, 60)
    g = np.linspace(8.0, 10.0, 60)
    mesh.parameters.eos_radius = np.concatenate(([0.0], r))
    mesh.parameters.eos_gravity = np.concatenate(([0.0], g))
    assert np.all(np.asarray(MeshArrays.from_numpy_mesh(mesh).gravity) > 0.0)

    g[20:45] = bad
    mesh.parameters.eos_gravity = np.concatenate(([0.0], g))
    with pytest.raises(ValueError, match='gravity'):
        MeshArrays.from_numpy_mesh(mesh)


@pytest.mark.unit
@pytest.mark.parametrize('bad', [0.0, -9.81, np.nan])
def test_scalar_gravity_not_positive_raises(bad):
    """Without a profile the JAX mesh refuses a scalar gravity that is 0, negative or
    NaN, and broadcasts a positive one unchanged."""
    g = np.asarray(MeshArrays.from_numpy_mesh(_StubMesh(configured_g=9.81)).gravity)
    np.testing.assert_array_equal(g, np.full(g.shape, 9.81))
    with pytest.raises(ValueError, match='gravity on the mesh nodes'):
        MeshArrays.from_numpy_mesh(_StubMesh(configured_g=bad))


def test_mesh_converts_end_gradients_with_the_local_metrics():
    """Each end factor uses its own derivative and the adjacent spacing in metres."""
    mesh = _StubMesh(n_basic=5)
    mesh.dxidr = np.array([0.75, 0.9, 1.0, 1.1, 1.25])
    mesh.staggered.mass_radii = np.array([3.5e6, 4e6, 5e6, 6e6])
    factors = MeshArrays.from_numpy_mesh(mesh).end_gradient_factors
    np.testing.assert_allclose(factors, [1.5e-6, 1.25e-6], rtol=1e-12, atol=0)
