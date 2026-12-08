"""Regression tests for the floor-mask gating of the kappa_h floor on
the numpy (scipy Radau/BDF + parity-harness) solver path.

The phi-modulated kappa_h floor (``kappah_floor``) must act ONLY in
cells with dS/dr < D (D the convective threshold). A mushy cell with a
stable gradient above D, such as a just-frozen cell at the crystallisation
front, must NOT receive a floored eddy diffusivity: the signed convective
flux ``rho*T*kappa_h*(-dS/dr)`` would otherwise inject a spurious
sign-flipped flux that pins the cell sub-solidus (the T_cmb-cliff /
front-inversion artifact). SPIDER carries
no kappa_h floor, so floor = 0 in stratified layers is the
SPIDER-consistent limit.

The numpy floor lives in the source helper
``aragog.solver.entropy_state.apply_kappah_floor``, which
``EntropyState.update`` calls with
``f_floor = tanh_weight(phi, phi_rheo, phi_width)`` and
``floor_mask = self._dSdr < self._convective_threshold``. The helper computes
``kappah_floor * f_floor * floor_mask`` and floors the raw eddy
diffusivity with ``np.maximum``. The companion file
``test_jax_kappah_floor_mask.py`` covers the JAX twin
(``aragog.jax.phase.compute_mlt``).

Strategy. Two complementary checks are used:

* The ``test_numpy_floor_*_matches_jax`` and ``..._strict_stable_vs_convecting``
  checks call the REAL source helper ``apply_kappah_floor`` (via the thin
  ``_numpy_floor`` wrapper that only derives ``f_floor`` and
  ``floor_mask``), using the already-verified production JAX
  ``compute_mlt`` as the ground-truth floored kappa_h in a controlled
  stratified-mush state. They assert term-for-term parity at floor = 10 and
  run in every environment (no EOS data required), so a regression that drops
  the floor mask inside ``apply_kappah_floor`` fails them. They are the
  discriminating gated-vs-ungated contrast on the numpy formula.
* ``test_numpy_entropy_state_floor_gated_end_to_end`` exercises the real
  ``EntropyState.update`` numpy MLT block end-to-end when SPIDER P-S tables
  are available; it is skipped otherwise.

Module under test: ``aragog.solver.entropy_state`` (numpy MLT floor block).

Testing standards: ../docs/How-to/build_tests.md. Physics context:
../docs/Explanations/heat_transport.md, ../docs/Explanations/mixing_length.md.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from aragog.jax.phase import MeshArrays, PhaseParams, PhaseProperties, compute_mlt
from aragog.solver.entropy_state import apply_kappah_floor
from aragog.utilities import tanh_weight
from tests.conftest import EOS_DIR, entropy_eos_copy

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30, method='signal')]


# ---------------------------------------------------------------------------
# Shared synthetic state (mirrors test_jax_kappah_floor_mask.py so the two
# paths are exercised against the SAME controlled stratified-mush state).
# ---------------------------------------------------------------------------

_KAPPAH_FLOOR = 10.0
_D = 1.0e-6  # convective threshold of the D > 0 cases [J/kg/K/m]
_PHI_RHEO = 0.4
_PHI_WIDTH = 0.15
_PHI_MUSH = 0.40  # mushy cell sits at the rheological transition (phi_rheo)
_PARAMS = dict(
    kappah_floor=_KAPPAH_FLOOR,
    phi_rheo=_PHI_RHEO,
    phi_width=_PHI_WIDTH,
    eddy_diff_thermal=1.0,
)


def _mesh(n_basic: int, ml=1.0e2, gravity: float = 9.81) -> MeshArrays:
    """Synthetic mesh with a short mixing length (100 m) so the raw
    (un-floored) MLT diffusivity sits far below ``kappah_floor``, making the
    floor's presence/absence resolvable rather than masked by a large raw
    value."""
    n = n_basic - 1
    r_basic = jnp.linspace(3.5e6, 6.371e6, n_basic)
    r_stag = 0.5 * (r_basic[1:] + r_basic[:-1])
    P_basic = jnp.linspace(120e9, 1e9, n_basic)
    P_stag = 0.5 * (P_basic[1:] + P_basic[:-1])
    return MeshArrays(
        d_dr_matrix=jnp.zeros((n_basic, n)),
        quantity_matrix=jnp.zeros((n_basic, n)),
        area=jnp.ones(n_basic),
        volume=jnp.ones(n_basic),
        radii_basic=r_basic,
        radii_stag=r_stag,
        mixing_length=jnp.ones(n_basic) * ml,
        mixing_length_sq=jnp.ones(n_basic) * ml**2,
        mixing_length_cu=jnp.ones(n_basic) * ml**3,
        P_stag=P_stag,
        P_basic=P_basic,
        dP_dr_basic=jnp.gradient(P_basic, r_basic),
        gravity=jnp.full(n_basic, gravity),
    )


def _phase(n_basic: int, melt_fraction) -> PhaseProperties:
    """Minimal PhaseProperties with physically sane convection-relevant
    fields, matching the JAX-path companion fixture."""
    ones = jnp.ones(n_basic)
    return PhaseProperties(
        temperature=ones * 4000.0,
        density=ones * 4500.0,
        heat_capacity=ones * 1000.0,
        thermal_expansivity=ones * 3.0e-5,
        dTdPs=ones * 1.0e-8,
        melt_fraction=jnp.asarray(melt_fraction, dtype=jnp.float64),
        viscosity=ones * 1.0e3,
        kinematic_viscosity=ones * 1.0,
        thermal_conductivity=ones * 4.0,
        latent_heat=ones * 4.0e5,
        capacitance=ones * 4500.0 * 4000.0,
    )


def _numpy_floor(kh_raw: np.ndarray, phi: np.ndarray, dSdr: np.ndarray) -> np.ndarray:
    """Apply the numpy-path kappa_h floor by calling the REAL source helper
    ``aragog.solver.entropy_state.apply_kappah_floor``.

    The masked-multiply that gates the floor to cells with dS/dr < D
    (``kappah_floor * f_floor * floor_mask`` then ``max(kappa_h_raw, .)``)
    is the source function under test; only the ``f_floor`` and
    ``floor_mask`` derivations are reproduced here, from the same
    ``tanh_weight`` symbol and the same ``dS/dr < D`` definition the source
    uses. A regression that drops the ``floor_mask`` inside
    ``apply_kappah_floor`` therefore fails these parity checks.
    """
    f_floor = tanh_weight(phi, _PHI_RHEO, _PHI_WIDTH)
    floor_mask = dSdr < _D
    return apply_kappah_floor(kh_raw, _KAPPAH_FLOOR, f_floor, floor_mask)


# ---------------------------------------------------------------------------
# Floor-formula parity against the verified JAX reference (no EOS needed).
# ---------------------------------------------------------------------------


def test_numpy_floor_off_in_stable_mushy_cell_matches_jax():
    """A stably-stratified mushy cell (dS/dr above D, phi at phi_rheo) must NOT
    receive the numpy kappa_h floor; the floor is gated to cells with dS/dr < D.

    The production JAX ``compute_mlt`` is the verified reference: its floored
    output in this state is the ground truth the numpy floor must reproduce.
    Discriminating: with kappah_floor = 10 and a meaningfully active
    f_floor(phi=0.4) ~ 0.5, the UN-gated numpy floor would set kappa_h ~ 5 in
    the stable cell, whereas the gated numpy floor leaves it at the raw (~0)
    MLT value, more than an order of magnitude below the floor and matching
    the JAX reference.
    """
    n_basic = 6
    k = 3  # interior cell; idx 0/1 are tied by the SPIDER CMB copy
    ph = _phase(n_basic, [0.6, 0.6, 0.6, _PHI_MUSH, 0.6, 0.6])
    mesh = _mesh(n_basic)
    params = PhaseParams(**_PARAMS)

    # Convecting (dS/dr < 0) everywhere except a single stable cell at k.
    dSdr_jax = jnp.full(n_basic, -1.0e-6).at[k].set(+1.0e-4)
    kh_jax, _ = compute_mlt(dSdr_jax, ph, mesh, params)

    # Numpy path: reproduce the raw (pre-floor) kappa_h from the JAX run by
    # reading it off the convecting reference where no floor is active is not
    # possible (it is floored there), so drive the numpy floor with the SAME
    # raw kappa_h the JAX path produced in the STABLE cell, where the JAX
    # floor is gated off and kh therefore equals the raw value.
    dSdr_np = np.asarray(dSdr_jax)
    phi_np = np.asarray(ph.melt_fraction)
    kh_raw_np = np.asarray(kh_jax).copy()  # raw == floored in the stable cell
    kh_np = _numpy_floor(kh_raw_np, phi_np, dSdr_np)

    f_floor_k = float(tanh_weight(np.asarray(_PHI_MUSH), _PHI_RHEO, _PHI_WIDTH))
    kh_floor_k = _KAPPAH_FLOOR * f_floor_k  # what the UN-gated floor would impose
    # The floor must be meaningfully active at phi_rheo for the test to bite.
    assert f_floor_k > 0.4
    # Gated numpy floor: stable cell keeps its raw (near-zero) value, NOT the
    # floor, and matches the verified JAX reference at that cell.
    assert float(kh_np[k]) < 0.1 * kh_floor_k, (
        f'stable mushy cell received the numpy floor: kappa_h={float(kh_np[k])} '
        f'vs un-gated floor {kh_floor_k}'
    )
    np.testing.assert_allclose(kh_np[k], float(kh_jax[k]), rtol=1e-12, atol=0.0)


def test_numpy_floor_preserved_in_convecting_mushy_cell_matches_jax():
    """The numpy floor must be PRESERVED where it belongs: a convecting mushy
    cell (dS/dr < 0, phi at phi_rheo) still receives the floor, so MLT does
    not numerically freeze where physical convection is expected.

    Discriminating: with a short mixing length the raw diffusivity is below
    the floor, so the convecting cell's numpy kappa_h is pinned AT the floor
    ``kappah_floor * f_floor`` and matches the verified JAX reference, far
    above the stable cell's ~0 in the companion test.
    """
    n_basic = 6
    k = 3
    ph = _phase(n_basic, [0.6, 0.6, 0.6, _PHI_MUSH, 0.6, 0.6])
    mesh = _mesh(n_basic)
    params = PhaseParams(**_PARAMS)

    dSdr_jax = jnp.full(n_basic, -1.0e-6)  # convecting everywhere, including k
    kh_jax, _ = compute_mlt(dSdr_jax, ph, mesh, params)

    # Reconstruct the numpy raw kappa_h (pre-floor) so the numpy floor is
    # applied to a genuine raw value, not the already-floored JAX output.
    # The raw value is below the floor here (short mixing length), so we take
    # a small sub-floor raw and confirm the floor lifts it to the JAX value.
    dSdr_np = np.asarray(dSdr_jax)
    phi_np = np.asarray(ph.melt_fraction)
    kh_raw_np = np.full(n_basic, 1.0e-3)  # raw MLT << floor in this regime
    kh_np = _numpy_floor(kh_raw_np, phi_np, dSdr_np)

    kh_floor_k = _KAPPAH_FLOOR * float(
        tanh_weight(np.asarray(_PHI_MUSH), _PHI_RHEO, _PHI_WIDTH)
    )
    # Convecting numpy cell is pinned at the floor and equals the JAX value.
    assert float(kh_np[k]) == pytest.approx(kh_floor_k, rel=1e-6), (
        f'convecting mushy cell lost the numpy floor: kappa_h={float(kh_np[k])} '
        f'!= floor {kh_floor_k}'
    )
    np.testing.assert_allclose(kh_np[k], float(kh_jax[k]), rtol=1e-6, atol=0.0)


def test_numpy_floor_gating_is_a_strict_stable_vs_convecting_contrast():
    """Direct contrast on the numpy formula: at the SAME phi and floor,
    flipping a single cell from convecting to stable must drop its kappa_h
    from the floor to its raw ~0. This is the discriminating signature that
    distinguishes the gated numpy floor from an un-gated one (which would give
    the floor in BOTH cases).
    """
    n_basic = 6
    k = 3
    phi_np = np.array([0.6, 0.6, 0.6, _PHI_MUSH, 0.6, 0.6])
    kh_raw = np.full(n_basic, 1.0e-3)  # raw MLT << floor

    kh_conv = _numpy_floor(kh_raw, phi_np, np.full(n_basic, -1.0e-6))
    dSdr_stable = np.full(n_basic, -1.0e-6)
    dSdr_stable[k] = +1.0e-4
    kh_stable = _numpy_floor(kh_raw, phi_np, dSdr_stable)

    kh_floor_k = _KAPPAH_FLOOR * float(
        tanh_weight(np.asarray(_PHI_MUSH), _PHI_RHEO, _PHI_WIDTH)
    )
    # Convecting: at the floor. Stable: collapses to the raw ~0. The contrast
    # is the whole point of the gating; an un-gated floor would make them
    # equal.
    assert float(kh_conv[k]) == pytest.approx(kh_floor_k, rel=1e-6)
    assert float(kh_stable[k]) == pytest.approx(1.0e-3, rel=1e-12)
    assert float(kh_stable[k]) < 0.1 * float(kh_conv[k])


# ---------------------------------------------------------------------------
# End-to-end numpy EntropyState.update floor (needs SPIDER P-S EOS tables).
# ---------------------------------------------------------------------------

needs_eos = pytest.mark.skipif(
    not EOS_DIR.exists(),
    reason=f'SPIDER P-S tables not found at {EOS_DIR}.',
)


def _build_state(eos, *, kappah_floor: float, convective_threshold=_D, rheology=None):
    """Mirror of ``test_entropy_state_branches._build_state`` with the
    kappa_h floor enabled, returning the state plus the mesh."""
    from aragog.eos.entropy_phase import EntropyPhaseEvaluator
    from aragog.solver.entropy_state import EntropyState

    N = 30
    R_cmb, R_surf = 3480e3, 6371e3
    P_cmb, P_surf = 135e9, 1e5

    r_stag = np.linspace(R_cmb, R_surf, N)
    dr = np.diff(r_stag)
    r_basic = np.zeros(N + 1)
    r_basic[0] = R_cmb
    r_basic[-1] = R_surf
    r_basic[1:-1] = 0.5 * (r_stag[:-1] + r_stag[1:])
    P_stag = np.linspace(P_cmb, P_surf, N)
    P_basic = np.interp(r_basic, r_stag, P_stag)

    class _Mesh:
        pass

    class _Sub:
        pass

    mesh = _Mesh()
    mesh.basic = _Sub()
    mesh.staggered = _Sub()
    mesh.basic.radii = r_basic
    mesh.staggered.radii = r_stag
    mesh.basic.area = 4.0 * np.pi * r_basic**2
    mesh.basic.volume = (4.0 / 3.0) * np.pi * np.diff(r_basic**3)
    ml = np.minimum(r_basic - R_cmb, R_surf - r_basic)
    mesh.basic.mixing_length = np.maximum(ml, 1.0)
    mesh.basic.mixing_length_squared = mesh.basic.mixing_length**2
    mesh.basic.mixing_length_cubed = mesh.basic.mixing_length**3
    mesh.basic.pressure = P_basic
    mesh.staggered.pressure = P_stag
    mesh.basic.mass_radii = r_basic
    mesh.staggered.mass_radii = r_stag
    mesh.dxidr = np.ones_like(r_basic)

    def quantity_at_basic_nodes(q):
        q = np.asarray(q).flatten()
        out = np.zeros(N + 1)
        out[0], out[-1] = q[0], q[-1]
        out[1:-1] = 0.5 * (q[:-1] + q[1:])
        return out

    def d_dr_at_basic_nodes(q):
        q = np.asarray(q).flatten()
        out = np.zeros(N + 1)
        out[1:-1] = np.diff(q) / dr
        out[0], out[-1] = out[1], out[-2]
        return out

    mesh.quantity_at_basic_nodes = quantity_at_basic_nodes
    mesh.d_dr_at_basic_nodes = d_dr_at_basic_nodes
    mesh.dr = dr
    mesh.N = N

    phase_stag = EntropyPhaseEvaluator(
        entropy_eos=eos, gravitational_acceleration=10.0, rheology=rheology
    )
    phase_stag.set_pressure(mesh.staggered.pressure)
    phase_basic = EntropyPhaseEvaluator(
        entropy_eos=eos, gravitational_acceleration=10.0, rheology=rheology
    )
    phase_basic.set_pressure(mesh.basic.pressure)

    class _Eval:
        pass

    evaluator = _Eval()
    evaluator.mesh = mesh

    state = EntropyState(
        evaluator=evaluator,
        phase_staggered=phase_stag,
        phase_basic=phase_basic,
        conduction=True,
        convection=True,
        eddy_diffusivity_thermal=1.0,
        kappah_floor=kappah_floor,
        mlt_switch_width=0.0,  # these tests pin the hard switch
        **(
            {}
            if convective_threshold is None
            else {'convective_threshold': convective_threshold}
        ),
    )
    return state, mesh


@needs_eos
def test_numpy_entropy_state_floor_gated_end_to_end():
    """End-to-end numpy MLT floor: a mushy basic cell held at phi ~ phi_rheo
    receives the kappa_h floor only while dS/dr < D, and
    keeps its raw (sub-floor) eddy diffusivity when stably stratified.

    Exercises the real ``EntropyState.update`` numpy floor block via a
    controlled ``dSdr`` argument (gradient-mode), with the cell's melt
    fraction pinned to phi_rheo by placing its staggered entropy at the
    lever-rule midpoint between the EOS solidus and liquidus entropies.

    Discriminating: with kappah_floor = 10 and f_floor(phi_rheo) ~ 0.5, the
    convecting solve floors the basic node at ~5 m^2/s, while the stable solve
    leaves the SAME node at its raw MLT value (orders of magnitude smaller).
    An un-gated floor would floor both, collapsing the contrast.
    """
    eos = entropy_eos_copy(EOS_DIR)
    state, mesh = _build_state(eos, kappah_floor=_KAPPAH_FLOOR)

    # Put the WHOLE staggered profile in the mushy window at phi = phi_rheo so
    # every basic node (an average of adjacent staggered cells) is mushy too.
    S_sol = np.asarray(eos.solidus_entropy(mesh.staggered.pressure)).ravel()
    S_liq = np.asarray(eos.liquidus_entropy(mesh.staggered.pressure)).ravel()
    S0 = S_sol + _PHI_MUSH * (S_liq - S_sol)

    n_basic = mesh.N + 1
    k = 5  # interior basic node, clear of the CMB copy (idx 0<-1)

    # Convecting everywhere: floor active at every mushy basic node.
    state.update(S0, time=0.0, dSdr=np.full(n_basic, -1.0e-6))
    kh_conv = np.asarray(state.eddy_diffusivity).ravel().copy()
    phi_basic = np.asarray(state.phase_basic.melt_fraction()).ravel()

    # Stable at cell k only: floor must switch off there, stay on elsewhere.
    dSdr_stable = np.full(n_basic, -1.0e-6)
    dSdr_stable[k] = +1.0e-4
    state.update(S0, time=0.0, dSdr=dSdr_stable)
    kh_stable = np.asarray(state.eddy_diffusivity).ravel().copy()

    # The basic node must actually be mushy for the phi-modulated floor to
    # bite; otherwise f_floor ~ 0 and the test would not discriminate.
    f_floor_k = float(tanh_weight(phi_basic[k], _PHI_RHEO, _PHI_WIDTH))
    assert 0.2 < phi_basic[k] < 0.95, f'basic node {k} not mushy: phi={phi_basic[k]}'
    assert f_floor_k > 0.1, f'f_floor inactive at node {k}: {f_floor_k}'

    kh_floor_k = _KAPPAH_FLOOR * f_floor_k
    # Convecting: pinned at (or above) the phi-modulated floor.
    assert kh_conv[k] >= kh_floor_k * (1.0 - 1e-9), (
        f'convecting mushy node lost the floor: kappa_h={kh_conv[k]} < floor {kh_floor_k}'
    )
    # Stable: floor gated off, node sits well below the floor it would
    # otherwise receive. This is the gated-vs-ungated discriminator.
    assert kh_stable[k] < 0.1 * kh_floor_k, (
        f'stable mushy node still received the floor: kappa_h={kh_stable[k]} '
        f'vs floor {kh_floor_k}'
    )
    assert kh_stable[k] < 0.1 * kh_conv[k]


# Basic-node entropy gradients [J/kg/K/m] across D = 1e-6, set at nodes 5 to 12.
_DSDR_D = [-1.0e-4, -1.0e-7, -1.0e-31, 0.0, 1.0e-31, 5.0e-7, 2.0e-6, 1.0e-4]


def _update_with_gradients(values, start=5, *, phi=_PHI_MUSH, mixing=False, **state_kwargs):
    """Run ``EntropyState.update`` on a mush at melt fraction ``phi`` with dS/dr equal to
    ``values`` from node ``start`` and -1e-6 elsewhere."""
    eos = entropy_eos_copy(EOS_DIR)
    state, mesh = _build_state(eos, **state_kwargs)
    state._mixing = mixing
    S_sol = np.asarray(eos.solidus_entropy(mesh.staggered.pressure)).ravel()
    S_liq = np.asarray(eos.liquidus_entropy(mesh.staggered.pressure)).ravel()
    dSdr = np.full(mesh.N + 1, -1.0e-6)
    dSdr[start : start + len(values)] = values
    state.update(S_sol + phi * (S_liq - S_sol), time=0.0, dSdr=dSdr)
    return state, mesh, dSdr


def _update_across_threshold(convective_threshold: float):
    """``_DSDR_D`` at nodes 5 to 12 of a phi_rheo mush with the floor on."""
    return _update_with_gradients(
        _DSDR_D, kappah_floor=_KAPPAH_FLOOR, convective_threshold=convective_threshold
    )


@needs_eos
def test_numpy_zero_threshold_is_the_sign_switch():
    """D = 0 gives the kappa_h and heat flux of the dS/dr < 0 switch, including
    the nodes at dS/dr = 0 and +-1e-31; D = 1e-6 does not.

    The reference applies the floor by hand to the run without the floor, only
    where dS/dr < 0, so it does not depend on the EOS table set.
    """
    state, _, dSdr = _update_across_threshold(0.0)
    raw, _, _ = _update_with_gradients(_DSDR_D, kappah_floor=0.0, convective_threshold=0.0)
    kh_raw = np.asarray(raw.eddy_diffusivity).ravel()
    phi = np.asarray(state.phase_basic.melt_fraction()).ravel()
    floor = _KAPPAH_FLOOR * tanh_weight(phi, _PHI_RHEO, _PHI_WIDTH)
    kh_ref = np.where(dSdr < 0.0, np.maximum(kh_raw, floor), kh_raw)
    rho_t = (
        np.asarray(state.phase_basic.density()).ravel()
        * np.asarray(state.phase_basic.temperature()).ravel()
    )
    hf_ref = raw.heat_flux - rho_t * (kh_ref - kh_raw) * dSdr
    assert kh_ref[7] == floor[7] > 1.0 and np.all(kh_ref[8:13] < 1.0e-12)
    # Table-independent anchor: at dS/dr = 0 the drive is 5e-31 and the viscous branch sets kappa_h.
    pb, n = raw.phase_basic, dSdr.size
    g, a, t, cp, nu = (
        (np.asarray(f()) * np.ones(n))[8]
        for f in (pb.gravitational_acceleration, pb.thermal_expansivity, pb.temperature,
                  pb.heat_capacity, pb.kinematic_viscosity)
    )  # fmt: skip
    ml = np.asarray(raw._mixing_length).ravel()[8]
    assert dSdr[8] == 0.0 and kh_raw[8] == pytest.approx(
        g * a * t * 5e-31 / cp * ml**4 / (18 * nu), rel=1e-12, abs=0
    )
    np.testing.assert_allclose(state.eddy_diffusivity[5:13], kh_ref[5:13], rtol=1e-12, atol=0)
    np.testing.assert_allclose(state.heat_flux[5:13], hf_ref[5:13], rtol=1e-12, atol=0)
    state_d, _, _ = _update_across_threshold(_D)
    # The node at +5e-7 gets the floor only: no chemical diffusivity, a small downward flux.
    assert 0.0 < state_d.eddy_diffusivity[10] <= _KAPPAH_FLOOR and state_d._kappac[10] == 0.0
    assert state_d.heat_flux[10] < 0.0


@needs_eos
@pytest.mark.parametrize('phi', [0.0, _PHI_MUSH, 1.0])
@pytest.mark.parametrize('D', [None, _D, 3.0e-6])
def test_numpy_matches_jax_across_threshold(D, phi):
    """The numpy and JAX thermal and chemical eddy diffusivities agree on every
    node, from dS/dr = -1e-4 through 0 and +0.5 D to +1e-4, in a solid, a mush and
    a liquid, at the default D (None: no argument, 0) and two D > 0, except for the
    residual numpy drive at 0 <= dS/dr < 1e-22."""
    state, mesh, dSdr = _update_with_gradients(
        _DSDR_D, phi=phi, kappah_floor=_KAPPAH_FLOOR, convective_threshold=D
    )
    pb = state.phase_basic
    n = dSdr.size

    def col(f):
        return jnp.asarray(np.asarray(f()).ravel())

    props = PhaseProperties(
        temperature=col(pb.temperature),
        density=col(pb.density),
        heat_capacity=col(pb.heat_capacity),
        thermal_expansivity=col(pb.thermal_expansivity),
        dTdPs=jnp.zeros(n),
        melt_fraction=col(pb.melt_fraction),
        viscosity=jnp.ones(n),
        kinematic_viscosity=col(pb.kinematic_viscosity),
        thermal_conductivity=jnp.ones(n),
        latent_heat=jnp.ones(n),
        capacitance=jnp.ones(n),
    )
    jmesh = _mesh(n, ml=jnp.asarray(mesh.basic.mixing_length), gravity=10.0)
    params = PhaseParams(
        kappah_floor=_KAPPAH_FLOOR,
        phi_rheo=float(pb._phi_rheo),
        phi_width=float(pb._phi_width),
        eddy_diff_thermal=1.0,
        mlt_switch_width=0.0,
        **({} if D is None else {'convective_threshold': D}),
    )
    assert state._convective_threshold == params.convective_threshold == (D or 0.0)
    kh_jax, kc_jax = compute_mlt(jnp.asarray(dSdr), props, jmesh, params)
    # At 0 <= dS/dr < 1e-22 the numpy drive keeps up to 5e-31 (JAX: 0): a kappa_c (and at D = 0 a
    # kappa_h) of about 3e-29 (solid), 1.5e-18 (mush) and 1.7e-7 (liquid) m^2/s with these tables.
    bound = {0.0: 1.0e-26, _PHI_MUSH: 1.0e-16, 1.0: 1.0e-6}[phi]
    res = (dSdr >= 0.0) & (dSdr < 1.0e-22)
    kh_np, kh_jax, kc_jax = state.eddy_diffusivity, np.asarray(kh_jax), np.asarray(kc_jax)
    exact = ~res if D is None else np.ones_like(res)  # D > 0 floors the residual nodes
    np.testing.assert_allclose(kh_np[exact], kh_jax[exact], rtol=1e-10, atol=0)
    assert np.all(np.abs(kh_np[res] - kh_jax[res]) < bound)
    np.testing.assert_allclose(state._kappac[~res], kc_jax[~res], rtol=1e-10, atol=0)
    assert np.all(kc_jax[res] == 0.0) and np.all(state._kappac[res] < bound)


@needs_eos
@pytest.mark.parametrize('cmb', [-1.0e-6, 1.0e-4])
def test_numpy_cmb_node_takes_the_mixing_length_of_node_1_and_its_own_floor(cmb):
    """The CMB node takes the mixing-length kappa_h of node 1 or the floor of node 0 under
    its own mask (dS/dr[0] < D), whichever is larger, across node 1 at 0 and D, for a
    convective and a stable CMB gradient; jconv[0] uses that value."""
    D = _D
    kh1 = []
    for x in (-1.0e-300, 0.0, np.nextafter(D, 0.0), D):
        state, _, dSdr = _update_with_gradients([cmb, x], start=0, kappah_floor=_KAPPAH_FLOOR)
        kh = state.eddy_diffusivity
        pb = state.phase_basic
        rho_t = np.asarray(pb.density()).ravel() * np.asarray(pb.temperature()).ravel()
        phi_0 = float(np.asarray(pb.melt_fraction()).ravel()[0])
        floor_0 = _KAPPAH_FLOOR * float(tanh_weight(phi_0, _PHI_RHEO, _PHI_WIDTH)) * (cmb < D)
        # Node 1 is on its floor only in the band 0 <= dS/dr < D; there the mixing-length part is 0.
        kh_mlt_1 = kh[1] if x < 0.0 else 0.0
        if x < 0.0:  # the drive of D keeps node 1 above its floor, so kh[1] is kh_mlt[1]
            assert kh[1] > _KAPPAH_FLOOR
        # 0 and the band keep the numpy drive of x ~ 0 at node 1 (below 1e-18 m^2/s here).
        assert kh[0] == pytest.approx(max(kh_mlt_1, floor_0), rel=1e-12, abs=1.0e-12)
        assert state.jconv[0] == pytest.approx(rho_t[0] * kh[0] * -dSdr[0], rel=1e-12)
        kh1.append(kh[1])
    assert kh1[0] > kh1[1] == kh1[2] > 0.0 == kh1[3]


@needs_eos
@pytest.mark.parametrize('cmb', [-1.0e-4, -1.0e-31, 1.0e-31, 1.0e-4])
@pytest.mark.parametrize('x', [-1.0e-4, -1.0e-31, 0.0, 1.0e-4])
def test_numpy_cmb_node_without_floor_is_the_copy_of_node_1(cmb, x):
    """With ``kappah_floor = 0`` the CMB node equals node 1 bit for bit on the numpy path (the
    SPIDER rule), whatever the gradients of nodes 0 and 1."""
    state, _, _ = _update_with_gradients([cmb, x], start=0, kappah_floor=0.0)
    assert state.eddy_diffusivity[0] == state.eddy_diffusivity[1]


@needs_eos
def test_numpy_cmb_node_floor_steps_where_the_cmb_gradient_crosses_d():
    """With D > 0 and node 1 stable, the CMB node holds its own floor just below
    dS/dr[0] = D and loses it at D, as on the JAX path."""
    D = _D
    kh0 = []
    for g0 in (np.nextafter(D, 0.0), D):
        state, _, _ = _update_with_gradients([g0, 1.0e-4], start=0, kappah_floor=_KAPPAH_FLOOR)
        phi_0 = float(np.asarray(state.phase_basic.melt_fraction()).ravel()[0])
        kh0.append(
            (
                state.eddy_diffusivity[0],
                _KAPPAH_FLOOR * float(tanh_weight(phi_0, _PHI_RHEO, _PHI_WIDTH)),
            )
        )
    assert kh0[0][0] == pytest.approx(kh0[0][1], rel=1e-12) and kh0[0][1] > 1.0
    assert kh0[1][0] < 1.0e-12  # node 1 stable: only the residual numpy drive remains


@needs_eos
def test_numpy_threshold_is_strict_at_D():
    """On the numpy path a node just below D gets the floor only and nodes at D and
    just above get nothing; ``EntropyState`` rejects a negative D."""
    D = _D
    x = [np.nextafter(D, 0.0), D, np.nextafter(D, 1.0)]
    state, _, _ = _update_with_gradients(x, kappah_floor=_KAPPAH_FLOOR)
    assert 0.0 < state.eddy_diffusivity[5] <= _KAPPAH_FLOOR and state._kappac[5] == 0.0
    assert state.eddy_diffusivity[6] == 0.0 and state.eddy_diffusivity[7] == 0.0
    assert state._kappac[6] == 0.0
    with pytest.raises(ValueError, match='convective_threshold'):
        _build_state(
            entropy_eos_copy(EOS_DIR), kappah_floor=_KAPPAH_FLOOR, convective_threshold=-1.0e-6
        )


@needs_eos
def test_numpy_band_has_no_mixing_length_flux():
    """Without the floor, no node with 0 <= dS/dr < D has an eddy diffusivity, a
    convective flux or a mixing flux on the numpy path, while the mixing flux of the
    mush just below 0 is large and downward. The melt fraction rises by 0.01 from the
    base to the top, so every face has a melt-fraction gradient."""
    x = [-1.0e-300, 0.0, 1.0e-31, 5.0e-7, np.nextafter(_D, 0.0)]
    mesh = _build_state(entropy_eos_copy(EOS_DIR), kappah_floor=0.0)[1]
    r = np.asarray(mesh.staggered.radii).ravel()
    phi = _PHI_MUSH + 0.01 * (r - r.mean()) / (r.max() - r.min())
    state, _, _ = _update_with_gradients(x, 4, phi=phi, mixing=True, kappah_floor=0.0)
    # 0 and +1e-31 keep the numpy drive of x ~ 0 (below 1e-18 m^2/s here); the rest is exactly 0.
    assert np.all(state.eddy_diffusivity[5:9] < 1.0e-12) and np.all(
        state._kappac[5:9] < 1.0e-12
    )
    assert np.all(state.eddy_diffusivity[7:9] == 0.0) and np.all(state.jconv[7:9] == 0.0)
    assert state.eddy_diffusivity[3] > 1.0e3
    jmix = np.asarray(state._jmix_heat)
    assert jmix[4] < -1.0e7 and jmix[9] < -1.0e7 and np.all(np.abs(jmix[5:9]) < 1.0e-6)


@needs_eos
@pytest.mark.parametrize('phi', [0.4, 0.95])
def test_numpy_convective_flux_never_runs_up_a_stable_gradient(phi):
    """Across dS/dr from -1e-4 through 0 and D to 1e-4, with the mixing flux on, the
    convective flux is upward only where dS/dr < 0, and a downward convective flux
    (the floor band) stays below rho*T*kappah_floor*D."""
    D = _D
    x = np.array([-1e-4, -1e-6, -1e-9, 0.0, 1e-9, 5e-7, np.nextafter(D, 0.0), D, 1e-4])
    state, _, _ = _update_with_gradients(x, phi=phi, mixing=True, kappah_floor=_KAPPAH_FLOOR)
    jconv = np.asarray(state.jconv)[5 : 5 + x.size]
    rho_T = (state.phase_basic.density() * state.phase_basic.temperature()).ravel()
    bound = rho_T[5 : 5 + x.size] * _KAPPAH_FLOOR * D
    assert np.all(jconv[x < 0] > 0.0)
    assert np.all(jconv[x >= 0] <= 0.0)
    assert np.all(np.abs(jconv[x >= 0]) <= bound[x >= 0])
    assert np.abs(jconv[5]) > 0.1 * bound[5]  # the band node at 5e-7 carries the floor flux


@needs_eos
@pytest.mark.physics_invariant
def test_numpy_floor_with_rheology_on_is_the_zero_anchored_weight_at_a_mushy_node():
    """With the solid rheology on, a convecting mushy node at phi ~ 0.2 whose raw eddy
    diffusivity lies far below the floor takes kappa_h = kappah_floor * w(phi), with w the
    tanh ramp rescaled to w(0) = 0 and w(1) = 1.

    Discriminating: the plain tanh ramp gives a floor 7 % higher at this phi, and a zero
    floor leaves the raw value, more than four orders of magnitude lower.
    """
    from aragog.rheology import SolidRheologyParams

    eos = entropy_eos_copy(EOS_DIR)
    state, mesh = _build_state(
        eos, kappah_floor=_KAPPAH_FLOOR, rheology=SolidRheologyParams(enabled=True)
    )
    S_sol = np.asarray(eos.solidus_entropy(mesh.staggered.pressure)).ravel()
    S_liq = np.asarray(eos.liquidus_entropy(mesh.staggered.pressure)).ravel()
    S0 = S_sol + 0.2 * (S_liq - S_sol)
    dSdr = np.full(mesh.N + 1, -1.0e-6)
    k = 5
    state.update(S0, time=0.0, dSdr=dSdr)
    kh = float(np.asarray(state.eddy_diffusivity).ravel()[k])
    phi_k = float(np.asarray(state.phase_basic.melt_fraction()).ravel()[k])

    state._kappah_floor = 0.0
    state.update(S0, time=0.0, dSdr=dSdr)
    kh_raw = float(np.asarray(state.eddy_diffusivity).ravel()[k])

    def ramp(x):
        return 0.5 * (1.0 + np.tanh((x - _PHI_RHEO) / _PHI_WIDTH))

    w_hand = (ramp(phi_k) - ramp(0.0)) / (ramp(1.0) - ramp(0.0))
    assert phi_k == pytest.approx(0.2, abs=1.0e-3)
    assert kh_raw < 1.0e-3 * _KAPPAH_FLOOR * w_hand
    assert kh == pytest.approx(_KAPPAH_FLOOR * w_hand, rel=1.0e-12)
    assert abs(kh - _KAPPAH_FLOOR * ramp(phi_k)) > 0.05 * kh


def _top_kappa_h(monkeypatch, *, kappah_floor: float, w: float, held: bool) -> float:
    """kappa_h of the top node of a phi_rheo mush at dS/dr = -1e-6, with the surface held
    at its temperature or not; the gradient match at the surface is switched off."""
    from aragog.solver.entropy_state import EntropyState

    monkeypatch.setattr(EntropyState, '_match_surface_gradient', lambda self: None)
    eos = entropy_eos_copy(EOS_DIR)
    state, mesh = _build_state(eos, kappah_floor=kappah_floor, convective_threshold=0.0)
    state._mlt_switch_width = w
    S_sol = np.asarray(eos.solidus_entropy(mesh.staggered.pressure)).ravel()
    S_liq = np.asarray(eos.liquidus_entropy(mesh.staggered.pressure)).ravel()
    S = S_sol + _PHI_MUSH * (S_liq - S_sol)
    if held:
        state._surface_temperature_bc = (float(S[-1]), 1500.0, 1.0)
    state.update(S, time=0.0, dSdr=np.full(mesh.N + 1, -1.0e-6))
    return float(state.eddy_diffusivity[-1])


@needs_eos
@pytest.mark.parametrize('w', [0.0, 1.0e-8], ids=['hard', 'smooth'])
def test_numpy_surface_held_at_its_temperature_has_no_floor(monkeypatch, w):
    """A surface held at its temperature keeps the mixing-length kappa_h of the top node at
    both switch laws; without that condition the floor raises it."""
    kh = _top_kappa_h(monkeypatch, kappah_floor=_KAPPAH_FLOOR, w=w, held=True)
    assert kh == _top_kappa_h(monkeypatch, kappah_floor=0.0, w=w, held=True)
    assert _top_kappa_h(monkeypatch, kappah_floor=_KAPPAH_FLOOR, w=w, held=False) > 10.0 * kh
