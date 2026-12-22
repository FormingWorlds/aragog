"""Eddy diffusivity at the CMB basic node.

With inner boundary condition 1 the CMB node takes the law of its own face gradient,
``max(kh_mlt[0], kh_floor[0])``, as every other node; with 2 and 3 it takes
``max(kh_mlt[1], kh_floor[0])``. These tests check the CMB flux where node 1 changes sign over a stable CMB gradient,
the rule on random states (NumPy and JAX), and that a diffusivity fault inside a solve reaches
the caller.

Module under test: ``aragog.solver.entropy_state`` (``EntropyState.update``) and
``aragog.jax.phase.compute_mlt``.

Testing standards: ../docs/How-to/build_tests.md. Physics context:
../docs/Explanations/heat_transport.md.
"""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
import pytest

from aragog.config.energy import MLT_SWITCH_WIDTH_DEFAULT as _W
from aragog.jax.phase import PhaseParams, PhaseProperties, compute_mlt
from aragog.solver.entropy_state import MLTDiffusivityError
from aragog.utilities import tanh_weight
from tests.conftest import EOS_DIR, entropy_eos_copy
from tests.test_entropy_state_kappah_floor_mask import (
    _KAPPAH_FLOOR,
    _PHI_MUSH,
    _PHI_RHEO,
    _PHI_WIDTH,
    _build_state,
    _mesh,
)

hypothesis = pytest.importorskip('hypothesis')
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(240, method='signal')]

needs_eos = pytest.mark.skipif(
    not EOS_DIR.exists(), reason=f'SPIDER P-S tables not found at {EOS_DIR}.'
)

# Stable CMB gradient of the case 38 call start that the ledger refused [J/kg/K/m].
_CMB_STABLE = 2.36e-5


@functools.lru_cache(maxsize=1)
def _eos():
    return entropy_eos_copy(EOS_DIR)


def _state(kappah_floor=_KAPPAH_FLOOR, D=0.0, mixing_length=None):
    """A 30-cell mush state; ``mixing_length`` replaces the nearest-boundary length."""
    state, mesh = _build_state(_eos(), kappah_floor=kappah_floor, convective_threshold=D)
    if mixing_length is not None:
        ml = np.full(mesh.N + 1, float(mixing_length))
        state._mixing_length, state._mixing_length_sq, state._mixing_length_cu = (
            ml,
            ml**2,
            ml**3,
        )
    return state, mesh


def _update(state, mesh, dsdr_head, phi_stag):
    """``EntropyState.update`` with dS/dr[:len(dsdr_head)] set and -1e-6 above."""
    S_sol = np.asarray(_eos().solidus_entropy(mesh.staggered.pressure)).ravel()
    S_liq = np.asarray(_eos().liquidus_entropy(mesh.staggered.pressure)).ravel()
    dSdr = np.full(mesh.N + 1, -1.0e-6)
    dSdr[: len(dsdr_head)] = dsdr_head
    state.update(S_sol + np.asarray(phi_stag) * (S_liq - S_sol), time=0.0, dSdr=dSdr)
    return dSdr


def _basic(state, name):
    return np.asarray(getattr(state.phase_basic, name)()).ravel()


def _mlt_inputs(state):
    """Return JAX material properties and geometry for a direct state at 10 m/s²."""
    n = state._dSdr.size
    props = PhaseProperties(
        temperature=jnp.asarray(_basic(state, 'temperature')),
        density=jnp.asarray(_basic(state, 'density')),
        heat_capacity=jnp.asarray(_basic(state, 'heat_capacity')),
        thermal_expansivity=jnp.asarray(_basic(state, 'thermal_expansivity')),
        dTdPs=jnp.zeros(n),
        melt_fraction=jnp.asarray(_basic(state, 'melt_fraction')),
        viscosity=jnp.ones(n),
        kinematic_viscosity=jnp.asarray(_basic(state, 'kinematic_viscosity')),
        thermal_conductivity=jnp.ones(n),
        latent_heat=jnp.ones(n),
        capacitance=jnp.ones(n),
    )
    jmesh = _mesh(n, ml=jnp.asarray(state._mixing_length), gravity=10.0)
    return props, jmesh


def _jax_twin(state, mesh, dSdr, kappah_floor, D, edt=1.0, node_1=False, w=0.0):
    """JAX ``compute_mlt`` on the basic-node properties of ``state``."""
    props, jmesh = _mlt_inputs(state)

    def run(floor):
        params = PhaseParams(
            kappah_floor=floor,
            phi_rheo=_PHI_RHEO,
            phi_width=_PHI_WIDTH,
            eddy_diff_thermal=edt,
            convective_threshold=D,
            mlt_switch_width=w,
            cmb_from_node_1=node_1,
        )
        kh = compute_mlt(jnp.asarray(dSdr), props, jmesh, params)[0]
        return np.asarray(kh)

    return run(kappah_floor), run(0.0)


# ---------------------------------------------------------------------------
# V1: continuity across S1 = S0 over a stable CMB gradient (node 1 on its floor)
# ---------------------------------------------------------------------------


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('node_1', [False, True], ids=['inner BC 1', 'inner BC 2 and 3'])
@pytest.mark.parametrize('mixing_length', [None, 1.0e5], ids=['nearest', 'constant'])
def test_cmb_flux_is_continuous_where_node_1_changes_sign(mixing_length, node_1):
    """Over a stable CMB gradient, the CMB flux is the same on both sides of
    dS/dr[1] = 0, on the NumPy and the JAX path; jconv[0] is -rho T kh_mlt dS/dr[0] with
    kh_mlt of node 0 (inner BC 1) or of node 1 (inner BC 2 and 3), and the total flux at node 0
    is the conductive law (Bower et al. 2018 Eq. 11) plus it.

    Discriminating: if node 0 copies the floored value of node 1, node 1 on the
    S1 < S0 side carries its floor (about 5 m^2/s) and the CMB flux jumps by
    rho T kappah_floor f(phi_1) dS/dr[0], about -2.9e3 W m^-2 in this state, against a
    total CMB flux of 7e-4 W m^-2. With inner BC 1 the flux does not depend on node 1, so the
    sides agree exactly. With inner BC 2 and 3, at steps of S1 - S0 = +-1e-9 and +-1e-12
    J/kg/K the difference between the sides must shrink with the step (the mixing-length part
    of node 1 is linear in its gradient here), and at +-1e-17 J/kg/K it is below 1e-6 of the
    flux.
    """
    d_flux, jump_main = {}, {}
    for step in (1.0e-9, 1.0e-12, 1.0e-17):
        flux = {}
        for side in (-1.0, 1.0):
            state, mesh = _state(mixing_length=mixing_length)
            state._cmb_from_node_1 = node_1
            g1 = side * step / mesh.dr[0]
            dSdr = _update(state, mesh, [_CMB_STABLE, g1], [_PHI_MUSH] * mesh.N)
            rho_t = _basic(state, 'density') * _basic(state, 'temperature')
            k = _basic(state, 'thermal_conductivity')
            cp = _basic(state, 'heat_capacity')
            dtdps = _basic(state, 'dTdPs')
            jcond_0 = -k[0] * (_basic(state, 'temperature')[0] / cp[0] * dSdr[0]) - k[0] * (
                dtdps[0] * state._dP_dr_basic[0]
            )
            kh_jax, kh_mlt_jax = _jax_twin(state, mesh, dSdr, _KAPPAH_FLOOR, 0.0, node_1=node_1)
            jconv_0 = -rho_t[0] * float(kh_mlt_jax[0]) * dSdr[0]
            assert state.jconv[0] == pytest.approx(jconv_0, rel=1e-12, abs=1.0e-12)
            assert state.jcond[0] == pytest.approx(jcond_0, rel=1e-12)
            assert state.heat_flux[0] == pytest.approx(jcond_0 + jconv_0, rel=1e-12)
            assert float(kh_jax[0]) == pytest.approx(
                state.eddy_diffusivity[0],
                rel=1e-10,
                abs=1.0e-25,  # numpy residual drive
            )
            if side < 0:
                assert state.eddy_diffusivity[1] > 0.1 * _KAPPAH_FLOOR  # node 1 on its floor
                jump_main[step] = rho_t[0] * state.eddy_diffusivity[1] * dSdr[0]
            flux[side] = state.heat_flux[0]
        d_flux[step] = abs(flux[-1.0] - flux[1.0])
        assert jump_main[step] > 1.0e3 and d_flux[step] < 1.0e-5 * jump_main[step]
    if node_1:
        assert d_flux[1.0e-9] > 100.0 * d_flux[1.0e-12]
    else:
        assert all(d == 0.0 for d in d_flux.values()), d_flux
    assert d_flux[1.0e-17] < 1.0e-6 * abs(flux[1.0]) and abs(flux[1.0]) > 1.0e-5


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_cmb_flux_across_s1_equal_s0(validation_plot):
    """Over a stable CMB gradient, the CMB flux across S1 - S0 from -1e-6 to 1e-6 J/kg/K
    has no step at S1 = S0, while the flux of the copy rule (the CMB node copies the floored
    value of node 1) steps there by about 2.9e3 W m^-2."""
    steps = np.r_[-np.logspace(-6, -14, 9), np.logspace(-14, -6, 9)]
    flux, copied = [], []
    for d in steps:
        state, mesh = _state()
        dSdr = _update(state, mesh, [_CMB_STABLE, d / mesh.dr[0]], [_PHI_MUSH] * mesh.N)
        rho_t = _basic(state, 'density')[0] * _basic(state, 'temperature')[0]
        flux.append(state.heat_flux[0])
        copied.append(state.jcond[0] - rho_t * state.eddy_diffusivity[1] * dSdr[0])
    flux, copied = np.array(flux), np.array(copied)
    side = steps < 0
    jump = copied[~side][0] - copied[side][-1]
    assert jump > 1.0e3 and abs(flux[side][-1] - flux[~side][0]) < 1.0e-10 * jump

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(steps, copied, 's', ms=4, mfc='none', color='C1', label='copy rule')
        ax.plot(steps, flux, 'o', ms=3, color='C0', label='CMB node rule')
        ax.set_xscale('symlog', linthresh=1.0e-14)
        ax.set_yscale('symlog', linthresh=1.0e-3)
        ticks = [-1.0e-6, -1.0e-10, 0.0, 1.0e-10, 1.0e-6]
        labels = ['$-10^{-6}$', '$-10^{-10}$', '0', '$10^{-10}$', '$10^{-6}$']
        ax.set_xticks(ticks, labels)
        ax.set(xlabel='$S_1 - S_0$ [J kg$^{-1}$ K$^{-1}$]', ylabel='CMB heat flux [W m$^{-2}$]')
        ax.legend(fontsize=8, loc='center right')
        fig.tight_layout()
        return fig

    validation_plot(figure, 'cmb_eddy_flux_continuity')


# ---------------------------------------------------------------------------
# V3: the rule on random states, NumPy == JAX
# ---------------------------------------------------------------------------


def _signed(mag_lo=-12.0, mag_hi=-2.0):
    return st.tuples(st.sampled_from([-1.0, 1.0]), st.floats(mag_lo, mag_hi)).map(
        lambda t: t[0] * 10.0 ** t[1]
    )


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@settings(max_examples=300, deadline=None, derandomize=True)
@given(
    g0=_signed(),
    g1=_signed(),
    phi0=st.floats(0.0, 1.0),
    phi1=st.floats(0.0, 1.0),
    D=st.one_of(st.just(0.0), st.floats(-9.0, -5.0).map(lambda e: 10.0**e)),
    edt=st.one_of(st.just(1.0), st.floats(-1.0, 3.0).map(lambda e: -(10.0**e))),
    kappah_floor=st.one_of(st.just(0.0), st.floats(0.1, 100.0)),
    node_1=st.booleans(),
)
def test_cmb_rule_holds_on_random_states(g0, g1, phi0, phi1, D, edt, kappah_floor, node_1):
    """kh[0] = max(kh_mlt[i], kappah_floor f(phi_0) [dS/dr[0] < D]) with i = 0 (inner BC 1) or
    i = 1 (inner BC 2 and 3) on random CMB gradients, melt fractions, thresholds, diffusivity
    modes and floors; NumPy == JAX."""
    state, mesh = _state(kappah_floor=kappah_floor, D=D)
    state._eddy_diff_thermal = edt
    state._cmb_from_node_1 = node_1
    phi_stag = np.full(mesh.N, _PHI_MUSH)
    phi_stag[0], phi_stag[1] = phi0, phi1
    dSdr = _update(state, mesh, [g0, g1], phi_stag)
    kh_jax, kh_mlt_jax = _jax_twin(state, mesh, dSdr, kappah_floor, D, edt=edt, node_1=node_1)
    phi_b0 = float(_basic(state, 'melt_fraction')[0])
    floor_0 = kappah_floor * float(tanh_weight(phi_b0, _PHI_RHEO, _PHI_WIDTH)) * (g0 < D)
    expect = max(float(kh_mlt_jax[int(node_1)]), floor_0)
    assert float(kh_jax[0]) == pytest.approx(expect, rel=1e-12, abs=0.0)
    assert state.eddy_diffusivity[0] == pytest.approx(float(kh_jax[0]), rel=1e-10, abs=1e-30)


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_cmb_node_takes_the_raw_node_1_value_under_the_onset_law():
    """Default switch width, a stable CMB face and node 1 at dS/dr = -w, where the floor exceeds
    the mixing-length value: with inner BC 2 and 3 the CMB node takes the raw kappa_h of node 1
    (0.19 m^2/s here), not its floored value (5.0 m^2/s), in NumPy and JAX."""
    state, mesh = _state(kappah_floor=_KAPPAH_FLOOR, D=0.0)
    state._mlt_switch_width, state._cmb_from_node_1 = _W, True
    dSdr = _update(state, mesh, [1.0e-6, -_W], np.full(mesh.N, _PHI_MUSH))
    kh = np.ravel(state.eddy_diffusivity)
    kh_jax, kh_raw = _jax_twin(state, mesh, dSdr, _KAPPAH_FLOOR, 0.0, node_1=True, w=_W)
    assert 0.0 < 20.0 * kh_raw[1] < kh[1]
    assert kh[0] == pytest.approx(float(kh_raw[1]), rel=1e-10)
    assert float(kh_jax[0]) == pytest.approx(float(kh_raw[1]), rel=1e-12)


@needs_eos
@pytest.mark.parametrize('inner_bc', [4, 5])
def test_an_inner_bc_other_than_2_and_3_set_after_parsing_keeps_the_own_rule(inner_bc):
    """The CMB node takes the rule of node 1 for inner BC 2 and 3 only, also for a value set on
    the parameters after parsing."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_integration import _build_parameters

    params = _build_parameters(inner_boundary_condition=3)
    params.boundary_conditions.inner_boundary_condition = inner_bc
    s = EntropySolver(params, entropy_eos=_eos())
    s.initialize()
    assert s.state._cmb_from_node_1 is False


@pytest.mark.parametrize('inner_bc', [1, 2, 3, 4, 5])
def test_phase_params_select_the_cmb_rule_from_the_inner_boundary_condition(inner_bc):
    """``PhaseParams.from_parameters`` takes the rule of node 1 for inner BC 2 and 3 only, and an
    explicit ``cmb_from_node_1`` overrides it."""
    from tests.test_entropy_solver_integration import _build_parameters

    params = _build_parameters(inner_boundary_condition=3)
    params.boundary_conditions.inner_boundary_condition = inner_bc
    assert PhaseParams.from_parameters(params).cmb_from_node_1 is (inner_bc in (2, 3))
    for value in (False, True):
        assert (
            PhaseParams.from_parameters(params, cmb_from_node_1=value).cmb_from_node_1 is value
        )


def test_phase_params_without_the_cmb_flag_keep_the_cmb_node_law():
    """A ``PhaseParams`` built without ``cmb_from_node_1``, as PROTEUS builds it, gives a stable
    CMB node below an unstable node 1 no eddy diffusivity; the flag gives it node 1's value."""
    from tests.test_jax_kappah_floor_mask import _phase

    n = 8
    x = jnp.full(n, -1.0e-6).at[0].set(1.0e-4)
    kh = [
        np.asarray(
            compute_mlt(
                x, _phase(n, np.full(n, 0.35)), _mesh(n), PhaseParams(kappah_floor=0.0, **kw)
            )[0]
        )
        for kw in ({}, {'cmb_from_node_1': True})
    ]
    assert kh[0][0] == 0.0 < kh[0][1] == kh[1][0]


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('inner_bc', [1, 2, 3])
def test_the_solver_sets_the_cmb_rule_from_the_inner_boundary_condition(inner_bc):
    """On a strongly unstable profile of the 15-node test solver, the CMB node takes kappa_h of
    node 1 with inner_boundary_condition 2 and 3, and with 1 the law of its own gradient (its
    floor, as nearest_boundary gives it the mixing length 0). With 3 the solver keeps the CMB
    flux of node 0: the NumPy and the JAX right-hand side both give the flux that
    ``compute_fluxes`` has at node 0 before any boundary condition. The law of node 0 in JAX
    would lower that flux by a factor of about 260, and a radial copy of the entropy gradient
    would change it by 9.7e-4. JAX ``compute_fluxes`` with ``PhaseParams.from_parameters``
    gives the NumPy kappa_h of node 0 for each of the 3 conditions."""
    import jax.numpy as jnp

    from aragog.jax.phase import MeshArrays, PhaseParams, compute_fluxes
    from aragog.jax.solver import BoundaryParams, _dSdt_parts, _no_radio
    from aragog.solver.entropy_solver import EntropySolver
    from tests.conftest import entropy_eos_jax
    from tests.test_cmb_closure_ledger import _profile
    from tests.test_entropy_solver_integration import _build_parameters

    value = 4000.0 if inner_bc == 3 else 0.0
    params = _build_parameters(
        core_bc='quasi_steady',
        n_nodes=15,
        inner_boundary_condition=inner_bc,
        inner_boundary_value=value,
        solver_method='cvode',
    )
    s = EntropySolver(params, entropy_eos=_eos())
    s.initialize()
    s.set_initial_entropy(_profile(s, _eos(), 0.9))
    S = np.asarray(s._S0, dtype=float).mean() - 20.0 * np.arange(s._n_stag)
    s._dSdt_single(0.0, S)
    kh = np.ravel(s.state.eddy_diffusivity)
    assert s.state._cmb_from_node_1 is (inner_bc in (2, 3))
    if inner_bc == 1:
        assert kh[0] < 1.0e-2 * kh[1]
    else:
        assert kh[0] == kh[1] > 1.0e3
    mesh_jax = MeshArrays.from_numpy_mesh(s.evaluator.mesh)
    out = compute_fluxes(
        jnp.asarray(S),
        0.0,
        entropy_eos_jax(),
        PhaseParams.from_parameters(params),
        mesh_jax,
        jnp.zeros(s._n_stag),
    )
    assert float(out.eddy_diffusivity[0]) == pytest.approx(kh[0], rel=1.0e-6)
    if inner_bc == 3:
        b = params.boundary_conditions
        bc = BoundaryParams(
            outer_bc_type=b.outer_boundary_condition,
            outer_bc_value=b.outer_boundary_value,
            emissivity=b.emissivity,
            T_eq=b.equilibrium_temperature,
            inner_bc_type=inner_bc,
            inner_bc_value=value,
            core_density=float(s._core_density),
            core_heat_capacity=float(s._core_cp),
            tfac_core_avg=float(s._core_tfac),
            cmb_area=float(s._cmb_area),
            core_M=float(s._core_M),
            cmb_dr_cmb=float(s._cmb_dr_cmb),
        )
        args = (
            entropy_eos_jax(),
            PhaseParams.from_parameters(params),
            mesh_jax,
            bc,
            jnp.zeros(s._n_stag),
            _no_radio,
        )
        f_jax = float(_dSdt_parts(0.0, jnp.asarray(S), args).heat_flux[0])
        f_face = float(out.heat_flux[0])
        assert f_face > 1.0e3
        assert f_jax == pytest.approx(f_face, rel=1.0e-10)
        assert float(np.ravel(s.state.heat_flux)[0]) == pytest.approx(f_face, rel=1.0e-10)


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_cmb_rule_holds_after_the_rheology_pass():
    """With the solid rheology on, JAX ``compute_fluxes`` takes kappa_h from a second
    mixing-length pass with the rheology viscosity; with inner BC 3 its CMB node gives the NumPy
    value, that of node 1, on the unstable profile of the 15-node test solver, and the rule of
    node 0 a value at least 10 times smaller."""
    from dataclasses import replace

    import jax.numpy as jnp

    from aragog.jax.phase import MeshArrays, compute_fluxes
    from aragog.rheology import SolidRheologyParams
    from aragog.solver.entropy_solver import EntropySolver
    from tests.conftest import entropy_eos_jax
    from tests.test_cmb_closure_ledger import _profile
    from tests.test_entropy_solver_integration import _build_parameters

    params = _build_parameters(
        n_nodes=15,
        inner_boundary_condition=3,
        inner_boundary_value=4000.0,
        solver_method='cvode',
    )
    rheo = SolidRheologyParams(enabled=True)
    params = replace(params, phase_solid=replace(params.phase_solid, rheology=rheo))
    s = EntropySolver(params, entropy_eos=_eos())
    s.initialize()
    s.set_initial_entropy(_profile(s, _eos(), 0.9))
    S = np.asarray(s._S0, dtype=float).mean() - 20.0 * np.arange(s._n_stag)
    s._dSdt_single(0.0, S)
    kh = np.ravel(s.state.eddy_diffusivity)
    mesh_jax = MeshArrays.from_numpy_mesh(s.evaluator.mesh)

    def kh0(**kw):
        pp = PhaseParams.from_parameters(params, **kw)
        assert pp.rheology.enabled
        out = compute_fluxes(
            jnp.asarray(S), 0.0, entropy_eos_jax(), pp, mesh_jax, jnp.zeros(s._n_stag)
        )
        return float(out.eddy_diffusivity[0])

    assert kh[0] == kh[1] > 0.0
    assert kh0() == pytest.approx(kh[0], rel=1.0e-6)
    assert kh0(cmb_from_node_1=False) < 0.1 * kh[0]


def _rel(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.max(np.abs(a - b) / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)))


@needs_eos
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('w', [0.0, _W], ids=['hard switch', 'default width'])
def test_the_jax_energy_balance_rhs_follows_the_numpy_cmb_rule(w, monkeypatch):
    """abe_solid (inner BC 3, energy_balance) with JAX parameters from
    ``PhaseParams.from_parameters``: the JAX right-hand side equals the NumPy one within 1e-8
    (3e-9 measured) on the start state, on a state of uniform entropy slope where node 1 sets
    the CMB diffusivity, and on that state with a stable CMB gradient. The law of node 0 in JAX
    moves the bottom-cell rate by up to 136 % on these states."""
    import jax.numpy as jnp

    import tests.test_mesh_refinement as tm
    from aragog.jax.solver import dSdt_energy_balance

    load = tm.Parameters.from_file

    def with_width(path):
        p = load(path)
        p.energy.mlt_switch_width = w
        return p

    monkeypatch.setattr(tm.Parameters, 'from_file', with_width)
    s, args = tm._jax_args(False, 1.0e3, 2.0e3)
    assert s.parameters.boundary_conditions.inner_boundary_condition == 3
    args = (args[0], PhaseParams.from_parameters(s.parameters), *args[2:])
    n = s._n_stag
    y0 = np.asarray(s._S0, dtype=float)
    y1 = y0.copy()
    y1[:n] = 6000.0 - 0.1 * np.arange(n)
    y2 = y1.copy()
    y2[n] = abs(y0[n])
    for y in (y0, y1, y2):
        f_jax = dSdt_energy_balance(0.0, jnp.asarray(y), args)
        assert _rel(s.dSdt(0.0, y), f_jax) < 1.0e-8


@needs_eos
@pytest.mark.physics_invariant
@pytest.mark.parametrize('w', [0.0, _W], ids=['hard switch', 'default width'])
@pytest.mark.parametrize('inner_bc', [2, 3])
def test_the_cmb_rule_does_not_reach_the_core_module_rhs(inner_bc, w):
    """core_module replaces the CMB flux by its boundary-layer law: over a stable CMB gradient
    the rule of node 1 gives kappa_h[0] > 0 and the rule of node 0 gives 0, with bitwise equal
    NumPy rates, and JAX with ``PhaseParams.from_parameters`` gives them within 1e-10."""
    import jax.numpy as jnp

    import tests.test_jax_dsdt_core_module as tc
    from aragog.jax.solver import dSdt_core_module

    solver = tc._build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    solver.parameters.boundary_conditions.inner_boundary_condition = inner_bc
    solver.parameters.energy.mlt_switch_width = solver.state._mlt_switch_width = w
    args = tc._build_jax_pieces(solver)
    args = (args[0], PhaseParams.from_parameters(solver.parameters), *args[2:])
    n = solver._n_stag
    y = np.asarray(solver._S0, dtype=float)
    y[n] = 1.0e-4
    y[n + 1] += 50.0
    f, kh0 = {}, {}
    for node_1 in (True, False):
        solver.state._cmb_from_node_1 = node_1
        f[node_1] = np.ravel(solver.dSdt(0.0, y))
        kh0[node_1] = float(np.ravel(solver.state.eddy_diffusivity)[0])
    assert kh0[True] > 0.0 == kh0[False]
    np.testing.assert_array_equal(f[True], f[False])
    assert _rel(f[True], dSdt_core_module(0.0, jnp.asarray(y), args)) < 1.0e-10


@pytest.mark.parametrize('phi', [0.35, 0.6])
def test_cmb_node_has_no_eddy_diffusivity_when_nodes_0_and_1_are_stable(phi):
    """dS/dr > 0 at nodes 0 and 1 (D = 0, positive eddy_diffusivity_thermal): the mixing length
    gives node 1 no eddy diffusivity and the floor does not act, so kh[0] = kh[1] = 0 in the NumPy
    update and in the JAX compute_mlt."""
    state, mesh = _state(kappah_floor=_KAPPAH_FLOOR, D=0.0)
    phi_stag = np.full(mesh.N, _PHI_MUSH)
    phi_stag[0], phi_stag[1] = phi, phi
    dSdr = _update(state, mesh, [1.0e-4, 1.0e-4], phi_stag)
    kh_jax, kh_mlt_jax = _jax_twin(state, mesh, dSdr, _KAPPAH_FLOOR, 0.0)
    assert float(kh_mlt_jax[1]) == 0.0
    assert float(kh_jax[0]) == 0.0 and float(kh_jax[1]) == 0.0
    assert state.eddy_diffusivity[0] == 0.0 and state.eddy_diffusivity[1] == 0.0
    assert float(kh_jax[2]) > 0.0 and state.eddy_diffusivity[2] > 0.0  # node 2 convects


@pytest.mark.parametrize('g1', [5.0e-4, 2.0e-3])
def test_cmb_node_takes_its_own_floor_when_nodes_0_and_1_are_stable_below_d(g1):
    """0 < dS/dr[0] = 5e-4 < D = 1e-3, node 1 stable: the floor acts on node 0 and node 1 has no
    mixing-length value, so kh[0] is the floor of node 0; kh[1] is the floor of node 1 when
    dS/dr[1] < D and 0 above D. With melt fractions 0.6 and 0.35 the 2 floors differ, so the
    copy rule (kh[0] = kh[1]) and the mask of node 1 at node 0 fail here."""
    D = 1.0e-3
    state, mesh = _state(kappah_floor=_KAPPAH_FLOOR, D=D)
    phi_stag = np.full(mesh.N, _PHI_MUSH)
    phi_stag[0], phi_stag[1] = 0.6, 0.35
    dSdr = _update(state, mesh, [5.0e-4, g1], phi_stag)
    kh_jax, kh_mlt_jax = _jax_twin(state, mesh, dSdr, _KAPPAH_FLOOR, D)
    phi_b = _basic(state, 'melt_fraction')[:2]
    floor = [_KAPPAH_FLOOR * float(tanh_weight(f, _PHI_RHEO, _PHI_WIDTH)) for f in phi_b]
    assert float(kh_mlt_jax[1]) == 0.0 and floor[0] > 1.01 * floor[1] > 0.0
    expect = [floor[0], floor[1] if g1 < D else 0.0]  # the mask is on where dS/dr < D
    for i in (0, 1):
        assert float(kh_jax[i]) == pytest.approx(expect[i], rel=1e-12, abs=0.0), i
        assert state.eddy_diffusivity[i] == pytest.approx(expect[i], rel=1e-10, abs=0.0), i


# ---------------------------------------------------------------------------
# A diffusivity fault inside a solve
# ---------------------------------------------------------------------------


def _raise_after(monkeypatch, n_calls):
    """Make the diffusivity check fail from its call ``n_calls + 1`` on."""
    import aragog.solver.entropy_state as es

    real, calls = es.check_mlt_diffusivities, [0]

    def faulty(*a):
        calls[0] += 1
        if calls[0] > n_calls:
            raise MLTDiffusivityError('mixing-length kappa_h[0] at the probe')
        return real(*a)

    monkeypatch.setattr(es, 'check_mlt_diffusivities', faulty)


@needs_eos
@pytest.mark.smoke
def test_a_flux_fault_in_the_cvode_rhs_reaches_the_caller(monkeypatch):
    """A diffusivity fault in the NumPy RHS early in a CVODE call (where CVODE turns it into a
    failed step) stops the call with ``MLTDiffusivityError``."""
    from tests.test_cmb_closure_ledger import _solver

    _raise_after(monkeypatch, 3)
    solver = _solver(0.9, end_time=20.0, solver_method='cvode', use_jax_jacobian=False)
    with pytest.raises(MLTDiffusivityError, match='at the probe'):
        solver.solve()


@needs_eos
@pytest.mark.smoke
def test_a_flux_fault_keeps_the_last_accepted_state(monkeypatch):
    """After a diffusivity fault in the energy replay of a call, the solver holds the solution
    and the CMB gradient of its last accepted call."""
    import aragog.solver.entropy_state as es
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_cmb_closure_ledger import _ledger

    _, _, _, solver = _ledger('energy_balance', 'radau', 0.9, end_time=2.0)
    accepted, held = solver.get_current_dSdr_cmb(), solver._solution
    replay, in_replay = EntropySolver._compute_step_energy_integrals, [False]

    def flagged(self, *a, **kw):
        in_replay[0] = True
        return replay(self, *a, **kw)

    def faulty(*a, **kw):
        if in_replay[0]:
            raise MLTDiffusivityError('fault at the probe')

    monkeypatch.setattr(EntropySolver, '_compute_step_energy_integrals', flagged)
    monkeypatch.setattr(es, 'check_mlt_diffusivities', faulty)
    solver.parameters.solver.end_time = 20.0
    with pytest.raises(MLTDiffusivityError, match='at the probe'):
        solver.solve()
    assert in_replay[0] and solver._solution is held
    assert solver.get_current_dSdr_cmb() == accepted
