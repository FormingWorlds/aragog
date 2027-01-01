"""The JAX sub-grid lid against the NumPy lid of the solver."""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest

from aragog import surface_lid as sl
from tests.conftest import entropy_eos_copy, entropy_eos_jax
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build, needs_eos

jax = pytest.importorskip('jax')

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(600), needs_eos]


def _lid_cases():
    from aragog.parser import SolidRheologyParams

    return {
        'no_rheology': None,
        'lid_closure': SolidRheologyParams(enabled=True),
        'fixed_local': SolidRheologyParams(
            enabled=True,
            stress_closure_mode='local',
            lid_base_mode='fixed',
            lid_base_temperature=1350.0,
        ),
        'arrhenius_local': SolidRheologyParams(enabled=True, stress_closure_mode='local'),
    }


@pytest.mark.parametrize('case', list(_lid_cases()))
def test_lid_top_matches_the_numpy_lid(case):
    """Fed the NumPy top-cell state, the JAX lid gives the NumPy surface loss, fluid flux,
    fluid volume and lid rates to relative 1e-10, on molten and partly solid top cells with
    and without the solid rheology."""
    from aragog.solver.entropy_solver import EntropySolver

    p = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2, n_nodes=10, end_time=1.0)
    p.boundary_conditions.subgrid_lid = True
    p.boundary_conditions.normalize()
    if _lid_cases()[case] is not None:
        p.phase_solid.rheology = _lid_cases()[case]
    s = EntropySolver(p, entropy_eos=entropy_eos_copy(EOS_DIR))
    s.initialize()
    s.set_initial_entropy(3050.0)
    rng = np.random.default_rng(13)
    for _ in range(4):
        y = s._S0.copy()
        y[: s._n_stag] = np.linspace(
            rng.uniform(2900, 3100), rng.uniform(2300, 3100), s._n_stag
        )
        delta = 10.0 ** rng.uniform(0.0, 2.5)
        y[-2:] = (delta, delta * float(s._lid_hv.H(rng.uniform(600.0, 1300.0))))
        got, want = lid_top_against_numpy(s, y)
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-30)


def lid_top_against_numpy(s, y):
    """The JAX ``lid_top`` outputs and the NumPy lid outputs of solver ``s`` at the state ``y``.

    Returns two arrays of the surface loss, fluid flux, fluid volume, lid rates, fluid heat
    content and lid mass: the JAX lid fed the NumPy top-cell state, and the NumPy lid.
    """
    from aragog.jax import surface_lid as jl

    lp, eos_jax = s.jax_lid_params(), entropy_eos_jax(EOS_DIR)
    seen = {}
    evaluate = s._lid_evaluate

    def spy(entropy):
        seen['F_grid'] = float(s.state._heat_flux[-1])
        seen['ev'] = evaluate(entropy)
        return seen['ev']

    s._lid_evaluate = spy
    try:
        s._dSdt_single(0.0, y)
    finally:
        s._lid_evaluate = evaluate
    ev, ph = seen['ev'], s.state.phase_staggered

    def top(v):
        return float(np.asarray(v).ravel()[-1])

    props = dict(
        T=top(ph.temperature()),
        rho=top(ph.density()),
        cp=top(ph.heat_capacity()),
        k=top(ph.thermal_conductivity()),
        alpha=top(ph.thermal_expansivity()),
        g=top(ph.gravitational_acceleration()),
        eta=top(ph.viscosity()),
        phi=top(ph.melt_fraction()),
    )
    ls = s.state.lid_state
    T_iso = float(np.asarray(ls['T_lid_iso'])) if ls is not None else np.nan
    got = jl.lid_top(
        lp,
        eos_jax,
        y[-2:],
        float(y[s._n_stag - 1]),
        props,
        float(s.state._heat_flux[-2]),
        seen['F_grid'],
        T_iso,
        top(s.state.heating),
    )
    r = ev.rates
    want = (r.F_top, r.F_fluid, ev.V_fluid, r.ddelta, r.dE, ev.H_f, ev.m_lid)
    return np.array([*got[:5], *got[5]], dtype=float), np.array(want, dtype=float)


def _lid_solver(
    core_bc='quasi_steady',
    rheology=None,
    heating=None,
    lid=True,
    convection=True,
    *,
    delta_on=1.0,
):
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS
    from tests.test_subgrid_lid_solver import _heat

    inner = 2 if core_bc == 'quasi_steady' else 1
    p = _build(core_bc=core_bc, outer_bc=1, inner_bc=inner, n_nodes=10, end_time=1.0)
    _heat(p, heating)
    p.boundary_conditions.subgrid_lid = lid
    p.boundary_conditions.lid_delta_on = delta_on
    if core_bc == 'core_module':
        p.boundary_conditions.core_module_params = CORE_MODULE_PARAMS
    p.boundary_conditions.normalize()
    p.energy.convection = convection
    if rheology is not None:
        p.phase_solid.rheology = _lid_cases()[rheology]
    # core_module: the expansivity of the JAX RHS, as tests/test_jax_dsdt_core_module.py
    eos = entropy_eos_copy(EOS_DIR, identity_alpha=core_bc == 'core_module')
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(3050.0)
    return s


def _evaluate(rhs_fn, jac_fn, y, scales):
    """The RHS and the Jacobian of a callback pair at the physical state ``y``."""
    x = (y - scales.state_offset) / scales.state_scale
    f, J = np.empty(y.size), np.empty((y.size, y.size))
    assert rhs_fn(0.0, x, f) == 0 and jac_fn(0.0, x, f, J) == 0
    return f, J


def _factory_rhs(s, lid_params, bc_lid=None, eos_dir=EOS_DIR):
    """The JAX CVODE callbacks of ``s`` from the factory, as PROTEUS builds them."""
    from aragog.jax.phase import MeshArrays, PhaseParams
    from aragog.jax.solver import BoundaryParams
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    bc, en, n = s.parameters.boundary_conditions, s.parameters.energy, s._n_stag
    radio = s.parameters.radionuclides if en.radionuclides else []
    keys = ('heat_production', 'abundance', 'concentration', 't0_years', 'half_life_years')
    tidal = np.broadcast_to(np.asarray(en.tidal_array, float), n) if en.tidal else np.zeros(n)
    core = s._core_bc == 'core_module'
    return build_jax_rhs_and_jacobian(
        eos_jax=entropy_eos_jax(eos_dir),
        phase_params=PhaseParams.from_parameters(s.parameters),
        mesh_arrays=MeshArrays.from_numpy_mesh(
            s.evaluator.mesh, validate_rheology=bool(s._rheology_enabled)
        ),
        boundary_params=BoundaryParams(
            outer_bc_type=s._outer_bc_kind,
            outer_bc_value=s._outer_bc_value if s._outer_bc_kind == 4 else 0.0,
            emissivity=float(bc.emissivity),
            T_eq=float(bc.equilibrium_temperature),
            inner_bc_type=2 if s._core_bc == 'quasi_steady' else 1,
            inner_bc_value=0.0,
            core_density=float(s._core_density),
            core_heat_capacity=float(s._core_cp),
            tfac_core_avg=float(s._core_tfac),
            cmb_area=float(s._cmb_area),
            core_M=float(s._core_M),
            cmb_dr_cmb=float(s._cmb_dr_cmb),
            lid=bc_lid,
        ),
        heating_array=np.array(tidal),
        radio_isotope_params=tuple(np.array([getattr(r, k) for r in radio]) for k in keys)
        if radio
        else None,
        scales=s._build_nondim_scales(),
        core_bc_mode=s._core_bc,
        core_module_budget=s._core_module_budget if core else None,
        core_module_q_radio=float(s._core_module_q_radio) if core else 0.0,
        core_module_ra_crit_cmb=s._core_module_ra_crit_cmb if core else None,
        lid_params=lid_params,
    )


def _physical(rhs_fn, sc):
    def f(y, t=0.0):
        out = np.empty(y.size)
        assert rhs_fn(t / sc.t_ref, (y - sc.state_offset) / sc.state_scale, out) == 0
        return out / sc.rhs_scale

    return f


def _lid_states(s, seed=13, n=4):
    """Random mantle profiles with lids of 1 m to 300 m, and one handed-over lid."""
    rng = np.random.default_rng(seed)
    for i in range(n + 1):
        y = s._S0.copy()
        y[: s._n_stag] = np.linspace(
            rng.uniform(2900, 3100), rng.uniform(2300, 3100), s._n_stag
        )
        d = 10.0 ** rng.uniform(0.0, 2.5) if i < n else 0.0
        y[-2:] = (d, d * float(s._lid_hv.H(rng.uniform(600.0, 1300.0))))
        yield y


PARITY = [
    ('quasi_steady', None, None),
    ('quasi_steady', 'lid_closure', None),
    ('quasi_steady', 'fixed_local', 'tidal'),
    ('quasi_steady', 'arrhenius_local', 'radio'),
    ('energy_balance', None, 'tidal'),
    ('energy_balance', 'lid_closure', 'radio'),
    ('core_module', None, None),
    ('core_module', 'lid_closure', 'tidal'),
]


@pytest.mark.parametrize(('core_bc', 'rheology', 'heating'), PARITY)
def test_jax_rhs_matches_the_numpy_rhs_with_the_lid(core_bc, rheology, heating):
    """The jitted JAX factory right-hand side with the lid equals the NumPy one on active and
    handed-over lids: the 2 lid rates to relative 1e-12, the top cell to 1e-12 (5e-12 for the
    quasi_steady lid_closure case), the other slots to 1e-12 of the largest mantle rate. The call
    counter proves the JAX path ran."""
    # Top cell of that case: a difference of 2 fluxes whose JAX and NumPy operation orders differ
    # by 1.32e-12 on Linux and macOS, the same with jit and eagerly
    loose = (core_bc, rheology, heating) == ('quasi_steady', 'lid_closure', None)
    _assert_rhs_parity(
        _lid_solver(core_bc, rheology, heating), rtol_top=5e-12 if loose else 1e-12
    )


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize(
    'T_heat, delta', [(None, 1.0), (700.0, 2.0)], ids=['steady', 'warming']
)
def test_lid_heat_rate_matches_the_numpy_rate_at_every_lid_weight(T_heat, delta):
    """dE/dt of the lid agrees on both paths to 1e-12 of the terms it is the sum of, from full to
    nearly no lid cover. At full cover it is the base flux minus the surface flux: 0 for the
    steady lid (linear profile, base at the solidus, where the heat content is 0), so both paths
    give round-off there, and positive for a lid with the heat content of 700 K."""
    from aragog.solver.entropy_solver import SECS_PER_YEAR
    from tests.test_lid_mush_base import _solver

    s = _solver(
        entropy_eos_copy(EOS_DIR),
        outer=4,
        F_atm=-200.0,
        thin=True,
        lid_delta_on=1.0,
        surface_temperature=500.0,
    )
    f = _physical(_factory_rhs(s, s.jax_lid_params())[0], s._build_nondim_scales())
    if T_heat is None:
        heat = s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol)
    else:
        heat = float(s._lid_hv.H(T_heat))
    n, weights = s._n_stag, []
    for dS, cells in ((10.0, 1), (20.0, 1), (60.0, 4), (90.0, 4), (105.0, 4), (130.0, 4)):
        y = np.full(n + 2, 3050.0)
        y[n - cells : n] = s._lid_S_sol + dS
        y[-2:] = (delta, delta * heat)  # thickness [m], heat content [J/m^2]
        want = float(s._dSdt_single(0.0, y)[-1])
        w, surf = s._lid_last.rates.w, s._lid_last.surf
        fluxes = w * (abs(surf.q_b) + abs(surf.F_s)) * SECS_PER_YEAR
        bound = 1e-12 * (fluxes + abs(want))
        assert abs(float(f(y)[-1]) - want) <= bound
        if w == 1.0:
            gain = (surf.q_b - surf.F_s) * SECS_PER_YEAR
            assert abs(want - gain) <= bound
            assert abs(gain) <= bound if T_heat is None else gain > bound
        weights.append(w)
    assert weights[0] == 1.0 and min(weights) < 0.1 and any(0.1 < w < 0.9 for w in weights)


def test_jax_rhs_matches_the_numpy_rhs_with_the_lid_without_convection():
    """With ``energy.convection`` off neither right-hand side gives the lid base the
    boundary-layer flux: the lid rates agree to relative 1e-12. The top-cell rate is then the
    small difference of two fluxes of about 1.6e-3 W/m^2
    and agrees to 1e-8 (measured 1.1e-9)."""
    _assert_rhs_parity(_lid_solver(convection=False), rtol_top=1e-8)


def _assert_rhs_parity(s, rtol_top=1e-12):
    rhs_fn, _, info = _factory_rhs(s, s.jax_lid_params())
    assert info['lid'] and rhs_fn.lid
    f, n = _physical(rhs_fn, s._build_nondim_scales()), 0
    for y in _lid_states(s):
        want = np.asarray(s._dSdt_single(0.0, y), dtype=float)
        got = f(y)
        n += 1
        assert got.size == y.size
        lid = np.isin(np.arange(y.size), [s._n_stag - 1, y.size - 2, y.size - 1])
        np.testing.assert_allclose(got[-2:], want[-2:], rtol=1e-12, atol=1e-300)
        top = s._n_stag - 1
        np.testing.assert_allclose(got[top], want[top], rtol=rtol_top, atol=1e-300)
        rest, atol = ~lid, 1e-12 * np.abs(want[: s._n_stag]).max()
        np.testing.assert_allclose(got[rest], want[rest], rtol=1e-12, atol=atol)
    assert info['rhs_calls'] == n


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cap', ['fixed', 'rate'])
def test_lid_hands_over_inside_a_call_on_the_jax_factory(cap):
    """Without the solid rheology a top cell 0.2 J/kg/K above its solidus cools through it
    inside a 1-yr CVODE call on the JAX factory, with no root replaced: the lid hands over and
    ends at exactly 0, and the step ledger closes to 1e-10 of the surface power."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    s = _lid_solver()
    s.parameters.energy.solver_method = 'cvode'
    s.parameters.energy.use_jax_jacobian = True
    s.parameters.energy.phase_boundary_cap = cap
    S = s._S0[: s._n_stag].copy()
    S[-1] = s._lid_S_sol + 0.2
    s.set_initial_entropy(S)
    info = {}

    def factory(scales, mode):
        rhs_fn, jac_fn, info['info'] = _factory_rhs(s, s.jax_lid_params())
        return rhs_fn, jac_fn

    s.set_jax_cvode_factory(factory)
    s.solve()
    assert s._solution.status == 0 and info['info']['rhs_calls'] > 0
    assert 0.0 < s.get_state().lid_handover_time < 1.0
    assert s._solution.y[-2, 0] > 0.0 and np.all(s._solution.y[-2:, -1] == 0.0)
    ei = s._solution.energy_integrals
    assert abs(ei['solver_residual']) <= 1e-10 * abs(ei['F_int'])


@pytest.mark.parametrize(
    ('core_bc', 'rheology', 'heating'),
    [PARITY[0], PARITY[1], ('energy_balance', 'arrhenius_local', 'tidal')],
)
def test_jax_jacobian_lid_rows_match_central_differences(core_bc, rheology, heating):
    """The JAX Jacobian rows of the 2 lid slots and the top cell equal central differences of
    the JAX right-hand side (measured: lid rows 3.5e-9, top row 1.5e-6 at its best step)."""
    s = _lid_solver(core_bc, rheology, heating)
    rhs_fn, jac_fn, _ = _factory_rhs(s, s.jax_lid_params())
    sc = s._build_nondim_scales()

    def fd(x, rel):
        J = np.empty((x.size, x.size))
        for j in range(x.size):
            h, a, b = rel * max(abs(x[j]), 1e-12), np.empty(x.size), np.empty(x.size)
            rhs_fn(0.0, x + h * (np.arange(x.size) == j), a)
            rhs_fn(0.0, x - h * (np.arange(x.size) == j), b)
            J[:, j] = (a - b) / (2.0 * h)
        return J

    def row_err(J, Jfd, r):
        return np.abs(J[r] - Jfd[r]).max() / np.abs(J[r]).max()

    states = list(_lid_states(s, n=3))
    J = np.zeros((s._S0.size,) * 2)
    assert jac_fn(0.0, (states[-1] - sc.state_offset) / sc.state_scale, J[0], J) == 0
    assert np.all(np.isfinite(J)), 'the Jacobian of a handed-over lid (0, 0) is not finite'
    for y in states[:3]:
        x = (y - sc.state_offset) / sc.state_scale
        J = np.zeros((x.size, x.size))
        assert jac_fn(0.0, x, np.zeros(x.size), J) == 0
        Jfd = {rel: fd(x, rel) for rel in (1e-4, 1e-5, 1e-6)}
        assert max(row_err(J, Jfd[1e-6], r) for r in (-2, -1)) < 1e-7
        assert min(row_err(J, Jfd[rel], s._n_stag - 1) for rel in Jfd) < 1e-5


def _cvode_solver(lid, factory_lid):
    """A lid or no-lid solver on CVODE whose JAX factory is built with or without the lid."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    s = _lid_solver(lid=lid)
    s.parameters.energy.solver_method = 'cvode'
    s.parameters.energy.use_jax_jacobian = True
    lp = _lid_solver().jax_lid_params() if factory_lid else None
    s.set_jax_cvode_factory(lambda scales, mode: _factory_rhs(s, lp)[:2])
    return s


def test_lid_solve_refuses_a_factory_without_lid_params():
    """A lid solve with a JAX factory built without the lid raises and names the fix."""
    s = _cvode_solver(lid=True, factory_lid=False)
    with pytest.raises(
        ValueError, match=r'^JAX CVODE factory: .*pass lid_params=solver\.jax_lid_params\(\)'
    ):
        s.solve()


def test_factory_without_lid_params_drops_a_lid_of_the_boundary_params():
    """``lid_params`` decides the lid of the factory: with None, a lid left in the boundary
    parameters gives the RHS and the Jacobian of the factory built without it."""
    lp = _lid_solver().jax_lid_params()
    s = _lid_solver(lid=False)
    r0, j0, _ = _factory_rhs(s, None)
    r1, j1, _ = _factory_rhs(s, None, bc_lid=lp)
    assert r1.lid is False
    sc = s._build_nondim_scales()
    (a, Ja), (b, Jb) = (_evaluate(r, j, s._S0, sc) for r, j in ((r0, j0), (r1, j1)))
    np.testing.assert_array_equal(b, a)
    np.testing.assert_array_equal(Jb, Ja)


def test_factory_with_the_lid_already_in_the_boundary_params_gives_the_same_rhs():
    """A ``lid_params`` that is the lid of the boundary parameters gives the RHS and the
    Jacobian of the factory built with it alone."""
    s = _lid_solver()
    lp = s.jax_lid_params()
    r0, j0, _ = _factory_rhs(s, lp)
    r1, j1, _ = _factory_rhs(s, lp, bc_lid=lp)
    assert r1.lid is True
    sc = s._build_nondim_scales()
    (a, Ja), (b, Jb) = (_evaluate(r, j, s._S0, sc) for r, j in ((r0, j0), (r1, j1)))
    np.testing.assert_array_equal(b, a)
    np.testing.assert_array_equal(Jb, Ja)


def test_solve_without_the_lid_refuses_a_factory_with_lid_params():
    """A solve without the lid and a JAX factory built with the lid raises; it never drops
    the 2 lid slots."""
    s = _cvode_solver(lid=False, factory_lid=True)
    with pytest.raises(
        ValueError,
        match=r'^JAX CVODE factory: .*runs without the sub-grid lid; pass lid_params=None',
    ):
        s.solve()


@pytest.mark.parametrize('lid', [True, False])
def test_solve_refuses_a_foreign_factory_that_disagrees_on_the_lid(lid):
    """A factory of another origin whose right-hand side does not state the solver's lid
    flag is refused before the solve."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    s = _lid_solver(lid=lid)
    s.parameters.energy.solver_method = 'cvode'
    s.parameters.energy.use_jax_jacobian = True

    def rhs(t, y, ydot):
        pytest.fail('the refused right-hand side must not run')

    rhs.lid = not lid
    s.set_jax_cvode_factory(lambda scales, mode: (rhs, None))
    with pytest.raises(ValueError, match='disagree on the sub-grid lid'):
        s.solve()


def test_short_lid_solve_on_the_jax_factory_matches_the_numpy_solve():
    """A 1-yr CVODE solve with a 30 m lid on the JAX factory ends where the NumPy CVODE solve
    with the finite-difference Jacobian ends, to 10 times the solver rtol of 1e-6."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    ends, calls = [], []
    for jax_on in (True, False):
        s = _lid_solver()
        s.parameters.energy.solver_method = 'cvode'
        s.parameters.energy.use_jax_jacobian = jax_on
        s.set_initial_lid(30.0, 30.0 * float(s._lid_hv.H(900.0)))
        s.set_initial_entropy(3050.0)
        if jax_on:
            info = {}

            def factory(scales, mode, s=s, info=info):
                rhs_fn, jac_fn, info['info'] = _factory_rhs(s, s.jax_lid_params())
                return rhs_fn, jac_fn

            s.set_jax_cvode_factory(factory)
        s.solve()
        assert s._solution.status == 0
        ends.append(np.asarray(s._solution.y, dtype=float)[:, -1])
        calls.append(info['info']['rhs_calls'] if jax_on else 0)
    assert calls[0] > 0
    assert ends[0][-2] > 0.0
    np.testing.assert_allclose(ends[0], ends[1], rtol=1e-5)


@pytest.mark.parametrize(
    ('core_bc', 'rheology', 'heating'),
    [
        ('quasi_steady', None, 'tidal'),
        ('quasi_steady', 'lid_closure', 'radio'),
        ('energy_balance', None, 'radio'),
        ('core_module', 'lid_closure', 'tidal'),
    ],
)
def test_jax_step_powers_match_the_numpy_ledger_with_the_lid(core_bc, rheology, heating):
    """The batched JAX step powers with the lid equal the NumPy step powers (measured 7.1e-12)
    and close the entropy ledger with the lid energy and the lid mass heated (residual 3e-16
    of the largest power), on active and handed-over lids with tidal or radiogenic heat."""
    from aragog.jax.solver import StepPowersAux

    s = _lid_solver(core_bc, rheology, heating)
    rhs_fn, _, _ = _factory_rhs(s, s.jax_lid_params())
    rb = s._r_basic_flat
    aux = StepPowersAux(
        A_int=4.0 * np.pi * float(rb[-1]) ** 2,
        A_cmb=4.0 * np.pi * float(rb[0]) ** 2,
    )
    Y = np.array(list(_lid_states(s))).T
    got = np.asarray(rhs_fn.step_powers(np.zeros(Y.shape[1]), Y, aux))
    want = np.array([s._step_powers(0.0, y) for y in Y.T])
    np.testing.assert_allclose(got[:, :6], want[:, :6], rtol=1e-10, atol=1e-300)
    scale = np.abs(want[:, :6]).max(axis=1)
    assert np.all(np.abs(got[:, 6]) <= 1e-12 * scale)


def test_a_handed_over_lid_skips_the_lid_and_equals_the_rhs_without_it(monkeypatch):
    """A zero lid does not evaluate ``lid_top``, a live lid does once. The RHS and the Jacobian
    of the mantle equal those without the lid, the lid rows and columns are zero and the
    derivatives stay finite on both sides of the hand-over."""
    from aragog.jax import surface_lid as jl

    s, free = _lid_solver(), _lid_solver(lid=False)
    (rhs, jac, _), (rhs_free, jac_free, _) = (
        _factory_rhs(s, s.jax_lid_params()),
        _factory_rhs(free, None),
    )
    sc, sc_free, n = s._build_nondim_scales(), free._build_nondim_scales(), s._S0.size - 2

    y = s._S0.copy()
    y[-2:] = 0.0
    f, J = _evaluate(rhs, jac, y, sc)
    f_free, J_free = _evaluate(rhs_free, jac_free, y[:n], sc_free)
    np.testing.assert_allclose(f[:n], f_free, rtol=1e-13)
    np.testing.assert_allclose(J[:n, :n], J_free, rtol=1e-13, atol=1e-13 * np.abs(J_free).max())
    assert np.all(f[n:] == 0.0) and np.all(J[n:] == 0.0) and np.all(J[:, n:] == 0.0)
    live = y.copy()
    live[n - 1] = float(s._lid_S_sol) + 1e-9
    live[-2:] = 0.5, 0.5 * float(s._lid_hv.H(1000.0))
    assert np.all(np.isfinite(_evaluate(rhs, jac, live, sc)[1]))

    calls, top = [0], jl.lid_top

    def counted(*a, **kw):
        calls[0] += 1
        return top(*a, **kw)

    monkeypatch.setattr(jl, 'lid_top', counted)
    out = np.empty(y.size)
    with jax.disable_jit():
        assert rhs(0.0, (y - sc.state_offset) / sc.state_scale, out) == 0 and calls[0] == 0
        assert rhs(0.0, (live - sc.state_offset) / sc.state_scale, out) == 0 and calls[0] == 1


CLOSURE_BOUND = 1.0e-9  # measured 5.9e-12 on Radau, 6.2e-11 on the JAX path


def _heat_of_the_residual(s, source):
    """Power [W] of a heating array [W/kg] in the cells, with the top cell as its fluid part
    plus the lid mass."""
    mass = np.ravel(s.evaluator.mesh.staggered_effective_density) * s._volume_flat
    mass[-1] *= s._lid_last.V_fluid / s._volume_flat[-1]
    return float(np.dot(source, mass)) + source[-1] * s._lid_area * s._lid_last.m_lid


@pytest.mark.parametrize(('heating', 'column'), [('radio', 2), ('tidal', 3)])
def test_source_powers_with_a_live_lid_are_the_heating_of_the_residual(heating, column):
    """With a live lid the top cell is heated through its fluid volume plus the lid mass, which
    fill the mass of the cell. The NumPy and JAX source powers report that heating."""
    from aragog.jax.solver import StepPowersAux

    s = _lid_solver('quasi_steady', None, heating)
    rhs_fn, _, _ = _factory_rhs(s, s.jax_lid_params())
    aux = StepPowersAux(
        A_int=4.0 * np.pi * float(s._r_basic_flat[-1]) ** 2,
        A_cmb=4.0 * np.pi * float(s._r_basic_flat[0]) ** 2,
    )
    y = s._S0.copy()
    y[-2:] = 300.0, 300.0 * float(s._lid_hv.H(1000.0))
    numpy_powers = s._step_powers(0.0, y)
    name = 'heating_radio' if heating == 'radio' else 'heating_tidal'
    source = np.asarray(getattr(s.state, name)).ravel()
    want = _heat_of_the_residual(s, source)
    np.testing.assert_allclose(numpy_powers[column], want, rtol=1e-13)
    assert rhs_fn.step_powers(np.zeros(0), np.zeros((y.size, 0)), aux).shape == (0, 8)
    jax_powers = np.asarray(rhs_fn.step_powers(np.zeros(1), y[:, None], aux))[0]
    np.testing.assert_allclose(jax_powers[column], want, rtol=1e-10)
    assert numpy_powers[column + 2] == numpy_powers[column]
    assert jax_powers[column + 2] == jax_powers[column]


@pytest.mark.parametrize('heating', ['tidal', 'radio', 'radio_and_tidal'])
@pytest.mark.parametrize('method', ['radau', 'jax'])
def test_output_source_totals_with_a_live_lid_are_the_heating_of_the_residual(method, heating):
    """``Q_radio_total``, ``Q_tidal_total`` and ``F_heat_total`` of the output of a solve that
    ends with a live lid count the fluid part of the top cell plus the lid mass, on the NumPy
    and JAX paths."""
    if method == 'jax':
        s = _jax_cvode_lid_solver(end=1.0e-3, heating=heating)
    else:
        s = _lid_solver('quasi_steady', None, heating)
        s.parameters.solver.end_time = 1.0e-3
    s.set_initial_lid(300.0, 300.0 * float(s._lid_hv.H(1000.0)))
    s.set_initial_entropy(3050.0)
    s.solve()
    assert s._solution.status == 0
    out = s.get_state()
    assert out.lid_delta > 0.0
    radio = _heat_of_the_residual(s, np.asarray(s.state.heating_radio).ravel())
    tidal = _heat_of_the_residual(s, np.asarray(s.state.heating_tidal).ravel())
    assert (radio > 0.0) == ('radio' in heating) and (tidal > 0.0) == ('tidal' in heating)
    np.testing.assert_allclose(out.Q_radio_total, radio, rtol=1e-13)
    np.testing.assert_allclose(out.Q_tidal_total, tidal, rtol=1e-13)
    area = 4.0 * np.pi * float(s._r_basic_flat[-1]) ** 2
    np.testing.assert_allclose(out.F_heat_total * area, radio + tidal, rtol=1e-13)


@pytest.mark.parametrize(
    'method, no_heat_atol, bound',
    [('radau', False, CLOSURE_BOUND), ('jax', True, CLOSURE_BOUND), ('jax', False, 2.0e-8)],
    ids=['radau', 'jax', 'jax, few steps'],
)
def test_energy_integrals_of_a_live_lid_call_close_with_large_tidal_heat(
    monkeypatch, method, no_heat_atol, bound
):
    """The state heat of a call with a live lid equals the integrated surface, core and source
    powers. The source powers are read from the output and do not repeat the residual formula.
    Without the least absolute tolerance of the lid heat the JAX path takes 16 steps. With it the
    call takes 7, and the entropy of the cells, which has a tolerance of 1e-6, misses 1.2e-8 of
    the heat."""
    from aragog.solver import entropy_solver as es

    if no_heat_atol:
        monkeypatch.setattr(es, '_LID_HEAT_ATOL', 0.0)
    if method == 'jax':
        s = _jax_cvode_lid_solver(end=0.05, heating='tidal')
    else:
        s = _lid_solver(heating='tidal')
        s.parameters.solver.end_time = 0.05
    s.parameters.energy.tidal_array = s.state._tidal_array = np.array([3.0e-4])
    s.set_initial_lid(300.0, 300.0 * float(s._lid_hv.H(1000.0)))
    s.set_initial_entropy(3050.0)
    s.solve()
    assert s._solution.status == 0 and s._solution.y[-2, -1] > 0.0
    ei = s._solution.energy_integrals
    gap = ei['state_heat'] - (ei['F_int'] + ei['F_cmb'] + ei['Q_radio'] + ei['Q_tidal'])
    assert abs(gap) <= bound * abs(ei['Q_tidal'])


@pytest.mark.physics_invariant
def test_the_heat_of_a_thick_lid_closes_the_energy_of_a_call():
    """The heat of a lid of 3 km is 4000 times the loss of a call of 100 yr. The tolerance acts on
    its change, so the energy closes to 1e-6 of the loss; a relative tolerance of 1e-6 on the heat
    itself misses it by 1e-5. The call takes few steps."""
    s = _jax_cvode_lid_solver(end=100.0)
    s.set_initial_lid(3000.0, 3000.0 * float(s._lid_hv.H(1000.0)))
    s.set_initial_entropy(3050.0)
    s.solve()
    assert s.parameters.solver.rtol == 1.0e-6 and s._solution.status == 0
    ei = s._solution.energy_integrals
    gap = ei['state_heat'] - (ei['F_int'] + ei['F_cmb'] + ei['Q_radio'] + ei['Q_tidal'])
    assert abs(s._S0[-1]) * s._lid_area > 4000.0 * abs(ei['F_int'])
    assert abs(gap) < 1.0e-6 * abs(ei['F_int'])
    assert s._solution.cvode_nst < 20


@pytest.mark.physics_invariant
def test_the_heat_of_a_thick_lid_does_not_slow_the_newton_solve():
    """A closed lid of 1 km with its surface at 500 K, for 1 yr at a tolerance of 1e-8.
    The Newton limit of its heat change stays above the round-off of the heat, so the call takes
    71 right-hand sides. Without the least tolerance it takes 1735."""
    from aragog.solver import entropy_solver as es
    from tests.test_lid_mush_base import _solver

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    eos, T_s, depth = entropy_eos_copy(EOS_DIR), 500.0, 1.0e3
    kw = dict(outer=4, thin=True, lid_delta_on=0.02, surface_temperature=T_s)
    base = _solver(eos, F_atm=1.95, **kw)._lid_T_sol
    s = _solver(
        eos,
        F_atm=4.0 * (base - T_s) / depth,
        open_lid_flux=0.0,
        open_lid_conductance=0.0,
        open_skin_conductance=200.0,
        open_surface_slope=4.0 * 5.67e-8 * T_s**3,
        **kw,
    )
    s.parameters.energy.solver_method = 'cvode'
    s.parameters.energy.use_jax_jacobian = True
    used = []

    def factory(scales, mode):
        """The JAX right-hand side and Jacobian; each call adds its name to ``used``."""

        def noted(name, fn):
            @functools.wraps(fn)  # with the batch functions that the right-hand side carries
            def call(*args, **kwargs):
                used.append(name)
                return fn(*args, **kwargs)

            return call

        rhs, jac = _factory_rhs(s, s.jax_lid_params())[:2]
        return noted('rhs', rhs), noted('jac', jac)

    s.set_jax_cvode_factory(factory)
    s.set_initial_lid(depth, depth * s._lid_hv.profile_heat(0.0, T_s, base), cover=1.0)
    s.set_initial_entropy(s._lid_S_sol + 100.0)
    s.parameters.solver.end_time = 1.0
    s.parameters.solver.rtol = s.parameters.solver.atol = 1.0e-8
    s.solve()
    assert s._solution.status == 0 and s._solution.lid_cover > 0.999
    assert used.count('rhs') == s._solution.cvode_nfe < 200
    assert used.count('jac') > 0


@pytest.mark.parametrize('mush', [False, True])
@pytest.mark.physics_invariant
def test_grey_surface_above_the_lid_base_has_a_finite_jacobian(mush):
    """A hot grey boundary gives zero temperature drop for every profile shape."""
    from tests.test_lid_mush_base import _solver

    s = _solver(entropy_eos_copy(EOS_DIR), mush=mush, thin=True, equilibrium_temperature=2000.0)
    rhs, jac, info = _factory_rhs(s, s.jax_lid_params())
    assert not info['local_jac']
    s._dSdt_single(0.0, s._S0)
    assert s._lid_last.T_b < 2000.0
    assert s._lid_last.surf.F_s == 0.0
    rates, matrix = _evaluate(rhs, jac, s._S0, s._build_nondim_scales())
    assert np.isfinite(rates).all()
    assert np.isfinite(matrix).all()


def _jax_cvode_lid_solver(end=1.0, heating=None):
    """A lid solver on CVODE with the JAX factory built with the lid."""
    from aragog.solver import entropy_solver as es

    if not es._CVODE_AVAILABLE:
        pytest.skip('sundials4py is not installed')
    s = _lid_solver(heating=heating)
    s.parameters.energy.solver_method = 'cvode'
    s.parameters.energy.use_jax_jacobian = True
    s.parameters.solver.end_time = end
    s.set_jax_cvode_factory(lambda scales, mode: _factory_rhs(s, s.jax_lid_params())[:2])
    return s


def test_a_guard_cut_removes_the_hand_over_time_on_the_jax_path():
    """A table exit on the JAX CVODE path whose kept states end with a live lid fails the call
    without the time of the hand-over it cut away."""
    s = _jax_cvode_lid_solver(end=10.0)
    S = np.full(s._n_stag, 3050.0)
    S[-1], S[0] = s._lid_S_sol + 1e-4, float(s.entropy_eos.S_max) + 2e-3
    s.set_initial_entropy(S)
    s.solve()
    assert s._solution.status == -1 and 'EOS table guard' in str(s._solution.message)
    out = s.get_state()
    assert out.lid_delta > 0.0
    assert np.isnan(out.lid_handover_time)


def test_lid_step_check_runs_on_the_jax_batch_path():
    """The lid invariant fails a state past the growth stop on the JAX batch path, as on the
    NumPy loop. The start refuses such a lid, so this test skips the size check of the start."""
    from tests.test_subgrid_lid_solver import _phantom_energy

    s = _jax_cvode_lid_solver()
    s._check_lid_start = lambda *args: None
    d = 1.01 * sl.LID_CAP_FRAC * s._lid_h_top
    E, _ = _phantom_energy(s, d, 0.5 * (s._lid_T_sol + 300.0))
    s.set_initial_lid(d, E)
    s.set_initial_entropy(3050.0)
    with pytest.raises(RuntimeError, match='lid invariant violated at step') as err:
        s.solve()
    assert 'outside' in str(err.value)
    assert s._batch_powers_calls >= 1


def test_growth_stop_warns_once_on_the_jax_batch_path(caplog):
    """A lid held at the growth stop warns once on the JAX batch path, as on the NumPy loop."""
    import logging

    from tests.test_subgrid_lid_solver import _phantom_energy

    s = _jax_cvode_lid_solver(end=10.0)
    d = (sl.LID_CAP_FRAC - 0.5 * sl.LID_CAP_WIDTH) * s._lid_h_top
    E, _ = _phantom_energy(s, d, 257.0)
    s.set_initial_lid(d, E)
    s.set_initial_entropy(3050.0)
    with caplog.at_level(logging.WARNING, logger='fwl.aragog.solver.entropy_solver'):
        s.solve()
    assert s._batch_powers_calls > 0
    msgs = [r.getMessage() for r in caplog.records if 'growth stop holds' in r.getMessage()]
    assert len(msgs) == 1


def test_enthalpy_floor_warns_on_the_jax_batch_path(caplog):
    """A top cell just above the solidus, the lid-base entropy without the rheology, puts the
    Stefan enthalpy jump under its floor; the JAX batch path warns once, like the NumPy loop."""
    import logging

    s = _jax_cvode_lid_solver()
    s.set_initial_lid(30.0, 30.0 * float(s._lid_hv.H(900.0)))
    s.set_initial_entropy(s._lid_S_sol + 0.1)
    with caplog.at_level(logging.WARNING, logger='fwl.aragog.solver.entropy_solver'):
        s.solve()
    assert s._batch_powers_calls > 0
    msgs = [r.getMessage() for r in caplog.records if 'below the floor' in r.getMessage()]
    assert len(msgs) == 1


def test_entropy_outside_the_heat_table_fails_the_jax_batch_path():
    """An accepted state whose fluid entropy lies past the end of the heat table fails the lid
    invariant on the JAX batch path; the right-hand side only continues the table there."""
    from scipy.interpolate import PchipInterpolator

    s = _jax_cvode_lid_solver()
    pp = s._lid_W_of_S
    solid = pp.x <= s._lid_S_sol
    s._lid_W_of_S = PchipInterpolator(pp.x[solid], pp(pp.x[solid]))
    s.set_initial_entropy(3050.0)
    with pytest.raises(Exception) as err:
        s.solve()
    assert isinstance(err.value, RuntimeError), repr(err.value)
    assert 'outside the lid heat table' in str(err.value)
    assert s._batch_powers_calls >= 1


@pytest.mark.parametrize('end', [0, -1], ids=['bottom', 'top'])
@pytest.mark.parametrize(
    ('past', 'refused'), [(5e-4, False), (2e-3, True)], ids=['in_the_band', 'above_the_band']
)
@pytest.mark.usefixtures('keep_energy_trace')
def test_heat_table_check_of_the_jax_batch_path_has_the_guard_band(end, past, refused):
    """On the trace of the JAX batch path a fluid entropy past a table end passes within the
    tolerance of the EOS table guard, and fails beyond it."""
    s = _jax_cvode_lid_solver()
    s.solve()
    sol = s._solution
    t, y = (np.array(v, dtype=float) for v in (sol.get('energy_trace') or (sol.t, sol.y)))
    sign = -1.0 if end == 0 else 1.0
    y[s._n_stag - 1, t.size // 2] = float(s._lid_W_of_S.x[end]) + sign * past
    sol['energy_trace'] = (t, y)
    if refused:
        with pytest.raises(RuntimeError, match='outside the lid heat table'):
            s._compute_step_energy_integrals()
    else:
        calls = s._batch_powers_calls
        s._compute_step_energy_integrals()
        assert s._batch_powers_calls > calls
        ints = sol.energy_integrals
        assert all(math.isfinite(v) for k, v in ints.items() if k != 'core_tol')
        assert math.isnan(ints['core_tol'])  # no core tolerance scale outside core_module


@pytest.mark.usefixtures('keep_energy_trace')
def test_intermediate_entropy_outside_the_heat_table_fails_the_jax_batch_path():
    """The JAX batch path checks the fluid entropy of every accepted state against the heat
    table, not only the last one: one state in the middle of the trace past the table top
    fails the lid invariant, as on the NumPy loop."""
    s = _jax_cvode_lid_solver()
    s.solve()
    sol = s._solution
    t, y = (np.array(v, dtype=float) for v in (sol.get('energy_trace') or (sol.t, sol.y)))
    hi, k = float(s._lid_W_of_S.x[-1]), t.size // 2
    y[s._n_stag - 1, k] = hi + 100.0
    assert s._stag_entropy(y[:, k])[-1] > hi >= s._stag_entropy(y[:, -1])[-1]
    sol.energy_trace = (t, y)
    calls = s._batch_powers_calls
    with pytest.raises(RuntimeError, match='outside the lid heat table'):
        s._compute_step_energy_integrals()
    assert s._batch_powers_calls == calls + 1


@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize('lid', ['before', 'after'])
def test_handover_call_checks_the_lid_states_on_the_jax_batch_path(lid):
    """In a call that ends with the lid handed over, the JAX batch path checks the fluid
    entropy of the states that still carry a lid against the heat table, and not of the
    states after the hand-over."""
    s = _jax_cvode_lid_solver()
    s.solve()
    sol = s._solution
    t, y = (np.array(v, dtype=float) for v in (sol.get('energy_trace') or (sol.t, sol.y)))
    hi, k = float(s._lid_W_of_S.x[-1]), t.size // 2
    y[s._n_stag - 1, k] = hi + 100.0
    y[-2:, k + 1 if lid == 'before' else k :] = 0.0
    sol.energy_trace = (t, y)
    calls = s._batch_powers_calls
    if lid == 'before':
        with pytest.raises(RuntimeError, match='outside the lid heat table'):
            s._compute_step_energy_integrals()
    else:
        try:
            s._compute_step_energy_integrals()
        except RuntimeError as err:
            pytest.fail(f'batch path checked a handed-over state: {err}')
    assert s._batch_powers_calls == calls + 1


@pytest.mark.usefixtures('keep_energy_trace')
def test_entropy_on_the_heat_table_ends_passes_the_jax_batch_path():
    """Accepted states whose fluid entropy lies exactly on an end of the heat table pass the
    range check of the JAX batch path."""
    s = _jax_cvode_lid_solver()
    s.solve()
    sol = s._solution
    t, y = (np.array(v, dtype=float) for v in (sol.get('energy_trace') or (sol.t, sol.y)))
    lo, hi = s._lid_W_of_S.x[[0, -1]]
    k = t.size // 2
    y[s._n_stag - 1, k - 1 : k + 1] = (lo, hi)
    assert [s._stag_entropy(y[:, i])[-1] for i in (k - 1, k)] == [lo, hi]
    sol.energy_trace = (t, y)
    calls = s._batch_powers_calls
    try:
        s._compute_step_energy_integrals()
    except RuntimeError as err:
        pytest.fail(f'batch path refused a table end: {err}')
    assert s._batch_powers_calls == calls + 1


def test_jax_base_flux_is_never_negative(monkeypatch):
    """With no convective flux, a face flux out of the top cell into the mesh gives the JAX lid
    the base flux 0: the same lid as a zero face flux."""
    from aragog.jax import surface_lid as jl

    s = _lid_solver()
    y = s._S0.copy()
    y[-2:] = (30.0, 30.0 * float(s._lid_hv.H(900.0)))
    s._dSdt_single(0.0, y)
    ph = s.state.phase_staggered

    def top(v):
        return float(np.asarray(v).ravel()[-1])

    props = {
        k: top(getattr(ph, f)())
        for k, f in dict(
            T='temperature',
            rho='density',
            cp='heat_capacity',
            k='thermal_conductivity',
            alpha='thermal_expansivity',
            g='gravitational_acceleration',
            eta='viscosity',
            phi='melt_fraction',
        ).items()
    }
    monkeypatch.setattr(jl, 'convective_base_flux', lambda *a: -1.0)
    lp, eos_jax = s.jax_lid_params(), entropy_eos_jax(EOS_DIR)

    def lid(F_in):
        out = jl.lid_top(
            lp,
            eos_jax,
            y[-2:],
            float(y[s._n_stag - 1]),
            props,
            F_in,
            float(s.state._heat_flux[-1]),
            np.nan,
            0.0,
        )
        return np.array([*out[:5], *out[5]], dtype=float)

    np.testing.assert_array_equal(lid(-100.0), lid(0.0))
    assert not np.array_equal(lid(50.0), lid(0.0))


@pytest.mark.usefixtures('keep_energy_trace')
@pytest.mark.parametrize('case', ['growth', 'melt_back', 'start_below'])
def test_intermediate_lid_past_a_stop_fails_the_jax_batch_path(case):
    """The JAX batch path checks every accepted state, not only the last: one state in the
    middle of the trace past the growth stop with its slack, or thinner than the melt-back
    stop, fails the lid invariant at its step. A lid that starts the call below ``delta_lo``
    passes, and the lower bound is then its start thickness less the solver precision."""
    s = _jax_cvode_lid_solver()
    s.solve()
    sol = s._solution
    t, y = (np.array(v, dtype=float) for v in (sol.get('energy_trace') or (sol.t, sol.y)))
    k = t.size // 2
    assert y[-2, k] > 0.0
    if case == 'growth':
        y[-2, k] = sl.LID_CAP_FRAC * s._lid_h_top * (1.0 + 2e-3)
    elif case == 'melt_back':
        y[-2, k] = 0.5 * min(s._lid_delta_lo, y[-2, 0])
    else:
        y[-2] *= 0.8 * s._lid_delta_lo / y[-2, 0]
        sol.energy_trace = (t, y)
        calls = s._batch_powers_calls
        s._compute_step_energy_integrals()
        assert s._batch_powers_calls == calls + 1
        y[-2, k] = 2.0 * s._lid_lo_bound(y[-2, 0]) - y[-2, 0]  # 2 slacks below the start
    sol.energy_trace = (t, y)
    calls = s._batch_powers_calls
    with pytest.raises(RuntimeError, match=f'at step {k},.*thickness'):
        s._compute_step_energy_integrals()
    assert s._batch_powers_calls == calls + 1


@pytest.mark.usefixtures('keep_energy_trace')
def test_jax_path_records_the_largest_lid_excess_of_the_call():
    """On the JAX batch path lid_cap_excess is the largest delta / cap - 1 over the accepted
    states of the call, here at the start of a lid set above the growth stop."""
    from tests.test_subgrid_lid_solver import _phantom_energy

    s = _jax_cvode_lid_solver(end=100.0)
    cap = sl.LID_CAP_FRAC * s._lid_h_top
    E, _ = _phantom_energy(s, cap * (1.0 + 5e-4), 2140.0)
    s.set_initial_lid(cap * (1.0 + 5e-4), E)
    s.set_initial_entropy(3050.0)
    s.solve()
    sol = s._solution
    _, y = sol.get('energy_trace') or (sol.t, sol.y)
    d = np.asarray(y, dtype=float)[-2]
    assert s._batch_powers_calls >= 1
    assert sol.lid_cap_excess == np.max(d[d > 0.0]) / cap - 1.0
    assert sol.lid_cap_excess == pytest.approx(5e-4, rel=1e-9)


def _batch_states(s, n):
    """Return n profiles with a live lid except at the last state."""
    return np.stack(tuple(_lid_states(s, seed=5, n=n - 1)), axis=1)


def test_a_batch_with_the_lid_holds_no_table_per_state(monkeypatch):
    """Each program handles 512 states in eight calls. XLA plans less than 16 MB of
    temporary storage per call on the SPIDER test tables."""
    from aragog.solver import cvode_jax as cj
    from tests.test_step_powers_batch import _make_step_powers_aux

    *others, powers, weight = cj._programs()
    planned = {}
    calls = {'powers': 0, 'weight': 0}

    def plan(name, program, shape):
        """Inspect the executable once and count all dispatches."""

        def call(*args):
            """Check both input lengths, then return a result of the expected shape."""
            assert args[2].shape == (64,)
            assert args[3].shape[1] == 64
            calls[name] += 1
            if name not in planned:
                memory = program.lower(*args).compile().memory_analysis()
                planned[name] = getattr(memory, 'temp_size_in_bytes', None)
            return np.zeros((args[2].size, *shape))

        return call

    programs = (*others, plan('powers', powers, (8,)), plan('weight', weight, ()))
    monkeypatch.setattr(cj, '_FORMS', set())
    monkeypatch.setattr(cj, '_programs', lambda: programs)
    s = _lid_solver('energy_balance')
    rhs_fn = _factory_rhs(s, s.jax_lid_params())[0]
    t, Y = np.zeros(512), _batch_states(s, 512)
    rhs_fn.step_powers(t, Y, _make_step_powers_aux(s.evaluator.mesh))
    rhs_fn.lid_weights(t, Y)
    assert calls == {'powers': 8, 'weight': 8}
    if None in planned.values():
        pytest.skip('XLA does not report temporary storage on this platform')
    assert max(planned.values()) < 16_000_000, planned


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('delta_on', [1.0, 6.0], ids=['near-full', 'partial'])
def test_a_batch_with_the_lid_gives_the_values_of_each_state_alone(delta_on):
    """Compare every power, residual and weight with the NumPy entropy solver.

    Near full cover, one last digit in the weight w changes the open surface term
    (1 - w) F_grid by about 3e4 W at a power of 3e15 W, hence the 2e-11 allowance.
    """
    from tests.test_step_powers_batch import _make_step_powers_aux

    s = _lid_solver('energy_balance', heating='radio', delta_on=delta_on)
    rhs_fn = _factory_rhs(s, s.jax_lid_params())[0]
    aux = _make_step_powers_aux(s.evaluator.mesh)
    t = np.linspace(0.0, 0.5 * s.parameters.radionuclides[0].half_life_years, 70)
    Y = _batch_states(s, t.size)[:, ::-1]
    P, w = rhs_fn.step_powers(t, Y, aux), rhs_fn.lid_weights(t, Y)
    assert P.shape == (70, 8) and w.shape == (70,)
    assert not P[:, 7].any()  # the heat miss of the shared surface, off here
    assert w[0] == 0.0 and np.any((w > 0) & (w < 1))
    if delta_on > 1.0:
        assert np.any((w > 0.1) & (w < 0.9))
    assert P[0, 4] > P[-1, 4] > 0
    for k, time in enumerate(t):
        want = np.asarray(s._step_powers(time, Y[:, k]), dtype=float)
        scale = np.abs(want[:6]).max()
        np.testing.assert_allclose(
            P[k, :7], want, rtol=0.0, atol=2e-11 * scale, err_msg=f'row {k}'
        )
        assert w[k] == pytest.approx(s._lid_weight_now(), rel=0.0, abs=1e-13)
    for k in (0, 1, 63, 64, 69):
        single = rhs_fn.step_powers(t[k : k + 1], Y[:, [k]], aux)[0]
        assert single.tobytes() == P[k].tobytes()
        assert rhs_fn.lid_weights(t[k : k + 1], Y[:, [k]]).tobytes() == w[k].tobytes()


def test_a_batch_with_the_lid_stops_at_the_first_conversion_error():
    """A failed host transfer must stop the next chunk before dispatch."""
    from aragog.solver.cvode_jax import _in_chunks

    calls = []

    class FailedTransfer:
        """Model a device result whose error appears on host access."""

        def __array__(self, *args, **kwargs):
            """Fail when NumPy requests the first result."""
            raise RuntimeError('first transfer')

    def program(t, Y):
        """Record the start time of each submitted chunk."""
        calls.append(t[0])
        return FailedTransfer()

    with pytest.raises(RuntimeError, match='first transfer'):
        _in_chunks(program, 64, np.arange(65), np.ones((1, 65)))
    assert calls == [0]


def test_lid_params_follows_the_positional_arguments_of_main():
    """A caller that passes ``start_time`` by position, as the signature of main allows, still
    binds it to ``start_time``: the lid argument comes last and has a keyword only."""
    import inspect

    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    params = inspect.signature(build_jax_rhs_and_jacobian).parameters
    names = list(params)
    assert names.index('start_time') == names.index('core_module_ra_crit_cmb') + 1
    assert params['lid_params'].kind is inspect.Parameter.KEYWORD_ONLY


def test_lid_enthalpy_table_has_one_shape_for_every_structure():
    """The JAX lid enthalpy table of the solver is padded to the most knots the slice below
    the solidus can hold, so its shape does not follow the top-cell pressure; ``n`` is the
    knot count of the NumPy table."""
    from aragog.solver.entropy_solver import LID_TABLE_KNOTS

    s = _lid_solver()
    e = s.jax_lid_params().e
    assert LID_TABLE_KNOTS == 2049
    assert e.T.shape == (LID_TABLE_KNOTS,) and e.c.shape == (4, LID_TABLE_KNOTS - 1)
    assert int(e.n) == len(s._lid_hv.data[1]) < LID_TABLE_KNOTS
    assert np.all(np.isinf(np.asarray(e.T)[int(e.n) :]))
