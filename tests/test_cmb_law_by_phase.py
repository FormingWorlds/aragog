"""CMB boundary-layer law by phase: Ra_crit 450 while the bottom cell is liquid, eq. 16 when solid.

``ra_crit_cmb = 'phase'`` blends the two critical Rayleigh numbers in the logarithm,
``ln Ra_crit = s ln 450 + (1 - s) ln Ra_crit,16``, with the liquid weight ``s``, the melt
weight of the two-stage viscosity blend of the bottom cell's own state at the CMB pressure
(the evaluation that gives the interior viscosity of eq. 16). The convective flux
scales as ``Ra_crit^(-1/3)``, so the law gives ``F = F_450^s F_16^(1 - s)``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
pytest.importorskip('equinox')
pytest.importorskip('hypothesis')
jax.config.update('jax_enable_x64', True)

from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

from aragog.core import check_ra_crit, cmb_boundary_layer_flux  # noqa: E402
from aragog.core.boundary_layer import (  # noqa: E402
    RA_CRIT_PHASE,
    RA_CRIT_UPPER_LAYER,
    _concrete_scalar,
)

pytestmark = [pytest.mark.timeout(300)]

LAYER = dict(
    conductivity=4.0,
    density=5200.0,
    heat_capacity=1200.0,
    expansivity=1.5e-5,
    viscosity=0.1,
    gravity=10.5,
    dr_half=750.0,
    shell_thickness=2.9e6,
    shell_contrast=3500.0,
    interior_viscosity=0.2,
)
T_CORE, T_M = 5400.0, 4800.0


def _flux(ra_crit=None, **kw):
    return float(cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=ra_crit, **{**LAYER, **kw}))


def _phase_flux(s):
    return cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=None, liquid_weight=s, **LAYER)


@pytest.mark.unit
def test_the_selector_takes_phase():
    assert check_ra_crit('phase') == RA_CRIT_PHASE == 'phase'
    for bad in ('Phase', 'eq16', '', True):
        with pytest.raises(ValueError, match='ra_crit_cmb'):
            check_ra_crit(bad)


@pytest.mark.unit
@settings(max_examples=200, deadline=None)
@given(
    s=st.one_of(
        st.floats(max_value=-1e-300, allow_nan=False),
        st.floats(min_value=1.0 + 1e-15, allow_nan=False),
    )
)
def test_a_weight_outside_zero_to_one_is_refused(s):
    """A concrete liquid weight below 0 or above 1, infinities included, is refused."""
    with pytest.raises(ValueError, match='liquid_weight must lie in'):
        _phase_flux(s)


@pytest.mark.unit
@settings(max_examples=200, deadline=None)
@given(s=st.floats(0.0, 1.0))
def test_a_weight_inside_zero_to_one_gives_a_flux_between_the_two_laws(s):
    f450, f16 = _flux(RA_CRIT_UPPER_LAYER), _flux(None)
    q = float(_phase_flux(s))
    assert min(f450, f16) * (1.0 - 1e-14) <= q <= max(f450, f16) * (1.0 + 1e-14)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('s', [0.0, 0.002, 0.12, 0.5, 0.88, 0.998, 1.0])
def test_the_flux_is_the_weighted_geometric_mean_of_the_two_laws(s):
    """``F = F_450^s F_16^(1 - s)``: the logarithmic blend of Ra_crit under the cube root."""
    f450, f16 = _flux(RA_CRIT_UPPER_LAYER), _flux(None)
    assert f16 != pytest.approx(f450, rel=1e-3)  # the two laws differ at this state
    assert float(_phase_flux(s)) == pytest.approx(f450**s * f16 ** (1.0 - s), rel=1e-13)


@pytest.mark.unit
@pytest.mark.parametrize('base', [None, 450.0, 1800.0])
def test_a_weight_switched_off_inside_a_trace_keeps_the_base_law_bit_equal(base):
    """A NaN weight (the 'off' value) returns the base law unchanged, with a finite
    derivative in the mantle temperature."""

    def f(t_m):
        return cmb_boundary_layer_flux(
            T_CORE, t_m, ra_crit=base, liquid_weight=jnp.nan, **LAYER
        )

    assert float(f(T_M)) == _flux(base)
    assert np.isfinite(float(jax.grad(f)(T_M)))


@pytest.mark.unit
@pytest.mark.parametrize(
    ('ra_crit', 's'),
    [
        (450.0, 0.5),
        (np.float64(1800.0), 0.5),
        (jnp.asarray(450.0), 0.5),
        (450.0, jnp.asarray(0.5)),
    ],
)
def test_a_fixed_ra_crit_and_a_weight_are_refused_together(ra_crit, s):
    """The law by phase replaces a fixed number, so a call that gives both is refused, for a
    Python, NumPy or JAX scalar outside a trace."""
    with pytest.raises(ValueError, match='exclude each other'):
        cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=ra_crit, liquid_weight=s, **LAYER)


@pytest.mark.unit
def test_a_fixed_ra_crit_and_a_traced_weight_are_refused_at_trace_time():
    """A traced weight can be on, so a fixed ra_crit with it is refused when the call is
    traced. A concrete NaN weight (off) gives the fixed law, and a traced ra_crit the blend."""

    def flux(ra_crit, s):
        return cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=ra_crit, liquid_weight=s, **LAYER)

    with pytest.raises(ValueError, match='exclude each other'):
        jax.jit(lambda s: flux(450.0, s))(0.5)
    assert float(flux(450.0, float('nan'))) == _flux(450.0)
    blend = float(jax.jit(flux)(jnp.nan, 0.5))
    assert blend == pytest.approx(float(_phase_flux(0.5)), rel=1e-13)
    assert blend != pytest.approx(_flux(450.0), rel=1e-3)


@pytest.mark.unit
def test_a_saturated_weight_gives_each_law_exactly():
    """A weight of 0 gives the eq. 16 flux and a weight of 1 the 450 flux, bit for bit."""
    assert float(_phase_flux(0.0)) == _flux(None)
    assert float(_phase_flux(1.0)) == _flux(450.0)


@pytest.mark.unit
def test_a_nan_ra_crit_with_a_weight_is_the_law_by_phase():
    """NaN is the eq. 16 sentinel of the traced path: with a weight it gives the law by phase."""
    kw = dict(liquid_weight=0.5, **LAYER)
    got = cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=float('nan'), **kw)
    assert float(got) == float(cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=None, **kw))


@pytest.mark.unit
@pytest.mark.parametrize(
    ('ra_crit', 's'),
    [
        (None, 0.0),
        (None, 0.5),
        (None, 1.0),
        (float('nan'), 0.5),
        (450.0, None),
        (450.0, float('nan')),
    ],
)
def test_a_fixed_number_or_a_weight_alone_is_accepted(ra_crit, s):
    """A call with a fixed ra_crit and no live weight, or a live weight and no fixed number,
    runs."""
    try:
        got = cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=ra_crit, liquid_weight=s, **LAYER)
    except (TypeError, ValueError) as exc:
        pytest.fail(f'refused: {exc!r}')
    assert math.isfinite(float(got))


@pytest.mark.unit
@pytest.mark.parametrize('missing', ['shell_thickness', 'shell_contrast', 'interior_viscosity'])
def test_a_weight_without_an_input_of_eq16_is_refused(missing):
    """The law by phase needs the inputs of eq. 16 even where its weight is 1."""
    kw = {k: v for k, v in LAYER.items() if k != missing}
    with pytest.raises(ValueError, match=r'liquid_weight \(the CMB law by phase\) needs'):
        cmb_boundary_layer_flux(T_CORE, T_M, ra_crit=None, liquid_weight=1.0, **kw)


@pytest.mark.unit
@pytest.mark.parametrize(
    ('x', 'want'),
    [
        (None, None),
        (True, None),
        ('450', None),
        (np.array([1.0, 2.0]), None),
        (object(), None),
        (450, 450.0),
        (np.float64(3.0), 3.0),
        (jnp.asarray(3.0), 3.0),
    ],
)
def test_only_a_real_scalar_of_rank_0_is_a_fixed_number(x, want):
    """A bool, a string, an array of rank 1 and any other object are not a fixed number."""
    got = _concrete_scalar(x)
    if want is None:
        assert got is None
    else:
        assert type(got) is float and got == want


@pytest.mark.unit
@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(s=st.floats(0.0, 1.0 - 1e-6))
def test_the_flux_is_continuous_in_the_weight(s):
    """``ln F = s ln F_450 + (1 - s) ln F_16`` is linear in ``s``: a step of 1e-7 in ``s``
    moves ``ln F`` by ``ln(F_450/F_16)`` times the step, and the derivative is finite."""
    h = 1e-7
    f0, f1 = float(_phase_flux(s)), float(_phase_flux(s + h))
    ln_ratio = math.log(_flux(RA_CRIT_UPPER_LAYER) / _flux(None))
    assert math.log(f1 / f0) == pytest.approx(ln_ratio * h, rel=1e-6, abs=1e-15)
    assert np.isfinite(float(jax.grad(_phase_flux)(s)))


@pytest.mark.unit
@pytest.mark.parametrize('s', [0.12, 0.5, 0.88])
def test_the_weight_derivative_matches_a_central_difference(s):
    h = 1e-6
    fd = (float(_phase_flux(s + h)) - float(_phase_flux(s - h))) / (2.0 * h)
    g = float(jax.grad(_phase_flux)(s))
    assert g == pytest.approx(fd, rel=1e-6)
    assert g > 0.0  # liquid side: smaller Ra_crit, larger flux at this state


# Solver paths (real EOS): the NumPy CMB flux and the JAX RHS take the melt weight of the
# viscosity blend of the bottom cell at the CMB pressure and agree.
from tests.conftest import entropy_eos_copy, needs_eos  # noqa: E402
from tests.test_cmb_weight_viscosity_blend import _expected_weight, _threshold  # noqa: E402
from tests.test_cmb_weight_viscosity_blend import _solver as _phase_solver  # noqa: E402


def _config_solver(law='phase'):
    """Core-module solver whose boundary configuration sets ``ra_crit_cmb`` to ``law``."""
    from tests.test_entropy_solver_core_module_smoke import CORE_MODULE_PARAMS, _build

    params = {**CORE_MODULE_PARAMS, 'ra_crit_cmb': law}
    return _build('core_module', entropy_eos_copy(), params, s_init='driven')


def _band_point(solver, f):
    """Melt fraction at the fraction ``f`` across the band ``loc -+ wid`` of the transition."""
    pm = solver.parameters.phase_mixed
    loc, wid = pm.rheological_transition_melt_fraction, pm.rheological_transition_width
    return loc - wid + 2.0 * f * wid


def _bottom_state(solver, phi):
    """Extended state with the bottom cell at melt fraction ``phi`` at the CMB pressure and a
    core 600 K above it (the boundary-layer branch)."""
    eos, n = solver.entropy_eos, solver._n_stag
    P = float(solver._P_basic_flat[0])
    s_sol, s_liq = float(eos.solidus_entropy(P)), float(eos.liquidus_entropy(P))
    y = np.asarray(solver._S0, dtype=float).copy()
    y[0] = s_sol + phi * (s_liq - s_sol)
    assert float(np.asarray(eos.melt_fraction(P, y[0])).flat[0]) == pytest.approx(phi, abs=1e-9)
    y[n + 1] = eos.temperature_scalar(P, y[0]) + 600.0
    return y


def _phase_args(solver):
    from tests.test_jax_dsdt_core_module import _build_jax_pieces

    solver._core_module_ra_crit_cmb = None
    args = _build_jax_pieces(solver)
    solver._core_module_ra_crit_cmb = 'phase'
    # ra_crit NaN (eq. 16 base), no fixed surface temperature, the phase law on.
    return args[:8] + (float('nan'), float('nan'), 1.0)


@pytest.mark.smoke
@needs_eos
def test_the_solver_passes_the_melt_weight_of_the_viscosity_and_no_fixed_number(monkeypatch):
    """Under the law by phase the solver calls the flux with ra_crit None and the liquid weight
    1 - visc_solid_weight of the bottom cell."""
    import aragog.core

    solver = _phase_solver()
    n, y = solver._n_stag, _bottom_state(solver, _band_point(solver, 0.5))
    seen = {}
    monkeypatch.setattr(
        aragog.core, 'cmb_boundary_layer_flux', lambda *a, **kw: seen.update(kw) or 1.0
    )
    solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])
    assert seen['ra_crit'] is None
    assert seen['liquid_weight'] == 1.0 - float(
        np.ravel(solver._bl_phase.visc_solid_weight())[0]
    )
    assert 0.0 < seen['liquid_weight'] < 1.0


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('f', [0.1, 0.5, 0.85])
def test_the_jax_rhs_matches_numpy_under_the_phase_law(f):
    from aragog.jax.solver import _dSdt_core_module_parts

    solver = _phase_solver()
    n, phi = solver._n_stag, _band_point(solver, f)
    y = _bottom_state(solver, phi)
    args = _phase_args(solver)
    f_np = solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])
    f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
    assert f_jax == pytest.approx(f_np, rel=1e-10)
    off = args[:10] + (0.0,)
    f_eq16 = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), off).heat_flux[0])
    solver._core_module_ra_crit_cmb = None
    assert f_eq16 == pytest.approx(
        solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1]), rel=1e-10
    )
    solver._core_module_ra_crit_cmb = 'phase'
    assert abs(f_eq16 / f_jax - 1.0) > 1e-5
    rate_np = np.asarray(solver.dSdt(0.0, y)).ravel()
    rate_jax = np.asarray(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).rate).ravel()
    np.testing.assert_allclose(rate_jax[n:], rate_np[n:], rtol=1e-8)


@pytest.mark.smoke
@needs_eos
def test_the_jacobian_is_finite_inside_the_transition():
    from aragog.jax.solver import dSdt_core_module

    solver = _phase_solver()
    y = _bottom_state(solver, _band_point(solver, 0.4))
    args = _phase_args(solver)
    jac = np.asarray(jax.jacrev(lambda v: dSdt_core_module(0.0, v, args))(jnp.asarray(y)))
    assert np.all(np.isfinite(jac))
    n = solver._n_stag
    h = 1e-4 * max(abs(y[0]), 1.0)
    yp, ym = y.copy(), y.copy()
    yp[0] += h
    ym[0] -= h
    fd = (
        np.asarray(dSdt_core_module(0.0, jnp.asarray(yp), args))
        - np.asarray(dSdt_core_module(0.0, jnp.asarray(ym), args))
    ) / (2.0 * h)
    assert jac[n + 1, 0] == pytest.approx(fd[n + 1], rel=1e-4)


@pytest.mark.unit
def test_the_jax_factory_takes_the_phase_law():
    """build_jax_rhs_and_jacobian accepts core_module_ra_crit_cmb='phase'."""
    from aragog.jax.nondim import NonDimScales
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian
    from tests.test_jax_dsdt_core_module import _tiny_budget

    n = 4
    rhs_fn, jac_fn, _ = build_jax_rhs_and_jacobian(
        eos_jax=None,
        phase_params=None,
        mesh_arrays=None,
        boundary_params=None,
        heating_array=np.zeros(n),
        scales=NonDimScales(state_scale=np.full(n + 2, 1.0), t_ref=1.0),
        core_bc_mode='core_module',
        core_module_budget=_tiny_budget(),
        core_module_ra_crit_cmb='phase',
    )
    assert callable(rhs_fn) and callable(jac_fn)


def _set_band(solver, args, loc, wid):
    """The solver and its JAX arguments with the rheological transition at ``loc``, ``wid``."""
    import equinox as eqx

    pm = solver.parameters.phase_mixed
    object.__setattr__(pm, 'rheological_transition_melt_fraction', loc)
    object.__setattr__(pm, 'rheological_transition_width', wid)
    # The NumPy phase evaluators hold their own copy for the viscosity blend.
    for ev in (solver._bl_phase, solver.state.phase_staggered, solver.state.phase_basic):
        ev._phi_rheo, ev._phi_width = loc, wid
    params = eqx.tree_at(lambda p: (p.phi_rheo, p.phi_width), args[1], (loc, wid))
    return args[:1] + (params,) + args[2:]


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize(
    ('loc', 'wid', 'phi'),
    [(0.5, 0.1, 0.45), (0.5, 0.1, 0.5), (0.5, 0.1, 0.55), (0.95, 0.2, 0.9), (0.1, 0.2, 0.05)],
)
def test_the_band_follows_the_configured_transition(loc, wid, phi):
    """Both paths weight the laws at the configured transition, also where the band
    ``loc -+ wid`` leaves [0, 1], which the viscosity takes too."""
    from aragog.jax.solver import _dSdt_core_module_parts

    solver = _config_solver()
    n, t = solver._n_stag, _threshold(solver)
    y = _bottom_state(solver, phi)
    s_default = _expected_weight(phi, solver.parameters.phase_mixed, t)
    args = _set_band(solver, _phase_args(solver), loc, wid)
    solver._cache_bc_constants()
    assert solver._core_module_ra_crit_cmb == 'phase'
    f = {}
    for law in (RA_CRIT_UPPER_LAYER, None, 'phase'):
        solver._core_module_ra_crit_cmb = law
        f[law] = solver._core_module_cmb_flux(y[n + 1], y[0], y[n - 1])
    s = _expected_weight(phi, solver.parameters.phase_mixed, t)
    assert s != pytest.approx(s_default, rel=1e-2)
    assert f['phase'] == pytest.approx(
        f[RA_CRIT_UPPER_LAYER] ** s * f[None] ** (1.0 - s), rel=1e-12
    )
    f_jax = float(_dSdt_core_module_parts(0.0, jnp.asarray(y), args).heat_flux[0])
    assert f_jax == pytest.approx(f['phase'], rel=1e-10)


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize(
    ('loc', 'wid'),
    [(0.4, 0.0), (0.4, -0.2), (0.4, float('nan')), (0.4, float('inf')), (float('nan'), 0.2)],
)
def test_the_law_by_phase_refuses_a_transition_without_a_finite_positive_width(loc, wid):
    """With the solid rheology off, setup under the law by phase refuses a transition centre
    that is not finite and a width that is not finite or not above 0."""
    solver = _config_solver()
    assert not solver._rheology_enabled
    _set_band(solver, _phase_args(solver), loc, wid)
    with pytest.raises(ValueError, match="ra_crit_cmb = 'phase' needs"):
        solver._cache_bc_constants()


@pytest.mark.smoke
@needs_eos
@pytest.mark.parametrize('law', [RA_CRIT_UPPER_LAYER, None])
@pytest.mark.parametrize(('loc', 'wid'), [(0.4, 0.0), (float('nan'), 0.2)])
def test_the_other_laws_take_a_transition_that_the_law_by_phase_refuses(law, loc, wid):
    """Setup refuses a transition without a finite centre and width only under the law by phase."""
    solver = _config_solver(law)
    _set_band(solver, _phase_args(solver), loc, wid)
    try:
        solver._cache_bc_constants()
    except ValueError as exc:
        pytest.fail(f'refused: {exc!r}')
    assert solver._core_module_ra_crit_cmb == law


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('law', ['phase', 450.0, None])
def test_a_restore_inside_the_transition_continues_the_solve(law):
    """A solve stopped with the bottom cell inside the transition and restored into a new
    solver continues bit-equal to a second restore, so the law keeps no state of its own. It
    agrees with the same solver continued without a restore to 1e-11 K: that solver differs
    from a fresh one at round-off under every law (measured 4.5e-13 to 1.8e-12 K)."""
    from tests.test_entropy_solver_core_module_smoke import (
        CORE_MODULE_PARAMS,
        _build,
        needs_cvode,
    )

    if needs_cvode.args[0]:
        pytest.skip(needs_cvode.kwargs.get('reason', 'no CVODE'))
    params = {**CORE_MODULE_PARAMS, 'ra_crit_cmb': law}

    def solver():
        return _build('core_module', entropy_eos_copy(), params, solver_method='cvode')

    def call(s, start, end, state):
        s.parameters.solver.start_time, s.parameters.solver.end_time = start, end
        s.set_initial_core_temperature(state[0])
        s.set_initial_entropy(state[1])
        s.solve()
        y = np.asarray(s._solution.y)
        n = s._n_stag
        return float(y[n + 1, -1]), y[:n, -1].copy()

    first = solver()
    pm = first.parameters.phase_mixed
    loc = pm.rheological_transition_melt_fraction
    y = _bottom_state(first, loc)
    start_state = (float(y[first._n_stag + 1]), y[: first._n_stag])
    mid = call(first, 0.0, 1.0, start_state)
    P = float(first._P_basic_flat[0])
    phi_mid = float(np.asarray(first.entropy_eos.melt_fraction(P, mid[1][0])).flat[0])
    s_mid = _expected_weight(phi_mid, pm, _threshold(first))
    assert 0.2 < s_mid < 0.8  # stopped inside the transition
    continued = call(first, 1.0, 2.0, mid)
    restored = call(solver(), 1.0, 2.0, mid)
    again = call(solver(), 1.0, 2.0, mid)
    assert restored[0] == again[0]
    np.testing.assert_array_equal(restored[1], again[1])
    assert restored[0] == pytest.approx(continued[0], abs=1e-11)
    np.testing.assert_allclose(restored[1], continued[1], rtol=0.0, atol=1e-11)
    assert continued[0] != mid[0]  # the second call moves the core


@pytest.mark.unit
def test_the_quoted_weights_of_the_defaults():
    """The weights the docs quote for the defaults (transition 0.4 and 0.2, smoothing width
    0.01, threshold 0.5), at the width 0.15 of the plotted test configuration, and the step
    1 - m(phi_v) of the weight at the threshold phi_v."""
    from aragog.utilities import blend_weight, tanh_weight

    def s(g, t=0.5, wid=0.2):
        m, phi = float(blend_weight(np.array([g]), 0.01)[0]), min(max(g, 0.0), 1.0)
        return m * float(tanh_weight(np.array([phi]), 0.4, wid)[0]) + (1 - m) * (phi > t)

    assert [round(s(g), 4) for g in (0.0, 0.2, 0.6, 1.0)] == [0.009, 0.1192, 0.8808, 0.9988]
    assert [round(s(g, wid=0.15), 4) for g in (0.0, 1.0)] == [0.0024, 0.9998]
    assert s(-0.05) < 1e-6 and 1.0 - s(1.05) < 1e-6
    step = {d: 1.0 - float(blend_weight(np.array([d]), 0.01)[0]) for d in (0.02, 0.1, 0.5)}
    assert round(step[0.02], 3) == 0.018 and 1e-9 < step[0.1] < 3e-9 and step[0.5] == 0.0
    near = [round(s(g, t=0.01), 3) for g in (0.0099, 0.0101, 0.02)]
    assert near == [0.017, 0.135, 0.039]  # with phi_v = 0.01 the weight is not monotonic
    assert [round(s(g, t=0.99), 3) for g in (0.9899, 0.9901)] == [0.88, 0.998]
    assert blend_weight(np.array([0.0, 1.0]), 0.01).tolist() == [0.5, 0.5]
