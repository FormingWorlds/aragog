"""The width w of the mixing-length switch at dS/dr = 0 (``energy.mlt_switch_width``).

With w > 0 the drive of the law is the softplus ``d = w ln(1 + exp(x / w))`` of ``x = -dS/dr``
and the kappa_h floor weight is the logistic ``1 / (1 + exp(-x / w))``; with w = 0 the law keeps
its hard switch (``tests/reference/mlt_switch_width_w0.npz`` holds its outputs).

Module under test: ``aragog.jax.phase.compute_mlt`` and ``aragog.solver.entropy_state``.
Physics context: ../docs/Explanations/mixing_length.md.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import expit

from aragog.config.energy import (
    MLT_SWITCH_WIDTH_DEFAULT,
    EnergyConfig,
    check_mlt_switch_width,
)
from aragog.jax.phase import RE_CRIT, PhaseParams, compute_mlt
from aragog.utilities import tanh_weight
from tests.conftest import assert_legend_clear, needs_eos, opaque_legend
from tests.reference.build_mlt_switch_width_w0 import build
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = pytest.mark.unit

W = MLT_SWITCH_WIDTH_DEFAULT
REF = Path(__file__).parent / 'reference' / 'mlt_switch_width_w0.npz'
G, ALPHA, T, CP = 9.81, 3.0e-5, 4000.0, 1000.0  # the fields of _mesh and _phase


def _energy(**kw):
    return EnergyConfig(
        conduction=True,
        convection=True,
        gravitational_separation=False,
        mixing=False,
        radionuclides=False,
        tidal=False,
        **kw,
    )


@settings(max_examples=80, deadline=None)
@given(
    st.one_of(
        st.booleans(),
        st.none(),
        st.text(max_size=3),
        st.floats(max_value=-1e-300),
        st.just(float('nan')),
        st.just(float('inf')),
        st.just(float('-inf')),
        st.lists(st.floats(0, 1), min_size=1, max_size=2),
    )
)
def test_width_rejects_values_outside_its_domain(value):
    """Booleans, None, strings, negatives, NaN, +-inf and arrays are refused everywhere."""
    with pytest.raises(ValueError, match='mlt_switch_width'):
        check_mlt_switch_width(value)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        _energy(mlt_switch_width=value)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        PhaseParams(mlt_switch_width=value)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.floats(5e-324, 1e-30, exclude_max=True))
def test_width_between_0_and_1e_30_is_refused(value):
    """A width in (0, 1e-30) overflows the drive x / w, so it is refused everywhere."""
    with pytest.raises(ValueError, match='mlt_switch_width'):
        check_mlt_switch_width(value)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        _energy(mlt_switch_width=value)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        PhaseParams(mlt_switch_width=value)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.floats(1e-6, 1e6), st.sampled_from([1.0, -1.0]))
def test_the_law_at_the_smallest_width_is_finite(g, sign):
    """At w = 1e-30 the law gives finite kappa_h and kappa_c for |dS/dr| up to 1e6."""
    for ml, nu in (INVISCID, VISCOUS):
        kh, kc = _jax_kappa(np.array([sign * g, sign * g]), ml, nu, floor=10.0, w=1e-30)
        assert np.all(np.isfinite(kh)) and np.all(np.isfinite(kc)), (g, sign, kh, kc)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.one_of(st.just(0.0), st.just(1e-30), st.floats(1e-30, 1e300)))
def test_width_accepts_finite_non_negative_values(value):
    """0 and every finite float from 1e-30 to 1e300 are kept."""
    check_mlt_switch_width(value)
    assert _energy(mlt_switch_width=value).mlt_switch_width == value
    assert PhaseParams(mlt_switch_width=value).mlt_switch_width == value


@settings(max_examples=40, deadline=None)
@given(st.floats(1e-30, 1e3), st.floats(1e-300, 1e3))
def test_width_above_zero_with_a_threshold_is_refused(w, D):
    """w > 0 replaces the switch that D shifts, so w > 0 with D > 0 is refused; w = 0 with D is
    kept."""
    with pytest.raises(ValueError, match='convective_threshold'):
        _energy(mlt_switch_width=w, convective_threshold=D)
    with pytest.raises(ValueError, match='convective_threshold'):
        PhaseParams(mlt_switch_width=w, convective_threshold=D)
    assert _energy(mlt_switch_width=0.0, convective_threshold=D).convective_threshold == D


def test_width_default_is_shared():
    """The parser, the config schema and the JAX parameters share the default 1e-8."""
    from aragog.parser import _EnergyParameters

    assert W == 1.0e-8
    assert _energy().mlt_switch_width == W
    assert PhaseParams().mlt_switch_width == W
    fields = _EnergyParameters.__dataclass_fields__['mlt_switch_width']
    assert fields.default == W


@needs_eos
def test_zero_width_is_the_hard_switch_of_the_stored_reference():
    """At w = 0 both paths give the stored outputs of the hard-switch law (JAX compute_mlt on 14
    gradients x 2 thresholds x 3 regimes; numpy RHS, kappa_h, kappa_c, dS/dr on 9 profiles)."""
    ref = np.load(REF)
    new = build({'mlt_switch_width': 0.0})
    assert sorted(new) == sorted(k for k in ref.files if k != 'source_commit')
    for key, value in new.items():
        np.testing.assert_allclose(value, ref[key], rtol=1e-12, atol=0.0, err_msg=key)


def test_zero_width_never_takes_the_smooth_path(monkeypatch):
    """Canary: logaddexp, used only by the smooth path, is not called at w = 0 and is at w > 0."""
    calls = []
    real = jnp.logaddexp

    def spy(*a):
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(jnp, 'logaddexp', spy)
    n = 6
    x = jnp.linspace(-1e-7, 1e-7, n)
    with jax.disable_jit():
        compute_mlt(x, _phase(n, np.full(n, 0.6)), _mesh(n), PhaseParams(mlt_switch_width=0.0))
        assert calls == []
        compute_mlt(x, _phase(n, np.full(n, 0.6)), _mesh(n), PhaseParams(mlt_switch_width=W))
    assert calls


def _kappa(x, ml, nu, floor=0.0, phi=1.0):
    """kappa_h and kappa_c of Form A from its closed form (rheology off, eddy factors 1)."""
    kc = _kc(W * np.logaddexp(0.0, x / W), ml, nu)
    weight = expit(x / W) * float(tanh_weight(jnp.asarray(phi), 0.4, 0.15))
    return np.maximum(kc, floor * weight), kc


def _kc(d, ml, nu):
    """kappa_c of the mixing-length law at the drive d (rheology off, eddy factors 1)."""
    pre = G * ALPHA * T * d / CP
    v_inv = np.sqrt(pre * ml**2 / 16.0 + 1e-20)
    v_visc = pre * ml**3 / (18.0 * nu)
    w_inv = 0.5 * (1.0 + np.tanh((v_visc * ml / nu - RE_CRIT) / (0.01 * RE_CRIT)))
    return ((1.0 - w_inv) * v_visc + w_inv * v_inv) * ml


def _jax_kappa(x, ml, nu, floor=0.0, phi=1.0, w=W):
    import equinox as eqx

    n = x.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, phi)), jnp.full(n, nu)
    )
    p = PhaseParams(kappah_floor=floor, phi_rheo=0.4, phi_width=0.15, mlt_switch_width=w)
    kh, kc = compute_mlt(jnp.asarray(-x), ph, _mesh(n, ml=ml), p)
    return np.asarray(kh), np.asarray(kc)


X_LIN = np.linspace(-100 * W, 100 * W, 2001)
X_LOG = np.concatenate([-np.logspace(-3, 6, 400)[::-1], np.logspace(-3, 6, 400)]) * W
INVISCID, VISCOUS = (1e5, 1e-6), (1e5, 1e12)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.parametrize('regime', [INVISCID, VISCOUS], ids=['inviscid', 'viscous'])
def test_form_a_matches_its_closed_form(regime):
    """compute_mlt equals the closed form of Form A to 1e-12 on x in [-100 w, 100 w] and on |x|
    from 1e-3 w to 1e6 w, with and without the kappa_h floor, and is monotone in x."""
    ml, nu = regime
    for x in (X_LIN, X_LOG):
        for floor in (0.0, 10.0):
            kh, kc = _jax_kappa(x, ml, nu, floor)
            kh_ref, kc_ref = _kappa(x, ml, nu, floor)
            # node 0 takes max(kh_mlt[1], floor[0]) by the CMB rule; compare from node 1
            np.testing.assert_allclose(kh[1:], kh_ref[1:], rtol=1e-12, atol=1e-280)
            np.testing.assert_allclose(kc, kc_ref, rtol=1e-12, atol=1e-280)
            assert np.all(np.diff(kc) >= 0.0)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_form_a_curvature_is_bounded_and_the_law_converges_outside_the_band(validation_plot):
    """On the inviscid branch kappa = a sqrt(d): |kappa''| stays below 0.0745 a / w^1.5 (+5 %),
    kappa is a sqrt(w ln 2) at x = 0, and the relative change from the hard switch is 6.7e-4 at
    x = 5 w and below 1e-10 from x = 20 w."""
    ml, nu = INVISCID
    a = ml * np.sqrt(G * ALPHA * T / CP * ml**2 / 16.0)
    x = np.linspace(-40 * W, 40 * W, 8001)
    _, kc = _jax_kappa(x, ml, nu)
    h = x[1] - x[0]
    k2 = np.diff(kc, 2) / h**2
    assert np.max(np.abs(k2)) <= 1.05 * 0.0745 * a / W**1.5
    _, k0 = _jax_kappa(np.array([0.0, 5 * W, 20 * W, 40 * W]), ml, nu)
    assert k0[0] == pytest.approx(a * np.sqrt(W * np.log(2.0)), rel=1e-12)
    rel = k0[1:] / (a * np.sqrt(np.array([5, 20, 40]) * W)) - 1.0
    assert rel[0] == pytest.approx(6.71e-4, rel=1e-2)
    assert np.all(np.abs(rel[1:]) < 1e-10)

    def figure():
        import matplotlib.pyplot as plt

        keep = slice(3000, 5002, 2)  # |x| <= 10 w, every 2nd point
        u = x[keep] / W
        hard = a * np.sqrt(np.maximum(x[keep], 0.0))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6))
        ax1.plot(u, hard / (a * np.sqrt(W)), '--', color='C1', label='hard switch')
        ax1.plot(
            u, kc[keep] / (a * np.sqrt(W)), '-', color='C0', lw=2.0, label='softplus drive'
        )
        ax1.set_ylabel(r'$\kappa/(a w^{1/2})$')
        ax1.set_xlim(-10, 10)
        ax1.set_ylim(0, 3.4)
        slope = np.gradient(kc, h)[keep] * np.sqrt(W) / a
        slope_hard = np.where(u > 0, 0.5 / np.sqrt(np.maximum(u, 1e-300)), 0.0)
        ax2.plot(u, slope_hard, '--', color='C1', label='hard switch')
        ax2.plot(u, slope, '-', color='C0', lw=2.0, label='softplus drive')
        fig.supxlabel(r'$x/w$, $x = -\mathrm{d}S/\mathrm{d}r$')
        ax2.set_ylabel(r'$(\mathrm{d}\kappa/\mathrm{d}x)\,w^{1/2}/a$')
        ax2.set_xlim(-10, 10)
        ax2.set_ylim(0, 1.2)
        ax2.set_yticks([0.0, 0.5, 1.0])
        for ax in (ax1, ax2):
            ax.set_xticks([-10, 0, 10])
        opaque_legend(ax2, loc='upper left', bbox_to_anchor=(1.02, 1.0))
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'mlt_switch_width_law')


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    st.floats(10.0, 1.0e6),
    st.sampled_from([1.0, -1.0]),
    st.sampled_from([(INVISCID, 0.0), (VISCOUS, 10.0)]),
)
def test_the_law_outside_10_widths_stays_within_its_tail(u, sign, case):
    """At x = sign u w with u >= 10 the law differs from the hard switch at the same state only by
    its tail: on an unstable face (x > 0) kappa_h and kappa_c change by at most 2 exp(-u) relative,
    and from u = 50 not at all; on a stable face kappa_h is at most floor exp(-u) plus kappa_c of
    the drive w exp(-u)."""
    (ml, nu), floor = case
    x = np.array([0.0, sign * u * W])
    kh, kc = _jax_kappa(x, ml, nu, floor)
    kh0, kc0 = _jax_kappa(x, ml, nu, floor, w=0.0)
    if sign > 0:
        for k, k0 in ((kh[1], kh0[1]), (kc[1], kc0[1])):
            assert abs(k / k0 - 1.0) <= 2.0 * np.exp(-u)
            assert u < 50.0 or k == k0
    else:
        assert kh[1] <= (floor * np.exp(-u) + _kc(W * np.exp(-u), ml, nu)) * (1.0 + 1e-12)


def test_the_numpy_law_outside_10_widths_stays_within_its_tail():
    """The same bound on the NumPy state at one fixed entropy profile: faces at dS/dr = -u w with u
    from 10 to 1e4 change kappa_h and kappa_c by at most 2 exp(-u) relative to the hard switch, and
    from u = 50 not at all; the floor of 1e8 m2/s sets kappa_h up to u = 1e3."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=40)
    p.energy.kappah_floor = 1.0e8
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    rs = np.asarray(s._r_stag_flat)
    u = np.logspace(1, 4, 19)
    g = np.zeros(rs.size - 1)
    g[: u.size] = -u * W
    y = 3000.0 + np.concatenate([[0.0], np.cumsum(g * np.diff(rs))])
    k = {}
    for w in (W, 0.0):
        s.state._mlt_switch_width = w
        s._dSdt_single(0.0, y)
        k[w] = (np.ravel(s.state._eddy_diffusivity).copy(), np.ravel(s.state._kappac).copy())
    faces = slice(1, 1 + u.size)
    u = -np.ravel(s.state._dSdr)[faces] / W  # the mesh gradient, within 1e-4 of the target
    np.testing.assert_allclose(u, np.logspace(1, 4, 19), rtol=1e-4)
    for got, ref in zip(k[W], k[0.0]):
        rel = np.abs(got[faces] / ref[faces] - 1.0)
        assert np.all(rel <= 2.0 * np.exp(-u))
        assert np.array_equal(got[faces][u >= 50.0], ref[faces][u >= 50.0])
    assert np.all(k[W][0][faces][u <= 1e3] == pytest.approx(1.0e8, rel=1e-3))


@pytest.mark.slow
@pytest.mark.reference_pinned
@needs_eos
@pytest.mark.parametrize('no_floor', [False, True], ids=['floor', 'no-floor'])
def test_numpy_and_jax_rhs_agree_inside_the_band(no_floor):
    """On a state whose interior gradients lie in [-3 w, 3 w] the numpy and JAX RHS agree to
    5e-10, and the width changes the numpy RHS there (the check is not vacuous). The floor of
    the harness exceeds the mixing-length diffusivity there; without it the drive sets kappa_h."""
    from aragog.jax.solver import dSdt_core_module
    from tests.test_jax_dsdt_core_module import (
        _build_jax_pieces,
        _build_numpy_solver,
        entropy_eos_copy,
    )

    solver = _build_numpy_solver(entropy_eos_copy(identity_alpha=True))
    if no_floor:
        solver.parameters.energy.kappah_floor = solver.state._kappah_floor = 0.0
    args = _build_jax_pieces(solver)
    n = solver._n_stag
    assert solver.state._mlt_switch_width == args[1].mlt_switch_width == W
    r = np.asarray(args[2].radii_stag, dtype=float)
    c = 3.0 * np.sin(np.arange(1, n))  # gradient / w on the interior faces
    y = np.asarray(solver._S0, dtype=float).copy()
    y[:n] = y[:n].mean() + np.concatenate([[0.0], np.cumsum(-c * W * np.diff(r))])
    f_np = np.asarray(solver.dSdt(0.0, y)).ravel()
    g = np.asarray(solver.state._dSdr, dtype=float)[1:-1] / W
    assert np.all(np.abs(g) < 3.5) and (g > 0).any() and (g < 0).any(), g
    f_jax = np.asarray(dSdt_core_module(0.0, jnp.asarray(y), args)).ravel()
    # the hard switch (w = 0) pair differs by 1.3e-10 on this state: rates cancel face fluxes
    np.testing.assert_allclose(f_np, f_jax, rtol=5e-10, atol=1e-30)
    solver.state._mlt_switch_width = 0.0
    f_hard = np.asarray(solver.dSdt(0.0, y)).ravel()
    assert np.max(np.abs(f_hard[:n] - f_np[:n]) / np.abs(f_np[:n])) > 1e-3


@pytest.mark.parametrize('w', [0.0, 3.0e-8])
def test_the_configured_width_reaches_the_numpy_state(w):
    """A width other than the default reaches the numpy state of the solver."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=20)
    p.energy.mlt_switch_width = w
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    assert s.state._mlt_switch_width == w


def test_jax_factory_with_another_width_is_refused():
    """A JAX factory or RHS whose PhaseParams carry another width than the config is refused."""
    from types import SimpleNamespace

    from aragog.solver.entropy_solver import EntropySolver

    solver = EntropySolver.__new__(EntropySolver)
    solver.parameters = SimpleNamespace(energy=SimpleNamespace(mlt_switch_width=W))
    other = PhaseParams(mlt_switch_width=0.0)
    with pytest.raises(ValueError, match=r'mlt_switch_width \(0\.0\) does not match'):
        solver.set_jax_cvode_factory(None, phase_params=other)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        solver._check_jax_factory_width(SimpleNamespace(phase_params=other))
    solver.set_jax_cvode_factory(None, phase_params=PhaseParams())
    solver._check_jax_factory_width(SimpleNamespace(phase_params=PhaseParams()))
    solver._check_jax_factory_width(lambda: None)  # a factory without PhaseParams is kept


@pytest.mark.parametrize('bad', [-1e-300, -1.0, float('nan'), float('inf')])
@pytest.mark.parametrize('name', ['kappa_h', 'kappa_c'])
def test_negative_or_non_finite_diffusivity_is_refused(bad, name):
    """A finite state with a negative or non-finite kappa_h or kappa_c raises; a non-finite
    gradient or property is not checked."""
    from aragog.solver.entropy_state import check_mlt_diffusivities

    dsdr, good = np.array([-1e-8, 0.0, 1e-8]), np.array([1.0, 0.0, 2.0])
    k = good.copy()
    k[1] = bad
    pair = (k, good) if name == 'kappa_h' else (good, k)
    with pytest.raises(RuntimeError, match=rf'{name}\[1\]'):
        check_mlt_diffusivities(dsdr, *pair)
    check_mlt_diffusivities(dsdr, good, good)
    check_mlt_diffusivities(np.array([-1e-8, float('nan'), 1e-8]), *pair)
    check_mlt_diffusivities(dsdr, *pair, (good, np.array([1.0, float('inf'), 1.0])))
    with pytest.raises(RuntimeError, match=rf'{name}\[1\]'):
        check_mlt_diffusivities(dsdr, *pair, (good, good))


def test_a_state_with_a_non_finite_temperature_is_not_checked():
    """A trial state of a numeric Jacobian can overflow the temperature at one node; the state
    update then returns its non-finite diffusivities to the integrator instead of raising."""
    from tests.test_output_boundary_flux import _solver

    s = _solver(4, 1, 'gradient')
    y = np.array(s._S0, dtype=float)
    y[-2] = 149.0  # dS/dr at the top node: the surface entropy overflows the test EOS
    s._dSdt_single(0.0, y)
    assert np.isinf(np.asarray(s.state.phase_basic.temperature()).ravel()[-1])
    assert np.isnan(s.state._eddy_diffusivity[-1])


@needs_eos
def test_state_update_checks_the_diffusivities(monkeypatch):
    """Every numpy state update passes its dS/dr, kappa_h, kappa_c and properties to the check."""
    import aragog.solver.entropy_state as es
    from tests.test_cmb_closure_ledger import _solver

    seen = []
    monkeypatch.setattr(es, 'check_mlt_diffusivities', lambda *a: seen.append(a))
    s = _solver(0.9, core_bc='quasi_steady', solver_method='cvode')
    s._dSdt_single(0.0, np.asarray(s._S0, dtype=float))
    assert seen, 'the state update did not call the check'
    dsdr, kh, kc, inputs = seen[-1]
    assert len(inputs) == 5 and inputs[1] is not None
    assert dsdr is s.state._dSdr and kh is s.state._eddy_diffusivity and kc is s.state._kappac


@pytest.mark.smoke
@needs_eos
def test_a_failed_diffusivity_check_inside_cvode_reaches_the_caller(monkeypatch):
    """A failed check_mlt_diffusivities in the NumPy CVODE right-hand side ends the call with its
    own error and message, not with a CVODE failure code."""
    from aragog.solver import entropy_state
    from tests.test_cmb_closure_ledger import _solver

    real, calls = entropy_state.check_mlt_diffusivities, []

    def negated(dsdr, kappa_h, kappa_c, inputs=()):
        calls.append(1)  # the first evaluations run before CVODE starts
        real(dsdr, kappa_h if len(calls) < 20 else -np.abs(kappa_h) - 1.0, kappa_c, inputs)

    monkeypatch.setattr(entropy_state, 'check_mlt_diffusivities', negated)
    solver = _solver(0.9, end_time=20.0, solver_method='cvode')
    with pytest.raises(RuntimeError, match=r'mixing-length kappa_h\[0\] = ') as info:
        solver.solve()
    assert type(info.value).__name__ == 'MLTDiffusivityError'
    assert any('_cvode' in f.name or 'rhs_fn' in f.name for f in info.traceback), (
        'not raised in CVODE'
    )


def test_the_w0_builder_omits_the_width_where_the_law_has_none(monkeypatch):
    """The hard-switch keyword is mlt_switch_width = 0 where PhaseParams has the field and empty
    at a commit without it, so the builder runs at its own source commit."""
    import dataclasses

    import aragog.jax.phase as phase
    from tests.reference.build_mlt_switch_width_w0 import w0_keyword

    assert w0_keyword() == {'mlt_switch_width': 0.0}

    @dataclasses.dataclass
    class Old:
        kappah_floor: float = 0.0

    monkeypatch.setattr(phase, 'PhaseParams', Old)
    assert w0_keyword() == {}
