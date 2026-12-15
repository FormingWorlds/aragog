"""The width w of the mixing-length switch at dS/dr = 0 (``energy.mlt_switch_width``).

With w > 0 the drive of the law is the softplus ``d = w ln(1 + exp(x / w))`` of ``x = -dS/dr``
and the weight of the kappa_h floor and of kappa_c is the logistic ``1 / (1 + exp(-x / w))``; with
w = 0 the law keeps its hard switch (``tests/reference/mlt_switch_width_w0.npz`` holds its outputs).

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
from aragog.solver.entropy_state import MLTDiffusivityError
from aragog.utilities import tanh_weight
from tests.conftest import assert_legend_clear, needs_eos, opaque_legend
from tests.reference.build_mlt_switch_width_w0 import REGIMES, X, build
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

W = 1.0e-8  # width of the smooth switch, the default
REF = Path(__file__).parent / 'reference' / 'mlt_switch_width_w0.npz'
G, ALPHA, T, CP = 9.81, 3.0e-5, 4000.0, 1000.0  # the fields of _mesh and _phase
# rtol per key group of the stored reference: 4 to 10 times the largest spread measured between
# macOS arm64 and Linux x86-64 (1.19e-10 in dS/dt, 2.42e-11 in kappa, 5.33e-12 in dS/dr, 0 in JAX).
REF_RTOL = {'_dSdt': 5e-10, '_kh': 1e-10, '_kc': 1e-10, '_dSdr': 5e-11}
TAIL_ULP = 4  # the two numpy laws differ by 1 ulp in the tail on Linux x86-64, by 0 on macOS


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


@settings(max_examples=80, deadline=None, derandomize=True)
@given(
    st.one_of(
        st.booleans(),
        st.none(),
        st.text(max_size=3),
        st.floats(max_value=-1e-300),
        st.floats(5e-324, 1e-30, exclude_max=True),
        st.floats(1e3, 1e308, exclude_min=True),
        st.just(10**400),
        st.just(float('nan')),
        st.just(float('inf')),
        st.just(float('-inf')),
        st.lists(st.floats(0, 1), min_size=1, max_size=2),
    )
)
def test_width_rejects_values_outside_its_domain(value):
    """Booleans, None, strings, negatives, widths in (0, 1e-30) or above 1e3, NaN, +-inf and arrays
    are refused."""
    with pytest.raises(ValueError, match='mlt_switch_width'):
        check_mlt_switch_width(value)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        _energy(mlt_switch_width=value)
    with pytest.raises(ValueError, match='mlt_switch_width'):
        PhaseParams(mlt_switch_width=value)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.floats(1e-6, 1e6), st.sampled_from([1.0, -1.0]))
def test_the_law_at_the_width_limits_is_finite(g, sign):
    """At w = 1e-30 and w = 1e3 the law gives finite kappa_h and kappa_c for |dS/dr| up to 1e6."""
    for ml, nu in (INVISCID, VISCOUS):
        for w in (1e-30, 1e3):
            kh, kc = _jax_kappa(np.array([sign * g, sign * g]), ml, nu, floor=10.0, w=w)
            assert np.all(np.isfinite(kh)) and np.all(np.isfinite(kc)), (g, sign, w, kh, kc)


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.one_of(st.just(0.0), st.just(1e-30), st.just(1e3), st.floats(1e-30, 1e3)))
def test_width_accepts_finite_non_negative_values(value):
    """0 and every float from 1e-30 to 1e3 are kept."""
    check_mlt_switch_width(value)
    assert _energy(mlt_switch_width=value).mlt_switch_width == value
    assert PhaseParams(mlt_switch_width=value).mlt_switch_width == value


@settings(max_examples=40, deadline=None, derandomize=True)
@given(st.floats(1e-30, 1e3), st.floats(1e-300, 1e3))
def test_width_above_zero_with_a_threshold_is_refused(w, D):
    """w > 0 replaces the switch that D shifts, so w > 0 with D > 0 is refused; w = 0 with D is
    kept."""
    with pytest.raises(ValueError, match='convective_threshold'):
        _energy(mlt_switch_width=w, convective_threshold=D)
    with pytest.raises(ValueError, match='convective_threshold'):
        PhaseParams(mlt_switch_width=w, convective_threshold=D)
    assert _energy(mlt_switch_width=0.0, convective_threshold=D).convective_threshold == D


def test_a_threshold_at_the_default_width_names_the_way_out():
    """A convective_threshold > 0 at the default width is refused with the setting that keeps it."""
    with pytest.raises(
        ValueError, match=r'set mlt_switch_width = 0 to use convective_threshold'
    ):
        _energy(convective_threshold=1e-6)


def test_width_default_is_shared():
    """The parser, the config schema and the JAX parameters share the default 1e-8."""
    from aragog.parser import _EnergyParameters

    assert MLT_SWITCH_WIDTH_DEFAULT == W
    assert _energy().mlt_switch_width == W
    assert PhaseParams().mlt_switch_width == W
    fields = _EnergyParameters.__dataclass_fields__['mlt_switch_width']
    assert fields.default == W


@needs_eos
def test_zero_width_is_the_hard_switch_of_the_stored_reference(validation_plot):
    """At w = 0 both paths give the stored outputs of the hard-switch law (JAX compute_mlt on 14
    gradients x 2 thresholds x 3 regimes; numpy RHS, kappa_h, kappa_c, dS/dr on 9 profiles).
    The JAX outputs hold to 1e-12 and the numpy outputs to REF_RTOL of their group: the same
    source gives up to 1.19e-10 relative between Linux x86-64 and macOS in the numpy dS/dt.
    The plot shows the JAX kappa_h at D = 0 on the unstable gradients, stored and new."""
    ref = np.load(REF)
    new = build({'mlt_switch_width': 0.0})
    assert sorted(new) == sorted(k for k in ref.files if k != 'source_commit')
    assert {k: np.shape(v) for k, v in new.items()} == {k: ref[k].shape for k in new}
    bad = {}
    for key, value in new.items():
        rtol = next(
            (r for end, r in REF_RTOL.items() if key.startswith('np_') and key.endswith(end)),
            1e-12,
        )
        if not np.allclose(value, ref[key], rtol=rtol, atol=0.0):
            bad[key] = float(np.max(np.abs(value - ref[key]) / np.abs(ref[key]).clip(1e-300)))
    assert not bad, f'max relative difference per key: {bad}'
    unstable = X < 0.0

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        names = ('floor-resolving', 'inviscid', 'viscous')
        for i, ((ml, nu), name) in enumerate(zip(REGIMES, names)):
            key = f'jax_D0_ml{ml:g}_nu{nu:g}_kh'
            c = f'C{i}'
            ax.plot(
                -X[unstable],
                new[key][unstable],
                '-',
                color=c,
                lw=1.2,
                label=name,
            )
            ax.plot(-X[unstable], ref[key][unstable], 'o', color=c, ms=5, mfc='none')
        ax.plot([], [], 'o', color=plt.rcParams['text.color'], mfc='none', label='stored')
        ax.set(
            xscale='log',
            yscale='log',
            xlabel='$-\\partial S/\\partial r$ [J kg$^{-1}$ K$^{-1}$ m$^{-1}$]',
            ylabel='$\\kappa_h$ [m$^2$ s$^{-1}$]',
        )
        legend = fig.legend(
            loc='center left', bbox_to_anchor=(0.62, 0.5), fontsize=8, frameon=False
        )
        fig.tight_layout(rect=(0.0, 0.0, 0.61, 1.0))
        fig.canvas.draw()  # the legend stays outside the axes, so it crosses no line
        assert not legend.get_window_extent().overlaps(ax.get_window_extent())
        return fig

    validation_plot(figure, 'mlt_switch_zero_width_kappa_h')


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
    """kappa_h and kappa_c of the smooth law from its closed form (rheology off, eddy factors 1):
    kappa_c is kh_raw times the logistic weight 1 / (1 + exp(u)), u = -x / w."""
    kh_raw = _kc(W * np.logaddexp(0.0, x / W), ml, nu)
    weight = expit(x / W) * float(tanh_weight(jnp.asarray(phi), 0.4, 0.15))
    return np.maximum(kh_raw, floor * weight), kh_raw * expit(x / W)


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
def test_the_smooth_law_matches_its_closed_form(regime):
    """compute_mlt equals the closed form of the smooth law to 1e-12 on x in [-100 w, 100 w] and on |x|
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


@pytest.mark.slow
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
@pytest.mark.timeout(120)
def test_the_smooth_law_curvature_is_bounded_and_converges_outside_the_band(validation_plot):
    """On the inviscid branch kappa = a sqrt(d): |kappa''| stays below 0.0745 a / w^1.5 (+5 %),
    kappa is a sqrt(w ln 2) at x = 0, and the relative change from the hard switch is 6.7e-4 at
    x = 5 w and below 1e-10 from x = 20 w."""
    ml, nu = INVISCID
    a = ml * np.sqrt(G * ALPHA * T / CP * ml**2 / 16.0)
    x = np.linspace(-40 * W, 40 * W, 8001)
    # kappa_h at floor 0 is kh_raw of the drive; node 0 (CMB rule) is a dummy, 1 compile
    kh, _ = _jax_kappa(np.concatenate([x[:1], x, [0.0, 5 * W, 20 * W, 40 * W]]), ml, nu)
    kh, k0 = kh[1:-4], kh[-4:]
    h = x[1] - x[0]
    k2 = np.diff(kh, 2) / h**2
    assert np.max(np.abs(k2)) <= 1.05 * 0.0745 * a / W**1.5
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
            u, kh[keep] / (a * np.sqrt(W)), '-', color='C0', lw=2.0, label='softplus drive'
        )
        ax1.set_ylabel(r'$\kappa/(a w^{1/2})$')
        ax1.set_xlim(-10, 10)
        ax1.set_ylim(0, 3.4)
        slope = np.gradient(kh, h)[keep] * np.sqrt(W) / a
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


def _const_solver(grad):
    """NumPy solver on the 40-node constant-property mesh with a kappa_h floor of 1e8 m2/s, and
    the entropy profile whose face gradients are ``grad(number of faces)``."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=40)
    p.energy.kappah_floor = 1.0e8
    p.energy.mlt_switch_width = W
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    rs = np.asarray(s._r_stag_flat)
    return s, 3000.0 + np.concatenate([[0.0], np.cumsum(grad(rs.size - 1) * np.diff(rs))])


def test_the_numpy_law_outside_10_widths_stays_within_its_tail():
    """The same bound on the NumPy state at one fixed entropy profile: faces at dS/dr = -u w with u
    from 10 to 1e4 change kappa_h and kappa_c by at most 2 exp(-u) relative to the hard switch, and
    and from u = 50 by at most TAIL_ULP ulp; the floor of 1e8 m2/s sets kappa_h up to u = 1e3.
    Where 2 exp(-u) underflows, the bound is TAIL_ULP eps."""
    u = np.logspace(1, 4, 19)
    s, y = _const_solver(lambda n: np.concatenate([-u * W, np.zeros(n - u.size)]))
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
        assert np.all(rel <= np.maximum(2.0 * np.exp(-u), TAIL_ULP * np.finfo(float).eps))
        np.testing.assert_array_max_ulp(
            got[faces][u >= 50.0], ref[faces][u >= 50.0], maxulp=TAIL_ULP
        )
    assert np.all(k[W][0][faces][u <= 1e3] == pytest.approx(1.0e8, rel=1e-3))


def test_the_numpy_law_inside_the_band_matches_its_closed_form():
    """Inside the band, |dS/dr| <= 3 w, the NumPy state gives kappa_c of the hard switch at the drive
    w ln(1 + exp(-u)) times the logistic weight 1 / (1 + e^u), and a kappa_h floor share
    proportional to the same weight."""
    u = np.linspace(-3.0, 3.0, 13)
    faces = slice(1, 1 + u.size)
    out = {}
    for w, g in ((W, u * W), (0.0, -W * np.logaddexp(0.0, -u))):
        s, y = _const_solver(lambda n, g=g: np.concatenate([g, np.full(n - g.size, -1.0e-3)]))
        s.state._mlt_switch_width = w
        s._dSdt_single(0.0, y)
        out[w] = [np.ravel(a)[faces].copy() for a in (s.state._dSdr, s.state._kappac)]
        out[w].append(np.ravel(s.state._eddy_diffusivity)[faces].copy())
    g, kc, kh = out[W]
    # the mesh gradients differ by 1e-5; kappa_c carries the logistic weight 1 / (1 + exp(u))
    np.testing.assert_allclose(kc, out[0.0][1] * expit(-g / W), rtol=1e-4)
    share = kh / expit(-g / W)
    assert np.all(kh > kc) and np.ptp(share) <= 1e-12 * share[0]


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
    same = PhaseParams(mlt_switch_width=W)
    solver.set_jax_cvode_factory(None, phase_params=same)
    solver._check_jax_factory_width(SimpleNamespace(phase_params=same))
    solver._check_jax_factory_width(lambda: None)  # a factory without PhaseParams is kept


def _not_checked(*args):
    """Fail if the diffusivity check raises on a state it must skip."""
    from aragog.solver.entropy_state import check_mlt_diffusivities

    try:
        check_mlt_diffusivities(*args)
    except MLTDiffusivityError as err:
        pytest.fail(f'a state with a non-finite input was checked: {err}')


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
    _not_checked(np.array([-1e-8, float('nan'), 1e-8]), *pair)
    _not_checked(dsdr, *pair, (good, np.array([1.0, float('inf'), 1.0])))
    with pytest.raises(RuntimeError, match=rf'{name}\[1\]'):
        check_mlt_diffusivities(dsdr, *pair, (good, good))


def test_a_state_with_a_non_finite_temperature_is_not_checked():
    """A trial state of a numeric Jacobian can overflow the temperature at one node; the state
    update then returns its non-finite diffusivities to the integrator instead of raising."""
    from tests.test_output_boundary_flux import _solver

    s = _solver(4, 1, 'gradient')
    y = np.array(s._S0, dtype=float)
    y[-2] = 149.0  # dS/dr at the top node: the surface entropy overflows the test EOS
    try:
        s._dSdt_single(0.0, y)
    except MLTDiffusivityError as err:
        pytest.fail(f'a state with a non-finite temperature was checked: {err}')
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


@pytest.mark.parametrize('w', [W, 0.0])
def test_update_hands_the_switch_law_to_the_cmb_check(w):
    """On a stable CMB at dS/dr = 1.3 w under a floor of 1e8 m2/s, node 0 keeps the logistic share
    of its floor with w > 0 and none with w = 0; the CMB check takes the law of the state, so the
    update passes in both cases (the hard-switch check refuses the smooth share)."""
    s, y = _const_solver(lambda n: np.full(n, 1.28 * W))
    s.state._mlt_switch_width = w
    s._dSdt_single(0.0, y)
    assert float(np.ravel(s.state._dSdr)[0]) == pytest.approx(1.28 * W, rel=0.05)
    kh_mlt_1, kh_floor_0 = s.state._cmb_kh_inputs
    kh_0 = float(np.ravel(s.state._eddy_diffusivity)[0])
    if w:
        assert kh_floor_0 > 1e3 * kh_mlt_1 and kh_0 == kh_floor_0
    else:
        assert kh_floor_0 == 0.0 and kh_0 == kh_mlt_1


@needs_eos
def test_a_threshold_set_after_the_config_stops_the_solver_build():
    """A convective_threshold set on the parameters after construction, next to w > 0, is
    refused when the solver builds its state."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.conftest import EOS_DIR, entropy_eos_copy
    from tests.test_cmb_closure_ledger import _build_parameters

    params = _build_parameters(core_bc='energy_balance', n_nodes=15, inner_boundary_condition=1)
    params.energy.mlt_switch_width = W
    params.energy.convective_threshold = 1e-6
    with pytest.raises(ValueError, match='needs convective_threshold 0'):
        EntropySolver(params, entropy_eos=entropy_eos_copy(EOS_DIR)).initialize()


@pytest.mark.parametrize('regime', [INVISCID, VISCOUS], ids=['inviscid', 'viscous'])
def test_the_cmb_node_takes_the_floor_of_node_0_in_jax(regime):
    """With distinct gradient and melt fraction at nodes 0 and 1, compute_mlt sets kappa_h[0] to
    max(kappa_mlt[1], floor expit(-g0 / w) ramp(phi0)), the floor of node 0, to 1e-12."""
    import equinox as eqx

    ml, nu = regime
    x = np.array([-1.28, 20.0, 3.0, -4.0]) * W  # x = -dS/dr
    phi = np.array([0.2, 1.0, 0.6, 0.5])
    n, floor = x.size, 10.0
    ph = eqx.tree_at(lambda q: q.kinematic_viscosity, _phase(n, phi), jnp.full(n, nu))
    p = PhaseParams(kappah_floor=floor, phi_rheo=0.4, phi_width=0.15, mlt_switch_width=W)
    kh, _ = compute_mlt(jnp.asarray(-x), ph, _mesh(n, ml=ml), p)
    ramp = np.asarray(tanh_weight(jnp.asarray(phi), 0.4, 0.15))
    floor_0 = floor * expit(x[0] / W) * ramp[0]
    assert floor_0 != pytest.approx(floor * expit(x[1] / W) * ramp[1], rel=1e-3)
    kc_1 = _kc(W * np.logaddexp(0.0, x[1] / W), ml, nu)
    assert float(kh[0]) == pytest.approx(max(kc_1, floor_0), rel=1e-12)


def test_the_cmb_node_takes_the_floor_of_node_0_in_numpy():
    """The NumPy state: at dS/dr = 1.28 w on face 0 and -20 w on face 1, kappa_h[0] is
    max(kappa_mlt[1], floor expit(-g0 / w) ramp(phi0)) to 1e-12."""
    s, y = _const_solver(lambda n: np.concatenate([[1.28 * W, -20.0 * W], np.zeros(n - 2)]))
    s._dSdt_single(0.0, y)
    st_ = s.state
    g0 = float(np.ravel(st_._dSdr)[0])
    assert g0 == pytest.approx(1.28 * W, rel=0.05)
    phi0 = float(np.ravel(st_.phase_basic.melt_fraction())[0])
    ramp = float(
        tanh_weight(np.asarray(phi0), st_.phase_basic._phi_rheo, st_.phase_basic._phi_width)
    )
    floor_0 = 1.0e8 * expit(-g0 / W) * ramp
    kh_mlt_1 = st_._cmb_kh_inputs[0]
    assert float(np.ravel(st_._eddy_diffusivity)[0]) == pytest.approx(
        max(kh_mlt_1, floor_0), rel=1e-12
    )
    assert floor_0 > 1e3 * kh_mlt_1
