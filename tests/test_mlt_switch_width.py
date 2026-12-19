"""The width w of the mixing-length switch at dS/dr = 0 (``energy.mlt_switch_width``).

With w > 0 the drive of the law is ``d = x^2 / (x + w)`` of ``x = -dS/dr > 0`` and 0 otherwise,
and the weight of the kappa_h floor and of a scaled kappa_c is the ramp ``r(x)``
(``tests/test_mlt_onset_law.py``); with w = 0 the law is the hard switch of the stored code except at the CMB node (``tests/reference/mlt_switch_width_w0.npz`` holds the outputs of that code).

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

from aragog.config.energy import (
    MLT_SWITCH_WIDTH_DEFAULT,
    EnergyConfig,
    check_mlt_switch_width,
)
from aragog.jax.phase import RE_CRIT, PhaseParams, compute_mlt
from aragog.solver.entropy_state import MLTDiffusivityError
from tests.conftest import needs_eos
from tests.reference.build_mlt_switch_width_w0 import REGIMES, X, build
from tests.test_jax_kappah_floor_mask import _mesh, _phase

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

W = 1.0e-8  # width of the smooth switch, the default
REF = Path(__file__).parent / 'reference' / 'mlt_switch_width_w0.npz'
G, ALPHA, T, CP = 9.81, 3.0e-5, 4000.0, 1000.0  # the fields of _mesh and _phase
# rtol per key group of the stored reference: 4 to 10 times the largest spread measured between
# macOS arm64 and Linux x86-64 (1.19e-10 in dS/dt, 2.42e-11 in kappa, 5.33e-12 in dS/dr, 0 in JAX).
REF_RTOL = {'_dSdt': 5e-10, '_kh': 1e-10, '_kc': 1e-10, '_dSdr': 5e-11}
# kappa_h at the CMB node of 4 NumPy profiles: (stored value, value of this law). The stored code
# sets max(kappa_h of node 1, floor of node 0) there; this law takes the gradient of node 0.
CMB_NODE_KH = {
    'np_d0_kh': (2.5720752321566637e-19, 0.0),
    'np_d-0.002_kh': (25.81557059783354, 9.974522441487345),
    'np_d-0.02_kh': (81.63598844321261, 9.974522692922202),
    'np_d-20_kh': (2581.074494230627, 9.97480026499955),
}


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
def test_zero_width_is_the_stored_law_except_at_the_cmb_node(validation_plot):
    """At w = 0 both paths give the stored outputs of the hard-switch law of the commit that
    ``source_commit`` names (JAX compute_mlt on 14 gradients x 2 thresholds x 3 regimes; numpy
    RHS, kappa_h, kappa_c, dS/dr on 9 profiles), except the numpy kappa_h at the CMB node of the
    4 profiles in CMB_NODE_KH, which holds both values. The JAX outputs hold to 1e-12 and the
    numpy outputs to REF_RTOL of their group: the same source gives up to 1.19e-10 relative
    between Linux x86-64 and macOS in the numpy dS/dt.
    The plot shows the JAX kappa_h at D = 0 on the unstable gradients, stored and new."""
    ref = np.load(REF)
    new = build({'mlt_switch_width': 0.0})
    assert sorted(new) == sorted(k for k in ref.files if k != 'source_commit')
    assert {k: np.shape(v) for k, v in new.items()} == {k: ref[k].shape for k in new}
    expect = {k: ref[k] for k in new}
    for key, (stored, law) in CMB_NODE_KH.items():
        assert ref[key][0] == stored, key
        expect[key] = np.concatenate(([law], ref[key][1:]))
    bad = {}
    for key, value in new.items():
        rtol = next(
            (r for end, r in REF_RTOL.items() if key.startswith('np_') and key.endswith(end)),
            1e-12,
        )
        if not np.allclose(value, expect[key], rtol=rtol, atol=0.0):
            bad[key] = float(
                np.max(np.abs(value - expect[key]) / np.abs(expect[key]).clip(1e-300))
            )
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


def test_zero_width_never_takes_the_onset_path(monkeypatch):
    """Canary: onset_ramp, used only by the onset law, is not called at w = 0 and is at w > 0."""
    import aragog.jax.phase as phase

    calls = []
    real = phase.onset_ramp

    def spy(*a):
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(phase, 'onset_ramp', spy)
    n = 6
    x = jnp.linspace(-1e-7, 1e-7, n)
    with jax.disable_jit():
        compute_mlt(x, _phase(n, np.full(n, 0.6)), _mesh(n), PhaseParams(mlt_switch_width=0.0))
        assert calls == []
        compute_mlt(x, _phase(n, np.full(n, 0.6)), _mesh(n), PhaseParams(mlt_switch_width=W))
    assert calls


INVISCID, VISCOUS = (1e5, 1e-6), (1e5, 1e12)


def _jax_kappa(x, ml, nu, floor=0.0, phi=1.0, w=W):
    import equinox as eqx

    n = x.size
    ph = eqx.tree_at(
        lambda q: q.kinematic_viscosity, _phase(n, np.full(n, phi)), jnp.full(n, nu)
    )
    p = PhaseParams(kappah_floor=floor, phi_rheo=0.4, phi_width=0.15, mlt_switch_width=w)
    kh, kc = compute_mlt(jnp.asarray(-x), ph, _mesh(n, ml=ml), p)
    return np.asarray(kh), np.asarray(kc)


@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None, derandomize=True)
@given(
    st.floats(1.0, 1.0e6),
    st.sampled_from([1.0, -1.0]),
    st.sampled_from([(INVISCID, 0.5), (VISCOUS, 1.0)]),
)
def test_the_law_from_one_width_is_the_hard_switch_at_the_drive(u, sign, case):
    """At x = sign u w with u >= 1 the ramp is 1, so kappa_h and kappa_c are those of the hard
    switch times (d / x)^p = (u / (u + 1))^p to 1e-12, with p = 1/2 on the inviscid and 1 on the
    viscous branch: the law differs from the hard switch by w / x to first order. A stable face
    has kappa_h = kappa_c = 0 under both laws."""
    (ml, nu), p = case
    x = np.full(2, sign * u * W)
    for k, k0 in zip(_jax_kappa(x, ml, nu), _jax_kappa(x, ml, nu, w=0.0)):
        if sign > 0:
            assert np.all(k == pytest.approx(k0 * (u / (u + 1.0)) ** p, rel=1e-12))
        else:
            assert np.all(k == 0.0) and np.all(k0 == 0.0)


def _const_solver(grad, floor=1.0e8):
    """NumPy solver on the 40-node constant-property mesh with a kappa_h floor (1e8 m2/s), and
    the entropy profile whose face gradients are ``grad(number of faces)``."""
    from aragog.solver.entropy_solver import EntropySolver
    from tests.test_entropy_solver_const_properties_smoke import (
        _build_const_properties_parameters,
    )

    p = _build_const_properties_parameters(n_nodes=40)
    p.energy.kappah_floor = floor
    p.energy.mlt_switch_width = W
    s = EntropySolver(p, entropy_eos=None)
    s.initialize()
    rs = np.asarray(s._r_stag_flat)
    return s, 3000.0 + np.concatenate([[0.0], np.cumsum(grad(rs.size - 1) * np.diff(rs))])


def test_the_numpy_law_matches_its_closed_form_against_the_hard_switch():
    """On the NumPy state with the floor off, faces at dS/dr = -u w (u from 1e-2 to 1e4) give
    kappa_h = kappa_h(w = 0) (u / (u + 1))^p and kappa_c = kappa_c(w = 0) (u / (u + 1))^p r(u) to
    1e-12, p = 1/2 or 1 by the Reynolds number of the face, and faces at dS/dr >= 0 give 0 under
    both laws."""
    from aragog.utilities import onset_ramp

    u = np.logspace(-2, 4, 25)
    s, y = _const_solver(
        lambda n: np.concatenate([-u * W, [0.0, W, 1e-3], np.full(n - u.size - 3, -1e-3)])
    )
    s.state._kappah_floor = 0.0
    out = {}
    for w in (W, 0.0):
        s.state._mlt_switch_width = w
        s._dSdt_single(0.0, y)
        st_ = s.state
        out[w] = [np.ravel(a).copy() for a in (st_._eddy_diffusivity, st_._kappac)]
        out[w].append(np.ravel(st_._last_reynolds).copy())
    g = np.ravel(s.state._dSdr)
    faces, stable = slice(1, 1 + u.size), slice(1 + u.size, 4 + u.size)
    x = -g[faces]
    re = out[0.0][2][faces]
    assert np.all(np.abs(np.log10(re / RE_CRIT)) > 0.5)
    ratio = (x / (x + W)) ** np.where(re > RE_CRIT, 0.5, 1.0)
    np.testing.assert_allclose(out[W][0][faces], out[0.0][0][faces] * ratio, rtol=1e-12)
    np.testing.assert_allclose(
        out[W][1][faces], out[0.0][1][faces] * ratio * onset_ramp(g[faces], W), rtol=1e-12
    )
    assert np.all(g[stable] >= 0.0)
    for k in out[W][:2]:
        assert np.all(k[stable] == 0.0)
    # the hard switch drives dS/dr = 0 by 5e-31 (_smooth_abs_neg), so only dS/dr > 0 gives 0
    for k in out[0.0][:2]:
        assert np.all(k[stable][g[stable] > 0.0] == 0.0) and k[stable][0] > 0.0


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
    dsdr, kh, kc, inputs, _ = seen[-1]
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


@pytest.mark.parametrize(
    'w, edt, edc, flags',
    [
        (W, 1.0, 1.0, (True, True)),
        (W, -5.0, 1.0, (False, True)),
        (W, 1.0, -5.0, (True, False)),
        (0.0, 1.0, 1.0, (False, False)),
    ],
)
def test_update_hands_the_onset_law_to_the_diffusivity_check(monkeypatch, w, edt, edc, flags):
    """The state update asks for kappa_h and kappa_c 0 on stable faces exactly where the onset law
    acts: w > 0 and a positive eddy setting."""
    import aragog.solver.entropy_state as es

    seen = []
    monkeypatch.setattr(es, 'check_mlt_diffusivities', lambda *a: seen.append(a))
    s, y = _const_solver(lambda n: np.full(n, -1e-3))
    s.state._mlt_switch_width = w
    s.state._eddy_diff_thermal, s.state._eddy_diff_chem = edt, edc
    s._dSdt_single(0.0, y)
    assert seen and seen[-1][4] == flags


@pytest.mark.parametrize('name, k', [('kappa_h', 0), ('kappa_c', 1)])
def test_a_stable_face_with_onset_diffusivity_is_refused(name, k):
    """With the flag of a diffusivity set, a value above 0 on a face with dS/dr >= 0 raises; the
    same value on an unstable face, or with the flag unset, passes."""
    from aragog.solver.entropy_state import check_mlt_diffusivities

    dsdr, zero = np.array([-1e-8, 0.0, 1e-8]), np.zeros(3)
    for i, raises in ((0, False), (1, True), (2, True)):
        bad = zero.copy()
        bad[i] = 1e-300
        pair = (bad, zero) if k == 0 else (zero, bad)
        flags = (k == 0, k == 1)
        if raises:
            with pytest.raises(MLTDiffusivityError, match=rf'{name}\[{i}\]'):
                check_mlt_diffusivities(dsdr, *pair, (), flags)
        else:
            check_mlt_diffusivities(dsdr, *pair, (), flags)
        check_mlt_diffusivities(dsdr, *pair, (), (False, False))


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
