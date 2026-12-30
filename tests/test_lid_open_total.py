"""Atmosphere flux and conductive heat supply at fixed and variable lid cover."""

from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from aragog import surface_lid as sl
from aragog.lid_balance import SurfaceLaw, at_cover
from tests import test_lid_open_flux_instep as instep
from tests.conftest import entropy_eos_copy
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, needs_eos
from tests.test_lid_mush_base import _solver
from tests.test_lid_open_flux_instep import _eval, _state

pytestmark = pytest.mark.timeout(900)

FIELDS = (
    'open_lid_flux',
    'open_surface_slope',
    'open_skin_conductance',
    'open_lid_conductance',
)
# a call of the response cases: F' < G and G_l << G [W/m^2/K]; L and F_atm [W/m^2]
FP, G_SKIN, G_LID = 30.0, 200.0, 2.0
W_ROW = 0.7  # the lid weight of the row [-]
W_SET = (W_ROW, 0.5, 0.0, 1.0 - 1e-6, 1.0 - 1e-15, 1.0)


def _g_eff(w, Fp=FP, G=G_SKIN, Gl=G_LID):
    """``G_eff(w)`` written out here, apart from the code under test."""
    return 0.0 if Fp == 0.0 else G * Fp / (Fp + w * Gl + (1.0 - w) * G)


def _lid_call(w, F_open_total, F_grid=-200.0, T_s=500.0):
    """``lid_rates`` of a 1 m lid of constant properties held at ``T_s`` [K], weight ``w``."""
    # fixed_surface_state uses hypot(delta, delta_floor) for its conduction length.
    T_b, k = 1400.0, G_LID * np.hypot(1.0, sl.LID_DELTA_FLOOR)
    hv = sl.LidEnthalpy.linear(3000.0, 1200.0, T_b, 0.0)
    E = hv.profile_heat(0.0, T_s, T_b)
    surf = sl.fixed_surface_state(1.0, E, T_b, k, T_s, sl.LID_DELTA_FLOOR, hv)
    rates = sl.lid_rates(
        delta=1.0,
        E_lid=E,
        surf=surf,
        F_b=500.0,
        F_grid=F_grid,
        w=w,
        rho=3000.0,
        H_f=4.0e9,
        T_b=T_b,
        H_b=3.0e9,
        hv=hv,
        h_top=10.0,
        delta_lo=0.5,
        heating=0.0,
        F_open_total=F_open_total,
    )
    return rates, float(surf.F_s)


OFFSET = 75.0  # base temperature minus the reference temperature [K]


def _fixed(w, excess, flux=-200.0, slope=FP):
    """Fluxes at fixed cover for a linear lid profile and melt excess [K]."""
    law = SurfaceLaw(flux, slope, G_SKIN, OFFSET, excess, 1.0, 1.0, 1.0)
    return at_cover(law, G_LID, w)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('w', W_SET)
def test_the_surface_loss_closes_the_energy_sum_at_every_weight(w):
    """The area sum and the atmosphere equation give the same total loss."""
    sol = _fixed(w, 7.5)
    rates, lid = _lid_call(w, sol.open, T_s=1400.0 - sol.drop)
    want = _call_balance(w, 7.5)[1]
    assert lid == pytest.approx(sol.lid, rel=1e-12)
    assert rates.F_top == pytest.approx(want, rel=1e-12, abs=2e-10)
    row, _ = _lid_call(w, None, T_s=1400.0 - sol.drop)
    if w < 1.0 - 1e-12:
        assert abs(row.F_top - want) > 1e-6 * abs(want)
    assert rates.F_fluid - rates.F_top == pytest.approx(row.F_fluid - row.F_top, rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('w', W_SET)
def test_a_lid_at_its_call_flux_and_no_rise_loses_the_atmosphere_flux(w):
    """At a consistent starting point the flux equals the measured atmosphere flux."""
    lid, skin = G_LID * OFFSET, G_SKIN * (OFFSET + 7.5)
    flux = w * lid + (1.0 - w) * skin
    sol = _fixed(w, 7.5, flux=flux)
    assert sol.open == pytest.approx(flux - w * lid, rel=1e-12, abs=1e-12)
    rates, _ = _lid_call(w, sol.open, F_grid=flux, T_s=1400.0 - OFFSET)
    assert rates.F_top == pytest.approx(flux, rel=1e-12)


@pytest.mark.unit
def test_without_the_open_total_lid_rates_keeps_the_grid_form():
    """``F_open_total=None`` gives ``w F_s + (1 - w) F_grid``, bit for bit."""
    for w in (0.0, 0.3, 1.0):
        rates, F_s = _lid_call(w, None, F_grid=-200.0)
        assert rates.F_top == w * F_s + (1.0 - w) * -200.0
    assert _lid_call(0.3, None)[0].F_top != _lid_call(0.3, 0.0)[0].F_top


# --- 2. the response against the call balance --------------------------------------------


def _call_balance(w, excess, flux=-200.0, slope=FP, skin=G_SKIN, lid=G_LID):
    """Solve for the rise above the reference temperature [K] and total flux [W/m²]."""
    a = w * lid + (1.0 - w) * skin
    return np.linalg.solve(
        [[-slope, 1.0], [a, 1.0]], [flux, a * OFFSET + (1.0 - w) * skin * excess]
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
@pytest.mark.parametrize('w', (0.0, 0.5, W_ROW, 0.99))
def test_the_response_is_the_slope_of_the_call_balance(w):
    """The central difference of ``F_top`` in ``dT_m`` equals the slope of the call balance,
    ``(1 - w) G_eff(w)``, to 1e-6; the row-weight value ``(1 - w) G_eff(w_r)`` (at
    ``w != w_r``) and the denominator without ``w G_l`` (at ``w > 0``) fall outside."""
    h, dT_m = 1e-3, 4.0
    oracle = (_call_balance(w, dT_m + h)[1] - _call_balance(w, dT_m - h)[1]) / (2.0 * h)
    assert oracle == pytest.approx((1.0 - w) * _g_eff(w), rel=1e-6)

    def F_top(d):
        """Return the loss per total area [W/m²]."""
        return _fixed(w, d).net

    code = (F_top(dT_m + h) - F_top(dT_m - h)) / (2.0 * h)
    assert code == pytest.approx(oracle, rel=1e-6)
    row = (1.0 - w) * _g_eff(W_ROW)
    no_lid = (1.0 - w) * G_SKIN * FP / (FP + (1.0 - w) * G_SKIN)
    if w != W_ROW:
        assert abs(row - oracle) > 1e-6 * abs(oracle)
    if w > 0.0:
        assert abs(no_lid - oracle) > 1e-6 * abs(oracle)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_surface_warming_of_the_balance_is_the_response_over_the_slope():
    """``F' dT_s = (1 - w) G_eff(w) dT_m`` at every weight: the open part tracks the atmosphere
    along its own slope, not the skin conductance."""
    for w in np.linspace(0.0, 1.0, 11):
        dT_s, F = _call_balance(w, 10.0)
        rise = dT_s - _call_balance(w, 0.0)[0]
        assert FP * rise == pytest.approx((1.0 - w) * _g_eff(w) * 10.0, rel=1e-12, abs=1e-12)
        assert F == pytest.approx(-200.0 + FP * dT_s, rel=1e-12)


@pytest.mark.unit
@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_the_open_part_follows_the_call_balance(validation_plot):
    """Check flux and response at fixed cover against the two linear equations."""
    F_atm, dT_m, h = -200.0, 7.5, 1e-3
    ws = np.linspace(0.0, 1.0, 11)
    sums = []
    for w in ws:
        sol = _fixed(w, dT_m)
        want = _call_balance(w, dT_m)[1]
        assert abs(sol.net - want) <= 1e-12 * abs(F_atm)
        row = w * sol.lid + (1.0 - w) * F_atm
        if w < 1.0:
            assert abs(row - want) > 1e-6 * abs(want)
        sums.append((sol.net, want, row))
    sums = np.array(sums)

    resp = []
    for w in ws:
        oracle = (_call_balance(w, dT_m + h)[1] - _call_balance(w, dT_m - h)[1]) / (2.0 * h)
        code = (_fixed(w, dT_m + h).net - _fixed(w, dT_m - h).net) / (2.0 * h)
        assert code == pytest.approx(oracle, rel=1e-6, abs=1e-9)
        row = (1.0 - w) * _g_eff(W_ROW)
        if 0.0 < w < 1.0 and abs(w - W_ROW) > 1e-12:
            assert abs(row - oracle) > 1e-6 * abs(oracle)
        resp.append((code, oracle, row))
    resp = np.array(resp)
    err = np.max(np.abs(sums[:, 0] - sums[:, 1])) / (1e-12 * abs(F_atm))
    assert err <= 1.0

    def figure():
        """Compare loss and derivative as the lid closes."""
        import matplotlib.pyplot as plt

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 5.0))
        a1.plot(ws, sums[:, 1], color='C0', label='call balance')
        a1.plot(ws, sums[:, 0], 'o', ms=4, mfc='none', color='C1', label='code')
        a1.plot(ws, sums[:, 2], '--', color='C2', label='fixed open flux')
        a1.set(xlabel='Lid cover w', ylabel='Surface loss [W/m$^2$]')
        a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.37))
        a2.plot(ws, resp[:, 1], color='C0', label='call balance')
        a2.plot(ws, resp[:, 0], 'o', ms=4, mfc='none', color='C1', label='code')
        a2.plot(ws, resp[:, 2], '--', color='C2', label=f'fixed response at w = {W_ROW}')
        a2.set(xlabel='Lid cover w', ylabel='Flux response [W/m$^2$/K]')
        a2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.37))
        fig.subplots_adjust(bottom=0.43, top=0.94, left=0.12, right=0.98, wspace=0.42)
        fig.canvas.draw()
        for ax in fig.axes:
            labels = [ax.xaxis.label, ax.yaxis.label, *ax.texts, ax.get_legend()]
            legend = ax.get_legend().get_window_extent()
            assert not legend.overlaps(ax.xaxis.label.get_window_extent())
            for line in ax.lines:
                xy = ax.transData.transform(line.get_xydata())
                for label in labels:
                    box = label.get_window_extent().padded(line.get_markersize())
                    assert not any(box.contains(x, y) for x, y in xy)
        return fig

    validation_plot(figure, 'surface_lid_open_part_in_step')


# --- 3. limits and bounds ------------------------------------------------------------------


def _melt_response(w, Fp, G, Gl):
    """Extra surface loss per K of warmer melt and per open area [W/m^2/K] at a fixed cover."""
    loss = [
        at_cover(SurfaceLaw(0.0, Fp, G, 0.0, excess, 0.0, 1.0, 1.0), Gl, w).net
        for excess in (0.0, 1.0)
    ]
    return (loss[1] - loss[0]) / (1.0 - w)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_melt_response_at_the_ends_of_the_cover():
    """``G F' / (F' + G)`` without a lid, ``G F' / (F' + G_l)`` near full cover, 0 for ``F' = 0``."""
    assert _melt_response(0.0, FP, G_SKIN, G_LID) == pytest.approx(
        G_SKIN * FP / (FP + G_SKIN), rel=1e-15
    )
    w = 1.0 - 1e-9
    assert _melt_response(w, FP, G_SKIN, G_LID) == pytest.approx(
        G_SKIN * FP / (FP + G_LID), rel=1e-7
    )
    assert (
        _melt_response(0.0, 0.0, G_SKIN, 0.0) == _melt_response(0.3, 0.0, G_SKIN, G_LID) == 0.0
    )


@pytest.mark.unit
@pytest.mark.physics_invariant
@settings(max_examples=200, deadline=None)
@given(
    Fp=st.floats(1e-6, 1e5),
    G=st.floats(1e-3, 1e5),
    frac=st.floats(0.0, 1.0),
    flip=st.booleans(),
)
def test_the_melt_response_is_bounded_and_monotonic_in_the_cover(Fp, G, frac, flip):
    """The response is above 0 and at most ``G``, and it moves in ``w`` with the sign of
    ``G - G_l`` (rising for the physical ``G_l <= G``)."""
    Gl = G * frac if not flip else G * (1.0 + 10.0 * frac)
    w = np.linspace(0.0, 0.975, 40)
    g = np.array([_melt_response(float(x), Fp, G, Gl) for x in w])
    assert np.all(g > 0.0) and np.all(g <= G * (1.0 + 1e-13))
    step = np.diff(g) * np.sign(G - Gl)
    assert np.all(step >= -1e-13 * G)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_open_part_is_continuous_at_full_lid_weight():
    """The exposed melt loses no heat at full cover, even with a nonzero slope."""
    assert _fixed(1.0, 25.0).open == 0.0
    limit = G_SKIN * (25.0 + (FP * OFFSET - 200.0) / (FP + G_LID))
    for eps in (1e-3, 1e-6, 1e-9, 1e-12):
        w = 1.0 - eps
        sol = _fixed(w, 25.0)
        assert 0.0 < sol.open <= (1.0 - w) * limit
        assert sol.open / (1.0 - w) == pytest.approx(G_SKIN * (25.0 + sol.drop), rel=1e-12)


@pytest.mark.unit
@pytest.mark.physics_invariant
def test_the_jax_open_part_equals_numpy_and_has_a_finite_gradient_at_full_weight():
    """The derivative at full cover is minus the heat flux per open area."""
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    for p in (0.0, FP):

        def exposed(w, slope=p):
            """Heat loss through melt [W/m²] for differentiation with respect to cover."""
            return _fixed(w, 25.0, slope=slope).open

        for w in (0.0, 0.3, W_ROW, 1.0 - 1.0e-12, 1.0):
            shift, _ = _call_balance(w, 25.0, slope=p)
            want = (1.0 - w) * G_SKIN * (OFFSET + 25.0 - shift)
            assert float(jax.jit(exposed)(w)) == pytest.approx(want, rel=1.0e-14)
        expected = -G_SKIN * (25.0 + (p * OFFSET - 200.0) / (p + G_LID))
        assert float(jax.grad(exposed)(1.0)) == pytest.approx(expected, rel=1.0e-12)
        assert float(jax.grad(exposed)(1.0 - 1.0e-12)) == pytest.approx(expected, rel=1.0e-9)


@pytest.mark.unit
def test_the_nan_canary_sees_a_guarded_division_at_full_weight():
    """The hazard the product form avoids: a division by ``1 - w`` inside an untaken
    ``jnp.where`` branch gives a NaN gradient at ``w = 1``, though its value is finite."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp

    def guarded(w):
        w = jnp.asarray(w, dtype=jnp.float64)
        return jnp.where(w < 1.0, (-200.0 - w * 150.0) / (1.0 - w), 0.0) * (1.0 - w)

    assert float(guarded(1.0)) == 0.0
    assert math.isnan(float(jax.grad(guarded)(1.0)))
    assert float(jax.grad(guarded)(0.5)) == pytest.approx(-150.0, rel=1e-12)


# --- 5. the fields -------------------------------------------------------------------------

_VALID = (150.0, 30.0, 200.0, 2.0)
_BASE = dict(
    outer_boundary_condition=4,
    outer_boundary_value=1.0,
    inner_boundary_condition=2,
    inner_boundary_value=0.0,
    emissivity=1.0,
    equilibrium_temperature=273.0,
    core_heat_capacity=880.0,
    core_bc='quasi_steady',
    surface_temperature=500.0,
)
_NOT_FINITE = st.sampled_from([math.nan, math.inf, -math.inf])
_NOT_A_NUMBER = st.one_of(st.booleans(), st.text(max_size=3))
_BAD = (
    st.one_of(_NOT_FINITE, _NOT_A_NUMBER),
    st.one_of(_NOT_FINITE, _NOT_A_NUMBER, st.floats(max_value=0.0, exclude_max=True)),
    st.one_of(_NOT_FINITE, _NOT_A_NUMBER, st.floats(max_value=0.0)),
    st.one_of(_NOT_FINITE, _NOT_A_NUMBER, st.floats(max_value=0.0, exclude_max=True)),
)


@pytest.mark.unit
@settings(max_examples=200, deadline=None)
@given(data=st.data(), i=st.integers(0, 3))
def test_each_open_field_is_refused_out_of_range_by_name(data, i):
    """A field that is not finite, not a number, or out of its range is refused by name."""
    from aragog.config.boundary import check_open_part

    part = list(_VALID)
    part[i] = data.draw(_BAD[i])
    with pytest.raises(ValueError, match=FIELDS[i]):
        check_open_part(tuple(part), 4, True)


@pytest.mark.unit
@settings(max_examples=100, deadline=None)
@given(
    L=st.floats(allow_nan=False, allow_infinity=False),
    Fp=st.floats(0.0, 1e12),
    G=st.floats(1e-300, 1e12),
    Gl=st.floats(0.0, 1e12),
)
@example(L=-5.0, Fp=0.0, G=1.0, Gl=0.0)  # each bound at its edge, and a lid flux below 0
def test_finite_open_fields_in_range_are_taken(L, Fp, G, Gl):
    """Any finite ``L`` and ``F' >= 0``, ``G > 0``, ``G_l >= 0`` pass, also on the attrs layer,
    which keeps the values; a refusal of such a set fails the test."""
    from aragog.config.boundary import BoundaryConfig, check_open_part

    try:
        assert check_open_part((L, Fp, G, Gl), 4, True) is None
        bc = BoundaryConfig(
            **_BASE, subgrid_lid=True, lid_mush_base=True, **dict(zip(FIELDS, (L, Fp, G, Gl)))
        )
    except ValueError as err:
        pytest.fail(f'an in-range open-part set was refused: {err}')
    assert (bc.open_lid_flux, bc.open_surface_slope) == (L, Fp)
    assert (bc.open_skin_conductance, bc.open_lid_conductance) == (G, Gl)


@pytest.mark.unit
@settings(max_examples=60, deadline=None)
@given(st.sets(st.integers(0, 3), min_size=1, max_size=3))
def test_a_partial_set_of_open_fields_is_refused_naming_the_missing(given_idx):
    """1 to 3 of the 4 fields set: refused, naming each missing field."""
    from aragog.config.boundary import check_open_part

    part = tuple(_VALID[i] if i in given_idx else None for i in range(4))
    with pytest.raises(ValueError, match='missing') as err:
        check_open_part(part, 4, True)
    for i in range(4):
        assert (FIELDS[i] in str(err.value).split('missing')[1]) is (i not in given_idx)


@pytest.mark.unit
@pytest.mark.parametrize('bc, mush', [(1, True), (4, False), (1, False), (5, True)])
def test_the_open_fields_need_the_flux_boundary_and_the_mush_base(bc, mush):
    """All None passes anywhere; the 4 fields set are refused off the flux boundary with the
    mush base, naming the fields."""
    from aragog.config.boundary import BoundaryConfig, check_open_part

    assert check_open_part((None,) * 4, bc, mush) is None
    with pytest.raises(ValueError, match='open_lid_flux.*outer_boundary_condition = 4'):
        check_open_part(_VALID, bc, mush)
    base = {**_BASE, 'outer_boundary_condition': bc}
    with pytest.raises(ValueError, match='open_skin_conductance'):
        BoundaryConfig(**base, **dict(zip(FIELDS, _VALID, strict=True)))
    assert BoundaryConfig(**base).open_lid_flux is None


@pytest.mark.unit
def test_a_config_file_with_the_open_fields_restores_them(tmp_path):
    """A TOML run file with the 4 fields restores them on the parameters, through a deep copy
    and the ``show-config`` dump; without them all 4 are None."""
    from importlib.resources import files

    from aragog.parser import Parameters

    text = files('aragog').joinpath('cfg/abe_solid.toml').read_text()
    assert text.count('outer_boundary_condition = 1\n') == 1
    text = text.replace('outer_boundary_condition = 1\n', 'outer_boundary_condition = 4\n')
    head = '[boundary_conditions]\n'
    lines = ['subgrid_lid = true', 'lid_mush_base = true', 'surface_temperature = 800.0']
    values = (-3.25, 48.43, 200.0, 7.5)
    path = tmp_path / 'open.toml'
    body = ''.join(f'{v}\n' for v in lines)
    path.write_text(text.replace(head, head + body))
    assert all(
        getattr(Parameters.from_file(str(path)).boundary_conditions, n) is None for n in FIELDS
    )
    body += ''.join(f'{n} = {v!r}\n' for n, v in zip(FIELDS, values, strict=True))
    path.write_text(text.replace(head, head + body))
    p = Parameters.from_file(str(path))
    for bc in (p.boundary_conditions, copy.deepcopy(p).boundary_conditions):
        assert tuple(getattr(bc, n) for n in FIELDS) == values
    dumped = dataclasses.asdict(p)['boundary_conditions']
    assert tuple(dumped[n] for n in FIELDS) == values
    assert p.boundary_conditions.open_surface_range is None
    path.write_text(text.replace(head, head + body + 'open_surface_range = [0.0125, 0.006]\n'))
    assert list(Parameters.from_file(str(path)).boundary_conditions.open_surface_range) == [
        0.0125,
        0.006,
    ]
    path.write_text(text.replace(head, head + body + 'open_surface_range = [0.0125, -0.006]\n'))
    with pytest.raises(ValueError, match='open_surface_range must be'):
        Parameters.from_file(str(path))
    bare = body.replace('surface_temperature = 800.0\n', '').replace('= 48.43', '= 0.0')
    path.write_text(text.replace(head, head + bare + 'open_surface_range = [0.0125, 0.006]\n'))
    with pytest.raises(ValueError, match='and surface_temperature'):
        Parameters.from_file(str(path))
    path.write_text(text.replace(head, head + body.replace('open_lid_flux = -3.25\n', '')))
    with pytest.raises(ValueError, match='missing open_lid_flux'):
        Parameters.from_file(str(path))


# --- solver level --------------------------------------------------------------------------

F_ATM, L_CALL = -200.0, 3700.0  # the boundary value and the lid flux of the call [W/m^2]
OPEN = dict(zip(FIELDS, (L_CALL, FP, G_SKIN, G_LID), strict=True))


def _solvers(eos, end=1.0):
    """A thin-shell lid solver with the 4 open fields, and the same solver without them."""
    kw = dict(end=end, outer=4, F_atm=F_ATM, thin=True, surface_temperature=500.0)
    return _solver(eos, **kw, lid_delta_on=1.0, **OPEN), _solver(eos, **kw, lid_delta_on=1.0)


@pytest.fixture(scope='class')
def eos():
    """An EOS copy per test class."""
    return entropy_eos_copy(EOS_DIR)


@pytest.mark.smoke
@needs_eos
class TestOpenTotalSolver:
    @pytest.mark.physics_invariant
    def test_the_right_hand_side_loses_the_energy_sum(self, eos):
        """Check full, partial and zero cover against an independent energy balance."""
        s, ref = _solvers(eos)
        # a lid with a surface of 500 K has no profile below a partial cover, one of 1200 K has
        ws = [
            instep._check_balance(s, _state(ref, gap, T_s=T_s))[2]
            for gap, T_s in (
                (10.0, 500.0),
                (20.0, 500.0),
                (40.0, 1200.0),
                (80.0, 500.0),
                (120.0, 500.0),
            )
        ]
        s._dSdt_single(0.0, _state(ref, 40.0, T_s=1200.0))
        assert s._lid_last.surf.clipped == 0 and s._lid_last.surface.margin > 0.0
        assert ws[0] == 1.0 and 1.0 - 1e-9 < ws[1] < 1.0
        assert 0.01 < ws[2] < 0.9 and 0.0 < ws[3] < 1e-6 and ws[4] == 0.0

    @pytest.mark.usefixtures('keep_energy_trace')
    @pytest.mark.physics_invariant
    def test_the_booked_surface_energy_closes_the_energy_sum(self, eos):
        """Recompute the heat at each accepted node from the two surface equations."""
        s, ref = _solvers(eos, end=20.0)
        s._S0 = _state(ref, 100.0)
        s.solve()
        instep._check_integral(s)

    @pytest.mark.physics_invariant
    def test_jax_right_hand_side_equals_numpy(self, eos):
        """Compare rates across the low-cover tail and the cutoff to bare melt."""
        s, ref = _solvers(eos)
        s._set_lid_open_reference(_state(ref, 100.0))
        f0, n, side = instep.TestOpenFluxJax._rhs(ref)[2], s._n_stag, 0
        for dS in (40.0, 90.0, 95.0, 105.0, 110.0, 120.0):
            y = _state(ref, dS)
            want, _, w, T_node, T_b = _eval(s, y)
            assert 0.0 < w < 1.0 if dS < 120.0 else w == 0.0
            assert max(T_node, T_b) != s._lid_T_m0
            if s._lid_last.surface.side != side:  # closed at 40, open above it
                side, f1 = s._lid_last.surface.side, instep.TestOpenFluxJax._rhs(s)[2]
            got = np.asarray(f1(y))
            np.testing.assert_allclose(got[:n], want[:n], rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(got[-2:], want[-2:], rtol=1e-9)  # the lid rows
            assert got[n - 1] != np.asarray(f0(y))[n - 1]

    @staticmethod
    def _smooth(s, dS):
        n = s._n_stag
        y = np.full(n + 2, 3050.0)
        y[:n] = np.linspace(800.0, s._lid_S_sol + dS, n)
        y[-2:] = (1.0, float(s._lid_hv.profile_heat(0.0, 500.0, s._lid_T_sol)))
        return y

    @pytest.mark.physics_invariant
    def test_the_jacobian_is_finite_at_full_weight_and_holds_the_weight_terms(self, eos):
        """The JAX Jacobian is finite at ``w = 1`` and ``1 - 1e-12``; at a smooth state with
        ``w`` in (0, 1) its top-cell column equals the central difference (rel 1e-6), and the
        open part changes that column (the ``G_eff'(w)`` and ``(F_s - L) dw`` terms)."""
        s, ref = _solvers(eos)
        s._set_lid_open_reference(_state(ref, 100.0))
        rhs_fn, jac_fn, _ = instep.TestOpenFluxJax._rhs(s)
        sc = s._build_nondim_scales()
        for dS in (10.0, 20.0):
            y = _state(ref, dS, flat=False)
            w = _eval(ref, y)[2]
            assert w == 1.0 or 1.0 - 1e-11 < w < 1.0
            x = (y - sc.state_offset) / sc.state_scale
            J, fy = np.zeros((x.size, x.size)), np.empty(x.size)
            assert rhs_fn(0.0, x, fy) == 0 and jac_fn(0.0, x, fy, J) == 0
            assert np.all(np.isfinite(J))
        y = self._smooth(s, 100.0)
        w = _eval(ref, y)[2]
        assert 0.01 < w < 0.99
        top = s._n_stag - 1
        (J1, fd1), (J0, _) = (instep.TestOpenFluxJax()._top_column(x, y) for x in (s, ref))
        assert J1[top] == pytest.approx(fd1[top], rel=1e-6)
        assert abs(J1[top] - J0[top]) > 1e-3 * abs(J0[top])


@pytest.mark.smoke
@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('gap', [1.0, 40.0, 105.0])
def test_the_solver_distinguishes_the_slope_and_skin_conductance(eos, gap):
    """A swap changes the heat loss for melt above and below the base temperature."""
    s, ref = _solvers(eos)
    _, loss, w, node, base = instep._check_balance(s, _state(ref, gap))
    gl = s._lid_k * max(sl.shape(s._lid_last.surf.s)[0], sl.LID_SLOPE_MIN)
    a = w * min(gl, FP) + (1.0 - w) * FP
    _, wrong = np.linalg.solve(
        [[-G_SKIN, 1.0], [a, 1.0]],
        [F_ATM, a * (base - 500.0) + (1.0 - w) * FP * max(node - base, 0.0)],
    )
    assert abs(loss - wrong) > 1.0


@pytest.mark.unit
def test_the_parser_leaves_the_open_part_unset():
    """The 4 open-part fields of the parsed boundary default to None, so a config without them
    has no open part and no partial set."""
    from aragog.parser import _BoundaryConditionsParameters

    defaults = {f.name: f.default for f in dataclasses.fields(_BoundaryConditionsParameters)}
    assert [defaults[name] for name in FIELDS] == [None] * 4
