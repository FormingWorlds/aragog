"""Heat closure of the lid profile and the choice between its open and closed surface."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from aragog import surface_lid as sl
from aragog.lid_balance import SurfaceLaw, profile_surface
from tests.test_entropy_solver_bc_dispatch_smoke import needs_eos

BASE, K = 1515.0, 4.0  # lid base temperature [K], conductivity [W/m/K]
DEPTH = 130.0  # lid thickness [m]
HEAT = -2.063e6  # lid heat per volume, relative to the base [J/m³]
HV = sl.LidEnthalpy.linear(3300.0, 1250.0, BASE, 0.0)
# a thick lid over strongly heated melt, with a cover that can stay open or closed
LAW = SurfaceLaw(1.0, 0.0272, 200.0, -6.0, 0.0, 360.0, 1.0, 200.0)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]


def _solve(heat, seed, side=0, law=LAW):
    """Surface, balance and relative heat residual of the lid with ``heat`` [J/m³]."""
    surf, out = profile_surface(law, DEPTH, DEPTH * heat, BASE, K, HV, side, seed)
    got = HV.profile_heat(surf.s, BASE - max(sl.LID_DT_MIN, out.drop), BASE)
    return surf, out, got / heat - 1.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [1.0, 1.08, 1.3, 1.7])
@pytest.mark.parametrize('seed', [0.0, 0.5, 1.0])
def test_only_the_open_surface_holds_the_heat(scale, seed):
    """No closed lid has this heat, so each initial cover gives the same open surface."""
    surf, out, miss = _solve(scale * HEAT, seed)
    assert abs(miss) < 1.0e-9
    assert surf.clipped == 0
    assert out.side == -1 and out.margin > 0.0
    assert out.w < 1.0e-6
    closed = _solve(scale * HEAT, 1.0, side=1)
    assert closed[1].margin < 0.0  # the held closed surface lies beyond its fold


@pytest.mark.physics_invariant
def test_initial_cover_decides_between_two_surfaces():
    """Both surfaces hold this heat, so the saved cover selects one of them."""
    heat = 1.9 * HEAT
    low, high = _solve(heat, 0.0), _solve(heat, 1.0)
    for surf, out, miss in (low, high):
        assert abs(miss) < 1.0e-9
        assert surf.clipped == 0
        assert out.margin > 0.0
    assert low[1].w < 1.0e-6 and high[1].w > 0.999
    assert high[1].drop > 4.0 * low[1].drop
    for _, out, _ in (low, high):  # a restart from the saved cover returns the same surface
        assert _solve(heat, out.w)[1].w == pytest.approx(out.w, rel=1.0e-12, abs=0.0)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('scale', [2.2, 5.0])
@pytest.mark.parametrize('seed', [0.0, 1.0])
def test_only_the_closed_surface_holds_the_heat(scale, seed):
    """An open surface near the base temperature cannot hold the heat of a cold lid."""
    surf, out, miss = _solve(scale * HEAT, seed)
    assert abs(miss) < 1.0e-9
    assert surf.clipped == 0
    assert out.side == 1 and out.margin > 0.0
    assert out.w > 0.999
    assert _solve(scale * HEAT, 0.0, side=-1)[0].clipped == -1


def _evaluation(heat, seed, side=0):
    """The accepted lid evaluation with this heat, as the solver hands it to the check."""
    surf, out, _ = _solve(heat, seed, side)
    return SimpleNamespace(
        delta=DEPTH,
        E=DEPTH * heat,
        T_b=BASE,
        surf=surf,
        surface=out,
        rates=SimpleNamespace(w=out.w),
    )


@pytest.mark.physics_invariant
def test_check_refuses_a_profile_without_the_stored_heat():
    """The error names the state and the size of the miss."""
    from aragog.lid_balance import HEAT_RTOL, check_heat

    ev = _evaluation(HEAT, 0.0)
    check_heat(ev, HV)
    ev.E *= 1.0 + 0.5 * HEAT_RTOL
    check_heat(ev, HV)
    ev.E *= 1.0 + HEAT_RTOL
    with pytest.raises(RuntimeError, match=r'heat .*1\.5e-06.*thickness 130 m'):
        check_heat(ev, HV)
    with pytest.raises(RuntimeError, match='misses the stored heat'):
        check_heat(_evaluation(HEAT, 1.0, side=1), HV)  # held far beyond the end of its branch
    ev.E = np.nan
    with pytest.raises(RuntimeError, match='misses the stored heat'):
        check_heat(ev, HV)
    ev.surface = None  # a prescribed surface has its own limits
    check_heat(ev, HV)


@pytest.mark.physics_invariant
@needs_eos
@pytest.mark.parametrize('drift', [0.0, 3.0e-6, -0.2, np.nan])
def test_compiled_ledger_refuses_a_profile_without_the_stored_heat(monkeypatch, drift):
    """Shift the solved shape and read the miss from the ledger of the accepted nodes."""
    jax = pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl
    from tests import test_lid_balance as balance

    s, y = balance._at_cover(balance.column.__wrapped__(), 0.4, 0.04)
    s._dSdt_single(0.0, y)
    args = balance._top_args(s, y)
    original = jl._balance_surface

    def perturb(*values):
        """Return another profile than the one that holds the heat."""
        surf, *rest = original(*values)
        return (*surf[:3], surf[3] + drift, *surf[4:]), *rest

    monkeypatch.setattr(jl, '_balance_surface', perturb)
    fault = float(jax.jit(lambda *v: jl.lid_top(*v, check=True))(*args)[5][2])
    d, E, base = y[-2], y[-1], args[7]
    if drift == 0.0:
        assert fault == 0.0
    elif np.isnan(drift):
        assert not np.isfinite(fault)
    else:
        surf = s._lid_last.surf
        got = s._lid_hv.profile_heat(surf.s + drift, surf.profile_top, base)
        assert fault == pytest.approx(abs(got / (E / d) - 1.0), rel=1.0e-5)
