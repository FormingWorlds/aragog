"""The Stefan jump of the sub-grid lid on both paths: the heat per volume the fluid releases as
it joins the lid, ``rho int_{S_b}^{S_f} T dS`` at the top-cell pressure, with the density
``rho`` that the structure gives the top cell."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from scipy.integrate import quad

from aragog import surface_lid as sl
from tests.conftest import entropy_eos_copy, entropy_eos_jax
from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR, _build, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60), needs_eos]

# Jump tolerance: 1e-6 relative plus 0.1 J/kg per base density.
REL, ABS_PER_MASS = 1.0e-6, 0.1


@pytest.fixture(scope='module')
def eos():
    return entropy_eos_copy(EOS_DIR)


def _solver(eos, rheology, S_top):
    """A 10-node lid column and a state ``y`` with the top-cell entropy ``S_top``; with the
    solid rheology the interior is solid at 0.3 of the way down from the solidus to the table
    floor, so the lid base lies below the solidus."""
    from aragog.parser import SolidRheologyParams
    from aragog.solver.entropy_solver import EntropySolver

    p = _build(core_bc='quasi_steady', outer_bc=1, inner_bc=2, n_nodes=10, end_time=1.0)
    p.boundary_conditions.subgrid_lid = True
    p.boundary_conditions.normalize()
    if rheology:
        p.phase_solid.rheology = SolidRheologyParams(enabled=True)
    s = EntropySolver(p, entropy_eos=eos)
    s.initialize()
    s.set_initial_entropy(3150.0)
    y = s._S0.copy()
    if rheology:
        y[: s._n_stag] = s._lid_S_sol - 0.3 * (s._lid_S_sol - float(eos.S_min))
    y[s._n_stag - 1] = S_top(s) if callable(S_top) else S_top
    y[-2:] = (30.0, 30.0 * float(s._lid_hv.H(900.0)))
    return s, y


def _reference(s, S_b, S_f):
    """``rho int_{S_b}^{S_f} T dS`` [J/m^3] at the top-cell pressure, with the mass per volume
    ``rho`` of the top cell, scipy quad split at the entropy knots of the EOS tables, the solidus and the liquidus (smooth between them)."""
    eos, P = s.entropy_eos, s._lid_P

    rho = float(s.state.cell_density[-1])

    def rhoT(S):
        return rho * float(np.asarray(eos.temperature(P, S)).item())

    lo, hi = sorted((S_b, S_f))
    knots = np.concatenate(
        [t['S'] for t in eos._tables.values()] + [[s._lid_S_sol, s._lid_S_liq]]
    )
    cuts = np.unique(np.r_[lo, knots[(knots > lo) & (knots < hi)], hi])
    total = sum(
        quad(rhoT, a, b, epsabs=0.0, epsrel=1e-9, limit=200)[0] for a, b in zip(cuts, cuts[1:])
    )
    return total if S_f >= S_b else -total


def _numpy_jump(s, y, monkeypatch, same=False):
    """``(rho dh, S_b, S_f)`` the NumPy RHS passes to the Stefan rate; ``same`` puts the lid
    base at the fluid entropy."""
    seen = {}
    rate, base_state = sl.stefan_rate, s._lid_base_state

    def spy(q_b, F_b, rho, dh, *args):
        seen.update(rho=rho, dh=dh)
        return rate(q_b, F_b, rho, dh, *args)

    def base(*args):
        out = base_state(*args)
        return {**out, 'S_b': float(y[s._n_stag - 1])} if same else out

    monkeypatch.setattr(sl, 'stefan_rate', spy)
    monkeypatch.setattr(s, '_lid_base_state', base)
    s._dSdt_single(0.0, y)
    assert s._lid_last.S_f == float(y[s._n_stag - 1])
    return seen['rho'] * seen['dh'], s._lid_last.S_b, float(y[s._n_stag - 1])


def _jax_jump(s, y, monkeypatch, same=False):
    """``(rho dh, S_b, S_f)`` the JAX lid passes to the Stefan rate at the NumPy top cell."""
    pytest.importorskip('jax')
    from aragog.jax import surface_lid as jl

    s._dSdt_single(0.0, y)
    ph = s.state.phase_staggered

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
    seen = {}
    rate, lid_base = jl.stefan_rate, jl.lid_base

    def spy(q_b, F_b, rho, dh, *args):
        seen.update(rho=float(rho), dh=float(dh))
        return rate(q_b, F_b, rho, dh, *args)

    def base(lp, eos, *args):
        out = lid_base(lp, eos, *args)
        out = {**out, 'S_b': float(y[s._n_stag - 1])} if same else out
        seen['S_b'] = float(out['S_b'])
        return out

    monkeypatch.setattr(jl, 'stefan_rate', spy)
    monkeypatch.setattr(jl, 'lid_base', base)
    S_f = float(y[s._n_stag - 1])
    jl.lid_top(
        s.jax_lid_params(),
        entropy_eos_jax(EOS_DIR),
        y[-2:],
        S_f,
        props,
        float(s.state._heat_flux[-2]),
        float(s.state._heat_flux[-1]),
        T_iso,
        top(s.state.heating),
    )
    return seen['rho'] * seen['dh'], seen['S_b'], S_f


PATHS = {'numpy': _numpy_jump, 'jax': _jax_jump}


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', list(PATHS))
@pytest.mark.parametrize('frac', [0.05, 0.3, 0.8])
def test_jump_is_zero_at_the_fluid_entropy(eos, monkeypatch, path, frac):
    """Fluid at the lid-base entropy joins the lid without releasing heat: the jump is 0."""
    s, y = _solver(eos, True, lambda s: s._lid_S_sol - frac * (s._lid_S_sol - float(eos.S_min)))
    jump, S_b, S_f = PATHS[path](s, y, monkeypatch, same=True)
    assert S_b == S_f
    assert jump == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', list(PATHS))
def test_jump_is_zero_for_a_fluid_at_the_solidus(eos, monkeypatch, path):
    """Without the solid rheology the lid base is the solidus, so a fluid at the solidus
    entropy has the lid-base entropy itself and joins the lid without releasing heat."""
    s, y = _solver(eos, False, lambda s: s._lid_S_sol)
    jump, S_b, S_f = PATHS[path](s, y, monkeypatch)
    assert S_b == S_f
    assert jump == 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', list(PATHS))
@pytest.mark.parametrize('frac', [0.3, 0.9])
def test_solid_regime_jump_is_the_cell_density_times_the_integral_of_T(
    eos, monkeypatch, path, frac
):
    """With the solid rheology the lid base lies below the solidus: the jump is the density of
    the top cell times ``int_{S_b}^{S_f} T dS``. The table density at the lid base, which
    differs by more than 1e-3, gives another jump. ``frac`` places the fluid between the lid
    base (0) and the solidus (1), which gives a jump above the floor."""
    s, y = _solver(eos, True, lambda s: s._lid_S_sol - 0.05 * (s._lid_S_sol - float(eos.S_min)))
    s._dSdt_single(0.0, y)
    S_b0 = s._lid_last.S_b
    y[s._n_stag - 1] = S_b0 + frac * (s._lid_S_sol - S_b0)
    jump, S_b, S_f = PATHS[path](s, y, monkeypatch)
    assert S_b == pytest.approx(S_b0, rel=1e-12)
    assert S_b < s._lid_S_sol
    rho = float(s.state.cell_density[-1])
    rho_table = float(np.asarray(eos.density(s._lid_P, S_b)).item())
    assert abs(rho_table / rho - 1.0) > 1e-3
    want = _reference(s, S_b, S_f)
    assert jump == pytest.approx(want, rel=REL, abs=ABS_PER_MASS * rho)
    assert jump > rho * sl.LID_DH_MIN


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', list(PATHS))
@pytest.mark.parametrize('dS', [-100.0, 100.0])
def test_solid_lid_base_is_capped_at_the_fluid(eos, monkeypatch, path, dS):
    """In the solid regime the lid base never lies above the fluid. A fluid ``dS`` below the
    rheological lid base puts the base at the fluid entropy, so ``T_b = T_f`` and the jump is
    0; a fluid above it leaves the base at the rheological entropy with ``T_b < T_f``."""
    s, y = _solver(eos, True, lambda s: s._lid_S_sol - 0.05 * (s._lid_S_sol - float(eos.S_min)))
    s._dSdt_single(0.0, y)
    S_rh = s._lid_last.S_b
    assert S_rh < s._lid_S_sol
    y[s._n_stag - 1] = S_rh + dS
    jump, S_b, S_f = PATHS[path](s, y, monkeypatch)
    T_b, T_f = (float(np.asarray(eos.temperature(s._lid_P, v)).item()) for v in (S_b, S_f))
    if dS < 0.0:
        assert (S_b, jump) == (S_f, 0.0)
    else:
        assert S_b == pytest.approx(S_rh, rel=1e-6)
        assert T_b < T_f and jump > 0.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('path', list(PATHS))
@pytest.mark.parametrize('frac', [0.05, 0.5, 1.0, 1.3])
def test_melt_regime_jump_is_the_cell_density_times_the_integral_of_T(
    eos, monkeypatch, path, frac
):
    """Without the solid rheology the lid base is the solidus: the jump of a fluid in the melt
    band or above the liquidus is ``rho int_{S_sol}^{S_f} T dS``."""
    s, y = _solver(eos, False, lambda s: s._lid_S_sol + frac * (s._lid_S_liq - s._lid_S_sol))
    jump, S_b, S_f = PATHS[path](s, y, monkeypatch)
    assert S_b == s._lid_S_sol
    rho = float(s.state.cell_density[-1])
    assert jump == pytest.approx(_reference(s, S_b, S_f), rel=REL, abs=ABS_PER_MASS * rho)


@pytest.mark.physics_invariant
def test_heat_table_is_zero_at_the_solidus_and_rises(eos):
    """W is 0 at the solidus entropy and rises with entropy (rho T > 0) over its knots."""
    s, _ = _solver(eos, False, 3000.0)
    knots = s._lid_W_of_S.x
    assert float(s._lid_W(s._lid_S_sol)) == 0.0
    assert np.all(np.diff(s._lid_W(knots)) > 0.0)
    assert s._lid_S_sol in knots and s._lid_S_liq in knots


def test_heat_table_resolution(eos, monkeypatch):
    """The lid heat H(T) differs from that of a table with 4 times the intervals by less than
    1.2e-3 of its maximum: 7.7e-4 with the default intervals, 1.8e-3 with half as many below the
    solidus. W(S) differs by less than 6e-8 in the melt band and 4e-7 above it: 3.0e-8 and
    2.1e-7, and 9.7e-8 and 8.0e-7 with half as many intervals there. The error of H depends on
    where the table top lies between two knots, so the numbers belong to the top-cell pressure
    of this column, 7.794 GPa, where the table ends at 2149 K."""
    from aragog.solver import entropy_solver

    s, _ = _solver(eos, False, 3000.0)
    assert s._lid_P == pytest.approx(7.794e9, rel=1e-4)
    heat, W = s._lid_hv, s._lid_W_of_S
    fine = tuple(4 * n for n in (2048, 512, 2048))
    monkeypatch.setattr(entropy_solver, '_LID_TABLE_COUNTS', fine)
    heat_fine, W_fine = s._lid_enthalpy_table(), s._lid_W_of_S
    assert len(heat_fine.data[1]) > 3 * len(heat.data[1])

    T_top = min(heat.data[1][-1], heat_fine.data[1][-1])
    T = np.r_[np.linspace(400.0, T_top, 20001), T_top - np.geomspace(1e-4, 50.0, 2000)]
    error = np.abs(heat.H(T) - heat_fine.H(T)).max() / np.abs(heat_fine.H(T)).max()
    assert error < 1.2e-3
    ends = (s._lid_S_sol, s._lid_S_liq, float(eos.S_max))
    for low, high, n, limit in zip(ends, ends[1:], (512, 2048), (6e-8, 4e-7)):
        intervals = [np.sum((low <= table.x) & (table.x < high)) for table in (W, W_fine)]
        assert intervals == [n, 4 * n]
        S = np.linspace(low, high, 20001)
        assert np.abs(W(S) - W_fine(S)).max() < limit * np.abs(W_fine(S)).max()


@pytest.mark.parametrize('edge', ['solidus below the floor', 'solidus above the liquidus'])
def test_heat_table_refuses_unordered_edges(eos, edge):
    """The heat table refuses a solidus below the table floor or above the liquidus, where
    W would be zero at the wrong entropy."""
    s, _ = _solver(eos, False, 3000.0)
    if edge == 'solidus below the floor':
        s._lid_S_sol = float(eos.S_min) - 1.0
    else:
        s._lid_S_sol = s._lid_S_liq + 1.0
    with pytest.raises(ValueError, match='is not increasing'):
        s._lid_enthalpy_table()


def test_heat_table_continues_linearly_on_both_paths(eos):
    """Outside its range the heat table continues linearly with its end slope, as the
    clamped EOS keeps rho T constant there, also for a curved table; inside and outside, the
    NumPy and JAX paths give the same W."""
    pytest.importorskip('jax')
    from scipy.interpolate import PchipInterpolator

    from aragog.jax import surface_lid as jl

    s, _ = _solver(eos, False, 3000.0)
    lo, hi = float(eos.S_min), float(eos.S_max)
    pp = s._lid_W_of_S
    for edge, dS in ((lo, -50.0), (hi, 50.0)):
        linear = float(pp(edge)) + float(pp(edge, 1)) * dS
        got = float(s._lid_W(edge + dS))
        assert got == pytest.approx(linear, rel=1e-12)
        want = float(jl.enthalpy_H(s.jax_lid_params().hs, edge + dS))
        assert got == pytest.approx(want, rel=1e-12)
    curved = PchipInterpolator(np.linspace(lo, hi, 9), np.linspace(lo, hi, 9) ** 2)
    s._lid_W_of_S, d = curved, 50.0
    for edge, dS in ((lo, -d), (hi, d)):
        linear = float(curved(edge)) + float(curved(edge, 1)) * dS
        assert float(s._lid_W(edge + dS)) == pytest.approx(linear, rel=1e-12)
    s._lid_W_of_S = pp
    S = np.random.default_rng(3).uniform(lo, hi, 200)
    want = np.asarray(jl.enthalpy_H(s.jax_lid_params().hs, S))
    np.testing.assert_allclose(s._lid_W(S), want, rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize(('dS', 'warns'), [(0.1, True), (5.0, False)])
def test_step_check_warns_on_a_jump_below_the_floor(eos, monkeypatch, caplog, dS, warns):
    """The step check warns when the jump per mass ``(W_f - W_b) / rho_b`` falls below
    ``LID_DH_MIN``: a lid base 0.1 J/kg/K below the fluid in the solid regime gives about
    150 J/kg, 5 J/kg/K gives several times the floor."""
    s, y = _solver(eos, True, lambda s: s._lid_S_sol - 0.3 * (s._lid_S_sol - float(eos.S_min)))
    base_state = s._lid_base_state
    monkeypatch.setattr(
        s, '_lid_base_state', lambda *a: {**base_state(*a), 'S_b': y[s._n_stag - 1] - dS}
    )
    s._dSdt_single(0.0, y)
    ev = s._lid_last
    dh = (float(s._lid_W(ev.S_f)) - float(s._lid_W(ev.S_b))) / ev.rho
    assert (dh < sl.LID_DH_MIN) is warns
    with caplog.at_level(logging.WARNING, logger='fwl.aragog.solver.entropy_solver'):
        s._check_lid_step(0.0, 1, 0.0)
    assert any('below the floor' in r.getMessage() for r in caplog.records) is warns
