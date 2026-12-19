"""Mass and heat of retained crystals in an unstratified core."""

from __future__ import annotations

import jax
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from aragog.core import CoreModule, build_core_module_budget
from aragog.core.regime import refuse_unmodelled_regime

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]


def _make(**options):
    """Build a Gaussian iron core with constant latent heat in J/kg."""
    return build_core_module_budget(
        dict({'alpha': 2e-5, 'latent_heat': 7e5, 'freezing_mode': 'retained'}, **options),
        r_cmb=3480e3,
        p_cmb_fallback=136e9,
    )


@given(
    st.one_of(
        st.none(),
        st.booleans(),
        st.floats(),
        st.integers(),
        st.text().filter(lambda s: s not in ('off', 'retained')),
    )
)
def test_invalid_mode(mode):
    """Only explicit mode names are valid."""
    with pytest.raises(ValueError, match='freezing_mode'):
        _make(freezing_mode=mode)


@pytest.mark.physics_invariant
def test_retained_mass_and_heat():
    """Each kg releases its latent heat once, even when the centre stays liquid."""
    b = _make()
    p = b.profiles
    mass = float(p.enclosed_mass(p.r_cmb))
    latent = mass * b.latent_heat
    hot, cold = b.t_onset + 1, b.t_freeze - 1
    assert hot > cold
    assert b.t_onset > float(b.melting_curve.t_melt(p.pressure(0)) / p.adiabat(0, 1))
    assert b.solid_mass(hot) == 0
    assert float(b.solid_mass(cold)) == pytest.approx(mass, rel=1e-10)
    assert b.latent_capacity(cold) == b.latent_capacity(hot) == 0
    sec = float(b.secular_capacity())
    for t in (b.t_onset - 0.1, cold):
        heat = b.heat_change(hot, t - hot)
        frozen = float(b.solid_mass(t))
        assert frozen > 0
        assert sec * (t - hot) - heat == pytest.approx(
            frozen * b.latent_heat, abs=1e-10 * latent
        )
        assert b.heat_change(t, hot - t) == pytest.approx(-heat, abs=1e-10 * latent)
        assert b.heat_content(hot) - b.heat_content(t) == pytest.approx(
            -heat, abs=1e-10 * latent
        )
    t = b.t_onset - 0.1
    assert b.r_icb(t) == 0
    assert b.latent_capacity(t) > 0
    assert -jax.grad(b.solid_mass)(t) * b.latent_heat == pytest.approx(
        float(b.latent_capacity(t)), rel=1e-8
    )
    with pytest.raises(ValueError, match='finite'):
        refuse_unmodelled_regime(b, np.nan)


@pytest.mark.physics_invariant
def test_step_across_first_snow():
    """The imposed loss in J determines the final temperature across first contact."""
    b = _make()
    hot, target = b.t_onset + 1, b.t_onset - 0.1
    dt = 1e12
    power = -b.heat_change(hot, target - hot) / dt
    core = CoreModule(b, t_cmb=hot, n_substeps=1)
    assert core.step(power, dt) == pytest.approx(target, abs=1e-8)
    assert core.step(-power, dt) == pytest.approx(hot, abs=1e-8)


def test_off_preserves_step_and_diagnostics():
    """The omitted and explicit off modes give the same numbers and keys."""
    params = {'alpha': 2e-5, 'latent_heat': 7e5}
    default = build_core_module_budget(params, r_cmb=3480e3, p_cmb_fallback=136e9)
    a, c = [
        CoreModule(b, t_cmb=5000, n_substeps=1) for b in (default, _make(freezing_mode='off'))
    ]
    assert a.step(1e13, 1e12) == c.step(1e13, 1e12)
    assert a.diagnostics() == c.diagnostics()


def test_short_heat_increment_and_full_solid_step():
    """A sub-ulp temperature increment still transports heat in J."""
    b = _make()
    t = b.t_onset - 2
    dt = np.spacing(t) / 4
    expected = dt * float(b.effective_capacity(t))
    assert b.heat_change(t, dt) == pytest.approx(expected, rel=1e-10)
    assert abs(dt * float(b.secular_capacity()) - expected) > 1e-3 * expected
    core = CoreModule(b, t_cmb=b.t_freeze - 5, n_substeps=1)
    start = core.t_cmb
    with pytest.raises(ValueError, match='positive'):
        core.step(1.0e20, 1.0e15)
    assert core.t_cmb == start and core.last_times is None


@pytest.mark.parametrize(
    'options',
    [
        dict(alpha_c=1.0, c_light=0.05),
        dict(melting_curve='alloy', w_S=0.02, D_S=0.5),
        dict(light_element_fraction=0.1, depression=1.2),
        dict(stratification=True, k_core=40),
        dict(capacity_mode='legacy', legacy_rho_core=1.0e4, legacy_tfac=1.1),
    ],
)
def test_refuse_incompatible_closures(options):
    """The fixed-composition calculation must not discard a requested source."""
    with pytest.raises(ValueError, match='retained freezing needs'):
        _make(**options)


def test_contact_regime():
    """A phase present at only one point does not occupy a shell."""
    from aragog.core.regime import REGIME_FULLY_FROZEN, REGIME_FULLY_LIQUID, REGIME_TOP_DOWN

    b = _make()
    t_top = float(b.melting_curve.t_melt(b.profiles.p_cmb))
    states = np.array([b.t_freeze, t_top, b.t_onset])
    np.testing.assert_array_equal(
        b.regime_batch(states), [REGIME_FULLY_FROZEN, REGIME_TOP_DOWN, REGIME_FULLY_LIQUID]
    )


def test_small_steps_from_stationary_contact():
    """Heat below one temperature spacing must carry over to the next step."""
    b = _make()
    core = CoreModule(b, t_cmb=b.t_onset, n_substeps=1)
    q = 1.0e13
    dt = 1.0e9
    for _ in range(32):
        core.step(q, dt)
    assert core.t_cmb < b.t_onset
    booked = b.heat_change(b.t_onset, core.t_cmb - b.t_onset)
    assert booked + core.unresolved_heat == pytest.approx(-32 * q * dt, rel=1e-10)
    assert abs(core.unresolved_heat) < q * dt
