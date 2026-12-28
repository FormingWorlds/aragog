"""Unit tests for ``aragog.core.module``: the pure coupling and the factory.

The standalone :class:`CoreModule` is one of the two couplings of the core
budget, so its contract is that stepping it conserves energy through the
budget's own capacity (including across inner-core nucleation) and that the
features-off configuration reproduces the isothermal-reservoir cooling law
exactly. The factory is the config surface of the solver-coupled path, so
its geometry override and unknown-key rejection are part of the contract.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from aragog.core import (
    CoreEnergyBudget,
    CoreEntropyBudget,
    CoreModule,
    GaussianCoreProfiles,
    IronMeltingCurve,
    build_core_module_budget,
)
from aragog.core.module import CORE_MODULE_KEYS

pytestmark = pytest.mark.unit

EARTH = dict(
    rho_cen=12500.0,
    length_scale=7200e3,
    r_cmb=3480e3,
    p_cmb=136e9,
    alpha=1.35e-5,
    c_p=840.0,
)
YEAR = 3.156e7


def _alloy_budget(**overrides):
    profiles = GaussianCoreProfiles(**EARTH)
    curve = IronMeltingCurve(light_element_fraction=0.1, depression=1.2)
    kwargs = dict(ds_fusion=170.0, icn_width=10.0)
    kwargs.update(overrides)
    return CoreEnergyBudget(profiles, curve, **kwargs)


@pytest.mark.physics_invariant
def test_legacy_mode_step_reproduces_reservoir_cooling_exactly():
    """With the legacy capacity and constant heat flow the ODE is linear,
    RK4 integrates it exactly, and one step lands on T0 - Q dt / C to
    float precision: the features-off regression anchor of this coupling."""
    budget = _alloy_budget(capacity_mode='legacy', legacy_rho_core=10738.33, legacy_tfac=1.147)
    capacity = 4.0 / 3.0 * np.pi * EARTH['r_cmb'] ** 3 * 10738.33 * EARTH['c_p'] * 1.147
    module = CoreModule(budget, t_cmb=4000.0, n_substeps=4)
    q, dt = 30e12, 1e4 * YEAR
    module.step(q, dt)
    assert module.t_cmb == pytest.approx(4000.0 - q * dt / capacity, rel=1e-14)
    # A balancing source stalls the cooling exactly.
    stalled = CoreModule(budget, t_cmb=4000.0, q_radio=q, n_substeps=4)
    stalled.step(q, dt)
    assert stalled.t_cmb == pytest.approx(4000.0, rel=1e-14)


@pytest.mark.physics_invariant
def test_step_conserves_energy_through_nucleation():
    """Integrating C_eff dT along the recorded trajectory recovers the heat
    extracted, within the sub-step discretisation, across an interval that
    walks the core through inner-core onset (capacity jumps by more than
    the secular term, so the check discriminates)."""
    budget = _alloy_budget()
    module = CoreModule(budget, t_cmb=4220.0, n_substeps=256)
    q = 40e12
    dt = 1.6e8 * YEAR  # extracts ~2e29 J, cooling ~10 K past onset at ~4147 K
    module.step(q, dt)
    assert module.t_cmb < budget.t_onset < 4220.0  # onset genuinely crossed
    # Stepping with the entropy budget attached exercises the same path a
    # coupled caller uses; the diagnostics stay consistent post-step.
    from aragog.core import CoreEntropyBudget

    with_entropy = CoreModule(
        _alloy_budget(),
        t_cmb=4120.0,
        entropy=CoreEntropyBudget(_alloy_budget(), k_core=130.0),
        n_substeps=8,
    )
    with_entropy.step(q, dt)
    diag = with_entropy.diagnostics(q_cmb=q)
    assert diag['inner_core_present'] and 'entropy_margin' in diag
    import jax

    temps = np.asarray(module.last_t_cmb)
    caps = np.asarray(jax.jit(jax.vmap(budget.effective_capacity))(temps))
    energy_out = -np.trapezoid(caps, temps)  # integral C_eff (-dT)
    assert energy_out == pytest.approx(q * dt, rel=2e-3)
    # Discrimination: the secular capacity alone under-counts by far more
    # than the tolerance, so the latent release is genuinely resolved.
    secular_only = float(budget.secular_capacity()) * (temps[0] - temps[-1])
    assert abs(secular_only - q * dt) / (q * dt) > 0.10


def test_trajectory_shape_ramp_and_endpoint():
    """The trajectory carries n+1 samples with strictly increasing times,
    the heat-flow ramp is linear between the given endpoints, and the
    stored endpoint equals the returned state."""
    module = CoreModule(_alloy_budget(), t_cmb=4300.0, n_substeps=8)
    returned = module.step(10e12, 1e5 * YEAR, q_cmb_end=30e12)
    assert module.last_times.shape == (9,)
    assert np.all(np.diff(np.asarray(module.last_times)) > 0.0)
    q = np.asarray(module.last_q_cmb)
    np.testing.assert_allclose(q, np.linspace(10e12, 30e12, 9), rtol=1e-12)
    assert float(module.last_t_cmb[-1]) == pytest.approx(returned, rel=1e-15)
    assert returned < 4300.0  # net heat loss cools the core


def test_diagnostics_and_entropy_attachment():
    """Diagnostics report the phase state on both sides of onset, and the
    entropy attachment adds the dynamo fields only when a heat flow is
    supplied."""
    budget = _alloy_budget()
    entropy = CoreEntropyBudget(budget, k_core=130.0)
    module = CoreModule(budget, t_cmb=4300.0, entropy=entropy)
    hot = module.diagnostics()
    assert not hot['inner_core_present'] and not hot['fully_frozen']
    assert hot['r_icb'] == 0.0
    assert 'entropy_margin' not in hot  # no heat flow supplied

    module.t_cmb = 3900.0
    cold = module.diagnostics(q_cmb=30e12)
    assert cold['inner_core_present'] and not cold['fully_frozen']
    assert cold['regime'] == 1  # bottom_up
    assert 0.0 < cold['r_icb'] < EARTH['r_cmb']
    assert cold['dynamo_active'] == (cold['entropy_margin'] > 0.0)
    assert cold['b_rms_core'] > 0.0
    assert cold['effective_capacity'] > hot['effective_capacity']  # latent term live


def test_factory_geometry_override_and_error_contract():
    """The factory takes its CMB radius from the caller (never the dict),
    falls back to the caller's CMB pressure, rejects unknown keys and
    unknown curve selectors, and threads every recognised group through."""
    params = dict(
        rho_cen=12500.0,
        length_scale=7200e3,
        alpha=1.35e-5,
        c_p=840.0,
        melting_curve='iron',
        light_element_fraction=0.1,
        depression=1.2,
        ds_fusion=170.0,
        icn_width=10.0,
    )
    budget = build_core_module_budget(params, r_cmb=3.3e6, p_cmb_fallback=120e9)
    assert budget.profiles.r_cmb == pytest.approx(3.3e6)
    assert budget.profiles.p_cmb == pytest.approx(120e9)
    assert budget.melting_curve.light_element_fraction == pytest.approx(0.1)

    quad = dict(params)
    quad.update(melting_curve='quadratic', t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25)
    for key in ('light_element_fraction', 'depression'):
        quad.pop(key)
    built = build_core_module_budget(quad, r_cmb=3.48e6, p_cmb_fallback=136e9)
    assert float(built.melting_curve.t_melt(98.5e9)) > 0.0

    # A full config surface carries BOTH curves' fields; the factory must
    # accept the inactive set and consume only the active one (the PROTEUS
    # attrs block always sends every field).
    both = dict(params)
    both.update(t_m0=2677.0, t_m1=2.95e-12, t_m2=8.37e-25)
    iron_built = build_core_module_budget(both, r_cmb=3.48e6, p_cmb_fallback=136e9)
    assert iron_built.melting_curve.light_element_fraction == pytest.approx(0.1)

    with pytest.raises(ValueError, match='unrecognised'):
        build_core_module_budget({**params, 'q_radio': 1e12}, r_cmb=3.3e6, p_cmb_fallback=1e9)
    with pytest.raises(ValueError, match='melting_curve'):
        build_core_module_budget(
            {**params, 'melting_curve': 'cubic'}, r_cmb=3.3e6, p_cmb_fallback=1e9
        )
    with pytest.raises(ValueError, match='t_cmb'):
        CoreModule(_alloy_budget(), t_cmb=-1.0)
    with pytest.raises(ValueError, match='n_substeps'):
        CoreModule(_alloy_budget(), t_cmb=4000.0, n_substeps=0)
    with pytest.raises(ValueError, match='dt'):
        CoreModule(_alloy_budget(), t_cmb=4000.0).step(1e12, 0.0)


FULL_PARAMS = dict(
    solid_creep='none',
    solid_viscosity=None,
    fit_profile=True,
    m_core=2.055444e24,
    p_cen=3.60878e11,
    rho_cen=12500.0,
    length_scale=7.272e6,
    p_cmb=136e9,
    pressure_mode='quadrature',
    adiabat_mode='exact',
    alpha=1.35e-5,
    c_p=840.0,
    melting_curve='iron',
    light_element_fraction=0.1,
    depression=1.2,
    t_m0=2677.0,
    t_m1=2.95e-12,
    t_m2=8.37e-25,
    # alloy keys at their defaults: other values act only with melting_curve = 'alloy'
    w_S=0.0,
    w_C=0.0,
    w_O=0.0,
    w_Si=0.0,
    w_H=0.0,
    w_N=0.0,
    D_S=1.0,
    D_C=1.0,
    D_O=1.0,
    D_Si=1.0,
    D_H=1.0,
    D_N=1.0,
    beta_S=0.0,
    beta_C=0.0,
    beta_O=0.0,
    beta_Si=0.0,
    beta_H=0.0,
    beta_N=0.0,
    ds_fusion=172.8,
    latent_heat=7.5e5,
    icn_width=10.0,
    alpha_c=0.0,
    c_light=0.0,
    capacity_mode='profile',
    legacy_rho_core=11000.0,
    legacy_tfac=1.147,
    stratification=True,
    k_core=130.0,
    layer_base_fraction=0.45,
    layer_cells=32,
    layer_top_cell=3.0e3,
    layer_k_mix=1.0e6,
    layer_g_mix=2.0e-3,
    profile_source='gaussian',
    core_liquid_table=None,
    core_profile_file=None,
    core_cp_override=840.0,
    core_t_cmb_step=10.0,
)


def _documented_keys():
    text = (Path(__file__).resolve().parents[1] / 'docs/Explanations/core_bc.md').read_text()
    section = text.split('### Parameters', 1)[1].split('###', 1)[0]
    lines = [ln for ln in section.splitlines() if ln.startswith('- `')]
    return {k for ln in lines for k in re.findall(r'`(\w+)`', ln.split(':', 1)[0])}


def test_every_documented_key_is_accepted():
    """The keys core_bc.md lists under core_module_params are the factory's keys plus the two
    the solver takes (q_radio, ra_crit_cmb), and a dict with all of them builds; the structure
    values (a grown core) are not the default profile's, so the fit shows in rho_cen."""
    assert _documented_keys() == CORE_MODULE_KEYS | {'q_radio', 'ra_crit_cmb'}
    params = {
        **FULL_PARAMS,
        'adiabat_mode': 'power_law',
        'adiabat_exponent': 0.37,
        'adiabat_pressure_shift': 21e9,
    }
    assert set(params) == CORE_MODULE_KEYS
    budget = build_core_module_budget(params, r_cmb=3.508038e6, p_cmb_fallback=1e11)
    profiles = budget.profiles
    assert float(profiles.enclosed_mass(3.508038e6)) == pytest.approx(FULL_PARAMS['m_core'])
    assert float(profiles.pressure(0.0)) == pytest.approx(FULL_PARAMS['p_cen'])
    assert abs(float(profiles.rho_cen) / FULL_PARAMS['rho_cen'] - 1.0) > 0.05


@pytest.mark.parametrize(
    ('drop', 'extra', 'match'),
    [
        ('m_core', {}, 'give both or neither'),
        ('p_cen', {'fit_profile': 1}, 'give both or neither'),
        ('m_core', {'fit_profile': None}, 'give both or neither'),
        ('p_cen', {'fit_profile': False}, 'give both or neither'),
        (('m_core', 'p_cen'), {'fit_profile': True}, 'needs both m_core and p_cen'),
        (None, {'fit_profile': 'false'}, 'must be true or false'),
        ('t_m1', {'melting_curve': 'quadratic'}, r"needs \['t_m1'\]"),
        (None, {'melting_curve': 'quadratic', 't_m2': None}, r"needs \['t_m2'\]"),
    ],
)
def test_incomplete_options_are_refused(drop, extra, match):
    """One structure value alone (whatever fit_profile says), a fit_profile that is not a
    boolean, and a quadratic curve without all three coefficients raise ValueError instead
    of a default profile or a TypeError."""
    params = {**FULL_PARAMS, **extra}
    for key in (drop,) if isinstance(drop, str) or drop is None else drop:
        params.pop(key, None)
    with pytest.raises(ValueError, match=match):
        build_core_module_budget(params, r_cmb=3480e3, p_cmb_fallback=136e9)


@pytest.mark.parametrize(('flag', 'fitted'), [(0, False), (np.False_, False), (np.True_, True)])
def test_fit_profile_reads_integer_and_numpy_booleans(flag, fitted):
    """The CLI turns fit_profile=0 into an integer; 0 and numpy False keep the explicit
    profile, numpy True fits it."""
    params = {**FULL_PARAMS, 'fit_profile': flag}
    budget = build_core_module_budget(params, r_cmb=3.508038e6, p_cmb_fallback=1e11)
    assert (float(budget.profiles.rho_cen) != FULL_PARAMS['rho_cen']) is fitted


def test_build_core_module_budget_fits_profile_from_structure():
    """The factory fits the Gaussian profile when m_core and p_cen are provided."""
    params = dict(
        alpha=1.35e-5,
        c_p=840.0,
        melting_curve='iron',
        light_element_fraction=0.1,
        depression=1.2,
        ds_fusion=170.0,
        icn_width=10.0,
        m_core=1.9268511797e24,
        p_cen=3.5758588038e11,
    )
    budget = build_core_module_budget(params, r_cmb=3480e3, p_cmb_fallback=136e9)
    assert budget.profiles.rho_cen == pytest.approx(12500.0, rel=1e-6)
    assert budget.profiles.length_scale == pytest.approx(7272e3, rel=1e-6)
    assert float(budget.profiles.enclosed_mass(3480e3)) == pytest.approx(
        1.9268511797e24, rel=1e-6
    )
    assert float(budget.profiles.pressure(0.0)) == pytest.approx(3.5758588038e11, rel=1e-6)

    # Disabling fit_profile uses explicit rho_cen and length_scale
    explicit = dict(params, fit_profile=False, rho_cen=11000.0, length_scale=8000e3)
    budget_explicit = build_core_module_budget(explicit, r_cmb=3480e3, p_cmb_fallback=136e9)
    assert budget_explicit.profiles.rho_cen == pytest.approx(11000.0)
    assert budget_explicit.profiles.length_scale == pytest.approx(8000e3)


def test_a_second_core_module_of_one_form_compiles_nothing():
    """The RK4 rate of a CoreModule is the program shared by the budgets of one form, so a
    module on a budget with other values compiles nothing."""
    from tests.test_core_budget_pytree import _compiles

    CoreModule(_alloy_budget(), t_cmb=4000.0, n_substeps=4).step(30e12, 1e4 * YEAR)
    second = CoreModule(_alloy_budget(ds_fusion=171.0), t_cmb=4000.0, n_substeps=4)
    assert _compiles(lambda: second.step(30e12, 1e4 * YEAR)) == 0
