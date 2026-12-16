"""Unit tests for the alloy melting curve of the core module (``melting_curve = 'alloy'``).

The keys ``w_S`` to ``w_N`` give the bulk light-element mass fractions of the core; the builder
turns them into an :class:`AlloyLiquidus`, and the budget's onset, freeze-out and superheat read
that liquidus. The regime guard names each curve class it knows and keeps
no outer-core mass bound for an alloy, whose outer-core composition follows the enrichment law.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import brentq

from aragog.core import CoreEnergyBudget, GaussianCoreProfiles, build_core_module_budget
from aragog.core.alloy import ELEMENTS, AlloyLiquidus
from aragog.core.regime import refuse_unmodelled_regime

pytestmark = pytest.mark.unit

R_CMB, P_CMB = 3480e3, 136e9
PROFILE = dict(rho_cen=12500.0, length_scale=7200e3, alpha=1.35e-5, c_p=840.0)
EARTH_ALLOY = {'w_S': 0.02, 'w_Si': 0.04, 'w_O': 0.01, 'w_C': 0.005, 'w_H': 0.002, 'w_N': 0.001}
W_KEYS = tuple(f'w_{el}' for el in ELEMENTS)


def _build(params):
    """The budget and no error, or no budget and the error text, so that a refusal on a code
    without the selector fails an assertion."""
    try:
        budget = build_core_module_budget(
            {**PROFILE, **params}, r_cmb=R_CMB, p_cmb_fallback=P_CMB
        )
    except ValueError as err:
        return None, str(err)
    return budget, None


def _raised(call):
    """The text of the ValueError ``call`` raises, or None."""
    try:
        call()
    except ValueError as err:
        return str(err)
    return None


def _expected(params):
    return {el: float(params.get(f'w_{el}') or 0.0) for el in ELEMENTS}


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_alloy_budget_reads_the_liquidus_of_the_bulk_composition(validation_plot):
    """Onset, freeze-out and superheat equal those of AlloyLiquidus at the bulk
    composition, to 1e-12 relative (1e-8 K on the superheat, a difference of two values near
    4000 K)."""
    budget, err = _build({'melting_curve': 'alloy', **EARTH_ALLOY})
    assert err is None, err
    assert isinstance(budget.melting_curve, AlloyLiquidus)
    assert budget.melting_curve.composition == _expected(EARTH_ALLOY)
    ref = AlloyLiquidus({el: EARTH_ALLOY[f'w_{el}'] for el in ELEMENTS})
    p = budget.profiles
    np.testing.assert_allclose(budget.t_freeze, float(ref.t_melt(P_CMB)), rtol=1e-12, atol=0)
    onset = float(ref.t_melt(float(p.pressure(0.0)))) / float(p.adiabat(0.0, 1.0))
    np.testing.assert_allclose(budget.t_onset, onset, rtol=1e-12, atol=0)
    r = np.linspace(0.0, R_CMB, 33)
    for t_cmb in (3600.0, 4200.0):
        want = np.asarray(p.adiabat(r, t_cmb)) - np.asarray(ref.t_melt(p.pressure(r)))
        np.testing.assert_allclose(
            np.asarray(budget.superheat(r, t_cmb)), want, rtol=1e-12, atol=1e-8
        )
    validation_plot(lambda: _liquidus_figure(budget, ref), 'core_alloy_selector_liquidus')


def _liquidus_figure(budget, ref):
    """The melting temperature the budget reads against AlloyLiquidus and pure iron."""
    import matplotlib.pyplot as plt

    from aragog.core.melting import IronMeltingCurve

    p = budget.profiles
    r = np.linspace(0.0, R_CMB, 25)
    pressure = np.asarray(p.pressure(r)) / 1e9
    t_cmb = budget.t_onset
    read = np.asarray(p.adiabat(r, t_cmb)) - np.asarray(budget.superheat(r, t_cmb))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pure = np.asarray(IronMeltingCurve.t_melt_pure(p.pressure(r)))
    ax.plot(pressure, pure, label='pure Fe')
    ax.plot(pressure, np.asarray(ref.t_melt(p.pressure(r))), label='AlloyLiquidus')
    ax.plot(pressure[::3], read[::3], 'o', ms=4, label='read by the budget')
    adiabat = np.asarray(p.adiabat(r, t_cmb))
    ax.plot(pressure, adiabat, '--', label='adiabat at the onset')
    # Headroom above the lines keeps the legend clear of the data.
    ax.set_ylim(top=pure.max() + 0.5 * (pure.max() - adiabat.min()))
    ax.set(xlabel='Pressure [GPa]', ylabel='Temperature [K]')
    ax.legend(loc='upper left')
    fig.tight_layout()
    return fig


def _growth_figure():
    """The outer-core mass fraction below the onset for S-bearing alloys of fixed composition,
    with the half-frozen core the test accepts; a state outside bottom-up growth, which the guard
    refuses, is drawn as a cross."""
    import matplotlib.pyplot as plt

    from aragog.core.regime import REGIME_BOTTOM_UP, crystallization_regime

    below = np.geomspace(1e-2, 300.0, 40)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for w_s in (0.01, 0.02):
        b, err = _build({'melting_curve': 'alloy', 'w_S': w_s})
        assert err is None, err
        t = b.t_onset - below
        keep = t > b.t_freeze
        x, outer = below[keep], np.array([_outer_fraction(b, v) for v in t[keep]])
        up = np.array([int(crystallization_regime(b, v)) == REGIME_BOTTOM_UP for v in t[keep]])
        (line,) = ax.plot(x[up], outer[up], '.-', ms=4, label=f'{100 * w_s:g} wt% S')
        if (~up).any():
            ax.plot(x[~up], outer[~up], 'x', color=line.get_color(), label='not bottom-up')
    ax.axhline(0.5, color=plt.rcParams['text.color'], ls=':', label='half frozen, accepted')
    ax.set(xscale='log', xlabel='Onset minus CMB temperature [K]')
    ax.set(ylabel='Outer-core mass fraction')
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 0.08))
    fig.tight_layout()
    return fig


@pytest.mark.parametrize('extra', [{'alpha_c': 1.0}, {'c_light': 0.05}])
def test_the_alloy_curve_refuses_a_second_gravitational_model(extra):
    """The alloy keys carry the light elements, so a nonzero alpha_c or c_light, the fixed
    light-element model of the gravitational term, is refused; zeros pass."""
    budget, err = _build({'melting_curve': 'alloy', 'w_S': 0.02, **extra})
    assert budget is None
    assert err is not None and 'one gravitational model' in err, err
    budget, err = _build(
        {'melting_curve': 'alloy', 'w_S': 0.02, 'alpha_c': 0.0, 'c_light': 0.0}
    )
    assert err is None, err


def test_unset_alloy_keys_leave_the_iron_curve_unchanged():
    """A config surface passes every key; alloy keys set to None change no iron budget."""
    iron = {'melting_curve': 'iron', 'light_element_fraction': 0.1, 'depression': 1.2}
    base, err = _build(iron)
    assert err is None, err
    with_keys, err = _build({**iron, **dict.fromkeys(W_KEYS)})
    assert err is None, err
    assert type(with_keys.melting_curve) is type(base.melting_curve)
    assert (with_keys.t_onset, with_keys.t_freeze) == (base.t_onset, base.t_freeze)


_FRACTION = st.one_of(st.none(), st.floats(min_value=0.0, max_value=0.15, allow_nan=False))


@settings(max_examples=25, deadline=None)
@given(st.fixed_dictionaries({}, optional={k: _FRACTION for k in W_KEYS}))
def test_a_valid_composition_is_kept(w):
    """Each valid set of mass fractions reaches the liquidus as given; an unset key is 0."""
    budget, err = _build({'melting_curve': 'alloy', **w})
    assert err is None, err
    assert budget.melting_curve.composition == _expected(w)


@settings(max_examples=25, deadline=None)
@given(
    key=st.sampled_from(W_KEYS),
    bad=st.one_of(
        st.floats(max_value=-1e-12, allow_nan=False, allow_infinity=False),
        st.sampled_from([float('nan'), float('inf'), True, '0.02']),
    ),
)
def test_an_invalid_mass_fraction_is_refused(key, bad):
    """A negative, non-finite, boolean or quoted mass fraction is refused, naming the element."""
    budget, err = _build({'melting_curve': 'alloy', key: bad})
    assert budget is None
    assert err is not None and f'mass fraction of {key[2:]}' in err, err


def test_mass_fractions_summing_to_one_are_refused():
    """Light-element mass fractions that sum to 1 leave no iron: the alloy is refused."""
    budget, err = _build({'melting_curve': 'alloy', 'w_S': 0.5, 'w_O': 0.5})
    assert budget is None
    assert err is not None and 'sum to' in err, err


class _OtherCurve:
    """A melting curve of a class the regime guard does not know."""

    def t_melt(self, pressure, light_element_fraction=None):
        p = jnp.asarray(pressure)
        return 2677.0 * (1.0 + 2.95e-12 * p + 8.37e-25 * p**2)


def test_the_regime_guard_refuses_an_unknown_curve_class():
    """The guard names each curve class; one it does not know is refused, not read as a curve
    without light elements."""
    prof = GaussianCoreProfiles(r_cmb=R_CMB, p_cmb=P_CMB, **PROFILE)
    budget = CoreEnergyBudget(prof, _OtherCurve(), ds_fusion=170.0, icn_width=10.0)
    err = _raised(lambda: refuse_unmodelled_regime(budget, [budget.t_onset + 10.0]))
    assert err is not None and 'unknown melting curve class' in err, err


def _outer_fraction(budget, t_cmb):
    p = budget.profiles
    return 1.0 - float(p.enclosed_mass(budget.r_icb(t_cmb))) / float(p.enclosed_mass(p.r_cmb))


@pytest.mark.physics_invariant
def test_an_alloy_core_keeps_no_outer_core_bound(validation_plot):
    """The outer-core composition of an alloy follows the enrichment law (with no partition keys
    it stays at the bulk value by D = 1), so no outer-core mass bound applies: half the core
    frozen passes with S, as with an alloy of Si, H and N that depresses no melting point."""
    budget, err = _build({'melting_curve': 'alloy', 'w_S': 0.01})
    assert err is None, err
    t_half = brentq(lambda t: _outer_fraction(budget, t) - 0.5, budget.t_freeze, budget.t_onset)
    assert _raised(lambda: refuse_unmodelled_regime(budget, [budget.t_onset + 10.0])) is None
    assert _raised(lambda: refuse_unmodelled_regime(budget, [t_half])) is None

    plain, err = _build({'melting_curve': 'alloy', 'w_Si': 0.05, 'w_H': 0.01, 'w_N': 0.01})
    assert err is None, err
    t_half = brentq(lambda t: _outer_fraction(plain, t) - 0.5, plain.t_freeze, plain.t_onset)
    assert _raised(lambda: refuse_unmodelled_regime(plain, [t_half])) is None
    validation_plot(_growth_figure, 'core_alloy_selector_growth')
