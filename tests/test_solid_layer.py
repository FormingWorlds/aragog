"""The boundary layer in a solid iron core: its settings, the balance of the 2 layers at the
core-mantle boundary for any pair of temperatures, and its derivative."""

from __future__ import annotations

import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip('hypothesis')
from hypothesis import example, given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402
from scipy.constants import G  # noqa: E402
from scipy.integrate import quad  # noqa: E402

from aragog.core.module import CoreModule, build_core_module_budget  # noqa: E402
from aragog.core.solid_layer import (  # noqa: E402
    RAMP_WIDTH,
    LayerProperties,
    SolidIronLayer,
    check_solid_creep,
)
from tests.conftest import PALEOS_CUT, write_core  # noqa: E402
from tests.test_solid_layer_validation import CORE, P_CMB, R_CMB  # noqa: E402

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

# The iron at the boundary of a planet of 8 Earth masses
IRON = LayerProperties(buoyancy=4.36, diffusivity=8.35e-6, t_melt=11500.0)
LAWS = {'nishihara2023': None, 'constant': 1e14}


def _build(**params):
    return build_core_module_budget(CORE | params, r_cmb=R_CMB, p_cmb_fallback=P_CMB)


def _mantle(t_mantle, amplitude=7.4, xp=np):
    """Flux of a mantle layer, ``amplitude`` (T_s - t_mantle)^(4/3), odd in the contrast."""

    def flux(t_s):
        x = t_s - t_mantle
        return amplitude * xp.sign(x) * xp.abs(x) ** (4.0 / 3.0)

    return flux


@jax.jit
def _surface_jax(layer, t_core, t_mantle, amplitude):
    return layer.surface(IRON, t_core, t_mantle, _mantle(t_mantle, amplitude, jnp))


@given(
    law=st.one_of(
        st.sampled_from(['none', 'constant', 'nishihara2023', 'Nishihara2023', '']),
        st.booleans(),
        st.none(),
        st.floats(),
    ),
    viscosity=st.one_of(st.none(), st.booleans(), st.floats(), st.integers(), st.text()),
)
@example(law='constant', viscosity=10**400)
def test_only_a_known_law_with_its_own_viscosity_is_accepted(law, viscosity):
    """``'constant'`` needs a real, finite viscosity above 0 and the other laws take none."""
    real = isinstance(viscosity, (int, float)) and not isinstance(viscosity, bool)
    good = (law in ('none', 'nishihara2023') and viscosity is None) or (
        law == 'constant' and real and 0.0 < viscosity <= sys.float_info.max
    )
    params = dict(solid_creep=law, solid_viscosity=viscosity, k_core=130.0)
    if good:
        check_solid_creep(law, viscosity)
        assert (_build(**params).solid_layer is None) == (law == 'none')
        return
    with pytest.raises(ValueError, match='solid_creep|solid_viscosity'):
        check_solid_creep(law, viscosity)
    with pytest.raises(ValueError, match='solid_creep|solid_viscosity'):
        _build(**params)


def test_the_settings_reach_the_layer_and_its_equations():
    """The layer takes the conductivity of the core and the law; without a law there is none,
    and the 2 laws have the flux exponents 4/3 and 5/3."""
    creep = _build(solid_creep='nishihara2023', k_core=130.0).solid_layer
    even = _build(solid_creep='constant', solid_viscosity=1e16, k_core=90.0).solid_layer
    assert (creep.law, creep.conductivity, creep.viscosity) == ('nishihara2023', 130, None)
    assert (even.law, even.conductivity, even.viscosity) == ('constant', 90, 1e16)
    assert creep.power == pytest.approx(5.0 / 3.0, rel=1e-15)
    assert even.power == pytest.approx(4.0 / 3.0, rel=1e-15)
    assert _build().solid_layer is None
    assert _build(k_core=130.0, solid_creep='none').solid_layer is None


@pytest.mark.parametrize('k_core', [None, 0.0, -1.0, math.nan, math.inf, True, '130', []])
def test_the_layer_needs_a_conductivity(k_core):
    """A conductivity that is missing, not a number above 0 or not finite is refused when a law
    is set, and the layer itself refuses the law ``'none'``."""
    with pytest.raises(ValueError, match='k_core'):
        SolidIronLayer('constant', k_core, 1e14)
    with pytest.raises(ValueError, match='has no solid iron layer'):
        SolidIronLayer('none', 130.0)


@pytest.mark.parametrize(
    'other',
    [
        dict(stratification=True, k_core=130.0, layer_cells=8),
        dict(capacity_mode='legacy', legacy_rho_core=1.8e4, legacy_tfac=1.1, k_core=130.0),
        dict(melting_curve='alloy', w_S=0.05, D_S=0.1, k_core=130.0),
    ],
)
def test_a_core_with_other_structure_refuses_the_layer(other):
    """The layer sits on 1 core temperature and 1 melting point: a stratified, an enriched and
    a legacy core are refused with the layer and build without it."""
    core = {k: v for k, v in CORE.items() if not (k.startswith('t_m') and 'w_S' in other)}

    def build(**params):
        return build_core_module_budget(core | params, r_cmb=R_CMB, p_cmb_fallback=P_CMB)

    with pytest.raises(ValueError, match='solid iron layer needs a well-mixed core'):
        build(**other, solid_creep='nishihara2023')
    assert build(**other).solid_layer is None


def test_a_tabulated_core_refuses_the_layer(tmp_path):
    """The expansivity of the layer comes from an analytic adiabat, so a core from a table is
    refused with the layer and builds without it."""
    profile, _ = write_core(tmp_path / 'core.npz')
    tables = dict(core_liquid_table=str(PALEOS_CUT), core_profile_file=str(profile))

    def build(law):
        params = tables | dict(profile_source='paleos', k_core=130.0, solid_creep=law)
        return build_core_module_budget(params, r_cmb=3.48e6, p_cmb_fallback=136e9)

    with pytest.raises(ValueError, match='solid iron layer needs a well-mixed core'):
        build('nishihara2023')
    assert build('none').tabulated


def test_a_core_under_a_heat_flow_from_outside_refuses_the_layer():
    """``CoreModule`` takes the CMB heat flow as input, so a layer would have no effect."""
    with pytest.raises(ValueError, match='solid iron layer needs the solver'):
        CoreModule(_build(k_core=130.0, solid_creep='nishihara2023'), t_cmb=11000.0)
    assert CoreModule(_build(k_core=130.0), t_cmb=11000.0).t_cmb == pytest.approx(11000.0)


@pytest.mark.physics_invariant
def test_the_layer_takes_the_properties_of_the_iron_at_the_boundary():
    """``alpha rho g`` and the diffusivity against the mass integral of the Gaussian density and
    the expansivity ``0.37 rho c_p / (P + 21 GPa)`` of the adiabat ``T ~ (P + 21 GPa)^0.37``."""
    budget = _build(k_core=130.0, solid_creep='nishihara2023')
    found = budget.solid_layer.properties(budget)

    def density(r):
        return CORE['rho_cen'] * np.exp(-((r / CORE['length_scale']) ** 2))

    mass = quad(lambda r: 4.0 * np.pi * r**2 * density(r), 0.0, R_CMB, epsrel=1e-12)[0]
    rho, gravity = density(R_CMB), G * mass / R_CMB**2
    expansivity = 0.37 * rho * CORE['c_p'] / (P_CMB + 21e9)
    assert found.buoyancy == pytest.approx(expansivity * rho * gravity, rel=1e-4)
    assert found.diffusivity == pytest.approx(130.0 / (rho * CORE['c_p']), rel=1e-6)
    assert found.t_melt == pytest.approx(11500.0)
    np.testing.assert_allclose([v for v in found], [v for v in IRON], rtol=0.01)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
def test_a_wrong_iron_surface_fails_the_call(law, monkeypatch):
    """A root search that ends away from the balance gives NaN in JAX and an error in NumPy, not
    a flux that the iron and the mantle do not share."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    t_core, t_mantle = IRON.t_melt - 10.0, IRON.t_melt - 566.0
    t_s, flux = layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))
    wrong = {'miss': 0.0}

    def root(*args, **kwargs):
        return t_core - t_s + wrong['miss']

    monkeypatch.setattr(jax.lax, 'custom_root', root)
    monkeypatch.setattr('scipy.optimize.brentq', root)
    found = layer.surface(IRON, t_core, t_mantle, _mantle(t_mantle, xp=jnp))[1]
    assert float(found) == pytest.approx(flux, rel=1e-9)
    wrong['miss'] = 1e-7  # [K]: the balance misses by 2e-6 K, inside the limit of 6e-6 K
    near = layer.surface(IRON, t_core, t_mantle, _mantle(t_mantle, xp=jnp))[1]
    assert float(near) == pytest.approx(flux, rel=1e-6)
    assert layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))[1] == pytest.approx(
        flux, rel=1e-6
    )
    wrong['miss'] = 1e-6  # [K]: the balance misses by 2e-5 K, the limit is 6e-6 K
    assert np.isnan(layer.surface(IRON, t_core, t_mantle, _mantle(t_mantle, xp=jnp))[1])
    with pytest.raises(ValueError, match='do not carry the same flux'):
        layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))


@pytest.mark.physics_invariant
def test_an_iron_surface_as_cold_as_the_mantle_fails_the_call_under_stiff_iron(monkeypatch):
    """Iron of 1e34 Pa s carries less than 1e-8 of the flux without a layer. A root search that
    ends at the mantle temperature gives a flux of 0, which is close to that small flux but not
    a balance of the 2 layers."""
    layer = SolidIronLayer('constant', 130.0, 1e34)
    t_core, t_mantle = IRON.t_melt - 10.0, IRON.t_melt - 566.0
    flux = layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))[1]
    assert 0.0 < flux < 1e-8 * _mantle(t_mantle)(t_core)
    monkeypatch.setattr(jax.lax, 'custom_root', lambda *args, **kwargs: t_core - t_mantle)
    monkeypatch.setattr('scipy.optimize.brentq', lambda *args, **kwargs: t_core - t_mantle)
    assert np.isnan(layer.surface(IRON, t_core, t_mantle, _mantle(t_mantle, xp=jnp))[1])
    with pytest.raises(ValueError, match='do not carry the same flux'):
        layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))


@pytest.mark.physics_invariant
@settings(max_examples=150, deadline=None)
@given(
    law=st.sampled_from(sorted(LAWS)),
    log_viscosity=st.floats(0.0, 30.0),
    above=st.one_of(st.floats(-4000.0, 200.0), st.floats(-0.02, 0.03)),
    contrast=st.one_of(st.floats(-3000.0, 6000.0), st.floats(-1e-3, 1e-3)),
    log_amplitude=st.floats(-3.0, 4.0),
)
@example(law='constant', log_viscosity=0.0, above=0.0, contrast=2.0**-23, log_amplitude=0.0)
@example(law='constant', log_viscosity=0.0, above=0.0, contrast=4.16e-11, log_amplitude=0.0)
@example(law='constant', log_viscosity=0.0, above=1e-10, contrast=1e-10, log_amplitude=0.0)
@example(law='constant', log_viscosity=0.0, above=-1.0, contrast=2e-6, log_amplitude=-3.0)
def test_both_layers_carry_the_same_heat_at_any_state(
    law, log_viscosity, above, contrast, log_amplitude
):
    """The iron surface lies between the 2 temperatures, the flux is not above that without a
    layer, the 2 paths agree, and the resistance acts only on frozen iron that loses heat."""
    layer = SolidIronLayer(law, 130.0, 10.0**log_viscosity if law == 'constant' else None)
    t_core = IRON.t_melt + above
    t_mantle, amplitude = t_core - contrast, 10.0**log_amplitude
    mantle_flux = _mantle(t_mantle, amplitude)
    free = mantle_flux(t_core)
    t_s, flux = layer.surface_np(IRON, t_core, t_mantle, mantle_flux)
    t_jax, flux_jax = _surface_jax(layer, t_core, t_mantle, amplitude)
    if above >= RAMP_WIDTH or t_mantle >= t_core:
        assert t_s == t_core == float(t_jax)
        assert flux == free and float(flux_jax) == pytest.approx(free, rel=1e-13)
        return
    for surface, heat in ((t_s, flux), (float(t_jax), float(flux_jax))):
        assert t_mantle <= surface <= t_core
        assert 0.0 <= heat <= free * (1.0 + 1e-12)
    if contrast < 1e-6:
        return  # the float spacing of T_core leaves too few digits of the contrast
    # Rounding of T_s, relative to the contrast. The flux is held between those 12 spacings above
    # and below T_s, so 2 paths 6 spacings apart differ by 4/3 of 30 spacings.
    spacing = np.spacing(t_core) / contrast
    assert abs(float(t_jax) - t_s) <= (1e-8 + 6.0 * spacing) * contrast
    assert abs(float(flux_jax) - flux) <= (1e-7 + 40.0 * spacing) * free
    # the heat that the frozen iron carries at this contrast, relative to the flux without a
    # layer or, for iron that is too stiff for it, as a contrast
    w, x = float(layer.weight(t_core, IRON.t_melt, np)), t_core - t_s
    carried = float(layer.flux(x, t_core, IRON, np))
    miss = [abs(carried - w**layer.power * flux) / free]
    if carried > 0.0:
        miss.append(x / contrast * abs(1.0 - w * (flux / carried) ** (1.0 / layer.power)))
    assert min(miss) < 1e-7 + 1e-13 * t_core / contrast


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
def test_the_layer_builds_up_between_the_ramp_edges(law):
    """The flux falls from the free flux at the upper edge to its smallest value at the melting
    point without a step, and a colder core keeps the full layer."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    above = np.linspace(1.2, -0.2, 141) * RAMP_WIDTH
    flux = []
    for d in above:
        t_core = IRON.t_melt + d
        flux.append(layer.surface_np(IRON, t_core, t_core - 556.0, _mantle(t_core - 556.0))[1])
    flux = np.array(flux) / _mantle(0.0)(556.0)
    assert np.all(np.diff(flux) <= 1e-9)
    np.testing.assert_allclose(flux[above >= RAMP_WIDTH], 1.0, rtol=1e-12)
    assert np.ptp(flux[above <= 0.0]) < 1e-5 and flux[-1] < 0.1
    assert abs(np.diff(flux)).max() < 0.2
    # y^2 (3 - 2 y) at y = 1/4, 1/2 and 3/4 of the 0.01 K above the melting point
    weight = layer.weight(IRON.t_melt + np.array([0.0075, 0.005, 0.0025]), IRON.t_melt, np)
    np.testing.assert_allclose(weight, [0.15625, 0.5, 0.84375], atol=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
@pytest.mark.parametrize('above', [-300.0, 0.3 * RAMP_WIDTH, 0.9 * RAMP_WIDTH])
def test_the_derivative_of_the_flux_is_that_of_the_balance(law, above):
    """The derivative to both temperatures equals central differences of the flux; without the
    change of the iron surface it would be that of the mantle layer alone."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    t_core, t_mantle = IRON.t_melt + above, IRON.t_melt + above - 556.0

    def flux(t_core, t_mantle):
        return _surface_jax(layer, t_core, t_mantle, 7.4)[1]

    slopes = [float(d) for d in jax.grad(flux, argnums=(0, 1))(t_core, t_mantle)]
    h = 2e-6 if above > 0.0 else 1e-3
    central = [
        float(flux(t_core + h, t_mantle) - flux(t_core - h, t_mantle)) / (2.0 * h),
        float(flux(t_core, t_mantle + 1e-3) - flux(t_core, t_mantle - 1e-3)) / 2e-3,
    ]
    np.testing.assert_allclose(slopes, central, rtol=2e-3)
    alone = 4.0 / 3.0 * _mantle(0.0)(556.0) / 556.0
    assert slopes[1] < 0.0 and abs(slopes[1] / alone + 1.0) > 0.05


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
@pytest.mark.parametrize(('above', 'contrast'), [(5.0, 556.0), (-10.0, -40.0)])
def test_the_derivative_without_a_layer_is_that_of_the_mantle_flux(law, above, contrast):
    """Above the ramp, or below a hotter mantle, reverse-mode differentiation gives the slope
    of the mantle flux and no NaN from the branch of the layer."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    t_core = IRON.t_melt + above

    def flux(t_core, t_mantle):
        return _surface_jax(layer, t_core, t_mantle, 7.4)[1]

    slopes = jax.grad(flux, argnums=(0, 1))(t_core, t_core - contrast)
    slope = 4.0 / 3.0 * 7.4 * abs(contrast) ** (1.0 / 3.0)
    np.testing.assert_allclose(slopes, [slope, -slope], rtol=1e-9)
    assert flux(t_core, t_core - contrast) == pytest.approx(0.75 * slope * contrast, rel=1e-9)


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
@pytest.mark.parametrize(
    'step, contrast', [(0.9, 555.0), (0.5, 555.0), (0.5, 25.0), (0.98, 1.0)]
)
def test_a_jump_of_the_mantle_flux_leaves_the_flux_continuous(law, step, contrast):
    """Where the mantle layer changes phase its flux jumps: it is ``step`` times smaller below a
    surface temperature. While the balance lies in the jump, the iron sets the flux between the
    2 sides."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    t_core = IRON.t_melt - 1.0
    t_mantle = t_core - contrast

    def with_jump(at, xp):
        smooth = _mantle(t_mantle, 7.4, xp)
        return lambda t_s: smooth(t_s) * xp.where(t_s < at, step, 1.0)

    t_plain = layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))[0]
    seen = []
    for at in t_plain + np.linspace(-0.072, 0.072, 81) * contrast:
        jump = with_jump(at, np)
        t_s, flux = layer.surface_np(IRON, t_core, t_mantle, jump)
        t_jax, flux_jax = layer.surface(
            IRON, jnp.float64(t_core), jnp.float64(t_mantle), with_jump(at, jnp)
        )
        assert float(t_jax) == pytest.approx(t_s, abs=1e-9)
        assert float(flux_jax) == pytest.approx(flux, rel=1e-8)
        sides = sorted((float(jump(t_s - 1e-9)), float(jump(t_s + 1e-9))))
        assert sides[0] * (1.0 - 1e-6) <= flux <= sides[1] * (1.0 + 1e-6)
        carried = float(layer.flux(t_core - t_s, t_core, IRON, np))
        assert carried == pytest.approx(flux, rel=1e-6)
        seen.append((t_s - at, flux))
    on_jump = np.abs([d for d, _ in seen]) < 1e-9
    assert on_jump.any()
    assert np.abs(np.diff([f for _, f in seen])).max() < 0.03 * seen[0][1]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
@pytest.mark.parametrize('above', [-300.0, 0.5 * RAMP_WIDTH])
@pytest.mark.parametrize('step', [0.5, 0.97])
def test_the_derivative_on_a_jump_is_that_of_the_iron(law, above, step):
    """While the iron surface stands at a phase boundary of the mantle layer, which is a fixed
    mean temperature of this layer, the derivatives of the flux equal central differences;
    those of the mantle layer beside the jump differ by more than 5 %. The iron surface then
    follows only the mantle temperature, and it falls when this rises."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    t_core, t_mantle = IRON.t_melt + above, IRON.t_melt + above - 556.0
    t_s = layer.surface_np(IRON, t_core, t_mantle, _mantle(t_mantle))[0]
    boundary = 0.5 * (t_s + t_mantle) + 0.2 * (1.0 - step) * (t_s - t_mantle)

    @jax.jit
    def flux(t_core, t_mantle):
        smooth = _mantle(t_mantle, 7.4, jnp)

        def mantle_flux(t_s):
            return smooth(t_s) * jnp.where(0.5 * (t_s + t_mantle) < boundary, step, 1.0)

        return layer.surface(IRON, t_core, t_mantle, mantle_flux)

    assert float(flux(t_core, t_mantle)[0]) == pytest.approx(2 * boundary - t_mantle, abs=1e-9)
    of_surface, slopes = np.array(jax.jacfwd(flux, argnums=(0, 1))(t_core, t_mantle))
    np.testing.assert_allclose(of_surface, [0.0, -1.0], atol=1e-12)
    h = 1e-6 if above > 0.0 else 1e-3
    central = [
        float(flux(t_core + h, t_mantle)[1] - flux(t_core - h, t_mantle)[1]) / (2.0 * h),
        float(flux(t_core, t_mantle + 1e-3)[1] - flux(t_core, t_mantle - 1e-3)[1]) / 2e-3,
    ]
    np.testing.assert_allclose(slopes, central, rtol=2e-3)
    x = 2 * boundary - 2 * t_mantle
    beside = -4.0 / 3.0 * 7.4 * x ** (1.0 / 3.0)
    assert abs(slopes[1] / beside - 1.0) > 0.05


@pytest.mark.physics_invariant
def test_the_flux_is_flat_from_its_largest_value_on():
    """The derivative of the creep flux to the contrast is 0 at the largest flux and beyond it,
    where 15.8 T_melt x = 20 (T_core - x / 2)^2, and positive below."""
    layer, t_core = SolidIronLayer('nishihara2023', 130.0), 11200.0
    b = 20.0 * t_core + 15.8 * IRON.t_melt
    largest = (b - math.sqrt(b * b - (20.0 * t_core) ** 2)) / 10.0
    assert 15.8 * IRON.t_melt * largest == pytest.approx(20 * (t_core - largest / 2) ** 2)
    slope = jax.grad(lambda x: layer.flux(x, t_core, IRON))
    mean = float(layer.flux(largest, t_core, IRON)) / largest
    for x in (np.nextafter(largest, 0.0), largest, np.nextafter(largest, 1e9), 1.1 * largest):
        assert abs(float(slope(x))) < 1e-6 * mean
    assert float(slope(0.5 * largest)) > 0.1 * mean


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
def test_a_mantle_that_takes_no_heat_leaves_the_iron_surface_at_the_core(law):
    """Without a flux, or with one into the core, there is no contrast in the iron, on both
    paths, and the iron surface follows the core."""
    layer, t_core = SolidIronLayer(law, 130.0, LAWS[law]), IRON.t_melt - 50.0
    for heat in (0.0, -5.0):
        found = layer.surface(IRON, t_core, t_core - 500.0, lambda t: jnp.asarray(heat))
        assert [float(v) for v in found] == [t_core, heat]
        assert layer.surface_np(IRON, t_core, t_core - 500.0, lambda t: heat) == (t_core, heat)

        def surface(t):
            return jnp.stack(
                layer.surface(IRON, t, t_core - 500.0, lambda t_s: 0.0 * t_s + heat)
            )

        np.testing.assert_allclose(jax.jacfwd(surface)(t_core), [1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize('law', sorted(LAWS))
def test_a_flux_that_is_not_finite_fails_the_call(law):
    """Without a balance the JAX path returns NaN, which fails the step of the solver, and the
    NumPy path raises; a frozen core that gains heat does not need the balance."""
    layer = SolidIronLayer(law, 130.0, LAWS[law])
    t_core = IRON.t_melt - 50.0
    _, flux = _surface_jax(layer, t_core, t_core - 500.0, math.nan)
    assert math.isnan(float(flux))
    with pytest.raises(ValueError):
        layer.surface_np(IRON, t_core, t_core - 500.0, lambda t: math.nan)
    molten = IRON._replace(t_melt=math.nan)  # a melting point that is not a number
    flux = layer.surface(molten, t_core, t_core - 500.0, _mantle(t_core - 500.0, 7.4, jnp))[1]
    assert math.isnan(float(flux))
    with pytest.raises(ValueError):
        layer.surface_np(molten, t_core, t_core - 500.0, _mantle(t_core - 500.0))
    t_s, flux = _surface_jax(layer, t_core, t_core + 500.0, 7.4)
    assert float(t_s) == t_core and float(flux) == pytest.approx(-7.4 * 500 ** (4 / 3))
