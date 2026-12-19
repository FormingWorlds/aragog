"""Enrichment and signed gravitational heat of a core with retained crystals."""

from __future__ import annotations

import pytest

from aragog.core import CoreModule
from aragog.core.regime import refuse_unmodelled_regime
from tests.test_core_regime_harness import BY_ID, _budget, _scan

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cid', ['fe_grav_a135', 'fe_depressed_a135'])
def test_synthetic_iron(cid):
    """In the equal-molar-mass benchmark, primary solid rejects all solute."""
    from aragog.core.enrichment import EnrichedFronts

    b = _budget(BY_ID[cid], freezing_mode='retained')
    b.fronts = EnrichedFronts(b, reference=True)
    t = b.t_onset - 100
    mass = float(b.profiles.enclosed_mass(b.profiles.r_cmb))
    solid = float(b.solid_mass(t))
    x = b.c_light or b.melting_curve.light_element_fraction
    assert 0 < solid < mass
    assert sum(b.composition(solid).values()) * (mass - solid) == pytest.approx(x * mass)
    assert float(b.profiles.enclosed_mass(b.r_icb(t))) == pytest.approx(solid, rel=1e-6)
    if b.c_light:
        assert b.gravitational_capacity(t) > 0
    else:
        assert b.gravitational_capacity(t) == 0
        assert t > float(b.melting_curve.t_melt(b.profiles.p_cmb))
    refuse_unmodelled_regime(b, _scan(_budget(BY_ID[cid])))
    hot = b.t_onset + 5
    energy = -b.heat_change(hot, t - hot)
    a = CoreModule(b, t_cmb=hot, n_substeps=1)
    assert a.step(energy, 1) == pytest.approx(t, abs=1e-8)
    assert a.step(-energy, 1) == pytest.approx(hot, abs=1e-8)


def test_unknown_solute():
    """A depression alone specifies no liquid enrichment or eutectic."""
    b = _budget(BY_ID['fe_depressed_a135'], freezing_mode='retained')
    a = CoreModule(b, t_cmb=b.t_onset - 10)
    assert a.diagnostics()['core_congruent_solute']
    assert b.gravitational_capacity(a.t_cmb) == 0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('cid', ['freeze_out_s17_o08_c02_a080', 'enriched_o10_si40_h02_a135'])
def test_local_completion(cid):
    """Cooling through isolation traps all solute and reverses at the same heat."""
    import numpy as np

    b = _budget(BY_ID[cid], freezing_mode='retained', latent_heat=7e5)
    path = b.fronts
    mass = float(b.profiles.enclosed_mass(b.profiles.r_cmb))
    cold, hot = b.t_freeze - 10, b.t_onset + 10
    assert cold < path.isolation < hot
    assert path.jump_heat[-1] > 0
    assert b.solid_mass(cold) == pytest.approx(mass, rel=1e-10)
    assert path.released(cold) - path.work(cold) == pytest.approx(7e5 * mass, rel=1e-10)
    a = CoreModule(b, t_cmb=hot, n_substeps=1)
    plateau = float(path.jump_temp[len(path.jump_temp) // 2])
    loss = -b.heat_change(hot, plateau - hot)
    width = float(np.diff(path.jump_heat)[len(path.jump_temp) // 2])
    assert a.step(loss + width / 2, 1) == pytest.approx(plateau, abs=1e-9)
    assert a.step(width / 4, 1) == pytest.approx(plateau, abs=1e-9)
    assert a.step(-loss - 3 * width / 4, 1) == pytest.approx(hot, abs=1e-8)
    full = -b.heat_change(hot, cold - hot)
    assert a.step(full, 1) == pytest.approx(cold, abs=1e-8)
    out = a.diagnostics()
    assert out['fully_frozen'] and out['core_local_freezing']
    assert out['core_congruent_solute']
    assert np.isnan(out['core_w_O_oc'])
    assert out['M_solid_outside_ic_kg'] == pytest.approx(0, abs=1e-10 * mass)
    assert a.step(-full, 1) == pytest.approx(hot, abs=1e-8)


@pytest.mark.physics_invariant
def test_retained_plateau_samples():
    """Heat and solid mass at the warm edge must agree in scalar and vector calls."""
    import jax
    import numpy as np

    b = _budget(BY_ID['freeze_out_s17_o08_c02_a080'], freezing_mode='retained', latent_heat=7e5)
    path = b.fronts
    grid = np.array([b.t_freeze - 1, b.t_freeze, path.isolation, b.t_onset + 1])
    released = np.asarray(jax.vmap(path.released)(grid))
    mass = np.asarray(jax.vmap(path.solid_mass)(grid))
    assert np.all(np.diff(mass) <= 0)
    assert released == pytest.approx(mass * b.latent_heat, rel=1e-10)
    assert released[0] - released[1] == pytest.approx(path.jump_heat[1], rel=1e-9)
    assert released[-1] == 0
    a = CoreModule(b, t_cmb=b.t_freeze, n_substeps=1)
    width = path.jump_heat[1]
    a.step(width / 2, 1)
    assert a.t_cmb == b.t_freeze
    assert a.solid_mass() == pytest.approx((mass[0] + mass[1]) / 2, rel=1e-10)
    assert not a.diagnostics()['fully_frozen']
    a.step(width / 2, 1)
    assert a.diagnostics()['fully_frozen']
    assert a.solid_mass() == pytest.approx(mass[0], rel=1e-10)
    a.step(-width, 1)
    assert a.solid_mass() == pytest.approx(mass[1], rel=1e-10)


@pytest.mark.physics_invariant
def test_retained_hydrogen_limit():
    """Hydrogen alone gives the limiting iron liquidus even at zero iron mass."""
    from aragog.core import CoreEnergyBudget
    from aragog.core.alloy import AlloyLiquidus

    p = _budget(BY_ID['fe_grav_a135']).profiles
    b = CoreEnergyBudget(
        p,
        AlloyLiquidus({'H': 0.125}),
        ds_fusion=172.8,
        icn_width=1.0,
        partition={'H': 0.0},
        freezing_mode='retained',
        latent_heat=7e5,
    )
    f = b.fronts
    assert f.fraction == pytest.approx(0.125, abs=1e-10)
    assert f.jump_mass[-1] == pytest.approx(f.total * 0.125, rel=1e-10)
    assert f.released(b.t_freeze - 1) == pytest.approx(b.latent_heat * f.total, rel=1e-10)
    out = CoreModule(b, t_cmb=b.t_freeze - 1).diagnostics()
    assert out['fully_frozen'] and out['core_missing_terminal_data']
    assert out['core_congruent_solute']


@pytest.mark.physics_invariant
@pytest.mark.parametrize(('element', 'pressure'), [('S', 10e9), ('C', 5e9), ('O', 100e9)])
def test_binary_terminal_mass(element, pressure):
    """Complete rejection at half the eutectic concentration leaves half the mass."""
    import numpy as np

    from aragog.core import CoreEnergyBudget
    from aragog.core.alloy import ELEMENTS, AlloyLiquidus, eutectic
    from aragog.core.inventory import contact_fraction
    from aragog.core.parcels import _local

    te, we = map(float, eutectic(element, pressure))
    b = CoreEnergyBudget(
        _budget(BY_ID['fe_grav_a135']).profiles,
        AlloyLiquidus({element: we / 2}),
        ds_fusion=172.8,
        icn_width=1.0,
        partition={element: 0.0},
        latent_heat=7e5,
    )
    c, d = (
        np.array([a[k] for k in ELEMENTS]) for a in (b.melting_curve.composition, b.partition)
    )
    end = contact_fraction([we / 2], [0.0], [1 / we])
    t, liquid, heat, fractions = _local(
        b, np.array([pressure]), np.ones(1), np.ones(1), c, d, np.array([end]), np.inf
    )
    assert liquid[-1, 0] == pytest.approx(0.5, abs=1e-10)
    assert t[-1, 0] == pytest.approx(te, abs=1e-7)
    assert fractions[ELEMENTS.index(element), -1, 0] == pytest.approx(we, abs=1e-10)
    assert heat[-1, 0] + liquid[-1, 0] * b.latent_heat == pytest.approx(b.latent_heat)


@pytest.mark.physics_invariant
def test_simultaneous_terminal_parcels():
    """Equal-temperature parcels share a plateau in either radial order."""
    import numpy as np

    from aragog.core import CoreEnergyBudget
    from aragog.core.alloy import ELEMENTS, AlloyLiquidus, eutectic
    from aragog.core.enrichment import EnrichedFronts
    from aragog.core.parcels import _complete

    te, we = map(float, eutectic('S', 10e9))
    b = CoreEnergyBudget(
        _budget(BY_ID['fe_grav_a135']).profiles,
        AlloyLiquidus({'S': we}),
        ds_fusion=172.8,
        icn_width=1.0,
        partition={'S': 0.0},
        latent_heat=7e5,
    )
    c, d = (
        np.array([a[k] for k in ELEMENTS]) for a in (b.melting_curve.composition, b.partition)
    )
    for weights in ([0.25, 0.75], [0.75, 0.25]):
        path = EnrichedFronts.__new__(EnrichedFronts)
        path.total = float(b.profiles.enclosed_mass(b.profiles.r_cmb))
        path.initial = c * path.total
        path.dense = False
        path.isolation = te + 10
        path.rows = [(path.isolation, 0, 0, 0, 0)]
        _complete(
            path,
            b,
            np.full(2, 10e9),
            np.ones(2),
            np.linspace(0, b.profiles.r_cmb, 3),
            np.array(weights) * path.total,
            c,
            d,
            np.ones(2),
            np.zeros((len(c), 2)),
        )
        path._table(b, *np.array(path.rows).T)
        b.fronts = path
        assert path.jump_temp == pytest.approx([te], abs=1e-7)
        a = CoreModule(b, t_cmb=path.jump_temp[0], n_substeps=1)
        loss = b.latent_heat * path.total / 3
        assert a.step(loss, 1) == path.jump_temp[0]
        assert a.solid_mass() / path.total == pytest.approx(1 / 3, abs=1e-10)
        assert a.step(-loss, 1) == path.jump_temp[0]
        assert a.solid_mass() / path.total == pytest.approx(0, abs=1e-10)


@pytest.mark.physics_invariant
def test_inverse_requires_positive_capacity_between_nodes():
    """Decreasing heat at the knots can hide a reversal inside one interval."""
    import numpy as np

    from aragog.core.enrichment import EnrichedFronts

    b = _budget(BY_ID['fe_grav_a135'])
    sec = float(b.secular_capacity())
    t = np.arange(4003, 3999, -1, dtype=float)
    work = sec * np.array([0, -0.1, -1, -1.1])
    zeros = np.zeros_like(work)
    f = EnrichedFronts.__new__(EnrichedFronts)
    f.jump_temp = None
    assert np.all(np.diff(work) - sec * np.diff(t) > 0)
    f._table(b, t, zeros, zeros, zeros, work / 2)
    assert 0 < sec + f.gravity(4001.5) < sec
    with pytest.raises(ValueError, match='heat capacity'):
        f._table(b, t, zeros, zeros, zeros, work)
