"""Enrichment and signed gravitational heat of a core with retained crystals."""

from __future__ import annotations

import pytest
from test_core_regime_harness import BY_ID, _budget, _scan

from aragog.core import CoreModule
from aragog.core.regime import refuse_unmodelled_regime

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
