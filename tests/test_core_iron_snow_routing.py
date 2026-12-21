"""The alloy core budget gives its stored values unless sulfur falls as crystals.

The values in ``tests/reference/core_alloy_golden.json`` come from the alloy budget before the
key ``freezing`` existed. The default, ``freezing = 'centre'`` and a core without a light
element under ``freezing = 'fall'`` must give them to 1e-12 relative, the comparison of
``tests/test_core_gaussian_default_invariance.py``. Write the file again with
``python tests/test_core_iron_snow_routing.py --write``. The outputs are those of the budget
that the solver and the ledger call, on 4 temperatures through the onset and the inner core.
"""

from __future__ import annotations

import json
import pathlib
import sys

import jax
import numpy as np
import pytest

from aragog.core.module import build_core_module_budget
from tests.test_core_gaussian_default_invariance import _assert_matches

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

GOLDEN = pathlib.Path(__file__).parent / 'reference' / 'core_alloy_golden.json'
GEOMETRY = {'r_cmb': 3480e3, 'p_cmb_fallback': 136e9}
BASE = {'adiabat_mode': 'power_law', 'melting_curve': 'alloy', 'latent_heat': 7.0e5, 'D_S': 0.0}
CASES = {
    'earth_sulfur': {**BASE, 'w_S': 0.01},
    'earth_pure': {**BASE, 'w_S': 0.0},
}


T_CMB = [3600.0, 4200.0, 4400.0, 4700.0]


def _values(budget) -> dict:
    """Onset, freeze-out and the solver and ledger outputs on ``T_CMB``, as floats."""
    t = np.asarray(T_CMB)
    return {
        't_onset': [budget.t_onset],
        't_freeze': [budget.t_freeze],
        'r_icb': [float(budget.r_icb(x)) for x in t],
        'latent_capacity': [float(budget.latent_capacity(x)) for x in t],
        'effective_capacity': [float(budget.effective_capacity(x)) for x in t],
        'dtcmb_dt': [float(budget.dtcmb_dt(x, 1e13, 1e12)) for x in t],
        'heat_change': [budget.heat_change(x, -37.5) for x in t],
    }


def _case(name, **extra):
    return _values(build_core_module_budget({**CASES[name], **extra}, **GEOMETRY))


@pytest.mark.physics_invariant
@pytest.mark.timeout(330)  # 3x the 107 s of a slow runner
@pytest.mark.parametrize(
    'name, extra',
    [
        ('earth_sulfur', {}),
        ('earth_sulfur', {'freezing': 'centre'}),
        ('earth_pure', {}),
        ('earth_pure', {'freezing': 'centre'}),
        ('earth_pure', {'freezing': 'fall'}),
    ],
)
def test_alloy_budget_is_unchanged(name, extra):
    """Every method of the alloy budget gives its stored value to 1e-12 relative, so the new
    key changes nothing outside a core with sulfur that falls; the grid reaches the inner core
    (a latent capacity above 0), so its branches are held too."""
    stored = json.loads(GOLDEN.read_text())[name]
    got = _case(name, **extra)
    assert sorted(got) == sorted(stored)
    for key, ref in stored.items():
        _assert_matches(key, got[key], ref)
    assert max(stored['latent_capacity']) > 0.0 and max(stored['r_icb']) > 0.0


# The default adiabat on the profile of the unit tests, and the power-law adiabat.
PURE_IRON = {
    'default_adiabat': {
        **dict(rho_cen=12500.0, length_scale=7200e3, alpha=1.35e-5, c_p=840.0),
        **{'melting_curve': 'alloy', 'w_S': 0.0, 'latent_heat': 7.0e5, 'D_S': 0.0},
    },
    'power_law': CASES['earth_pure'],
}


@pytest.mark.parametrize('case', sorted(PURE_IRON))
def test_pure_iron_with_fall_builds_the_present_budget(case):
    """Pure iron with ``freezing = 'fall'`` takes the present model: the same leaves, the same
    rate to the bit, and no shell state."""
    a = build_core_module_budget(PURE_IRON[case], **GEOMETRY)
    b = build_core_module_budget({**PURE_IRON[case], 'freezing': 'fall'}, **GEOMETRY)
    leaves_a, leaves_b = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(leaves_a) == len(leaves_b)
    for x, y in zip(leaves_a, leaves_b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    for t in (5000.0, 4000.0):
        assert float(a.dtcmb_dt(t, 1e13)) == float(b.dtcmb_dt(t, 1e13))
    assert b.snow is None


if __name__ == '__main__' and '--write' in sys.argv:
    vals = {name: _case(name) for name in CASES}
    GOLDEN.write_text(
        '{\n'
        + ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in vals.items())
        + '\n}\n'
    )
