"""Check the liquid iron model of Li et al. (2022) in tools/verification/li2022_liquid_iron.py."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import tools.verification.li2022_liquid_iron as li

pytestmark = [pytest.mark.unit, pytest.mark.timeout(120)]

M_FE_MOL = 55.845e-3  # kg/mol
V_MELT = li.M_FE / 7020.0 * 1e30  # A^3/atom at 7.02 g/cm3, the ambient melting point


def _entropy_per_mol(c):
    """Entropy [J/mol/K] at 7.02 g/cm3 and 1811 K with the coefficient table ``c``."""
    old, li.C = li.C, c
    try:
        return float(li.props(V_MELT, 1811.0)['S']) * M_FE_MOL
    finally:
        li.C = old


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_model_meets_the_printed_entropy_and_heat_capacity():
    """Li et al. (2022) print 100.9 J/mol/K (p. 8) and c_p 837.3 J/kg/K (p. 9) at the ambient
    melting point; swapped columns of Table 1 miss the printed entropy."""
    assert abs(_entropy_per_mol(li.C) - 100.9) <= 0.05
    assert float(li.props(V_MELT, 1811.0)['cp']) == pytest.approx(837.3, rel=0.01)
    assert abs(_entropy_per_mol(li.C[:, [0, 2, 1]]) - 100.9) > 1.0


def test_an_isentrope_must_rise_in_pressure():
    """An end pressure at or below the start pressure [GPa], or NaN, is refused, not extrapolated."""
    for p_end in (100.0, 136.0, float('nan')):
        with pytest.raises(ValueError, match='p_end'):
            li.isentrope(136.0, 4000.0, p_end)


def test_an_isentrope_that_leaves_the_model_range_is_refused():
    """An isentrope [GPa, K] whose state turns NaN before ``p_end`` raises, not NaN rows."""
    with pytest.raises(ValueError, match='p_end'):
        li.isentrope(2000.0, 1811.0, 10000.0)


def test_the_volume_must_lie_inside_its_bracket():
    """A pressure [GPa] outside P(hi) to P(lo) at the given temperature is refused."""
    assert float(li.pressure(li.volume(136.0, 4000.0), 4000.0)) == pytest.approx(
        136.0, rel=1e-9
    )
    for p_gpa in (-50.0, 1e6):
        with pytest.raises(ValueError, match='bracket'):
            li.volume(p_gpa, 4000.0)


def test_the_provenance_names_the_commit_of_the_tool_from_any_folder(tmp_path, monkeypatch):
    """The commit in the provenance file is that of the tool, also when run from another folder."""
    repo = Path(li.__file__).resolve().parents[2]
    head = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=repo
    ).stdout.strip()
    if not head:
        pytest.skip('the tool is not in a git checkout')
    monkeypatch.setattr(li, 'ISENTROPES', {'earth': (136.0, 4000.0, 140.0)})
    monkeypatch.setattr(li, 'STATES', [(100.0, 4000.0)])
    monkeypatch.chdir(tmp_path)
    li.main(tmp_path / 'out')
    prov = json.loads((tmp_path / 'out' / 'li2022_liquid_iron_provenance.json').read_text())
    assert prov['commit'] == head
