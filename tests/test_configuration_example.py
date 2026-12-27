"""Check the complete TOML example in the configuration guide."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from aragog.solver import EntropySolver
from tests.conftest import EOS_DIR, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60), needs_eos]


def test_configuration_example_initializes_the_cooling_core(tmp_path):
    """The example must initialise with core cooling and the energy balance at the CMB."""
    page = Path(__file__).resolve().parents[1] / 'docs/How-to/configuration.md'
    (example,) = re.findall(r'```toml\n(.*?)```', page.read_text(encoding='utf-8'), re.DOTALL)
    path = tmp_path / 'example.toml'
    path.write_text(example, encoding='utf-8')
    solver = EntropySolver.from_file(filename=str(path), eos_dir=str(EOS_DIR))
    solver.initialize()
    assert solver._inner_bc_kind == 1
    assert solver._core_bc == 'energy_balance'
