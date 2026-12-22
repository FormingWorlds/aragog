"""Check the complete TOML example in the configuration guide."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from aragog.solver import EntropySolver
from tests.conftest import EOS_DIR, needs_eos

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60), needs_eos]


@pytest.fixture
def example():
    """Read the complete TOML from the configuration guide."""
    page = Path(__file__).resolve().parents[1] / 'docs/How-to/configuration.md'
    (example,) = re.findall(r'```toml\n(.*?)```', page.read_text(encoding='utf-8'), re.DOTALL)
    return example


def test_configuration_example_initializes_the_cooling_core(tmp_path, example):
    """The example must initialise with core cooling and the energy balance at the CMB."""
    path = tmp_path / 'example.toml'
    path.write_text(example, encoding='utf-8')
    solver = EntropySolver.from_file(filename=str(path), eos_dir=str(EOS_DIR))
    solver.initialize()
    assert solver._inner_bc_kind == 1
    assert solver._core_bc == 'energy_balance'


@pytest.mark.parametrize('core', ['energy_balance', 'gradient', 'quasi_steady'])
@pytest.mark.parametrize('profile', ['constant', 'nearest_boundary'])
def test_validate_and_initialize_agree_on_the_core_length(tmp_path, example, core, profile):
    """Both entry points refuse a zero core length from the nearest boundary for inner 1."""
    from click.testing import CliRunner

    from aragog.cli import cli

    text = example.replace('core_bc = "energy_balance"', f'core_bc = "{core}"').replace(
        'mixing_length_profile = "constant"', f'mixing_length_profile = "{profile}"'
    )
    path = tmp_path / 'core.toml'
    path.write_text(text, encoding='utf-8')
    result = CliRunner().invoke(cli, ['validate', str(path)])
    solver = EntropySolver.from_file(filename=str(path), eos_dir=str(EOS_DIR))
    assert solver.parameters.mesh.mixing_length_profile == profile
    assert solver.parameters.boundary_conditions.core_bc == core
    if profile == 'nearest_boundary' and core in ('energy_balance', 'gradient'):
        assert result.exit_code == 1
        with pytest.raises(ValueError, match='nearest_boundary') as error:
            solver.initialize()
        assert str(error.value) in result.output
    else:
        solver.initialize()
        assert result.exit_code == 0
        assert 'IBC=1' in result.output


@pytest.mark.parametrize('core', ['energy_balance', 'gradient', 'bower2018', 'core_module'])
@pytest.mark.parametrize('inner', [1, 2, 3])
def test_core_length_check_is_specific_to_cooling_modes(inner, core):
    """Only the two cooling modes that use the core gradient need a nonzero length."""
    from aragog.config.boundary import check_core_mixing_length

    if inner == 1 and core in ('energy_balance', 'gradient'):
        with pytest.raises(ValueError) as error:
            check_core_mixing_length(inner, core, 'nearest_boundary')
        assert "mixing_length_profile = 'nearest_boundary'" in str(error.value)
        assert f"core_bc = '{core}'" in str(error.value)
    else:
        assert check_core_mixing_length(inner, core, 'nearest_boundary') is None
