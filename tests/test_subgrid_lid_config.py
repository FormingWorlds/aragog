"""Tests of the sub-grid lid config fields and their validator."""

from __future__ import annotations

import math

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aragog.config.boundary import BoundaryConfig, check_subgrid_lid
from aragog.parser import _BoundaryConditionsParameters

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

BASE = dict(
    outer_boundary_condition=1,
    outer_boundary_value=0.0,
    inner_boundary_condition=1,
    inner_boundary_value=0.0,
    emissivity=1.0,
    equilibrium_temperature=255.0,
    core_heat_capacity=880.0,
)
GOOD = dict(
    subgrid_lid=True,
    lid_delta_on=1.0,
    lid_delta_lo=None,
    lid_handover_cells=3,
    lid_ra_crit=450.0,
)
BAD_NUMBERS = [0, 0.0, -1.0, -1e-300, math.nan, math.inf, -math.inf, True, False, '1.0', None]


def _both(**fields):
    """Build the attrs config and the parser dataclass (normalised) with the same fields."""
    BoundaryConfig(**BASE, **fields)
    _BoundaryConditionsParameters(**BASE, **fields).normalize()


def test_defaults_keep_the_lid_off():
    """The lid is off by default on both config layers, so existing configs are unchanged."""
    a = BoundaryConfig(**BASE)
    b = _BoundaryConditionsParameters(**BASE)
    b.normalize()
    for cfg in (a, b):
        assert cfg.subgrid_lid is False
        assert (cfg.lid_delta_on, cfg.lid_delta_lo, cfg.lid_handover_cells) == (1.0, None, 3)
        assert cfg.lid_ra_crit == pytest.approx(450.0, abs=0)


def test_valid_settings_pass_on_both_layers():
    """Valid settings, with and without an explicit delta_lo, construct on both layers."""
    _both(**GOOD)
    _both(**{**GOOD, 'lid_delta_lo': 0.25, 'lid_handover_cells': 1})
    _both(**{**GOOD, 'subgrid_lid': False, 'lid_delta_on': 5e3})
    assert check_subgrid_lid(True, 1.0, 0.999999, 1, 1e-3, 1, 'core_module', False) is None


@pytest.mark.parametrize('value', [1, 0, 'true', None, 1.0])
def test_subgrid_lid_must_be_bool(value):
    """A number or a string for the switch is refused, on both layers."""
    with pytest.raises(ValueError, match='subgrid_lid must be true or false'):
        _both(**{**GOOD, 'subgrid_lid': value})
    with pytest.raises(ValueError, match='subgrid_lid must be true or false'):
        BoundaryConfig(**BASE, **{**GOOD, 'subgrid_lid': value})


@pytest.mark.parametrize('field', ['lid_delta_on', 'lid_ra_crit'])
@pytest.mark.parametrize('value', BAD_NUMBERS)
def test_positive_fields_refuse_bad_values(field, value):
    """lid_delta_on and lid_ra_crit refuse 0, negatives, NaN, inf, bools, strings and None."""
    with pytest.raises(ValueError, match=f'{field} must be a finite number > 0'):
        _both(**{**GOOD, field: value})


@pytest.mark.parametrize('value', [0, 0.0, -0.5, 1.0, 2.0, math.nan, math.inf, True, '0.5'])
def test_delta_lo_must_lie_below_delta_on(value):
    """lid_delta_lo refuses all outside (0, lid_delta_on), edges included, and non-numbers."""
    with pytest.raises(ValueError, match='lid_delta_lo must be a finite number in'):
        _both(**{**GOOD, 'lid_delta_lo': value})


def test_the_smallest_thickness_lies_above_the_floor_of_the_conduction():
    """Below 1e-5 m the profile would hold the heat of a thicker lid, so it is refused with
    the lid on, also where it is the default of half the onset thickness."""
    for fields in ({'lid_delta_on': 1.9e-5}, {'lid_delta_lo': 0.99e-5}):
        with pytest.raises(ValueError, match='lid_delta_lo must be at least 1e-05 m'):
            _both(**{**GOOD, **fields})
        _both(**{**GOOD, **fields, 'subgrid_lid': False})
    _both(**{**GOOD, 'lid_delta_on': 2.0e-5})
    _both(**{**GOOD, 'lid_delta_lo': 1.0e-5})


@pytest.mark.parametrize('value', [0, -3, 2.0, 3.0, True, '3', None, math.nan])
def test_handover_cells_must_be_integer_at_least_one(value):
    """lid_handover_cells refuses 0, negatives, floats (also integral), bools and strings."""
    with pytest.raises(ValueError, match='lid_handover_cells must be'):
        _both(**{**GOOD, 'lid_handover_cells': value})


@pytest.mark.parametrize('outer', [2, 4])
def test_lid_refused_without_grey_body(outer):
    """With the lid on, an outer boundary other than the grey body or the fixed surface
    temperature is refused; off, it passes."""
    with pytest.raises(ValueError, match='needs outer_boundary_condition'):
        BoundaryConfig(**{**BASE, 'outer_boundary_condition': outer}, **GOOD)
    BoundaryConfig(
        **{**BASE, 'outer_boundary_condition': outer}, **{**GOOD, 'subgrid_lid': False}
    )


def test_lid_refused_on_gradient_core():
    """The gradient core replaces the state layout, so the lid is refused there."""
    with pytest.raises(ValueError, match="not available on core_bc = 'gradient'"):
        _both(**GOOD, core_bc='gradient')
    _both(**{**GOOD, 'subgrid_lid': False}, core_bc='gradient')


@settings(max_examples=200, deadline=None)
@given(
    on=st.floats(allow_nan=True, allow_infinity=True),
    lo=st.one_of(st.none(), st.floats(allow_nan=True, allow_infinity=True)),
    cells=st.one_of(st.integers(-5, 50), st.floats(allow_nan=True), st.booleans()),
    ra=st.floats(allow_nan=True, allow_infinity=True),
)
def test_validator_accepts_exactly_the_valid_domain(on, lo, cells, ra):
    """Over the full float domain the validator passes exactly the documented valid set."""
    valid = (
        math.isfinite(on)
        and on > 0
        and math.isfinite(ra)
        and ra > 0
        and (lo is None or (math.isfinite(lo) and 0 < lo < on))
        and (0.5 * on if lo is None else lo) >= 1.0e-5
        and isinstance(cells, int)
        and not isinstance(cells, bool)
        and cells >= 1
    )
    try:
        check_subgrid_lid(True, on, lo, cells, ra, 1, 'energy_balance', False)
        accepted = True
    except ValueError:
        accepted = False
    assert accepted is valid
    assert isinstance(accepted, bool)


@pytest.mark.parametrize(
    ('fields', 'word'),
    [(dict(param_utbl=True), 'param_utbl'), (dict(core_bc='bower2018'), 'bower2018')],
)
def test_lid_refuses_a_setup_it_would_ignore_or_has_no_test_of(fields, word):
    """The lid replaces the surface flux, so the UTBL correction would be dropped without a
    message; the parity core mode has no lid path under test. Both layers refuse them with the
    lid on and accept them with the lid off."""
    with pytest.raises(ValueError, match=word):
        _both(**GOOD, **fields)
    _both(**{**GOOD, 'subgrid_lid': False}, **fields)


def test_the_check_takes_the_utbl_setting_from_every_caller():
    """A caller cannot leave the UTBL setting out and skip its refusal."""
    with pytest.raises(TypeError, match='param_utbl'):
        check_subgrid_lid(True, 1.0, None, 1, 1.0, 1, 'quasi_steady')


def _toml_config(tmp_path, *lid_lines):
    """Parse the shipped config file with ``lid_lines`` added to its boundary table."""
    from importlib.resources import files

    from aragog.parser import Parameters

    text = files('aragog').joinpath('cfg/abe_solid.toml').read_text()
    head = '[boundary_conditions]\n'
    assert text.count(head) == 1
    path = tmp_path / 'lid.toml'
    path.write_text(text.replace(head, head + ''.join(f'{v}\n' for v in lid_lines)))
    return Parameters.from_file(str(path))


def test_lid_keys_reach_the_config_from_a_toml_file(tmp_path):
    """Every lid key of a TOML file reaches the boundary config, typed as the file gives it."""
    bc = _toml_config(
        tmp_path,
        'subgrid_lid = true',
        'lid_delta_on = 2.0',
        'lid_delta_lo = 0.25',
        'lid_handover_cells = 2',
        'lid_ra_crit = 500.0',
    ).boundary_conditions
    assert bc.subgrid_lid is True
    assert (bc.lid_delta_on, bc.lid_delta_lo, bc.lid_handover_cells) == (2.0, 0.25, 2)
    assert bc.lid_ra_crit == pytest.approx(500.0, abs=0)
    assert _toml_config(tmp_path).boundary_conditions.subgrid_lid is False


@pytest.mark.parametrize(
    ('lines', 'word'),
    [
        (('subgrid_lid = 1',), 'subgrid_lid'),
        (('subgrid_lid = true', 'lid_delta_on = true'), 'lid_delta_on'),
        (('subgrid_lid = true', 'lid_delta_lo = 5.0'), 'lid_delta_lo'),
        (('subgrid_lid = true', 'lid_handover_cells = 2.0'), 'lid_handover_cells'),
    ],
)
def test_lid_keys_of_a_toml_file_are_checked(tmp_path, lines, word):
    """A wrong type or value in the file fails with the name of the key."""
    with pytest.raises(ValueError, match=word):
        _toml_config(tmp_path, *lines)


def test_lid_accepted_with_a_fixed_surface_temperature():
    """The lid runs under a fixed surface temperature (outer boundary 5)."""
    BoundaryConfig(**{**BASE, 'outer_boundary_condition': 5}, **GOOD)


def test_the_mush_base_and_held_surface_keys_reach_the_config_from_a_toml_file(tmp_path):
    """lid_mush_base, surface_temperature (the held lid surface), lid_surface_flux_cap and
    lid_surface_flux_slope of a TOML file reach the boundary config with outer boundary 4; a cap
    without a held surface and a slope without a cap fail naming the key."""
    from importlib.resources import files

    from aragog.parser import Parameters

    text = files('aragog').joinpath('cfg/abe_solid.toml').read_text()
    assert text.count('outer_boundary_condition = 1\n') == 1
    text = text.replace('outer_boundary_condition = 1\n', 'outer_boundary_condition = 4\n')

    def parse(*lines):
        path = tmp_path / 'held.toml'
        head = '[boundary_conditions]\n'
        path.write_text(text.replace(head, head + ''.join(f'{v}\n' for v in lines)))
        return Parameters.from_file(str(path)).boundary_conditions

    lid = ('subgrid_lid = true', 'lid_mush_base = true')
    bc = parse(*lid, 'surface_temperature = 800.0', 'lid_surface_flux_cap = 1000.0')
    assert bc.lid_mush_base is True
    assert (bc.surface_temperature, bc.lid_surface_flux_cap) == (800.0, 1000.0)
    with pytest.raises(ValueError, match='lid_surface_flux_cap'):
        parse(*lid, 'lid_surface_flux_cap = 1000.0')
    bc = parse(
        *lid,
        'surface_temperature = 800.0',
        'lid_surface_flux_cap = 1000.0',
        'lid_surface_flux_slope = 25.0',
    )
    assert bc.lid_surface_flux_slope == 25.0
    with pytest.raises(ValueError, match='lid_surface_flux_slope'):
        parse(*lid, 'surface_temperature = 800.0', 'lid_surface_flux_slope = 25.0')
