"""The install extras: ``cvode`` brings SUNDIALS CVODE, ``jax`` is its alias."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_cvode_extra_holds_the_cvode_package_and_jax_is_its_alias():
    data = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    extras = data['project']['optional-dependencies']
    assert [d.split('>')[0] for d in extras.get('cvode', [])] == ['scikits-odes-sundials']
    assert extras['jax'] == ['fwl-aragog[cvode]']
