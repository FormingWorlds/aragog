"""The solver wheel is a core dependency."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def test_cvode_is_installed_without_extras():
    """Both extras remain valid when the core package installs the wheel."""
    data = tomllib.loads((Path(__file__).resolve().parents[1] / 'pyproject.toml').read_text())
    extras = data['project']['optional-dependencies']
    deps = [Requirement(d) for d in data['project']['dependencies']]
    assert Requirement('sundials4py==7.9.0') in deps
    assert extras['cvode'] == []
    assert extras['jax'] == ['fwl-aragog[cvode]']
