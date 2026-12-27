"""Every test id that a docs page cites names a test function that exists in the cited file."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

ROOT = Path(__file__).resolve().parents[1]
_ID = re.compile(r'(tests/[\w/]+\.py)::(\w+)')


def _cited_ids():
    return sorted(
        {m.groups() for p in (ROOT / 'docs').rglob('*.md') for m in _ID.finditer(p.read_text())}
    )


def test_docs_cite_test_ids():
    """The docs cite test ids, so the check below is not vacuous."""
    assert len(_cited_ids()) > 50


def test_every_cited_test_id_resolves():
    """Each ``file::name`` on a docs page names a file under ``tests/`` that defines ``name``."""
    missing = []
    for rel, name in _cited_ids():
        path = ROOT / rel
        tree = ast.parse(path.read_text()) if path.is_file() else ast.Module(body=[])
        defined = {
            n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        }
        if name not in defined:
            missing.append(f'{rel}::{name}')
    assert not missing, f'docs cite test ids that do not resolve: {missing}'
