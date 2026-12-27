"""The Python blocks of docs/Tutorials/cell_mass.md run and print the output the page shows."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60)]

PAGE = Path(__file__).resolve().parents[1] / 'docs' / 'Tutorials' / 'cell_mass.md'


def test_cell_mass_tutorial_blocks_run_and_match_page(capsys, tmp_path, monkeypatch):
    """Every Python block of the page runs in order, in an empty folder, and prints exactly the
    output block that follows it."""
    text = PAGE.read_text(encoding='utf-8')
    pairs = re.findall(r'```python\n(.*?)```\s*```text\n(.*?)```', text, flags=re.DOTALL)
    assert len(pairs) == 5 == text.count('```python')
    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {'__name__': '__main__'}
    for code, shown in pairs:
        exec(compile(code, str(PAGE), 'exec'), ns)  # noqa: S102
        assert capsys.readouterr().out == shown
