"""The Python blocks of docs/Tutorials/surface_temperature.md run and print the output the page
shows."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / 'docs' / 'Tutorials' / 'surface_temperature.md'

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(120)]


def test_surface_temperature_tutorial_blocks_run_and_match_page(tmp_path, monkeypatch, capsys):
    """Every Python block runs in order, every line of the output block is printed exactly, and
    the surface over the colder cell has the temperature of its cell."""
    text = PAGE.read_text(encoding='utf-8')
    code = re.findall(r'```python\n(.*?)```', text, flags=re.DOTALL)
    shown = re.findall(r'```text\n(.*?)```', text, flags=re.DOTALL)
    assert len(code) == 5 and len(shown) == 1
    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {'__name__': '__main__'}
    for block in code:
        exec(compile(block, str(PAGE), 'exec'), ns)  # noqa: S102
    printed = capsys.readouterr().out.splitlines()
    for line in shown[0].strip().splitlines():
        assert line in printed, line
    kelvin = {k: float(v.split()[0]) for k, v in (r.split(': ') for r in shown[0].splitlines())}
    assert kelvin['Aragog surface'] == kelvin['top cell'] < kelvin['line to the surface'] - 2.0
