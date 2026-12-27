"""The Python blocks of docs/Tutorials/melt_viscosity.md run and print the output the page shows."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / 'docs' / 'Tutorials' / 'melt_viscosity.md'

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]


@pytest.mark.physics_invariant
def test_melt_viscosity_tutorial_blocks_run_and_match_page(
    tmp_path, monkeypatch, capsys, validation_plot
):
    """Every block of the page runs in order and prints the output that the page shows. The 2
    columns are those that the text describes: crystals in 17 cells with 100 Pa s, a mush in the
    lowest 8 with the law, and a top that is 300 K hotter with the law."""
    text = PAGE.read_text(encoding='utf-8')
    code = re.findall(r'```python\n(.*?)```', text, flags=re.DOTALL)
    shown = re.findall(r'```text\n(.*?)```', text, flags=re.DOTALL)
    assert len(code) == 5 and len(shown) == 4
    (tmp_path / 'tests').symlink_to(ROOT / 'tests')
    monkeypatch.chdir(tmp_path)
    ns: dict[str, object] = {'__name__': '__main__'}
    for block in code:
        exec(compile(block, str(PAGE), 'exec'), ns)  # noqa: S102
    printed = capsys.readouterr().out
    for block in shown:
        assert block.strip() in printed, block

    constant, law = ns['runs']['constant'], ns['runs']['mgsio3']
    assert np.count_nonzero(constant.phi_stag < 0.999) == 17
    assert np.all((law.phi_stag[:7] > 0.52) & (law.phi_stag[:7] < 0.56))
    assert law.phi_stag[7] < 0.8 and np.all(law.phi_stag[8:] > 0.998)
    assert law.T_magma - constant.T_magma == pytest.approx(301.5, abs=5.0)
    clear = law.phi_stag > 0.999
    assert np.all(constant.visc_stag[clear] > 5.0e3 * law.visc_stag[clear])

    def figure():
        """Melt fraction and viscosity of the 2 columns against pressure."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9.0, 5.2), sharey=True, layout='constrained')
        for out, marker, label in ((constant, 's', '100 Pa s'), (law, 'o', 'law')):
            for ax, x in zip(axes, (100.0 * out.phi_stag, out.visc_stag)):
                ax.plot(x, out.P_stag / 1e9, f'{marker}-', mfc='none', label=label)
        axes[0].set(xlabel='Melt fraction [%]', ylabel='Pressure [GPa]', ylim=(145.0, 0.0))
        axes[1].set(xlabel='Viscosity [Pa s]', xscale='log')
        axes[1].minorticks_off()  # the file stays below its size limit
        fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=2)
        return fig

    validation_plot(figure, 'melt_viscosity_column')
