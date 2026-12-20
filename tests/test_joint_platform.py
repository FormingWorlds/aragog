"""Check the platform limits at the saved times of the coupled cases."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from tools import check_joint_platform as check

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]


def _write(folder, rows):
    """Write the measured fields in the order of the reference columns."""
    with (folder / 'runtime_helpfile.csv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('Time', *check.STATE, *check.ENERGY))
        writer.writerows(rows)


@pytest.mark.parametrize('case', ['mqcore', 'three'])
@pytest.mark.parametrize('field', [*check.STATE, *check.ENERGY])
def test_peak_in_an_intermediate_row_decides_the_result(case, field, tmp_path, capsys):
    """An error above the limit fails even if the last state equals the reference."""
    reference = np.loadtxt(check.REFERENCE[case].splitlines())
    rows = np.pad(reference, ((2, 0), (0, 3)), mode='edge')
    rows[:, -3:] = 0.0
    i = (*check.STATE, *check.ENERGY).index(field)
    limit = check.LIMITS[case][i]
    rows[-2, i + 1] -= limit / 2
    _write(tmp_path, rows)
    check.compare(case, tmp_path)
    output = capsys.readouterr().out
    assert f'{case} {field} at {rows[-2, 0]} yr' in output
    assert f'limit={limit} margin=' in output
    rows[-2, i + 1] -= limit
    _write(tmp_path, rows)
    with pytest.raises(AssertionError, match=field):
        check.compare(case, tmp_path)


@pytest.mark.parametrize('fault', ['nan', 'missing', 'time'])
def test_incomplete_or_nonfinite_output_fails(tmp_path, fault):
    """A missing row, a shifted time or a nonfinite energy cannot pass."""
    reference = np.loadtxt(check.REFERENCE['three'].splitlines())
    rows = np.pad(reference, ((2, 0), (0, 3)), mode='edge')
    rows[:, -3:] = 0.0
    assert rows[-2, 0] < rows[-1, 0]
    if fault == 'missing':
        rows = rows[:-1]
    elif fault == 'time':
        rows[-2, 0] = rows[-1, 0]
    else:
        rows[-2, -1] = np.nan
    _write(tmp_path, rows)
    with pytest.raises(AssertionError):
        check.compare('three', tmp_path)
