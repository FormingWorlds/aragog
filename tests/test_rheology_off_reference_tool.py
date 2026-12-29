"""Refusals of tools/verification/generate_rheology_off_reference.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location(
    'generate_rheology_off_reference',
    Path(__file__).resolve().parents[1]
    / 'tools'
    / 'verification'
    / 'generate_rheology_off_reference.py',
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _git(tree: Path, *args: str) -> str:
    """Run git in ``tree`` with a fixed identity and return its stdout."""
    cmd = ['git', '-C', str(tree), '-c', 'user.name=t', '-c', 'user.email=t@t', *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def git_tree(tmp_path: Path) -> Path:
    """A git tree with one committed file."""
    tree = tmp_path / 'main_tree'
    tree.mkdir()
    _git(tree, 'init', '-q')
    (tree / 'a.py').write_text('x = 1\n')
    _git(tree, 'add', 'a.py')
    _git(tree, 'commit', '-q', '-m', 'init')
    return tree


def test_clean_tree_gives_head_sha(git_tree: Path) -> None:
    """A clean tree root resolves to its HEAD SHA."""
    assert (
        gen._resolve_commit_sha(git_tree, None) == _git(git_tree, 'rev-parse', 'HEAD').strip()
    )


@pytest.mark.parametrize('change', ['modified', 'untracked'])
def test_dirty_tree_is_refused(git_tree: Path, change: str) -> None:
    """A modified or untracked file in the main tree is refused."""
    if change == 'modified':
        (git_tree / 'a.py').write_text('x = 2\n')
    else:
        (git_tree / 'b.py').write_text('y = 1\n')
    with pytest.raises(ValueError, match='uncommitted changes'):
        gen._resolve_commit_sha(git_tree, None)


def test_dirty_tree_gives_rc1_and_no_file(
    git_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """main() returns 1 and writes nothing for a dirty main tree."""
    (git_tree / 'a.py').write_text('x = 2\n')
    out = tmp_path / 'ref.npz'
    argv = [
        'gen',
        '--main-tree',
        str(git_tree),
        '--eos-dir',
        str(tmp_path),
        '--output',
        str(out),
    ]
    monkeypatch.setattr(sys, 'argv', argv)
    try:
        rc = gen.main()
    except Exception as exc:
        pytest.fail(f'main() raised {exc!r} instead of returning 1')
    assert rc == 1
    assert not out.exists()


def test_aragog_imported_outside_main_tree_is_refused(
    git_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run stops before any array when aragog does not come from the main tree."""
    monkeypatch.setattr(sys, 'path', list(sys.path))
    # generate_reference sets this variable; setenv records the old state for teardown.
    monkeypatch.setenv('ARAGOG_TEST_EOS_DIR', os.environ.get('ARAGOG_TEST_EOS_DIR', ''))
    out = tmp_path / 'ref.npz'
    try:
        gen.generate_reference(git_tree, tmp_path, out, 'f' * 40)
    except Exception as exc:
        assert isinstance(exc, RuntimeError), f'expected RuntimeError, got {exc!r}'
        assert 'not inside the main tree' in str(exc)
    else:
        pytest.fail('generate_reference did not refuse an aragog outside the main tree')
    assert not out.exists()


def test_recorded_factory_passes_after_a_build() -> None:
    """A factory that builds the callbacks passes the option Z check."""
    factory = gen._RecordedFactory(lambda scales, core_bc_mode: ('rhs', 'jac'))
    assert factory('scales', 'quasi_steady') == ('rhs', 'jac')
    assert (factory.built, factory.failed) == (1, 0)
    try:
        factory.require_option_z()
    except RuntimeError as exc:
        pytest.fail(f'require_option_z raised {exc!r} after a build')


@pytest.mark.parametrize('outcomes', [(), ('fail',), ('build', 'fail')])
def test_recorded_factory_refuses_a_numpy_solve(outcomes: tuple[str, ...]) -> None:
    """No call, or any failed call (a 1-argument factory), fails the option Z check."""

    def build(scales, core_bc_mode):
        if next(steps) == 'fail':
            raise TypeError('build() takes 1 positional argument but 2 were given')
        return 'rhs', 'jac'

    steps = iter(outcomes)
    factory = gen._RecordedFactory(build)
    for step in outcomes:
        if step == 'fail':
            with pytest.raises(TypeError):
                factory('scales', 'quasi_steady')
        else:
            factory('scales', 'quasi_steady')
    assert (factory.built, factory.failed) == (outcomes.count('build'), outcomes.count('fail'))
    with pytest.raises(RuntimeError, match='did not run on the JAX RHS'):
        factory.require_option_z()


def test_the_reference_meshes_are_uniform_with_or_without_the_cell_fields():
    """The tool builds the uniform mesh that the reference test checks: both end cells 0 where
    the tree has the cell fields, and only the node count on a tree without them."""
    import importlib.resources
    from dataclasses import dataclass

    from aragog.parser import Parameters

    cfg = importlib.resources.files('aragog').joinpath('cfg/abe_solid.toml')
    with importlib.resources.as_file(cfg) as path:
        mesh = gen._uniform_mesh(Parameters.from_file(path).mesh, number_of_nodes=20)
    assert (mesh.number_of_nodes, mesh.cmb_cell_thickness, mesh.surface_cell_thickness) == (
        20,
        0.0,
        0.0,
    )

    @dataclass
    class OldMesh:
        number_of_nodes: int = 100

    assert gen._uniform_mesh(OldMesh(), number_of_nodes=20) == OldMesh(number_of_nodes=20)


STORED = {
    k: np.zeros(1) for k in ('source_commit', 'rhs/a/np', 'rhs/a/jax', 'rhs/b/np', 'solve')
}
NEW = {k: np.ones(1) for k in ('source_commit', 'rhs/a/np', 'rhs/a/jax', 'rhs/b/np')}


def test_an_update_replaces_the_named_right_hand_sides_and_records_its_commit() -> None:
    """The arrays of the prefix come from the new tree, all others stay, and the file names the
    commit and the keys. A later update of the same arrays is accepted."""
    kept = gen._keep_other_arrays(NEW, STORED, 'c1', ['rhs/a'])
    assert {k for k in STORED if kept[k] == 1.0} == {'rhs/a/np', 'rhs/a/jax'}
    assert kept['updated_commit'] == 'c1' and set(kept['updated_arrays']) == {
        'rhs/a/np',
        'rhs/a/jax',
    }
    assert gen._keep_other_arrays(NEW, kept, 'c2', ['rhs/'])['updated_commit'] == 'c2'


@pytest.mark.parametrize(
    ('prefixes', 'message'),
    [
        (['rhs/a', 'rhs/typo'], r"starts with \['rhs/typo'\]"),
        (['solve'], r"starts with \['solve'\]"),
        (['source_commit'], r"starts with \['source_commit'\]"),
        (['rhs/b'], r"arrays of the last one: \['rhs/a/jax', 'rhs/a/np'\]"),
    ],
)
def test_an_update_that_loses_the_source_of_an_array_is_refused(prefixes, message) -> None:
    """A prefix without a right-hand side and an update that leaves out the arrays of an earlier
    update are refused."""
    stored = gen._keep_other_arrays(NEW, STORED, 'c1', ['rhs/a'])
    with pytest.raises(RuntimeError, match=message):
        gen._keep_other_arrays(NEW, stored, 'c2', prefixes)
