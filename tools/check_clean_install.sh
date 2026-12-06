#!/usr/bin/env bash
# Install the wheel alone in a new venv, import every aragog module, parse a config from the
# installed package and list the bundled configs; exits non-zero on a missing file or runtime
# dependency. Run from the repository root; PYTHON names the interpreter.
set -euo pipefail
py=${PYTHON:-python3}
repo=$(pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$py" -m venv "$work/build"
"$work/build/bin/pip" install -q build
"$work/build/bin/python" -m build -q --wheel --outdir "$work/dist" "$repo"
"$py" -m venv "$work/clean"
"$work/clean/bin/pip" install -q "$work"/dist/*.whl
cd "$work"
"$work/clean/bin/python" -c "
import importlib, importlib.resources, pkgutil
import aragog
names = [m.name for m in pkgutil.walk_packages(aragog.__path__, 'aragog.')]
for name in names:
    importlib.import_module(name)
from aragog.parser import Parameters
cfg = importlib.resources.files('aragog') / 'cfg' / 'abe_solid.cfg'
p = Parameters.from_file(str(cfg))
print(len(names), 'modules imported; parsed', cfg, ':', p.mesh.number_of_nodes, 'nodes')
"
configs=$("$work/clean/bin/aragog" list-configs)
grep -q 'abe_solid\.cfg' <<< "$configs"
echo 'clean install: ok'
