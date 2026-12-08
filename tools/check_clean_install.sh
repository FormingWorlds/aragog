#!/usr/bin/env bash
# Install the wheel alone in a new venv, import every aragog module (module-level imports),
# parse a bundled config, list the configs and check the cvode extra and the --versions block;
# exits non-zero on a missing file or dependency. Run from the repo root; PYTHON names the interpreter.
set -euo pipefail
py=${PYTHON:-python3}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$py" -m venv "$work/build"
"$work/build/bin/pip" install -q build
"$work/build/bin/python" -m build -q --wheel --outdir "$work/dist" "$PWD"
"$py" -m venv "$work/clean"
"$work/clean/bin/pip" install -q "$work"/dist/*.whl
cd "$work"
"$work/clean/bin/python" -c "
import importlib, importlib.metadata, importlib.resources, pkgutil
import aragog
names = [m.name for m in pkgutil.walk_packages(aragog.__path__, 'aragog.')]
for name in names:
    importlib.import_module(name)
from aragog.parser import Parameters
cfg = importlib.resources.files('aragog') / 'cfg' / 'abe_solid.cfg'
p = Parameters.from_file(str(cfg))
print(len(names), 'modules imported; parsed', cfg, ':', p.mesh.number_of_nodes, 'nodes')
reqs = [r.replace(' ', '') for r in importlib.metadata.requires('fwl-aragog')]
assert any(r.startswith('scikits-odes-sundials') and r.endswith('extra==\"cvode\"') for r in reqs), reqs
assert any(r.startswith('fwl-aragog[cvode]') and r.endswith('extra==\"jax\"') for r in reqs), reqs
"
configs=$("$work/clean/bin/aragog" list-configs)
grep -q 'abe_solid\.cfg' <<< "$configs"
versions=$("$work/clean/bin/aragog" --versions)
grep -q 'scikits-odes-sundials: not installed' <<< "$versions"
grep -q 'CVODE usable: no' <<< "$versions"
[ "$(grep -c 'not installed' <<< "$versions")" = 1 ]
echo 'clean install: ok'
