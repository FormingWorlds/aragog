#!/usr/bin/env bash
# Build the wheel, install it into a new venv that holds nothing else, then import aragog and
# aragog.jax (every solve imports it), parse a bundled config and run the CLI. Exits non-zero
# when a runtime dependency is missing.
# Run from the repository root; PYTHON names the interpreter (default python3).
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
import aragog.jax
from aragog.parser import Parameters
p = Parameters.from_file('$repo/src/aragog/cfg/abe_solid.cfg')
print('import aragog, aragog.jax and parse abe_solid.cfg:', p.mesh.number_of_nodes, 'nodes')
"
"$work/clean/bin/aragog" --help > /dev/null
echo 'clean install: ok'
