# Testing suite

[![codecov](https://img.shields.io/codecov/c/github/FormingWorlds/aragog?label=coverage&logo=codecov)](https://app.codecov.io/gh/FormingWorlds/aragog)
[![Unit Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/ci_tests.yml?branch=main&label=Unit%20Tests)](https://github.com/FormingWorlds/aragog/actions/workflows/ci_tests.yml)
[![Integration Tests](https://img.shields.io/github/actions/workflow/status/FormingWorlds/aragog/nightly.yml?branch=main&label=Integration%20Tests)](https://github.com/FormingWorlds/aragog/actions/workflows/nightly.yml)
[![tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/FormingWorlds/aragog/badges/tests-total.json)](https://proteus-framework.org/testing)

## What testing means here

Tests verify that the code does what was written. Physical correctness is judged by data, by comparison against analytic solutions, against benchmark codes (SPIDER, PALEOS), and against published references; the test suite is a regression net that locks the implementation in place once a behaviour has been validated. A passing suite confirms that no recent change has perturbed locked behaviour, not that the behaviour itself is physically correct.

## Markers

The internal pytest marker scheme has four tiers, registered under `[tool.pytest.ini_options].markers` in `pyproject.toml` with `--strict-markers` enforced:

- `unit`: Mocked or analytic-only physics; under 100 ms each, no real solver call. EOS lookups, mesh helpers, phase-evaluator branches, parser validation, JAX-vs-numpy parity on point inputs, energy-equation invariants.
- `smoke`: Full `EntropySolver.solve()` at relaxed tolerance against representative configurations (closed mantle, gravitational separation, JAX RHS via CVODE).
- `integration`: Real-physics integration against published references (PALEOS, SPIDER bit-parity); nightly picks up tests under this marker automatically once present.
- `slow`: Anything taking more than one minute wall: multi-Myr coupled-style runs and convergence studies; manual only.

## Running tests by marker

```console
pytest -m unit
pytest -m smoke
pytest -m integration
pytest -m slow
pytest -m "not skip"  # full suite
```

`pytest --collect-only -m <marker>` reports the live count without running anything.

## Public versus internal categories

Public-facing badges (README, website) collapse `smoke + integration + slow` into a single "Integration Tests" category, because a four-way taxonomy is confusing to non-developer readers. The four-marker internal scheme remains for CI infrastructure granularity and is what every `pytest` invocation, workflow, and CI tier sees directly.

## Badge system

The `Refresh test count badges` workflow regenerates `tests-{total,unit,integration}.json` on every push to main and publishes them to the root of the dedicated `badges` branch, from which shields.io fetches them live. The badge JSON lives only on that branch, not on main.

## Canonical specification

The full PROTEUS Ecosystem Testing Standard is documented at <https://proteus-framework.org/PROTEUS/Explanations/ecosystem_testing_standard/>.

## Prerequisites

Install the test extras:

```console
pip install -e ".[test]"
```

The CVODE tests additionally need the `cvode` extra (`pip install -e ".[cvode]"`, which installs `scikits-odes-sundials`); without it the tests that need CVODE itself are skipped, not failed, and the other solves run on the scipy Radau fallback. SPIDER-format EOS tables are also required for a subset of tests; if `FWL_DATA` is unset or the expected files are missing, those tests skip cleanly. For guidance on *writing* new tests see [How to build tests](../How-to/build_tests.md).

## Other run patterns

### Single test

```console
pytest tests/test_entropy_pytest.py::TestEnergyBalanceCoreBC::test_energy_balance_rhs_bit_parity_prescribed_inputs
```

### Parallel runs

`pyproject.toml` sets `addopts = "--strict-markers"` and no xdist option, so `pytest` runs serial unless `-n auto` (or another xdist option) is supplied explicitly; the CI commands pass `-o "addopts="`. CI invokes `pytest -m "unit and not slow" -n auto` (`ci_tests.yml`) and, in the nightly (`nightly.yml`), `pytest -m "unit or smoke or integration or slow" -n 3` in 2 halves on every test except those of the 3 single-process jobs (the core verification page test, the 3 longest core module solves, `tests/test_surface_lid_v2_grid.py`), of the JAX lid job (the files of `LID_JAX`, 2 workers) and of the 2 alloy ledger jobs (the 2 files of `CORE_ALLOY`, split by test between `core-alloy-ledger` and `core-alloy-slow`, 3 workers each): `main-2` runs the files of `MAIN_2` and `main-1` every other file; reproduce a parallel run locally with `-n`:

```console
pytest -m unit -n auto                       # parallel unit run
pytest -m "unit or smoke" -n auto -ra -v     # parallel + summary + verbose
```

Drop `-n auto` for serial execution when debugging a flaky test or attaching a debugger.

### Sandbox-friendly invocation

Some environments forbid `signal`-based timeouts. Use a thread-based timeout instead:

```console
pytest -p no:faulthandler --timeout=60 --timeout-method=thread tests/
```

## CI tiers

| Trigger | Markers | Budget | Coverage |
|---|---|---|---|
| Push / PR (`ci_tests.yml`) | `unit and not slow` | < 5 min | No; test results uploaded to Codecov |
| Nightly cron + push to main (`nightly.yml`, 02:30 UTC) | `unit or smoke or integration or slow`, in 8 parallel jobs: the core verification page test in one process, the 3 longest core module solves in one process, the lid grid tests of `test_surface_lid_v2_grid.py` in one process, the JAX lid tests of `LID_JAX` with 2 workers, the alloy ledger tests in 2 jobs with 3 workers each (`core-alloy-ledger`: the node tests of `test_core_alloy_ledger.py`; `core-alloy-slow`: `test_core_alloy_ledger_slow.py` and the onset tests of `CORE_ALLOY_ONSET`), every other test under xdist in 2 halves (`main-1`, `main-2`) | 150 min timeout per job. Job times in recent runs: at most 66 min in each of the 4 smaller jobs; 53.5 min for `core-alloy-ledger` on an AMD EPYC 7763 in [run 50027223231](https://github.com/FormingWorlds/aragog/actions/runs/50027223231); 59.1 min for `core-alloy-slow` on an AMD EPYC 7763 in [run 50005112163](https://github.com/FormingWorlds/aragog/actions/runs/50005112163); 148 min for the undivided main part; 74.6 min for `main-1` on an AMD EPYC 7763 in [run 49544394172](https://github.com/FormingWorlds/aragog/actions/runs/49544394172); 39.7 min for `main-2` on an Intel Xeon 6975P in the same run | Yes; a ninth job combines the data of all eight, writes the XML, applies the 90 % floor and uploads to Codecov under flag `nightly` |
| Manual `workflow_dispatch` | as above | as above | Yes |

Push CI runs the unit tier only because each smoke test executes a full `EntropySolver` call (5 to 15 min on a 2-vCPU runner under coverage instrumentation). The nightly tier carries the canonical 90% coverage floor; the per-push upload is a fast-feedback companion view of the unit subset.

## Fixtures

Shared fixtures live in `tests/conftest.py`. The most load-bearing one is `shared_eos`:

### `shared_eos` (session)

A session-scoped EOS loader that opens the SPIDER-format pressure-entropy tables once per test session and hands the `EntropyEOS` instance to every test that needs it. Without this fixture, the integration tests would each rebuild the lookup tables (~ 12 to 15 s per test); with it, the cost amortises to a single load (~ 3.5 s) across the whole nightly run.

If `FWL_DATA` is unset or the expected files are missing, `shared_eos` skips the dependent tests rather than failing.

## Parallelization

Tests are written to be order-independent and run cleanly under `pytest-xdist`. Pass `-n auto` to use all available cores; push CI does this on the unit tier, and the nightly uses `-n 3` on its 4-vCPU runner. If you observe flakiness only under xdist, that is a bug in the test (not in xdist). The one exception is `tests/test_core_verification_page.py`: its stable-layer item crashes an xdist worker and its values depend on the tests run before it in the same process, so the nightly runs that file alone in one process (`-p no:xdist`), and the test holds those values to bands measured over recorded runs. The nightly also runs the 3 longest core module solves and `tests/test_surface_lid_v2_grid.py` in one process each, for wall time, not for correctness, and the JAX lid tests of `LID_JAX` in their own job with 2 workers, because those workers hold the most compiled JAX programs of the suite. The alloy ledger tests of `CORE_ALLOY` run in 2 jobs with 3 workers each, for wall time: `core-alloy-ledger` runs the 6 node tests and the 2 tests without a solve of `test_core_alloy_ledger.py`, and `core-alloy-slow` runs the 2 tests of `test_core_alloy_ledger_slow.py` and the 2 onset tests of `CORE_ALLOY_ONSET`. Each node, onset and slow test runs 2 solver calls. Under coverage on an AMD EPYC 7763, a node test took 25.5 to 27.7 minutes in [run 50027223231](https://github.com/FormingWorlds/aragog/actions/runs/50027223231), and the 2 onset tests 17.1 and 25.5 minutes and the 2 tests of the slow file 41.9 and 42.2 minutes in [run 50005112163](https://github.com/FormingWorlds/aragog/actions/runs/50005112163).

`main-2` runs the files listed in `MAIN_2` in `.github/workflows/nightly.yml` and `main-1` every other file of the main selection, so a new test file runs in `main-1`.
To rebalance the 2 halves, run the main selection once in bash with the per-test times and sum them per file, with `CORE_SOLVES`, `LID_JAX` and `CORE_ALLOY` set to their values in `nightly.yml`:

```console
pytest tests -m "unit or smoke or integration or slow" -n 3 -o "addopts=" \
  --ignore=tests/test_core_verification_page.py --ignore=tests/test_surface_lid_v2_grid.py \
  $(printf -- '--deselect=%s ' $CORE_SOLVES) $(printf -- '--ignore=%s ' $LID_JAX $CORE_ALLOY) \
  --durations=0 --durations-min=0 \
  | awk '$2 ~ /^(setup|call|teardown)$/ {sub(/::.*/, "", $3); t[$3] += $1} END {for (f in t) printf "%8.1f %s\n", t[f], f}' \
  | sort -rn
```

Then move files into or out of `MAIN_2` until the files of `MAIN_2` hold about half of the summed time.

## Coverage

```console
pytest --cov=aragog --cov-report=html -m "unit or smoke"
```

Open `htmlcov/index.html` to inspect line-by-line coverage. Push CI measures no coverage. The nightly measures it in all 8 test jobs; a ninth job combines their data, writes `coverage.xml` and uploads it to Codecov under flag `nightly`. The project floor is 90%, enforced via `[tool.coverage.report].fail_under` in `pyproject.toml` on the combined data.

## Linting

Before committing, format and check all files:

```console
ruff check --fix src/ tests/ tools/
ruff format src/ tests/ tools/
```

The local ruff (often 0.12.x) and the CI ruff (0.15.x) sometimes disagree on
formatting drift; CI is canonical. Run BOTH `ruff check` and `ruff format`
before pushing — `format` does NOT catch lint rules like `E402` misplaced
imports.
