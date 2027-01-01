# Contributing

## Dev setup

```bash
git clone https://github.com/VirTrivedi/HonestSweep
cd HonestSweep
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Python 3.11+ is required. Optional extras: `optuna` (Optuna adapter tests), `ray` (real Ray
tests) and `docs` (building the documentation site).

## Before you open a pull request

- Open an issue first for anything larger than a small fix, so we can agree on scope.
- Branch from `main`, keep one change per pull request, and fill in the PR template.
- Add tests for behavior changes, including edge cases.
- Do not edit `CHANGELOG.md` for routine changes; put the line you would like in the PR
  description and the maintainer will batch it.
- Avoid adding dependencies. If a change needs one, raise it in the issue first.
- Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Lint and test

```bash
ruff check src tests examples
mypy   # lenient; some modules are temporarily excluded, see [tool.mypy] in pyproject.toml
python -m pytest -q -p no:cacheprovider
```

To see test coverage locally, run `python -m pytest -q --cov --cov-report=term-missing`.

The full suite takes a couple of minutes: it includes concurrency tests (several writer
processes on one ledger) and a kill-mid-sweep resume test, which is skipped on Windows.
On pull requests CI runs both commands on Linux for Python 3.11 to 3.14 and on macOS and Windows for 3.11 and 3.14. A weekly run covers every OS and Python.

Tests that need a real Ray install are marked `ray` and are skipped when Ray is missing.
To run them locally:

```bash
pip install -e ".[dev,ray]"
python -m pytest -q -p no:cacheprovider -m ray
```

CI runs the Ray tests in a separate job
(`tests/test_ray_backend.py` and `tests/test_ray_real.py`).

## Docs

If you touch `docs/` or `mkdocs.yml`, build the site with warnings as errors, as CI does:

```bash
pip install -e ".[docs]"
mkdocs build --strict
```

Optionally, install [pre-commit](https://pre-commit.com) yourself (it is not a project
dependency) and run `pre-commit install` to run the same `ruff check` before each commit.

## How the stats are tested

`honestsweep.stats` is checked in three ways:

- Known values and edge cases (constant, empty, NaN-containing and tiny series).
- Property tests with `hypothesis` (see `tests/strategies.py`), e.g. invariance to
  scaling and monotonicity of the deflated Sharpe in the number of trials.
- Simulation: a planted real signal should give low PBO and a significant DSR, while
  pure noise swept over many configs should fail deflation
  (`tests/test_stats_overfit.py`, `examples/null_demo.py`).

If you change a statistic, add a test of each kind where it makes sense.

## Releasing

Bump `version` in `pyproject.toml`, move the Unreleased notes in `CHANGELOG.md` under the new
version, and push a tag `vX.Y.Z`. The release workflow builds and publishes to PyPI via
trusted publishing (configure a `pypi` environment and a trusted publisher on PyPI first).

The full step-by-step procedure, including verification and recovery, is in [RELEASING.md](RELEASING.md).
