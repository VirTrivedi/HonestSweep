# Contributing

## Dev setup

```bash
git clone https://github.com/VirTrivedi/honestsweep
cd honestsweep
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Python 3.11+ is required.

## Lint and test

```bash
ruff check src tests examples
python -m pytest -q -p no:cacheprovider
```

The full suite takes a couple of minutes: it includes concurrency tests (several writer
processes on one ledger) and a kill-mid-sweep resume test, which is skipped on Windows.
CI runs both commands on Linux, macOS and Windows for Python 3.11, 3.12 and 3.13.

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
