# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-29

### Renamed
- The project was developed under the working name `sweeplab` and is now `honestsweep` (package,
  CLI command, `HONESTSWEEP_HOME`, `.honestsweep/` data folder). The ledger column
  `sweeplab_version` is now `honestsweep_version`; ledgers that still have the old column are
  migrated in place when opened.

### Fixed
- `Study.run` now closes the backend generator on any exit, so a `KeyboardInterrupt` (or other error)
  while recording results cancels in-flight Ray trials immediately instead of when the traceback is freed.

### Added
- Real-Ray test suite (`tests/test_ray_real.py`) and a separate non-matrix Ray CI job.
- MVP: `Study` with a permanent SQLite ledger of every trial (failed ones included) and
  Parquet storage of per-trial returns.
- Code and data hashing, so unchanged trials are cached and interrupted sweeps resume.
- Local parallel backend.
- `sweeplab.stats`: Sharpe, PSR, DSR, MinTRL, CSCV/PBO and effective-N estimation.
- `res.honest()` verdict that deflates the winner by the number of trials tried.
- Self-contained HTML report (`res.report(...)`).
- CLI: `sweeplab ls`, `sweeplab show`, `sweeplab report`.
- Documentation site (mkdocs-material; `pip install sweeplab[docs]`, `mkdocs serve`), a CI
  job that builds it with `--strict`, and the executed notebook
  `examples/flagship_null_momentum.ipynb`.
- `examples/null_demo.py`: momentum on a random walk failing deflation.
- CI (ruff + pytest on Linux/macOS/Windows, Python 3.11-3.13), tag-triggered PyPI release
  workflow, PEP 561 `py.typed` marker.
