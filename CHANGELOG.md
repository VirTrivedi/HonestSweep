# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [0.2.1] - 2026-12-31

0.2.0 contains the bug in the first item below; upgrading is recommended.

### Fixed
- A constant or near-constant return series (for example a flat P&L) was recorded as an `ok` trial with a very large Sharpe (about 1e15) because of float round-off in its standard deviation. That trial became the best trial and corrupted the sweep's deflated-Sharpe variance. Such trials are now recorded as failed ("zero or undefined volatility"), as documented, and still count toward N. (#80)
- `honestsweep show` no longer crashes when the ledger stores a fractional `periods_per_year`. (#80)
- About 50 tests ran against the source checkout instead of the installed package (`PYTHONPATH=src`), so the release workflow's "tests against the built wheel" check was weaker than documented in 0.2.0. It now tests the wheel. (#80)

## [0.2.0] - 2026-12-31

### Added
- `Study.results()` and `Study.honest()` to get the honest statistics from the cache without re-running; `Study.trials()` is now documented. (#17)
- `honestsweep export` (CSV/JSON dump of the full ledger) and `honestsweep show --json`; the CLI reports unknown or invalid study names cleanly. (#18)
- `Study.add_external_trials(n, reason)` to count trials run elsewhere toward N (shown in `honest()`, the report and `honestsweep show`), and `Study.annotate()` for notes/tags on trials. Stored in new append-only ledger tables; old ledgers migrate automatically. (#20)
- Report: "Effective N vs N" and "MinTRL vs observed sample length" panels; the MinTRL row handles inf/NaN. (#21)
- `honestsweep.stats.effective_n.onc_clusters`, a reference port of the López de Prado & Lewis ONC clustering (not used by `honest()`). (#23)
- Optuna adapter: `sampler=` supports `n_jobs=N` (parallel batch ask-and-tell, default sequential) and per-trial `timeout=`. `backend="ray"` with `sampler=` remains unsupported, with a clearer error. (#29)
- `Study.run(progress=None)` and the `HONESTSWEEP_PROGRESS=0/1` environment variable (see Behaviour changes). (#30)
- `report()` / `honestsweep report` write a failures-only page when every trial failed (CLI exits 0 with a stderr warning) instead of raising; `honest()` still raises. (#33)
- Flagship notebook: real-data section (USD/EUR, FRED DEXUSEU) with a bundled CSV. (#34)
- Examples: runnable Optuna and Ray demos (#25); mean-reversion and breakout scripts (#46).
- Documentation: "What counts as a trial" (#38), "Interpreting the verdict" (#41), recipes for pandas / vectorbt / backtesting.py (#45), a tutorial from install to a deflated verdict (#47), contributor architecture guide (#50), ledger format page (#51), troubleshooting page with real error messages (#52); API reference kept in sync with public exports by a test (#31).
- Community files: CODE_OF_CONDUCT, SECURITY policy, issue and PR templates; refreshed CONTRIBUTING. (#12)
- `honest()` reports `best_autocorr_lag1`, `best_autocorr_vif` and `autocorr_warning`; a caution appears in `flags`, the report and `honestsweep show` when the best trial's returns are autocorrelated (20-lag VIF > 2). No statistic or verdict changes. (#65)
- `honest()` warns, flags, and reports `n_data_windows` / `n_trials_multi_window` when the same trials ran on more than one data window; N is unchanged. (#70)
- A one-time warning (also in `honest().flags`, the report and `honestsweep show`) when a study is reopened under a different Python minor or pandas major than the one that created it. Environment versions are now recorded in the ledger `meta` table for new studies. (#71)
- `honestsweep --version`. (#68)
- New public `LedgerError` (see Behaviour changes); read-only ledgers can be opened for reading. (#67)

### Changed
- Declared minimum versions for all runtime dependencies and the optuna/ray extras: pandas>=1.5.0, numpy>=1.23.2, scipy>=1.9.2, scikit-learn>=1.1.3, pyarrow>=14.0.1, tqdm>=4.60.0, plotly>=5.15.0, cloudpickle>=2.1.0; optuna>=2.5.0, ray>=2.6.0. (#44, #42)
- Effective-N documentation now describes the clustering as an ONC-style approximation and lists the differences from the paper. (#23)
- `honestsweep.stats` invalid-input policy: invalid parameters raise `ValueError`, bad data gives NaN (details under Behaviour changes). Constant-series detection is unified at 1e-7 relative std. (#64)
- The effective-N deflated Sharpe is labelled a diagnostic that can pass pure noise (report, docs, and a new `honest()` flag when it passes while raw N does not). The verdict still uses raw N; no numbers change. (#69)
- Removed the unused `jinja2` runtime dependency. Coverage gate set to 90%. Documented the Optuna call shape and three hashing portability limits. (#63)

### Fixed
- A missing `if __name__ == "__main__":` guard (or a crashed worker) now raises a clear `RuntimeError` instead of a raw `BrokenProcessPool`. (#14)
- No more loky `sysctl` UserWarning/traceback noise from effective-N clustering when `sysctl` is not on PATH. (#19)
- Periods-per-year inference no longer triggers pandas' `infer_freq` Pandas4Warning and works whether pandas returns a string or an offset. (#26)
- `sharpe` / `moments` / `cscv` no longer return garbage (Sharpe ~1e15, precision-loss warnings, PBO=1 at tiny scales) for constant or very small-scale return series. (#37)
- Grid params whose repr contains a memory address now raise a clear `ValueError` instead of silently creating phantom trials. Sets and frozensets that contain strings or bytes are now hashed in sorted order, because their iteration order differs per process (`PYTHONHASHSEED`). Effect on existing ledgers: a config whose params hold a set of strings gets a different `cache_key` than before (except by chance when the old run happened to iterate in sorted order), so it is re-run once and counts as a new trial; the old rows stay in the ledger. Before this change such a config already produced a different key in most new processes. Sets of numbers and all other params hash exactly as before. (#40)
- `force=True` on an already-successful configuration replaces the stored result (latest ok row wins); N does not grow, older rows stay as history. (#66)
- Opening a ledger that lost its trial history now raises `LedgerError`; unusable returns files are re-run instead of treated as cache hits; rows with an unsafe `cache_key` are skipped with a warning instead of aborting results. (#67)
- Report parameter-heatmap axis titles and tick labels HTML-escape param names/values (audit finding F1). (#72)
- README quickstart runs verbatim (tested); `honestsweep ... | head` no longer prints `BrokenPipeError`; `ls`, `show` and `report` have help text and `ls` hints when there are no studies. (#77)
- Timeout mode: a worker that dies mid-trial records its exit code and a hint to run with `n_jobs=1` and no timeout. (#73)
- Ledger writes are safe under concurrent sweeps of one study: returns Parquet files are written atomically (temp file, fsync, rename) so a reader never sees a half-written file; two processes running the same grid record one `ok` row per `cache_key`; `run_id` is reserved under a SQLite write lock so concurrent sweeps no longer share one. (#76)
- `force=True` still appends a new `ok` row and overwrites the Parquet when the config is already `ok`: it bypasses the one-`ok`-row-per-`cache_key` guard added by #76 (`Ledger.add(..., replace=True)`); N is unchanged. (integration of #66 and #76)

### Security
- Ledger `cache_key` is validated before use as a Parquet filename (a shared or merged ledger could previously make `Results` read an arbitrary Parquet file via `../`). `Study.open` (used by the CLI) rejects non-plain study names. Audit report: `docs/security-audit.md`. (#35)
- `pyarrow>=14.0.1` is now the declared floor (CVE-2023-47248). (#44)
- Report param-name/value escaping in plotly figure text (F1, low severity: markup/link injection, not script execution). (#72)

### Behaviour changes users must know
- **`periods_per_year=0` is now rejected.** `Study.run`, `Results(...)` and the ledger meta value must be a finite number > 0; `0`, negatives, nan, inf, bool and str raise `ValueError` before any trial runs. `0` used to mean "not given". A corrupt meta value makes `honestsweep report`/`show` exit 1 with a message instead of a traceback. (#64)
- **NaN/inf `var_sharpe` now gives NaN** from `expected_max_sharpe` / `dsr` (was 0.0, i.e. silently no deflation). Negative `var_sharpe` raises. `n_trials == 1` and `var_sharpe == 0` still give 0.0. (#64)
- **`n_trials < 1` raises `ValueError`** (also None, NaN, inf, bool) in `expected_max_sharpe` / `dsr` (was 0.0 or NaN). Other new `ValueError`s: `mintrl` with `alpha` outside (0, 1); non-int/odd `S` or `max_combinations < 1` in `cscv`; 2-D input to `sharpe`/`moments`/`running_curve`; wrong `labels` length in `cluster_representatives`. (#64)
- **inf in input gives NaN**: `sharpe` -> NaN and `moments` -> `(nan, nan)` (was 0.0 / noisy NaN); `cscv` gives `pbo = nan`. In `running_curve`, NaN/inf Sharpes count as failed trials. (#64)
- **Progress bar is quiet on non-TTY by default.** `Study.run(progress=None)` shows the bar only when stderr is a TTY (or Jupyter). Scripts in CI/cron with redirected stderr no longer show it unless `progress=True` or `HONESTSWEEP_PROGRESS=1`. The bar now writes to stderr. (#30)
- **`Study.run` `n_jobs` default changed from `-1` to `None`.** `None` means -1 (all CPUs) for grids and 1 for `sampler=`, so grid behaviour is unchanged; only code that relied on the literal default value of the signature is affected. (#29)
- **`force=True`: the latest result wins.** Previously the new result of a forced rerun of an already-ok config was discarded and `Results.trials` kept the earliest ok row; now the new row is appended, the Parquet is overwritten, and the latest ok row is used. The superseded run's returns are gone (only its metrics remain in the ledger). (#66)
- **The CLI cannot take absolute study paths** (or `../x`): study names must be plain folder names. (#35)
- **plotly >= 5.15** is required (was unbounded; #44 set 5.0.0, the merge of #42 raised it to 5.15.0). Other new floors listed under Changed. (#42, #44)
- **jinja2 is no longer a dependency.** It was never imported. (#63)
- **`LedgerError` for lost history.** Opening a study whose trials table is empty while `returns/*.parquet` exist now raises `LedgerError` (was: a silent empty study). This also fires in the rare benign case of a crash on the very first trial that left one orphan file; delete `returns/*.parquet` to proceed. `Study.reset()` still leaves a state that opens. (#67)
- **Cached trials are verified.** `run()` re-runs ok trials whose returns file is truncated, schema-less or of the wrong length (costs one Parquet footer read per cached config). (#67)
- **Environment metadata is recorded** (`env_python`, `env_honestsweep`, `env_pandas`, `env_numpy` in `meta`, write-once, only for studies that have no trials yet; existing 0.1.0 ledgers get nothing and never warn). New `events` row when a run happens under a mismatch. (#71)

### Known limitations
- `code_hash` differs across Python minor versions (3.11 vs 3.12 differs for 97% of the measured corpus, 3.12 vs 3.13 for 100%), so upgrading Python can cause cache misses and inflate N. 3.14 was not measured. 0.2.0 only warns (#71); no hash values change and there is no stable-hash scheme yet. (#49)
- Three hashing portability limits are documented, not fixed: `Path` repr differs on Windows vs POSIX, closures hash non-plain captures as null, and a `datetime64[ns]` vs `[us]` index changes `data_hash`. Windows path hashing was not exercised on a Windows runner. (#63)
- PSR/DSR as implemented here assume independent returns. With autocorrelated returns (for example P&L smoothed with a rolling mean) the verdict can be wrong; one measured grid gave about 20% false "survives deflation" results on pure noise. 0.2.0 warns (VIF > 2 heuristic) but does not correct for it, and a VIF below 2 does not certify independence. (#60, #65)
- The effective-N DSR can pass pure noise (on 250 independent-noise trials the clustering collapses N_eff to about 2 and the effective-N DSR exceeded 0.95 in 85-99% of sweeps; raw-N DSR 0%). The verdict uses raw N. (#58, #69)
- PBO on noise is a coin flip: PBO > 0.5 occurred in 43-58% of null sweeps in every cell tested, so a PBO near 0.5 is not evidence of overfitting. (#58)
- The calibration numbers come from a synthetic Monte Carlo study (300 sweeps per cell) that measured false-positive rate only, not power. (#58)
- `force=True` does not keep the superseded run's returns (#66); `Results` still does not validate returns length without a `run()` and read-only open uses SQLite `immutable=1`, so do not mount a ledger read-only while another process writes (#67).
- A genuine worker crash aborts the run rather than recording trials as failed; the error message cannot tell a missing `__main__` guard from a real crash and lists both. (#14)

### Internal
- CI: Dependabot for Actions and pip, post-publish PyPI install smoke test, Python 3.14 in the test matrix. (#13)
- CI: Optuna extra installed so adapter tests run on every push. (#15)
- CI: coverage job (pytest-cov in dev extra); lenient mypy job; minimum-dependency-versions workflow. (#36, #39, #42)
- CI: docs deployed to GitHub Pages from main. (#61)
- Dependabot bump of four GitHub Actions. (#62)
- `data_hash` no longer makes an extra byte copy of arrays (hash values unchanged). (#48)
- Tooling: `.pre-commit-config.yaml` (#27), `.editorconfig` and `.gitattributes` for LF line endings on Windows (#55), `scripts/make_report_screenshot.py` (#32), RELEASING.md checklist (#54), docs URL casing and badges (#16).
- Release workflow checks tag/version consistency, `twine check` and the test suite against the built wheel before publishing, and creates a GitHub Release after publishing whose notes are the tag's `CHANGELOG.md` section (the build fails before publishing if that section is missing). (#68)
- Python 3.14 trove classifier. (#74)
- Worker-crash test dumps stacks on a hang so a flaky CI failure can be diagnosed. (#75)
- Tests: property tests (#22), 1.5k-trial scale test and benchmark (#24), spawn start-method coverage (#28), ledger fault-injection suite (#43), multi-process concurrency stress tests (#53), 0.1.0 ledger back-compat fixture (#56), repo consistency checks (#57), null-sweep verdict test (#59).
- Research/benchmarks (no `src/` changes): `benchmarks/code_hash_cross_python.py` and `design/code-hash-versioning.md` (#49), `benchmarks/null_calibration.py` (#58), `benchmarks/correlated_grid_fp.py` (#60); review follow-ups to docs, notebook check and benchmark (#73).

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
