# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/).

## [0.4.0] - 2027-01-02

0.4.0 is a performance release. The statistics, the verdict rules and their thresholds, ledger
format 1 and the public API are unchanged, and there are no API breaks. Where a number can differ
from 0.3.0 it is listed under "Differences from 0.3.0 you may notice" below. Timings were measured
on one Apple-silicon Mac that was often busy with other jobs, so read them as ratios, not
promises; Linux and Windows were not measured.

### Changed
- Faster start: `import honestsweep`, every CLI command and every pool worker no longer import scikit-learn or `scipy.stats` until they are used. `import honestsweep` went from 2.5 s to 0.74 s, `honestsweep --version` from 2.3 s to 0.74 s, and starting a pool of 4 workers from 5.1 s to 1.6 s. The cost moves to the first `honest()` or `report()` call; whole-process times for `show` and `report` are not worse. (#102)
- Cheaper per-trial recording: skew and kurtosis are computed in NumPy (about 0.5 ms to 0.05 ms per 1,000 values), and a returns file is encoded in memory, written once and hashed from the bytes that were written (no re-read). Measured per-trial library time is about 1.2x to 2.1x lower for cheap strategies (for example 2.46 to 1.45 ms per trial at 10,000 trials, serial). (#103)
- `Study.run` with `n_jobs` above 1 keeps a bounded window of tasks in flight (4 per worker, at least 8) instead of one future per task for the whole run. At 10,000 trials with 4 workers, peak memory of the parent went from 471 MB to 238 MB, and closing the run early cancels at most one window. (#103)
- `honest()` and `report()` share one analysis per snapshot. The returns matrix, CSCV, the clustering and the simple effective N are built once, so `Results.report()` and `honestsweep report` no longer redo the CSCV and clustering that `honest()` just ran. CSCV, the simple effective N and the assignment of non-sampled trials to clusters are vectorised, and trial returns are read straight into one preallocated array. At 10,000 trials (synthetic ledger, T = 1000): `honest()` plus `report()` together about 2x faster, `honest()` alone 38 s to 19 s, a fresh `report()` 66 s to 19 s, and peak memory 3.1 GB to 0.95 GB (it no longer grows with N squared). Ledgers where KMeans dominates see little change in `honest()` alone. (#105)
- `Study.honest()` keeps its `Results` between calls (until `reset()` or `close()`, or the ledger changes), so a second call or another `S` does not re-read the Parquet files or recompute what did not change. On a 1,000-trial ledger a repeat `honest()` went from 3.9 s to 0.00 s and `honest(S=8)` from 3.9 s to 0.01 s. Its emptiness check uses a new `Ledger.has_ok_rows` (`SELECT EXISTS`) instead of loading the trials table. `Study.results()` still returns a new object on every call. (#106)
- The KMeans and silhouette search in the effective-N clustering runs on one OpenMP thread and uses one precomputed distance matrix (while the sample is at most 3,000 columns). On the benchmark that is up to about 1.5x faster in wall time and 8x to 13x less CPU time; under heavy machine load the wall time was no better. threadpoolctl comes in through scikit-learn's own requirement: it is not listed in honestsweep's dependencies and there is no new direct dependency. If it cannot be used, the search runs unlimited and gives the same result. (#106)
- `running_curve` (the report's curve chart) is linear instead of quadratic: 0.83 s to 1.3 ms at 10,000 trials, 5.9 s to 5.8 ms at 50,000. (#104)
- Optuna and `Study.run_proposed` use 1 write transaction for the run id plus 1 per new trial, instead of 5 per call (about 5.4 to 3.2 ms per trial for a seeded 150-trial TPE run, serial). `add_code_version`, `set_meta` and `record_env` read first and only open a write transaction when there is something to write. (#104)
- The Ray backend puts the strategy function in the object store once instead of once per task (24-25 ms to 16-18 ms per task in a test with a 20 MB closure). (#104)
- `honestsweep verify` reads each returns file once (0.093 to 0.077 ms per file); its report is unchanged. (#104)
- Parquet returns files are written with Snappy compression and without dictionary encoding. They are about 13% smaller, carry the same schema and pandas index metadata, and are read identically by 0.3.0 and 0.4.0. The ledger format stays 1. (#103)

### Fixed
- Network-filesystem detection on macOS: the mount table was read by running a bare `mount`, which fails when `/sbin` is not on `PATH` (and the study was then treated as local). It now uses `shutil.which("mount")`, then `/sbin/mount` and `/usr/sbin/mount`, without a shell. (#104)

### Differences from 0.3.0 you may notice
- `n_trials_effective_simple` (a diagnostic, computed from the raw trial count) can differ from the 0.3.0 value by at most 1 ulp (at most about 3e-16 relative), because its summation order changed. In a comparison of 44 seeded ledgers, 16 of about 1.15 million compared floats differed, all of this kind. The verdict rules (DSR with raw N, PBO), PBO and all other fields were bit-identical in that comparison. (#105)
- Skew and kurtosis recorded for each trial are computed in NumPy instead of scipy. A 36-sweep comparison (1,263 rows, including `honest()` output) found no difference, but on random inputs they can differ from scipy by about 2e-16 relative, rarely. (#103)
- Cluster labels are identical to 0.3.0 except in rare exact ties: in 2 of about 480 seeded test matrices the number of clusters matched but the labels differed. Labels no longer depend on the number of CPU cores, because KMeans now runs single-threaded (the old loop gave core-count-dependent results). (#106)
- A forced rerun (`force=True`) of a key that already exists in a ledger written by 0.3.0 writes a second returns file whose checksum differs (dictionary encoding is off), so `verify` lists the 0.3.0 file as superseded, as it does for any forced rerun. This is not an error. (#103)
- `set_meta` skips a write when the stored value is identical. Two processes that race with different `periods_per_year` values no longer always leave the last writer's value. (#104)
- Returns files hold the same data, and existing 0.3.0 ledgers open, verify and read unchanged next to new files. Nothing in a ledger is migrated.

### For developers of storage backends
- `has_ok_rows(code_hash, data_hash) -> bool` was added to the `Store` protocol. A third-party store must implement it, or `Study.honest()` will fail on it. `Ledger` (`SqliteParquetStore`) implements it. (#106)

### Added
- `Ledger.has_ok_rows(code_hash, data_hash)`, listed in the API reference. (#106)
- New tests for the lazy imports, the NumPy moments, the returns format (including a real ledger written by 0.3.0), the pool window, the write-transaction counts, the analysis equivalence checks and the `Study.honest()` cache. (#102, #103, #104, #105, #106)

## [0.3.0] - 2027-01-01

0.3.0 reorganises the package into layers (errors, identity, storage, execution, analysis, report,
adapters) and changes the hash scheme and the ledger format. **Ledgers written by 0.1 and 0.2
cannot be opened by 0.3**, and every trial identity changes. Read "Behaviour changes users must
know" and "Upgrading from 0.2" before you upgrade a project that has studies you need to keep
reading. The statistics (Sharpe, PSR, DSR, PBO, MinTRL, effective N) and the verdict thresholds are
unchanged; a golden test compares the numbers of eight seeded sweeps before and after the refactor.

### Added
- `honestsweep.identity`: hash scheme v1. Identities are prefixed `v1-`. New public `Study.code_hash`, `Study.data_hash` and `Study.strategy_source` (properties) and `Study.trial_key(params)`, and `@study.strategy(ignore_captures=[...])` to exclude a captured name from the code hash. (#91)
- The code hash is a canonical AST walk. It covers closures, defaults, called helpers (recursively), decorator layers, project classes, simple module-level constants, and global arrays, Series and DataFrames (by content). It is identical across Python 3.11 to 3.13 (tested) and pandas 1.5 to 3. The normalized source of each code version is stored in a new `code_versions` ledger table. (#91)
- New cautions in `Honest.diagnostics`, the report and `honestsweep show`: `identity.uncaptured_global` (a global the hash cannot capture) and `identity.capture_drift` (the strategy changed state it captures, for example a memoize cache; the results are still returned). (#91)
- `honestsweep.errors`: one `HonestSweepError` tree. Each class also inherits the builtin it replaces (`ValueError`, `TypeError`, `KeyError`, `RuntimeError`, `FileNotFoundError`, `PermissionError`, `ImportError`), so existing `except` clauses keep working; those builtin bases are temporary. The CLI exit code comes from the class (`exit_code`: 2 for usage errors, 1 otherwise). New names include `UsageError`, `StudyNotFoundError`, `IdentityError`, `UnstableParamError`, `UnstableCaptureError`, `StrategySourceError`, `LedgerVersionError`, `LedgerBusyError`, `LedgerCorruptError`, `LedgerLostHistoryError`, `LedgerReadOnlyError`, `WorkerPoolError`, `BackendUnavailableError` and `NoSuccessfulTrialsError`. (#86, #91, #96)
- `honestsweep.diagnostics`: `Diagnostic` objects with stable codes (`env.mismatch`, `keys.invalid_skipped`, `windows.multi`, `autocorr.high`, `stats.undefined`, `dsr.below_threshold`, `dsr.effective_diagnostic`, `pbo.high`, `n.few_trials`, `n.external`, plus the `identity.*` and `store.network_fs` codes). `Honest.diagnostics` is the field; `Honest.flags` is now derived from it. (#86)
- `honestsweep.analysis`: `Results.honest()` is built from a frozen `Evidence` (measured numbers) and a named, versioned `Policy` that returns a structured `Verdict`. New `Honest.verdict_result` (status `survives`, `likely_overfit` or `undefined`, reason codes, policy `threshold` version 1), `Honest.evidence` and `Honest.survives`. `Honest.to_dict()` adds `verdict_status` and `policy`. New `Results.evidence()`, `Results.snapshot()`, `Results.n_trials()` and `Results.autocorrelation()`. (#93, #98)
- `honestsweep.stats.SharpeSE` and `IIDSharpeSE`; `psr()` and `dsr()` take `se_model=` (default iid). Only the iid model exists in 0.3.0. (#93)
- Storage format 1 (`honestsweep.store`): `manifest.json` plus `PRAGMA user_version = 1`, `trials` rows that cannot be updated or deleted, new `trials` columns `writer_id`, `seq`, `failure_kind` (`strategy`, `timeout`, `infra`, `undefined_vol`) and `returns_sha256`, and content-addressed returns files with checksums. New `Study.close()` and `with Study(...) as s:`. Network filesystems are detected (rollback-journal fallback plus a `store.network_fs` diagnostic). (#96)
- `honestsweep verify <study> [--json]`: checks the newest `ok` row of each cache key against its returns file. Exit 0 if clean, 1 if any file is missing, unreadable, of the wrong length or fails its checksum; orphan and superseded files are listed for information only. (#98)
- `honestsweep ls --all` also lists `<study>.reset-<timestamp>` folders. (#96)
- `Study.run_proposed(configs, ...)`: the supported entry point for optimizer adapters (local backend). (#98)
- `honestsweep.adapters.optuna.run(study, optuna_study, space, n_trials, ...)`. (#98)
- `honestsweep.backends`: a `Backend` protocol, `Capabilities` and `TrialOutcome`; the local and Ray backends implement it. (#97)
- Report: a k x k cluster heatmap, a trial-level heatmap, and a paginated trial table (see Changed). (#94)
- Design document and layer diagram under "Design" in the docs. (#92)

### Changed
- `Study.run` and the Optuna adapter: `n_jobs` means the same everywhere. `None` or `-1` is all CPUs, a positive integer is that many workers. `0`, values below `-1`, booleans, floats and strings raise `UsageError` (a `ValueError`) naming `n_jobs`; `0` and `-2` used to run serially. Ray keeps its meaning: a positive N caps in-flight trials, `None` or `-1` is no cap. The Optuna adapter treats `None` as 1. (#85)
- Grid configs that differ only by numpy scalar type (nested `np.int64(1)` versus `1`) are de-duplicated and run once. `1`, `1.0` and `True` stay distinct. (#85, #91)
- `periods_per_year` is written to the ledger when a sweep starts (after validation), so an interrupted sweep keeps it; the CLI and `Study.results()` resolve it the same way. The Optuna adapter validates it before the first `ask()`. (#85, #97)
- `honestsweep ls` prints `NAME<TAB>N distinct trials, M ledger rows` (was `N trials`). Scripts that parse it need updating. (#85)
- CLI commands print a one-line `honestsweep: ...` error and exit with the error class's code (1, or 2 for usage errors) instead of a traceback. An unreadable study in `ls` is reported and the others are still listed. (#85, #98)
- The data-window warning is shown once per `Study` object instead of once per process. The `env.mismatch` warning text was reworded. (#86, #91)
- `Results.honest()` reads the ledger once per snapshot (it was about 4 table loads and 61 Parquet reads for 60 trials; now 1 and 60). (#93)
- Report: the cluster heatmap shows at most 60 clusters and the trial-level heatmap at most 300 trials (evenly spaced in cluster order), with a note; the trial table is paginated at 200 rows per page; table cells are truncated. Verdict colour comes from `Honest.verdict_result.status`, not from the verdict text. On a 10,000-trial benchmark the report went from 1.35 GB to 7.8 MB and from 5.5 GB to 3.1 GB peak memory. The report is a package with `string.Template` templates and CSS/JS as package data; no new dependency. (#94)
- A Ray worker lost mid-trial (including `SystemExit` in the strategy) is recorded with `failure_kind="infra"`. (#97)
- `Study.reset(confirm=True)` moves the study folder aside instead of deleting it, and returns the path of the moved folder (see Behaviour changes). (#96)
- Locked-database waits are bounded (30 s per write, 60 s to open) and raise `LedgerBusyError`. A zero-row ledger is reported as lost history only after a first trial was committed (the old 3-second heuristic is gone). (#96)
- Internal: mypy checks every module (the `ignore_errors` overrides are removed); `tests/test_import_rules.py` enforces the layering with no allowlist; `__version__` lives in `honestsweep/_version.py` and `honestsweep.__version__` is unchanged. (#86, #99)

### Removed
- `Study.run(sampler=, n_trials=)`. Passing either raises `TypeError` that names `honestsweep.adapters.optuna.run`. (#97, #98)
- `Study.run(_run_id=)` (private, never documented); optimizer adapters use `Study.run_proposed`. (#98)
- `honestsweep.hashing` (use `honestsweep.identity`, or `Study.code_hash` / `Study.trial_key`). (#91)
- `honestsweep.ledger`: the module is now `honestsweep.store`; `Ledger` is still exported there. Removed `Ledger.seen_pair` and `Results._cache` (unused). (#85, #96)
- Migration code for 0.1 and 0.2 ledgers. Those ledgers are refused (see Behaviour changes). (#96)
- `honestsweep.stats.effective_n.onc_clusters` and its helpers: moved to `benchmarks/onc_reference.py`. It was documented as a reference port and not used by `honest()`. `effective_n_clustering` and `effective_n_fallback` are unchanged. (#84)
- `Honest.flags` as a constructor argument (it is a derived property). `backends.local.evaluate` is now `backends.worker.evaluate`, and `run_local` and `run_ray` yield a 5-field `TrialOutcome` instead of 4-tuples (internal API). (#86, #97)

### Deprecated
- `honestsweep.adapters.optuna.run_optuna` is an alias of `run` that emits a `DeprecationWarning`. It will be removed in the next release. (#98)

### Fixed
- A `kill -9` during the first trial no longer leaves a study that is reported as lost history; the 0.2 check waited for a 3-second heuristic. (#96)
- `Honest.to_dict()` returns an independent deep copy. (#85, #93)
- The CLI no longer aborts at exit ("terminate called without an active exception", SIGABRT) on old dependency versions under heavy parallel load. The crash is an exit-time teardown of Arrow's CPU thread pool; the CLI now runs Arrow single-threaded (`pyarrow.set_cpu_count(1)`). Raising dependency minimums did not help, so no minimum changed. If you call the library from your own process on old pins and see it, call `pyarrow.set_cpu_count(1)` or set `OMP_NUM_THREADS=1` (see Troubleshooting). Tested on Linux with Python 3.11 only. (#100)
- A lost or unusable ledger gives a clean error in `ls`, `show`, `report`, `export` and `verify`, not a traceback. (#85, #98)
- Docs: the `progress` default in `docs/api.md` is `None`; the README and docs no longer say hashes depend on the Python minor version. (#84, #97)

### Security
- Returns files are written once under a name that includes a SHA-256 prefix and are never overwritten, so a race loser or a forced rerun cannot change the bytes another row refers to. `load_returns` checks the checksum and length. A stale `Study` handle is refused after the folder was reset or moved ("reset or moved while this handle was open"), so a write cannot end up in the wrong folder. (#96)

### Behaviour changes users must know
- **0.1 and 0.2 ledgers are not readable.** Opening one (API or CLI) raises `LedgerVersionError`. Nothing is migrated, and opening one does not change any file in the folder (checked by file hashes). Start a new study folder (for example with a new study name or `HONESTSWEEP_HOME`), or keep using honestsweep 0.2.1 to read the old one. Strategies are re-run under the new hashes; that is a new study, so its N starts at 0.
- **Every identity changes.** `code_hash`, `data_hash` and `cache_key` now carry a `v1-` prefix and are computed differently, so no old key matches. Within 0.3.x they are stable across Python 3.11 to 3.13 (tested), pandas versions and operating systems, so upgrading Python or pandas no longer re-runs or re-counts trials. `int` width no longer affects `data_hash`; `data_hash` now includes categorical order, a DatetimeIndex `freq` and the columns' name, so the same frame with and without its `freq` (for example after a CSV round trip) hashes differently. That is a cache miss, not extra N.
- **Fail-loud identity.** Params with no stable form (for example an instance of your own class, whose `repr` was hashed before) raise `UnstableParamError` instead of hashing `repr`; dict keys must be `str`; a user dict with a `$`-prefixed key is wrapped so it cannot collide with the internal encodings. A closure variable or default the strategy captures that has no stable hash (a lock, logger, client) raises `UnstableCaptureError` at registration (fix: pass it as a param, build it inside the function, or list it in `ignore_captures`; an `ignore_captures` name that matches nothing is an error). Data with unsupported cell types raises `IdentityError`. A source file edited after import raises `StrategySourceError` ("restart your session").
- **What counts as code changed.** Called helpers, decorator layers, project classes, simple module constants and global arrays or DataFrames now count as code, so editing them creates new trials. Other module-level globals (locks, lists, dicts, sets, objects, project-module attributes) are not hashed and do not raise; a strategy that reads one gets the `identity.uncaptured_global` caution. Unchanged limit: `os.environ`, files, RNG state and network reads are not hashed.
- **`Study.reset(confirm=True)` no longer deletes.** It moves the study folder to `<study>.reset-<timestamp>` next to it, starts a new empty study, and returns the `Path` the old history was moved to (it returned `None`). Run ids restart. External trials, annotations and the event log are carried into the new folder. `honestsweep ls` hides the moved folders; `ls --all` shows them. Nothing is pruned, so disk use is yours to manage.
- **Returns file names** are `returns/<cache_key>.<sha256[:16]>.parquet`. Code that reads `returns/<cache_key>.parquet` directly must use the row's `returns_sha256`. A forced rerun adds a file and keeps the old one (listed as `superseded` by `Ledger.verify()`); 0.3.0 does not prune.
- **Ledger rows are append-only.** `trials` rejects `UPDATE` and `DELETE`. `force=True` still appends a new `ok` row and replaces the result; N does not grow.
- **Errors.** Exceptions are `HonestSweepError` subclasses; catch the builtin you caught before and it still works in 0.3, but plan to catch the new class. `except LedgerError` still catches the old cases and the new ones.
- **`Honest`**: `flags` is a read-only property derived from `diagnostics`; the verdict text is rendered from `verdict_result`. `honest()` never uses a corrected statistic in 0.3.0: the verdict is raw-N DSR >= 0.95 and PBO <= 0.5, exactly as before.
- **Optuna**: `study.run(space, sampler=..., n_trials=...)` is gone (see Upgrading from 0.2). The adapter needs `honestsweep[optuna]`.

### Upgrading from 0.2
1. **Old studies.** Existing `.honestsweep/<study>` folders from 0.1 or 0.2 raise `LedgerVersionError` in 0.3. Keep them with `pip install "honestsweep<0.3"` in a separate environment if you still need to read or export them, and start new studies under 0.3. `honestsweep export <study> --format json --out old.json` in 0.2.1 dumps the full ledger.
2. **Optuna.**
   ```python
   # 0.2
   study.run(space, sampler=optuna_study, n_trials=50, n_jobs=4)
   # 0.3
   from honestsweep.adapters.optuna import run
   run(study, optuna_study, space, n_trials=50, n_jobs=4)
   ```
   If you called `honestsweep.adapters.optuna.run_optuna(...)`, rename it to `run` (the old name still works throughout 0.3.x and warns; it is removed in the next release).
3. **`reset`.**
   ```python
   old = study.reset(confirm=True)   # 0.3: a Path to the moved folder; 0.2 returned None and deleted the rows
   ```
4. **Imports.** `honestsweep.hashing` becomes `honestsweep.identity` (or `study.code_hash`, `study.trial_key(params)`); `honestsweep.ledger` becomes `honestsweep.store`.
5. **`n_jobs`.** Replace `n_jobs=0` or `-2` (they ran serially) with `n_jobs=1`.
6. **Scripts that parse `honestsweep ls`** must accept `N distinct trials, M ledger rows`.
7. **Strategies** whose closure or defaults hold an object with no stable hash (a lock, logger, client, RNG) now fail at `@study.strategy`; the message names the variable and the exact `ignore_captures=[...]` to use.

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
