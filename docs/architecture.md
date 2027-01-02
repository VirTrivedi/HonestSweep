# Architecture

A tour of honestsweep for contributors. It describes the code as it is on `main`; if you change
behavior described here, change this page too. For user-facing material see the
[user guide](guide.md), the [statistics page](statistics.md) and the
[FAQ and limitations](faq.md).
The forward-looking plan (target layering, decisions, remaining roadmap) is in the
[0.3.0 target architecture](design/honestsweep-architecture.md); this page stays the description of
the code as it is today. Setup, lint and test commands are in `CONTRIBUTING.md` at the
repository root.

## Module map

| Module | Role |
| --- | --- |
| `src/honestsweep/__init__.py` | Exports `Study`, `stats`, `errors`, `diagnostics` and `__version__`. |
| `src/honestsweep/_version.py` | `__version__`: a leaf module (no imports) so any layer can read the version. Release bumps edit this file. |
| `src/honestsweep/errors.py` | `HonestSweepError` and its subclasses: the one error tree, each class also inheriting the builtin it replaced; carries the CLI `exit_code`. |
| `src/honestsweep/diagnostics.py` | `Diagnostic` (code, severity, message, details), `Channel` (collect and emit as Python warnings), and one builder per code. The only place diagnostic text is written. |
| `src/honestsweep/study.py` | `Study`: strategy registration, `run()` orchestration, `reset()`, periods-per-year inference. The only place trials are turned into ledger rows. |
| `src/honestsweep/grid.py` | `expand_grid`: Cartesian product of a dict (keys sorted) or an explicit list of dicts, deduplicated. |
| `src/honestsweep/identity/__init__.py` | Hash scheme v1: pure functions with no I/O that decide "the same trial". Re-exports the public names (`HASH_SCHEME`, `canonical_params`, `code_id`, `data_id`, `cache_key`, `trial_identity`, `TrialKey`, `StrategyIdentity`). |
| `src/honestsweep/identity/scheme.py` | `HASH_SCHEME`, the `v1-` prefix and id lengths. Any algorithm change must bump it. |
| `src/honestsweep/identity/params.py` | `canonical_params` (algorithm p1): canonical JSON, one function for cache keys and grid de-duplication, no `repr` fallback. |
| `src/honestsweep/identity/code.py` | `code_id`, `strategy_identity` (algorithm c1): canonical AST walk plus captured values, helper functions, decorator layers, project classes and global constants and data. |
| `src/honestsweep/identity/_library.py` | What counts as library code (standard library, site-packages) versus project code; project types are named without their module. |
| `src/honestsweep/identity/data.py` | `data_id` (algorithm d1): canonical column-wise bytes, independent of the pandas version and datetime unit. |
| `src/honestsweep/identity/keys.py` | `cache_key`, `trial_key`, `trial_identity`, `TrialKey`. |
| `src/honestsweep/store/__init__.py` | The storage layer: exports `Store`, `Ledger` (the SQLite + Parquet store), `home`, `is_safe_key`. Everything outside `store/` reaches storage only through this API. |
| `src/honestsweep/store/protocol.py` | `Store`: the protocol `Study`, `Results`, the adapters and the CLI depend on. 0.5.0 added `add_proposal` and `proposals`: third-party stores must implement them. |
| `src/honestsweep/store/sqlite_parquet.py` | `SqliteParquetStore` (`Ledger`): opening and validating a study folder, inserting trials, lookups, reset (moves the folder aside), close. |
| `src/honestsweep/store/schema.py` | The format-1 DDL: tables, append-only triggers, the column lists. |
| `src/honestsweep/store/connection.py` | Bounded-wait connect, the `BEGIN IMMEDIATE` write transaction, the read-only (`immutable=1`) open. |
| `src/honestsweep/store/returns.py` | The Parquet returns files: atomic write, footer check, checksummed read. |
| `src/honestsweep/store/integrity.py` | Lost-history detection at open, and `verify` (rows against returns files and SHA-256). |
| `src/honestsweep/store/prune.py` | `Ledger.prune`: plan and move (or delete) orphan and superseded returns files under the write lock. |
| `src/honestsweep/store/manifest.py` | `manifest.json`: written at creation, updated once (`first_write_done`), read and validated on open. |
| `src/honestsweep/store/layout.py` | File names, `home()`, `is_safe_key`. |
| `src/honestsweep/store/fs.py` | Network-filesystem detection (decides WAL versus rollback journal). |
| `src/honestsweep/store/env.py` | The recorded environment (Python, pandas, numpy, honestsweep versions) and its comparison. |
| `src/honestsweep/results.py` | `Results`: reads the ledger once into a `Snapshot` (deduplicated, ordered view) and builds `Evidence`, the `Verdict` and the `Honest` view from it. |
| `src/honestsweep/analysis/__init__.py` | The analysis layer: Snapshot, Evidence, Verdict, Policy, Honest. Pure: no Study, no connection. |
| `src/honestsweep/analysis/snapshot.py` | `Snapshot` (one immutable read of the ledger; each returns file read once) and the one definition of N (`n_trials`). |
| `src/honestsweep/analysis/evidence.py` | `Evidence` (frozen measured numbers and measurement diagnostics) and `compute_evidence`. No thresholds. |
| `src/honestsweep/analysis/verdict.py` | `Policy`, `ThresholdPolicyV1` (the 0.95 and 0.5 thresholds, defined once), `Verdict` and `render_verdict` (the only verdict text). |
| `src/honestsweep/analysis/robustness.py` | `Robustness`, `ROBUSTNESS_V1` (its conventions, apart from the verdict policy) and `compute_robustness`: lattice and scatter neighbourhoods of the best configuration, memoised on the `Snapshot`. Diagnostic only: never enters `Evidence` or `Honest`. |
| `src/honestsweep/analysis/honest.py` | `Honest`, the flat backward-compatible view of an `Evidence` and a `Verdict`. |
| `src/honestsweep/analysis/origin.py` | `derive_origin`: whether each configuration came from the grid, Optuna or a recorded proposal, derived from the trials and proposals frames (0.5.0). Labels only; never changes a count. |
| `src/honestsweep/backends/base.py` | The `Backend` protocol, `Capabilities`, `TrialOutcome` (index, returns, error, duration, `kind`) and `check_timeout`. |
| `src/honestsweep/backends/worker.py` | `evaluate`: the per-trial function every backend shares. |
| `src/honestsweep/backends/serial.py` | `SerialBackend` / `run_serial`: one trial after another in the calling process. |
| `src/honestsweep/backends/pool.py` | `run_pool` (a `ProcessPoolExecutor`) and `run_with_timeout` (killable `spawn`ed workers). |
| `src/honestsweep/backends/shared.py` | `SharedData`: the opt-in `share_data` segment (`multiprocessing.shared_memory`); the parent creates and unlinks it, workers attach read-only without registering it with the resource tracker. |
| `src/honestsweep/backends/local.py` | `LocalBackend` / `run_local`: picks serial, pool or timeout workers from `n_jobs` and `timeout`. |
| `src/honestsweep/backends/njobs.py` | `resolve_n_jobs`: the one meaning of `n_jobs` for the local, Ray and Optuna paths. |
| `src/honestsweep/backends/ray.py` | `RayBackend` / `run_ray`: optional Ray backend with the same yield contract. |
| `src/honestsweep/backends/__init__.py` | `get_backend(name)`, the registry of `"local"` and `"ray"`, and the re-exports. |
| `src/honestsweep/recording.py` | `Recorder`: turns each backend `TrialOutcome` into the ledger row (metrics, `failed` status, `failure_kind`) that `Study.run` writes. |
| `src/honestsweep/ppy.py` | Periods per year: validation, inference from the data index, and the one resolver used by the API and the CLI. |
| `src/honestsweep/progress.py` | The stderr progress bar: when it shows (`resolve_progress`) and what it counts (`SweepProgress`). |
| `src/honestsweep/adapters/optuna.py` | `run`: ask/tell loop that routes each Optuna proposal through `Study.run_proposed`. (`run_optuna` is a deprecated alias.) |
| `src/honestsweep/adapters/__init__.py` | Docstring only. |
| `src/honestsweep/stats/core.py` | `sharpe`, `moments`, `psr`, `expected_max_sharpe`, `dsr`, `mintrl`, `running_curve`. |
| `src/honestsweep/stats/cscv.py` | `cscv` and `CSCVResult` (probability of backtest overfitting). |
| `src/honestsweep/stats/effective_n.py` | `effective_n_clustering`, `effective_n_fallback`, `cluster_representatives`. |
| `src/honestsweep/stats/__init__.py` | Public re-exports of the statistics functions. |
| `src/honestsweep/report/__init__.py` | `write_report`: the single-file HTML report; wires the modules below together. |
| `src/honestsweep/report/adapter.py` | Turns `Results`/`Honest` into report inputs and derives the verdict style from the numbers. |
| `src/honestsweep/report/analysis.py` | Report data: trial sampling, cluster ordering and the k x k cluster correlation. |
| `src/honestsweep/report/build.py` | Assembles the page sections, notes and subtitle. |
| `src/honestsweep/report/charts.py` | Plotly figures (inlined plotly.js, emitted once). |
| `src/honestsweep/report/constants.py` | Thresholds and size caps (clusters, trial columns, page size, cell length). |
| `src/honestsweep/report/panels.py` | The headline, effective-N and MinTRL panels. |
| `src/honestsweep/report/render.py` | Loads `templates/*.tmpl` and fills them with `string.Template`. |
| `src/honestsweep/report/tables.py` | The paginated, sortable trial table and the failures-only table. |
| `src/honestsweep/report/robust.py` | The "Parameter robustness" section: wording, axis and level tables, profile and slice charts over a `Robustness` (presentation only). |
| `src/honestsweep/cli.py` | The `honestsweep` console script (`ls`, `show`, `report`). |

Dependencies point one way: `stats` imports nothing from the rest of the package; `results` and
`report` use `stats`; `study` uses everything else; `adapters` and `cli` sit on top.
(`results.py` and `report` import `stats`, and `study.py` imports `results`, `backends`, `recording`,
`grid`, `identity`, `ppy`, `progress` and `store`. `errors` and `diagnostics` are the bottom layer: they import
nothing from the package.) `tests/test_import_rules.py` checks the layer order statically; its
`KNOWN_VIOLATIONS` list names the import edges that still break it.

## Data flow of `Study.run`

```text
Study(name, data)  --> data_id(data) computed once, in the constructor
@study.strategy    --> strategy_identity(fn, depends_on) computed at registration
        |
study.run(grid, ...)
        |
  1. validate: strategy registered, data present, backend in {local, ray}, timeout ok
  2. expand_grid(grid)                      -> configs[i]  (grid_pos = i)
  3. for each config: cache_key(code_hash, data_hash, params)
        ledger.has_ok(key) and not force?   -> cached (skipped)
        otherwise                           -> todo [(i, params), ...]
  4. run_id = ledger.next_run_id()
  5. backend yields a TrialOutcome as each trial finishes
        (parent process only; workers never touch the ledger)
  6. Recorder.record(outcome) builds the ledger row (ok or failed); Study writes it
  7. ledger.set_meta("periods_per_year", ppy) happens before 5, so an interrupted
     sweep still records it; run() returns Results(study, ppy)
        |
Results.honest()  -> statistics computed from the ledger, cached by ledger signature
```

Step by step, with the code that does it:

1. **Hashing.** `Study.__init__` computes `data_id(data)` once: canonical bytes of the values, index
   and column names of pandas objects (datetimes as int64 nanoseconds, so the pandas version and
   unit do not matter), shape, dtype and bytes for arrays; an unsupported type raises
   `IdentityError`. `strategy()` computes `strategy_identity`: a `v1-` id over the canonical walk of
   the function's normalized AST (docstrings, comments, whitespace, decorators and the function's own
   name do not matter; no bytecode or `ast.dump`, so it is the same on every supported Python), plus
   its closure cells, default arguments, the helper functions it calls (recursively) and the simple
   module-level constants it reads. A captured value with no stable form raises
   `UnstableCaptureError`; `depends_on=` adds functions that are reached dynamically, in order. If
   the source cannot be read (`inspect.getsource` fails) a `StrategySourceError` is raised; if the
   fragment does not parse (a multi-line lambda) its whitespace-collapsed text is hashed instead.
   The normalized source is stored once per `code_hash` in the ledger's `code_versions` table.
   Changing the data after constructing `Study` is not detected: the hash was taken at construction.
2. **Grid expansion.** `expand_grid` sorts dict keys, takes the product, converts numpy values
   to Python values, and drops duplicate configs (by `canonical_params`, the same text the cache key uses; an unsupported value raises `UnstableParamError` here, before any trial). A scalar, string or dict
   value is a single value, not an iterable of values. The position of each config in the
   expanded list is its `grid_pos`.
3. **Cache pre-check.** `cache_key = "v1-" + sha256(scheme, code_hash, data_hash, canonical_params)`, computed once per config (`trial_key`).
   A config is skipped when `Ledger.has_ok(key)` is true: an `ok` row exists *and* the Parquet
   file for that key exists. Failed rows never count as cached, so a failing config is retried on
   every run. `force=True` bypasses the check, and the new result replaces the old one on read.
4. **Run id.** `next_run_id()` reserves the next id under `BEGIN IMMEDIATE` from a
   `last_run_id` counter in `meta` (floored at the highest `run_id` in `trials`), so two
   processes never get the same one. It is reserved even if every config was cached (no rows are
   then written under it), which leaves a gap.
5. **Backend dispatch.** `get_backend(backend)` returns a `Backend`: `LocalBackend` for
   `"local"`, `RayBackend` for `"ray"`. Its `run(fn, data, todo, n_jobs=, timeout=)` is a generator
   of `TrialOutcome` in completion order. See [Backends](#backends). (`Study.run(sampler=...)` no
   longer exists; adaptive search is `honestsweep.adapters.optuna.run`, see [Optuna adapter](#optuna-adapter).)
6. **Result recording.** `recording.Recorder` builds the row for each outcome and `Study.run` writes it: provenance columns
   (`honestsweep_version`, `python_version`, `hostname`), `run_id`, `grid_pos`, and either
   `status="ok"` with `n_obs, mean, std, sharpe, skew, kurtosis` (std uses `ddof=1`, kurtosis is
   non-excess) or `status="failed"` with `error`. A trial that returns finite data but has zero
   or undefined volatility is downgraded to `failed` with the error
   `"zero or undefined volatility"`, and its returns are not saved. `started_at` and
   `finished_at` are both the time the parent recorded the result, not the time the trial ran;
   use `duration` for run time.
7. **Results and `honest()`.** `run()` stores `periods_per_year` (given, or inferred from the
   index frequency by `ppy.infer_ppy`, default 252) in the `meta` table and returns `Results`. Nothing statistical
   is computed until `honest()` or `report()` is called.

`Results.honest(S=16, seed=0)` does the following, in order:

- `n_trials_raw`: distinct `(code_hash, params)` over **all** ledger rows, regardless of status
  or data hash.
- Takes the `ok` trials on the current data (`Results.ok()`), picks the best by per-period Sharpe.
- Builds the returns matrix (inner join on the index of all ok trials, NaN rows dropped).
- With at least 3 ok trials and 10 aligned rows: `effective_n_clustering`, per-cluster
  representative series, and the variance of the representatives' Sharpes. With at least 2 trials
  and 4 rows: `cscv` for PBO. Otherwise those fields are `None`.
- `psr`, `dsr` at the raw N (variance of all ok Sharpes), `dsr` at the effective N, `mintrl`.
- Evidence (measurements) is computed once per snapshot; a `Policy` turns it into a `Verdict`. Policy
  `threshold` v1 says "likely overfit" if DSR at raw N is below 0.95 or PBO is above 0.5, and
  `undefined` (never survives) if either is NaN or infinite. Flags are the verdict's and the
  evidence's diagnostics.
- The `Snapshot` is cached on the `Results` object keyed by `(ledger.signature(), data hash, ppy)`;
  `Evidence` by `(S, seed)` and `Honest` by `(S, seed, policy object)`. They recompute only when
  rows are added, the data hash or `ppy` changes.

## Ledger design and invariants

Each study lives in `$HONESTSWEEP_HOME/<name>/` (default `.honestsweep/<name>/`):

```text
manifest.json          format name and version, hash scheme ids, creator, creation time
ledger.sqlite          trials, events and meta tables (WAL mode; PRAGMA user_version = 1)
returns/<cache_key>.<sha256[:16]>.parquet   one column, "returns", per ok trial row (content-addressed)
```

The format is stamped twice (`user_version` and the manifest); a folder of another format is
refused with a named error and never migrated. The exact schema is in
[the ledger format](ledger-format.md). Tables: `trials` (one row per recorded run of a config;
columns listed in `schema.ROW_COLUMNS` plus `trial_id`, `writer_id`, `seq` and `returns_sha256`), `events` (free-text log; written by `reset()`, external trials and runs under a changed environment), and
`meta` (key/value; `periods_per_year`, `last_run_id` and the `env_*` keys recording the Python, pandas, numpy and honestsweep versions that created the study).

Invariants, and where each is enforced:

- **Append-only.** `Ledger.add` is the only writer of `trials` rows, and it only inserts;
  triggers abort every UPDATE and DELETE. There is no exception: `Study.reset(confirm=True)` moves the
  whole study folder aside to `<study>.reset-<timestamp>` and starts a new one, and the Optuna adapter
  passes the trial number into the insert (`Study.run(..., _optuna_trials=...)`).
- **Parent-only writes.** Workers (process pool, timeout workers, Ray tasks) return values to the
  parent, and only the parent calls `Ledger.add`. Several *parent* processes may still write to
  the same study at once; that is what the WAL mode, the 30 s SQLite timeout and the bounded
  open retry in `store/connection.py` are for (a longer wait is a `LedgerBusyError`). On a network
  filesystem the ledger uses a rollback journal and is for one machine at a time.
- **Returns before row.** `Ledger.add` writes the Parquet file first and the row second, so an
  `ok` row always has its Parquet file. The file's SHA-256 is stored on the row and checked on every read. `has_ok` (batched as `has_ok_many`) additionally reads the file's Parquet footer and
  requires a `returns` column and as many rows as the ledger's `n_obs`; a missing, truncated or
  wrong-length file is a cache miss, so the trial is run again (and a new `ok` row is added).
- **Dedupe by `cache_key`.** The ledger may hold several rows for one `cache_key` (a retried
  failure, a forced rerun of a failed config, a rerun after the Parquet file was deleted, a forced
  rerun of a config that is already `ok`). `Results.trials` keeps one row per `cache_key`: the
  latest `ok` row if any exists (so a forced rerun wins and the Parquet file it overwrote
  matches it), else the latest failed one. N is unaffected: it counts distinct
  `(code_hash, params)`.
- **Ordering.** `Results.trials` is ordered by `run_id`, then `grid_pos`, then `trial_id`
  (null `run_id` counts as 0, null `grid_pos` falls back to `trial_id`), not by completion
  order. Completion order depends on `n_jobs`; this ordering is what makes the running-best and
  SR0 curves reproducible.
- **N = distinct `(code_hash, params)` pairs, failed ones included.** It is computed over all
  rows in the ledger, across data hashes. Editing the strategy's logic changes `code_hash`, so it
  starts counting new trials; comment, whitespace and docstring edits do not. Rows from other
  data versions are excluded from `Results.trials` (and so from the Sharpe variance, clustering
  and PBO) but still count toward N.

Surprising behavior and known limits:

- `run_id` comes from a counter in `meta`, allocated under the write lock, so concurrent processes
  get distinct ids.
- Each `Study` object holds its own `data_hash` taken at construction. The CLI `report` command
  reopens a study without data and borrows the `data_hash` of the most recent ok trial.
- `periods_per_year` is stored per study, last run wins.

### Changing the ledger format

There is no migration code in format 1. A change to the schema bumps `SCHEMA_VERSION` in
`store/manifest.py`, and then needs a migration registry (`{from_version: callable}`, run in one
transaction, never on a read-only open) and a fixture ledger of the previous format in the tests.
New trial columns also go into `ROW_COLUMNS` in `store/schema.py`, are filled in `Study.run`, and are
documented in `docs/ledger-format.md` (a test compares the page with the real schema).

## Backends

All backends share one contract (`backends.base.Backend`): `run(fn, data, tasks, n_jobs=, timeout=)`
takes `tasks` as `[(index, params)]` and yields a `TrialOutcome(idx, returns, error, duration, kind)`
as each trial finishes. `kind` says how it ended: `ok`, `strategy` (the function raised or
returned something unusable), `timeout`, or `infra` (the worker was lost); `recording` maps it to
the ledger's `failure_kind` without reading the error text. A backend also declares `Capabilities`
(`supports_timeout`). Every backend calls
`backends.worker.evaluate` for the per-trial work, which converts array-likes to a float
`Series` and turns an exception, an empty result, NaN or inf into a failed trial with a message.

- **Local, serial.** With `n_jobs <= 1` or a single task, trials run in the calling process.
- **Local, process pool.** Otherwise a `ProcessPoolExecutor` of `min(n_jobs, len(tasks))`
  workers, initialised once with the cloudpickled strategy and data. `n_jobs=-1` (or `None`) means
  `os.cpu_count()`; `0` and values below -1 raise `ValueError` (one shared `resolve_n_jobs`). Pending futures are cancelled when the generator is closed.
- **Local, timeout workers.** With `timeout=` set, `run_with_timeout` uses its own `spawn`ed
  processes connected by pipes, because a stuck pool worker cannot be killed. A worker sends
  `"ready"` after loading the strategy and data; a trial's deadline starts when it is dispatched
  to a ready worker. On timeout the worker is killed and replaced and the trial is reported as
  failed with `timeout after Ns` (kind `timeout`). A worker that dies mid-trial is reported as
  `worker process died unexpectedly` (kind `infra`). `check_timeout` validates the value (positive finite
  number, not a bool).
- **Ray.** `run_ray` imports Ray lazily (error message points at `honestsweep[ray]`), reuses an
  already-initialised Ray or starts and shuts down its own, `ray.put`s the data once, and keeps at
  most `n_jobs` tasks in flight; `None` and `-1` mean a cluster-sized window, `max(8, 4 x CPUs)` from `ray.cluster_resources()` (8 if that call fails), re-read every 200 completions (the same 4 per worker, minimum 8 rule as the local pool window), so a large sweep is not submitted all at once. A task that raises at the Ray level
  (a lost worker) is reported as a failed trial of kind `infra`. `timeout=` with Ray raises `ValueError`. It has not been run on a
  multi-node cluster (see the [FAQ](faq.md)).

Strategies and data must be picklable with cloudpickle for any parallel path.

## Optuna adapter

`run(study, optuna_study, space, n_trials)` (in `honestsweep.adapters.optuna`) replaces the removed
`Study.run(space, sampler=..., n_trials=...)`. `space(trial)` returns a params dict. For each of the `n_trials` rounds the adapter calls `ask()`, builds the params,
runs that one config through `Study.run_proposed`, the public seam for optimizer adapters (so caching, failure isolation, hashing and
ledger writes are shared), passes the Optuna trial numbers into the inserted rows, and `tell`s Optuna
the stored per-period Sharpe (or FAIL). Limits: the Optuna study must maximize; only the local
backend with no timeout is allowed; trials run one at a time; a config already in the ledger is
cache-hit, creates no row, and gets no `optuna_trial` value. Adaptive search makes trials
dependent, so raw N overstates independent bets, which is why the effective N matters more there.

## Statistics module

`honestsweep.stats` is pure functions over arrays; it does not import `Study`, the ledger or
pandas-backed state, so you can call it on any returns you have:

```python
from honestsweep import stats
sr = stats.sharpe(returns)                       # per period, not annualized
p = stats.psr(sr, T=len(returns), skew=0.0, kurt=3.0)
```

Conventions: all Sharpe ratios are per period; kurtosis is non-excess (normal is 3);
`moments` uses biased estimators. `cscv` needs a `T x N` matrix, lowers `S` until blocks have
at least 2 rows, drops leftover rows from the end, and samples combinations (seeded) when there
are more than `max_combinations`. `effective_n_clustering` is a simplified ONC-style procedure
(k-means on correlation distance, silhouette-selected k), not the full published algorithm; see
the [FAQ](faq.md) and the [statistics page](statistics.md).

## Report and CLI

`Results.report(path)` calls `report.write_report`, which builds a single self-contained HTML
file: verdict and key values, the search-aware curve, Sharpe distribution, CSCV plots, cluster
heatmap, a heatmap when exactly two parameters vary, the best equity curve and a sortable table
of all current-data trials. Plotly.js is inlined once. It calls `honest()` itself, so it raises
if there are no ok trials.

The CLI (`src/honestsweep/cli.py`, entry point `honestsweep`) has three subcommands: `ls`
(studies under `$HONESTSWEEP_HOME`), `show <study>` (counts and the last 10 rows; its counts
come from the raw ledger, including other data versions) and `report <study> [-o FILE]`
(exits 1 with a message if there are no ok trials).

## Tests

Tests live in `tests/` and run with `python -m pytest -q`; `testpaths` is `tests` and the only
registered marker is `ray` (needs a real Ray install; `tests/test_ray_real.py` carries it and
skips when Ray is missing).

Test files are named for what they cover (`test_study*`, `test_stats_*`, `test_qa_hashing_grid.py`,
`test_timeout.py`, `test_ray_*`, `test_optuna_adapter.py`, `test_qa_report_cli.py`, ...); list `tests/`
for the current set. `tests/strategies.py` and `tests/qa_fixtures.py` hold strategy functions.

Strategies used in tests cannot be defined inside a test body if they are hashed or run in a
spawned worker: `inspect.getsource` and pickling need importable module-level functions.
Statistics changes are expected to come with known-value, property (hypothesis) and, where it
makes sense, simulation tests (see `CONTRIBUTING.md`).

## Where to add a new X

**A new statistic.** Put a pure function in the matching `src/honestsweep/stats/` module (or a new
one), export it from `stats/__init__.py` and its `__all__`, and document it in `docs/api.md` and
`docs/statistics.md`. Follow the per-period, non-excess-kurtosis conventions and decide how it
behaves on NaN or tiny input. To surface it in results, add a field to the `Honest` dataclass and
compute it in `analysis/evidence.py` (`compute_evidence`; keep it `None` when its minimum data requirements are not met),
then show it in the `kv` list in `report`. Add known-value tests and a hypothesis property test.

**A new backend.** Write a class in `src/honestsweep/backends/` that satisfies the `Backend`
protocol: `name`, `capabilities` and a generator `run(fn, data, tasks, *, n_jobs,
timeout) -> Iterator[TrialOutcome]`. Call `evaluate` for the per-trial work so failure handling is
identical, give each outcome the right `kind`, never touch the ledger, and
clean up in a `finally` (the caller calls `.close()` on the generator when a run is interrupted).
Import heavy optional dependencies lazily with a helpful error. Register the name in
`get_backend` (and `BACKEND_NAMES`); `Study.run` rejects a `timeout` for a backend whose
`capabilities.supports_timeout` is false. Add it as an
optional extra in `pyproject.toml` (new dependencies need maintainer agreement). Test against a
fake of the library as `tests/test_ray_backend.py` does, and mark real-library tests so they skip
when it is absent.

**A new CLI command.** Add a `sub.add_parser(...)` in `main()` in `src/honestsweep/cli.py` and a
branch that returns an int exit code. `main(argv)` takes an argument list, so test it by calling
it directly and capturing output (see `tests/test_qa_report_cli.py`). Document it in the guide.

**A new ledger column.** See [Changing the ledger format](#changing-the-ledger-format).

**A new search adapter.** Follow `adapters/optuna.py`: a function that takes the `Study` and drives
`Study.run([params], n_jobs=1)` per proposal so you inherit caching and hashing, and import the
library lazily. `Study.run` has no adapter hook.
