# API reference

Hand-written reference for the public API. Everything here is importable from `honestsweep`, `honestsweep.errors`,
`honestsweep.diagnostics` or `honestsweep.stats`.

`honestsweep.__version__` is the installed version string (`"0.4.0"`).

## `honestsweep.Study`

```python
Study(name: str, data=None, root: str | Path | None = None)
```

A named collection of trials. `data` is the DataFrame, Series or array handed to the strategy.
`root` overrides the storage folder (default `$HONESTSWEEP_HOME/<name>`, else `./.honestsweep/<name>`).
Without `root`, `name` must be a plain folder name.

### `Study.open(name, data=None, root=None) -> Study`
Class method. Reopens an existing study; raises `StudyNotFoundError` (a `FileNotFoundError`) if there is no ledger.

### `Study.strategy(fn=None, *, depends_on=None, ignore_captures=None)`
Decorator (or plain call) that registers the strategy `fn(data, **params) -> pd.Series` and
computes its code hash at once. The hash covers the normalized source, closure variables, default
arguments, the functions the strategy calls (recursively) and the simple module-level constants it
reads. `depends_on` is a list of extra functions, for ones reached dynamically (a registry,
`getattr`). `ignore_captures` is a list of the strategy's own closure, default or global names left out of
the hash (a logger, a lock); a name that matches none is an `IdentityError`; `"function.name"` reaches a helper's or decorator's variable. Decorator layers
(`functools.wraps` wrappers) and project classes are hashed too; see
[concepts](concepts.md#decorators-classes-and-module-level-values). Raises `StrategySourceError` if the source cannot be read and `UnstableCaptureError` if a
captured value has no stable hash (see [`honestsweep.identity`](#honestsweepidentity)). Returns
the function unchanged.

### `Study.code_hash`, `Study.data_hash`, `Study.strategy_source`, `Study.trial_key(params)`
Read-only identity of the study: `code_hash` is the registered strategy's `v1-...` id (`None`
before registration), `data_hash` the data's (`None` without data), `strategy_source` its
normalized source text (also stored in the ledger's `code_versions` table). `trial_key(params)`
returns the `TrialKey` of one configuration, whose `.cache_key` names its ledger row and returns
file; it raises `StrategyNotRegisteredError` or `MissingDataError` when either is missing, and
`UnstableParamError` for a parameter value without a stable form.

### `Study.run(grid, backend="local", n_jobs=None, periods_per_year=None, force=False, progress=None, timeout=None, ray_address=None) -> Results`

| Argument | Meaning |
|---|---|
| `grid` | dict of parameter name to values (Cartesian product), or a list of parameter dicts |
| `backend` | `"local"` or `"ray"` |
| `n_jobs` | worker processes: `None` or `-1` = all CPUs, a positive `N` = N workers, `1` = in-process. An integer always means what it says. `"auto"` (local backend, no `timeout`) runs the first 3 trials in-process, records them like any other, and starts the pool for the rest only if their median time projects a serial run of more than 1.4 s (twice the pool start cost); see [Backends](guide.md#backends). `0`, `-2` and other values raise `ValueError`. For Ray, a positive `N` is a hard cap on in-flight trials and `None`/`-1` mean a window of `max(8, 4 x cluster CPUs)`; `"auto"` is rejected there and with `timeout` |
| `periods_per_year` | annualization factor, a finite number > 0 (`ValueError` otherwise); inferred from the index frequency if `None` |
| `force` | rerun cached configurations (never adds to N; the latest result replaces the stored one) |
| `progress` | `None` (default): show the tqdm bar only when stderr is a TTY or notebook; `True`/`False` force it. `HONESTSWEEP_PROGRESS=0/1` applies when `None`. The bar goes to stderr |
| `timeout` | per-trial limit in seconds; local backend only |
| `ray_address` | address of an existing Ray cluster |

Raises `RuntimeError` if no strategy is registered or the study has no data, and `ValueError` for
an unknown backend or an unsupported option combination (`timeout=` with `backend="ray"`).
`sampler=` and `n_trials=` were removed: they raise `TypeError` naming `honestsweep.adapters.optuna.run`, below.

### `honestsweep.adapters.optuna.run(study, optuna_study, space, n_trials, *, periods_per_year=None, force=False, progress=None, n_jobs=None, timeout=None) -> Results`

Adaptive search (`pip install "honestsweep[optuna]"`): Optuna proposes configurations and the
study runs, caches and logs each one, so the trial count and the deflation statistics stay correct.
This replaces `Study.run(space, sampler=optuna_study, n_trials=N)`.

| Argument | Meaning |
|---|---|
| `study` | the `Study`, with a strategy registered and data |
| `optuna_study` | an Optuna study with `direction="maximize"` (the objective is per-period Sharpe) |
| `space` | a function `space(trial) -> dict` that calls `trial.suggest_*` and returns the strategy parameters |
| `n_trials` | the number of ask/tell rounds, a positive int |
| `n_jobs` | the batch size of parallel ask-and-tell; `None` means 1 (sequential), `-1` all CPUs |
| `timeout` | per-trial limit in seconds |

`periods_per_year`, `force` and `progress` mean the same as in `Study.run`. There is no `backend=`:
the adapter always uses the local backend. It runs each batch of proposals through
`Study.run_proposed(configs, *, n_jobs, periods_per_year, force, progress, timeout, optuna_trials, new_snapshot)`,
the supported entry point for any optimizer adapter: it runs an explicit list of configs exactly like
`run` does and stores `optuna_trials[cache_key]` in the row's `optuna_trial` column. `run_optuna` is a
deprecated alias of `run` (it emits `DeprecationWarning` and will be removed in the next release).

### `Study.trials() -> pd.DataFrame`
The full ledger, one row per recorded run, in recorded order: failed trials and trials of earlier
code versions included. Columns include `code_hash`, `params` (canonical JSON string), `status`,
`error`, `duration`, `honestsweep_version`, `run_id` and `grid_pos`. Empty study: empty frame
with the same columns.

### `Study.results() -> Results`
The `Results` view for the registered strategy and current data, built from the cache without
running anything. Uses the stored `periods_per_year`. Raises `RuntimeError` if no strategy is
registered or the study has no data, and `ValueError` if no successful trial is cached for the
current code and data.

### `Study.honest(S=16, seed=0) -> Honest`
Shortcut for `study.results().honest(S=S, seed=seed)`; same errors as `results()`.

### `Study.add_external_trials(n, reason) -> int`
Record that `n` more trials were run elsewhere; they count toward N in `honest()` and the report. `n` must be a positive int and `reason` a non-empty string. Cumulative and permanent (not removed by `reset`); returns the new total. `Study.external_trials()` lists the entries.

### `Study.annotate(cache_key_or_params, note, tags=None) -> str`
Attach a note and optional tags to an existing trial, by `cache_key` or params dict. Stored separately; trial rows are never changed. `Study.annotations()` lists them.

### `Study.reset(confirm=False) -> Path`
Starts the study over without deleting anything: moves the whole study folder to `<study>.reset-<timestamp>` (next to it) and starts a new, empty one; returns the path of the old folder. Declared external trials, annotations and the event log are carried over; a `study reset` event is logged. Requires `confirm=True`. A handle that was open on the old folder is refused at its next write (`LedgerError`: reset or moved while open); do not reset while other processes use the study.

### `Study.close()`
Closes the ledger's database connection (safe to call twice). `Study` is also a context manager: `with Study("x", data=data) as study:` closes it on exit. A closed study cannot be used; reopen it with `Study.open`.

## `honestsweep.results.Results`

Returned by `Study.run`. A view of the study's trials on the current data.

| Member | Description |
|---|---|
| `trials` | DataFrame of trials deduplicated by cache key, in run order, with `sharpe_annualized` |
| `all_trials` | the raw ledger |
| `data_hash` | the data hash whose trials are shown: the study's own, or the value passed as `Results(study, ppy, data_hash=...)` (the CLI passes the latest recorded one) |
| `ok()` | successful trials only |
| `returns_matrix()` | T x N DataFrame of the successful trials' returns on their common index |
| `best()` | dict: `params`, `sharpe`, `sharpe_annualized`, `cache_key`, `trial_id` |
| `best_returns()` | the best configuration's returns |
| `evidence(S=16, seed=0)` | the measured numbers as a frozen `Evidence`, computed once from one ledger `snapshot()` (cached until the ledger changes) |
| `honest(S=16, seed=0, policy=...)` | an `Honest` summary: the `Evidence` plus the policy's `Verdict` (default policy `threshold` v1; cached until the ledger changes) |
| `robustness(*, neighbourhood="axial", include_adaptive=False, scale=None)` | a frozen `Robustness`: how the best configuration's Sharpe falls away when its parameters move one step. A diagnostic only: not in `honest()`, never changes a number. Memoised on the snapshot by its options; raises `NoSuccessfulTrialsError` only when no trial succeeded. See [`honestsweep.analysis`](#honestsweepanalysis) and [How the statistics work](statistics.md#parameter-robustness) |
| `suggest(*, min_coverage=0.5, max_sharpe_loss=0.25, neighbourhood="axial", include_adaptive=False, S=16, seed=0)` | a frozen `Suggestion`: the configuration, among those that already ran, whose neighbourhood has the highest mean Sharpe, with reasons. **A selection, not a result**: in-sample, chosen from the N trials `honest()` counts, with no PSR or DSR of its own; `sweep_verdict` is the sweep's verdict, unchanged. It changes no number, adds no trial and writes nothing. A sweep that does not survive deflation still returns a pick, with the `suggest.sweep_not_surviving` caution. Memoised on the snapshot by its options; raises `NoSuccessfulTrialsError` only when no trial succeeded. The rule is in [How the statistics work](statistics.md#suggest-a-selection-among-trials-already-run) |
| `snapshot()` | the immutable `Snapshot` (ledger table, current-data trials, external count) everything above reads; the ledger table is loaded once and each returns file at most once |
| `n_trials()` | N, the one definition: distinct (code hash, params) ever run plus external trials |
| `report(path="report.html")` | writes the HTML report and returns its absolute path; if all trials failed, a failures-only page; raises `AnalysisError` (a `ValueError`) if there are no trials |

## `honestsweep.results.Honest`

A dataclass, the flat compatible view of an `Evidence` and a `Verdict`; `str(h)` is `h.verdict`,
`h.survives` is the structured yes/no, `h.to_dict()` returns a deep-copied dict (plus `verdict_status` and
`policy`).

| Field | Type | Meaning |
|---|---|---|
| `best_params` | dict | winning configuration |
| `best_sharpe`, `best_sharpe_ann` | float | per-period and annualized Sharpe |
| `n_trials_raw` | int | distinct (code hash, params) pairs ever run, failures included, plus external trials |
| `n_trials_ok` | int | successful trials on the current data |
| `n_trials_external` | int | trials recorded with `Study.add_external_trials`; already included in `n_trials_raw` (default 0) |
| `n_data_windows` | int | most distinct data hashes seen for any one (code hash, params); 1 if none repeated. N does not grow with it |
| `n_trials_multi_window` | int | (code hash, params) pairs run on more than one data hash; `honest()` warns and flags when above 0 |
| `n_trials_effective` | float or None | clusters of similar trials; `None` if fewer than 3 trials or 10 rows |
| `n_trials_effective_simple` | float or None | simple fallback (Bailey and López de Prado 2014, App. A.3) |
| `var_sharpe` | float | variance of trial Sharpes (raw-N SR0) |
| `psr` | float | PSR against 0 |
| `dsr_raw_n`, `dsr_effective_n` | float, float or None | deflated Sharpe ratio; `dsr_raw_n` drives the verdict, `dsr_effective_n` is a diagnostic only and can pass pure noise |
| `pbo` | float or None | probability of backtest overfitting; `None` if fewer than 2 trials |
| `mintrl_periods`, `mintrl_years` | float | minimum track record length |
| `best_autocorr_lag1`, `best_autocorr_vif` | float or None | lag-1 autocorrelation and 20-lag variance-inflation factor of the best trial's returns (`None` where undefined, e.g. too few observations) |
| `autocorr_warning` | bool | true when the VIF is above 2; adds an `autocorr.high` diagnostic; does not change the verdict (default `False`) |
| `verdict` | str | one-line summary, rendered from `verdict_result`; do not parse it |
| `verdict_result` | `Verdict` or None | structured verdict: `status` (`VerdictStatus`: `survives`, `likely_overfit`, `undefined`), `reasons` (diagnostic codes), `policy`, `policy_version`, `survives` |
| `evidence` | `Evidence` or None | the frozen measurements this view was built from |
| `diagnostics` | list[`Diagnostic`] | every caution and warning behind the verdict, each with a stable `code` (see [`honestsweep.diagnostics`](#honestsweepdiagnostics)); default `[]` |
| `flags` | list[str] (property) | the `message` of each entry of `diagnostics`; derived, kept for one release |

A hand-built `Honest` (constructed without `verdict_result`) has `survives == False`, and `to_dict()` omits `verdict_status` and `policy`.

### `honestsweep.analysis`

`Snapshot` (one read of the ledger) -> `Evidence` (frozen dataclass of raw N, effective N, Sharpe
statistics, raw-N and effective-N DSR, PBO, MinTRL, autocorrelation measure, data-window info and the
measurement diagnostics; `compute_evidence`) -> `Verdict` (`status`, `reasons`, `policy`, `policy_version`)
decided by a `Policy`. `ThresholdPolicyV1` is the only policy and `DEFAULT_POLICY`; its two thresholds are
`DSR_MIN = 0.95` and `PBO_MAX = 0.5`. `render_verdict` is the one place verdict text is written;
`n_trials` is the one definition of N. `Evidence.best_params` is a read-only mapping (`thaw` gives a mutable copy); `Honest.best_params` is a plain dict. `Results.honest(S, seed, policy)` caches per policy object, so two different policies never share an entry; changing `Results.ppy` rebuilds the snapshot.

**Robustness.** `compute_robustness(snapshot, neighbourhood=, include_adaptive=, scale=)` (what `Results.robustness`
calls) returns a frozen `Robustness`: `mode` (`"lattice"`, `"scatter"` or `"none"`), `code_hash`, `best_cache_key`,
`best_sharpe_ann`, `axes` (a tuple of `AxisResult`), `plateau_score`, `median_retention`, `worst_retention`, `n_slots`,
`n_found`, `radius` (scatter), `include_adaptive`, `thresholds_version`, `options` (the forking-path record),
`diagnostics` (the six `robust.*` codes, never copied into `Honest`), and `n_scoped`, `n_adaptive_included`,
`n_adaptive_excluded`, `n_off_lattice`, `best_is_overall_best`. An `AxisResult` has `name`, `kind` (`"ordered"` or `"categorical"`),
`values`, `best_index`, `lo` and `hi` (`NeighbourPoint`: `cache_key`, `value`, `sharpe_ann`, `drop`, `z`), `at_edge`,
`level_best` (categorical: level to best annualised Sharpe at that level) and `n_slots`, `n_found`. Methods:
`to_frame()` (one row per axis and side), `profile(name)` (Sharpe along one axis, others held at the best's values),
`surface(x, y)` (a pivot of the slice through the best; not the report heatmap's max-projection) and `to_dict()`
(JSON-ready). The thresholds are `ROBUSTNESS_V1`, a `RobustnessThresholds(version=1, spike_worst=0.5, spike_median=0.8, ...)`
kept apart from the verdict policy. `neighbourhood="full"` needs at most 3 ordered parameters and raises a
`UsageError` beyond that.

**Suggestion.** `compute_suggestion(snapshot, evidence, verdict, min_coverage=, max_sharpe_loss=, neighbourhood=, include_adaptive=, S=, seed=)`
(what `Results.suggest` calls) returns a frozen `Suggestion`: `params` (read-only), `cache_key`, `is_argmax`, `sharpe_ann` (the
pick's own in-sample Sharpe), `smoothed_sharpe_ann`, `retention_of_best` (None when the best Sharpe is not positive),
`rank_by_sharpe`, `steps_from_best` (ordered parameter to index steps from the argmax), `n_neighbours`, `selected_from_n`
(raw N as `honest()` counts it, external trials included), `selected_from_n_effective`, `sweep_verdict` (the default
policy's `Verdict`, unchanged), `mode`, `reasons`, `options` (the forking-path record), `diagnostics` (the three
`suggest.*` codes plus the `robust.scope`, `robust.adaptive` and `robust.not_applicable` ones that apply) and
`independent`, always `False`. It has no `psr`, `dsr` or `survives`; to put a number on the pick, take
`results.snapshot().returns(pick.cache_key)` knowing it is in-sample and selected, and test it on new data. `to_dict()` is JSON-ready.

## `honestsweep.identity`

What makes two trials the same trial (hash scheme v1; see [the ledger format](ledger-format.md#hash-scheme-v1)).
Pure functions, no I/O. Every id is prefixed `v1-`.

| Name | Meaning |
|---|---|
| `HASH_SCHEME`, `PREFIX` | the scheme number (1) and the `"v1-"` prefix of every id |
| `canonical_params(params) -> str` | canonical JSON of a params dict (algorithm p1); raises `UnstableParamError` for a value with no stable form. Used by the cache key and by grid de-duplication |
| `code_id(fn, depends_on=None, ignore_captures=())` | the `code_hash` of a function (algorithm c1) |
| `strategy_identity(fn, depends_on=None, ignore_captures=(), *, source_cache=None)` | a `StrategyIdentity` with `.code_id`, the normalized `.source` and `.uncaptured` (globals read but not hashed). Pass the same `source_cache` dict on later calls to keep the source read the first time |
| `data_id(data)` | the `data_hash` of a DataFrame, Series, array or dict/list of them (algorithm d1); `"v1-none"` for `None`; raises `IdentityError` for an unsupported type |
| `cache_key(code_id, data_id, params)` | the cache key of one trial; `params` is a dict or its canonical text |
| `trial_key(code_id, data_id, params) -> TrialKey` | `TrialKey(scheme, code_id, data_id, params_json, cache_key)` |
| `trial_identity(fn, data, params, *, depends_on=None, ignore_captures=())` | all of the above from scratch, for tooling and tests |
| `canonical_value(value)` | canonical JSON of one value |

## `honestsweep.store`

The storage layer. `Study`, `Results`, the Optuna adapter and the CLI use it only through the `Store`
protocol (no SQL, no file paths); `Study.ledger` is the open store. One implementation ships,
`SqliteParquetStore`, also importable as `Ledger`: see [the ledger format](ledger-format.md). 0.5.0 adds two methods to `Store`, `add_proposal` and `proposals`: third-party stores must implement them (a store without them fails with `AttributeError` only when a proposal is recorded or listed).

| Name | Meaning |
|---|---|
| `Store` | the protocol: what a storage backend must provide |
| `Ledger(root)` | opens (or creates) the study folder `root`. Refuses a folder that is not format 1 (`LedgerVersionError`, `LedgerCorruptError`), waits at most 60 s for a lock (`LedgerBusyError`), and raises `LedgerLostHistoryError` for returns files without rows |
| `Ledger.close()`, `Ledger.closed` | close the connection (safe twice); the context-manager form `with Ledger(root) as led:` closes it too |
| `Ledger.readonly` | `True` when the study folder or database is not writable; the ledger is then opened for reading only (SQLite `immutable=1`) and writing raises `LedgerReadOnlyError` (a `PermissionError`) |
| `Ledger.diagnostics` | `Diagnostic`s found at open; today `store.network_fs` |
| `Ledger.add(row, returns=None, replace=False)` | records one trial (the Parquet file first, then the row); keeps one `ok` row per `cache_key` unless `replace=True` (used by `force=True`; the latest `ok` row wins). Rows are never updated or deleted |
| `Ledger.has_ok(cache_key)`, `Ledger.has_ok_many(cache_keys)` | cache hits: an `ok` row whose returns file passes `returns_file_ok`; the second does one query for many keys |
| `Ledger.returns_file_ok(cache_key, n_obs, sha256=None)` | `True` if the Parquet file for `cache_key` exists, has a `returns` column and as many rows as the ledger records; a failing file is re-run by `Study.run` rather than treated as a hit |
| `Ledger.load_returns(cache_key)` | the returns of a trial, checked against the SHA-256 and row count its row recorded (`LedgerCorruptError` if the file changed) |
| `Ledger.verify()` | an `IntegrityReport` (`.ok`, `.checked`, `.problems`, `.orphans`): every trial's newest `ok` row against its returns file |
| `Ledger.prune(orphans=False, superseded=False, min_age=3600.0, apply=False, delete=False)` | a `PruneReport`: move (or with `delete=True` delete) returns files `verify()` lists as orphan or superseded, to `returns-pruned/<UTC timestamp>/`. A dry run by default; `apply=True` needs a category named; files younger than `min_age` seconds, and any file the newest `ok` row of a cache key refers to, are never touched; refuses a ledger with no rows. No row changes; one `events` row records it |
| `Store.prune(...)` | `prune` is a method of the `Store` protocol since 0.5.0: a third-party store must implement it (it may raise `NotImplementedError`, and then `honestsweep prune` fails for that store) |
| `Ledger.count_trials(external=False)`, `Ledger.count_rows()` | N (distinct `(code_hash, params)`, plus external trials if asked) and the number of rows |
| `Ledger.has_ok_rows(code_hash, data_hash)` | whether any `ok` row exists for that code and data (an `EXISTS` query, no table load) |
| `Ledger.add_code_version(code_hash, source)`, `Ledger.code_versions()` | record (once per `code_hash`) and list the normalized strategy source kept in the `code_versions` table |
| `Ledger.add_proposal(kind, basis, configs, options=None, run_id=None)`, `Ledger.proposals()` | record (append-only) and list proposals, the `proposals` table added in 0.5.0: created in the write transaction of the first proposal for a 0.4.x ledger, never on open; `proposals()` is an empty frame where the table is absent |
| `Ledger.reset()` | what `Study.reset(confirm=True)` calls: moves the study folder aside; returns the folder the old history was moved to (`<study>.reset-<timestamp>`) |

## `honestsweep.errors`

Every failure honestsweep raises on purpose is a `HonestSweepError`, so `except HonestSweepError`
catches them all. Exceptions raised by your strategy are not wrapped: they are stored as text on
the failed trial. For one release each class below also inherits the builtin it replaced, so
existing `except ValueError` (or `KeyError`, `RuntimeError`, `FileNotFoundError`, ...) clauses keep
working; catch the honestsweep class, the builtin base will be dropped.

| Class | Also a | Raised for | CLI exit |
|---|---|---|---|
| `HonestSweepError` | `Exception` | base of all below (an unclassified one exits 1) | 1 |
| `UsageError` | `ValueError` | a bad argument or call order: invalid study name, `periods_per_year`, `timeout`, `n_jobs`, `backend`, `reset()` without `confirm=True`, ambiguous trial params | 2 |
| `UsageTypeError` | `UsageError`, `TypeError` | an argument of the wrong type (`n`, `tags`, a trial reference) | 2 |
| `StrategyNotRegisteredError` | `UsageError`, `RuntimeError` | `run()` or `results()` before `@study.strategy` | 2 |
| `MissingDataError` | `UsageError`, `RuntimeError` | the call needs `data=...` and the study has none | 2 |
| `UnknownTrialError` | `UsageError`, `KeyError` | `annotate()` with a cache_key or params that match no trial | 2 |
| `StudyNotFoundError` | `FileNotFoundError` | `Study.open` of a study that does not exist | 1 |
| `IdentityError` | `ValueError` | a strategy, params or data that cannot be hashed stably | 1 |
| `StrategySourceError` | `IdentityError` | the strategy's source cannot be read | 1 |
| `UnstableParamError` | `IdentityError` | a param value with no stable canonical form (an arbitrary object, a function, a DataFrame), named by path and type | 1 |
| `UnstableCaptureError` | `IdentityError` | a closure variable or default argument of the strategy that has no stable hash | 1 |
| `LedgerError` | `RuntimeError` | base of the ledger errors | 1 |
| `LedgerLostHistoryError` | `LedgerError` | the ledger has no rows although `manifest.json` says the study recorded trials | 1 |
| `LedgerVersionError` | `LedgerError` | the ledger is a newer format than this honestsweep reads, or a pre-0.3.0 ledger (`PRAGMA user_version` 0), which is refused, not migrated | 1 |
| `LedgerBusyError` | `LedgerError` | another process held the ledger's write lock for longer than 30 s (60 s when opening) | 1 |
| `LedgerReadOnlyError` | `LedgerError`, `PermissionError` | writing to read-only storage, or a read-only open with an unmerged `-wal` file | 1 |
| `LedgerCorruptError` | `LedgerError`, `ValueError` | an unusable cache_key, a corrupt `periods_per_year`, a missing `manifest.json` or table, a file that is not a SQLite database, or a returns file that no longer matches its recorded checksum or length | 1 |
| `ExecutionError` | | base of the backend errors | 1 |
| `WorkerPoolError` | `ExecutionError`, `RuntimeError` | the worker pool died or could not start | 1 |
| `BackendUnavailableError` | `ExecutionError`, `ImportError` | the `ray` backend or the Optuna adapter without its package installed | 1 |
| `AnalysisError` | `ValueError` | nothing to analyse or report on | 1 |
| `NoSuccessfulTrialsError` | `AnalysisError` | `honest()`, `best()` and friends when no trial succeeded | 1 |

`exit_code_for(exc)` returns the status the `honestsweep` command exits with for an exception; the
CLI reads it from the class (`exit_code`), so a new error class needs no change in `cli.py`.

## `honestsweep.diagnostics`

Everything honestsweep tells you about a result is a `Diagnostic(code, severity, message, details)`:
a frozen record with a stable `code`, a `severity`, one `message` and a `details` mapping.
`Honest.diagnostics` lists them, `Honest.flags` is their messages, the report, `honestsweep show`
and Python warnings render the same record, so one condition reads the same everywhere.

Severity decides where it appears: `warning` is also a Python `UserWarning` (shown once, see below),
`caution` and `info` only appear in `Honest.diagnostics`, the report and `honestsweep show`. A
warning never changes a statistic or the verdict.

| Code | Severity | Meaning | `details` keys |
|---|---|---|---|
| `env.mismatch` | warning | the ledger was written under a different Python minor or pandas major. Identities do not depend on these, so cached trials are reused, but their stored returns came from the old environment. Warned once per process when the study is opened | `differences` |
| `keys.invalid_skipped` | warning | ledger rows with an unsafe `cache_key` were left out of the results (they still count toward N). Warned once per key per `Results` | `rows`, `keys` |
| `windows.multi` | warning | the same trials were run on several data hashes; N does not grow with data windows. Warned once per `Study` object | `n_windows`, `n_pairs` |
| `autocorr.high` | caution | the best trial's returns are autocorrelated (20-lag VIF above 2), so PSR and DSR are probably overconfident | `lag1`, `vif`, `threshold` |
| `stats.undefined` | caution | the deflated Sharpe probability or PBO is NaN | |
| `dsr.below_threshold` | caution | raw-N deflated Sharpe probability below 0.95 | `dsr`, `n`, `threshold` |
| `dsr.effective_diagnostic` | info | the effective-N figure passes while the raw-N one does not (diagnostic only) | `dsr_effective_n` |
| `pbo.high` | caution | probability of backtest overfitting above 0.5 | `pbo`, `threshold` |
| `n.few_trials` | caution | fewer than 20 successful trials, statistics are rough | `n_ok` |
| `n.external` | info | external trials count toward raw N only | `n` |
| `identity.uncaptured_global` | caution | the strategy reads module-level names that are not part of its `code_hash` (lists, dicts, sets, objects, project modules): changing them does not make a new trial | `names` |
| `store.network_fs` | warning | the study folder is on a network filesystem: the ledger uses a rollback journal and is for one machine at a time | `fs_type`, `path` |
| `robust.spike` | caution | `Results.robustness()` only: the best configuration's neighbours keep little of its Sharpe (worst retention below 0.5 or median below 0.8, lattice mode, at least 2 neighbours). Describes the sample surface; not a test | `worst_retention`, `median_retention`, `n_found`, `spike_worst`, `spike_median` |
| `robust.edge` | info | `Results.robustness()` only: the best sits at the first or last value of an ordered parameter, so the optimum may lie outside the grid | `axes` |
| `robust.thin` | info | `Results.robustness()` only: fewer than half of the neighbour slots have a usable trial, or (scatter) the neighbourhood is wider than 0.25 of an axis range | `n_found`, `n_slots`, `radius`, `radius_max`, `n_failed` |
| `robust.adaptive` | caution | `Results.robustness()` only: adaptively chosen trials (Optuna) are in the neighbourhood, so one step is not the same size everywhere | `n_adaptive`, `n_scoped`, `reason` |
| `robust.scope` | info | `Results.robustness()` only: other code versions exist; only the best's was used | `n_other_versions`, `n_other_trials` |
| `robust.not_applicable` | info | `Results.robustness()` only: no ordered parameter or fewer than 6 trials (mode `none`), or the best Sharpe is not above 1e-9 per period | `reason` |
| `identity.capture_drift` | warning | the strategy changed something it captures while a run executed (a memoize cache, a counter). The run's trials are recorded and returned, under the identity taken before the run; the next `run()` would see a different identity and rerun everything. The message names the variable and gives the exact `ignore_captures=[...]` | `names`, `ignore_captures` |
| `suggest.sweep_not_surviving` | caution | `Results.suggest()` only: the sweep the pick was selected from does not survive deflation (`likely_overfit` or `undefined`), so the pick describes where the in-sample surface is highest and nothing more | `verdict_status`, `selected_from_n` |
| `suggest.is_edge` | info | `Results.suggest()` only: the pick sits at the first or last value of an ordered parameter; extend the grid first | `axes` |
| `suggest.low_coverage` | info | `Results.suggest()` only: fewer than 3 configurations had enough neighbours to smooth, or none qualified (the pick is then the highest-Sharpe configuration itself); counted before the `max_sharpe_loss` bound | `n_covered`, `reason` |
| `run.pool_overhead` | info | a run on the local process pool took longer than the serial estimate (the trials' measured times plus the time spent recording them) and the median trial took under 1 ms: `n_jobs=N` was probably slower than `n_jobs=1`. Measured facts only, timing is machine dependent, so it is never a warning, never changes a number and is not part of `honest()`; read it from `Study.run_diagnostics` (it is also written to the ledger's event log). Not raised for `n_jobs="auto"` or a `timeout` run | `n_jobs`, `median_trial_s`, `wall_s`, `serial_estimate_s`, `n_trials` |

| Name | Meaning |
|---|---|
| `Diagnostic` | the record; `str(d)` is `d.message`, `d.to_dict()` is JSON-ready (`show --json` lists them under `diagnostics`) |
| `CODES` | dict of every code to `(severity, docs hint)` |
| `Channel` | collects diagnostics; `emit(d, once=..., scope=..., context=..., stacklevel=2)` also raises a `UserWarning` for a `warning`-severity one, `collect(d)` only records it |
| `render_warning(d, context="")`, `render_cli(d)` | the Python-warning text and the `honestsweep show` line |
| `reset_seen()` | forget which once-per-process warnings were already shown |
| `env_mismatch`, `invalid_keys`, `data_windows`, `autocorr_high`, `stats_undefined`, `dsr_below_threshold`, `dsr_effective_diagnostic`, `pbo_high`, `few_trials`, `external_trials`, `uncaptured_globals`, `capture_drift`, `network_fs`, `pool_overhead` | the builders: the one place each code's message is written, `robust_spike`, `robust_edge`, `robust_thin`, `robust_adaptive`, `robust_scope`, `robust_not_applicable`, `suggest_sweep_not_surviving`, `suggest_is_edge`, `suggest_low_coverage` |

## `honestsweep.stats`

Pure functions, per-period Sharpe throughout. Kurtosis arguments are **not** excess kurtosis.

| Function | Description |
|---|---|
| `sharpe(returns)` | mean / std (ddof = 1); NaN for fewer than 2 observations, 0.0 for zero volatility |
| `moments(returns)` | `(skewness, kurtosis)` with biased estimators and non-excess kurtosis |
| `psr(sr, T, skew, kurt, sr_benchmark=0.0, se_model=...)` | probabilistic Sharpe ratio; `se_model` is a `SharpeSE` (default `IIDSharpeSE`) |
| `SharpeSE`, `IIDSharpeSE` | protocol for the standard error of a Sharpe estimate, and its iid implementation (the only one in 0.3.0) |
| `expected_max_sharpe(n_trials, var_sharpe)` | SR0, the expected maximum Sharpe of `n_trials` unskilled trials |
| `dsr(sr, T, skew, kurt, n_trials, var_sharpe, se_model=...)` | deflated Sharpe ratio, `psr(..., sr_benchmark=SR0)` |
| `mintrl(sr, skew, kurt, sr_benchmark=0.0, alpha=0.05)` | minimum track record length in periods |
| `autocorr_vif(returns, lags=20)` | variance-inflation factor of the mean from serial correlation (Bartlett weights, clipped to at least 1; NaN if fewer than `lags + 2` finite values) |
| `lag1_autocorr(returns)` | lag-1 sample autocorrelation (NaN for fewer than 3 values or zero variance) |
| `running_curve(sharpes_in_order, var_sharpe_fn_or_value=None)` | `(running_best, running_SR0)` arrays; `None` uses the expanding variance |
| `cscv(returns_df, S=16, max_combinations=5000, seed=0)` | returns a `CSCVResult` (also exported) with `pbo`, `logits`, `is_sharpe`, `oos_sharpe`, `n_combinations`, `S` |
| `effective_n_clustering(returns_df, max_trials=2000, seed=0)` | `(n_clusters, labels, order)` |
| `cluster_representatives(returns_df, labels)` | equal-weight mean return series per cluster |
| `effective_n_fallback(corr_matrix_or_returns_df)` | simple estimate (Bailey and López de Prado 2014, App. A.3) |

```python
import numpy as np
from honestsweep import stats as st

sr, T = 0.09, 1000
st.psr(sr, T, skew=0.0, kurt=3.0)                         # vs a zero benchmark
sr0 = st.expected_max_sharpe(n_trials=240, var_sharpe=0.0004)
st.dsr(sr, T, 0.0, 3.0, n_trials=240, var_sharpe=0.0004)  # = psr(..., sr_benchmark=sr0)
```

## Command line

```text
honestsweep ls
honestsweep show <study> [--json]
honestsweep export <study> [--format csv|json] [--out FILE]
honestsweep verify <study> [--json]
honestsweep prune <study> [--orphans] [--superseded] [--min-age 1h] [--apply] [--delete] [--json]
honestsweep report <study> [-o report.html]
```

`verify` wraps `Ledger.verify()` (`IntegrityReport`): exit 0 when clean, 1 when a returns file is
missing, unreadable, the wrong length or fails its checksum; orphan and superseded files are listed
as information only. `prune` needs `--i-know-writers-are-stopped` for a `--min-age` below 60 seconds. `prune` wraps `Ledger.prune()` (`PruneReport`) and is a dry run unless `--apply`.
See the [guide](guide.md#cli) for the output and the exit codes.
