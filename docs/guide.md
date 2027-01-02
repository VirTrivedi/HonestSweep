# User guide

## Study

A `Study` is a named folder holding a ledger (SQLite) and one Parquet file of per-period
returns for every successful trial.

```python
import honestsweep as hs

study = hs.Study("momentum", data=prices)          # default location: ./.honestsweep/momentum/
study = hs.Study("momentum", data=prices, root="runs/momentum")   # explicit folder
study = hs.Study.open("momentum")                  # reopen an existing study (no data needed to inspect)
```

The root folder is `$HONESTSWEEP_HOME/<name>` if the `HONESTSWEEP_HOME` environment variable is set,
otherwise `./.honestsweep/<name>`. The folder can be committed or copied between machines. The
ledger is append-only in normal use. `study.reset(confirm=True)` wipes the trial history (and
logs that it did); it refuses to run without `confirm=True`.

`study.trials()` returns the full ledger as a DataFrame: one row per run, with the parameters
as canonical JSON, code and data hashes, status, error text, number of observations, Sharpe,
mean, standard deviation, skewness, kurtosis, timing, versions and hostname. It includes failed
trials and trials of earlier versions of your code (a different `code_hash`), in the order they
were recorded. `params` is a JSON string; `pd.json_normalize(t["params"].map(json.loads))`
flattens it into columns.

To get the statistics back in a later session without re-running anything, reopen the study,
register the same strategy and ask for the results:

```python
study = hs.Study.open("momentum", data=prices)
study.strategy(momentum)
study.honest()          # same as study.results().honest()
study.results().report("report.html")
```

`study.results()` reads the cache only. It raises `RuntimeError` if no strategy or no data is
set, and `ValueError` if nothing successful is cached for the current code and data.

## The strategy contract

A strategy is a function `fn(data, **params) -> pd.Series` of **per-period simple returns**,
indexed by timestamp. Register it with the decorator, then run a grid:

```python
@study.strategy
def momentum(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)      # shift: no look-ahead
    sig = sig.iloc[::hold].reindex(r.index).ffill()
    return (sig * r).dropna()

res = study.run({"lookback": range(5, 100, 5), "hold": [1, 5, 10]})
```

Rules:

- **Return a Series of finite numbers.** Returning NaNs, infinities or an empty series, raising
  an exception, or producing zero volatility marks the trial as failed. The sweep continues, the
  error is stored in the ledger, and the failed trial still counts toward N.
- **The function must be picklable for the process pool.** honestsweep ships the function and data
  to worker processes with cloudpickle, which handles most closures and lambdas that the
  standard `pickle` cannot. Top-level functions defined in a `.py` file are the safest choice.
  Functions that capture large or unpicklable objects (open connections, locks, generators) will
  fail in workers; pass such things through `data` or load them inside the function.
- **The function source must be readable.** The code hash is computed from the source, so the
  function has to be defined in a file or a notebook cell (not `exec`'d strings). If the source
  cannot be found, `study.strategy` raises a `StrategySourceError` (a `ValueError`) that says so;
  a lambda whose source fragment does not parse is hashed as its whitespace-collapsed text.
- **Seeds are parameters.** If your strategy is stochastic, pass a `seed` parameter and it is
  recorded with the trial. The strategy itself should be deterministic given its parameters.
- **Grids.** A dict is expanded as a Cartesian product of its values (scalars are a single
  value); a list of dicts is used as given. Duplicate configurations are removed.

Helper functions the strategy calls by name (at any depth) and the simple module-level constants
it reads (numbers, strings, tuples) are part of its hash, so editing them counts as a logic
change. Functions that are only reached dynamically (a registry, `getattr`) can be listed:

```python
@study.strategy(depends_on=[make_signal, clean])
def strat(data, lookback): ...
```

Closure cell values and default arguments of the strategy are part of the hash, so a factory that
builds `make(5)` and `make(7)` gives two different code hashes. Arrays and DataFrames are hashed by
content; an object with no stable hash (a model, a lock) raises `UnstableCaptureError`: pass it as
a parameter, build it inside the strategy, or exclude it with
`@study.strategy(ignore_captures=["name"])`.

## What counts as a trial

A **trial** is a distinct *(code hash, parameters)* pair, and **N** is the number of such pairs
ever run in the study, failed ones included. Rerunning an identical configuration is a cache hit
and adds nothing; editing the logic makes every configuration a new trial, so N grows. This is the
point: editing and rerunning is searching. [What counts as a trial](concepts.md#the-rule) is the
full definition, including what the hash ignores and what it cannot see.

## Cache and resume

Each configuration has a cache key, a `v1-` prefixed SHA-256 of the code hash, the data hash and
the canonical parameters. Before running, honestsweep skips any configuration that already has an
`ok` trial and loads its stored returns.

Parameter values must have a stable canonical form: numbers, strings, bools, `None`, lists and
tuples, dicts with string keys, sets, paths, enum members, dates, `Decimal` and dataclasses of
those. Anything else (an object, a function, a lambda, a DataFrame) is never hashed by its `repr`,
which differs between processes and would add phantom trials: `study.run` raises an
`UnstableParamError` (a `ValueError`) naming the parameter and its type before any trial runs.
Pass a string or number instead, such as a model name. Sets are sorted before hashing, and `1`,
`1.0` and `True` are different values.

- **Resume.** If a sweep is interrupted (Ctrl-C, crash, closed laptop), run `study.run` again
  with the same grid. Only the unfinished configurations execute. Results are written by the
  parent process only, one trial at a time, so an interruption loses at most the trials in
  flight.
- **`force=True`** reruns cached configurations. A forced rerun of a configuration that already
  succeeded is not a new trial (N is unchanged), but its result replaces the stored one: reads use
  the latest `ok` row, and the old row stays in the ledger as history.
- Failed trials are not cache hits: they are retried on the next run, but the ledger row and its
  contribution to N from the first failure remain (a retry does not double count the pair).
- The data hash covers the values and index (and column names) of the DataFrame or Series you
  pass, as canonical bytes: it does not depend on the pandas version or the datetime unit.
  Change the data and everything reruns.

## Backends

```python
res = study.run(grid, backend="local", n_jobs=-1)       # default
res = study.run(grid, backend="ray", ray_address=None)  # needs honestsweep[ray]
```

**local.** A `ProcessPoolExecutor`; the function and data are sent once per worker by an
initializer, not once per task. `n_jobs=-1` uses all CPUs and `n_jobs=1` runs in-process.
Workers only compute; the parent writes the ledger.

A pool costs about 0.7 s to start and the parent writes every trial to the ledger either way, so
a strategy that takes well under a millisecond per trial is usually faster with `n_jobs=1`. An
integer `n_jobs` always means what it says; when a pooled run was probably slower than running
in-process, honestsweep records the info diagnostic `run.pool_overhead` (in `study.run_diagnostics` and the
ledger's event log; it never changes a number and is not part of `honest()`). `n_jobs="auto"` is the opt-in that decides for you: it runs the first 3 trials
in-process (recorded like any other trial, so every one of them counts toward N), times them, and
starts the pool for the rest only if the projected serial time is more than twice the pool start
cost. It needs the local backend and no `timeout`. Because the rule compares against the whole
pool start, it stays serial a little beyond the break-even point.

**Sharing the data between workers (`share_data=True`, opt-in).** By default every pool worker
unpickles its own copy of the data, so `n_jobs=4` holds about five copies (more briefly while
unpickling). `study.run(grid, n_jobs=4, share_data=True)` copies the numeric blocks of a
`DataFrame` or `Series` once into one `multiprocessing.shared_memory` segment, and each worker
rebuilds the frame around read-only views of it: same dtypes, index (including `DatetimeIndex`
units and time zone), column order and `data_hash`; the numbers and ledger rows do not change.
Things to know:

- **Read-only.** A strategy that writes into its input in place (`data.iloc[0, 0] = 1`,
  `data.loc[...] = ...`, `data.values[...] = ...`) either raises `ValueError: assignment destination is
  read-only` (the trial is recorded as failed, with a hint to `data.copy()` first) or, for chained
  assignment such as `data["x"][0] = 1` on pandas 3 (copy on write), is silently ineffective. A write
  never reaches the shared data. `data["x"] = ...`
  (replacing a column) and `data.copy()` work. That is why it is off by default.
- **Only numeric data.** `float`, `int`, `bool`, `datetime64`, `timedelta64` columns. Object/string
  columns, extension dtypes (nullable `Int64`, `category`, tz-aware columns) or data that is not a
  DataFrame/Series fall back to the normal pickle path, with the info diagnostic
  `run.share_data_fallback`. The index and column labels are small and still pickled per worker.
- **Memory.** The parent holds the data plus one shared copy; workers add about nothing for the data.
  On Linux the segment lives in `/dev/shm` (check it is large enough, for example in a small Docker
  container).
- **Cleanup.** The segment is unlinked when the run ends, fails, is interrupted with Ctrl-C, or a
  worker crashes. Not guaranteed: if the parent is killed without running cleanup (`SIGKILL`, or
  `SIGTERM`, which Python does not turn into an exception), the segment is unlinked only once every
  process of the run has exited, because POSIX's resource tracker does that when its last user goes
  away. Shared-data workers exit by themselves within about a second of losing their parent, so this
  normally happens within a few seconds; if you still see leftover `python` worker processes, kill them.
  On Linux a segment that survives anyway is a `psm_*` file in `/dev/shm` (RAM): delete it by hand.
  On Windows the segment is freed when the last process closes it.
- Local backend only (Ray already shares through its object store). Not used for `n_jobs=1`.

!!! warning "Scripts need an `if __name__ == \"__main__\":` guard"
    With `n_jobs > 1`, put `study.run(...)` under the guard or the workers die. See
    [the guard](troubleshooting.md#missing-if-__name__-__main__-guard) for why and what the
    error looks like.

**ray.** An optional backend (`pip install "honestsweep[ray]"`). The data is `ray.put` once and
each trial is a Ray task. `ray_address` connects to an existing cluster; with `None`, honestsweep
starts a local Ray, and shuts it down afterwards if it started it. A positive `n_jobs` is a hard cap on the number
of in-flight trials (it may exceed the cluster's CPUs); `None` and `-1` mean a window of `max(8, 4 x cluster CPUs)`
trials, re-read every 200 completions so an autoscaling cluster widens it. This changes scheduling only, not the set of trials run.

A runnable version is [`examples/ray_demo.py`](https://github.com/VirTrivedi/honestsweep/blob/main/examples/ray_demo.py).

!!! note "Ray status"
    The Ray backend is tested against an in-process stand-in for Ray's API and, when Ray is
    installed, a real single-machine Ray. It **has not been run against a multi-node cluster**.
    Treat cluster use as untested until this note is removed.

**Timeout.** `study.run(grid, timeout=30)` gives each trial 30 seconds. A trial that overruns
has its worker process killed and respawned, and is recorded as failed with
`timeout after 30s`. The deadline starts when the trial is dispatched to a ready worker, not at
process start. `timeout` is supported by the local backend only; combining it with
`backend="ray"` raises `ValueError`.

A progress bar (tqdm, on stderr) shows done, cached and failed counts. By default it appears only when stderr is a terminal; pass `progress=True/False` or set `HONESTSWEEP_PROGRESS=0/1` to override.

## Optuna adapter

Adaptive search is also search. The adapter lets Optuna propose configurations while honestsweep
runs, caches and logs each one, so the trial count and the deflation statistics stay correct.

```python
import optuna
import honestsweep as hs
from honestsweep.adapters.optuna import run

def space(trial):
    return {"lookback": trial.suggest_int("lookback", 5, 120),
            "hold": trial.suggest_categorical("hold", [1, 5, 10, 20])}

ostudy = optuna.create_study(direction="maximize")       # the objective is per-period Sharpe
res = run(study, ostudy, space, n_trials=100)
```

(`pip install "honestsweep[optuna]"`.) Each proposed configuration goes through the normal path:
cache check, ledger row, failure isolation. A configuration that was already run is a cache
hit and its stored Sharpe is told to Optuna again. Failed trials are told to Optuna as failed.
Optuna's trial number is stored in the ledger's `optuna_trial` column.

By default trials run one at a time, so each proposal sees every earlier result. Two options
work with the adapter's `run` (it always uses the local backend):

- `n_jobs=N` asks Optuna for N trials at once, runs them in parallel on the local process pool,
  then tells all N results before the next batch (batch ask-and-tell). The sampler is less
  adaptive than the sequential default because proposals within a batch do not see each other,
  which is one more reason to read the effective N. A configuration proposed twice in one batch
  runs once. `n_jobs=-1` uses all CPUs; leaving it unset means 1. Only the parent process writes
  the ledger.
- `timeout=SECONDS` limits each trial. A trial past the limit is killed, recorded as a failed
  trial (it still counts) and told to Optuna as failed. Each trial then runs in a fresh worker
  process, which costs process start-up per batch.

The adapter's `run` has no `backend=`, so Ray cannot be combined with it. (`Study.run(..., sampler=...)` was removed; it raises `TypeError`.) If a run is
interrupted, trials that finished are kept in the ledger and told to Optuna; the rest are told
to Optuna as failed so none stays in the running state (they have no ledger row).

### Design notes

The call shape is deliberate. The first argument is a `space(trial)` callable, not a grid, because
Optuna proposes values through the `trial` object (`suggest_int` and friends), and the adapter
needs your function to turn each trial into one configuration. `n_trials` is required because an
adaptive search has no natural end: a grid is finite, an Optuna study is not, so you must say how
many configurations you are willing to count. The adapter is local-only (no `backend="ray"`)
because it asks, runs and tells in the parent process, which is also the only process that writes
the ledger. See also [what counts as a trial](concepts.md#what-counts-as-a-trial).

A runnable version is [`examples/optuna_demo.py`](https://github.com/VirTrivedi/honestsweep/blob/main/examples/optuna_demo.py).

**Why effective N matters here.** In a grid, trials are fixed in advance. With a sampler, each
proposal depends on earlier results, so later trials concentrate near earlier winners and are
highly correlated with them. The raw count then overstates the number of independent bets,
and the variance of trial Sharpes is a poor description of what the search explored. The
effective N from clustering is reported as a diagnostic (the verdict uses the raw count, because
the effective-N DSR can pass pure noise). Neither is exact for adaptive search; see
[FAQ and limitations](faq.md).

## Results and `honest()`

`study.run(...)` returns a `Results` view of the trials on the current data.

| Method | Returns |
|---|---|
| `res.best()` | dict with the best configuration by in-sample Sharpe: `params`, `sharpe`, `sharpe_annualized`, `cache_key`, `trial_id` |
| `res.best_returns()` | the best configuration's return series |
| `res.trials`, `res.ok()` | DataFrame of trials (deduplicated, in run order), or only the successful ones |
| `res.returns_matrix()` | T x N DataFrame of returns of the successful trials, aligned on the common index |
| `res.honest(S=16, seed=0)` | the `Honest` summary below |
| `res.report(path)` | writes the HTML report, returns its absolute path |

`res.honest()` returns an `Honest` object (`str(h)` is the one-line verdict, `h.to_dict()` the
fields). Every field is listed in the [API reference](api.md#honestsweepresultshonest); how to
read them is on [Interpreting the verdict](interpreting.md). The verdict says "likely overfit" if
DSR (raw N) is below 0.95 **or** PBO is above 0.5, "undefined" if either is NaN, otherwise "survives deflation", and `flags`
explains why ([thresholds](interpreting.md#what-honest-returns)). Annualization uses
`periods_per_year`, inferred from the data's index frequency (252 for business-daily); pass
`periods_per_year=` to `run` to override it.

## HTML report

`res.report("report.html")` writes a single self-contained file (plotly.js is inlined, so it is
several megabytes and needs no server). Sections: headline numbers and verdict; the search-aware
curve; the distribution of trial Sharpes with the best and SR0 marked; CSCV logits and the
in-sample versus out-of-sample scatter; a cluster-by-cluster correlation heatmap (the 60 largest
clusters, with a note if more exist) plus a trial-level heatmap ordered by cluster; a parameter
heatmap for two-parameter grids (skipped above 40,000 cells), captioned as a maximum projection; a
"Parameter robustness" section (below); the best configuration's equity
curve; effective N versus N (with the method used); MinTRL versus the observed sample length (it
says so when the sample is shorter); and a sortable table of all trials with code versions seen.

**Parameter robustness section.** When `res.robustness()` finds a parameter neighbourhood (mode
`lattice` or `scatter`; the section is absent for mode `none`: no ordered parameter, fewer than 6 trials; when the
best Sharpe is not positive it shows only a note and the `robust.not_applicable` diagnostic, with no table or
chart), the report adds it after the parameter heatmap: a summary line (plateau
score, worst retention, neighbours found of slots) with the `robust.*` diagnostics; a table with each ordered
parameter's value, Sharpe, drop and `z` one step below and above the best; one profile line chart per ordered
parameter (at most 6, the most sensitive first; every other parameter held at the best's value); a slice
heatmap of the two most sensitive parameters (skipped above 40,000 cells); and a table of categorical levels.
It is a slice through the best configuration, not the maximum projection of the parameter heatmap above it, and
it uses the same memoised result as `res.robustness()`. Its text says what it is not: a description of the
sample, not a test, with no p-value, biased by selection, and not independent evidence; it names the
`ROBUSTNESS_V1` thresholds and the options used. It changes no number elsewhere in the report. When any
configuration was chosen adaptively (Optuna, or a proposal recorded in the ledger) the subtitle counts them
("... 5 of 40 configurations chosen adaptively (5 optuna)") and the trial table gains an `origin` column; a study
with no adaptive rows has neither.

The report stays usable at large N. The trial-level heatmap shows at most 300 trials (evenly spaced
in cluster order, and it says so); the cluster heatmap covers all of them. The trial table is
paginated, 200 rows per page, with only the first page in the markup; long cells are truncated at
300 characters.

If every trial failed, `honest()` still raises (the statistics are undefined) but `report()` writes
a short page that says so, shows N (failed trials count) and lists the failures with their errors
(truncated). A study with no trials at all raises `ValueError`.

## CLI

```bash
honestsweep ls                                   # studies under $HONESTSWEEP_HOME (or ./.honestsweep), with trial counts (--all also lists folders moved aside by reset)
honestsweep show momentum                        # ledger rows, distinct trials, failures, code versions, last 10 rows
honestsweep show momentum --json                 # the honest() statistics as JSON
honestsweep export momentum --format csv --out runs/momentum.csv   # every ledger row, failed trials included
honestsweep robustness momentum                  # the parameter robustness of the best configuration, as text
honestsweep robustness momentum --json           # the same as a JSON document (not part of show --json)
honestsweep verify momentum                        # check every ledger row against its returns file (exit 1 if damaged; --json for machines)
honestsweep prune momentum                       # dry run: list orphan and superseded returns files (nothing changes)
honestsweep prune momentum --orphans --superseded --apply   # move them to returns-pruned/<timestamp>/
honestsweep report momentum -o report.html       # write the report from the ledger alone
```

The CLI reads the ledger and the stored returns, so it works without your data or code. For
`report`, it uses the data hash of the latest successful trial (the latest trial if none
succeeded), so a study that has seen several datasets is reported on its most recent one. If no
trial succeeded, `report` still writes the failure page, prints a warning to stderr and exits 0; an
empty study exits 1.

`robustness` prints `Results.robustness()` for the latest data hash with a successful trial: text by default,
`--json` for the `Robustness.to_dict()` document (its keys are stable: `mode`, `best_cache_key`,
`plateau_score`, `median_retention`, `worst_retention`, `n_slots`, `n_found`, `axes`, `diagnostics`,
`thresholds_version`, `options` and the rest listed in [`Robustness`](api.md#honestsweepanalysis)). It is a
separate command on purpose: `show --json` is unchanged. Options: `--neighbourhood axial|full`,
`--include-adaptive`, and `--scale NAME=linear|log` (repeatable, once per ordered parameter; a categorical or
unknown name is a usage error); they are the arguments of
`Results.robustness()` and are recorded in the output's `options`. Exit 0 on success (including mode `none`),
1 when no trial succeeded (ledger errors keep their usual exit codes), 2 for a bad option. Trying several options and keeping the
flattering result is a forking path the library cannot count.

`export` writes every ledger row (failed trials too) as CSV or JSON, to stdout by default or to
`--out PATH` (missing parent folders are created). Output is always UTF-8. In JSON, `params` is
a JSON object and missing values are `null`; in CSV, `params` is the ledger's JSON text. `show
--json` uses the same data hash as `report` and exits 1 if there are no successful trials.

`verify` checks the newest successful row of every trial against its returns file: the file exists and
parses, has the recorded number of rows, and matches the recorded SHA-256. It exits 0 when every
file checks out and 1 when any is missing, unreadable, the wrong length or fails its checksum (it
lists each one). Returns files no row refers to (`orphan`, a crash between the file and its row
leaves one) and files of older rows a forced rerun replaced (`superseded`) are reported separately
as information and never change the exit status. `--json` prints
`{"ok", "checked", "problems": [{"kind", "cache_key", "detail"}], "orphans", "superseded"}`.

`prune` cleans up the returns files `verify` reports as `orphan` and `superseded`. It is a dry run
unless you add `--apply`, and `--apply` needs `--orphans` and/or `--superseded` (nothing is applied by
default). Applying **moves** the files into `returns-pruned/<UTC timestamp>/` inside the study folder;
`--delete` (only with `--apply`) removes them for good. Only those two kinds of file are ever
candidates: a file the newest successful row of any trial refers to is never touched, so `verify`
stays clean and every result reads as before. Superseded files are the returns of an older run that a
`force=True` rerun replaced: the older *row* stays in the ledger (and in the trial count), only its
returns file goes, so keep them if you want them for audit. Files younger than `--min-age` (default
`1h`; `90`, `30m`, `2h`, `1d`) are skipped, because another process may have written a file and not yet
its row. A `--min-age` below 60 seconds is refused (exit 2) unless you add
`--i-know-writers-are-stopped`: only use it when no sweep is writing to the study. `prune` refuses a ledger with no rows (the
returns files may be all that is left of a lost history) and a read-only ledger. It is safe to run
while sweeps write to the study and safe to repeat or interrupt. `--json` prints the plan or the
result. Exit 0 when every planned file was handled, 1 if some could not be moved (for example on Windows
a file another process holds open; the rest are still moved), 2 for a usage error
(`--apply` without a category, `--delete` without `--apply`, a bad `--min-age`).

**What counts as an orphan.** Any `*.parquet` file directly in `returns/` that no row refers to, including a
file you put there yourself. Moving is recoverable (copy the file back from `returns-pruned/<timestamp>/`);
`--delete` is not, so prefer `--apply` alone. File names are compared exactly as written, and a
case-insensitive filesystem is not specially handled (cache keys are hash-like, so this should not matter).

**Clocks and network filesystems.** The age guard compares the local clock with each file's modification
time, and it is the only protection against a writer that has written a file but not yet its row. On NFS or
SMB with a skewed server clock, or with Ray workers on other hosts whose clocks differ, that comparison can be
wrong (a file dated in the future counts as young and is safe; one dated far in the past does not). SQLite's
write lock is also unreliable on network filesystems. Run `prune` there only when no sweep is running, or keep a
generous `--min-age` (for example `1d`).

The keys of the `--json` output (`applied`, `deleted`, `min_age_seconds`, `orphans`, `superseded`, `done`,
`skipped_young`, `failed`, `bytes`, `destination`) are stable: new keys may be added, none is renamed or removed
in 0.5.x. `orphans`, `superseded` and `done` are lists of `{"name", "bytes"}`, `failed` a list of
`{"name", "error"}`, and `destination` is the folder name inside `returns-pruned/` (or `null`).

Exit codes: 0 success; 2 a usage error (an invalid study name, bad arguments); 1 everything else
(no such study, an unusable ledger, nothing to report, a corrupt ledger from `verify`). Errors
print one `honestsweep: ...` line on stderr, never a traceback.
