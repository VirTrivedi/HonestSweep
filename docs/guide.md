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
  cannot be found, `study.strategy` raises a `ValueError` that says so; a lambda whose source
  fragment does not parse falls back to hashing its bytecode.
- **Seeds are parameters.** If your strategy is stochastic, pass a `seed` parameter and it is
  recorded with the trial. The strategy itself should be deterministic given its parameters.
- **Grids.** A dict is expanded as a Cartesian product of its values (scalars are a single
  value); a list of dicts is used as given. Duplicate configurations are removed.

Helpers the strategy calls are not part of its hash by default. List them so edits to them
count as logic changes:

```python
@study.strategy(depends_on=[make_signal, clean])
def strat(data, lookback): ...
```

Closure cell values and default arguments of the strategy (and of `depends_on` helpers) are part
of the hash, so a factory that builds `make(5)` and `make(7)` gives two different code hashes.

## What counts as a trial

A **trial** is a distinct *(code hash, parameters)* pair.

- The **code hash** comes from the strategy's source parsed to an AST. Comments, docstrings,
  whitespace, decorators and the function's name do not change it. Any real change to the logic
  does, including changing a constant, and so does editing a `depends_on` helper.
- The **counting rule:** N is the number of distinct (code hash, parameters) pairs ever run in
  the study, **including failed ones**. Rerunning an identical configuration is a cache hit and
  adds nothing. Editing the logic makes every configuration a new trial, so N grows. This is the
  point: editing and rerunning is searching.
- Data changes produce new cache keys too, but N in `honest()` is computed over the whole
  ledger. The variance of trial Sharpes, the effective N and PBO use only the successful trials
  on the *current* data, since they need comparable return series.

`res.honest()` reports both numbers: `n_trials_raw` (the counting rule above) and `n_trials_ok`
(successful trials on the current data used for variance and clustering).

## Cache and resume

Each configuration has a cache key, the SHA-256 of the code hash, the data hash and the
canonical parameters. Before running, honestsweep skips any configuration that already has an
`ok` trial and loads its stored returns.

Parameter values must have a stable canonical form. A value whose repr embeds a memory address
(`<Foo object at 0x7f...>`, a function, a lambda) would give a different cache key in every
process and add phantom trials, so `study.run` raises a `ValueError` naming the parameter.
Pass a string, number or enum member instead (or give the class a stable `__repr__`). Sets of
strings are sorted before hashing.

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
  pass. Change the data and everything reruns.

## Backends

```python
res = study.run(grid, backend="local", n_jobs=-1)       # default
res = study.run(grid, backend="ray", ray_address=None)  # needs honestsweep[ray]
```

**local.** A `ProcessPoolExecutor`; the function and data are sent once per worker by an
initializer, not once per task. `n_jobs=-1` uses all CPUs and `n_jobs=1` runs in-process.
Workers only compute; the parent writes the ledger.

!!! warning "Scripts need an `if __name__ == \"__main__\":` guard"
    On macOS and Windows (and Linux with Python 3.14+), worker processes start by re-importing
    your script. Without a guard they re-run `Study.run` themselves and die, and honestsweep
    raises `RuntimeError: A worker process died before returning a result...` (chained to the
    original `BrokenProcessPool`). Keep the run under the guard:

    ```python
    import honestsweep as hs

    study = hs.Study("momentum", data=prices)

    @study.strategy
    def momentum(data, lookback): ...

    if __name__ == "__main__":
        res = study.run({"lookback": range(5, 100, 5)})
        print(res.honest())
    ```

    Notebooks and the REPL do not need it. `n_jobs=1` runs in-process and never needs it. The
    same error appears if a strategy kills its interpreter (segfault, `os._exit`, out of memory);
    use `n_jobs=1` to see the real traceback.

**ray.** An optional backend (`pip install "honestsweep[ray]"`). The data is `ray.put` once and
each trial is a Ray task. `ray_address` connects to an existing cluster; with `None`, honestsweep
starts a local Ray, and shuts it down afterwards if it started it. A positive `n_jobs` caps the number
of in-flight trials; `None` and `-1` mean no cap.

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

def space(trial):
    return {"lookback": trial.suggest_int("lookback", 5, 120),
            "hold": trial.suggest_categorical("hold", [1, 5, 10, 20])}

ostudy = optuna.create_study(direction="maximize")       # the objective is per-period Sharpe
res = study.run(space, sampler=ostudy, n_trials=100)
```

(`pip install "honestsweep[optuna]"`.) Each proposed configuration goes through the normal path:
cache check, ledger row, failure isolation. A configuration that was already run is a cache
hit and its stored Sharpe is told to Optuna again. Failed trials are told to Optuna as failed.
Optuna's trial number is stored in the ledger's `optuna_trial` column.

By default trials run one at a time, so each proposal sees every earlier result. Two options
work with `sampler=` on the local backend:

- `n_jobs=N` asks Optuna for N trials at once, runs them in parallel on the local process pool,
  then tells all N results before the next batch (batch ask-and-tell). The sampler is less
  adaptive than the sequential default because proposals within a batch do not see each other,
  which is one more reason to read the effective N. A configuration proposed twice in one batch
  runs once. `n_jobs=-1` uses all CPUs; leaving it unset means 1. Only the parent process writes
  the ledger.
- `timeout=SECONDS` limits each trial. A trial past the limit is killed, recorded as a failed
  trial (it still counts) and told to Optuna as failed. Each trial then runs in a fresh worker
  process, which costs process start-up per batch.

`backend="ray"` is not supported with `sampler=` and raises `ValueError`. If a run is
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
fields):

| Field | Meaning |
|---|---|
| `best_params`, `best_sharpe`, `best_sharpe_ann` | the winner, per-period and annualized Sharpe |
| `n_trials_raw` | N by the counting rule |
| `n_trials_ok` | successful trials on the current data |
| `n_trials_effective` | clusters of similar trials (ONC-style clustering) |
| `n_trials_effective_simple` | simple fallback estimate (see the [status note](faq.md#effective-n-fallback-formula)) |
| `var_sharpe` | variance of trial Sharpes used for SR0 with raw N |
| `psr` | probabilistic Sharpe ratio against 0 |
| `dsr_raw_n`, `dsr_effective_n` | deflated Sharpe ratio under each N; the verdict uses raw N, the effective-N one is a diagnostic that can pass pure noise |
| `pbo` | probability of backtest overfitting (CSCV, `S` blocks) |
| `mintrl_periods`, `mintrl_years` | minimum track record length |
| `best_autocorr_lag1`, `best_autocorr_vif`, `autocorr_warning` | serial-correlation caution for the best trial (VIF above 2); informational, see [statistics](statistics.md#serial-correlation-the-independent-returns-assumption) |
| `verdict`, `flags` | plain-language summary and warnings |

The verdict says "likely overfit" if DSR (raw N) is below 0.95 **or** PBO is above 0.5, otherwise
"survives deflation". Flags also warn when fewer than 20 trials were run, since the statistics
are rough then. Annualization uses `periods_per_year`, inferred from the data's index
frequency (252 for business-daily); pass `periods_per_year=` to `run` to override it.

## HTML report

`res.report("report.html")` writes a single self-contained file (plotly.js is inlined, so it is
several megabytes and needs no server). Sections: headline numbers and verdict; the search-aware
curve; the distribution of trial Sharpes with the best and SR0 marked; CSCV logits and the
in-sample versus out-of-sample scatter; the trial-correlation heatmap ordered by cluster; a
parameter heatmap for two-parameter grids; the best configuration's equity curve; effective N versus N (with the method used);
MinTRL versus the observed sample length (it says so when the sample is shorter); and a
sortable table of all trials with code versions seen.

If every trial failed, `honest()` still raises (the statistics are undefined) but `report()` writes
a short page that says so, shows N (failed trials count) and lists the failures with their errors
(truncated). A study with no trials at all raises `ValueError`.

## CLI

```bash
honestsweep ls                                   # studies under $HONESTSWEEP_HOME (or ./.honestsweep), with trial counts
honestsweep show momentum                        # ledger rows, distinct trials, failures, code versions, last 10 rows
honestsweep show momentum --json                 # the honest() statistics as JSON
honestsweep export momentum --format csv --out runs/momentum.csv   # every ledger row, failed trials included
honestsweep report momentum -o report.html       # write the report from the ledger alone
```

The CLI reads the ledger and the stored returns, so it works without your data or code. For
`report`, it uses the data hash of the latest successful trial (the latest trial if none
succeeded), so a study that has seen several datasets is reported on its most recent one. If no
trial succeeded, `report` still writes the failure page, prints a warning to stderr and exits 0; an
empty study exits 1.

`export` writes every ledger row (failed trials too) as CSV or JSON, to stdout by default or to
`--out PATH` (missing parent folders are created). Output is always UTF-8. In JSON, `params` is
a JSON object and missing values are `null`; in CSV, `params` is the ledger's JSON text. `show
--json` uses the same data hash as `report` and exits 1 if there are no successful trials.
