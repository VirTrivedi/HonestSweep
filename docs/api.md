# API reference

Hand-written reference for the public API. Everything here is importable from `honestsweep` or
`honestsweep.stats`.

`honestsweep.__version__` is the installed version string (`"0.2.1"`).

## `honestsweep.Study`

```python
Study(name: str, data=None, root: str | Path | None = None)
```

A named collection of trials. `data` is the DataFrame, Series or array handed to the strategy.
`root` overrides the storage folder (default `$HONESTSWEEP_HOME/<name>`, else `./.honestsweep/<name>`).
Without `root`, `name` must be a plain folder name.

### `Study.open(name, data=None, root=None) -> Study`
Class method. Reopens an existing study; raises `FileNotFoundError` if there is no ledger.

### `Study.strategy(fn=None, *, depends_on=None)`
Decorator (or plain call) that registers the strategy `fn(data, **params) -> pd.Series` and
computes its code hash. `depends_on` is a list of helper functions whose source is included in
the hash. Returns the function unchanged.

### `Study.run(grid, backend="local", n_jobs=None, periods_per_year=None, force=False, progress=True, timeout=None, ray_address=None, sampler=None, n_trials=None) -> Results`

| Argument | Meaning |
|---|---|
| `grid` | dict of parameter name to values (Cartesian product), or a list of parameter dicts. With `sampler=`, a function `space(trial) -> dict` |
| `backend` | `"local"` or `"ray"` |
| `n_jobs` | worker processes: `None` or `-1` = all CPUs, a positive `N` = N workers, `1` = in-process. `0`, `-2` and other values raise `ValueError`. For Ray, a positive `N` caps in-flight trials and `None`/`-1` mean no cap. With `sampler=`, the batch size of parallel ask-and-tell, and `None` means 1 (sequential) |
| `periods_per_year` | annualization factor, a finite number > 0 (`ValueError` otherwise); inferred from the index frequency if `None` |
| `force` | rerun cached configurations (not counted as new trials; the latest result replaces the stored one) |
| `progress` | `None` (default): show the tqdm bar only when stderr is a TTY or notebook; `True`/`False` force it. `HONESTSWEEP_PROGRESS=0/1` applies when `None`. The bar goes to stderr |
| `timeout` | per-trial limit in seconds; local backend only (also with `sampler=`) |
| `ray_address` | address of an existing Ray cluster |
| `sampler`, `n_trials` | an Optuna study (direction `maximize`) and the number of ask/tell rounds |

Raises `RuntimeError` if no strategy is registered or the study has no data, and `ValueError` for
an unknown backend or an unsupported option combination (`sampler=` with `backend="ray"`).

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

### `Study.reset(confirm=False)`
Wipes the trial history. Requires `confirm=True`; logs the event.

## `honestsweep.results.Results`

Returned by `Study.run`. A view of the study's trials on the current data.

| Member | Description |
|---|---|
| `trials` | DataFrame of trials deduplicated by cache key, in run order, with `sharpe_annualized` |
| `all_trials` | the raw ledger |
| `ok()` | successful trials only |
| `returns_matrix()` | T x N DataFrame of the successful trials' returns on their common index |
| `best()` | dict: `params`, `sharpe`, `sharpe_annualized`, `cache_key`, `trial_id` |
| `best_returns()` | the best configuration's returns |
| `honest(S=16, seed=0)` | an `Honest` summary (cached until the ledger changes) |
| `report(path="report.html")` | writes the HTML report and returns its absolute path; if all trials failed, a failures-only page; raises `ValueError` if there are no trials |

## `honestsweep.results.Honest`

A dataclass; `str(h)` is `h.verdict`, `h.to_dict()` returns a dict.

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
| `autocorr_warning` | bool | true when the VIF is above 2; adds a `caution` entry to `flags`; does not change the verdict (default `False`) |
| `verdict` | str | one-line summary |
| `flags` | list[str] | warnings |

## `honestsweep.ledger`

Mostly internal; these names are public because they appear in errors and behaviour you can observe.

| Name | Meaning |
|---|---|
| `LedgerError` | `RuntimeError` subclass raised when the ledger on disk lost history it should have (an empty `trials` table next to `returns/*.parquet` files) or cannot be used (a read-only open refused because a non-empty `-wal` file exists). Import it from `honestsweep.ledger` |
| `Ledger.readonly` | `True` when the study folder or database is not writable; the ledger is then opened for reading only (SQLite `immutable=1`) and writing raises `PermissionError` |
| `Ledger.returns_file_ok(cache_key, n_obs)` | `True` if the Parquet file for `cache_key` exists, has a `returns` column and as many rows as the ledger records; a failing file is re-run by `Study.run` rather than treated as cached |
| `Ledger.add(row, returns=None, replace=False)` | records one trial; keeps one `ok` row per `cache_key` unless `replace=True` (used by `force=True`, the latest `ok` row wins) |

## `honestsweep.stats`

Pure functions, per-period Sharpe throughout. Kurtosis arguments are **not** excess kurtosis.

| Function | Description |
|---|---|
| `sharpe(returns)` | mean / std (ddof = 1); NaN for fewer than 2 observations, 0.0 for zero volatility |
| `moments(returns)` | `(skewness, kurtosis)` with biased estimators and non-excess kurtosis |
| `psr(sr, T, skew, kurt, sr_benchmark=0.0)` | probabilistic Sharpe ratio |
| `expected_max_sharpe(n_trials, var_sharpe)` | SR0, the expected maximum Sharpe of `n_trials` unskilled trials |
| `dsr(sr, T, skew, kurt, n_trials, var_sharpe)` | deflated Sharpe ratio, `psr(..., sr_benchmark=SR0)` |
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
honestsweep show <study>
honestsweep report <study> [-o report.html]
```
