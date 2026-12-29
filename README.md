# sweeplab

Parameter sweeps that count their trials. sweeplab keeps a permanent ledger of every
configuration you try, caches finished runs, and reports the best result with statistics
that correct for how many things you tried (deflated Sharpe, PBO, MinTRL).

```python
import sweeplab as sl

study = sl.Study("momentum", data=prices)   # ./.sweeplab/momentum/ (SQLite + Parquet)

@study.strategy
def momentum(data, lookback, hold):
    ...                                     # return a pd.Series of per-period returns

res = study.run({"lookback": range(5, 100, 5), "hold": [1, 5, 10]})
res.best()      # best config by in-sample Sharpe
res.honest()    # DSR (raw / effective N), PSR, PBO, MinTRL, verdict
res.report("report.html")
```

CLI: `sweeplab ls`, `sweeplab show <study>`, `sweeplab report <study> -o report.html`.

## MVP status
Done: ledger, code/data hashing, cache and resume, local backend, `sweeplab.stats`
(Sharpe, PSR, DSR, MinTRL, CSCV/PBO, effective N), HTML report, CLI.
Optional Ray backend: `backend="ray"` (`pip install sweeplab[ray]`; not yet run against a real Ray cluster). Per-trial `timeout=` is local-backend only.
Optuna adapter: `study.run(space, sampler=optuna_study, n_trials=N)` (`pip install sweeplab[optuna]`).
Not yet: docs site. `examples/null_demo.py` runs momentum on
a random walk and shows the winner failing deflation.

Counting rule: N is every distinct (code_hash, params) pair ever run in the study, failed
ones included. Editing strategy logic creates new trials; comments, docstrings, whitespace
and renaming the function do not.
