# honestsweep

[![PyPI](https://img.shields.io/pypi/v/honestsweep)](https://pypi.org/project/honestsweep/)
[![CI](https://github.com/VirTrivedi/HonestSweep/actions/workflows/ci.yml/badge.svg)](https://github.com/VirTrivedi/HonestSweep/actions/workflows/ci.yml)

Parameter sweeps that count their trials. honestsweep keeps a permanent ledger of every
configuration you try, caches finished runs, and reports the best result with statistics that
correct for how many things you tried (deflated Sharpe, PBO, MinTRL).

```bash
pip install honestsweep        # extras: honestsweep[optuna], honestsweep[ray]
```

```python
import numpy as np
import pandas as pd
import honestsweep as hs

rng = np.random.default_rng(0)              # synthetic random-walk returns, no data files needed
prices = pd.DataFrame({"ret": rng.normal(0, 0.01, 1000)},
                      index=pd.bdate_range("2015-01-01", periods=1000))

study = hs.Study("momentum", data=prices)   # ./.honestsweep/momentum/ (SQLite + Parquet)

@study.strategy
def momentum(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    sig = sig.iloc[::hold].reindex(r.index).ffill()   # rebalance every `hold` periods
    return (sig * r).dropna()                         # per-period returns

if __name__ == "__main__":                  # required in scripts on macOS/Windows (see below)
    res = study.run({"lookback": range(5, 50, 5), "hold": [1, 5, 10]})
    print(res.best())                       # best config by in-sample Sharpe
    print(res.honest())                     # DSR (raw / effective N), PSR, PBO, MinTRL, verdict
    res.report("report.html")               # self-contained HTML report
```

Put `study.run(...)` under an `if __name__ == "__main__":` guard when you run a script. The
default local backend uses worker processes, which on macOS and Windows re-import your script;
without the guard you get a `RuntimeError` ("A worker process died...") instead of results. In a
notebook or REPL no guard is needed.

CLI: `honestsweep ls`, `honestsweep show <study>`, `honestsweep report <study> -o report.html`.

![honestsweep report for momentum on a random walk: best Sharpe 1.47 fails deflation](docs/assets/report.png)

*The null demo (`examples/null_demo.py`): momentum on a random walk. The best of 200
configurations has an annualized Sharpe of 1.47 and is flagged as likely overfit.*

**Counting rule:** N is every distinct (code_hash, params) pair ever run in the study, failed
ones included. Editing strategy logic creates new trials; comments, docstrings, whitespace and
renaming the function do not.
The `code_hash` depends on the Python minor version (it is built from `ast.dump`), so running
an existing study under a different minor re-runs trials and inflates N. Keep a study on the
interpreter that created it; see
[Python or pandas version changed](docs/troubleshooting.md#python-or-pandas-version-changed).

## Learn more

- Docs: <https://virtrivedi.github.io/HonestSweep/> (user guide, how the statistics work, API
  reference, FAQ and limitations). To build them locally: `pip install "honestsweep[docs]" && mkdocs serve`.
- Notebook: [`examples/flagship_null_momentum.ipynb`](examples/flagship_null_momentum.ipynb)
  sweeps 240 momentum configurations on a random walk and shows the winner failing deflation.
  Needs `pip install honestsweep matplotlib` (no extra includes matplotlib). The real-data cell
  reads `examples/data/`, so run the notebook from a clone of the repository.
- Scripts: [`examples/optuna_demo.py`](examples/optuna_demo.py) (Optuna adapter) and
  [`examples/ray_demo.py`](examples/ray_demo.py) (Ray backend), modeled on `examples/null_demo.py`.
- Scripts: [`examples/mean_reversion_demo.py`](examples/mean_reversion_demo.py) (many near-duplicate configs, small N_eff) and [`examples/breakout_demo.py`](examples/breakout_demo.py) (channel length x holding period grid), both on seeded noise.

Optional Ray backend: `backend="ray"` tested on a real single-machine Ray, not yet on a multi-node cluster. Per-trial
`timeout=` is local-backend only. Optuna adapter:
`study.run(space, sampler=optuna_study, n_trials=N)`.
