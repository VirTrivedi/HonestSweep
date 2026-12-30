"""Mean reversion on a random walk: many near-duplicate configs, small effective N."""
#
# What to notice (seed 2, 1000 days of pure noise; numbers from a real run):
#   - 224 configs (8 lookbacks x 7 entry z x 4 exit z). Best annualized Sharpe 1.59.
#   - Many configs trade almost the same way, so they cluster: N_eff = 3 (N = 224).
#   - Deflated at raw N=224, DSR = 0.65 (< 0.95) and PBO = 0.48: flagged likely overfit.
#   - Deflating by N_eff = 3 instead would give DSR = 0.96, i.e. it would pass noise. Clustering
#     is a heuristic; do not read a small N_eff as permission to ignore the raw N.
#   - Set HONESTSWEEP_EXAMPLE_TRIALS=N to shrink the grid; set HONESTSWEEP_HOME to keep
#     the ledger out of ./.honestsweep.
import math
import os

import numpy as np
import pandas as pd

import honestsweep as hs


def mean_reversion(data, lookback, entry, exit, cost):
    """Fade z-scores of the cumulative return; enter at |z|>entry, exit at |z|<exit."""
    r = data["ret"]
    px = r.cumsum()
    z = ((px - px.rolling(lookback).mean()) / px.rolling(lookback).std()).shift(1)  # no look-ahead
    pos, cur = [], 0.0
    for v in z.to_numpy():
        if np.isnan(v):
            cur = 0.0
        elif cur == 0.0 and abs(v) > entry:
            cur = -np.sign(v)
        elif cur != 0.0 and abs(v) < exit:
            cur = 0.0
        pos.append(cur)
    pos = pd.Series(pos, index=r.index)
    turnover = pos.diff().abs().fillna(0.0)
    return (pos * r - cost * turnover).iloc[lookback + 1:]


def shrink(grid, trials):
    """Cut each axis so the grid has roughly `trials` configs (used by tests)."""
    k = max(2, math.ceil(trials ** (1 / len(grid))))
    return {name: list(vals)[:k] for name, vals in grid.items()}


if __name__ == "__main__":
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    data = pd.DataFrame({"ret": rng.normal(0, 0.01, 1000)}, index=idx)
    study = hs.Study("mean-reversion-demo", data=data)
    study.strategy(mean_reversion)
    grid = {
        "lookback": [10, 15, 20, 30, 40, 60, 80, 100],
        "entry": [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5],
        "exit": [0.0, 0.25, 0.5, 0.75],
        "cost": [0.0005],  # per unit of turnover
    }
    if os.environ.get("HONESTSWEEP_EXAMPLE_TRIALS"):
        grid = shrink(grid, int(os.environ["HONESTSWEEP_EXAMPLE_TRIALS"]))
    res = study.run(grid, n_jobs=1)
    print(res.best())
    print(res.honest())
    print(res.report("mean_reversion_report.html"))
