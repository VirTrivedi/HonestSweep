"""The null demo on the Ray backend: momentum on a random walk.

Needs `pip install "honestsweep[ray]"`. Starts a local Ray (single machine) and shuts it
down afterwards. Set HONESTSWEEP_EXAMPLE_TRIALS to cap the grid size (default: full grid).
"""
import itertools
import os

import numpy as np
import pandas as pd

import honestsweep as hs


def momentum(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    sig = sig.iloc[::hold].reindex(r.index).ffill()  # rebalance every `hold` periods
    return (sig * r).dropna()


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    data = pd.DataFrame({"ret": rng.normal(0, 0.01, 1000)}, index=idx)
    study = hs.Study("ray-demo", data=data)
    study.strategy(momentum)
    grid = {"lookback": range(5, 105, 5), "hold": [1, 3, 5, 10, 20, 40, 60, 80, 100, 120]}
    limit = os.environ.get("HONESTSWEEP_EXAMPLE_TRIALS")
    if limit:  # a small explicit list of configurations instead of the full grid
        combos = itertools.product(grid["lookback"], grid["hold"])
        grid = [{"lookback": a, "hold": b} for a, b in itertools.islice(combos, int(limit))]
    res = study.run(grid, backend="ray", n_jobs=2, progress=False)
    print(res.best())
    print(res.honest())
