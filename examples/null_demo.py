"""Momentum on a random walk: attractive best Sharpe, fails deflation."""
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
    study = hs.Study("null-demo", data=data)
    study.strategy(momentum)
    grid = {"lookback": range(5, 105, 5), "hold": [1, 3, 5, 10, 20, 40, 60, 80, 100, 120]}
    res = study.run(grid, n_jobs=-1)
    print(res.best())
    print(res.honest())
    print(res.report("null_report.html"))
