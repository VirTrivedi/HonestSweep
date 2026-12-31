"""Momentum on a random walk: attractive best Sharpe, fails deflation."""
import numpy as np
import pandas as pd

import honestsweep as hs


def momentum(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    sig = sig.iloc[::hold].reindex(r.index).ffill()  # rebalance every `hold` periods
    return (sig * r).dropna()


GRID = {"lookback": range(5, 105, 5), "hold": [1, 3, 5, 10, 20, 40, 60, 80, 100, 120]}


def make_data(seed=1, n=1000):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, n)}, index=idx)


def run_null_demo(n_jobs=-1, progress=True):
    """Run the seeded 200-trial sweep; shared with scripts/make_report_screenshot.py."""
    study = hs.Study("null-demo", data=make_data())
    study.strategy(momentum)
    return study.run(GRID, n_jobs=n_jobs, progress=progress)


if __name__ == "__main__":
    res = run_null_demo()
    print(res.best())
    print(res.honest())
    print(res.report("null_report.html"))
