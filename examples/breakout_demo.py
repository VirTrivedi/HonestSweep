"""Channel breakout on a random walk: a (channel length x holding period) grid."""
#
# What to notice (seed 3, 1000 days of pure noise; numbers from a real run):
#   - 100 configs (10 channel lengths x 10 holding periods). Best annualized Sharpe 0.81.
#   - Holding-period variants of one channel overlap less than the mean-reversion grid:
#     N_eff = 15 (N = 100).
#   - Deflated at N=100, DSR = 0.44 (< 0.95) and PBO = 0.57 (> 0.5): flagged likely overfit.
#     At N_eff = 15 the DSR would be 0.73, still below 0.95.
#   - MinTRL is about 4.1 years of data, versus 1000 days (~4 years) here.
#   - Set HONESTSWEEP_EXAMPLE_TRIALS=N to shrink the grid; set HONESTSWEEP_HOME to keep
#     the ledger out of ./.honestsweep.
import math
import os

import numpy as np
import pandas as pd

import honestsweep as hs


def breakout(data, channel, hold, cost):
    """Go long/short when price exits its prior `channel`-bar range; hold for `hold` bars."""
    r = data["ret"]
    px = r.cumsum()
    hi = px.rolling(channel).max().shift(1)  # channel excludes today's bar
    lo = px.rolling(channel).min().shift(1)
    trigger = pd.Series(np.where(px > hi, 1.0, np.where(px < lo, -1.0, np.nan)), index=r.index)
    # signal known at today's close, traded from tomorrow; stays on for `hold` bars
    held = trigger.ffill(limit=hold - 1) if hold > 1 else trigger  # ffill(limit=0) raises
    pos = held.fillna(0.0).shift(1).fillna(0.0)
    turnover = pos.diff().abs().fillna(0.0)
    return (pos * r - cost * turnover).iloc[channel + 1:]


def shrink(grid, trials):
    """Cut each axis so the grid has roughly `trials` configs (used by tests)."""
    k = max(2, math.ceil(trials ** (1 / len(grid))))
    return {name: list(vals)[:k] for name, vals in grid.items()}


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    data = pd.DataFrame({"ret": rng.normal(0, 0.01, 1000)}, index=idx)
    study = hs.Study("breakout-demo", data=data)
    study.strategy(breakout)
    grid = {
        "channel": [10, 20, 30, 40, 55, 70, 90, 120, 150, 200],
        "hold": [1, 2, 3, 5, 8, 13, 21, 34, 55, 89],
        "cost": [0.0005],  # per unit of turnover
    }
    if os.environ.get("HONESTSWEEP_EXAMPLE_TRIALS"):
        grid = shrink(grid, int(os.environ["HONESTSWEEP_EXAMPLE_TRIALS"]))
    res = study.run(grid, n_jobs=1)
    print(res.best())
    print(res.honest())
    print(res.report("breakout_report.html"))
