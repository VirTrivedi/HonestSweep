"""Adaptive search with Optuna: momentum on a random walk, still fails deflation.

Needs `pip install "honestsweep[optuna]"`. Set HONESTSWEEP_EXAMPLE_TRIALS to change the
number of Optuna trials (default 100).
"""
import os

import numpy as np
import pandas as pd

import honestsweep as hs


def momentum(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    sig = sig.iloc[::hold].reindex(r.index).ffill()  # rebalance every `hold` periods
    return (sig * r).dropna()


def space(trial):
    return {"lookback": trial.suggest_int("lookback", 5, 120),
            "hold": trial.suggest_categorical("hold", [1, 5, 10, 20, 40, 80])}


if __name__ == "__main__":
    import optuna

    from honestsweep.adapters.optuna import run_optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_trials = int(os.environ.get("HONESTSWEEP_EXAMPLE_TRIALS", "100"))
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    data = pd.DataFrame({"ret": rng.normal(0, 0.01, 1000)}, index=idx)
    study = hs.Study("optuna-demo", data=data)
    study.strategy(momentum)
    ostudy = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
    res = run_optuna(study, ostudy, space, n_trials, progress=False)
    print(res.best())
    print(res.honest())
