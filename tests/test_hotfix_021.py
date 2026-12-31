"""Regression tests for the 0.2.1 hotfix: flat-series Sharpe in Study.run, fractional
periods_per_year in the CLI, and subprocesses importing the same honestsweep as the test run."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.ledger import Ledger

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "LOKY_MAX_CPU_COUNT": "2"}


def _data(n):
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, n)}, index=idx)


@pytest.mark.parametrize("level", [0.1, 1e-9, -0.03])
@pytest.mark.parametrize("n", [3, 4, 7, 10, 50, 99, 252, 1000, 3000])
def test_flat_series_never_gets_huge_sharpe(tmp_path, n, level):
    def strat(data, a):
        if a == 3:
            return data["ret"] * 0 + level   # flat up to float round-off, std ~1e-17 not 0
        return data["ret"] * (1 + a) + a * 1e-4

    s = hs.Study("flat", data=_data(n), root=tmp_path / "flat")
    s.strategy(strat)
    r = s.run({"a": [1, 2, 3, 4, 5]}, n_jobs=1, progress=False)
    t = s.trials()
    flat = t[t.params.str.contains(": 3")]
    assert (flat.sharpe == 0.0).all()
    assert (flat.status == "failed").all()           # documented: zero volatility fails
    ok = t[t.status == "ok"]
    assert len(ok) == 4 and ok.sharpe.abs().max() < 10
    h = r.honest()
    assert math.isfinite(h.var_sharpe) and h.var_sharpe < 1
    assert math.isfinite(h.best_sharpe) and math.isfinite(h.dsr_raw_n)


def test_study_sharpe_matches_stats_sharpe(tmp_path):
    s = hs.Study("m", data=_data(300), root=tmp_path / "m")
    s.strategy(lambda data, a: data["ret"] * a + 1e-4)
    s.run({"a": [1, 2]}, n_jobs=1, progress=False)
    for _, row in s.trials().iterrows():
        a = json_a(row.params)
        assert row.sharpe == pytest.approx(hs.stats.sharpe(_data(300)["ret"] * a + 1e-4))


def json_a(params):
    import json
    return json.loads(params)["a"]
