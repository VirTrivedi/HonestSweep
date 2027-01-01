"""Correctness at scale (1.5k trials). honest() is left to the benchmark (it takes ~15 s here).
Asserts counts and cache behaviour, never wall-clock time.

Timings live in benchmarks/bench_large_ledger.py, which is not collected by pytest.
"""
import numpy as np
import pandas as pd

import honestsweep as hs
from honestsweep.cli import main as cli_main

N = 1500
CALLS = []


def trivial(data, seed):
    CALLS.append(seed)
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0005, 0.01, 40), index=data.index[:40])


def test_large_ledger_counts_and_cache(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    CALLS.clear()
    data = pd.DataFrame({"ret": np.zeros(60)}, index=pd.bdate_range("2020-01-01", periods=60))
    s = hs.Study("big", data=data)
    s.strategy(trivial)
    grid = {"seed": list(range(N))}

    res = s.run(grid, n_jobs=1, progress=False)
    assert len(CALLS) == N
    assert len(s.trials()) == N
    assert s.trials()["cache_key"].nunique() == N

    CALLS.clear()
    res = s.run(grid, n_jobs=1, progress=False)  # fully cached: no strategy calls, no new rows
    assert CALLS == []
    assert len(s.trials()) == N
    assert len(res.ok()) == N

    # a partial overlap only runs the new configs
    s.run({"seed": list(range(N + 10))}, n_jobs=1, progress=False)
    assert sorted(CALLS) == list(range(N, N + 10))
    assert len(s.trials()) == N + 10

    t = s.trials()
    assert t[["code_hash", "params"]].drop_duplicates().shape[0] == N + 10  # what honest() counts as N
    assert (t["status"] == "ok").all()

    assert cli_main(["ls"]) == 0
    assert f"big\t{N + 10} distinct trials, {N + 10} ledger rows" in capsys.readouterr().out
    assert cli_main(["show", "big"]) == 0
    assert f"{N + 10} distinct trials" in capsys.readouterr().out
