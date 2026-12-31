"""force=True: the latest ok result wins on every read path; N does not grow."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.cli import main

CALLS = {"n": 0}


def drifting(data, k):
    CALLS["n"] += 1  # nondeterministic: different output on every call
    return data["ret"].rolling(k).mean().shift(1).fillna(0) + 0.001 * CALLS["n"] * (data["ret"] > 0)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 300)}, index=pd.bdate_range("2018-01-01", periods=300))


@pytest.fixture
def study(tmp_path, data, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    CALLS["n"] = 0
    s = hs.Study("f", data=data)
    s.strategy(drifting)
    return s


def test_forced_rerun_replaces_results_and_keeps_history(study):
    grid = {"k": [5, 10, 20]}
    r1 = study.run(grid, n_jobs=1, progress=False)
    old = r1.ok().set_index("params")["sharpe"].to_dict()
    old_ret = r1.best_returns().copy()
    n1 = r1.honest().n_trials_raw
    r2 = study.run(grid, n_jobs=1, progress=False, force=True)
    new = r2.ok().set_index("params")["sharpe"].to_dict()
    assert new != old and len(r2.ok()) == 3
    assert len(study.trials()) == 6  # history kept
    assert r2.honest().n_trials_raw == n1 == 3  # N does not grow
    assert r2.honest().n_trials_ok == 3
    # stored returns match the latest row, not the first
    best = r2.best()
    assert not r2.best_returns().equals(old_ret) or best["params"] != r1.best()["params"]
    stored = study.ledger.load_returns(best["cache_key"])
    assert float(stored.mean() / stored.std(ddof=1)) == pytest.approx(best["sharpe"])
    assert r2.returns_matrix().shape[1] == 3
    # results() from a fresh Study sees the same
    s2 = hs.Study.open("f", data=study.data)
    s2.strategy(drifting)
    assert s2.results().best()["sharpe"] == best["sharpe"]


def test_forced_failure_keeps_latest_ok(study):
    study.run({"k": [5]}, n_jobs=1, progress=False)
    sh = study.results().best()["sharpe"]
    study.ledger.add({"study": "f", "params": json.dumps({"k": 5}), "code_hash": study._code_hash,
                      "data_hash": study._data_hash,
                      "cache_key": hs.hashing.cache_key(study._code_hash, study._data_hash, {"k": 5}),
                      "status": "failed", "error": "boom"})
    assert study.results().best()["sharpe"] == sh
    assert len(study.results().ok()) == 1


def test_report_and_cli_use_latest(study, tmp_path, capsys):
    grid = {"k": [5, 10, 20]}
    study.run(grid, n_jobs=1, progress=False)
    r = study.run(grid, n_jobs=1, progress=False, force=True)
    expect = r.honest().best_sharpe
    html = r.report(str(tmp_path / "r.html"))
    assert Path(html).read_text(encoding="utf-8").count("<tr") >= 4
    assert main(["show", "f", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["best_sharpe"] == pytest.approx(expect)
    assert out["n_trials_raw"] == 3
    assert main(["show", "f"]) == 0
    assert "6 ledger rows, 3 distinct trials" in capsys.readouterr().out
    assert main(["export", "f", "--format", "json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 6  # export keeps every history row
