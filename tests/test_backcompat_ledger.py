"""Backward compatibility of the on-disk ledger.

The fixture in tests/fixtures/ledger_0_1_0 is a REAL ledger written by the released
honestsweep 0.1.0 (installed from PyPI), with the values it produced recorded in
expected.json. These tests open it with the current code and assert nothing changed.

IF A DELIBERATE FORMAT CHANGE BREAKS THIS TEST, ADD A MIGRATION SO OLD LEDGERS KEEP
WORKING. DO NOT REGENERATE THE FIXTURE OR EDIT expected.json TO MAKE IT PASS: the point
of the fixture is that it never changes.

The fixture contains binary files (SQLite, Parquet); they must never go through
line-ending normalization.
"""
import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import cli

FIX = Path(__file__).parent / "fixtures" / "ledger_0_1_0"
EXP = json.loads((FIX / "expected.json").read_text())
REL = 1e-9


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    shutil.copytree(FIX / "legacy", h / "legacy")  # never open the committed fixture in place
    monkeypatch.setenv("HONESTSWEEP_HOME", str(h))
    return h


def dump(home):
    con = sqlite3.connect(home / "legacy" / "ledger.sqlite")
    try:
        return con.execute("SELECT * FROM trials ORDER BY trial_id").fetchall()
    finally:
        con.close()


def opened(home):
    s = hs.Study.open("legacy")
    ok = s.trials()
    ok = ok[ok.status == "ok"]
    s._data_hash = ok.iloc[-1]["data_hash"]
    return s, hs.results.Results(s, int(s.ledger.get_meta("periods_per_year", 252)))


def test_trials_summary(home):
    t = hs.Study.open("legacy").trials()
    assert len(t) == EXP["n_rows"]
    assert (t.status == "ok").sum() == EXP["n_ok"]
    assert (t.status == "failed").sum() == EXP["n_failed"]
    assert t.code_hash.nunique() == EXP["n_code_hashes"] == 2
    assert sorted(t.params) == EXP["params"]
    assert set(t.honestsweep_version) == {"0.1.0"}
    for r in t[t.status == "ok"].itertuples():
        assert r.sharpe == pytest.approx(EXP["trial_sharpes"][r.cache_key], rel=REL)


def test_honest_matches_recorded_values(home):
    _, res = opened(home)
    assert res.ppy == EXP["periods_per_year"]
    h = res.honest().to_dict()
    # effective N comes from KMeans clustering, whose result can differ between scikit-learn
    # versions (seen on the oldest supported one); check it is sane instead of exact
    loose = {"n_trials_effective", "dsr_effective_n"}
    assert 1 <= h["n_trials_effective"] <= EXP["honest"]["n_trials_ok"]
    assert 0 <= h["dsr_effective_n"] <= 1
    for k, want in EXP["honest"].items():
        if k in loose:
            continue
        got = h[k]
        if isinstance(want, float) or want in ("Infinity", "-Infinity", "NaN"):
            assert got == pytest.approx(float(want), rel=REL), k
        else:
            assert got == want, k
    assert h["verdict"] == EXP["honest"]["verdict"]
    assert h["n_trials_raw"] == 15


def test_returns_load(home):
    s, res = opened(home)
    for k in res.ok().cache_key:
        r = s.ledger.load_returns(k)
        assert isinstance(r, pd.Series) and len(r) > 100 and np.isfinite(r).all()


def test_cli(home, capsys, tmp_path):
    assert cli.main(["ls"]) == 0
    assert f"legacy\t{EXP['n_rows']} distinct trials, {EXP['n_rows']} ledger rows" in capsys.readouterr().out
    assert cli.main(["show", "legacy"]) == 0
    out = capsys.readouterr().out
    assert f"{EXP['n_rows']} ledger rows" in out and "15 distinct trials" in out
    assert "1 failed" in out and "2 code version(s)" in out
    rep = tmp_path / "r.html"
    assert cli.main(["report", "legacy", "-o", str(rep)]) == 0
    assert rep.exists() and rep.stat().st_size > 0


def test_opening_and_reporting_does_not_modify_rows(home, tmp_path):
    before = dump(home)
    files = {p.name: p.read_bytes() for p in (home / "legacy" / "returns").glob("*.parquet")}
    _, res = opened(home)
    res.honest()
    res.report(str(tmp_path / "x.html"))
    cli.main(["show", "legacy"])
    assert dump(home) == before
    assert {p.name: p.read_bytes() for p in (home / "legacy" / "returns").glob("*.parquet")} == files


def _third_version(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(3)
    return (sig * r).iloc[lookback + 3:].rolling(hold).mean().dropna()


def test_new_trial_on_top_of_old_ledger(home):
    before = dump(home)
    rng = np.random.default_rng(20240101)
    idx = pd.bdate_range("2020-01-01", periods=300)
    if not hasattr(idx, "as_unit"):
        pytest.skip("pandas < 2 has no datetime64[us] index; the 0.1.0 data hash was recorded with [us]")
    # 0.1.0's ledger was recorded on pandas 3 (datetime64[us] index). The hashed int64 values
    # differ per unit, so pin the unit to make the hash identical on pandas 2.x too.
    data = pd.DataFrame({"ret": rng.normal(0, 0.01, 300)}, index=idx.as_unit("us"))
    s = hs.Study.open("legacy", data=data)
    s.strategy(_third_version)
    res = s.run({"lookback": [5], "hold": [1]}, n_jobs=1, progress=False)
    assert dump(home)[: len(before)] == before  # old rows untouched
    assert len(s.trials()) == EXP["n_rows"] + 1
    h = res.honest()
    assert h.n_trials_raw == 16
    assert res.trials["data_hash"].nunique() == 1  # the seeded data hashes the same as 0.1.0 recorded
    assert len(res.trials) == 16
