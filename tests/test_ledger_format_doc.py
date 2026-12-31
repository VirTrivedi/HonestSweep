"""docs/ledger-format.md must describe the real ledger: tables, columns, types, files."""
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs

DOC = Path(__file__).resolve().parents[1] / "docs" / "ledger-format.md"


def doc_text() -> str:
    return DOC.read_text(encoding="utf-8")


def documented_tables() -> dict[str, dict[str, str]]:
    """{table: {column: type}} from the '### Table `x`' sections' markdown tables."""
    out: dict[str, dict[str, str]] = {}
    cur = None
    for line in doc_text().splitlines():
        m = re.match(r"^### Table `(\w+)`", line)
        if m:
            cur = m.group(1)
            out[cur] = {}
            continue
        if line.startswith("#"):
            cur = None
        if cur:
            m = re.match(r"^\| `(\w+)` \| (\w+) \|", line)
            if m:
                out[cur][m.group(1)] = m.group(2)
    return out


def strat(data, n):
    if n == 3:
        raise ValueError("boom")
    return data["ret"] * (1 + n / 10)


@pytest.fixture
def study(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=60)
    data = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 60)}, index=idx)
    s = hs.Study("fmt", data=data, root=tmp_path / "fmt")
    s.strategy(strat)
    s.run({"n": [1, 2, 3]}, n_jobs=1, progress=False)
    yield s
    s.ledger.close()


def real_schema(db: Path) -> dict[str, dict[str, str]]:
    con = sqlite3.connect(db)
    try:
        names = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return {n: {r[1]: r[2] for r in con.execute(f"PRAGMA table_info({n})")} for n in names}
    finally:
        con.close()


def test_documented_tables_and_columns_match_real_schema(study):
    real = real_schema(study.root / "ledger.sqlite")
    assert documented_tables() == real  # same tables, same columns, same declared types


def test_documented_column_order_matches(study):
    cols = [r[1] for r in study.ledger.con.execute("PRAGMA table_info(trials)")]
    text = doc_text()
    ddl = text[text.index("CREATE TABLE trials"):text.index("CREATE INDEX ix_cache")]
    assert re.findall(r"\b([a-z_]+) (?:INTEGER|TEXT|REAL)", ddl) == cols


def test_documented_index_pragmas_and_files(study):
    con = study.ledger.con
    assert [r[1] for r in con.execute("PRAGMA index_list(trials)")] == ["ix_cache"]
    assert [r[1] for r in con.execute("PRAGMA index_list(annotations)")] == ["ix_annotations_key"]
    assert [r[2] for r in con.execute("PRAGMA index_info(ix_cache)")] == ["cache_key"]
    assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert con.execute("PRAGMA user_version").fetchone()[0] == 0
    assert con.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    text = doc_text()
    for needle in ("ledger.sqlite", "returns/<cache_key>.parquet", "HONESTSWEEP_HOME",
                   "`.honestsweep`", "ix_cache", "periods_per_year", "WAL"):
        assert needle in text
    assert (study.root / "ledger.sqlite").is_file()
    assert (study.root / "returns").is_dir()


def test_documented_meta_key_and_parquet_layout(study):
    assert study.ledger.get_meta("periods_per_year") == "252"
    ok = study.trials().query("status == 'ok'")
    assert len(ok) == 2
    files = sorted(p.name for p in (study.root / "returns").iterdir())
    assert files == sorted(f"{k}.parquet" for k in ok["cache_key"])
    assert all(len(k) == 64 for k in ok["cache_key"])
    df = pd.read_parquet(study.root / "returns" / files[0])
    assert list(df.columns) == ["returns"]
    assert df["returns"].dtype == "float64"
    assert isinstance(df.index, pd.DatetimeIndex)
    failed = study.trials().query("status == 'failed'")
    assert len(failed) == 1 and failed["error"].iloc[0].startswith("ValueError: boom")


def test_documented_n_query_matches_n_trials_raw(study):
    study.run({"n": [1, 2, 3]}, n_jobs=1, progress=False)  # failed retry adds a row, not a pair
    n_sql = study.ledger.con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT code_hash, params FROM trials)").fetchone()[0]
    assert len(study.trials()) == 4 and n_sql == 3
    res = study.run({"n": [1, 2]}, n_jobs=1, progress=False)
    assert res.honest().n_trials_raw == n_sql


def test_documented_n_query_with_external_trials(study):
    study.add_external_trials(7, "cluster sweep")
    sql = ("SELECT (SELECT COUNT(*) FROM (SELECT DISTINCT code_hash, params FROM trials)) "
           "+ (SELECT COALESCE(SUM(n), 0) FROM external_trials)")
    n_sql = study.ledger.con.execute(sql).fetchone()[0]
    assert n_sql == 10
    assert study.run({"n": [1, 2, 3]}, n_jobs=1, progress=False).honest().n_trials_raw == n_sql
    assert "SELECT COALESCE(SUM(n), 0) FROM external_trials" in doc_text()


def test_documented_migrations(tmp_path):
    """A ledger from the sweeplab era (no optuna_trial, sweeplab_version) is upgraded in place."""
    root = tmp_path / "old"
    (root).mkdir()
    con = sqlite3.connect(root / "ledger.sqlite")
    con.executescript("""
        CREATE TABLE trials (trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
          study TEXT, params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT,
          status TEXT, error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL,
          skew REAL, kurtosis REAL, started_at TEXT, finished_at TEXT, duration REAL,
          sweeplab_version TEXT, python_version TEXT, hostname TEXT);
        INSERT INTO trials (study, sweeplab_version) VALUES ('old', '0.0.1');""")
    con.commit()
    con.close()
    from honestsweep.ledger import Ledger
    led = Ledger(root)
    try:
        cols = [r[1] for r in led.con.execute("PRAGMA table_info(trials)")]
        assert "sweeplab_version" not in cols and "honestsweep_version" in cols
        assert cols[-3:] == ["run_id", "grid_pos", "optuna_trial"]
        row = led.con.execute("SELECT honestsweep_version, run_id FROM trials").fetchone()
        assert row == ("0.0.1", None)  # value kept, new columns NULL
    finally:
        led.close()
    text = doc_text()
    for needle in ("sweeplab_version", "honestsweep_version", "run_id", "grid_pos", "optuna_trial"):
        assert needle in text


def test_reset_is_the_documented_exception(study):
    study.reset(confirm=True)
    assert study.trials().empty
    assert list(study.ledger.con.execute("SELECT message FROM events")) == [
        ("study reset: history wiped",)]
    assert list((study.root / "returns").iterdir()) == []
