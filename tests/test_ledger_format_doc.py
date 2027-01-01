"""docs/ledger-format.md must describe the real ledger: tables, columns, types, files."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from tests.helpers import store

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
    store.close(s)


def real_schema(db: Path) -> dict[str, dict[str, str]]:
    names = [r[0] for r in store.sql(
        db, "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    return {n: {r[1]: r[2] for r in store.sql(db, f"PRAGMA table_info({n})")} for n in names}


def test_documented_tables_and_columns_match_real_schema(study):
    real = real_schema(study.root / "ledger.sqlite")
    assert documented_tables() == real  # same tables, same columns, same declared types


def test_documented_column_order_matches(study):
    cols = store.columns(study)
    text = doc_text()
    ddl = text[text.index("CREATE TABLE trials"):text.index("CREATE INDEX ix_cache")]
    assert re.findall(r"\b([a-z_]+) (?:INTEGER|TEXT|REAL)", ddl) == cols


def test_documented_index_pragmas_and_files(study):
    def pragma(stmt):
        return store.live(study, stmt)
    assert [r[1] for r in pragma("PRAGMA index_list(trials)")] == ["ix_cache"]
    assert [r[1] for r in pragma("PRAGMA index_list(annotations)")] == ["ix_annotations_key"]
    assert [r[2] for r in pragma("PRAGMA index_info(ix_cache)")] == ["cache_key"]
    assert pragma("PRAGMA journal_mode")[0][0] == "wal"
    assert pragma("PRAGMA user_version")[0][0] == 0
    assert pragma("PRAGMA busy_timeout")[0][0] == 30000
    text = doc_text()
    for needle in ("ledger.sqlite", "returns/<cache_key>.parquet", "HONESTSWEEP_HOME",
                   "`.honestsweep`", "ix_cache", "periods_per_year", "WAL"):
        assert needle in text
    assert (study.root / "ledger.sqlite").is_file()
    assert (study.root / "returns").is_dir()


def test_documented_meta_key_and_parquet_layout(study):
    assert store.meta(study, "periods_per_year") == "252"
    ok = study.trials().query("status == 'ok'")
    assert len(ok) == 2
    files = sorted(p.name for p in (study.root / "returns").iterdir())
    assert files == sorted(f"{k}.parquet" for k in ok["cache_key"])
    assert all(re.fullmatch(r"v1-[0-9a-f]{64}", k) for k in ok["cache_key"])
    df = pd.read_parquet(study.root / "returns" / files[0])
    assert list(df.columns) == ["returns"]
    assert df["returns"].dtype == "float64"
    assert isinstance(df.index, pd.DatetimeIndex)
    failed = study.trials().query("status == 'failed'")
    assert len(failed) == 1 and failed["error"].iloc[0].startswith("ValueError: boom")


def test_code_versions_table_holds_the_normalized_source_once(study):
    study.run({"n": [1, 2, 3, 4]}, n_jobs=1, progress=False)
    rows = store.live(study, "SELECT code_hash, source FROM code_versions")
    assert len(rows) == 1 and rows[0][0] == study.code_hash
    assert rows[0][1].startswith("def strat(data, n):") and "boom" in rows[0][1]
    assert "Table `code_versions`" in doc_text()
    assert study.ledger.code_versions()["source"].iloc[0] == rows[0][1] == study.strategy_source


def test_documented_n_query_matches_n_trials_raw(study):
    study.run({"n": [1, 2, 3]}, n_jobs=1, progress=False)  # failed retry adds a row, not a pair
    n_sql = store.live(study, "SELECT COUNT(*) FROM (SELECT DISTINCT code_hash, params FROM trials)")[0][0]
    assert len(study.trials()) == 4 and n_sql == 3
    res = study.run({"n": [1, 2]}, n_jobs=1, progress=False)
    assert res.honest().n_trials_raw == n_sql


def test_documented_n_query_with_external_trials(study):
    study.add_external_trials(7, "cluster sweep")
    sql = ("SELECT (SELECT COUNT(*) FROM (SELECT DISTINCT code_hash, params FROM trials)) "
           "+ (SELECT COALESCE(SUM(n), 0) FROM external_trials)")
    n_sql = store.live(study, sql)[0][0]
    assert n_sql == 10
    assert study.run({"n": [1, 2, 3]}, n_jobs=1, progress=False).honest().n_trials_raw == n_sql
    assert "SELECT COALESCE(SUM(n), 0) FROM external_trials" in doc_text()


def test_documented_migrations(tmp_path):
    """A ledger from the sweeplab era (no optuna_trial, sweeplab_version) is upgraded in place."""
    root = tmp_path / "old"
    store.make_sweeplab_era_ledger(root, "INSERT INTO trials (study, sweeplab_version) VALUES ('old', '0.0.1')")
    from honestsweep.ledger import Ledger
    led = Ledger(root)
    try:
        cols = store.columns(led)
        assert "sweeplab_version" not in cols and "honestsweep_version" in cols
        assert cols[-3:] == ["run_id", "grid_pos", "optuna_trial"]
        row = store.live(led, "SELECT honestsweep_version, run_id FROM trials")[0]
        assert row == ("0.0.1", None)  # value kept, new columns NULL
    finally:
        led.close()
    text = doc_text()
    for needle in ("sweeplab_version", "honestsweep_version", "run_id", "grid_pos", "optuna_trial"):
        assert needle in text


def test_reset_is_the_documented_exception(study):
    study.reset(confirm=True)
    assert study.trials().empty
    assert store.live(study, "SELECT message FROM events") == [
        ("study reset: history wiped",)]
    assert list((study.root / "returns").iterdir()) == []
