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
    assert re.findall(r"\b([a-z0-9_]+) (?:INTEGER|TEXT|REAL)", ddl) == cols


def test_documented_index_pragmas_and_files(study):
    def pragma(stmt):
        return store.live(study, stmt)
    assert sorted(r[1] for r in pragma("PRAGMA index_list(trials)")) == ["ix_cache", "sqlite_autoindex_trials_1"]
    assert [r[1] for r in pragma("PRAGMA index_list(annotations)")] == ["ix_annotations_key"]
    assert [r[2] for r in pragma("PRAGMA index_info(ix_cache)")] == ["cache_key"]
    assert pragma("PRAGMA journal_mode")[0][0] == "wal"
    assert pragma("PRAGMA user_version")[0][0] == 1
    assert pragma("PRAGMA busy_timeout")[0][0] == 30000
    text = doc_text()
    for needle in ("ledger.sqlite", "returns/<cache_key>.<sha256[:16]>.parquet", "HONESTSWEEP_HOME",
                   "`.honestsweep`", "ix_cache", "periods_per_year", "WAL"):
        assert needle in text
    assert (study.root / "ledger.sqlite").is_file()
    assert (study.root / "returns").is_dir()


def test_documented_meta_key_and_parquet_layout(study):
    assert store.meta(study, "periods_per_year") == "252"
    ok = study.trials().query("status == 'ok'")
    assert len(ok) == 2
    files = sorted(p.name for p in (study.root / "returns").iterdir())
    assert files == sorted(f"{k}.{sha[:16]}.parquet" for k, sha in zip(ok["cache_key"], ok["returns_sha256"], strict=True))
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


def test_reset_moves_the_folder_aside_as_documented(study):
    aside = study.reset(confirm=True)
    assert store.trial_count(aside) == 3
    assert study.trials().empty
    assert [m.split(" to ")[0] for (m,) in store.live(study, "SELECT message FROM events")] == [
        "study reset: 3 distinct trials moved"]
    assert list((study.root / "returns").iterdir()) == []


def test_documented_manifest_and_triggers(study):
    import json
    text = doc_text()
    m = json.loads((study.root / "manifest.json").read_text())
    assert set(m) == {"format", "schema_version", "hash_schemes", "created_by", "created_at", "first_write_done"}
    for needle in ("honestsweep-ledger", "trials_no_update", "trials_no_delete", "LedgerVersionError",
                   "Network filesystems", "writer_id", "returns_sha256", "failure_kind"):
        assert needle in text


def test_proposals_table_is_documented_with_its_ddl_and_triggers(study):
    text = doc_text()
    assert "proposals" in documented_tables()
    start = text.index("CREATE TABLE proposals")
    block = text[start:text.index("```", start)]
    from honestsweep.store.schema import PROPOSALS_DDL

    def norm(sql: str) -> str:
        return re.sub(r"\s+", " ", sql.replace("IF NOT EXISTS ", "")).strip().rstrip(";")
    documented = [norm(x) for x in re.split(r"(?<=\);)\n|(?<=END;)\n", block.strip()) if x.strip()]
    assert documented == [norm(x) for x in PROPOSALS_DDL]
    for needle in ("proposals_no_update", "proposals_no_delete", "Table `proposals`", "format 1", "0.4.x"):
        assert needle in text
    names = {r[0] for r in store.sql(study.root / "ledger.sqlite", "SELECT name FROM sqlite_master")}
    assert {"proposals", "proposals_no_update", "proposals_no_delete"} <= names


def test_proposals_table_is_optional_for_validation(tmp_path):
    """A ledger without the table (what 0.4.x wrote) opens without anything being added to it."""
    s = hs.Study("old", data=None, root=tmp_path / "old")
    root = s.root
    store.close(s)
    store.script(root / "ledger.sqlite", "DROP TRIGGER proposals_no_update; DROP TRIGGER proposals_no_delete; "
                                         "DROP TABLE proposals;")
    s = hs.Study("old", data=None, root=root)
    try:
        assert s.ledger.proposals().empty
        assert "proposals" not in real_schema(root / "ledger.sqlite")
    finally:
        store.close(s)
