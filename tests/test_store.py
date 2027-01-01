"""The storage layer: format stamp and manifest, append-only rows, checksums, batching, close, reset, network FS."""
from __future__ import annotations

import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.errors import (
    LedgerCorruptError,
    LedgerError,
    LedgerReadOnlyError,
    LedgerVersionError,
)
from honestsweep.store import Ledger, fs
from honestsweep.store import sqlite_parquet as sp
from tests.helpers import store

KEY = "v1-" + "a" * 64


def _row(key=KEY, status="ok", **kw):
    r = {"study": "s", "params": "{}", "code_hash": "c", "data_hash": "d", "cache_key": key,
         "status": status, "n_obs": 3, "sharpe": 1.0}
    r.update(kw)
    return r


def _ret():
    return pd.Series([0.01, 0.02, -0.01])


@pytest.fixture
def led(tmp_path):
    lg = Ledger(tmp_path / "s")
    yield lg
    lg.close()


def _strat(data, n):
    if n == 0:
        return data["ret"] * 0.0
    if n == 9:
        raise ValueError("boom")
    return data["ret"] * n


def _study(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=60)
    data = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 60)}, index=idx)
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(_strat)
    return s


# -- format stamp and manifest -------------------------------------------------------------
def test_new_ledger_has_version_stamp_and_manifest(led):
    assert store.one(led, "PRAGMA user_version") == 1
    m = json.loads((led.root / "manifest.json").read_text())
    assert m["format"] == "honestsweep-ledger" and m["schema_version"] == 1
    assert m["hash_schemes"] == [1] and m["created_by"].startswith("honestsweep ") and m["created_at"]
    assert store.live(led, "PRAGMA journal_mode")[0][0] == "wal"


def test_reopen_does_not_rewrite_manifest(tmp_path):
    Ledger(tmp_path).close()
    before = (tmp_path / "manifest.json").read_bytes()
    Ledger(tmp_path).close()
    assert (tmp_path / "manifest.json").read_bytes() == before


def test_missing_manifest_is_a_clear_error(tmp_path):
    Ledger(tmp_path).close()
    (tmp_path / "manifest.json").unlink()
    with pytest.raises(LedgerCorruptError, match="manifest.json is missing"):
        Ledger(tmp_path)


def test_unreadable_or_foreign_manifest_is_a_clear_error(tmp_path):
    Ledger(tmp_path).close()
    (tmp_path / "manifest.json").write_text("{not json")
    with pytest.raises(LedgerCorruptError, match="cannot be read"):
        Ledger(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"format": "other", "schema_version": 1}))
    with pytest.raises(LedgerCorruptError, match="not an honestsweep ledger manifest"):
        Ledger(tmp_path)


def test_manifest_and_database_must_agree(tmp_path):
    Ledger(tmp_path).close()
    m = json.loads((tmp_path / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps({**m, "schema_version": 2}))
    with pytest.raises(LedgerVersionError, match="format 2"):
        Ledger(tmp_path)


def test_newer_database_format_is_refused_and_untouched(tmp_path):
    Ledger(tmp_path).close()
    store.sql(tmp_path, "PRAGMA user_version=2")
    with pytest.raises(LedgerVersionError, match="newer honestsweep"):
        Ledger(tmp_path)
    assert store.one(tmp_path, "PRAGMA user_version") == 2


def test_pre_0_3_ledger_is_refused_not_migrated(tmp_path):
    (tmp_path / "returns").mkdir()
    store.sql(tmp_path, "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY, cache_key TEXT, status TEXT)")
    with pytest.raises(LedgerVersionError, match="before 0.3.0"):
        Ledger(tmp_path)
    assert store.columns(tmp_path) == ["trial_id", "cache_key", "status"]  # nothing altered


def test_read_only_open_checks_the_format_too(tmp_path, monkeypatch):
    Ledger(tmp_path).close()
    store.sql(tmp_path, "PRAGMA user_version=2")
    monkeypatch.setattr(sp, "_can_write", lambda root: False)
    with pytest.raises(LedgerVersionError):
        Ledger(tmp_path)


# -- append-only ---------------------------------------------------------------------------
def test_trials_cannot_be_updated_or_deleted(led):
    led.add(_row(), _ret())
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store.live_exec(led, "UPDATE trials SET sharpe=9")
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store.live_exec(led, "DELETE FROM trials")
    assert led.trials()["sharpe"].tolist() == [1.0]


def test_status_and_failure_kind_are_constrained(led):
    with pytest.raises(sqlite3.IntegrityError):
        led.add(_row(status="weird"))
    with pytest.raises(sqlite3.IntegrityError):
        led.add(_row(status="failed", failure_kind="cosmic-ray"))


def test_forced_replacement_keeps_history_and_checksums(led):
    led.add(_row(sharpe=1.0), pd.Series([0.1, 0.2, 0.3]))
    led.add(_row(sharpe=2.0), pd.Series([0.5, 0.6, 0.7]), replace=True)
    t = led.trials()
    assert len(t) == 2 and t["returns_sha256"].nunique() == 2
    assert led.verify().ok  # only the newest ok row is checked against the file


def test_rows_carry_writer_id_and_increasing_seq(led):
    for i in range(3):
        led.add(_row(key=f"k{i}", status="failed", n_obs=None))
    t = led.trials()
    assert set(t["writer_id"]) == {led.writer_id} and t["seq"].tolist() == [1, 2, 3]
    other = Ledger(led.root)
    other.add(_row(key="k9", status="failed", n_obs=None))
    assert other.writer_id != led.writer_id
    other.close()


# -- checksums and the integrity check -----------------------------------------------------
def test_checksum_is_stored_and_read_back(led):
    led.add(_row(), _ret())
    sha = led.trials()["returns_sha256"][0]
    assert sha == __import__("hashlib").sha256((led.root / "returns" / f"{KEY}.parquet").read_bytes()).hexdigest()
    assert led.load_returns(KEY).tolist() == _ret().tolist()


def test_modified_returns_file_is_refused_on_read_and_reported_by_verify(led):
    led.add(_row(), _ret())
    path = led.root / "returns" / f"{KEY}.parquet"
    pd.Series([9.0, 9.0, 9.0], name="returns").to_frame().to_parquet(path)  # valid file, same length
    with pytest.raises(LedgerCorruptError, match="checksum"):
        led.load_returns(KEY)
    rep = led.verify()
    assert not rep.ok and [p.kind for p in rep.problems] == ["bad_checksum"]


def test_verify_reports_missing_wrong_length_and_orphans(led):
    led.add(_row(key="a1"), _ret())
    led.add(_row(key="a2"), _ret())
    led.add(_row(key="a3"), _ret())
    (led.root / "returns" / "a1.parquet").unlink()
    pd.Series([1.0, 2.0], name="returns").to_frame().to_parquet(led.root / "returns" / "a2.parquet")
    pd.Series([1.0], name="returns").to_frame().to_parquet(led.root / "returns" / "orphan.parquet")
    rep = led.verify()
    assert {(p.cache_key, p.kind) for p in rep.problems} == {("a1", "missing_file"), ("a2", "wrong_length")}
    assert rep.orphans == ["orphan"] and rep.checked == 3 and "missing_file" in str(rep)


def test_healthy_ledger_verifies(led):
    led.add(_row(), _ret())
    rep = led.verify()
    assert rep.ok and rep.checked == 1 and str(rep).startswith("ok")


def test_unsafe_key_is_reported_by_verify(led):
    store.insert_row(led, {"cache_key": "../x", "status": "ok", "n_obs": 1})
    assert [p.kind for p in led.verify().problems] == ["unsafe_key"]


# -- batched lookup ------------------------------------------------------------------------
def test_has_ok_many_matches_has_ok_and_skips_bad_files_and_keys(led):
    for k in ("k1", "k2", "k3"):
        led.add(_row(key=k), _ret())
    led.add(_row(key="kf", status="failed", n_obs=None))
    (led.root / "returns" / "k2.parquet").unlink()
    keys = ["k1", "k2", "k3", "kf", "nope", "../evil", "k1"]
    assert led.has_ok_many(keys) == {"k1", "k3"} == {k for k in keys if led.has_ok(k)}
    assert led.has_ok_many([]) == set()


def test_has_ok_many_chunks_long_key_lists(led, monkeypatch):
    monkeypatch.setattr(sp, "_IN_CHUNK", 2)
    for k in ("k1", "k2", "k3", "k4", "k5"):
        led.add(_row(key=k), _ret())
    assert led.has_ok_many(["k1", "k2", "k3", "k4", "k5", "k6"]) == {"k1", "k2", "k3", "k4", "k5"}


def test_counts(led):
    led.add(_row(key="a"), _ret())
    led.add(_row(key="a2", status="failed", n_obs=None))
    led.add(_row(key="a3", status="failed", n_obs=None))  # same (code_hash, params) as the others
    led.add_external(5, "elsewhere")
    assert led.count_rows() == 3 and led.count_trials() == 1 and led.count_trials(external=True) == 6


# -- failure kinds recorded by Study -------------------------------------------------------
def test_study_records_failure_kind(tmp_path):
    with _study(tmp_path) as s:
        s.run({"n": [0, 1, 9]}, n_jobs=1, progress=False)
        kinds = dict(zip(s.trials()["params"], s.trials()["failure_kind"], strict=True))
    assert kinds['{"n":0}'] == "undefined_vol" and kinds['{"n":9}'] == "strategy"
    assert pd.isna(kinds['{"n":1}'])


def test_failure_kind_from_backend_text():
    from honestsweep.study import _failure_kind
    assert _failure_kind("timeout after 3s") == "timeout"
    assert _failure_kind("worker process died unexpectedly") == "infra"
    assert _failure_kind("ValueError: x") == "strategy" and _failure_kind(None) == "strategy"


# -- close -----------------------------------------------------------------------------------
def test_close_is_idempotent_and_final(tmp_path):
    lg = Ledger(tmp_path)
    assert not lg.closed
    lg.close()
    lg.close()
    assert lg.closed
    with pytest.raises(LedgerError, match="closed"):
        lg.trials()


def test_study_is_a_context_manager_that_closes(tmp_path):
    with _study(tmp_path) as s:
        s.run({"n": [1, 2]}, n_jobs=1, progress=False)
    assert s.ledger.closed
    s.close()  # twice is fine
    with hs.Study.open("t", root=tmp_path / "t") as again:
        assert len(again.trials()) == 2


def test_unclosed_ledger_does_not_warn_when_collected(tmp_path):
    import gc
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Ledger(tmp_path)
        gc.collect()


# -- reset moves the folder aside -------------------------------------------------------------
def test_reset_moves_history_aside_and_keeps_declarations(tmp_path):
    s = _study(tmp_path)
    s.run({"n": [1, 2]}, n_jobs=1, progress=False)
    s.add_external_trials(4, "notebook")
    key = s.trials()["cache_key"][0]
    s.annotate(key, "looked good", ["x"])
    aside = s.reset(confirm=True)
    assert aside.parent == s.root.parent and aside.name.startswith("t.reset-") and aside.is_dir()
    assert s.trials().empty and list((s.root / "returns").iterdir()) == []
    assert s.external_trials()["n"].tolist() == [4] and len(s.annotations()) == 1
    msgs = [r[0] for r in store.live(s, "SELECT message FROM events")]
    assert any(m.startswith("study reset: history moved to t.reset-") for m in msgs)
    with hs.Study.open("t.reset-x", root=aside) as old:  # the old history opens, intact
        assert len(old.trials()) == 2 and len(list((aside / "returns").glob("*.parquet"))) == 2
        assert old.ledger.verify().ok
    s.run({"n": [1]}, n_jobs=1, progress=False)  # the study is usable again, from N = 1
    assert len(s.trials()) == 1 and s.ledger.count_trials() == 1
    s.close()


def test_reset_twice_never_overwrites(tmp_path):
    s = _study(tmp_path)
    a = s.reset(confirm=True)
    b = s.reset(confirm=True)
    assert a != b and a.is_dir() and b.is_dir()
    s.close()


def test_reset_needs_confirm_and_a_writable_ledger(tmp_path):
    s = _study(tmp_path)
    with pytest.raises(ValueError, match="confirm=True"):
        s.reset()
    s.ledger.readonly = True
    with pytest.raises(LedgerReadOnlyError):
        s.reset(confirm=True)
    s.ledger.readonly = False
    s.close()


# -- network filesystems ----------------------------------------------------------------------
def test_fs_type_picks_the_longest_mount_point():
    table = [("/", "ext4"), ("/mnt", "nfs4"), ("/mnt/local", "ext4")]
    assert fs.fs_type(table, Path("/mnt/data/x")) == "nfs4"
    assert fs.fs_type(table, Path("/mnt/local/x")) == "ext4"
    assert fs.fs_type(table, Path("/home/u")) == "ext4" and fs.fs_type([], Path("/x")) is None


def test_darwin_mount_output_is_parsed(monkeypatch):
    out = ("/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)\n"
           "//user@host/share on /Volumes/share (smbfs, nodev, nosuid, mounted by user)\n")
    monkeypatch.setattr(fs.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out})())
    table = fs._mount_table_darwin()
    assert fs.fs_type(table, Path("/Volumes/share/study")) == "smbfs" and fs.fs_type(table, Path("/Users/x")) == "apfs"


def test_network_fs_uses_rollback_journal_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(sp, "network_fs", lambda p: "nfs4")
    lg = Ledger(tmp_path)
    assert store.live(lg, "PRAGMA journal_mode")[0][0] == "delete"
    assert [d.code for d in lg.diagnostics] == ["store.network_fs"]
    lg.add(_row(), _ret())  # writes work in rollback-journal mode
    assert lg.has_ok(KEY)
    lg.close()


def test_study_warns_once_on_a_network_filesystem(tmp_path, monkeypatch):
    from honestsweep import diagnostics as dg
    dg.reset_seen()
    monkeypatch.setattr(sp, "network_fs", lambda p: "smbfs")
    with pytest.warns(UserWarning, match="network filesystem"):
        _study(tmp_path).close()


def test_local_filesystem_has_no_diagnostic(led):
    assert led.diagnostics == []
