"""The storage layer: format stamp and manifest, append-only rows, checksums, batching, close, reset, network FS."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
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
    assert sha == __import__("hashlib").sha256(store.returns_file(led, KEY).read_bytes()).hexdigest()
    assert led.load_returns(KEY).tolist() == _ret().tolist()


def test_modified_returns_file_is_refused_on_read_and_reported_by_verify(led):
    led.add(_row(), _ret())
    path = store.returns_file(led, KEY)
    pd.Series([9.0, 9.0, 9.0], name="returns").to_frame().to_parquet(path)  # valid file, same length
    with pytest.raises(LedgerCorruptError, match="checksum"):
        led.load_returns(KEY)
    rep = led.verify()
    assert not rep.ok and [p.kind for p in rep.problems] == ["bad_checksum"]


def test_verify_reports_missing_wrong_length_and_orphans(led):
    led.add(_row(key="a1"), _ret())
    led.add(_row(key="a2"), _ret())
    led.add(_row(key="a3"), _ret())
    store.returns_file(led, "a1").unlink()
    pd.Series([1.0, 2.0], name="returns").to_frame().to_parquet(store.returns_file(led, "a2"))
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
    store.returns_file(led, "k2").unlink()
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
    assert any(m.startswith("study reset: 2 distinct trials moved to t.reset-") for m in msgs)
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
    monkeypatch.setattr(fs, "_mount_executable", lambda: "/sbin/mount")
    monkeypatch.setattr(fs.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out})())
    table = fs._mount_table_darwin()
    assert fs.fs_type(table, Path("/Volumes/share/study")) == "smbfs" and fs.fs_type(table, Path("/Users/x")) == "apfs"


def test_mount_executable_prefers_path_then_system_dirs(monkeypatch):
    monkeypatch.setattr(fs.shutil, "which", lambda name: "/opt/bin/mount")
    assert fs._mount_executable() == "/opt/bin/mount"
    monkeypatch.setattr(fs.shutil, "which", lambda name: None)  # PATH without /sbin
    present = {"/usr/sbin/mount"}
    monkeypatch.setattr(fs.os.path, "isfile", lambda p: p in present)
    monkeypatch.setattr(fs.os, "access", lambda p, mode: True)
    assert fs._mount_executable() == "/usr/sbin/mount"
    present.add("/sbin/mount")
    assert fs._mount_executable() == "/sbin/mount"
    present.clear()
    assert fs._mount_executable() is None


def test_darwin_mount_found_outside_path_is_run_by_absolute_path_no_shell(monkeypatch):
    out = "//u@h/share on /Volumes/share (smbfs, nodev)\n"
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"], seen["kw"] = argv, kw
        return type("R", (), {"stdout": out})()

    monkeypatch.setattr(fs.shutil, "which", lambda name: None)
    monkeypatch.setattr(fs.os.path, "isfile", lambda p: p == "/sbin/mount")
    monkeypatch.setattr(fs.os, "access", lambda p, mode: True)
    monkeypatch.setattr(fs.subprocess, "run", fake_run)
    table = fs._mount_table_darwin()
    assert seen["argv"] == ["/sbin/mount"] and not seen["kw"].get("shell") and seen["kw"]["timeout"] == 5
    assert fs.fs_type(table, Path("/Volumes/share/x")) == "smbfs"


def test_darwin_without_any_mount_program_is_local_not_a_crash(monkeypatch):
    monkeypatch.setattr(fs.shutil, "which", lambda name: None)
    monkeypatch.setattr(fs.os.path, "isfile", lambda p: False)
    assert fs._mount_table_darwin() == []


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


# -- first-open race: a brand-new study opened by many processes at once ---------------------------
def _open_fresh(root):
    from honestsweep.store import Ledger as L
    with L(root) as lg:
        return lg.count_rows()


def test_many_processes_open_a_brand_new_study_at_once(tmp_path):
    """Regression: an opener must never see a half-created ledger as a pre-0.3.0 one."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(6) as pool:
        for i in range(20):
            root = tmp_path / f"s{i}"
            assert pool.map(_open_fresh, [root] * 6) == [0] * 6
            assert json.loads((root / "manifest.json").read_text())["schema_version"] == 1


def test_empty_sqlite_file_being_initialised_by_another_thread_is_waited_for(tmp_path):
    """An empty (0-table) file is a fresh ledger in the making, not an old one; a file with tables
    and no version is old."""
    import sqlite3
    import threading
    import time as _time
    root = tmp_path / "s"
    (root / "returns").mkdir(parents=True)
    db = root / "ledger.sqlite"
    sqlite3.connect(db).close()  # a 0-byte database

    hold = sqlite3.connect(db, timeout=5, isolation_level=None, check_same_thread=False)
    hold.execute("BEGIN IMMEDIATE")  # the "other process": mid-way through creating the ledger
    from honestsweep.store.schema import DDL
    for stmt in DDL:
        hold.execute(stmt)

    def finish():
        _time.sleep(0.5)
        hold.execute("PRAGMA user_version=1")
        from honestsweep.store import manifest
        manifest.write(root)
        hold.execute("COMMIT")
        hold.close()

    t = threading.Thread(target=finish)
    t.start()
    with Ledger(root) as lg:  # must wait for the commit, then validate, not raise LedgerVersionError
        assert lg.count_rows() == 0
    t.join()


def test_tables_without_a_version_in_one_snapshot_is_still_refused(tmp_path):
    (tmp_path / "returns").mkdir()
    store.sql(tmp_path, "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY)")
    with pytest.raises(LedgerVersionError, match="before 0.3.0"):
        Ledger(tmp_path)


# -- B1: first-open race, stronger probe ------------------------------------------------------------
def _create_many(args):
    base, n = args
    for i in range(n):
        Ledger(Path(base) / f"s{i}").close()
    return n


def test_many_processes_each_create_many_fresh_studies_at_once(tmp_path):
    """Probe that failed in about 1 of 200 opens before the version and tables were read in one snapshot."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    with ctx.Pool(6) as pool:
        for run in range(3):
            base = tmp_path / f"run{run}"
            assert pool.map(_create_many, [(str(base), 30)] * 6) == [30] * 6
            assert all((base / f"s{i}" / "manifest.json").exists() for i in range(30))


# -- S1: content-addressed returns files --------------------------------------------------------------
def test_race_loser_never_overwrites_the_winners_file(led, monkeypatch):
    from honestsweep.store import returns as rmod
    other = Ledger(led.root)
    real = rmod.write_atomic
    raced = []

    def write_then_lose_race(root, key, series):
        sha = real(root, key, series)
        if not raced:
            raced.append(1)
            other.add(_row(), pd.Series([0.5, 0.6, 0.7]))  # the winner: different bytes, same key
        return sha
    monkeypatch.setattr(rmod, "write_atomic", write_then_lose_race)
    rid = led.add(_row(), _ret())
    assert rid == other.trials().trial_id[0] and len(led.trials()) == 1
    assert led.load_returns(KEY).tolist() == [0.5, 0.6, 0.7]
    rep = led.verify()
    assert rep.ok and len(rep.orphans) == 1  # the loser's file is an unreferenced orphan
    assert led.has_ok(KEY)
    other.close()


def test_interrupted_forced_rerun_leaves_the_old_row_valid(led, monkeypatch):
    from honestsweep.errors import LedgerBusyError
    from honestsweep.store import returns as rmod
    led.add(_row(), _ret())
    rmod.write_atomic(led.root, KEY, pd.Series([9.0, 9.0, 9.0]))  # a crash right after the file, before the row
    assert led.verify().ok and led.load_returns(KEY).tolist() == _ret().tolist()

    def busy(*a, **k):
        raise LedgerBusyError("locked")
    monkeypatch.setattr(sp, "write_txn", busy)
    with pytest.raises(LedgerBusyError):
        led.add(_row(), pd.Series([7.0, 7.0, 7.0]), replace=True)
    monkeypatch.undo()
    rep = led.verify()
    assert rep.ok and len(rep.orphans) == 2 and led.has_ok(KEY)
    assert led.load_returns(KEY).tolist() == _ret().tolist()


def test_reader_during_forced_sweep_never_sees_corruption(tmp_path):
    import threading
    writer = Ledger(tmp_path / "s")
    writer.add(_row(), _ret())
    stop, errors, reads = threading.Event(), [], [0]

    def read_loop():
        reader = Ledger(tmp_path / "s")  # a connection belongs to the thread that made it
        while not stop.is_set():
            try:
                reader.load_returns(KEY)
                reads[0] += 1
            except Exception as e:  # noqa: BLE001
                errors.append(e)
                break
        reader.close()

    t = threading.Thread(target=read_loop)
    t.start()
    for i in range(40):
        writer.add(_row(), pd.Series([float(i), 0.1, 0.2]), replace=True)
    stop.set()
    t.join()
    assert errors == [] and reads[0] > 0 and writer.verify().ok
    writer.close()


def test_forced_rerun_keeps_the_superseded_file(led):
    led.add(_row(), pd.Series([0.1, 0.2, 0.3]))
    first = store.returns_file(led, KEY)
    led.add(_row(), pd.Series([0.5, 0.6, 0.7]), replace=True)
    assert first.exists() and store.returns_file(led, KEY) != first
    rep = led.verify()
    assert rep.ok and rep.orphans == []  # the old one is history (an older row's), not an orphan
    assert rep.superseded == [first.name.removesuffix(".parquet")]


# -- S2: a kill during the first trial does not lock the study -----------------------------------------
_KILL_CHILD = """
import os, signal, sys
import pandas as pd
from honestsweep.store import Ledger, returns
led = Ledger(sys.argv[1])
key = "v1-" + "a" * 64
ser = pd.Series([0.01, 0.02, -0.01])
returns.write_atomic(led.root, key, ser)
if sys.argv[2] == "mid_txn":
    led.con.execute("BEGIN IMMEDIATE")
    led.con.execute("INSERT INTO trials (cache_key, status, writer_id, seq) VALUES (?, 'ok', 'w', 1)", (key,))
os.kill(os.getpid(), signal.SIGKILL)
"""


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGKILL"), reason="needs SIGKILL")
@pytest.mark.parametrize("mode", ["after_file", "mid_txn"])
def test_kill_during_the_first_trial_leaves_a_study_that_opens(tmp_path, mode):
    import subprocess
    import sys
    import time as _time
    root = tmp_path / "s"
    p = subprocess.run([sys.executable, "-c", _KILL_CHILD, str(root), mode], capture_output=True, text=True)
    assert p.returncode == -9, p.stderr
    t0 = _time.perf_counter()
    with Ledger(root) as lg:
        assert _time.perf_counter() - t0 < 2  # no 3 s stall, no LostHistoryError
        assert lg.count_rows() == 0 and len(lg.verify().orphans) == 1
        assert json.loads((root / "manifest.json").read_text())["first_write_done"] is False
        lg.add(_row(), _ret())
        assert json.loads((root / "manifest.json").read_text())["first_write_done"] is True


def test_history_lost_after_the_first_trial_is_still_detected(tmp_path):
    from honestsweep.errors import LedgerLostHistoryError
    root = tmp_path / "s"
    with Ledger(root) as lg:
        lg.add(_row(), _ret())
    (root / "ledger.sqlite").write_bytes(b"")
    with pytest.raises(LedgerLostHistoryError):
        Ledger(root)


# -- S3: a handle opened before a reset is refused ----------------------------------------------------
def test_write_through_a_stale_handle_after_reset_is_refused(tmp_path):
    a = Ledger(tmp_path / "s")
    a.add(_row(), _ret())
    b = Ledger(tmp_path / "s")
    _release_files(a)
    aside = b.reset()
    for attempt in (lambda: a.add(_row(key="k2"), _ret()), lambda: a.set_meta("x", 1), a.next_run_id):
        with pytest.raises(LedgerError, match="reset or moved while this handle was open"):
            attempt()
    assert list((tmp_path / "s" / "returns").iterdir()) == []  # nothing leaked into the new folder
    with Ledger(aside) as old:
        assert old.count_rows() == 1
    a.close()
    b.close()


# -- S4 / N-items ---------------------------------------------------------------------------------------
def test_ls_hides_folders_reset_moved_aside(tmp_path, monkeypatch, capsys):
    from honestsweep.cli import main
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    s = hs.Study("demo")
    s.add_external_trials(1, "x")
    aside = s.reset(confirm=True)
    s.close()
    assert main(["ls"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("demo\t") and ".reset-" not in out
    assert main(["ls", "--all"]) == 0
    assert aside.name in capsys.readouterr().out


def test_is_reset_folder():
    from honestsweep.store import is_reset_folder
    assert is_reset_folder("demo.reset-20270101T000000Z") and is_reset_folder("demo.reset-20270101T000000Z-3")
    assert not is_reset_folder("demo") and not is_reset_folder("my.reset-study")


def test_failed_rename_leaves_no_false_event_and_a_usable_ledger(tmp_path, monkeypatch):
    lg = Ledger(tmp_path / "s")
    lg.add_external(2, "r")

    def no(a, b):
        raise PermissionError("read-only parent")
    monkeypatch.setattr(sp.os, "rename", no)
    with pytest.raises(LedgerError, match="cannot move"):
        lg.reset()
    monkeypatch.undo()
    assert store.live(lg, "SELECT COUNT(*) FROM events") == [(0,)]
    assert lg.external_total() == 2
    lg.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot rename the current directory")
def test_reset_of_a_dot_root(tmp_path, monkeypatch):
    (tmp_path / "study").mkdir()
    monkeypatch.chdir(tmp_path / "study")
    lg = Ledger(".")
    lg.add_external(2, "r")
    aside = lg.reset()
    assert aside.parent == (tmp_path).resolve() and aside.is_dir()
    assert lg.root == (tmp_path / "study").resolve() and lg.external_total() == 2
    lg.add(_row(), _ret())
    lg.close()


def test_refused_open_creates_nothing(tmp_path):
    root = tmp_path / "junk"
    root.mkdir()
    (root / "ledger.sqlite").write_bytes(b"this is not a database" * 100)
    with pytest.raises(LedgerCorruptError):
        Ledger(root)
    assert sorted(p.name for p in root.iterdir()) == ["ledger.sqlite"]


def test_proc_mounts_octal_escapes_and_more_network_types(tmp_path, monkeypatch):
    from pathlib import PurePosixPath
    table = fs.parse_proc_mounts("srv:/x /mnt/my\\040share\\011tab nfs4 rw 0 0\n/dev/sda1 / ext4 rw 0 0\n")
    assert table == [("/mnt/my share\ttab", "nfs4"), ("/", "ext4")]
    # the table and the path are passed explicitly (pure POSIX paths), so this is the same on every platform
    assert fs.fs_type(table, PurePosixPath("/mnt/my share\ttab/study")) == "nfs4"
    assert fs.fs_type(table, PurePosixPath("/home/me/study")) == "ext4"
    assert fs.fs_type([("/", "virtiofs")], PurePosixPath("/x/y")) == "virtiofs"
    assert {"virtiofs", "prl_fs", "vmhgfs", "afs", "nfs4"} <= set(fs.NETWORK_TYPES)


def test_windows_extended_unc_path_is_remote():
    assert fs._windows_remote(Path("\\\\?\\UNC\\server\\share\\study")) == "unc"
    assert fs._windows_remote(Path("\\\\server\\share\\study")) == "unc"


def test_network_fs_diagnostic_says_when_wal_could_not_be_left(tmp_path, monkeypatch):
    first = Ledger(tmp_path)  # a local open: WAL, and still open
    monkeypatch.setattr(sp, "network_fs", lambda p: "nfs4")
    second = Ledger(tmp_path)
    (d,) = second.diagnostics
    mode = store.live(second, "PRAGMA journal_mode")[0][0]
    assert d.code == "store.network_fs" and d.details["wal_kept"] == (mode == "wal")
    assert ("could not be switched" in d.message) == (mode == "wal")
    first.close()
    second.close()


# -- N8: reading never changes a ledger -----------------------------------------------------------------
def test_opening_and_reporting_does_not_modify_the_ledger(tmp_path):
    import hashlib

    def snapshot(root):
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith(("-wal", "-shm"))}
    s = _study(tmp_path)
    s.run({"n": [1, 2, 3]}, n_jobs=1, progress=False)
    s.close()
    before = snapshot(tmp_path / "t")
    with hs.Study.open("t", data=s.data, root=tmp_path / "t") as again:
        again.strategy(_strat)
        res = again.results()
        res.honest()
        res.report(str(tmp_path / "r.html"))
        again.trials()
        again.ledger.verify()
    assert snapshot(tmp_path / "t") == before


# -- round 3: reset guard, Windows retries, first-write marker failures ------------------------------------
def test_reset_through_a_stale_handle_is_refused(tmp_path):
    e, o = Ledger(tmp_path / "s"), Ledger(tmp_path / "s")
    _release_files(o)
    aside = e.reset()
    e.add(_row(), _ret())  # a live study in the new folder
    with pytest.raises(LedgerError, match="reset or moved while this handle was open"):
        o.reset()
    assert e.count_rows() == 1 and (tmp_path / "s" / "ledger.sqlite").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["s", aside.name])
    e.close()
    o.close()


def _release_files(h):
    """Windows cannot move a folder while a file in it is open. Close the stale handle's SQLite connection
    (its file locks) but keep the handle object, so the stale-handle guard is still what gets tested."""
    if sys.platform == "win32":
        h._con.close()


def test_reset_rename_is_retried_on_windows_only(tmp_path, monkeypatch):
    from honestsweep.store import layout
    monkeypatch.setattr(layout.time, "sleep", lambda s: None)
    real = os.rename
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError("in use")
        return real(a, b)
    lg = Ledger(tmp_path / "s")
    monkeypatch.setattr(sp.os, "rename", flaky)
    monkeypatch.setattr(layout, "_IS_WINDOWS", True)
    aside = lg.reset()
    assert len(calls) == 3 and aside.is_dir()
    calls.clear()
    monkeypatch.setattr(layout, "_IS_WINDOWS", False)
    with pytest.raises(LedgerError, match="cannot move.*Windows"):
        lg.reset()
    assert len(calls) == 1 and lg.count_rows() == 0
    lg.close()


def _flaky_replace(real, fails):
    calls = []

    def replace(a, b):
        calls.append(1)
        if len(calls) <= fails:
            raise PermissionError("in use")
        return real(a, b)
    return replace, calls


def test_manifest_replace_is_retried_on_windows_only(tmp_path, monkeypatch):
    from honestsweep.store import layout, manifest
    monkeypatch.setattr(layout.time, "sleep", lambda s: None)
    real = os.replace
    monkeypatch.setattr(layout, "_IS_WINDOWS", True)
    fn, calls = _flaky_replace(real, 3)
    monkeypatch.setattr(manifest.os, "replace", fn)
    manifest.write(tmp_path)
    assert len(calls) == 4 and manifest.read(tmp_path)["first_write_done"] is False
    monkeypatch.setattr(layout, "_IS_WINDOWS", False)
    fn, calls = _flaky_replace(real, 1)
    monkeypatch.setattr(manifest.os, "replace", fn)
    with pytest.raises(PermissionError):
        manifest.mark_first_write(tmp_path)
    assert len(calls) == 1


def test_manifest_read_is_retried_on_windows(tmp_path, monkeypatch):
    from honestsweep.store import layout, manifest
    manifest.write(tmp_path)
    monkeypatch.setattr(layout.time, "sleep", lambda s: None)
    monkeypatch.setattr(layout, "_IS_WINDOWS", True)
    real = Path.read_text
    calls = []

    def read_text(self, *a, **k):
        calls.append(1)
        if len(calls) <= 2:
            raise PermissionError("in use")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "read_text", read_text)
    assert manifest.read(tmp_path)["format"] == "honestsweep-ledger" and len(calls) == 3


def test_failed_first_write_marker_does_not_fail_a_committed_trial(tmp_path, monkeypatch):
    from honestsweep.store import manifest

    def boom(root):
        raise PermissionError("sharing violation")
    lg = Ledger(tmp_path / "s")
    monkeypatch.setattr(manifest, "mark_first_write", boom)
    rid = lg.add(_row(), _ret())
    assert rid and lg.has_ok(KEY)
    lg.close()
    monkeypatch.undo()
    assert json.loads((tmp_path / "s" / "manifest.json").read_text())["first_write_done"] is False
    with Ledger(tmp_path / "s") as again:  # the next open heals the marker
        assert again.count_rows() == 1
    assert json.loads((tmp_path / "s" / "manifest.json").read_text())["first_write_done"] is True


def test_returns_file_name_uses_a_16_digit_hash(led):
    led.add(_row(), _ret())
    name = store.returns_file(led, KEY).name
    assert name.removeprefix(KEY + ".").removesuffix(".parquet") == led.con.execute(
        "SELECT returns_sha256 FROM trials").fetchone()[0][:16]


def test_reset_restarts_n_at_the_external_count_and_says_so(tmp_path):
    s = _study(tmp_path)
    s.run({"n": [1, 2, 3]}, n_jobs=1, progress=False)
    s.add_external_trials(4, "notebook")
    assert s.honest().n_trials_raw == 7
    aside = s.reset(confirm=True)
    msgs = [r[0] for r in store.live(s, "SELECT message FROM events")]
    assert f"study reset: 3 distinct trials moved to {aside.name}" in msgs
    s.run({"n": [1]}, n_jobs=1, progress=False)
    h = s.honest()
    assert h.n_trials_raw == 5  # 1 new trial + the 4 carried external; the 3 moved ones are gone
    d = [x for x in h.diagnostics if x.code == "study.reset_drops_n"]
    assert len(d) == 1 and d[0].severity == "info"
    assert d[0].details["n_moved"] == 3 and d[0].details["n_external"] == 4
    assert "3 distinct trials" in d[0].message and aside.name in d[0].message
    assert "study.reset_drops_n" in [x["code"] for x in h.to_dict()["diagnostics"]]


def test_reset_of_an_empty_study_has_no_drop_diagnostic(tmp_path):
    s = _study(tmp_path)
    s.reset(confirm=True)
    msgs = [r[0] for r in store.live(s, "SELECT message FROM events")]
    assert any(m.startswith("study reset: 0 distinct trials moved to ") for m in msgs)
    s.run({"n": [1, 2]}, n_jobs=1, progress=False)
    assert all(x.code != "study.reset_drops_n" for x in s.honest().diagnostics)


def test_reset_docstring_states_that_n_restarts():
    doc = " ".join(hs.Study.reset.__doc__.split())
    assert "After a reset, N restarts" in doc and "add_external_trials" in doc


@pytest.mark.parametrize("hook", ["count", "manifest"])
def test_open_racing_the_first_write_is_not_lost_history(tmp_path, monkeypatch, hook):
    """A second process opening while the first process commits its very first row and sets
    first_write_done must not see a stale empty count plus a fresh marker as lost history."""
    from honestsweep.store import integrity, manifest
    root = tmp_path / "s"
    Ledger(root).close()  # empty, marker unset
    real_count, real_read = integrity._trial_count, manifest.read
    fired = []

    def first_write():
        fired.append(1)
        monkeypatch.setattr(integrity, "_trial_count", real_count)
        monkeypatch.setattr(manifest, "read", real_read)
        with Ledger(root) as w:
            w.add(_row(), _ret())  # commits the row and sets the marker

    def stale_count(con):
        n = real_count(con)
        if not fired:
            first_write()
        return n

    def stale_read(r):
        body = real_read(r)
        if not fired:
            first_write()
        return body

    if hook == "count":
        monkeypatch.setattr(integrity, "_trial_count", stale_count)
    else:
        monkeypatch.setattr(manifest, "read", stale_read)
    with Ledger(root) as lg:  # must not raise (before the fix the "count" case raised LedgerLostHistoryError)
        assert lg.count_rows() == len(fired)  # the count hook cannot fire once the marker is read first
