"""Unit tests for the ledger's atomic Parquet writes, ok-row guard and run_id allocation."""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

import pandas as pd
import pytest

from honestsweep import ledger as ledger_mod
from honestsweep.ledger import Ledger

KEY = "a" * 64


def _row(key=KEY, status="ok", **kw):
    r = {"study": "s", "params": "{}", "code_hash": "c", "data_hash": "d", "cache_key": key,
         "status": status, "n_obs": 3}
    r.update(kw)
    return r


def _ret(n=3):
    return pd.Series([0.01 * i for i in range(n)], index=pd.RangeIndex(n))


@pytest.fixture
def led(tmp_path):
    lg = Ledger(tmp_path)
    yield lg
    lg.close()


def _files(led):
    return sorted(p.name for p in (led.root / "returns").iterdir())


def test_write_leaves_only_final_file(led):
    led.add(_row(), _ret())
    assert _files(led) == [f"{KEY}.parquet"]
    assert list(led.load_returns(KEY)) == list(_ret())


def test_failed_write_cleans_temp_and_keeps_old_file(led, monkeypatch):
    led.add(_row(), _ret())
    old = (led.root / "returns" / f"{KEY}.parquet").read_bytes()

    def boom(self, path, *a, **k):
        Path(path).write_bytes(b"half")  # a partial file exists in the temp name when it fails
        raise RuntimeError("disk full")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        led._write_returns(KEY, _ret(5))
    assert _files(led) == [f"{KEY}.parquet"]
    assert (led.root / "returns" / f"{KEY}.parquet").read_bytes() == old


def test_leftover_temp_files_are_ignored_by_readers(led):
    led.add(_row(), _ret())
    (led.root / "returns" / f".{KEY}.999-deadbeef.tmp").write_bytes(b"garbage")
    assert led.has_ok(KEY)
    assert list(led.load_returns(KEY)) == list(_ret())
    assert [p.name for p in (led.root / "returns").glob("*.parquet")] == [f"{KEY}.parquet"]


def test_replace_permission_error_retried_only_on_windows(led, monkeypatch):
    real = os.replace
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in use")
        return real(a, b)
    monkeypatch.setattr(ledger_mod.os, "replace", flaky)
    monkeypatch.setattr(ledger_mod, "_IS_WINDOWS", True)
    monkeypatch.setattr(ledger_mod.time, "sleep", lambda s: None)
    led._write_returns(KEY, _ret())
    assert len(calls) == 3 and _files(led) == [f"{KEY}.parquet"]

    calls.clear()
    monkeypatch.setattr(ledger_mod, "_IS_WINDOWS", False)
    with pytest.raises(PermissionError):
        led._write_returns("b" * 64, _ret())
    assert len(calls) == 1 and _files(led) == [f"{KEY}.parquet"]  # no retry, temp cleaned


def test_second_ok_row_for_same_key_is_not_inserted(led):
    a = led.add(_row(), _ret())
    b = led.add(_row(), _ret())
    assert a == b
    assert len(led.trials()) == 1


def test_replace_appends_ok_row_and_overwrites_parquet(led):
    """A forced rerun (replace=True) bypasses the one-ok-row guard: new row, new Parquet."""
    a = led.add(_row(sharpe=1.0), pd.Series([0.1, 0.2, 0.3]))
    b = led.add(_row(sharpe=2.0), pd.Series([0.5, 0.6, 0.7]), replace=True)
    assert b > a
    assert len(led.trials()) == 2
    assert led.load_returns(KEY).tolist() == [0.5, 0.6, 0.7]
    assert led.has_ok(KEY)


def test_guard_inside_transaction_blocks_stale_precheck(led, monkeypatch):
    """Another process inserts after our has_ok() pre-check but before our transaction."""
    other = Ledger(led.root)
    real = led._write_returns

    def write_then_lose_race(key, returns):
        real(key, returns)
        other.add(_row(), _ret())
    monkeypatch.setattr(led, "_write_returns", write_then_lose_race)
    first = led.add(_row(), _ret())
    t = led.trials()
    assert len(t) == 1 and first == t.trial_id[0]
    other.close()


def test_failed_rows_are_not_deduped(led):
    led.add(_row(status="failed", n_obs=None))
    led.add(_row(status="failed", n_obs=None))
    led.add(_row(), _ret())
    assert len(led.trials()) == 3


def test_next_run_id_unique_and_monotonic(led):
    ids = [led.next_run_id() for _ in range(5)]
    assert ids == [1, 2, 3, 4, 5]


def test_next_run_id_continues_from_old_ledger_without_counter(tmp_path):
    lg = Ledger(tmp_path)
    lg.add(_row(run_id=7), _ret())
    lg.con.execute("DELETE FROM meta WHERE key='last_run_id'")
    lg.con.commit()
    assert lg.next_run_id() == 8
    lg.close()


def test_next_run_id_threads_get_distinct_ids(tmp_path):
    Ledger(tmp_path).close()
    out, errs = [], []

    def work():
        lg = Ledger(tmp_path)
        try:
            for _ in range(10):
                out.append(lg.next_run_id())
        except Exception as e:  # noqa: BLE001
            errs.append(e)
        finally:
            lg.close()
    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and len(out) == 40 and len(set(out)) == 40


def test_old_ledger_with_duplicate_ok_rows_still_opens(tmp_path):
    lg = Ledger(tmp_path)
    cols = "study,cache_key,status"
    with lg.con:
        lg.con.execute(f"INSERT INTO trials ({cols}) VALUES ('s','k','ok')")
        lg.con.execute(f"INSERT INTO trials ({cols}) VALUES ('s','k','ok')")
    lg.close()
    lg = Ledger(tmp_path)
    assert len(lg.trials()) == 2
    lg.close()
    assert sqlite3.connect(tmp_path / "ledger.sqlite").execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 2


def test_ok_row_whose_parquet_vanished_is_re_added(led):
    led.add(_row(), _ret())
    (led.root / "returns" / f"{KEY}.parquet").unlink()
    led.add(_row(), _ret())
    assert len(led.trials()) == 2 and led.has_ok(KEY)


def test_row_inserted_between_seen_read_and_has_ok_is_not_duplicated(led, monkeypatch):
    """Another process records the key after our first look but before has_ok() returns False."""
    other = Ledger(led.root)
    real_has_ok = led.has_ok
    done = []

    def has_ok(key):
        if not done:
            done.append(other.add(_row(), _ret()))
            return False  # a stale answer, as if has_ok had looked just before the insert
        return real_has_ok(key)

    monkeypatch.setattr(led, "has_ok", has_ok)
    rid = led.add(_row(), _ret())
    other.close()
    assert rid == done[0]
    assert len(led.trials()) == 1


def test_fresh_returns_file_waits_for_its_first_row(tmp_path):
    """A second process opening a new study while the first is between Parquet write and row insert."""
    Ledger(tmp_path).close()
    (tmp_path / "returns").mkdir(exist_ok=True)
    _ret().rename("returns").to_frame().to_parquet(tmp_path / "returns" / f"{KEY}.parquet")

    def insert_later():
        import time
        time.sleep(0.4)
        con = sqlite3.connect(tmp_path / "ledger.sqlite", timeout=30)
        cols = ",".join(ledger_mod.COLUMNS)
        row = _row()
        con.execute(f"INSERT INTO trials ({cols}) VALUES ({','.join('?' * len(ledger_mod.COLUMNS))})",
                    [row.get(c) for c in ledger_mod.COLUMNS])
        con.commit()
        con.close()

    t = threading.Thread(target=insert_later)
    t.start()
    lg = Ledger(tmp_path)  # must not raise LedgerError
    t.join()
    lg.close()
