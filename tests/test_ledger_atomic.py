"""Unit tests for the ledger's atomic Parquet writes, ok-row guard and run_id allocation."""
from __future__ import annotations

import os
import threading
from pathlib import Path

import pandas as pd
import pytest

from honestsweep.store import Ledger
from honestsweep.store import returns as rmod
from tests.helpers import store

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


def _name(led, key=KEY):
    """File name of the key's newest ok row's returns."""
    return store.returns_file(led, key).name


def test_write_leaves_only_final_file(led):
    led.add(_row(), _ret())
    assert _files(led) == [_name(led)]
    assert list(led.load_returns(KEY)) == list(_ret())


def test_failed_write_cleans_temp_and_keeps_old_file(led, monkeypatch):
    led.add(_row(), _ret())
    old = store.returns_file(led, KEY).read_bytes()

    def boom(self, path, *a, **k):
        Path(path).write_bytes(b"half")  # a partial file exists in the temp name when it fails
        raise RuntimeError("disk full")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(RuntimeError, match="disk full"):
        rmod.write_atomic(led.root, KEY, _ret(5))
    assert _files(led) == [_name(led)]
    assert store.returns_file(led, KEY).read_bytes() == old


def test_leftover_temp_files_are_ignored_by_readers(led):
    led.add(_row(), _ret())
    (led.root / "returns" / f".{KEY}.999-deadbeef.tmp").write_bytes(b"garbage")
    assert led.has_ok(KEY)
    assert list(led.load_returns(KEY)) == list(_ret())
    assert [p.name for p in (led.root / "returns").glob("*.parquet")] == [_name(led)]


def test_replace_permission_error_retried_only_on_windows(led, monkeypatch):
    real = os.replace
    calls = []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("in use")
        return real(a, b)
    monkeypatch.setattr(rmod.os, "replace", flaky)
    from honestsweep.store import layout
    monkeypatch.setattr(layout, "_IS_WINDOWS", True)
    monkeypatch.setattr(layout.time, "sleep", lambda s: None)
    rmod.write_atomic(led.root, KEY, _ret())
    assert len(calls) == 3 and len(_files(led)) == 1 and _files(led)[0].startswith(KEY)

    calls.clear()
    monkeypatch.setattr(layout, "_IS_WINDOWS", False)
    with pytest.raises(PermissionError):
        rmod.write_atomic(led.root, "b" * 64, _ret(4))
    assert len(calls) == 1 and len(_files(led)) == 1 and _files(led)[0].startswith(KEY)  # no retry, temp cleaned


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
    real = rmod.write_atomic

    raced = []

    def write_then_lose_race(root, key, returns):
        sha = real(root, key, returns)
        if not raced:
            raced.append(1)
            other.add(_row(), _ret())
        return sha
    monkeypatch.setattr(rmod, "write_atomic", write_then_lose_race)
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


def test_duplicate_ok_rows_are_readable_and_counted_once(tmp_path):
    lg = Ledger(tmp_path)
    lg.close()
    for seq in (1, 2):
        store.insert_row(tmp_path, {"study": "s", "cache_key": "k", "status": "ok", "seq": seq})
    lg = Ledger(tmp_path)
    assert len(lg.trials()) == 2
    lg.close()
    assert store.trial_count(tmp_path) == 2


def test_ok_row_whose_parquet_vanished_is_re_added(led):
    led.add(_row(), _ret())
    store.returns_file(led, KEY).unlink()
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


def test_returns_file_before_the_first_row_is_harmless(tmp_path):
    """A process killed after writing its first returns file, before its first row, must not lock the study."""
    Ledger(tmp_path).close()
    _ret().rename("returns").to_frame().to_parquet(tmp_path / "returns" / f"{KEY}.parquet")
    import time
    t0 = time.perf_counter()
    lg = Ledger(tmp_path)  # opens at once: nothing was ever recorded, nothing is lost
    assert time.perf_counter() - t0 < 2 and lg.count_rows() == 0
    assert lg.verify().orphans == [KEY]
    lg.add(_row(), _ret())  # and the study carries on
    assert lg.has_ok(KEY)
    lg.close()
