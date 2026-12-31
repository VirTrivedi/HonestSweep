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


