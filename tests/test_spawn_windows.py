"""Tests for the 'spawn' start method (the default on Windows and macOS).

These run on every OS in the CI matrix. They force spawn explicitly instead of relying on the
platform default, so Linux CI exercises the same code path a Windows user hits: workers are fresh
interpreters, nothing is inherited by fork, and the strategy must travel through cloudpickle.
"""
import multiprocessing as mp
import os
import re
import sqlite3
import time

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.backends import local

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

NON_ASCII = "h\u00e9llo w\u00f6rld \u65e5\u672c"  # accents, a space and CJK characters


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=120)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 120)}, index=idx)


@pytest.fixture
def spawn_default():
    """Make spawn the process-wide default so ProcessPoolExecutor (no-timeout path) uses it too."""
    prev = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)
    yield
    mp.set_start_method(prev, force=True)


def _children_gone():
    for _ in range(100):
        if not mp.active_children():
            return True
        time.sleep(0.1)
    return False


def _study(root, data, fn, name="t"):
    s = hs.Study(name, data=data, root=root)
    s.strategy(fn)
    return s


# Module-level strategies: picklable by reference, imported afresh in each spawned worker.
def _hang_on_3(data, a):
    if a == 3:
        time.sleep(3600)
    return data["ret"] * (1 + a / 100)


def _die_on_3(data, a):
    if a == 3:
        os._exit(1)
    return data["ret"] * (1 + a / 100)


def _plain(data, a):
    return data["ret"] * (1 + a / 100)


def _ok_trials(s):
    t = s.trials()
    return t[t.status == "ok"]


# -- timeout mode: kill + respawn -------------------------------------------------------------

def test_timeout_mode_uses_spawn_context():
    # run_local's timeout path must keep requesting spawn explicitly, not the platform default.
    import inspect
    assert 'get_context("spawn")' in inspect.getsource(local._run_with_timeout)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_spawned_worker_killed_and_respawned_after_timeout(tmp_path, data, n_jobs):
    # With one worker, trial 4 and 5 can only run if a replacement worker was spawned after the kill.
    s = _study(tmp_path / "s", data, _hang_on_3)
    s.run({"a": [1, 2, 3, 4, 5]}, n_jobs=n_jobs, progress=False, timeout=3)
    t = s.trials()
    bad = t[t.status == "failed"]
    assert len(bad) == 1 and bad.iloc[0].error == "timeout after 3s"
    assert len(_ok_trials(s)) == 4
    assert _children_gone()
    s.ledger.close()


def test_spawned_worker_crash_is_isolated_and_respawned(tmp_path, data):
    s = _study(tmp_path / "s", data, _die_on_3)
    s.run({"a": [1, 3, 4, 5]}, n_jobs=1, progress=False, timeout=60)
    t = s.trials()
    bad = t[t.status == "failed"]
    assert len(bad) == 1 and "worker process died" in bad.iloc[0].error
    assert len(_ok_trials(s)) == 3
    assert _children_gone()
    s.ledger.close()


# -- cloudpickle across spawn ------------------------------------------------------------------

def _make_closure(scale):
    offset = 0.001

    def helper(x):
        return x * scale + offset

    def strat(data, a):
        return helper(data["ret"]) * (1 + a / 100)
    return strat


@pytest.mark.parametrize("timeout", [None, 60])
def test_local_closure_and_lambda_cross_spawn(tmp_path, data, spawn_default, timeout):
    closure = _make_closure(2.0)
    s = _study(tmp_path / "c", data, closure, name="closure")
    s.run({"a": [1, 2, 3]}, n_jobs=2, progress=False, timeout=timeout)
    assert len(_ok_trials(s)) == 3
    # The worker result must equal an in-process evaluation, i.e. the captured values survived.
    key = s.trials().cache_key.iloc[0]
    a = int(re.search(r'"a":\s*(\d+)', s.trials().params.iloc[0]).group(1))
    expected = closure(data, a)
    got = s.ledger.load_returns(key)
    np.testing.assert_allclose(got.values, expected.values)
    s.ledger.close()

    s2 = _study(tmp_path / "l", data, lambda d, a: d["ret"] * (1 + a / 100), name="lam")
    s2.run({"a": [1, 2, 3]}, n_jobs=2, progress=False, timeout=timeout)
    assert len(_ok_trials(s2)) == 3
    s2.ledger.close()


@pytest.mark.parametrize("timeout", [None, 60])
def test_strategy_defined_inside_test_function_crosses_spawn(tmp_path, data, spawn_default, timeout):
    threshold = 0.0

    class Scaler:  # locally defined class instance captured by the strategy
        factor = 3.0

    def local_strategy(data, a):
        r = data["ret"]
        return r.where(r > threshold, r * Scaler.factor) * (1 + a / 100)

    s = _study(tmp_path / "s", data, local_strategy)
    s.run({"a": [1, 2]}, n_jobs=2, progress=False, timeout=timeout)
    assert len(_ok_trials(s)) == 2
    s.ledger.close()


def test_worker_state_is_fresh_interpreter_under_spawn(data):
    # A global mutated in the parent after import must not leak into spawned workers.
    ctx = mp.get_context("spawn")
    local._STATE["marker"] = "parent-only"
    try:
        with ctx.Pool(1) as pool:
            assert pool.apply(_read_marker) is None
    finally:
        local._STATE.pop("marker", None)


def _read_marker():
    return local._STATE.get("marker")


# -- Windows-safe paths ------------------------------------------------------------------------

@pytest.mark.parametrize("home_name", ["with space dir", NON_ASCII])
def test_honestsweep_home_with_spaces_and_non_ascii(tmp_path, monkeypatch, data, home_name):
    home = tmp_path / home_name
    monkeypatch.setenv("HONESTSWEEP_HOME", str(home))
    study_name = f"my study {home_name}"
    s = hs.Study(study_name, data=data)
    s.strategy(_plain)
    s.run({"a": [1, 2, 3]}, n_jobs=2, progress=False, timeout=60)
    assert s.root == home / study_name
    assert (home / study_name / "ledger.sqlite").exists()
    assert len(_ok_trials(s)) == 3
    s.ledger.close()

    # Reopen by name through the env var, as the CLI does, and read the Parquet back.
    s2 = hs.Study.open(study_name, data=data)
    assert len(_ok_trials(s2)) == 3
    for key in _ok_trials(s2).cache_key:
        assert len(s2.ledger.load_returns(key)) == len(data)
    s2.ledger.close()


def test_parquet_file_names_are_windows_safe(tmp_path, data):
    s = _study(tmp_path / "s", data, _plain)
    s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False)
    files = list((tmp_path / "s" / "returns").iterdir())
    assert len(files) == 3
    for f in files:
        # only hex + extension: no reserved characters (<>:"/\|?*), no trailing dot or space
        assert re.fullmatch(r"[0-9a-f]+\.parquet", f.name), f.name
        assert len(f.name) < 100
    s.ledger.close()


@pytest.mark.parametrize("bad", ["a/b", "a\\b", "..", ".", "", "a\0b"])
def test_study_names_with_path_separators_rejected(bad):
    # Both separators are rejected on every OS, so a study made on Linux opens on Windows.
    with pytest.raises(ValueError):
        hs.Study(bad)


# -- SQLite WAL on a path with spaces ----------------------------------------------------------

def _count_rows(db_path):
    con = sqlite3.connect(db_path)
    try:
        return con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    finally:
        con.close()


def test_sqlite_wal_on_path_with_spaces(tmp_path, data):
    root = tmp_path / "dir with spaces" / f"st\u00fcdy {NON_ASCII}"
    s = _study(root, data, _plain)
    assert s.ledger.con.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False)
    # A second connection, in a spawned process, sees committed rows while the writer stays open.
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        assert pool.apply(_count_rows, (str(root / "ledger.sqlite"),)) == 3
    s.ledger.close()
    assert _count_rows(root / "ledger.sqlite") == 3


def _open_and_add(root, a, data_bytes):
    import cloudpickle
    d = cloudpickle.loads(data_bytes)
    s = hs.Study("t", data=d, root=root)
    s.strategy(_plain)
    s.run({"a": [a]}, n_jobs=1, progress=False)
    s.ledger.close()
    return True


def test_concurrent_spawned_writers_on_path_with_spaces(tmp_path, data):
    import cloudpickle
    root = tmp_path / "shared dir" / "new study"  # brand-new study opened by several processes at once
    blob = cloudpickle.dumps(data)
    ctx = mp.get_context("spawn")
    with ctx.Pool(3) as pool:
        res = pool.starmap(_open_and_add, [(root, a, blob) for a in (1, 2, 3)])
    assert res == [True] * 3
    assert _count_rows(root / "ledger.sqlite") == 3
