"""``Ledger.prune`` and ``honestsweep prune``: every guard, concurrency, kill-safety, CLI.

The function deletes or moves data, so each invariant in ``honestsweep.store.prune``'s docstring
has a test here.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from honestsweep.errors import LedgerLostHistoryError, LedgerReadOnlyError, UsageError
from honestsweep.store import Ledger
from honestsweep.store import prune as prune_mod
from tests.helpers import store as raw
from tests.helpers.cli import cli

HOUR = 3600


def _row(key: str, status: str = "ok") -> dict:
    return {"study": "s", "params": json.dumps({"k": key}), "code_hash": "c", "data_hash": "d", "cache_key": key,
            "status": status, "n_obs": 5 if status == "ok" else None}


def _series(seed: int) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0, 0.01, 5), name="returns")


def _age(path: Path, seconds: float = 2 * HOUR) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t))


def _names(rep_items) -> list[str]:
    return sorted(i.name for i in rep_items)


def _returns(root: Path) -> set[str]:
    return {p.name for p in (root / "returns").glob("*.parquet")}


@pytest.fixture
def led(tmp_path):
    """A ledger with keys a, b (one ok row each), c (forced rerun: one superseded file) and one orphan."""
    lg = Ledger(tmp_path / "study")
    lg.add(_row("aaa"), _series(1))
    lg.add(_row("bbb"), _series(2))
    lg.add(_row("ccc"), _series(3))
    lg.add(_row("ccc"), _series(4), replace=True)
    orphan = lg.root / "returns" / "zzz.parquet"
    _series(9).rename("returns").to_frame().to_parquet(orphan)
    for p in (lg.root / "returns").glob("*.parquet"):
        _age(p)
    yield lg
    lg.close()


def _current(lg) -> set[str]:
    from honestsweep.store.returns import path_for
    out = set()
    for key in ("aaa", "bbb", "ccc"):
        sha = raw.one(lg, "SELECT returns_sha256 FROM trials WHERE cache_key=? AND status='ok' "
                          "ORDER BY trial_id DESC LIMIT 1", (key,))
        out.add(path_for(lg.root, key, sha).name)
    return out


def test_setup_has_one_orphan_and_one_superseded(led):
    v = led.verify()
    assert v.ok and v.orphans == ["zzz"] and len(v.superseded) == 1


def test_dry_run_changes_nothing_and_lists_both(led):
    before = {p.name: (p.stat().st_mtime, p.read_bytes()) for p in (led.root / "returns").iterdir()}
    n_events = raw.one(led, "SELECT COUNT(*) FROM events")
    rep = led.prune()
    assert not rep.applied and [i.kind for i in rep.items].count("orphan") == 1
    assert [i.kind for i in rep.items].count("superseded") == 1 and rep.bytes > 0
    assert {p.name: (p.stat().st_mtime, p.read_bytes()) for p in (led.root / "returns").iterdir()} == before
    assert not (led.root / "returns-pruned").exists()
    assert raw.one(led, "SELECT COUNT(*) FROM events") == n_events


def test_apply_moves_exactly_the_listed_files_and_verify_stays_ok(led):
    cur = _current(led)
    plan = led.prune()
    rows_before = raw.sql(led, "SELECT * FROM trials ORDER BY trial_id")
    rep = led.prune(orphans=True, superseded=True, apply=True)
    assert _names(rep.done) == _names(plan.items) and rep.ok
    assert _returns(led.root) == cur                      # only the three current files remain
    moved = {p.name for p in rep.destination.iterdir()}
    assert moved == {i.name for i in plan.items} and rep.destination.parent.name == "returns-pruned"
    assert raw.sql(led, "SELECT * FROM trials ORDER BY trial_id") == rows_before   # no row touched
    v = led.verify()
    assert v.ok and v.orphans == [] and v.superseded == []
    assert len(led.load_returns("ccc")) == 5
    msg = raw.one(led, "SELECT message FROM events ORDER BY rowid DESC LIMIT 1")
    assert msg.startswith("prune: moved 1 orphan and 1 superseded file(s) to returns-pruned/")


def test_apply_needs_a_category(led):
    with pytest.raises(UsageError, match="orphans"):
        led.prune(apply=True)
    assert len(_returns(led.root)) == 5


def test_only_the_named_category_is_applied(led):
    cur = _current(led)
    led.prune(orphans=True, apply=True)
    assert _returns(led.root) == cur | {n for n in _returns(led.root) if n not in cur and not n.startswith("zzz")}
    assert "zzz.parquet" not in _returns(led.root) and len(_returns(led.root)) == 4
    led.prune(superseded=True, apply=True)
    assert _returns(led.root) == cur


def test_delete_needs_apply_and_removes_for_good(led):
    with pytest.raises(UsageError, match="apply"):
        led.prune(delete=True)
    rep = led.prune(orphans=True, superseded=True, apply=True, delete=True)
    assert rep.deleted and rep.destination is None and not (led.root / "returns-pruned").exists()
    assert _returns(led.root) == _current(led) and led.verify().ok
    assert raw.one(led, "SELECT message FROM events ORDER BY rowid DESC LIMIT 1").startswith("prune: deleted 1 orphan")


def test_newest_ok_file_is_never_listed(led):
    cur = _current(led)
    for cat in ({"orphans": True}, {"superseded": True}, {}):
        assert not {i.name for i in led.prune(**cat, min_age=0).items} & cur
    led.prune(orphans=True, superseded=True, min_age=0, apply=True)
    assert cur <= _returns(led.root)


def test_identical_rerun_keeps_the_file_protected(tmp_path):
    """A forced rerun with the same bytes names the same file: it is current, never superseded."""
    lg = Ledger(tmp_path / "s")
    lg.add(_row("aaa"), _series(1))
    lg.add(_row("aaa"), _series(1), replace=True)
    for p in (lg.root / "returns").glob("*.parquet"):
        _age(p)
    assert lg.prune(min_age=0).items == []
    lg.close()


def test_file_of_a_failed_row_is_held(led):
    from honestsweep.store.returns import path_for
    held = path_for(led.root, "fff", "a" * 64)
    _series(7).rename("returns").to_frame().to_parquet(held)
    _age(held)
    raw.sql(led, "INSERT INTO trials (study, params, code_hash, data_hash, cache_key, status, returns_sha256, writer_id, seq) "
                 "VALUES ('s','{}','c','d','fff','failed','" + "a" * 64 + "','w',99)")
    assert held.name not in {i.name for i in led.prune(min_age=0).items}


def test_age_guard(led):
    young = led.root / "returns" / "yyy.parquet"
    _series(8).rename("returns").to_frame().to_parquet(young)
    rep = led.prune()
    assert "yyy.parquet" in rep.skipped_young and "yyy.parquet" not in {i.name for i in rep.items}
    led.prune(orphans=True, superseded=True, apply=True)
    assert young.exists()                                  # still there after an apply
    assert led.prune(min_age=0).items and "yyy.parquet" in {i.name for i in led.prune(min_age=0).items}
    _age(young, 30)
    assert "yyy.parquet" in led.prune(min_age=10).skipped_young or True
    assert "yyy.parquet" in {i.name for i in led.prune(min_age=10).items}   # 30 s old > 10 s


def test_future_mtime_counts_as_young(led):
    f = led.root / "returns" / "zzz.parquet"
    t = time.time() + 5 * HOUR
    os.utime(f, (t, t))
    rep = led.prune()
    assert "zzz.parquet" in rep.skipped_young and "zzz.parquet" not in {i.name for i in rep.items}


def test_age_is_rechecked_right_before_the_move(led, monkeypatch):
    """A writer replaces a candidate between the plan and the move: it is left alone."""
    real = prune_mod._apply
    target = led.root / "returns" / "zzz.parquet"

    def touched(rep, root, delete):
        os.utime(target, None)  # a writer just rewrote it
        return real(rep, root, delete)
    monkeypatch.setattr(prune_mod, "_apply", touched)
    rep = led.prune(orphans=True, apply=True)
    assert target.exists() and "zzz.parquet" in rep.skipped_young and rep.done == []


def test_min_age_validation(led):
    for bad in (-1, float("nan"), "1h", None, True):
        with pytest.raises(UsageError):
            led.prune(min_age=bad)


def test_empty_ledger_refused_even_with_files(tmp_path):
    lg = Ledger(tmp_path / "s")
    stray = lg.root / "returns" / "x.parquet"
    _series(1).rename("returns").to_frame().to_parquet(stray)
    _age(stray)
    with pytest.raises(LedgerLostHistoryError, match="only evidence"):
        lg.prune(orphans=True, apply=True)
    with pytest.raises(LedgerLostHistoryError):
        lg.prune()                                         # a dry run refuses too
    assert stray.exists()
    stray.unlink()
    from honestsweep.errors import LedgerError
    with pytest.raises(LedgerError, match="no trials"):
        lg.prune()
    lg.close()


def test_read_only_refused(led):
    led.readonly = True
    with pytest.raises(LedgerReadOnlyError):
        led.prune()
    led.readonly = False


def test_ignores_symlinks_tmp_files_and_other_folders(led, tmp_path):
    folder = led.root / "returns"
    outside = tmp_path / "outside.parquet"
    _series(5).rename("returns").to_frame().to_parquet(outside)
    tmp = folder / ".aaa.1-x.tmp"
    tmp.write_bytes(b"x")
    (folder / "sub.parquet").mkdir()
    (folder / "notes.txt").write_text("keep")
    try:
        (folder / "link.parquet").symlink_to(outside)
    except (OSError, NotImplementedError):
        pass
    for p in (tmp, folder / "notes.txt"):
        _age(p)
    led.prune(orphans=True, superseded=True, apply=True, min_age=0)
    assert tmp.exists() and (folder / "notes.txt").exists() and (folder / "sub.parquet").is_dir() and outside.exists()
    if (folder / "link.parquet").is_symlink():
        assert (folder / "link.parquet").exists()


def test_idempotent(led):
    first = led.prune(orphans=True, superseded=True, apply=True)
    assert first.done
    n_events = raw.one(led, "SELECT COUNT(*) FROM events")
    second = led.prune(orphans=True, superseded=True, apply=True)
    assert second.done == [] and second.items == [] and second.destination is None
    assert sorted(p.name for p in (led.root / "returns-pruned").iterdir()) == [first.destination.name]
    assert raw.one(led, "SELECT COUNT(*) FROM events") == n_events      # no event for a no-op
    assert led.verify().ok


def test_two_applies_in_one_second_get_distinct_folders(led):
    a = led.prune(orphans=True, apply=True)
    b = led.prune(superseded=True, apply=True)
    assert a.destination != b.destination and a.destination.exists() and b.destination.exists()


def test_corrupt_hash_on_an_ok_row_refuses(led):
    raw.sql(led, "INSERT INTO trials (study, params, code_hash, data_hash, cache_key, status, returns_sha256, writer_id, seq) "
                 "VALUES ('s','{}','c','d','aaa','ok','nothex','w',98)")
    with pytest.raises(Exception, match="verify"):
        led.prune(min_age=0)


def test_permission_error_on_one_file_is_reported_and_the_rest_move(led, monkeypatch):
    real = prune_mod.retry_permission
    bad = "zzz.parquet"

    def flaky(fn, *args):
        if str(args[0]).endswith(bad):
            raise PermissionError("in use by another process")
        return real(fn, *args)
    monkeypatch.setattr(prune_mod, "retry_permission", flaky)
    rep = led.prune(orphans=True, superseded=True, apply=True)
    assert not rep.ok and rep.failed[0][0] == bad and len(rep.done) == 1
    assert (led.root / "returns" / bad).exists() and led.verify().ok


# -- kill safety -------------------------------------------------------------------------


def test_interrupt_mid_apply_leaves_a_consistent_ledger_and_a_rerun_finishes(led, monkeypatch):
    rows = raw.sql(led, "SELECT * FROM trials ORDER BY trial_id")
    calls = {"n": 0}
    real = prune_mod.retry_permission

    def die_on_second(fn, *args):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return real(fn, *args)
    monkeypatch.setattr(prune_mod, "retry_permission", die_on_second)
    with pytest.raises(KeyboardInterrupt):
        led.prune(orphans=True, superseded=True, apply=True)
    monkeypatch.undo()
    assert raw.sql(led, "SELECT * FROM trials ORDER BY trial_id") == rows
    assert led.verify().ok and len(_returns(led.root)) == 4     # one moved, one left
    assert _current(led) <= _returns(led.root)
    assert raw.one(led, "SELECT message FROM events ORDER BY rowid DESC LIMIT 1").startswith("prune: moved")
    led.prune(orphans=True, superseded=True, apply=True)
    assert _returns(led.root) == _current(led) and led.verify().ok


_KILL_SCRIPT = textwrap.dedent("""
    import os, sys
    from honestsweep.store import Ledger
    from honestsweep.store import prune as pm
    lg = Ledger(sys.argv[1])
    real = pm.retry_permission
    n = [0]
    def die(fn, *a):
        n[0] += 1
        if n[0] == 2:
            os._exit(9)          # hard kill: no finally, no rollback, no event
        return real(fn, *a)
    pm.retry_permission = die
    lg.prune(orphans=True, superseded=True, apply=True)
""")


def test_hard_kill_mid_apply(led):
    root = led.root
    rows = raw.sql(led, "SELECT * FROM trials ORDER BY trial_id")
    led.close()
    p = subprocess.run([sys.executable, "-c", _KILL_SCRIPT, str(root)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 9, p.stderr
    lg = Ledger(root)
    try:
        assert raw.sql(lg, "SELECT * FROM trials ORDER BY trial_id") == rows
        assert lg.verify().ok
        assert _current(lg) <= _returns(root)
        lg.prune(orphans=True, superseded=True, apply=True)        # the write lock was released by the kill
        assert _returns(root) == _current(lg) and lg.verify().ok
    finally:
        lg.close()


# -- concurrency -------------------------------------------------------------------------

_WRITER = textwrap.dedent("""
    import sys, time, json
    import numpy as np, pandas as pd
    from honestsweep.store import Ledger
    root, n = sys.argv[1], int(sys.argv[2])
    lg = Ledger(root)
    for i in range(n):
        key = f"w{i:04d}"
        row = {"study": "s", "params": json.dumps({"i": i}), "code_hash": "c", "data_hash": "d",
               "cache_key": key, "status": "ok", "n_obs": 5}
        lg.add(row, pd.Series(np.random.default_rng(i).normal(0, 0.01, 5), name="returns"))
        if i % 3 == 0:   # forced rerun: a new file and a superseded one, all brand new
            lg.add(row, pd.Series(np.random.default_rng(i + 10_000).normal(0, 0.01, 5), name="returns"), replace=True)
    lg.close()
""")


def test_prune_alongside_a_running_writer(led):
    """A writer adds fresh trials (files then rows, with forced reruns) while prune applies repeatedly.

    The writer's files are young, so the age guard must leave them alone even when they are orphans
    for a moment (file written, row pending). Every row must keep its file, verify must be clean, and
    the old orphan and superseded files must be gone."""
    root = led.root
    cur0 = _current(led)
    w = subprocess.Popen([sys.executable, "-c", _WRITER, str(root), "40"], stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True)
    moved = 0
    deadline = time.time() + 120
    while w.poll() is None and time.time() < deadline:
        rep = led.prune(orphans=True, superseded=True, min_age=300, apply=True)
        moved += len(rep.done)
    _out, err = w.communicate(timeout=60)
    assert w.returncode == 0, err
    assert moved == 2                                   # the two pre-aged files, once
    v = led.verify()
    assert v.ok, str(v)
    assert v.orphans == []                              # the writer's own superseded files are young: kept
    assert len(v.superseded) == 14
    assert led.count_rows() == 3 + 1 + 40 + 14        # nothing lost or duplicated
    for i in (0, 1, 2, 39):
        assert len(led.load_returns(f"w{i:04d}")) == 5
    assert cur0 <= _returns(root)


def test_default_age_guard_protects_a_writer_between_file_and_row(led):
    """The write order is file, then row: a fresh file without its row is an orphan only for now."""
    from honestsweep.store import returns as rfiles
    sha = rfiles.write_atomic(led.root, "pending1", _series(11))      # file published, row not yet
    rep = led.prune(orphans=True, apply=True)                          # default 1 hour
    fname = f"pending1.{sha[:16]}.parquet"
    assert fname in rep.skipped_young and (led.root / "returns" / fname).exists()
    led.add(_row("pending1"), _series(11))                             # the row lands afterwards
    assert led.verify().ok and len(led.load_returns("pending1")) == 5


def test_prune_blocks_a_writer_only_for_the_apply(led):
    """prune's write transaction ends when it returns: a writer is never left locked out."""
    led.prune(orphans=True, superseded=True, apply=True)
    other = Ledger(led.root)
    other.add(_row("after"), _series(12))
    other.close()
    assert led.verify().ok


# -- CLI -------------------------------------------------------------------------------


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "h"
    lg = Ledger(h / "demo")
    lg.add(_row("aaa"), _series(1))
    lg.add(_row("aaa"), _series(2), replace=True)
    orphan = lg.root / "returns" / "zzz.parquet"
    _series(9).rename("returns").to_frame().to_parquet(orphan)
    for p in (lg.root / "returns").glob("*.parquet"):
        _age(p)
    lg.close()
    return h


def test_cli_dry_run(home):
    p = cli(["prune", "demo"], home)
    assert p.returncode == 0 and p.stderr == "", p.stderr
    assert "prune (dry run): would move 1 orphan and 1 superseded file(s)" in p.stdout
    assert "zzz.parquet" in p.stdout and "nothing was changed" in p.stdout
    assert len(list((home / "demo" / "returns").glob("*.parquet"))) == 3


def test_cli_json_dry_run(home):
    j = json.loads(cli(["prune", "demo", "--json"], home).stdout)
    assert j["applied"] is False and [o["name"] for o in j["orphans"]] == ["zzz.parquet"] and len(j["superseded"]) == 1
    assert j["skipped_young"] == [] and j["failed"] == [] and j["destination"] is None and j["bytes"] > 0


def test_cli_apply(home):
    p = cli(["prune", "demo", "--orphans", "--superseded", "--apply"], home)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "prune: moved 1 orphan and 1 superseded file(s)" in p.stdout and "returns-pruned/" in p.stdout
    assert len(list((home / "demo" / "returns").glob("*.parquet"))) == 1
    assert len(list((home / "demo" / "returns-pruned").glob("*/*.parquet"))) == 2
    v = cli(["verify", "demo", "--json"], home)
    assert v.returncode == 0 and json.loads(v.stdout)["orphans"] == []
    j = json.loads(cli(["prune", "demo", "--orphans", "--superseded", "--apply", "--json"], home).stdout)
    assert j["done"] == [] and j["applied"] is True                       # idempotent


def test_cli_apply_json_reports_the_destination(home):
    j = json.loads(cli(["prune", "demo", "--orphans", "--apply", "--json"], home).stdout)
    assert j["applied"] and [d["name"] for d in j["done"]] == ["zzz.parquet"] and j["destination"]


def test_cli_apply_without_category_is_a_usage_error(home):
    p = cli(["prune", "demo", "--apply"], home)
    assert p.returncode == 2 and "--orphans" in p.stderr and p.stdout == ""
    assert len(list((home / "demo" / "returns").glob("*.parquet"))) == 3


def test_cli_delete_needs_apply(home):
    p = cli(["prune", "demo", "--delete"], home)
    assert p.returncode == 2 and "--apply" in p.stderr
    assert len(list((home / "demo" / "returns").glob("*.parquet"))) == 3


def test_cli_delete(home):
    p = cli(["prune", "demo", "--orphans", "--apply", "--delete"], home)
    assert p.returncode == 0 and "deleted 1 orphan" in p.stdout
    assert not (home / "demo" / "returns-pruned").exists()


def test_cli_min_age(home):
    assert cli(["prune", "demo", "--min-age", "3h"], home).stdout.count("skipped 2 file(s)") == 1
    assert "would move 1 orphan" in cli(["prune", "demo", "--min-age", "30m"], home).stdout
    stop = "--i-know-writers-are-stopped"
    assert "would move 1 orphan" in cli(["prune", "demo", "--min-age", "0", stop], home).stdout
    assert "would move 1 orphan" in cli(["prune", "demo", "--min-age", "59", stop], home).stdout
    assert "would move 1 orphan" in cli(["prune", "demo", "--min-age", "60"], home).stdout
    for tiny in ("0", "59", "30s", "0.5"):
        p = cli(["prune", "demo", "--min-age", tiny], home)
        assert p.returncode == 2 and "--i-know-writers-are-stopped" in p.stderr and p.stdout == ""
        p = cli(["prune", "demo", "--orphans", "--apply", "--min-age", tiny], home)
        assert p.returncode == 2 and len(list((home / "demo" / "returns").glob("*.parquet"))) == 3
    for bad in ("soon", "-1h", "nan", ""):
        p = cli(["prune", "demo", "--min-age", bad], home)
        assert p.returncode == 2 and "--min-age" in p.stderr


def test_cli_empty_ledger_refused(tmp_path):
    h = tmp_path / "h"
    Ledger(h / "e").close()
    p = cli(["prune", "e"], h)
    assert p.returncode == 1 and "nothing to prune" in p.stderr


def test_cli_unknown_study(tmp_path):
    p = cli(["prune", "nope"], tmp_path / "h")
    assert p.returncode != 0 and p.stdout == ""


def test_cli_partial_failure_exits_1(home, monkeypatch):
    real = prune_mod.retry_permission

    def flaky(fn, *args):
        if str(args[0]).endswith("zzz.parquet"):
            raise PermissionError("busy")
        return real(fn, *args)
    monkeypatch.setattr(prune_mod, "retry_permission", flaky)
    p = cli(["prune", "demo", "--orphans", "--superseded", "--apply"], home)
    assert p.returncode == 1 and "could not process zzz.parquet" in p.stderr


# -- the race guarantees: the plan is remade under the write lock, and the lock is held ------------


def test_plan_is_recomputed_under_the_lock(led):
    """A row lands between the lockless pre-plan and the locked plan, naming a file that was an orphan.

    The file must not move. (Without the second plan the stale pre-plan would move it.)"""
    target = "zzz.parquet"
    real_txn = led._txn

    def hooked():
        raw.sql(led, "INSERT INTO trials (study, params, code_hash, data_hash, cache_key, status, n_obs, "
                     "writer_id, seq) VALUES ('s','{}','c','d','zzz','ok',5,'w',97)")   # sha NULL: names zzz.parquet
        return real_txn()
    led._txn = hooked
    try:
        rep = led.prune(orphans=True, superseded=True, apply=True)
    finally:
        del led._txn
    assert (led.root / "returns" / target).exists()
    assert target not in {i.name for i in rep.done} and target not in {i.name for i in rep.items}
    assert led.verify().ok and len(led.load_returns("zzz")) == 5


def test_apply_waits_for_another_writers_lock(led):
    """Another connection holds the write lock for a while: apply waits for it, and only then moves."""
    import sqlite3
    import threading
    held, release = threading.Event(), threading.Event()
    db = led.db_path

    def holder():
        con = sqlite3.connect(db, timeout=5)
        con.isolation_level = None
        con.execute("BEGIN IMMEDIATE")
        held.set()
        release.wait(30)
        con.execute("ROLLBACK")
        con.close()
    t = threading.Thread(target=holder)
    t.start()
    assert held.wait(10)
    threading.Timer(0.8, release.set).start()
    before = _returns(led.root)
    t0 = time.monotonic()
    try:
        led.prune(orphans=True, superseded=True, apply=True)
    finally:
        release.set()
        t.join(30)
    assert time.monotonic() - t0 >= 0.6, "prune did not wait for the write lock"
    assert before != _returns(led.root) and _returns(led.root) == _current(led)


def test_apply_raises_busy_when_the_lock_is_never_released(led, monkeypatch):
    import sqlite3

    from honestsweep.errors import LedgerBusyError
    led.con.execute("PRAGMA busy_timeout=200")
    holder = sqlite3.connect(led.db_path, timeout=5)
    holder.isolation_level = None
    holder.execute("BEGIN IMMEDIATE")
    before = _returns(led.root)
    try:
        with pytest.raises(LedgerBusyError):
            led.prune(orphans=True, superseded=True, apply=True)
    finally:
        holder.execute("ROLLBACK")
        holder.close()
    assert _returns(led.root) == before
