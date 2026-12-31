"""Fault injection against the ledger (SQLite + one Parquet returns file per trial).

Each test breaks the on-disk state in one way and checks what a user sees next.  Tests assert the
CURRENT behaviour only where it is acceptable (a clean error, or a correct recovery).  Where today's
behaviour is a silent wrong result, data loss, a cryptic late error or an unbounded wait, the test
states the behaviour we want and is marked ``xfail(strict=True)``; when a fix lands the test XPASSes,
strict mode turns that into a failure, and the marker must be removed.

No source file is changed by this module.  Proposed patches live in the PR description.
"""
from __future__ import annotations

import errno
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import cli as hs_cli
from honestsweep import ledger as ledger_mod
from honestsweep.ledger import Ledger, LedgerError
from honestsweep.results import Results
from tests import strategies as S

REPO = Path(__file__).resolve().parents[1]
GRID = {"lookback": [5, 10, 20], "hold": [1, 5]}  # 6 configs
N_CFG = 6

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only (SIGKILL / chmod)")
not_root = pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                              reason="root ignores file permissions")


def make_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 300)}, index=pd.bdate_range("2018-01-01", periods=300))


def open_study(root: Path) -> hs.Study:
    s = hs.Study.open("t", data=make_data(), root=root)
    s.strategy(S.momentum)
    return s


@pytest.fixture
def root(tmp_path) -> Path:
    """A finished 6-trial study, closed cleanly."""
    r = tmp_path / "t"
    s = hs.Study("t", data=make_data(), root=r)
    s.strategy(S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    s.ledger.close()
    return r


def db_of(root: Path) -> Path:
    return root / "ledger.sqlite"


def parquets(root: Path) -> list[Path]:
    return sorted((root / "returns").glob("*.parquet"))


def first_ok_key(root: Path) -> str:
    c = sqlite3.connect(db_of(root))
    try:
        return c.execute("SELECT cache_key FROM trials WHERE status='ok' ORDER BY trial_id").fetchone()[0]
    finally:
        c.close()


def problems(study: hs.Study) -> list[str]:
    """Ledger invariants: every ok row has a readable returns file with n_obs rows."""
    out = []
    for key, n_obs in study.ledger.con.execute(
            "SELECT cache_key, n_obs FROM trials WHERE status='ok'").fetchall():
        try:
            r = study.ledger.load_returns(key)
        except Exception as e:  # noqa: BLE001
            out.append(f"{key[:8]}: {type(e).__name__}")
            continue
        if len(r) != n_obs:
            out.append(f"{key[:8]}: {len(r)} rows on disk, ledger says {n_obs}")
    return out


def rerun_and_check(root: Path) -> hs.Study:
    s = open_study(root)
    s.run(GRID, n_jobs=1, progress=False)
    return s


# ---------------------------------------------------------------------------------------------
# 1. Process killed (SIGKILL) at controlled points.  The child runs the same strategy, with a hook
#    chosen by an environment variable that lives in the child script, not in src/.
# ---------------------------------------------------------------------------------------------
CHILD = textwrap.dedent("""
    import io, os, signal, sys
    sys.path.insert(0, os.environ["HS_REPO"])
    import honestsweep as hs
    import honestsweep.backends.local as local
    from honestsweep import ledger as L
    from tests import strategies as S
    from tests.test_fault_injection import GRID, make_data

    mode, n = os.environ["HS_FAULT"].split(":")
    n = int(n)
    die = lambda: os.kill(os.getpid(), signal.SIGKILL)
    calls = {"i": 0}

    if mode == "strategy":                       # killed while a trial is computing
        real_eval = local.evaluate
        def evaluate(fn, data, params):
            calls["i"] += 1
            if calls["i"] == n:
                die()
            return real_eval(fn, data, params)
        local.evaluate = evaluate
    else:                                        # killed inside the ledger write path
        real_add = L.Ledger.add
        def add(self, row, returns=None):
            if returns is None:
                return real_add(self, row, returns)
            calls["i"] += 1
            if calls["i"] != n:
                return real_add(self, row, returns)
            path = self._returns_path(row["cache_key"])
            frame = returns.rename("returns").to_frame()
            if mode == "mid_parquet":            # half of the file reaches disk
                buf = io.BytesIO(); frame.to_parquet(buf); b = buf.getvalue()
                path.write_bytes(b[: len(b) // 2]); die()
            frame.to_parquet(path)
            if mode == "after_parquet":          # parquet complete, no row yet
                die()
            if mode == "mid_txn":                # row inserted, transaction never committed
                cols = ",".join(L.COLUMNS)
                self.con.execute(f"INSERT INTO trials ({cols}) VALUES ({','.join('?' * len(L.COLUMNS))})",
                                 [row.get(c) for c in L.COLUMNS])
                die()
            rid = real_add(self, row, None)      # after_commit: row committed, WAL not checkpointed
            die()
        L.Ledger.add = add

    s = hs.Study("t", data=make_data(), root=sys.argv[1])
    s.strategy(S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    sys.exit(0)  # reaching here means the fault never fired
""")


CRASH_MODES = ["strategy", "mid_parquet", "after_parquet", "mid_txn", "after_commit"]


@pytest.fixture(scope="module")
def crashed(tmp_path_factory):
    """Run all SIGKILL scenarios once, concurrently (child start-up dominates the run time).

    Returns {mode: (study_root, returncode, stderr)}.  Each child is killed on its 3rd trial.
    """
    base = tmp_path_factory.mktemp("crash")
    script = base / "child.py"
    script.write_text(CHILD)
    procs = {}
    for mode in CRASH_MODES:
        env = {**os.environ, "HS_REPO": str(REPO), "HS_FAULT": f"{mode}:3", "LOKY_MAX_CPU_COUNT": "1"}
        procs[mode] = (base / mode / "t", subprocess.Popen(
            [sys.executable, str(script), str(base / mode / "t")], env=env, cwd=str(base),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
    out = {}
    for mode, (r, p) in procs.items():
        _, err = p.communicate(timeout=120)
        out[mode] = (r, p.returncode, err)
    return out


@posix_only
@pytest.mark.parametrize("mode,committed", [
    ("strategy", 2),        # 3rd trial killed while computing: two rows already committed
    ("mid_parquet", 2),     # 3rd trial: partial Parquet on disk, no row
    ("after_parquet", 2),   # 3rd trial: full Parquet, no row
    ("mid_txn", 2),         # 3rd trial: Parquet + uncommitted row
    ("after_commit", 3),    # 3rd trial fully committed, then killed (WAL left behind)
])
def test_sigkill_then_resume_is_exact(tmp_path, crashed, mode, committed):
    src, rc, err = crashed[mode]
    assert rc == -signal.SIGKILL, err[-600:]
    root = tmp_path / "t"
    shutil.copytree(src, root)

    s = open_study(root)  # recovery of a database left by a killed writer
    assert len(s.trials()) == committed          # committed work survives, uncommitted work is gone
    assert not problems(s)                       # no ok row without a readable returns file
    s.run(GRID, n_jobs=1, progress=False)
    t = s.trials()
    assert len(t) == N_CFG and t["cache_key"].nunique() == N_CFG   # exactly one row per config
    assert (t["status"] == "ok").all()
    assert not problems(s)
    assert s.run(GRID, n_jobs=1, progress=False).honest().n_trials_raw == N_CFG
    assert len(s.trials()) == N_CFG                                 # and now fully cached


# ---------------------------------------------------------------------------------------------
# 2. Parquet returns files
# ---------------------------------------------------------------------------------------------
def _corrupt(path: Path, how: str) -> None:
    if how == "truncated":
        path.write_bytes(path.read_bytes()[:50])
    elif how == "zero":
        path.write_bytes(b"")
    elif how == "non_returns":   # a valid Parquet file that has no 'returns' column
        pd.DataFrame({"x": [1.0, 2.0]}).to_parquet(path)
    elif how == "other_length":  # a valid returns file with the wrong number of rows
        pd.DataFrame({"returns": [0.5, 0.6, 0.7]}).to_parquet(path)
    else:
        raise AssertionError(how)


@pytest.mark.parametrize("how", ["truncated", "zero", "non_returns"])
def test_unreadable_returns_file_is_loud_in_statistics(root, how):
    """Without a rerun, stats never return a number computed from a broken file."""
    _corrupt(root / "returns" / f"{first_ok_key(root)}.parquet", how)
    with pytest.raises((OSError, ValueError, KeyError)):
        Results(open_study(root), 252).honest()


@pytest.mark.parametrize("how", ["truncated", "zero", "non_returns", "other_length"])
def test_unusable_returns_file_is_recomputed_on_rerun(root, how):
    """has_ok() checks the file exists, parses, has a 'returns' column and n_obs rows."""
    key = first_ok_key(root)
    before = open_study(root).run(GRID, n_jobs=1, progress=False).honest()
    _corrupt(root / "returns" / f"{key}.parquet", how)
    s = rerun_and_check(root)
    assert not problems(s)
    after = s.run(GRID, n_jobs=1, progress=False).honest()
    assert (after.n_trials_raw, after.n_trials_ok) == (before.n_trials_raw, before.n_trials_ok)
    assert after.pbo == before.pbo and after.best_sharpe == before.best_sharpe
    assert len(s.trials()) == N_CFG + 1       # append-only: the recovery adds one row


@pytest.mark.xfail(strict=True, reason="SILENT WRONG RESULT: Results reads returns files without "
                   "checking their length against n_obs, so a valid Parquet file with the wrong number "
                   "of rows shrinks the inner join and PBO / N_eff are computed on the wrong sample "
                   "(only a Study.run, which recomputes such files, repairs it).  Want: an error, or "
                   "the same statistics as before.")
def test_valid_but_wrong_length_returns_file_silently_changes_statistics_without_rerun(root):
    key = first_ok_key(root)
    before = Results(open_study(root), 252).honest()
    _corrupt(root / "returns" / f"{key}.parquet", "other_length")
    try:
        after = Results(open_study(root), 252).honest()
    except (OSError, ValueError, KeyError):
        return
    assert after.pbo == before.pbo


def test_deleted_returns_file_for_ok_row_is_recomputed(root):
    key = first_ok_key(root)
    (root / "returns" / f"{key}.parquet").unlink()
    s = open_study(root)
    s.run(GRID, n_jobs=1, progress=False)
    assert (root / "returns" / f"{key}.parquet").exists()
    assert not problems(s)
    t = s.trials()
    assert t["cache_key"].nunique() == N_CFG
    assert (t["cache_key"] == key).sum() == 2            # append-only: the old row stays, a new one is added
    h = s.run(GRID, n_jobs=1, progress=False).honest()
    assert h.n_trials_raw == N_CFG and h.n_trials_ok == N_CFG   # N is not inflated by the recovery


def test_deleted_returns_file_fails_loudly_without_rerun(root):
    (root / "returns" / f"{first_ok_key(root)}.parquet").unlink()
    s = open_study(root)
    with pytest.raises(OSError):  # FileNotFoundError from pyarrow, names the path
        Results(s, 252).honest()


def _insert_foreign_row(root: Path, key) -> None:
    """Copy the first ok row under another cache_key and params, like a row merged from another ledger."""
    c = sqlite3.connect(db_of(root))
    cols = ",".join(ledger_mod.COLUMNS)
    row = dict(zip(ledger_mod.COLUMNS, c.execute(f"SELECT {cols} FROM trials WHERE status='ok'").fetchone()))
    row.update(cache_key=key, params='{"lookback": 99, "hold": 99}')
    c.execute(f"INSERT INTO trials ({cols}) VALUES ({','.join('?' * len(row))})", list(row.values()))
    c.commit()
    c.close()


@pytest.mark.parametrize("key", ["../../etc/passwd", "a/b", "x" * 200, ""])
def test_unsafe_cache_key_row_is_skipped_with_a_warning_not_fatal(root, key, tmp_path):
    _insert_foreign_row(root, key)
    res = Results(open_study(root), 252)
    with pytest.warns(UserWarning, match="invalid cache_key"):
        h = res.honest()
    assert h.n_trials_ok == N_CFG and h.n_trials_raw == N_CFG + 1   # skipped for results, still in N
    assert any("invalid cache_key" in f for f in h.flags)
    assert len(res.returns_matrix().columns) == N_CFG
    assert len(res.trials) == N_CFG
    assert res.report(str(tmp_path / "r.html"))


def test_unsafe_cache_key_warns_once_per_key(root):
    _insert_foreign_row(root, "../x")
    res = Results(open_study(root), 252)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res.trials, res.trials  # noqa: B018
        res.ok()
    assert len([x for x in w if "invalid cache_key" in str(x.message)]) == 1


# ---------------------------------------------------------------------------------------------
# 3. SQLite file damage
# ---------------------------------------------------------------------------------------------
def _drop_wal(root: Path) -> None:
    for ext in ("-wal", "-shm"):
        p = Path(str(db_of(root)) + ext)
        if p.exists():
            p.unlink()


def relevant(ws) -> list:
    """Warnings that mention the ledger, excluding deprecation noise from pandas/numpy/pyarrow."""
    return [w for w in ws if "ledger" in str(w.message).lower()
            and not issubclass(w.category, (DeprecationWarning, FutureWarning, PendingDeprecationWarning))]


def _opened_or_error(root: Path):
    """Open the study; return (exception or None, list of warnings, trial count or None)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            s = hs.Study.open("t", data=make_data(), root=root)
            n = len(s.trials())
            s.ledger.close()
            return None, list(w), n
        except Exception as e:  # noqa: BLE001
            return e, list(w), None


def test_truncated_database_is_a_clean_error_and_untouched(root):
    _drop_wal(root)
    b = db_of(root).read_bytes()
    db_of(root).write_bytes(b[: len(b) // 2])
    cut = db_of(root).read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        s = hs.Study.open("t", data=make_data(), root=root)
        s.trials()
    assert db_of(root).read_bytes() == cut               # nothing was "repaired" or overwritten
    assert len(parquets(root)) == N_CFG                  # returns files untouched


def test_garbage_database_is_a_clean_error_and_untouched(root):
    _drop_wal(root)
    junk = b"this is not a database" * 400
    db_of(root).write_bytes(junk)
    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        hs.Study.open("t", data=make_data(), root=root)
    assert db_of(root).read_bytes() == junk


def test_zero_byte_database_is_not_silent(root):
    """A zero-byte file is a valid empty SQLite database; opening it must not start an empty study."""
    _drop_wal(root)
    db_of(root).write_bytes(b"")
    exc, _warns, _n = _opened_or_error(root)
    assert isinstance(exc, LedgerError) and "trial history" in str(exc) and str(root) in str(exc)
    assert len(parquets(root)) == N_CFG


def test_dropped_trials_table_is_not_silent(root):
    c = sqlite3.connect(db_of(root))
    c.execute("DROP TABLE trials")
    c.commit()
    c.close()
    exc, _warns, _n = _opened_or_error(root)
    assert isinstance(exc, LedgerError)
    assert len(parquets(root)) == N_CFG


def test_deliberate_fresh_start_is_still_possible(root):
    """The documented way out: reset() (or deleting returns/*.parquet) gives an empty, usable study."""
    s = open_study(root)
    s.reset(confirm=True)
    s.ledger.close()
    s = open_study(root)
    assert len(s.trials()) == 0
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == N_CFG


def test_new_study_and_empty_returns_dir_are_fine(tmp_path):
    s = hs.Study("t", data=make_data(), root=tmp_path / "t")
    assert len(s.trials()) == 0


# ---------------------------------------------------------------------------------------------
# 4. Locked database
# ---------------------------------------------------------------------------------------------
@pytest.fixture
def fast_busy(monkeypatch):
    """Shrink SQLite's busy timeout and the retry sleeps; record what the code asked for."""
    real_connect = sqlite3.connect
    asked: dict = {"timeouts": [], "sleeps": [], "real": real_connect}

    def connect(*a, **k):
        asked["timeouts"].append(k.get("timeout"))
        return real_connect(*a, **{**k, "timeout": 0.005})

    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(ledger_mod.time, "sleep", lambda s: asked["sleeps"].append(s))
    return asked


def test_locked_database_write_fails_cleanly_and_recovers(root, fast_busy):
    holder = fast_busy["real"](db_of(root), timeout=0)
    holder.execute("BEGIN IMMEDIATE")                 # another process holds the write lock
    try:
        s = open_study(root)                          # reads still work under WAL
        assert len(s.trials()) == N_CFG
        t0 = time.perf_counter()
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            s.run({"lookback": [7], "hold": [1]}, n_jobs=1, progress=False)
        assert time.perf_counter() - t0 < 5
    finally:
        holder.rollback()
        holder.close()
    assert len(s.trials()) == N_CFG                   # nothing half-written in the ledger
    s.run({"lookback": [7], "hold": [1]}, n_jobs=1, progress=False)   # works once the lock is gone
    assert len(s.trials()) == N_CFG + 1
    assert not problems(s)


def test_locked_database_at_open_fails_cleanly(tmp_path, fast_busy):
    r = tmp_path / "fresh"
    r.mkdir()
    holder = fast_busy["real"](r / "ledger.sqlite", timeout=0)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            Ledger(r)
    finally:
        holder.rollback()
        holder.close()


@pytest.mark.xfail(strict=True, reason="Ledger.__init__ retries a locked database 50 times, and each "
                   "attempt already waits the 30 s busy timeout, so a stuck lock holder hangs the "
                   "process for ~25 minutes before the error appears.  Want: an overall deadline "
                   "(e.g. <= 60 s) and a message naming the ledger path.")
def test_locked_database_worst_case_wait_is_bounded(tmp_path, fast_busy):
    r = tmp_path / "fresh"
    r.mkdir()
    holder = fast_busy["real"](r / "ledger.sqlite", timeout=0)
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError):
            Ledger(r)
    finally:
        holder.rollback()
        holder.close()
    per_attempt = fast_busy["timeouts"][0]                        # what the code really asks for
    worst = per_attempt * (len(fast_busy["sleeps"]) + 1) + sum(fast_busy["sleeps"])
    assert worst <= 120, f"worst-case wait {worst:.0f}s"


# ---------------------------------------------------------------------------------------------
# 5. Read-only HONESTSWEEP_HOME / directories
# ---------------------------------------------------------------------------------------------
@posix_only
@not_root
def test_new_study_in_read_only_home_is_a_clean_error(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o500)
    monkeypatch.setenv("HONESTSWEEP_HOME", str(home))
    try:
        with pytest.raises(PermissionError, match=str(home)):
            hs.Study("t", data=make_data())
    finally:
        home.chmod(0o700)


@posix_only
@not_root
def test_existing_ledger_in_read_only_directory_can_be_read(root):
    """An archived study on read-only storage opens (immutable) for ls/show/report; writes fail clearly."""
    for p in (root, root / "returns"):
        p.chmod(0o500)
    db_of(root).chmod(0o400)
    try:
        s = open_study(root)
        assert s.ledger.readonly and len(s.trials()) == N_CFG
        assert Results(s, 252).honest().n_trials_raw == N_CFG
        with pytest.raises(PermissionError, match="read-only"):
            s.run({"lookback": [7], "hold": [1]}, n_jobs=1, progress=False)
        with pytest.raises(PermissionError, match="read-only"):
            s.add_external_trials(3, "elsewhere")
        s.ledger.close()
    finally:
        for p in (root, root / "returns"):
            p.chmod(0o700)
        db_of(root).chmod(0o600)


@posix_only
@not_root
def test_read_only_ledger_with_unmerged_wal_is_refused(root):
    Path(str(db_of(root)) + "-wal").write_bytes(b"x" * 64)   # rows could be hiding in here
    db_of(root).chmod(0o400)
    try:
        with pytest.raises(LedgerError, match="write-ahead log"):
            hs.Study.open("t", data=make_data(), root=root)
    finally:
        db_of(root).chmod(0o600)


@posix_only
@not_root
def test_read_only_returns_dir_fails_before_any_row_is_written(root):
    (root / "returns").chmod(0o500)
    try:
        s = open_study(root)
        with pytest.raises(PermissionError, match="returns"):
            s.run({"lookback": [7], "hold": [1]}, n_jobs=1, progress=False)
    finally:
        (root / "returns").chmod(0o700)
    assert len(s.trials()) == N_CFG  # returns are written first, so no ok row without its file
    assert not problems(s)


# ---------------------------------------------------------------------------------------------
# 6. Disk full
# ---------------------------------------------------------------------------------------------
NEW = {"lookback": [7, 8], "hold": [1]}


@pytest.mark.parametrize("partial", [False, True], ids=["parquet-enospc", "parquet-enospc-partial-file"])
def test_enospc_writing_parquet_leaves_ledger_consistent(root, monkeypatch, partial):
    real = pd.DataFrame.to_parquet

    def to_parquet(self, path, *a, **k):
        if partial:
            real(self, path, *a, **k)
            Path(path).write_bytes(Path(path).read_bytes()[:40])   # a torn file stays behind
        raise OSError(errno.ENOSPC, "No space left on device")

    s = open_study(root)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", to_parquet)
    with pytest.raises(OSError) as ei:
        s.run(NEW, n_jobs=1, progress=False)
    assert ei.value.errno == errno.ENOSPC
    monkeypatch.undo()
    assert len(s.trials()) == N_CFG          # no row for the trial whose returns could not be saved
    assert not problems(s)
    s.run(NEW, n_jobs=1, progress=False)     # space freed: resumes, overwriting any torn file
    assert len(s.trials()) == N_CFG + 2 and not problems(s)


class FullDiskConnection:
    """Proxy for sqlite3.Connection whose INSERT INTO trials fails like a full disk."""

    def __init__(self, con):
        self._con = con

    def execute(self, sql, *a):
        if sql.lstrip().upper().startswith("INSERT INTO TRIALS"):
            raise sqlite3.OperationalError("database or disk is full")
        return self._con.execute(sql, *a)

    def __enter__(self):
        return self._con.__enter__()

    def __exit__(self, *exc):
        return self._con.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._con, name)


def test_enospc_writing_ledger_row_leaves_only_an_orphan_returns_file(root):
    s = open_study(root)
    real = s.ledger.con
    s.ledger.con = FullDiskConnection(real)
    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        s.run(NEW, n_jobs=1, progress=False)
    s.ledger.con = real
    assert len(s.trials()) == N_CFG
    assert len(parquets(root)) == N_CFG + 1       # orphan: a file without a row is harmless
    assert not problems(s)
    s.run(NEW, n_jobs=1, progress=False)
    assert len(s.trials()) == N_CFG + 2 and not problems(s)


# ---------------------------------------------------------------------------------------------
# 7. meta table, version column, schema drift
# ---------------------------------------------------------------------------------------------
def _sql(root: Path, *stmts: str) -> None:
    c = sqlite3.connect(db_of(root))
    for q in stmts:
        c.execute(q)
    c.commit()
    c.close()


@pytest.fixture
def monthly_home(tmp_path, monkeypatch):
    """A study under HONESTSWEEP_HOME whose periods_per_year (12) differs from the default (252)."""
    home = tmp_path / "home"
    monkeypatch.setenv("HONESTSWEEP_HOME", str(home))
    s = hs.Study("t", data=make_data())
    s.strategy(S.momentum)
    s.run(GRID, n_jobs=1, progress=False, periods_per_year=12)
    s.ledger.close()
    return home / "t"


@pytest.fixture
def cli_ppy(monkeypatch):
    seen = {}

    def fake_report(self, path="report.html"):
        seen["ppy"] = self.ppy
        return "ok"

    monkeypatch.setattr(Results, "report", fake_report)
    return seen


def test_cli_uses_stored_periods_per_year(monthly_home, cli_ppy):
    assert hs_cli.main(["report", "t"]) == 0
    assert cli_ppy["ppy"] == 12


@pytest.mark.xfail(strict=True, reason="With the meta table (or row) missing the CLI silently falls back "
                   "to 252 periods/year, so the annualized Sharpe in the report is wrong for monthly or "
                   "intraday studies.  Want: a warning, or a non-zero exit.")
def test_cli_missing_meta_does_not_silently_default_ppy(monthly_home, cli_ppy, capsys):
    _sql(monthly_home, "DROP TABLE meta")
    rc = hs_cli.main(["report", "t"])
    assert rc != 0 or cli_ppy["ppy"] == 12 or "periods_per_year" in capsys.readouterr().err


@pytest.mark.xfail(strict=True, raises=ValueError, reason="A non-numeric periods_per_year in meta makes "
                   "`honestsweep report` die with int('abc') ValueError and no mention of the ledger.")
def test_cli_corrupt_meta_value_is_a_clean_error(monthly_home, cli_ppy):
    _sql(monthly_home, "UPDATE meta SET value='abc' WHERE key='periods_per_year'")
    try:
        hs_cli.main(["report", "t"])
    except SystemExit:
        pass


def test_dropped_meta_table_is_recreated_and_trials_survive(root):
    _sql(root, "DROP TABLE meta")
    s = open_study(root)
    assert s.ledger.get_meta("periods_per_year") is None
    assert len(s.trials()) == N_CFG
    s.run(GRID, n_jobs=1, progress=False)
    assert s.ledger.get_meta("periods_per_year") == "252"   # data index is a business-day index


def test_unknown_extra_column_is_tolerated(root):
    _sql(root, "ALTER TABLE trials ADD COLUMN from_the_future TEXT")
    s = open_study(root)
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == N_CFG and "from_the_future" in s.trials().columns


@pytest.mark.xfail(strict=True, reason="honestsweep_version is stored per row but never read back: a "
                   "ledger written by a newer, possibly hash-incompatible release is used as if it were "
                   "ours, with no warning.  Want: a warning (or error) when a row's version is newer "
                   "than the installed one.  Lower severity: a policy decision.")
def test_ledger_from_future_version_is_flagged(root):
    _sql(root, "UPDATE trials SET honestsweep_version='99.0.0'")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            s = open_study(root)
            s.run(GRID, n_jobs=1, progress=False)
        except Exception:  # noqa: BLE001 - an error is also an acceptable way to flag it
            return
    assert relevant(w)


# ---------------------------------------------------------------------------------------------
# 8. WAL / SHM files removed while the ledger is closed
# ---------------------------------------------------------------------------------------------
def test_wal_and_shm_removed_after_clean_close_loses_nothing(root):
    _drop_wal(root)  # a clean close checkpoints, so these usually do not even exist
    s = open_study(root)
    assert len(s.trials()) == N_CFG
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == N_CFG


@posix_only
def test_wal_deleted_after_crash_loses_committed_rows_loudly(tmp_path, crashed):
    src, rc, err = crashed["after_commit"]
    assert rc == -signal.SIGKILL, err[-600:]
    root = tmp_path / "t"
    shutil.copytree(src, root)
    wal = Path(str(db_of(root)) + "-wal")
    assert wal.exists() and wal.stat().st_size > 0   # the committed rows are only in here
    _drop_wal(root)
    exc, _warns, _n = _opened_or_error(root)
    assert len(parquets(root)) == 3                   # the returns files are still there ...
    assert isinstance(exc, LedgerError)               # ... so the lost rows are noticed, not silent
