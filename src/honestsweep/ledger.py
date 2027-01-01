"""Append-only SQLite ledger plus one Parquet file of returns per trial."""
from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .diagnostics import Diagnostic, env_mismatch
from .errors import LedgerCorruptError, LedgerError, LedgerLostHistoryError, LedgerReadOnlyError  # noqa: F401  (LedgerError is re-exported)

SCHEMA = """
CREATE TABLE IF NOT EXISTS trials (
  trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
  study TEXT, params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT,
  status TEXT, error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL,
  skew REAL, kurtosis REAL, started_at TEXT, finished_at TEXT, duration REAL,
  honestsweep_version TEXT, python_version TEXT, hostname TEXT,
  run_id INTEGER, grid_pos INTEGER, optuna_trial INTEGER
);
CREATE INDEX IF NOT EXISTS ix_cache ON trials(cache_key);
CREATE TABLE IF NOT EXISTS events (ts TEXT DEFAULT CURRENT_TIMESTAMP, message TEXT);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

# Added in 0.2.0. Both tables are append-only (enforced by triggers): external trials can
# only ever raise N, and annotations live apart from the trial rows, which they never alter.
SCHEMA_ANNOTATIONS = """
CREATE TABLE IF NOT EXISTS external_trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP,
  n INTEGER NOT NULL CHECK (n > 0),
  reason TEXT NOT NULL CHECK (length(trim(reason)) > 0)
);
CREATE TABLE IF NOT EXISTS annotations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP,
  cache_key TEXT NOT NULL,
  note TEXT NOT NULL,
  tags TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS ix_annotations_key ON annotations(cache_key);
CREATE TRIGGER IF NOT EXISTS external_trials_no_update BEFORE UPDATE ON external_trials
  BEGIN SELECT RAISE(ABORT, 'external_trials is append-only'); END;
CREATE TRIGGER IF NOT EXISTS external_trials_no_delete BEFORE DELETE ON external_trials
  BEGIN SELECT RAISE(ABORT, 'external_trials is append-only'); END;
CREATE TRIGGER IF NOT EXISTS annotations_no_update BEFORE UPDATE ON annotations
  BEGIN SELECT RAISE(ABORT, 'annotations is append-only'); END;
CREATE TRIGGER IF NOT EXISTS annotations_no_delete BEFORE DELETE ON annotations
  BEGIN SELECT RAISE(ABORT, 'annotations is append-only'); END;
"""

# Added in 0.3.0: the normalized source of each distinct strategy (code_hash), written once.
# The strategy's source text lands in the study folder; do not share a ledger you want private.
SCHEMA_CODE = """
CREATE TABLE IF NOT EXISTS code_versions (
  code_hash TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  first_seen TEXT DEFAULT CURRENT_TIMESTAMP
);
"""

COLUMNS = ["study", "params", "code_hash", "data_hash", "cache_key", "status", "error", "n_obs",
           "sharpe", "mean", "std", "skew", "kurtosis", "started_at", "finished_at", "duration",
           "honestsweep_version", "python_version", "hostname", "run_id", "grid_pos",
           "optuna_trial"]

_IS_WINDOWS = os.name == "nt"
_SAFE_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")


def home() -> Path:
    return Path(os.environ.get("HONESTSWEEP_HOME", ".honestsweep"))


_FIRST_WRITE_GRACE = 3.0  # seconds a fresh returns file may exist before its first ledger row


def _newest_age(files) -> float:
    """Seconds since the most recently modified file changed (inf if none can be stat'ed)."""
    ages = []
    for f in files:
        try:
            ages.append(time.time() - f.stat().st_mtime)
        except OSError:
            pass
    return min(ages) if ages else float("inf")


def _can_write(root: Path) -> bool:
    db = root / "ledger.sqlite"
    return os.access(root, os.W_OK) and (not db.exists() or os.access(db, os.W_OK))


class Ledger:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.db_path = self.root / "ledger.sqlite"
        self.readonly = self.db_path.exists() and not _can_write(self.root)
        if self.readonly:
            self._open_readonly()
            self._check_not_emptied()
            return
        (self.root / "returns").mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(self.db_path, timeout=30)
        # Several processes may create a brand-new study at once; first-time setup can
        # raise "database is locked" despite the timeout, so retry it.
        for attempt in range(50):
            try:
                self.con.execute("PRAGMA journal_mode=WAL")
                self.con.executescript(SCHEMA)
                self.con.executescript(SCHEMA_ANNOTATIONS)  # no-op on ledgers that have it
                self.con.executescript(SCHEMA_CODE)
                have = {r[1] for r in self.con.execute("PRAGMA table_info(trials)")}
                if "sweeplab_version" in have and "honestsweep_version" not in have:
                    # ledgers written under the project's working name (sweeplab)
                    self.con.execute("ALTER TABLE trials RENAME COLUMN sweeplab_version TO honestsweep_version")
                for col in ("run_id", "grid_pos", "optuna_trial"):  # ledgers created before these existed
                    if col not in have:
                        self.con.execute(f"ALTER TABLE trials ADD COLUMN {col} INTEGER")
                self.con.commit()
                break
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or attempt == 49:
                    raise
                time.sleep(0.1 + 0.05 * attempt)
        self._check_not_emptied()

    def _open_readonly(self) -> None:
        """Open an existing ledger on read-only storage (an archive, a read-only mount).

        SQLite cannot open a WAL database with mode=ro unless it can create the -shm file, so
        use immutable=1. That is only safe when nothing can still be in the WAL, hence the
        check below: a non-empty -wal file means unmerged rows, and we refuse rather than
        silently read a stale snapshot.
        """
        wal = Path(str(self.db_path) + "-wal")
        if wal.exists() and wal.stat().st_size > 0:
            raise LedgerReadOnlyError(
                f"ledger {self.db_path} is read-only but has an unmerged write-ahead log "
                f"({wal.name}); open it once on writable storage (or copy the folder somewhere "
                "writable) so the log is merged into ledger.sqlite")
        uri = f"file:{quote(self.db_path.resolve().as_posix())}?immutable=1"
        self.con = sqlite3.connect(uri, uri=True)

    def _check_not_emptied(self) -> None:
        """Returns files with no trial rows at all mean the history was lost, not that the study is new.

        A zero-byte or damaged-then-recreated ledger.sqlite, a dropped trials table, or a deleted
        -wal file after a crash all come back as a valid empty database; starting from N = 0 would
        silently un-deflate every later result.
        """
        try:
            n = self.con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        except sqlite3.OperationalError:  # no trials table (read-only open of a foreign file)
            n = 0
        if n:
            return
        orphans = list((self.root / "returns").glob("*.parquet"))
        if orphans and not self.readonly:
            # Another process may be recording the study's very first trial: Ledger.add writes
            # the Parquet before the row. Give a returns file written moments ago time to get its row.
            deadline = time.monotonic() + _FIRST_WRITE_GRACE
            while time.monotonic() < deadline and _newest_age(orphans) < _FIRST_WRITE_GRACE:
                time.sleep(0.05)
                if self.con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]:
                    return
                orphans = list((self.root / "returns").glob("*.parquet"))
        if orphans:
            self.con.close()
            raise LedgerLostHistoryError(
                f"ledger {self.db_path} has no trials, but {len(orphans)} returns file(s) exist in "
                f"{self.root / 'returns'}: the trial history appears to have been lost (empty or "
                "replaced ledger.sqlite, dropped table, deleted -wal file). Restore ledger.sqlite "
                "(with its -wal file) from a backup, or delete returns/*.parquet to start the "
                "study from scratch.")

    def _writable(self) -> None:
        if self.readonly:
            raise LedgerReadOnlyError(f"ledger {self.db_path} is on read-only storage; it cannot be written")

    def set_meta(self, key: str, value) -> None:
        self._writable()
        with self.con:
            self.con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                             (key, str(value)))

    def get_meta(self, key: str, default=None):
        r = self.con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else default

    def _returns_path(self, cache_key: str) -> Path:
        # cache_key comes from a SQLite row, which may belong to a shared or merged ledger;
        # never let it escape the returns/ folder.
        if not isinstance(cache_key, str) or not _SAFE_KEY.fullmatch(cache_key):
            raise LedgerCorruptError(f"invalid cache_key {cache_key!r}: expected a short [A-Za-z0-9_-] token")
        return self.root / "returns" / f"{cache_key}.parquet"

    @contextmanager
    def _write_txn(self):
        """BEGIN IMMEDIATE: take SQLite's write lock up front, so the checks made inside the
        block (and the insert that follows) cannot interleave with another process's."""
        self.con.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.con.rollback()
            raise
        else:
            self.con.commit()

    def _write_returns(self, cache_key: str, returns: pd.Series) -> None:
        """Write the Parquet atomically: temp file in the same folder, fsync, os.replace.

        A reader (or a crash) never sees a half-written ``<cache_key>.parquet``. The temp name
        ends in ``.tmp``, so the ``*.parquet`` globs ignore it; it is removed on any error.
        """
        final = self._returns_path(cache_key)
        tmp = final.with_name(f".{cache_key}.{os.getpid()}-{uuid.uuid4().hex}.tmp")
        try:
            returns.rename("returns").to_frame().to_parquet(tmp)
            with open(tmp, "rb+") as f:  # flush the data to disk before the rename publishes it
                os.fsync(f.fileno())
            for attempt in range(20):
                try:
                    os.replace(tmp, final)
                    break
                except PermissionError:
                    # Windows: the target is briefly open in another process. Bounded retry.
                    if not _IS_WINDOWS or attempt == 19:
                        raise
                    time.sleep(0.01 * (attempt + 1))
        finally:
            with contextlib.suppress(OSError):
                tmp.unlink()

    def add(self, row: dict, returns: pd.Series | None = None, replace: bool = False) -> int:
        """Write returns first, then the ledger row, so an ok row always has its Parquet.

        At most one ``ok`` row is kept per cache_key: if another process already recorded one
        (two sweeps of the same grid raced), nothing is inserted and that row's id is returned.
        ``replace=True`` (a forced rerun) skips that guard: a new ok row is appended and the
        Parquet is overwritten, and the latest ok row wins on read.
        """
        self._writable()
        key = row["cache_key"]
        is_ok = row.get("status") == "ok" and not replace
        seen = 0  # newest ok row for this key at the time we looked
        if is_ok and returns is not None:
            # Read `seen` BEFORE has_ok: a row another process inserts between the two reads must
            # stay newer than `seen`, or the check inside the transaction would not notice it.
            seen = self._ok_trial_id(key, newest=True) or 0
            if self.has_ok(key):
                return self._ok_trial_id(key)  # already recorded: don't rewrite its Parquet
            # else: an ok row whose Parquet is gone or unusable (or none at all): add a new one
        if returns is not None:
            self._write_returns(key, returns)
        cols = ",".join(COLUMNS)
        qs = ",".join("?" * len(COLUMNS))
        with self._write_txn():
            if is_ok:  # an ok row that appeared since we looked: another process won the race
                r = self.con.execute("SELECT MIN(trial_id) FROM trials WHERE cache_key=? "
                                     "AND status='ok' AND trial_id>?", (key, seen)).fetchone()
                if r[0] is not None:
                    return r[0]
            cur = self.con.execute(f"INSERT INTO trials ({cols}) VALUES ({qs})",
                                   [row.get(c) for c in COLUMNS])
        return cur.lastrowid

    def _ok_trial_id(self, cache_key: str, newest: bool = False):
        agg = "MAX" if newest else "MIN"
        r = self.con.execute(f"SELECT {agg}(trial_id) FROM trials WHERE cache_key=? AND status='ok'",
                             (cache_key,)).fetchone()
        return r[0]

    def next_run_id(self) -> int:
        """Reserve a run_id no other process can be handed.

        The id is allocated under BEGIN IMMEDIATE from a counter in ``meta`` (``last_run_id``),
        floored at the highest run_id already in ``trials`` so older ledgers carry on from
        where they were. Reserving is permanent: a sweep that records no rows leaves a gap.
        """
        self._writable()
        with self._write_txn():
            r = self.con.execute("SELECT value FROM meta WHERE key='last_run_id'").fetchone()
            top = self.con.execute("SELECT COALESCE(MAX(run_id), 0) FROM trials").fetchone()[0]
            try:
                last = int(r[0]) if r else 0
            except ValueError:
                last = 0
            rid = max(last, int(top)) + 1
            self.con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_run_id', ?)",
                             (str(rid),))
        return rid

    def signature(self) -> tuple:
        """Cheap fingerprint of the ledger, to invalidate cached statistics."""
        return tuple(self.con.execute(
            "SELECT COUNT(*), COALESCE(MAX(trial_id), 0), "
            "(SELECT COALESCE(SUM(n), 0) FROM external_trials) FROM trials").fetchone())

    def add_code_version(self, code_hash: str, source: str) -> None:
        """Remember the normalized source of a strategy, once per ``code_hash`` (idempotent)."""
        if getattr(self, "readonly", False):
            return
        with self.con:
            self.con.execute("INSERT OR IGNORE INTO code_versions (code_hash, source) VALUES (?, ?)",
                             (code_hash, source))

    def code_versions(self) -> pd.DataFrame:
        """code_hash, source, first_seen of every strategy version run in this study."""
        try:
            return pd.read_sql_query("SELECT code_hash, source, first_seen FROM code_versions ORDER BY rowid", self.con)
        except (sqlite3.Error, pd.errors.DatabaseError):  # a read-only ledger from before 0.3.0 has no such table
            return pd.DataFrame(columns=["code_hash", "source", "first_seen"])

    def add_external(self, n: int, reason: str) -> int:
        self._writable()
        with self.con:
            cur = self.con.execute("INSERT INTO external_trials (n, reason) VALUES (?, ?)", (n, reason))
        return cur.lastrowid

    def external_total(self) -> int:
        return int(self.con.execute("SELECT COALESCE(SUM(n), 0) FROM external_trials").fetchone()[0])

    def external_trials(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT id, ts, n, reason FROM external_trials ORDER BY id", self.con)

    def add_annotation(self, cache_key: str, note: str, tags: list[str]) -> int:
        import json
        self._writable()
        with self.con:
            cur = self.con.execute("INSERT INTO annotations (cache_key, note, tags) VALUES (?, ?, ?)",
                                   (cache_key, note, json.dumps(tags)))
        return cur.lastrowid

    def annotations(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT id, ts, cache_key, note, tags FROM annotations ORDER BY id", self.con)
        import json
        df["tags"] = df["tags"].map(json.loads)
        return df

    def keys_for_params(self, params: str) -> list[str]:
        return [r[0] for r in self.con.execute(
            "SELECT DISTINCT cache_key FROM trials WHERE params=? ORDER BY cache_key", (params,))]

    def has_key(self, cache_key: str) -> bool:
        return self.con.execute("SELECT 1 FROM trials WHERE cache_key=? LIMIT 1", (cache_key,)).fetchone() is not None

    def has_ok(self, cache_key: str) -> bool:
        """True if an ok row exists and its returns file is usable (see returns_file_ok)."""
        if not isinstance(cache_key, str) or not _SAFE_KEY.fullmatch(cache_key):
            return False
        rows = self.con.execute("SELECT n_obs FROM trials WHERE cache_key=? AND status='ok'",
                                (cache_key,)).fetchall()
        return bool(rows) and self.returns_file_ok(cache_key, {r[0] for r in rows})

    def returns_file_ok(self, cache_key: str, n_obs: set) -> bool:
        """The Parquet file exists, parses, has a 'returns' column and as many rows as the ledger says.

        Only the Parquet footer is read, so this is cheap. A file that fails is treated as a cache
        miss by Study.run, which recomputes it.
        """
        try:
            md = pq.read_metadata(self._returns_path(cache_key))
            return "returns" in md.schema.names and md.num_rows in n_obs
        except (OSError, ValueError, pa.ArrowException):
            return False

    def load_returns(self, cache_key: str) -> pd.Series:
        return pd.read_parquet(self._returns_path(cache_key))["returns"]

    def trials(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM trials ORDER BY trial_id", self.con)

    def log_event(self, message: str) -> None:
        self._writable()
        with self.con:
            self.con.execute("INSERT INTO events (message) VALUES (?)", (message,))

    def close(self):
        self.con.close()

    # -- environment record (append-only: written once, when the ledger gets its first trial) --
    def record_env(self) -> None:
        """Remember which Python / pandas / numpy / honestsweep wrote this study.

        Only a ledger with no trials yet records anything, and a key is never overwritten, so
        ledgers from before this existed stay without it (no baseline, hence no warning).
        Skipped on a read-only ledger.
        """
        if getattr(self, "readonly", False):
            return
        try:
            with self.con:
                if self.con.execute("SELECT 1 FROM trials LIMIT 1").fetchone() is not None:
                    return
                self.con.executemany("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
                                     list(current_env().items()))
        except sqlite3.OperationalError:  # read-only storage that Ledger did not detect
            return

    def env_mismatches(self) -> list[str]:
        """What differs between the recorded environment and this process, in words.

        Only Python's minor version and pandas' major version are compared: those change
        code_hash and data_hash. Empty when nothing was recorded.
        """
        out = []
        now = current_env()
        for key, label in (("env_python", "Python"), ("env_pandas", "pandas")):
            was = self.get_meta(key)
            if was is not None and was != now[key]:
                out.append(f"{label} {was} -> {now[key]}")
        return out

    def env_diagnostic(self) -> Diagnostic | None:
        """The ``env.mismatch`` diagnostic, or None when the environment matches (or was not recorded)."""
        return env_mismatch(self.env_mismatches())

    def env_warning(self) -> str | None:
        d = self.env_diagnostic()
        return None if d is None else d.message

    def forget_env(self) -> None:
        with self.con:
            self.con.execute("DELETE FROM meta WHERE key LIKE 'env!_%' ESCAPE '!'")


def current_env() -> dict:
    import numpy as np

    from . import __version__
    return {"env_python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "env_honestsweep": __version__,
            "env_pandas": pd.__version__.split(".")[0],
            "env_numpy": np.__version__.split(".")[0]}
