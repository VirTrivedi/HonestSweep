"""Append-only SQLite ledger plus one Parquet file of returns per trial."""
from __future__ import annotations

import contextlib
import os
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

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

COLUMNS = ["study", "params", "code_hash", "data_hash", "cache_key", "status", "error", "n_obs",
           "sharpe", "mean", "std", "skew", "kurtosis", "started_at", "finished_at", "duration",
           "honestsweep_version", "python_version", "hostname", "run_id", "grid_pos",
           "optuna_trial"]

_IS_WINDOWS = os.name == "nt"
_SAFE_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")


def home() -> Path:
    return Path(os.environ.get("HONESTSWEEP_HOME", ".honestsweep"))


class Ledger:
    def __init__(self, root: Path):
        self.root = Path(root)
        (self.root / "returns").mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "ledger.sqlite"
        self.con = sqlite3.connect(self.db_path, timeout=30)
        # Several processes may create a brand-new study at once; first-time setup can
        # raise "database is locked" despite the timeout, so retry it.
        for attempt in range(50):
            try:
                self.con.execute("PRAGMA journal_mode=WAL")
                self.con.executescript(SCHEMA)
                self.con.executescript(SCHEMA_ANNOTATIONS)  # no-op on ledgers that have it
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

    def set_meta(self, key: str, value) -> None:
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
            raise ValueError(f"invalid cache_key {cache_key!r}: expected a short [A-Za-z0-9_-] token")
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

    def add(self, row: dict, returns: pd.Series | None = None) -> int:
        """Write returns first, then the ledger row, so an ok row always has its Parquet.

        At most one ``ok`` row is kept per cache_key: if another process already recorded one
        (two sweeps of the same grid raced), nothing is inserted and that row's id is returned.
        """
        key = row["cache_key"]
        is_ok = row.get("status") == "ok"
        seen = 0  # newest ok row for this key at the time we looked
        if is_ok and returns is not None:
            if self.has_ok(key):
                return self._ok_trial_id(key)  # already recorded: don't rewrite its Parquet
            seen = self._ok_trial_id(key, newest=True) or 0  # ok row whose Parquet is gone: re-add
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

    def add_external(self, n: int, reason: str) -> int:
        with self.con:
            cur = self.con.execute("INSERT INTO external_trials (n, reason) VALUES (?, ?)", (n, reason))
        return cur.lastrowid

    def external_total(self) -> int:
        return int(self.con.execute("SELECT COALESCE(SUM(n), 0) FROM external_trials").fetchone()[0])

    def external_trials(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT id, ts, n, reason FROM external_trials ORDER BY id", self.con)

    def add_annotation(self, cache_key: str, note: str, tags: list[str]) -> int:
        import json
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
        r = self.con.execute("SELECT 1 FROM trials WHERE cache_key=? AND status='ok' LIMIT 1",
                             (cache_key,)).fetchone()
        return r is not None and _SAFE_KEY.fullmatch(cache_key) is not None \
            and self._returns_path(cache_key).exists()

    def seen_pair(self, code_hash: str, params: str) -> bool:
        return self.con.execute("SELECT 1 FROM trials WHERE code_hash=? AND params=? LIMIT 1",
                                (code_hash, params)).fetchone() is not None

    def load_returns(self, cache_key: str) -> pd.Series:
        return pd.read_parquet(self._returns_path(cache_key))["returns"]

    def trials(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM trials ORDER BY trial_id", self.con)

    def log_event(self, message: str) -> None:
        with self.con:
            self.con.execute("INSERT INTO events (message) VALUES (?)", (message,))

    def close(self):
        self.con.close()
