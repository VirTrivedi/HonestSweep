"""``SqliteParquetStore`` (``Ledger``): the append-only SQLite ledger plus one Parquet file per trial.

Layout of a study folder, the schema and the invariants are in ``docs/ledger-format.md``. Summary:

* ``manifest.json`` and ``PRAGMA user_version`` say which format the folder is; a folder with another
  format is refused, never migrated.
* ``trials`` rows are only ever inserted (triggers refuse UPDATE and DELETE). A forced rerun appends
  a new ok row and atomically replaces the Parquet file; the latest ok row wins on read.
* The Parquet file is written (atomically) before its row, so an ok row always has its file.
* Several processes may use one study folder on a local filesystem; SQLite's write lock serializes
  them (``BEGIN IMMEDIATE``). A network filesystem is supported for one host only: the database
  then uses a rollback journal instead of WAL and a ``store.network_fs`` diagnostic is recorded.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sqlite3
import uuid
import weakref
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import pandas as pd

from .. import diagnostics as dg
from ..diagnostics import Diagnostic
from ..errors import (
    LedgerCorruptError,
    LedgerError,
    LedgerReadOnlyError,
    LedgerVersionError,
    UsageError,
)
from . import env as _env
from . import manifest
from . import returns as rfiles
from .connection import _is_busy, open_immutable, open_rw, write_txn
from .fs import network_fs
from .integrity import IntegrityReport, check_not_emptied, verify
from .layout import DB_NAME, is_safe_key, retry_permission
from .prune import DEFAULT_MIN_AGE, PruneReport
from .prune import prune as _prune
from .schema import DDL, INSERT_COLUMNS, PROPOSALS_DDL, ROW_COLUMNS, SCHEMA_VERSION, TABLES

_IN_CHUNK = 500  # cache keys per ``IN (...)`` query


def _can_write(root: Path) -> bool:
    db = root / DB_NAME
    return os.access(root, os.W_OK) and (not db.exists() or os.access(db, os.W_OK))


MAX_PROPOSAL_BYTES = 8 * 1024 * 1024  # one proposal's JSON (basis + configs + options)


def _plain(obj: Any, where: str) -> Any:
    """``obj`` as plain JSON types, or ``UsageError``: nothing is stringified silently.

    numpy scalars become Python numbers, numpy arrays and tuples become lists, dict keys must be
    ``str``, floats must be finite. Sets, paths, timestamps and other objects are refused, so what a
    proposal records is exactly what the caller passed.
    """
    import numpy as np

    if isinstance(obj, np.generic):
        obj = obj.item()
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise UsageError(f"a proposal must be JSON-serializable: {where} is {obj}")
        return obj
    if isinstance(obj, np.ndarray):
        obj = obj.tolist()
    if isinstance(obj, (list, tuple)):
        return [_plain(v, f"{where}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, dict):
        bad = [k for k in obj if not isinstance(k, str)]
        if bad:
            raise UsageError(f"a proposal's dict keys must be strings: {where} has key {bad[0]!r}")
        return {k: _plain(v, f"{where}.{k}") for k, v in obj.items()}
    raise UsageError(f"a proposal must be JSON-serializable: {where} is a {type(obj).__name__} ({obj!r:.60})")


def _dumps(obj: Any, where: str) -> str:
    try:
        return json.dumps(_plain(obj, where), sort_keys=True, allow_nan=False)
    except RecursionError:
        raise UsageError(f"a proposal must be JSON-serializable: {where} is nested too deeply") from None


def _close_quietly(con: sqlite3.Connection) -> None:
    try:
        con.close()
    except sqlite3.Error:
        pass


def _inspect(con: sqlite3.Connection, path: Path) -> tuple[int, set[str]]:
    """(user_version, table names) of a database, read in ONE snapshot, or a clear error if it is not one.

    Reading the two separately would race with a process that is creating the ledger (it commits the
    schema and the version together): version 0 from before, tables from after, would look like an
    unstamped pre-0.3.0 ledger. Only a database whose snapshot has tables but no version is old.
    """
    own_txn = not con.in_transaction
    try:
        if own_txn:
            con.execute("BEGIN")
        try:
            uv = con.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            if own_txn:
                con.rollback()
    except sqlite3.OperationalError as e:
        if _is_busy(e):
            raise
        raise LedgerCorruptError(f"{path} is not a usable SQLite database ({e})") from None
    except sqlite3.DatabaseError as e:
        raise LedgerCorruptError(f"{path} is not a usable SQLite database ({e})") from None
    return uv, tables - {"sqlite_sequence"}


class SqliteParquetStore:
    """The one ``Store`` implementation. ``Ledger`` is its usual name."""

    def __init__(self, root: str | Path, *, writer_id: str | None = None):
        self.root = Path(root)
        self.db_path = self.root / DB_NAME
        self.writer_id = writer_id or uuid.uuid4().hex  # one per open store: a future merge keys on (writer_id, seq)
        self._seq = 0
        self._con: sqlite3.Connection | None = None
        self._closed = True
        self.readonly = False
        self.diagnostics: list[Diagnostic] = []
        self._open()

    # -- opening ---------------------------------------------------------------
    def _open(self) -> None:
        self.diagnostics = []
        self._first_done = False
        self.readonly = self.db_path.exists() and not _can_write(self.root)
        self._con = self._open_readonly() if self.readonly else self._open_writable()
        self._closed = False
        self._finalizer = weakref.finalize(self, _close_quietly, self._con)  # no ResourceWarning if never closed
        self._file_id = self._stat_id()
        try:
            check_not_emptied(self._con, self.root, self.db_path)
            self._first_done = bool(manifest.read(self.root).get("first_write_done"))
            if not self._first_done and not self.readonly and self.count_rows():
                self._mark_first_write()  # a crash between the first commit and the marker
        except BaseException:
            self.close()
            raise

    def _open_writable(self) -> sqlite3.Connection:
        self.root.mkdir(parents=True, exist_ok=True)
        net = network_fs(self.root)
        con = open_rw(self.db_path, lambda con: self._setup(con, "delete" if net else "wal"))
        (self.root / "returns").mkdir(exist_ok=True)  # only once the folder is known to be a format-1 ledger
        if net is not None:
            mode = str(con.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            self.diagnostics.append(dg.network_fs(net, str(self.root), wal_kept=mode == "wal"))
        return con

    def _setup(self, con: sqlite3.Connection, journal: str) -> None:
        uv, tables = _inspect(con, self.db_path)
        fresh = uv == 0 and not tables
        self._check_version(uv, tables)
        current = str(con.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        if current != journal:
            try:
                con.execute(f"PRAGMA journal_mode={journal}")
            except sqlite3.OperationalError as e:
                if journal == "wal" or not _is_busy(e):
                    raise  # (the caller retries a locked database) ; leaving WAL can wait for a quieter moment
        if fresh:
            self._create(con)
        else:
            self._validate(con, uv, tables)

    def _create(self, con: sqlite3.Connection) -> None:
        """Create the schema, the version stamp and the manifest in one transaction. If another
        process got there first (it holds the lock until it commits), validate its work instead."""
        with write_txn(con, self.db_path):
            uv, tables = _inspect(con, self.db_path)
            if uv == 0 and not tables:
                for stmt in DDL:
                    con.execute(stmt)
                con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                manifest.write(self.root)
                manifest.read(self.root)  # an existing manifest of a newer format is an error
                return
        self._validate(con, uv, tables)

    def _check_version(self, uv: int, tables: set[str]) -> None:
        if uv == 0 and tables:
            raise LedgerVersionError(
                f"ledger {self.db_path} was written by honestsweep before 0.3.0 (it has no format "
                "version). honestsweep 0.3 cannot read 0.1 or 0.2 ledgers: start a new study, or "
                "keep using honestsweep 0.2 for this one.")
        if uv > SCHEMA_VERSION:
            raise LedgerVersionError(
                f"ledger {self.db_path} is format {uv}, written by a newer honestsweep; this "
                f"version reads format {SCHEMA_VERSION}. Upgrade honestsweep to open it.")
        if uv < 0:
            raise LedgerCorruptError(f"ledger {self.db_path} has an invalid format version {uv}")

    def _validate(self, con: sqlite3.Connection, uv: int, tables: set[str]) -> None:
        """A format-1 database has its manifest and all of its tables."""
        body = manifest.read(self.root)
        if body["schema_version"] != uv:
            raise LedgerCorruptError(f"{self.db_path} is format {uv} but manifest.json says "
                                     f"{body['schema_version']}: the two files come from different ledgers")
        missing = [t for t in TABLES if t not in tables]
        if "trials" in missing:  # returns files without the trials table are lost history
            check_not_emptied(con, self.root, self.db_path)
        if missing:
            raise LedgerCorruptError(f"ledger {self.db_path} is missing table(s) {', '.join(missing)}; "
                                     "restore ledger.sqlite from a backup")

    def _open_readonly(self) -> sqlite3.Connection:
        """Open an existing ledger on read-only storage (an archive, a read-only mount).

        immutable=1 is only safe when nothing can still be in the WAL, hence the check: a
        non-empty -wal file means unmerged rows, and we refuse rather than read a stale snapshot.
        """
        wal = Path(str(self.db_path) + "-wal")
        if wal.exists() and wal.stat().st_size > 0:
            raise LedgerReadOnlyError(
                f"ledger {self.db_path} is read-only but has an unmerged write-ahead log "
                f"({wal.name}); open it once on writable storage (or copy the folder somewhere "
                "writable) so the log is merged into ledger.sqlite")
        con = open_immutable(self.db_path)
        try:
            uv, tables = _inspect(con, self.db_path)
            self._check_version(uv, tables)
            if uv == 0:  # an empty file on read-only storage: nothing to read
                check_not_emptied(con, self.root, self.db_path)
                raise LedgerCorruptError(f"ledger {self.db_path} is empty")
            self._validate(con, uv, tables)
        except BaseException:
            con.close()
            raise
        return con

    def _stat_id(self) -> tuple[int, int] | None:
        """(device, inode) of ledger.sqlite, or None where the platform gives no usable inode."""
        try:
            st = os.stat(self.db_path)
        except OSError:
            return None
        return (st.st_dev, st.st_ino) if st.st_ino else None

    def _check_same_file(self) -> None:
        """The folder this store opened is still where it was (not reset or moved by another handle)."""
        if self._file_id is not None and self._stat_id() != self._file_id:
            raise LedgerError(f"the study at {self.root} was reset or moved while this handle was open; "
                              "close it and reopen the study (its history is in the moved folder)")

    def _mark_first_write(self) -> None:
        manifest.mark_first_write(self.root)
        self._first_done = True

    # -- connection and lifecycle -----------------------------------------------
    @property
    def con(self) -> sqlite3.Connection:
        """The raw connection. For the store's own modules and for tests; nothing else touches it."""
        if self._closed or self._con is None:
            raise LedgerError(f"ledger {self.db_path} is closed")
        return self._con

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        """Close the database connection. Safe to call twice; the ledger cannot be used afterwards."""
        if self._closed:
            return
        self._closed = True
        self._finalizer()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _writable(self) -> None:
        if self.readonly:
            raise LedgerReadOnlyError(f"ledger {self.db_path} is on read-only storage; it cannot be written")

    @contextmanager
    def _txn(self) -> Iterator[sqlite3.Connection]:
        self._writable()
        self._check_same_file()
        with write_txn(self.con, self.db_path) as con:
            yield con

    # -- meta and events ---------------------------------------------------------
    def set_meta(self, key: str, value: Any) -> None:
        self._writable()
        self._check_same_file()
        if self.get_meta(key) == str(value):  # already that value: no write transaction
            return
        with self._txn() as con:
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))

    def get_meta(self, key: str, default: Any = None) -> Any:
        r = self.con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r[0] if r else default

    def log_event(self, message: str) -> None:
        with self._txn() as con:
            con.execute("INSERT INTO events (message) VALUES (?)", (message,))

    # -- trials ------------------------------------------------------------------
    def add(self, row: dict, returns: pd.Series | None = None, replace: bool = False) -> int:
        """Write returns first, then the ledger row, so an ok row always has its Parquet.

        The returns file is content-addressed (its name carries its SHA-256) and is never overwritten
        with different bytes, so losing a race, a crash or a busy lock leaves at most an unreferenced
        file, never a row whose checksum is wrong.

        At most one ``ok`` row is kept per cache_key: if another process already recorded one
        (two sweeps of the same grid raced), nothing is inserted and that row's id is returned.
        ``replace=True`` (a forced rerun) skips that guard: a new ok row is appended pointing at the
        new file, and the latest ok row wins on read; the older file stays.
        """
        self._writable()
        self._check_same_file()
        key = row["cache_key"]
        is_ok = row.get("status") == "ok" and not replace
        seen = 0  # newest ok row for this key at the time we looked
        if is_ok and returns is not None:
            # Read `seen` BEFORE has_ok: a row another process inserts between the two reads must
            # stay newer than `seen`, or the check inside the transaction would not notice it.
            seen = self._ok_trial_id(key, newest=True) or 0
            if self.has_ok(key):
                return self._ok_trial_id(key)  # type: ignore[return-value]  # already recorded: keep its Parquet
            # else: an ok row whose Parquet is gone or unusable (or none at all): add a new one
        sha = None
        if returns is not None:
            sha = rfiles.write_atomic(self.root, key, returns)
        cols = ",".join(INSERT_COLUMNS)
        qs = ",".join("?" * len(INSERT_COLUMNS))
        with self._txn() as con:
            if is_ok:  # an ok row that appeared since we looked: another process won the race
                r = con.execute("SELECT MIN(trial_id) FROM trials WHERE cache_key=? "
                                "AND status='ok' AND trial_id>?", (key, seen)).fetchone()
                if r[0] is not None:
                    return r[0]
            self._seq += 1
            cur = con.execute(f"INSERT INTO trials ({cols}) VALUES ({qs})",
                              [*(row.get(c) for c in ROW_COLUMNS), self.writer_id, self._seq, sha])
        if not self._first_done:
            # the row is already committed; a failure here (Windows sharing violation, a vanished
            # manifest) is healed by the next open, so it must not turn a stored trial into an error
            with contextlib.suppress(OSError, LedgerCorruptError):
                self._mark_first_write()
        return cur.lastrowid  # type: ignore[return-value]

    def _ok_trial_id(self, cache_key: str, newest: bool = False) -> int | None:
        agg = "MAX" if newest else "MIN"
        r = self.con.execute(f"SELECT {agg}(trial_id) FROM trials WHERE cache_key=? AND status='ok'",
                             (cache_key,)).fetchone()
        return r[0]

    def next_run_id(self) -> int:
        """Reserve a run_id no other process can be handed.

        Allocated under BEGIN IMMEDIATE from a counter in ``meta`` (``last_run_id``), never below the
        highest run_id already in ``trials``. Reserving is permanent: a sweep that records no rows
        leaves a gap.
        """
        with self._txn() as con:
            r = con.execute("SELECT value FROM meta WHERE key='last_run_id'").fetchone()
            top = con.execute("SELECT COALESCE(MAX(run_id), 0) FROM trials").fetchone()[0]
            try:
                last = int(r[0]) if r else 0
            except ValueError:
                last = 0
            rid = max(last, int(top)) + 1
            con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('last_run_id', ?)", (str(rid),))
        return rid

    def signature(self) -> tuple:
        """Cheap fingerprint of the ledger, to invalidate cached statistics."""
        return tuple(self.con.execute(
            "SELECT COUNT(*), COALESCE(MAX(trial_id), 0), "
            "(SELECT COALESCE(SUM(n), 0) FROM external_trials) FROM trials").fetchone())

    def trials(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM trials ORDER BY trial_id", self.con)

    def export_rows(self) -> tuple[list[str], list[tuple]]:
        """Every trial row as ``(column names, tuples)``, in trial_id order."""
        cur = self.con.execute("SELECT * FROM trials ORDER BY trial_id")
        return [d[0] for d in cur.description], cur.fetchall()

    def has_ok_rows(self, code_hash: str, data_hash: str) -> bool:
        """True if some ok row was recorded for this code and data (one ``EXISTS``
        query: no table load)."""
        return self.con.execute(
            "SELECT EXISTS(SELECT 1 FROM trials WHERE code_hash=? AND data_hash=? AND status='ok')",
            (code_hash, data_hash)).fetchone()[0] == 1

    def count_rows(self) -> int:
        return int(self.con.execute("SELECT COUNT(*) FROM trials").fetchone()[0])

    def count_trials(self, external: bool = False) -> int:
        """N: the number of distinct (code_hash, params) pairs, plus the external trials if asked."""
        n = int(self.con.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT code_hash, params FROM trials)").fetchone()[0])
        return n + self.external_total() if external else n

    def keys_for_params(self, params: str) -> list[str]:
        return [r[0] for r in self.con.execute(
            "SELECT DISTINCT cache_key FROM trials WHERE params=? ORDER BY cache_key", (params,))]

    def has_key(self, cache_key: str) -> bool:
        return self.con.execute("SELECT 1 FROM trials WHERE cache_key=? LIMIT 1", (cache_key,)).fetchone() is not None

    def has_ok(self, cache_key: str) -> bool:
        """True if an ok row exists and its returns file is usable (see ``returns_file_ok``)."""
        return cache_key in self.has_ok_many([cache_key])

    def has_ok_many(self, cache_keys: Iterable[str]) -> set[str]:
        """The keys that are cache hits: the newest ok row's returns file passes ``returns_file_ok``.

        One indexed query per 500 keys, then one Parquet footer read per hit.
        """
        keys = [k for k in dict.fromkeys(cache_keys) if is_safe_key(k)]
        newest: dict[str, tuple] = {}
        for i in range(0, len(keys), _IN_CHUNK):
            chunk = keys[i:i + _IN_CHUNK]
            marks = ",".join("?" * len(chunk))
            for key, n, sha in self.con.execute(
                    f"SELECT cache_key, n_obs, returns_sha256 FROM trials WHERE status='ok' "
                    f"AND cache_key IN ({marks}) ORDER BY trial_id", chunk):
                newest[key] = (n, sha)
        return {k for k, (n, sha) in newest.items() if self.returns_file_ok(k, {n}, sha)}

    def latest_ok_sharpe(self, cache_key: str) -> float | None:
        """The per-period Sharpe of the newest ok row of this key, or None if it has none."""
        r = self.con.execute("SELECT sharpe FROM trials WHERE cache_key=? AND status='ok' "
                             "ORDER BY trial_id DESC LIMIT 1", (cache_key,)).fetchone()
        return None if r is None else float(r[0])

    # -- returns files -----------------------------------------------------------
    def returns_file_ok(self, cache_key: str, n_obs: set, sha256: str | None = None) -> bool:
        """The Parquet file exists, parses, has a 'returns' column and as many rows as the ledger says.

        Only the Parquet footer is read, so this is cheap. A file that fails is treated as a cache
        miss by ``Study.run``, which recomputes it.
        """
        try:
            path = rfiles.path_for(self.root, cache_key, sha256)
        except LedgerCorruptError:
            return False
        return rfiles.footer_ok(path, n_obs)

    def _returns_row(self, cache_key: str):
        rfiles.path_for(self.root, cache_key)  # rejects an unsafe key before any query
        row = self.con.execute("SELECT n_obs, returns_sha256 FROM trials WHERE cache_key=? AND status='ok' "
                               "ORDER BY trial_id DESC LIMIT 1", (cache_key,)).fetchone()
        n_obs, sha = row or (None, None)
        return rfiles.path_for(self.root, cache_key, sha), n_obs, sha

    def load_returns(self, cache_key: str) -> pd.Series:
        """The returns of a trial, checked against the row count and SHA-256 its newest ok row recorded
        (``LedgerCorruptError`` if the file was changed since)."""
        return rfiles.read_checked(*self._returns_row(cache_key))

    def load_returns_values(self, cache_key: str):
        """Same checks as ``load_returns``, but ``(values, index_meta, index_table)`` without pandas
        (see ``store.returns.read_checked_values``); ``None`` if the file needs the pandas path."""
        return rfiles.read_checked_values(*self._returns_row(cache_key))

    def verify(self) -> IntegrityReport:
        """Check every ok trial's returns file against its row (existence, length, SHA-256)."""
        return verify(self.con, self.root)

    def prune(self, *, orphans: bool = False, superseded: bool = False, min_age: float = DEFAULT_MIN_AGE,
              apply: bool = False, delete: bool = False) -> PruneReport:
        """Move orphan and/or superseded returns files to ``returns-pruned/<UTC timestamp>/``.

        A dry run (the default) lists what would move and changes nothing; with neither ``orphans`` nor
        ``superseded`` it considers both, but ``apply=True`` needs a category named. ``delete=True``
        (needs ``apply``) removes the files for good instead. Files younger than ``min_age`` seconds are
        skipped, a ledger with no rows is refused, and a file named by the newest ok row of any cache
        key is never touched. No ledger row is changed; one ``events`` row records what was done.
        See ``honestsweep.store.prune`` for the full list of guarantees."""
        return _prune(self, orphans=orphans, superseded=superseded, min_age=min_age, apply=apply, delete=delete)

    # -- strategy source, external trials, annotations -----------------------------
    def add_code_version(self, code_hash: str, source: str) -> None:
        """Remember the normalized source of a strategy, once per ``code_hash`` (idempotent)."""
        if self.readonly:
            return
        self._check_same_file()
        if self.con.execute("SELECT 1 FROM code_versions WHERE code_hash=?", (code_hash,)).fetchone():
            return  # already recorded (append-only table): no write transaction
        with self._txn() as con:
            con.execute("INSERT OR IGNORE INTO code_versions (code_hash, source) VALUES (?, ?)",
                        (code_hash, source))

    def code_versions(self) -> pd.DataFrame:
        """code_hash, source, first_seen of every strategy version run in this study."""
        return pd.read_sql_query("SELECT code_hash, source, first_seen FROM code_versions ORDER BY rowid", self.con)

    def add_external(self, n: int, reason: str) -> int:
        with self._txn() as con:
            cur = con.execute("INSERT INTO external_trials (n, reason) VALUES (?, ?)", (n, reason))
        return cur.lastrowid  # type: ignore[return-value]

    def external_total(self) -> int:
        return int(self.con.execute("SELECT COALESCE(SUM(n), 0) FROM external_trials").fetchone()[0])

    def external_trials(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT id, ts, n, reason FROM external_trials ORDER BY id", self.con)

    def add_annotation(self, cache_key: str, note: str, tags: list[str]) -> int:
        with self._txn() as con:
            cur = con.execute("INSERT INTO annotations (cache_key, note, tags) VALUES (?, ?, ?)",
                              (cache_key, note, json.dumps(tags)))
        return cur.lastrowid  # type: ignore[return-value]

    def annotations(self) -> pd.DataFrame:
        df = pd.read_sql_query("SELECT id, ts, cache_key, note, tags FROM annotations ORDER BY id", self.con)
        df["tags"] = df["tags"].map(json.loads)
        return df

    # -- proposals (0.5.0) -----------------------------------------------------------
    def add_proposal(self, kind: str, basis: dict, configs: list[dict], options: dict | None = None,
                     run_id: int | None = None) -> int:
        """Record that a set of configurations was proposed (and is about to run); returns the row id.

        ``configs`` is a list of ``{"cache_key", "params", "reason"}`` dicts, ``basis`` the JSON-able
        facts it was derived from (``n_trials``, ``last_trial_id``, ``code_hash``, ``data_hash``,
        centre, stage). Append-only, like ``trials``. A ledger written by 0.4.x has no ``proposals``
        table: it is created here, in this write transaction (``CREATE ... IF NOT EXISTS``, so two
        processes racing to be first are fine), and nowhere else. This adds no trial and changes no N.
        """
        if not isinstance(kind, str) or not kind.strip():
            raise UsageError("a proposal needs a non-empty kind")
        options = {} if options is None else options
        if not isinstance(basis, dict) or not isinstance(options, dict):
            raise UsageError("a proposal's basis and options must be dicts")
        if not isinstance(configs, list) or not all(isinstance(c, dict) and isinstance(c.get("cache_key"), str)
                                                    for c in configs):
            raise UsageError("a proposal's configs must be a list of dicts, each with a 'cache_key'")
        keys = [c["cache_key"] for c in configs]
        if len(set(keys)) != len(keys):
            raise UsageError("a proposal lists the same cache_key twice; deduplicate its configs first")
        if run_id is not None and (isinstance(run_id, bool) or not isinstance(run_id, int)):
            raise UsageError(f"a proposal's run_id must be an int or None, not {run_id!r}")
        args = (kind, run_id, _dumps(basis, "basis"), _dumps(configs, "configs"), _dumps(options, "options"))
        if sum(len(a) for a in args if isinstance(a, str)) > MAX_PROPOSAL_BYTES:
            raise UsageError(f"a proposal is larger than {MAX_PROPOSAL_BYTES // (1024 * 1024)} MiB; "
                             "propose fewer configurations")
        with self._txn() as con:
            for stmt in PROPOSALS_DDL:
                con.execute(stmt)
            cur = con.execute("INSERT INTO proposals (kind, run_id, basis, configs, options) "
                              "VALUES (?, ?, ?, ?, ?)", args)
        return cur.lastrowid  # type: ignore[return-value]

    def proposals(self) -> pd.DataFrame:
        """id, ts, kind, run_id, basis (dict), configs (list of dicts), options (dict), oldest first.

        An empty frame with those columns when the study has no ``proposals`` table (a 0.4.x ledger
        nobody has proposed into), including on a read-only open. Reading never creates the table.
        """
        cols = ["id", "ts", "kind", "run_id", "basis", "configs", "options"]
        if self.con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='proposals'").fetchone() is None:
            return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})
        df = pd.read_sql_query(f"SELECT {', '.join(cols)} FROM proposals ORDER BY id", self.con)
        for c in ("basis", "configs", "options"):
            df[c] = df[c].map(json.loads)
        return df

    # -- environment record (written once, when the ledger gets its first trial) ----
    def record_env(self) -> None:
        """Remember which Python / pandas / numpy / honestsweep wrote this study.

        Only a ledger with no trials yet records anything, and a key is never overwritten.
        Skipped on a read-only ledger.
        """
        if self.readonly:
            return
        self._check_same_file()
        if self.con.execute("SELECT 1 FROM trials LIMIT 1").fetchone() is not None:
            return  # a ledger with trials never records its env: no write transaction
        env = _env.current_env()
        have = {k for (k,) in self.con.execute("SELECT key FROM meta WHERE key LIKE 'env!_%' ESCAPE '!'")}
        if set(env) <= have:
            return  # every key already recorded and a key is never overwritten
        with self._txn() as con:
            if con.execute("SELECT 1 FROM trials LIMIT 1").fetchone() is not None:
                return
            con.executemany("INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
                            list(env.items()))

    def env_mismatches(self) -> list[str]:
        rec = dict(self.con.execute("SELECT key, value FROM meta WHERE key LIKE 'env!_%' ESCAPE '!'"))
        return _env.differences(rec)

    def env_diagnostic(self) -> Diagnostic | None:
        """The ``env.mismatch`` diagnostic, or None when the environment matches (or was not recorded)."""
        return dg.env_mismatch(self.env_mismatches())

    def env_warning(self) -> str | None:
        d = self.env_diagnostic()
        return None if d is None else d.message

    def forget_env(self) -> None:
        with self._txn() as con:
            con.execute("DELETE FROM meta WHERE key LIKE 'env!_%' ESCAPE '!'")

    # -- reset ---------------------------------------------------------------------
    def reset(self) -> Path:
        """Move the whole study folder aside to ``<study>.reset-<timestamp>`` and start a new, empty one.

        Nothing is deleted. The external-trial declarations, annotations and event log are carried
        over to the new ledger, which logs a ``study reset`` event. ``proposals`` is not carried: it
        refers to trials of the history that moved. Other handles or processes that have the study
        open are refused at their next write ("reset or moved while open"). Returns
        the folder the old history now lives in.
        """
        self._writable()
        self._check_same_file()  # a handle opened before another reset must not move the new study
        root = self.root.resolve()
        if not root.name:
            raise LedgerError(f"cannot reset the study at {self.root}: it has no folder name")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        aside = root.with_name(f"{root.name}.reset-{stamp}")
        n = 1
        while aside.exists():
            n += 1
            aside = root.with_name(f"{root.name}.reset-{stamp}-{n}")
        n_moved = self.count_trials()
        carry = {t: self.con.execute(q).fetchall() for t, q in (
            ("external_trials", "SELECT ts, n, reason FROM external_trials ORDER BY id"),
            ("annotations", "SELECT ts, cache_key, note, tags FROM annotations ORDER BY id"),
            ("events", "SELECT ts, message FROM events ORDER BY rowid"))}
        self.close()
        try:
            retry_permission(os.rename, root, aside)  # Windows: a handle may be closing
        except OSError as e:
            self._open()
            hint = (" (on Windows a folder cannot be moved while another handle or process has a file "
                    "in it open, or while it is the current directory: close them and retry)"
                    if isinstance(e, PermissionError) else "")
            raise LedgerError(f"cannot move {root} aside to {aside}: {e}{hint}") from e
        self.root, self.db_path = root, root / DB_NAME  # a relative root ("." ...) must not follow the move
        self._open()
        with self._txn() as con:
            con.executemany("INSERT INTO external_trials (ts, n, reason) VALUES (?, ?, ?)", carry["external_trials"])
            con.executemany("INSERT INTO annotations (ts, cache_key, note, tags) VALUES (?, ?, ?, ?)",
                            carry["annotations"])
            con.executemany("INSERT INTO events (ts, message) VALUES (?, ?)", carry["events"])
            con.execute("INSERT INTO events (message) VALUES (?)",
                        (f"study reset: {n_moved} distinct trials moved to {aside.name}",))
        return aside
