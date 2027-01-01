"""Integrity checks: lost history at open, and ``verify`` of the rows against the returns files."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import LedgerLostHistoryError
from .layout import is_safe_key
from .returns import path_for, sha256_of

FIRST_WRITE_GRACE = 3.0  # seconds a fresh returns file may exist before its first ledger row


def _newest_age(files) -> float:
    """Seconds since the most recently modified file changed (inf if none can be stat'ed)."""
    ages = []
    for f in files:
        try:
            ages.append(time.time() - f.stat().st_mtime)
        except OSError:
            pass
    return min(ages) if ages else float("inf")


def _trial_count(con: sqlite3.Connection) -> int:
    try:
        return con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    except sqlite3.OperationalError:  # no trials table (a read-only open of a foreign file)
        return 0


def check_not_emptied(con: sqlite3.Connection, root: Path, db_path: Path, readonly: bool) -> None:
    """Returns files with no trial rows at all mean the history was lost, not that the study is new.

    A zero-byte or damaged-then-recreated ledger.sqlite, a dropped trials table, or a deleted
    -wal file after a crash all come back as a valid empty database; starting from N = 0 would
    silently un-deflate every later result. The connection is left open; the caller closes it.
    """
    if _trial_count(con):
        return
    orphans = list((root / "returns").glob("*.parquet"))
    if orphans and not readonly:
        # Another process may be recording the study's very first trial: the Parquet is written
        # before the row. Give a returns file written moments ago time to get its row.
        deadline = time.monotonic() + FIRST_WRITE_GRACE
        while time.monotonic() < deadline and _newest_age(orphans) < FIRST_WRITE_GRACE:
            time.sleep(0.05)
            if _trial_count(con):
                return
            orphans = list((root / "returns").glob("*.parquet"))
    if orphans:
        raise LedgerLostHistoryError(
            f"ledger {db_path} has no trials, but {len(orphans)} returns file(s) exist in "
            f"{root / 'returns'}: the trial history appears to have been lost (empty or "
            "replaced ledger.sqlite, dropped table, deleted -wal file). Restore ledger.sqlite "
            "(with its -wal file) from a backup, or delete returns/*.parquet to start the "
            "study from scratch.")


@dataclass
class Problem:
    kind: str        # missing_file | unreadable | wrong_length | bad_checksum | unsafe_key
    cache_key: str
    detail: str


@dataclass
class IntegrityReport:
    """What ``Ledger.verify()`` found. ``problems`` is empty for a healthy ledger; ``orphans`` are
    returns files without a row (harmless: a crash between the file and the row leaves one)."""
    checked: int = 0
    problems: list[Problem] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        if self.ok:
            return f"ok: {self.checked} returns file(s) match the ledger ({len(self.orphans)} orphan file(s))"
        return "\n".join(f"{p.kind}: {p.cache_key}: {p.detail}" for p in self.problems)


def verify(con: sqlite3.Connection, root: Path) -> IntegrityReport:
    """Check the newest ok row of every cache_key against its returns file: exists, parses, has the
    recorded number of rows, and (if the row recorded one) the recorded SHA-256."""
    rep = IntegrityReport()
    rows = con.execute(
        "SELECT cache_key, n_obs, returns_sha256 FROM trials WHERE status='ok' AND trial_id IN "
        "(SELECT MAX(trial_id) FROM trials WHERE status='ok' GROUP BY cache_key) ORDER BY trial_id"
    ).fetchall()
    known = set()
    for key, n_obs, sha in rows:
        known.add(key)
        if not is_safe_key(key):
            rep.problems.append(Problem("unsafe_key", repr(key), "cannot name a returns file"))
            continue
        rep.checked += 1
        path = path_for(root, key)
        if not path.exists():
            rep.problems.append(Problem("missing_file", key, f"{path.name} does not exist"))
            continue
        try:
            n = pq.read_metadata(path).num_rows
        except (OSError, ValueError, pa.ArrowException) as e:
            rep.problems.append(Problem("unreadable", key, f"{type(e).__name__}: {e}"))
            continue
        if n_obs is not None and n != n_obs:
            rep.problems.append(Problem("wrong_length", key, f"{n} rows in the file, {n_obs} in the ledger"))
        elif sha is not None and sha256_of(path) != sha:
            rep.problems.append(Problem("bad_checksum", key, "SHA-256 differs from the one recorded"))
    rep.orphans = sorted(p.stem for p in (root / "returns").glob("*.parquet") if p.stem not in known)
    return rep
