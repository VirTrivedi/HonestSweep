"""Integrity checks: lost history at open, and ``verify`` of the rows against the returns files."""
from __future__ import annotations

import contextlib
import hashlib
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import LedgerCorruptError, LedgerError, LedgerLostHistoryError
from . import manifest
from .layout import is_safe_key
from .returns import path_for


def _trial_count(con: sqlite3.Connection) -> int:
    try:
        return con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    except sqlite3.OperationalError:  # no trials table (a read-only open of a foreign file)
        return 0


def check_not_emptied(con: sqlite3.Connection, root: Path, db_path: Path) -> None:
    """A ledger with no trial rows after it recorded some means the history was lost, not that the study is new.

    A zero-byte or damaged-then-recreated ledger.sqlite, a dropped trials table, or a deleted
    -wal file after a crash all come back as a valid empty database; starting from N = 0 would
    silently un-deflate every later result. ``manifest.json`` survives those and says whether the
    study ever committed a trial (``first_write_done``). Before that, returns files without rows are
    only leftovers of a crash during the first trial: harmless. The connection is left open.
    """
    # Order matters. ``first_write_done`` is set only after the first row is committed, so "marker set"
    # implies "a row existed at some earlier instant". Read the marker FIRST and count rows only if it
    # is set: a count taken before a concurrent first write commits, then a marker read after that
    # writer marked it, would be a false "lost history" on a fresh root that several processes open.
    try:
        done = bool(manifest.read(root).get("first_write_done"))
    except LedgerError:  # no readable manifest: files without rows are the only evidence left
        if _trial_count(con):
            return
        done = bool(list((root / "returns").glob("*.parquet")))
    else:
        if not done or _trial_count(con):
            return
    files = list((root / "returns").glob("*.parquet"))
    if done:
        raise LedgerLostHistoryError(
            f"ledger {db_path} has no trials, but this study recorded some before ({len(files)} returns "
            f"file(s) in {root / 'returns'}): the trial history appears to have been lost (empty or "
            "replaced ledger.sqlite, dropped table, deleted -wal file). Restore ledger.sqlite "
            "(with its -wal file) from a backup, or delete manifest.json and returns/*.parquet to start "
            "the study from scratch.")


@dataclass
class Problem:
    kind: str        # missing_file | unreadable | wrong_length | bad_checksum | unsafe_key
    cache_key: str
    detail: str


@dataclass
class IntegrityReport:
    """What ``Ledger.verify()`` found. ``problems`` is empty for a healthy ledger; ``orphans`` are
    returns files without a row (harmless: a crash between the file and the row leaves one);
    ``superseded`` are files of older rows that a forced rerun replaced and that are still on disk."""
    checked: int = 0
    problems: list[Problem] = field(default_factory=list)
    superseded: list[str] = field(default_factory=list)
    orphans: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def __str__(self) -> str:
        if self.ok:
            return f"ok: {self.checked} returns file(s) match the ledger ({len(self.orphans)} orphan, {len(self.superseded)} superseded file(s))"
        return "\n".join(f"{p.kind}: {p.cache_key}: {p.detail}" for p in self.problems)


def verify(con: sqlite3.Connection, root: Path) -> IntegrityReport:
    """Check the newest ok row of every cache_key against its returns file: exists, parses, has the
    recorded number of rows, and (if the row recorded one) the recorded SHA-256. Files that no row
    refers to are listed as orphans (harmless: a crash between the file and its row leaves one, and so
    does a lost race). Files of older ok rows that a forced rerun replaced are listed as ``superseded``
    (history, not an error)."""
    rep = IntegrityReport()
    allrows = con.execute("SELECT trial_id, cache_key, n_obs, returns_sha256 FROM trials WHERE status='ok' "
                          "ORDER BY trial_id").fetchall()
    newest = {key: (n_obs, sha) for _tid, key, n_obs, sha in allrows}
    referenced = set()
    for _tid, key, _n, sha in allrows:
        if is_safe_key(key):
            with contextlib.suppress(LedgerCorruptError):
                referenced.add(path_for(root, key, sha).name)
    for key, (n_obs, sha) in newest.items():
        if not is_safe_key(key):
            rep.problems.append(Problem("unsafe_key", repr(key), "cannot name a returns file"))
            continue
        rep.checked += 1
        try:
            path = path_for(root, key, sha)
        except LedgerCorruptError as e:
            rep.problems.append(Problem("unreadable", key, str(e)))
            continue
        if not path.exists():
            rep.problems.append(Problem("missing_file", key, f"{path.name} does not exist"))
            continue
        digest = None
        try:
            if sha is None:
                n = pq.read_metadata(path).num_rows  # nothing to hash: the footer is enough
            else:  # one read: the same bytes feed the SHA-256 and the Parquet footer parse
                data = path.read_bytes()
                n = pq.read_metadata(pa.BufferReader(data)).num_rows
                if n_obs is None or n == n_obs:
                    digest = hashlib.sha256(data).hexdigest()
        except (OSError, ValueError, pa.ArrowException) as e:
            rep.problems.append(Problem("unreadable", key, f"{type(e).__name__}: {e}"))
            continue
        if n_obs is not None and n != n_obs:
            rep.problems.append(Problem("wrong_length", key, f"{n} rows in the file, {n_obs} in the ledger"))
        elif digest is not None and digest != sha:
            rep.problems.append(Problem("bad_checksum", key, "SHA-256 differs from the one recorded"))
    current = set()
    for key, (_n, sha) in newest.items():
        if is_safe_key(key):
            with contextlib.suppress(LedgerCorruptError):
                current.add(path_for(root, key, sha).name)
    # only files still on disk: after ``Ledger.prune`` the older rows stay but their files are gone
    rep.superseded = sorted(n.removesuffix(".parquet") for n in referenced - current
                            if (root / "returns" / n).exists())
    rep.orphans = sorted(p.name.removesuffix(".parquet") for p in (root / "returns").glob("*.parquet")
                         if p.name not in referenced)
    return rep
