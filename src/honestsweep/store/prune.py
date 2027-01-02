"""``Ledger.prune``: move (or delete) orphan and superseded returns files. Design: docs/design/0.5.0.md 7.4.

Invariants (each has a test in ``tests/test_prune.py``):

* A file named by the newest ok row of any cache key is never a candidate. The protected set is
  computed from the ledger *inside the write transaction* that also performs the moves, so no other
  process can insert a row between the decision and the move.
* A file named by any other row (a failed row with a hash, say) is never a candidate either.
* Only ``returns/*.parquet`` regular files are candidates; symlinks, temp files and folders are
  ignored. Nothing outside ``returns/`` is ever touched.
* A file younger than ``min_age`` (mtime, re-checked right before each move) is skipped: a writer
  publishes the file first and its row second, and every write of a file (even identical bytes)
  replaces it and so refreshes its mtime.
* A ledger with no rows is refused: its returns files may be the only evidence left.
* No row is ever changed. A crash mid-apply leaves some candidates moved and the rest in place, and
  the ledger is exactly as it was: rerunning finishes the job.
"""
from __future__ import annotations

import contextlib
import os
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import LedgerCorruptError, LedgerError, LedgerLostHistoryError, UsageError
from .layout import PRUNED_DIR, RETURNS_DIR, is_safe_key, retry_permission
from .returns import path_for

if TYPE_CHECKING:
    from .sqlite_parquet import SqliteParquetStore

DEFAULT_MIN_AGE = 3600.0  # seconds


@dataclass
class PruneItem:
    name: str    # file name inside returns/, e.g. "ab12.0123456789abcdef.parquet"
    kind: str    # "orphan" | "superseded"
    bytes: int


@dataclass
class PruneReport:
    """What ``Ledger.prune`` found (dry run) or did (``apply=True``).

    ``items`` are the planned files. After an apply, ``done`` is the subset actually moved or deleted
    and ``failed`` holds ``(name, error)`` for files that could not be (the rest were still processed).
    ``skipped_young`` names eligible files that were too recent to touch."""
    applied: bool = False
    deleted: bool = False
    min_age: float = DEFAULT_MIN_AGE
    items: list[PruneItem] = field(default_factory=list)
    done: list[PruneItem] = field(default_factory=list)
    skipped_young: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    destination: Path | None = None

    @property
    def orphans(self) -> list[PruneItem]:
        return [i for i in self.items if i.kind == "orphan"]

    @property
    def superseded(self) -> list[PruneItem]:
        return [i for i in self.items if i.kind == "superseded"]

    @property
    def bytes(self) -> int:
        return sum(i.bytes for i in (self.done if self.applied else self.items))

    @property
    def ok(self) -> bool:
        return not self.failed

    def to_dict(self) -> dict:
        def names(items):
            return [{"name": i.name, "bytes": i.bytes} for i in items]
        return {"applied": self.applied, "deleted": self.deleted, "min_age_seconds": self.min_age,
                "orphans": names(self.orphans), "superseded": names(self.superseded),
                "done": names(self.done), "skipped_young": self.skipped_young,
                "failed": [{"name": n, "error": e} for n, e in self.failed],
                "bytes": self.bytes,
                "destination": None if self.destination is None else self.destination.name}


def _name_for(root: Path, key: object, sha: object) -> str | None:
    """The returns file name a row refers to, or None if it cannot name one (an unsafe cache_key)."""
    if not is_safe_key(key):
        return None
    return path_for(root, key, sha).name  # type: ignore[arg-type]  # raises LedgerCorruptError on a bad sha


def _plan(con: sqlite3.Connection, root: Path, want_orphans: bool, want_superseded: bool) -> dict[str, str]:
    """``{file name: kind}`` of every candidate, before the age check."""
    rows = con.execute("SELECT trial_id, cache_key, status, returns_sha256 FROM trials ORDER BY trial_id").fetchall()
    newest: dict[str, str | None] = {}
    older_ok: set[str] = set()
    held: set[str] = set()   # named by a row that is not an ok row
    for _tid, key, status, sha in rows:
        try:
            name = _name_for(root, key, sha)
        except LedgerCorruptError as e:
            if status == "ok":
                raise LedgerCorruptError(f"{e}; run `honestsweep verify` and repair the ledger before pruning") from None
            continue
        if name is None:
            continue
        if status != "ok":
            if sha is not None:
                held.add(name)
            continue
        if key in newest and newest[key] is not None:
            older_ok.add(newest[key])  # type: ignore[arg-type]
        newest[key] = name
    protected = {n for n in newest.values() if n is not None}
    named = protected | older_ok | held
    plan: dict[str, str] = {}
    folder = root / RETURNS_DIR
    try:
        entries = sorted(os.scandir(folder), key=lambda e: e.name)
    except FileNotFoundError:
        entries = []
    for ent in entries:
        n = ent.name
        if not n.endswith(".parquet") or n in protected or n in held:
            continue
        if ent.is_symlink() or not ent.is_file(follow_symlinks=False):
            continue
        if n in older_ok:
            if want_superseded:
                plan[n] = "superseded"
        elif n not in named and want_orphans:
            plan[n] = "orphan"
    return plan


def _dest(root: Path) -> Path:
    base = root / PRUNED_DIR
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    n = 1
    while True:
        d = base / (stamp if n == 1 else f"{stamp}-{n}")
        try:
            d.mkdir(parents=True, exist_ok=False)
            return d
        except FileExistsError:
            n += 1


def prune(store: SqliteParquetStore, *, orphans: bool = False, superseded: bool = False,
          min_age: float = DEFAULT_MIN_AGE, apply: bool = False, delete: bool = False) -> PruneReport:
    store._writable()
    store._check_same_file()
    if delete and not apply:
        raise UsageError("delete=True needs apply=True (a dry run deletes nothing)")
    if not (isinstance(min_age, (int, float)) and not isinstance(min_age, bool) and min_age >= 0):
        raise UsageError(f"min_age must be a number of seconds >= 0, got {min_age!r}")
    if not (orphans or superseded):
        if apply:
            raise UsageError("say what to prune: pass orphans=True and/or superseded=True "
                             "(--orphans / --superseded); nothing is applied by default")
        orphans = superseded = True
    root = store.root

    def decide(con: sqlite3.Connection) -> PruneReport:
        rep = PruneReport(applied=apply, deleted=delete, min_age=float(min_age))
        n_rows = con.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        files = list((root / RETURNS_DIR).glob("*.parquet"))
        if n_rows == 0:
            if files:
                raise LedgerLostHistoryError(
                    f"ledger {store.db_path} has no trials, but {len(files)} returns file(s) exist in "
                    f"{root / RETURNS_DIR}: the trial history appears to have been lost, and those files "
                    "are the only evidence left. Nothing was pruned. Restore ledger.sqlite (with its -wal "
                    "file) from a backup first.")
            raise LedgerError(f"ledger {store.db_path} has no trials: nothing to prune")
        plan = _plan(con, root, orphans, superseded)
        now = time.time()
        for name, kind in plan.items():
            try:
                st = os.lstat(root / RETURNS_DIR / name)
            except OSError:
                continue  # vanished
            if now - st.st_mtime < min_age:
                rep.skipped_young.append(name)
            else:
                rep.items.append(PruneItem(name, kind, st.st_size))
        return rep

    rep = decide(store.con)  # a plain read: enough for a dry run, and to learn that an apply has nothing to do
    if not (apply and rep.items):
        return rep
    # Applying holds the write lock from the decision to the last move, so no row can be inserted
    # in between. The plan is made again under the lock: the one above may be stale.
    try:
        with store._txn() as con:
            rep = decide(con)
            _apply(rep, root, delete)
    finally:
        if rep.done:
            with contextlib.suppress(Exception):
                verb = "deleted" if delete else "moved"
                where = "" if delete or rep.destination is None else f" to {PRUNED_DIR}/{rep.destination.name}"
                no = sum(i.kind == "orphan" for i in rep.done)
                store.log_event(f"prune: {verb} {no} orphan and {len(rep.done) - no} superseded file(s){where}")
    return rep


def _apply(rep: PruneReport, root: Path, delete: bool) -> None:
    dest: Path | None = None
    for item in rep.items:
        src = root / RETURNS_DIR / item.name
        try:
            st = os.lstat(src)
            # re-check right before the move: a writer may have replaced the file since the plan
            if time.time() - st.st_mtime < rep.min_age:
                rep.skipped_young.append(item.name)
                continue
            if delete:
                retry_permission(os.unlink, src)
            else:
                if dest is None:
                    dest = rep.destination = _dest(root)
                retry_permission(os.rename, src, dest / item.name)  # same volume; never overwrites a live file
        except FileNotFoundError:
            continue
        except OSError as e:  # Windows: open in another process; or a permissions problem
            rep.failed.append((item.name, f"{type(e).__name__}: {e}"))
            continue
        rep.done.append(item)
