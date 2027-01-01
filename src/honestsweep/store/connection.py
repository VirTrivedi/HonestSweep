"""SQLite access: opening with a bounded wait, the write transaction, the read-only open.

Every write goes through ``write_txn``: ``BEGIN IMMEDIATE`` takes the database's write lock up
front, so the checks made inside the block and the insert that follows cannot interleave with
another process's. Waiting for a lock is bounded: SQLite's busy timeout (30 s) per attempt and
``OPEN_DEADLINE`` for the whole of opening a ledger; then ``LedgerBusyError`` names the file.
"""
from __future__ import annotations

import random
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from ..errors import LedgerBusyError

BUSY_TIMEOUT = 30.0   # seconds one statement waits for another process's lock
OPEN_DEADLINE = 60.0  # seconds, in all, before opening a ledger gives up
_clock = time.monotonic  # a seam for tests


def _is_busy(e: sqlite3.OperationalError) -> bool:
    return "locked" in str(e) or "busy" in str(e)


def busy_error(path: Path, e: BaseException) -> LedgerBusyError:
    return LedgerBusyError(
        f"ledger {path} stayed locked ({e}): another process is holding its write lock. "
        "Wait for it to finish, or stop it if it is stuck, and try again")


def open_rw(path: Path, setup: Callable[[sqlite3.Connection], None],
            deadline: float = OPEN_DEADLINE) -> sqlite3.Connection:
    """Connect and run ``setup(con)``, retrying while the database is locked, within ``deadline``.

    Several processes may create the same new study at once, and first-time setup can raise
    "database is locked" despite the busy timeout, so a lock is retried (with a jittered sleep)
    until the deadline passes.
    """
    start = _clock()
    attempt = 0
    while True:
        left = deadline - (_clock() - start)
        if left <= 0:
            raise LedgerBusyError(f"ledger {path} stayed locked for {deadline:g} s while opening it: "
                                  "another process is holding its write lock")
        con = sqlite3.connect(path, timeout=min(BUSY_TIMEOUT, left))
        try:
            setup(con)
            return con
        except sqlite3.OperationalError as e:
            con.close()
            if not _is_busy(e):
                raise
            err = e
        except BaseException:
            con.close()
            raise
        attempt += 1
        if deadline - (_clock() - start) <= 0:
            raise busy_error(path, err) from err
        time.sleep(min(0.05 * attempt, 1.0) * (0.5 + random.random()))


def open_immutable(path: Path) -> sqlite3.Connection:
    """Open a ledger on read-only storage. SQLite cannot open a WAL database with mode=ro unless it
    can create the -shm file, so use immutable=1 (safe only when nothing can still be in the WAL)."""
    return sqlite3.connect(f"file:{quote(path.resolve().as_posix())}?immutable=1", uri=True)


@contextmanager
def write_txn(con: sqlite3.Connection, path: Path) -> Iterator[sqlite3.Connection]:
    """``BEGIN IMMEDIATE`` ... commit (or roll back on any error). A lock that outlasts the busy
    timeout becomes ``LedgerBusyError``."""
    try:
        con.execute("BEGIN IMMEDIATE")
    except sqlite3.OperationalError as e:
        if _is_busy(e):
            raise busy_error(path, e) from e
        raise
    try:
        yield con
    except BaseException:
        con.rollback()
        raise
    else:
        con.commit()
