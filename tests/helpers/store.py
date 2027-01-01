"""The one place tests touch the ledger's storage directly (raw SQL, ``study.ledger`` internals).

When the storage layer changes, this is the file to update. Every connection opened here is
closed again, so the helpers do not leak.
"""
import contextlib
import sqlite3
import uuid
from pathlib import Path

from honestsweep.store.schema import ROW_COLUMNS


def db_path(where) -> Path:
    """``where`` is a study folder, a ``ledger.sqlite`` path, or a Study or a Ledger."""
    where = getattr(where, "ledger", where)
    if hasattr(where, "db_path"):
        return Path(where.db_path)
    p = Path(where)
    return p if p.suffix == ".sqlite" else p / "ledger.sqlite"


@contextlib.contextmanager
def connect(where, timeout=5.0):
    """A short-lived raw connection to a ledger file, committed and closed on exit."""
    con = sqlite3.connect(db_path(where), timeout=timeout)
    try:
        with con:
            yield con
    finally:
        con.close()


def sql(where, *stmts, params=(), timeout=5.0):
    """Run statements against a ledger file (first one gets ``params``); return the last result's rows."""
    rows = []
    with connect(where, timeout) as con:
        for i, stmt in enumerate(stmts):
            rows = con.execute(stmt, params if i == 0 else ()).fetchall()
    return rows


def script(where, text):
    """Run a multi-statement SQL script against a ledger file."""
    with connect(where) as con:
        con.executescript(text)


def one(where, stmt, params=()):
    """First column of the first row of a query."""
    return sql(where, stmt, params=params)[0][0]


def dicts(where, query="SELECT * FROM trials ORDER BY trial_id", timeout=30):
    """Rows of a query as dicts."""
    with connect(where, timeout) as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(query)]


def trial_count(where) -> int:
    return one(where, "SELECT COUNT(*) FROM trials")


def columns(where, table="trials") -> list[str]:
    return [r[1] for r in sql(where, f"PRAGMA table_info({table})")]


def live(study, stmt, params=()) -> list:
    """Query through a study's (or Ledger's) own open connection."""
    return getattr(study, "ledger", study).con.execute(stmt, params).fetchall()


def live_exec(study, stmt, params=()) -> None:
    """Execute and commit through the study's own open connection."""
    con = getattr(study, "ledger", study).con
    with con:
        con.execute(stmt, params)


def live_con(study):
    """The study's raw connection, for tests that must wrap or fault-inject it."""
    return study.ledger.con


COLUMNS = list(ROW_COLUMNS)  # the trial columns a caller supplies (the store adds writer_id, seq, returns_sha256)


def insert_row(where, row: dict, timeout=5.0) -> None:
    """Raw INSERT of one trial row (as a foreign or merged ledger might hold it): ``row`` keys are
    trial columns; ``writer_id`` and ``seq`` are filled in if absent."""
    row = {"writer_id": "test-" + uuid.uuid4().hex, "seq": 1, **row}
    cols = ",".join(row)
    sql(where, f"INSERT INTO trials ({cols}) VALUES ({','.join('?' * len(row))})",
        params=list(row.values()), timeout=timeout)


# -- thin pass-throughs so tests never name ``study.ledger`` themselves ---------------------------
def _led(study):
    return getattr(study, "ledger", study)


def close(study) -> None:
    _led(study).close()


def meta(study, key, default=None):
    return _led(study).get_meta(key, default)


def returns(study, cache_key):
    return _led(study).load_returns(cache_key)


def add_row(study, row, *a, **kw):
    return _led(study).add(row, *a, **kw)


def external_total(study) -> int:
    return _led(study).external_total()


def env_warning(study):
    return _led(study).env_warning()


def record_env(study) -> None:
    _led(study).record_env()


def forget_env(study) -> None:
    _led(study).forget_env()


def set_readonly(study, value: bool) -> None:
    _led(study).readonly = value


def set_con(study, con) -> None:
    """Swap the store's raw connection for a wrapper (fault injection); swap the real one back after."""
    _led(study)._con = con


def unguarded(where, stmt, params=()) -> None:
    """Run a statement with the append-only triggers on ``trials`` dropped first (a hand-edited or
    merged ledger). The ledger is not usable as a normal one afterwards."""
    sql(where, "DROP TRIGGER IF EXISTS trials_no_update", "DROP TRIGGER IF EXISTS trials_no_delete")
    sql(where, stmt, params=params)


def returns_file(where, cache_key) -> Path:
    """The returns file of a trial's newest ok row (its name carries the SHA-256 the row stores)."""
    from honestsweep.store.returns import path_for
    rows = sql(where, "SELECT returns_sha256 FROM trials WHERE cache_key=? AND status='ok' "
                      "ORDER BY trial_id DESC LIMIT 1", params=(cache_key,))
    return path_for(Path(getattr(getattr(where, "ledger", where), "root", None) or
                         db_path(where).parent), cache_key, rows[0][0] if rows else None)
