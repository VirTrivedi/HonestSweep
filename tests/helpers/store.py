"""The one place tests touch the ledger's storage directly (raw SQL, ``study.ledger`` internals).

When the storage layer changes, this is the file to update. Every connection opened here is
closed again, so the helpers do not leak.
"""
import contextlib
import sqlite3
from pathlib import Path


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


_SWEEPLAB_ERA_TRIALS = (
    "CREATE TABLE trials (trial_id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT, "
    "params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT, status TEXT, "
    "error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL, skew REAL, "
    "kurtosis REAL, started_at TEXT, finished_at TEXT, duration REAL, "
    "sweeplab_version TEXT, python_version TEXT, hostname TEXT)")


def make_sweeplab_era_ledger(root, *inserts: str) -> None:
    """A ledger folder as written under the project's working name: no run_id/grid_pos/optuna_trial columns."""
    Path(root, "returns").mkdir(parents=True, exist_ok=True)
    sql(root, _SWEEPLAB_ERA_TRIALS, *inserts)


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
