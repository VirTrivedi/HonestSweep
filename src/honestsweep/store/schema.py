"""The SQLite schema of ledger format 1 (``PRAGMA user_version = 1``).

One DDL, applied once when a study folder is created. There is no migration code: a database
with another ``user_version`` is refused with a clear error (see ``Ledger._open``). The append-only
rule is enforced by triggers: ``trials``, ``external_trials`` and ``annotations`` refuse UPDATE
and DELETE. The one sanctioned way to discard history is ``Study.reset``, which moves the whole
folder aside instead of deleting rows.
"""
from __future__ import annotations

from .manifest import SCHEMA_VERSION

TABLES = ("trials", "events", "meta", "external_trials", "annotations", "code_versions")

FAILURE_KINDS = ("strategy", "timeout", "infra", "undefined_vol")

DDL = (
    """CREATE TABLE trials (
  trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
  study TEXT, params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('ok', 'failed')), error TEXT, n_obs INTEGER,
  sharpe REAL, mean REAL, std REAL, skew REAL, kurtosis REAL, started_at TEXT, finished_at TEXT,
  duration REAL, honestsweep_version TEXT, python_version TEXT, hostname TEXT,
  run_id INTEGER, grid_pos INTEGER, optuna_trial INTEGER,
  writer_id TEXT NOT NULL, seq INTEGER NOT NULL,
  failure_kind TEXT CHECK (failure_kind IN ('strategy', 'timeout', 'infra', 'undefined_vol')),
  returns_sha256 TEXT,
  UNIQUE (writer_id, seq)
)""",
    "CREATE INDEX ix_cache ON trials(cache_key)",
    ("CREATE TRIGGER trials_no_update BEFORE UPDATE ON trials "
    "BEGIN SELECT RAISE(ABORT, 'trials is append-only'); END"),
    ("CREATE TRIGGER trials_no_delete BEFORE DELETE ON trials "
    "BEGIN SELECT RAISE(ABORT, 'trials is append-only'); END"),
    "CREATE TABLE events (ts TEXT DEFAULT CURRENT_TIMESTAMP, message TEXT)",
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)",
    """CREATE TABLE external_trials (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP,
  n INTEGER NOT NULL CHECK (n > 0),
  reason TEXT NOT NULL CHECK (length(trim(reason)) > 0)
)""",
    """CREATE TABLE annotations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP,
  cache_key TEXT NOT NULL,
  note TEXT NOT NULL,
  tags TEXT NOT NULL DEFAULT '[]'
)""",
    "CREATE INDEX ix_annotations_key ON annotations(cache_key)",
    ("CREATE TRIGGER external_trials_no_update BEFORE UPDATE ON external_trials "
    "BEGIN SELECT RAISE(ABORT, 'external_trials is append-only'); END"),
    ("CREATE TRIGGER external_trials_no_delete BEFORE DELETE ON external_trials "
    "BEGIN SELECT RAISE(ABORT, 'external_trials is append-only'); END"),
    ("CREATE TRIGGER annotations_no_update BEFORE UPDATE ON annotations "
    "BEGIN SELECT RAISE(ABORT, 'annotations is append-only'); END"),
    ("CREATE TRIGGER annotations_no_delete BEFORE DELETE ON annotations "
    "BEGIN SELECT RAISE(ABORT, 'annotations is append-only'); END"),
    # the normalized source of each distinct strategy (code_hash), written once
    """CREATE TABLE code_versions (
  code_hash TEXT PRIMARY KEY,
  source TEXT NOT NULL,
  first_seen TEXT DEFAULT CURRENT_TIMESTAMP
)""",
)

# the trials columns a caller supplies (trial_id is assigned; writer_id and seq by the store)
ROW_COLUMNS = ("study", "params", "code_hash", "data_hash", "cache_key", "status", "error", "n_obs",
               "sharpe", "mean", "std", "skew", "kurtosis", "started_at", "finished_at", "duration",
               "honestsweep_version", "python_version", "hostname", "run_id", "grid_pos",
               "optuna_trial", "failure_kind")
INSERT_COLUMNS = (*ROW_COLUMNS, "writer_id", "seq", "returns_sha256")

__all__ = ["DDL", "FAILURE_KINDS", "INSERT_COLUMNS", "ROW_COLUMNS", "SCHEMA_VERSION", "TABLES"]
