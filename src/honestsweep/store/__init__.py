"""Storage layer: the ``Store`` protocol and its SQLite + Parquet implementation.

Modules: ``layout`` (names, paths), ``manifest`` (``manifest.json``), ``schema`` (DDL, format
version), ``connection`` (bounded-wait open, write transaction), ``returns`` (Parquet files),
``integrity`` (lost history, ``verify``), ``prune`` (``Ledger.prune``), ``fs`` (network-filesystem detection), ``env`` (recorded
environment), ``sqlite_parquet`` (the store), ``protocol`` (the ``Store`` protocol).
"""
from .integrity import IntegrityReport, Problem
from .layout import DB_NAME, MANIFEST_NAME, home, is_reset_folder, is_safe_key
from .manifest import FORMAT, SCHEMA_VERSION
from .protocol import Store
from .prune import PruneItem, PruneReport
from .sqlite_parquet import SqliteParquetStore

Ledger = SqliteParquetStore

__all__ = ["DB_NAME", "FORMAT", "MANIFEST_NAME", "SCHEMA_VERSION", "IntegrityReport", "Ledger", "Problem", "PruneItem", "PruneReport",
           "SqliteParquetStore", "Store", "home", "is_reset_folder", "is_safe_key"]
