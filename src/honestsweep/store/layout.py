"""Names and paths of a study folder: ``manifest.json``, ``ledger.sqlite``, ``returns/<key>.parquet``."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

DB_NAME = "ledger.sqlite"
MANIFEST_NAME = "manifest.json"
RETURNS_DIR = "returns"
PRUNED_DIR = "returns-pruned"

_SAFE_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")


def is_safe_key(key: object) -> bool:
    """True for a short ``[A-Za-z0-9_-]`` token, the only kind of cache_key that may name a file."""
    return isinstance(key, str) and _SAFE_KEY.fullmatch(key) is not None


def home() -> Path:
    """The folder that holds the studies: ``$HONESTSWEEP_HOME``, else ``.honestsweep``."""
    return Path(os.environ.get("HONESTSWEEP_HOME", ".honestsweep"))


_RESET_FOLDER = re.compile(r".+\.reset-\d{8}T\d{6}Z(-\d+)?")


def is_reset_folder(name: str) -> bool:
    """True for ``<study>.reset-<timestamp>``, the name ``Study.reset`` gives the history it moves aside."""
    return _RESET_FOLDER.fullmatch(name) is not None


_IS_WINDOWS = os.name == "nt"


def retry_permission(fn, *args):
    """Call ``fn(*args)``; on Windows retry a ``PermissionError`` (the file is briefly open in another
    process) up to 20 times with a growing sleep, then raise it. Elsewhere a ``PermissionError`` is final."""
    for attempt in range(20):
        try:
            return fn(*args)
        except PermissionError:
            if not _IS_WINDOWS or attempt == 19:
                raise
            time.sleep(0.01 * (attempt + 1))
