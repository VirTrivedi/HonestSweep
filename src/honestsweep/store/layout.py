"""Names and paths of a study folder: ``manifest.json``, ``ledger.sqlite``, ``returns/<key>.parquet``."""
from __future__ import annotations

import os
import re
from pathlib import Path

DB_NAME = "ledger.sqlite"
MANIFEST_NAME = "manifest.json"
RETURNS_DIR = "returns"

_SAFE_KEY = re.compile(r"[A-Za-z0-9_-]{1,128}")


def is_safe_key(key: object) -> bool:
    """True for a short ``[A-Za-z0-9_-]`` token, the only kind of cache_key that may name a file."""
    return isinstance(key, str) and _SAFE_KEY.fullmatch(key) is not None


def home() -> Path:
    """The folder that holds the studies: ``$HONESTSWEEP_HOME``, else ``.honestsweep``."""
    return Path(os.environ.get("HONESTSWEEP_HOME", ".honestsweep"))
