"""``manifest.json``: what a study folder is, readable without honestsweep.

It records the format name and version, the hash scheme ids the identity strings use, the
honestsweep version that created the folder and when. It is written atomically inside the
transaction that creates the database and rewritten (atomically) exactly once more, to set
``first_write_done`` after the study's first trial row is committed.
"""
from __future__ import annotations

import contextlib
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ..errors import LedgerCorruptError, LedgerVersionError
from ..identity.scheme import HASH_SCHEME
from .layout import MANIFEST_NAME, retry_permission

FORMAT = "honestsweep-ledger"
SCHEMA_VERSION = 1  # also the database's PRAGMA user_version


def _library_version() -> str:
    from .. import __version__  # lazy: the package root imports this package
    return __version__


def _dump(final: Path, body: dict) -> None:
    """Write the manifest atomically: temp file, fsync, rename (never half-written)."""
    tmp = final.with_name(f".{MANIFEST_NAME}.{os.getpid()}-{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(body, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        retry_permission(os.replace, tmp, final)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def write(root: Path) -> None:
    """Create ``manifest.json`` unless it exists."""
    final = Path(root) / MANIFEST_NAME
    if final.exists():
        return
    _dump(final, {"format": FORMAT, "schema_version": SCHEMA_VERSION, "hash_schemes": [HASH_SCHEME],
                  "created_by": f"honestsweep {_library_version()}",
                  "created_at": datetime.now(UTC).isoformat(), "first_write_done": False})


def mark_first_write(root: Path) -> None:
    """``first_write_done`` is the manifest's only mutable field: every other field is written once at
    creation and never changes, so two processes doing this read-modify-write at the same time both
    write the same bytes and the last rename wins harmlessly. Keep it that way: a second mutable
    field would need a lock.

    Record, once, that the study has a committed trial row. From then on a ledger with no rows is
    lost history; before it, returns files without rows are harmless leftovers of a crash during
    the first trial."""
    body = read(root)
    if not body.get("first_write_done"):
        _dump(Path(root) / MANIFEST_NAME, {**body, "first_write_done": True})


def read(root: Path) -> dict:
    """The parsed manifest. Raises ``LedgerCorruptError`` if it is missing or unreadable and
    ``LedgerVersionError`` if it was written by a newer honestsweep."""
    path = Path(root) / MANIFEST_NAME
    try:
        body = json.loads(retry_permission(path.read_text, "utf-8"))
    except FileNotFoundError:
        raise LedgerCorruptError(
            f"{path} is missing: this folder has a ledger.sqlite but not the manifest that "
            "comes with it, so it is not a complete honestsweep ledger. Restore manifest.json "
            "from a backup, or copy the whole study folder again.") from None
    except (OSError, ValueError) as e:
        raise LedgerCorruptError(f"{path} cannot be read ({e}); restore it from a backup") from None
    if not isinstance(body, dict) or body.get("format") != FORMAT:
        raise LedgerCorruptError(f"{path} is not an honestsweep ledger manifest "
                                 f"(expected format {FORMAT!r})")
    version = body.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise LedgerCorruptError(f"{path} has no integer schema_version")
    if version > SCHEMA_VERSION:
        raise LedgerVersionError(
            f"{path} is ledger format {version}, written by {body.get('created_by', 'a newer honestsweep')}; "
            f"this honestsweep reads format {SCHEMA_VERSION}. Upgrade honestsweep to open it.")
    return body
