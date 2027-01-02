"""The Parquet returns files: atomic write, cheap validation, checksummed read.

One file per ok trial row, ``returns/<cache_key>.<sha256[:16]>.parquet``, one float64 column
``returns``. A file is published atomically (temp file in the same folder, fsync, ``os.replace``) before
its row is inserted, and is never overwritten with different bytes. The SHA-256 of the bytes is stored on
the trial row; reads check it.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import uuid
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..errors import LedgerCorruptError
from .layout import is_safe_key, retry_permission

_IS_WINDOWS = os.name == "nt"


def path_for(root: Path, cache_key: str, sha256: str | None = None) -> Path:
    """Where a trial's returns live: ``<root>/returns/<cache_key>.<sha256[:16]>.parquet``.

    The file name carries the content hash, so a file is never overwritten with different bytes:
    a forced rerun or a lost race writes a new file and the trial row says which one is its own.
    A row without a hash (one merged in from elsewhere) uses ``<cache_key>.parquet``. A cache_key comes
    from a SQLite row, which may belong to a shared or merged ledger; it may never escape the
    returns folder.
    """
    if not is_safe_key(cache_key):
        raise LedgerCorruptError(f"invalid cache_key {cache_key!r}: expected a short [A-Za-z0-9_-] token")
    if sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise LedgerCorruptError(f"invalid returns_sha256 {sha256!r} for {cache_key}")
    name = f"{cache_key}.parquet" if sha256 is None else f"{cache_key}.{sha256[:16]}.parquet"
    return Path(root) / "returns" / name


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fsync_dir(folder: Path) -> None:
    """Make a rename durable (POSIX). A failure only risks losing the file on power loss; the row
    is inserted afterwards and a missing file is a cache miss that a rerun heals."""
    if _IS_WINDOWS:
        return
    with contextlib.suppress(OSError):
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def encode(returns: pd.Series) -> bytes:
    """The Parquet bytes of a trial's returns: one float64 column ``returns`` plus the pandas index.

    The same Arrow table and pandas metadata as ``returns.rename("returns").to_frame().to_parquet(path)``
    (so any Parquet reader, and ``pd.read_parquet``, sees the same values and index as in a 0.3.0 file),
    Snappy-compressed, but with dictionary encoding off: the values are almost all distinct, so the
    dictionary costs time and bytes for nothing (files are about 13% smaller). Encoded into memory so the
    file is written with one ``write`` and the SHA-256 is taken from the bytes that are written.
    The output is deterministic: the same series gives the same bytes (and so the same file name).
    """
    frame = returns.rename("returns").to_frame()
    if frame.attrs:  # pandas stores DataFrame.attrs in the file metadata: let pandas do it
        buf = io.BytesIO()
        frame.to_parquet(buf, compression="snappy", use_dictionary=False)
        return buf.getvalue()
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pandas(frame), sink, compression="snappy", use_dictionary=False)
    return sink.getvalue().to_pybytes()


def _write_file(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` and flush it to disk (before a rename publishes it)."""
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def write_atomic(root: Path, cache_key: str, returns: pd.Series) -> str:
    """Write the returns file atomically under its content-addressed name; return the SHA-256.

    The temp name ends in ``.tmp``, so the ``*.parquet`` globs ignore it; it is removed on any error.
    """
    folder = Path(root) / "returns"
    path_for(root, cache_key)  # validates the key
    tmp = folder / f".{cache_key}.{os.getpid()}-{uuid.uuid4().hex}.tmp"
    try:
        data = encode(returns)
        _write_file(tmp, data)
        digest = hashlib.sha256(data).hexdigest()  # of the bytes just written
        final = path_for(root, cache_key, digest)
        retry_permission(os.replace, tmp, final)  # Windows: the target may be briefly open elsewhere
        _fsync_dir(folder)
        return digest
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def footer_ok(path: Path, n_obs: set) -> bool:
    """The file exists, parses, has a ``returns`` column and as many rows as the ledger says.
    Only the Parquet footer is read, so this is cheap."""
    try:
        md = pq.read_metadata(path)
        return "returns" in md.schema.names and md.num_rows in n_obs
    except (OSError, ValueError, pa.ArrowException):
        return False


def read_checked(path: Path, n_obs: int | None, sha256: str | None) -> pd.Series:
    """The returns, after checking the bytes against the recorded checksum and row count.

    A ``None`` for either means the row recorded none (nothing to check)."""
    raw = path.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise _bad(path, "does not match the checksum recorded in the ledger (it was modified or "
                   "truncated after it was written)")
    try:
        s = pd.read_parquet(io.BytesIO(raw))["returns"]
    except (KeyError, ValueError, pa.ArrowException) as e:
        raise _bad(path, f"cannot be read as returns ({type(e).__name__}: {e})") from None
    if n_obs is not None and len(s) != n_obs:
        raise _bad(path, f"has {len(s)} rows but the ledger recorded {n_obs}")
    return s


def read_checked_values(path: Path, n_obs: int | None, sha256: str | None):
    """Like ``read_checked`` (same checksum, row-count and unreadable-file errors) but returns
    ``(values, index_meta, index_table)``: the float64 ``returns`` as a numpy array (nulls as NaN),
    the pandas ``index_columns`` description (it holds a RangeIndex's start/stop/step) and the other
    stored columns as a ``pyarrow.Table`` (the index), skipping pandas. Returns ``None`` when the
    ``returns`` column is not float64, so the caller can take the pandas path."""
    raw = path.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise _bad(path, "does not match the checksum recorded in the ledger (it was modified or "
                   "truncated after it was written)")
    try:
        table = pq.read_table(io.BytesIO(raw))
    except (ValueError, pa.ArrowException) as e:
        raise _bad(path, f"cannot be read as returns ({type(e).__name__}: {e})") from None
    if "returns" not in table.schema.names:  # the text pd.read_parquet(...)["returns"] gives
        raise _bad(path, "cannot be read as returns (KeyError: 'returns')")
    col = table.column("returns")
    if n_obs is not None and len(col) != n_obs:
        raise _bad(path, f"has {len(col)} rows but the ledger recorded {n_obs}")
    if col.type != pa.float64():
        return None
    meta = (table.schema.metadata or {}).get(b"pandas")
    try:
        index_meta = json.dumps(json.loads(meta).get("index_columns")) if meta else None
    except ValueError:
        return None
    rest = table.select([n for n in table.schema.names if n != "returns"])
    return col.to_numpy(), index_meta, rest


def _bad(path: Path, what: str) -> LedgerCorruptError:
    return LedgerCorruptError(f"returns file {path} {what}. Re-run the trial with force=True, or "
                              "restore the file from a backup")
