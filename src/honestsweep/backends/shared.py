"""Opt-in shared memory for pool workers (``Study.run(share_data=True)``).

The parent pickles the study data with pickle protocol 5 and keeps the large array buffers *out of
band*: they are copied once into one ``multiprocessing.shared_memory`` segment, and each worker
rebuilds the frame around read-only views of that segment (no per-worker copy of the values).
Everything that is not a plain numeric NumPy block (index, column labels) travels in the small
pickle skeleton.

Invariants (each is tested):

1. Only the creating (parent) process owns the segment: it is the only process that registers it with
   the resource tracker and the only one that unlinks it. Workers attach *without* registering
   (``track=False`` on Python 3.13+, a scoped patch of ``resource_tracker.register`` before), so the
   Python <= 3.12 tracker bug (bpo-38119: attached processes unregistering or warning about a segment
   they do not own) cannot fire.
2. ``SharedData.close()`` is idempotent and runs in a ``finally`` of every backend generator, and from a
   ``weakref.finalize`` (so also at interpreter exit). On POSIX the resource tracker unlinks a segment
   left behind by a parent that is killed. On Windows the segment disappears when the last handle closes.
3. The parent never unlinks before the pool is shut down: ``close()`` is called after the executor /
   workers are gone.
4. Before anything is shared, the frame rebuilt from the segment is checked to have the same
   ``data_id`` (and dtypes) as the original; if not, the run falls back to the pickle path.
5. Workers never write to the segment: the views are read-only.
"""
from __future__ import annotations

import gc
import pickle
import sys
import weakref
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any

import numpy as np
import pandas as pd

from ..identity.data import data_id

_ALIGN = 64
_SHAREABLE_KINDS = "biufcmM"

READ_ONLY_HINT = ("the study data is shared read-only (share_data=True): copy it before changing it in "
                  "place, e.g. `data = data.copy()`")


class Unshareable(Exception):
    """The data cannot be shared; the message says why (it becomes the diagnostic text)."""


@dataclass(frozen=True)
class ShareSpec:
    """What a worker needs to rebuild the data: picklable and small."""

    name: str
    skeleton: bytes
    layout: tuple[tuple[int, int], ...]  # (offset, length) of each out-of-band buffer


def check_shareable(data: Any) -> None:
    """Raise ``Unshareable`` unless ``data`` is a DataFrame or Series of plain numeric NumPy dtypes."""
    if isinstance(data, pd.DataFrame):
        dtypes = list(data.dtypes)
    elif isinstance(data, pd.Series):
        dtypes = [data.dtype]
    else:
        raise Unshareable(f"data is a {type(data).__name__}, not a DataFrame or Series")
    for dt in dtypes:
        if not isinstance(dt, np.dtype) or dt.kind not in _SHAREABLE_KINDS:
            raise Unshareable(f"data has a column of dtype {dt} (only plain numeric, bool, datetime64 and "
                              "timedelta64 NumPy dtypes can be shared)")


class _Attached(shared_memory.SharedMemory):
    """A segment a worker attached to. ``close`` tolerates live views: the data built on them is used
    until the process exits, and the stdlib ``__del__`` would otherwise print a BufferError then."""

    def close(self) -> None:
        try:
            super().close()
        except BufferError:
            pass


def _attach(name: str) -> shared_memory.SharedMemory:
    """Attach to a segment made by the parent without registering it with the resource tracker."""
    if sys.version_info >= (3, 13):
        return _Attached(name=name, track=False)
    if sys.platform == "win32":  # no resource tracker on Windows
        return _Attached(name=name)
    from multiprocessing import resource_tracker
    orig = resource_tracker.register
    resource_tracker.register = lambda *a, **k: None  # type: ignore[assignment]
    try:
        return _Attached(name=name)
    finally:
        resource_tracker.register = orig  # type: ignore[assignment]


def rebuild(spec: ShareSpec, shm: shared_memory.SharedMemory):
    """The data as a worker sees it: built around read-only views into ``shm``."""
    assert shm.buf is not None
    root = memoryview(shm.buf)
    views = [root[o:o + n].toreadonly() for o, n in spec.layout]
    return pickle.loads(spec.skeleton, buffers=views)


def attach(spec: ShareSpec):
    """Worker side: ``(data, shm)``. Keep ``shm`` alive as long as ``data`` is used."""
    shm = _attach(spec.name)
    return rebuild(spec, shm), shm


def _release(shm: shared_memory.SharedMemory) -> None:
    for attempt in range(2):
        try:
            shm.close()
            break
        except BufferError:  # a view is still alive: drop cycles once, then give up closing
            if attempt:
                break
            gc.collect()
    try:
        shm.unlink()  # a no-op on Windows (freed with the last handle)
    except FileNotFoundError:
        pass


def _dtypes(data) -> list:
    return list(data.dtypes) if isinstance(data, pd.DataFrame) else [data.dtype]


class SharedData:
    """The parent's handle on the segment. ``close()`` releases it (idempotent)."""

    def __init__(self, data: Any) -> None:
        check_shareable(data)
        buffers: list = []
        skeleton = pickle.dumps(data, protocol=5, buffer_callback=buffers.append)
        raws = [b.raw() for b in buffers]
        if not raws:
            raise Unshareable("the data has no array buffer to share")
        layout, off = [], 0
        for r in raws:
            layout.append((off, r.nbytes))
            off += -(-r.nbytes // _ALIGN) * _ALIGN
        shm = shared_memory.SharedMemory(create=True, size=max(off, 1))
        self._finalizer = weakref.finalize(self, _release, shm)
        try:
            buf = shm.buf
            assert buf is not None
            for (o, n), r in zip(layout, raws):
                buf[o:o + n] = r.cast("B") if r.format != "B" or r.ndim != 1 else r
            self.spec = ShareSpec(shm.name, skeleton, tuple(layout))
            self.nbytes = off
            self._verify(data, shm)
        except BaseException:
            self.close()
            raise

    def _verify(self, data, shm) -> None:
        """The rebuilt data must have the same ``data_id`` and dtypes as the original."""
        rebuilt = rebuild(self.spec, shm)
        try:
            same = data_id(rebuilt) == data_id(data) and _dtypes(rebuilt) == _dtypes(data)
        finally:
            del rebuilt  # drop the views so the segment can be closed
        if not same:
            raise Unshareable("the data rebuilt from shared memory does not match the original")

    def close(self) -> None:
        self._finalizer()

