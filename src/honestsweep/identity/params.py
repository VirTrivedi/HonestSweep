"""Canonical params (scheme algorithm p1): one function used by cache keys and grid de-duplication.

Every param value is turned into a JSON-able form with a fixed, process-independent meaning, or
refused with ``UnstableParamError`` that names the param path and type. There is no ``repr``
fallback: a repr is not a contract (it embeds memory addresses and differs per OS and version).

Accepted: None, bool, int, float, str, bytes; numpy scalars and arrays; list/tuple (both encode as a
JSON array, so ``(1, 2)`` and ``[1, 2]`` are the same trial); dict with str keys; set/frozenset
(sorted); pathlib paths; Enum members; date/datetime/Timestamp; Decimal; dataclass instances.
``1`` and ``1.0`` are different trials; so are ``1`` and ``True``.

Special values are tagged objects with a ``$`` key (``{"$f": "nan"}``, ``{"$set": [...]}``). A user
dict with a ``$`` key is wrapped as ``{"$dict": {...}}`` so it can never collide with a tag. A
project-defined enum or dataclass is named by its qualified name without its module (so running a
script as ``__main__`` or importing it gives the same key); library types keep their module.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import decimal
import enum
import json
import math
import pathlib
from collections.abc import Mapping
from typing import NoReturn

import numpy as np

from ..errors import UnstableParamError
from ._library import stable_type_name

_MAX_DEPTH = 32


def _fail(path: str, v, why: str = "") -> NoReturn:
    t = f"{type(v).__module__}.{type(v).__qualname__}"
    raise UnstableParamError(
        f"param {path} has a value of type {t}{why}, which has no stable canonical form. "
        "Pass plain data instead (numbers, strings, bools, None, lists/tuples, dicts with string "
        "keys, sets, paths, enum members, dates, Decimal or a dataclass of those), e.g. a model "
        "name rather than a model object. A repr is not used because it can differ between "
        "processes, so the cache would never hit and each run would add phantom trials.")


def _float(v: float):
    if math.isnan(v):
        return {"$f": "nan"}
    if math.isinf(v):
        return {"$f": "inf" if v > 0 else "-inf"}
    return 0.0 if v == 0 else float(v)  # -0.0 == 0.0


def _canon(v, path: str, depth: int, leaf=None):
    if depth > _MAX_DEPTH:
        _fail(path, v, " (nested too deeply or cyclic)")
    if leaf is not None:  # a caller-supplied form for some leaf values (captured arrays and frames)
        out = leaf(v)
        if out is not None:
            return out
    if v is None or isinstance(v, str):
        return None if v is None else str(v)
    if isinstance(v, enum.Enum):  # before int/str: IntEnum and StrEnum are also ints/strs
        return {"$enum": f"{stable_type_name(type(v))}.{v.name}"}
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return _float(float(v))
    if isinstance(v, np.generic):
        kind = v.dtype.kind
        if kind in "US":
            return v.item() if kind == "U" else {"$bytes": v.item().hex()}
        _fail(path, v)
    if isinstance(v, np.ndarray):
        if v.dtype.kind in "biufUS":
            return _canon(v.tolist(), path, depth + 1, leaf)
        _fail(path, v, f" with dtype {v.dtype}")
    if isinstance(v, (bytes, bytearray)):
        return {"$bytes": bytes(v).hex()}
    if isinstance(v, (list, tuple)):
        return [_canon(x, f"{path}[{i}]", depth + 1, leaf) for i, x in enumerate(v)]
    if isinstance(v, Mapping):
        out = {}
        for k, x in v.items():
            if not isinstance(k, str):
                _fail(f"{path}[{k!r}]", k, " used as a dict key (keys must be str)")
            out[k] = _canon(x, f"{path}[{k!r}]", depth + 1, leaf)
        # "$"-keys are reserved for the tagged encodings below: a user dict that has one is wrapped,
        # so {"$f": "nan"} can never be mistaken for a NaN (nor {"$set": ...} for a set, ...)
        return {"$dict": out} if any(k.startswith("$") for k in out) else out
    if isinstance(v, (set, frozenset)):
        items = [_canon(x, f"{path}{{...}}", depth + 1, leaf) for x in v]
        return {"$set": sorted(items, key=_dumps)}
    if isinstance(v, pathlib.PurePath):
        return {"$path": v.as_posix()}
    if isinstance(v, _dt.datetime):  # also pandas.Timestamp
        if v.tzinfo is not None:
            return {"$datetime": v.astimezone(_dt.UTC).replace(tzinfo=None).isoformat() + "Z"}
        return {"$datetime": v.isoformat()}
    if isinstance(v, _dt.date):
        return {"$date": v.isoformat()}
    if isinstance(v, decimal.Decimal):
        return {"$decimal": str(v)}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        dc = type(v)
        return {"$dataclass": stable_type_name(dc),
                "fields": {f.name: _canon(getattr(v, f.name), f"{path}.{f.name}", depth + 1, leaf)
                           for f in dataclasses.fields(v)}}
    _fail(path, v)


def _dumps(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_value(v, path: str = "value", leaf=None) -> str:
    """Canonical JSON text of one value (scheme p1). Raises UnstableParamError.

    ``leaf`` (used for captured values, never for params) may return a JSON-able form for a value
    inside a container, or None to leave it to the rules above."""
    return _dumps(_canon(v, path, 0, leaf))


def canonical_params(params: Mapping) -> str:
    """Canonical JSON text of a params dict: sorted keys, no spaces, tagged special values.

    This is the text stored in the ledger's ``params`` column and hashed into the cache key.
    Raises :class:`~honestsweep.errors.UnstableParamError` (naming the param path and type) for a
    value that has no stable form.
    """
    if not isinstance(params, Mapping):
        raise UnstableParamError(f"params must be a dict, got {type(params).__name__}")
    out = {}
    for k, v in params.items():
        if not isinstance(k, str):
            _fail(f"{k!r}", k, " used as a param name (names must be str)")
        out[k] = _canon(v, f"{k!r}", 0)
    return _dumps(out)
