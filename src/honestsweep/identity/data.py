"""Data identity (scheme algorithm d1): canonical bytes, independent of the pandas/numpy version.

Each column (and the index) becomes a type tag plus little-endian bytes, fed to sha256:

- ints -> int64 (uint64 stays its own tag), floats -> float64 with one NaN payload and -0.0 = 0.0
- datetimes / timedeltas -> int64 nanoseconds since the epoch (UTC for tz-aware columns), so
  ``datetime64[ns]`` (pandas 2) and ``datetime64[us]`` (pandas 3) of the same instants agree
- strings and other objects -> length-prefixed UTF-8, null marked apart, so an ``object`` column
  (pandas 2) and a ``str`` column (pandas 3) of the same text agree
- categoricals -> the categories then the integer codes

Column names, the columns' own name, index names, an index's frequency, whether a categorical is
ordered, and the column order are part of the hash. Anything else raises
:class:`~honestsweep.errors.IdentityError` rather than falling back to ``repr``.
"""
from __future__ import annotations

import datetime as _dt
import decimal
import hashlib
import json
import math
import struct
from typing import NoReturn

import numpy as np
import pandas as pd

from ..errors import IdentityError
from .scheme import DATA_ID_HEX, PREFIX, tag

_NAN = np.float64("nan").tobytes()
_NONE_ID = PREFIX + "none"


def _fail(what: str, why: str) -> NoReturn:
    raise IdentityError(
        f"cannot hash {what}: {why}. Convert it to numbers, strings, datetimes or categories "
        "(a repr of an object is not stable, so it is never used).")


def _name(c):
    """A JSON-able, type-preserving form of a column or index label."""
    if c is None or isinstance(c, (bool, str)):
        return c
    if isinstance(c, (int, np.integer)):
        return int(c)
    if isinstance(c, (float, np.floating)):
        return {"f": repr(float(c))}
    if isinstance(c, tuple):
        return [_name(x) for x in c]
    if isinstance(c, (pd.Timestamp, _dt.datetime, _dt.date)):
        return {"t": pd.Timestamp(c).isoformat()}
    return {"s": str(c)}


def _u32(n: int) -> bytes:
    return struct.pack("<I", n)


def _element(x) -> bytes:
    """One cell of an object/string column."""
    if x is None or x is pd.NA or x is pd.NaT or (isinstance(x, float) and math.isnan(x)):
        return b"n"
    if isinstance(x, str):
        b = x.encode("utf-8")
        return b"s" + _u32(len(b)) + b
    if isinstance(x, (bool, np.bool_)):
        return b"b1" if x else b"b0"
    if isinstance(x, (int, np.integer)):
        s = str(int(x)).encode()
        return b"i" + _u32(len(s)) + s
    if isinstance(x, (float, np.floating)):
        return b"f" + _float_bytes(np.array([x], dtype="<f8"))
    if isinstance(x, bytes):
        return b"y" + _u32(len(x)) + x
    if isinstance(x, pd.Period):
        s = f"{x.freqstr}|{x}".encode()
        return b"p" + _u32(len(s)) + s
    if isinstance(x, decimal.Decimal):
        s = str(x).encode()
        return b"D" + _u32(len(s)) + s
    if isinstance(x, _dt.date) and not isinstance(x, _dt.datetime):
        return b"d" + x.isoformat().encode()
    if isinstance(x, (pd.Timestamp, _dt.datetime, np.datetime64)):
        t = pd.Timestamp(x)
        return b"t" + struct.pack("<q", int((t.tz_convert("UTC") if t.tzinfo else t).value))
    return _fail(f"a cell of type {type(x).__module__}.{type(x).__qualname__}",
                 "object columns may hold str, bytes, numbers, bools, datetimes and nulls only")


def _float_bytes(a: np.ndarray) -> bytes:
    a = np.asarray(a, dtype="<f8")
    a = np.where(np.isnan(a), np.float64("nan"), a + 0.0)  # +0.0 turns -0.0 into 0.0
    return a.astype("<f8", copy=False).tobytes()


_CHUNK = 1 << 22  # 4M float64 = 32 MB per slice: no full-size temporary copies


def _update_floats(h, a: np.ndarray) -> None:
    a = np.asarray(a, dtype="<f8").reshape(-1)
    for i in range(0, len(a), _CHUNK):
        h.update(_float_bytes(a[i:i + _CHUNK]))


def _ns(values, what: str) -> tuple[str, np.ndarray]:
    """(unit tag, int64 array): nanoseconds since epoch, or microseconds when some value is
    outside the nanosecond range (years before 1677 / after 2262). The unit is chosen from the
    values only, so every pandas version agrees."""
    arr = values
    if not hasattr(arr, "as_unit"):
        if hasattr(arr, "asi8"):  # pandas < 2: datetimes are always nanoseconds
            return "", np.asarray(arr.asi8, dtype="<i8")
        a = np.asarray(arr)  # a plain numpy datetime64/timedelta64 array
        kind = a.dtype.kind
        try:
            return "", a.astype(f"{kind}8[ns]").view("<i8")
        except (TypeError, ValueError, OverflowError) as e:
            _fail(what, f"cannot convert to nanoseconds ({e})")
    for unit, tg in (("ns", ""), ("us", "-us")):
        try:
            return tg, np.asarray(arr.as_unit(unit).asi8, dtype="<i8")
        except (OverflowError, ValueError):  # OutOfBoundsDatetime is a ValueError
            continue
    return _fail(what, "timestamps outside the microsecond range")


def _update_array(h, a: np.ndarray) -> None:
    h.update(np.ascontiguousarray(a).view(np.uint8))


def _encode(h, values, what: str) -> None:
    """Feed one column/index (pandas Series/Index or array-like) to the hash."""
    dtype = getattr(values, "dtype", None)
    if dtype is None:
        values = np.asarray(values)
        dtype = values.dtype
    n = len(values)
    header = lambda t, extra="": h.update(f"|{t}{extra}:{n}|".encode())

    if isinstance(dtype, pd.CategoricalDtype):
        header("cat", "-ordered" if dtype.ordered else "")
        cats = list(values.categories) if hasattr(values, "categories") else list(values.cat.categories)
        h.update(b"".join(_element(c) for c in cats))
        codes = np.asarray(values.codes if hasattr(values, "codes") else values.cat.codes, dtype="<i8")
        h.update(b"|codes|")
        _update_array(h, codes)
        return
    if isinstance(dtype, pd.DatetimeTZDtype):
        arr = values.array if hasattr(values, "array") else values
        unit, a = _ns(arr, what)
        header("ts" + unit, f"@{dtype.tz}")
        _update_array(h, a)
        return
    kind = getattr(dtype, "kind", "O")
    if kind == "M" or kind == "m":
        arr = values.array if hasattr(values, "array") and not isinstance(values, np.ndarray) else values
        unit, a = _ns(arr, what)
        header(("ts" if kind == "M" else "td") + unit)
        _update_array(h, a)
        return
    if kind == "b" and not pd.api.types.is_extension_array_dtype(dtype):
        header("bool")
        _update_array(h, np.asarray(values, dtype=np.uint8))
        return
    if kind in "iuf" and not pd.api.types.is_extension_array_dtype(dtype):
        if kind == "f":
            header("f8")
            _update_floats(h, np.asarray(values))
        elif kind == "u" and dtype.itemsize == 8:
            header("u8")
            _update_array(h, np.asarray(values, dtype="<u8"))
        else:
            header("i8")
            _update_array(h, np.asarray(values, dtype="<i8"))
        return
    if pd.api.types.is_extension_array_dtype(dtype) and kind in "iufb":  # Int64, Float64, boolean
        mask = np.asarray(pd.isna(values), dtype=np.uint8)
        header("m" + ("f8" if kind == "f" else "bool" if kind == "b" else "i8"))
        _update_array(h, mask)
        filled = pd.Series(values).fillna(False if kind == "b" else 0) if mask.any() else pd.Series(values)
        if kind == "f":
            _update_floats(h, filled.to_numpy(dtype="float64"))
        else:
            _update_array(h, filled.to_numpy(dtype="<i8"))
        return
    if kind in "OUSTV" or pd.api.types.is_string_dtype(dtype) or str(dtype) in ("str", "string"):
        header("obj")
        arr = values.tolist() if hasattr(values, "tolist") else list(values)
        h.update(b"".join(_element(x) for x in arr))
        return
    _fail(what, f"dtype {dtype} is not supported")


def _update_frame(h, df: pd.DataFrame) -> None:
    h.update(b"frame")
    h.update(json.dumps({"columns": [_name(c) for c in df.columns],
                         "columns_names": [_name(n) for n in df.columns.names],
                         "index_names": [_name(n) for n in df.index.names]},
                        sort_keys=True, separators=(",", ":")).encode())
    _update_index(h, df.index)
    for i in range(df.shape[1]):
        _encode(h, df.iloc[:, i], f"column {df.columns[i]!r}")


def _freq_text(idx) -> str:
    """The frequency of a DatetimeIndex/TimedeltaIndex as text that does not depend on the pandas
    version (alias strings changed: "M" became "ME"): offset class, multiple and simple options."""
    freq = getattr(idx, "freq", None) if isinstance(idx, (pd.DatetimeIndex, pd.TimedeltaIndex)) else None
    if freq is None:
        return "none"
    opts = {k: v for k, v in sorted(getattr(freq, "kwds", {}).items())
            if v is None or isinstance(v, (bool, int, float, str))}
    return f"{type(freq).__name__}:{freq.n}:{json.dumps(opts)}"


def _update_index(h, idx) -> None:
    h.update(b"|index|")
    h.update(f"freq={_freq_text(idx)}|".encode())
    if isinstance(idx, pd.MultiIndex):
        for lvl in range(idx.nlevels):
            _encode(h, idx.get_level_values(lvl), f"index level {lvl}")
    else:
        _encode(h, idx, "the index")


def _update(h, data, path: str) -> None:
    if isinstance(data, pd.DataFrame):
        _update_frame(h, data)
    elif isinstance(data, pd.Series):
        h.update(b"series")
        h.update(json.dumps({"name": _name(data.name), "index_names": [_name(n) for n in data.index.names]},
                            sort_keys=True, separators=(",", ":")).encode())
        _update_index(h, data.index)
        _encode(h, data, "the series")
    elif isinstance(data, np.ndarray):
        h.update(b"ndarray")
        h.update(json.dumps({"shape": list(data.shape)}).encode())
        if data.dtype.kind in "OUSV":
            flat = data.reshape(-1).tolist()
            h.update(b"".join(_element(x) for x in flat))
        else:
            _encode(h, data.reshape(-1), path)
    elif data is None or isinstance(data, (str, bool, int, float, bytes, np.generic)):
        h.update(b"scalar" + _element(data.item() if isinstance(data, np.generic) else data))
    elif isinstance(data, dict):
        h.update(b"dict")
        for k in sorted(data, key=str):
            if not isinstance(k, str):
                _fail(path, "dict keys must be strings")
            h.update(_element(k))
            _update(h, data[k], f"{path}[{k!r}]")
    elif isinstance(data, (list, tuple)):
        h.update(b"seq" + _u32(len(data)))
        for i, x in enumerate(data):
            _update(h, x, f"{path}[{i}]")
    else:
        _fail(path, f"a {type(data).__module__}.{type(data).__qualname__} is not a supported data type "
                    "(use a DataFrame, Series, numpy array, or a dict/list of those)")


def data_id(data) -> str:
    """``v1-`` + 128-bit content hash of a DataFrame/Series/ndarray (or a dict/list of them).

    ``None`` gives ``"v1-none"``. Independent of the pandas/numpy version and of the datetime unit.
    """
    if data is None:
        return _NONE_ID
    h = hashlib.sha256(b"honestsweep-data-d1")
    _update(h, data, "data")
    return tag(h.hexdigest(), DATA_ID_HEX)
