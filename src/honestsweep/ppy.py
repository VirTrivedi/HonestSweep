"""Periods per year (the annualization factor): validate it, infer it from a data index, and resolve
the one a study uses. The single home for logic that used to live in study, results and cli."""
from __future__ import annotations

import contextlib
import re

import numpy as np
import pandas as pd

from .errors import LedgerCorruptError, UsageError

DEFAULT_PPY = 252

_PPY = [  # (regex on the leading letters of the pandas freq string, periods per year)
    (r"^(MIN|T)$", 252 * 24 * 60), (r"^(S)$", 252 * 24 * 3600), (r"^(H)$", 252 * 24),
    (r"^(BQ|BQE|BQS|Q|QE|QS)$", 4), (r"^(BY|BYE|BYS|BA|BAS|Y|YE|YS|A|AS)$", 1),
    (r"^(BM|BME|BMS|M|ME|MS|SM|SME|SMS)$", 12), (r"^(W)$", 52), (r"^(B|C)$", 252), (r"^(D)$", 365),
]


def check_periods_per_year(value, source: str = "periods_per_year"):
    """Validate an annualization factor: a finite real number > 0 (bool and str are rejected).
    Returns an int when the value is whole (252.0 -> 252), else the float. Raises UsageError
    (a ValueError)."""
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not ok or not np.isfinite(value) or value <= 0:
        raise UsageError(f"{source} must be a positive finite number (e.g. 252 for daily bars), "
                         f"got {value!r}")
    return int(value) if float(value).is_integer() else float(value)


def periods_per_year_from_meta(raw, default=DEFAULT_PPY):
    """Parse the `periods_per_year` ledger meta value (stored as text); `default` if absent."""
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = raw
    try:
        return check_periods_per_year(value, "periods_per_year in the ledger meta table")
    except UsageError as e:
        raise LedgerCorruptError(f"{e}; the ledger is corrupt or was edited by hand. Re-run with "
                                 "periods_per_year=... to overwrite it") from None


def infer_freq_str(idx) -> str | None:
    """pd.infer_freq as a frequency string, whether pandas returns a str or an offset.

    pandas 3.1 warns (Pandas4Warning) that infer_freq will return an offset. Opting in to the
    future behaviour silences it, and .freqstr gives back the same string as before.
    """
    try:
        pd.get_option("future.infer_freq_returns_offset")
        ctx = pd.option_context("future.infer_freq_returns_offset", True)
    except (KeyError, AttributeError, LookupError):  # older pandas, or option removed
        ctx = contextlib.nullcontext()
    with ctx:
        freq = pd.infer_freq(idx)
    if freq is None:
        return None
    return freq if isinstance(freq, str) else freq.freqstr


def infer_ppy(idx) -> int:
    """Periods per year from a data index: its inferred frequency, else its observed density;
    252 when the index is not a datetime index of more than two bars."""
    if isinstance(idx, pd.DatetimeIndex) and len(idx) > 2:
        try:
            freq = infer_freq_str(idx)
        except (ValueError, TypeError):
            freq = None
        if freq:
            m = re.match(r"^\d*([A-Za-z]+)", freq)
            base = m.group(1).upper() if m else ""
            mm = re.match(r"^(\d*)", freq)
            mult = int(mm.group(1) or 1) if mm else 1
            for pat, ppy in _PPY:
                if re.match(pat, base):
                    return max(1, round(ppy / mult))
        days = (idx[-1] - idx[0]).days or 1
        return max(1, round((len(idx) - 1) / days * 365.25))
    return DEFAULT_PPY


def infer_ppy_from_data(data) -> int:
    """``infer_ppy`` of ``data.index`` (252 when ``data`` has no index, or is None)."""
    return infer_ppy(data.index if hasattr(data, "index") else None)


def resolve_ppy(ledger, data):
    """The annualization factor for a study: the value recorded in the ledger meta, else inferred
    from the data index (252 when there is no data). The one resolver for the API and the CLI.
    ``ledger`` is anything with ``get_meta``."""
    ppy = periods_per_year_from_meta(ledger.get_meta("periods_per_year"), None)
    if ppy is None:
        ppy = infer_ppy_from_data(data)
    return ppy


def sweep_ppy(explicit, data):
    """The factor a new sweep records: the validated explicit value, else inferred from the data.
    It is written to the ledger meta at the start of every run, overwriting the previous one."""
    return check_periods_per_year(explicit) if explicit is not None else infer_ppy_from_data(data)
