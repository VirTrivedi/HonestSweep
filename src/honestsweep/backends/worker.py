"""The per-trial function every backend shares."""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable

import numpy as np
import pandas as pd


def evaluate(fn: Callable, data, params: dict):
    """Run one trial. Returns (returns_or_None, error_or_None, duration)."""
    t0 = time.perf_counter()
    try:
        out = fn(data, **params)
        if not isinstance(out, pd.Series):
            out = pd.Series(np.asarray(out, dtype=float))
        out = out.astype(float)
        if len(out) == 0:
            raise ValueError("strategy returned an empty series")
        if out.isna().any():
            raise ValueError(f"strategy returned {int(out.isna().sum())} NaN values")
        if not np.isfinite(out.values).all():
            raise ValueError("strategy returned inf values")
        return out, None, time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - per-trial isolation is the point
        tb = traceback.format_exc(limit=3)
        return None, f"{type(e).__name__}: {e}\n{tb[-500:]}", time.perf_counter() - t0
