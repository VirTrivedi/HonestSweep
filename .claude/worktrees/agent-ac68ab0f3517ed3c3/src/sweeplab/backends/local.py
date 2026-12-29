"""Local process-pool backend. Workers compute; the parent is the only ledger writer."""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed

import cloudpickle
import numpy as np
import pandas as pd

_STATE: dict = {}


def _init(fn_bytes: bytes, data_bytes: bytes) -> None:
    _STATE["fn"] = cloudpickle.loads(fn_bytes)
    _STATE["data"] = cloudpickle.loads(data_bytes)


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


def _work(idx: int, params: dict):
    r, err, dur = evaluate(_STATE["fn"], _STATE["data"], params)
    return idx, r, err, dur


def run_local(fn: Callable, data, tasks: list[tuple[int, dict]], n_jobs: int = -1
              ) -> Iterator[tuple[int, pd.Series | None, str | None, float]]:
    """Yield (task_index, returns, error, duration) as trials finish."""
    import os
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    if n_jobs <= 1 or len(tasks) <= 1:
        for idx, params in tasks:
            r, err, dur = evaluate(fn, data, params)
            yield idx, r, err, dur
        return
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(tasks)), initializer=_init,
                             initargs=(cloudpickle.dumps(fn), cloudpickle.dumps(data))) as ex:
        futs = [ex.submit(_work, idx, p) for idx, p in tasks]
        try:
            for f in as_completed(futs):
                yield f.result()
        finally:
            for f in futs:
                f.cancel()
