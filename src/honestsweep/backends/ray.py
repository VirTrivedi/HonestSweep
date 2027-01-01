"""Optional Ray backend. Same contract as run_local: yields (idx, returns, error, duration)."""
from __future__ import annotations

from collections.abc import Callable, Iterator

import pandas as pd

from ..errors import BackendUnavailableError
from .local import evaluate
from .njobs import resolve_n_jobs

_MISSING = "the 'ray' backend requires Ray: pip install honestsweep[ray]"


def _import_ray():
    try:
        import ray
    except ImportError as e:
        raise BackendUnavailableError(_MISSING) from e
    return ray


def _task(fn: Callable, data, idx: int, params: dict):
    r, err, dur = evaluate(fn, data, params)
    return idx, r, err, dur


def run_ray(fn: Callable, data, tasks: list[tuple[int, dict]], address: str | None = None,
            n_jobs: int = -1) -> Iterator[tuple[int, pd.Series | None, str | None, float]]:
    """Yield (task_index, returns, error, duration) as trials finish.

    `address` connects to an existing cluster; if Ray is already initialised in this process
    it is reused and left running. A positive n_jobs caps the number of in-flight trials;
    None and -1 mean no cap.
    """
    ray = _import_ray()
    if not tasks:
        return
    started_here = False
    if not ray.is_initialized():
        ray.init(address=address, ignore_reinit_error=True, log_to_driver=False)
        started_here = True
    try:
        data_ref = ray.put(data)  # once; workers share it via the object store
        remote = ray.remote(num_cpus=1)(_task)
        # None and -1 mean "no cap": the driver cannot know the cluster's size
        cap = len(tasks) if n_jobs in (None, -1) else resolve_n_jobs(n_jobs)
        pending: dict = {}
        queue = iter(tasks)

        def submit_more() -> None:
            while len(pending) < cap:
                nxt = next(queue, None)
                if nxt is None:
                    return
                idx, params = nxt
                pending[remote.remote(fn, data_ref, idx, params)] = idx

        submit_more()
        try:
            while pending:
                ready, _ = ray.wait(list(pending), num_returns=1)
                for ref in ready:
                    idx = pending.pop(ref)
                    try:
                        yield ray.get(ref)
                    except Exception as e:  # noqa: BLE001 - worker death etc.: isolate per trial
                        yield idx, None, f"{type(e).__name__}: {e}", 0.0
                submit_more()
        finally:
            for ref in pending:
                try:
                    ray.cancel(ref)
                except Exception:  # noqa: BLE001, S110
                    pass
    finally:
        if started_here:
            ray.shutdown()
