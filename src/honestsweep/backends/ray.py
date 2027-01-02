"""Optional Ray backend (``pip install honestsweep[ray]``). Ray itself is imported only when a sweep runs."""
from __future__ import annotations

from collections.abc import Callable, Iterator

from ..errors import BackendUnavailableError
from .base import Capabilities, Task, TrialOutcome, outcome_from_result
from .njobs import resolve_n_jobs
from .worker import evaluate

_WINDOW_PER_CPU = 4       # same rule as the local pool window (backends.pool): 4 per worker, at least 8
_MIN_WINDOW = 8
_REREAD_EVERY = 200       # completions between reads of the cluster size (an autoscaling cluster widens)

_MISSING = "the 'ray' backend requires Ray: pip install honestsweep[ray]"


def _import_ray():
    try:
        import ray
    except ImportError as e:
        raise BackendUnavailableError(_MISSING) from e
    return ray


def cluster_window(ray) -> int:
    """In-flight window for n_jobs None/-1: ``max(8, 4 x cluster CPUs)``; 8 if the size is unknown."""
    try:
        cpus = int(ray.cluster_resources().get("CPU") or 0)
    except Exception:  # noqa: BLE001 - no resource view (disconnected, old Ray): keep the minimum
        cpus = 0
    return max(_MIN_WINDOW, _WINDOW_PER_CPU * cpus)


def _task(fn: Callable, data, idx: int, params: dict) -> TrialOutcome:
    r, err, dur = evaluate(fn, data, params)
    return outcome_from_result(idx, r, err, dur)


def run_ray(fn: Callable, data, tasks: list[Task], address: str | None = None,
            n_jobs: int | str | None = -1) -> Iterator[TrialOutcome]:
    """Yield a ``TrialOutcome`` as each trial finishes. A worker lost mid-trial is ``infra``.

    `address` connects to an existing cluster; if Ray is already initialised in this process
    it is reused and left running. A positive n_jobs is a hard cap on the trials in flight. None and
    -1 mean a window sized to the cluster, ``max(8, 4 x CPUs)``, re-read every 200 completions so an
    autoscaling cluster widens it. Scheduling only: the set of trials run is the same.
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
        fn_ref = ray.put(fn)  # once too: a closure over big globals is not re-serialized per task
        remote = ray.remote(num_cpus=1)(_task)
        fixed_cap = None if n_jobs in (None, -1) else resolve_n_jobs(n_jobs)
        cap = fixed_cap if fixed_cap is not None else cluster_window(ray)
        completed = 0
        pending: dict = {}
        queue = iter(tasks)

        def submit_more() -> None:
            while len(pending) < cap:
                nxt = next(queue, None)
                if nxt is None:
                    return
                idx, params = nxt
                pending[remote.remote(fn_ref, data_ref, idx, params)] = idx

        submit_more()
        try:
            while pending:
                ready, _ = ray.wait(list(pending), num_returns=1)
                for ref in ready:
                    idx = pending.pop(ref)
                    completed += 1
                    if fixed_cap is None and completed % _REREAD_EVERY == 0:
                        cap = cluster_window(ray)
                    try:
                        yield ray.get(ref)
                    except Exception as e:  # noqa: BLE001 - worker death etc.: isolate per trial
                        yield TrialOutcome(idx, None, f"{type(e).__name__}: {e}", 0.0, "infra")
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


class RayBackend:
    """A positive ``n_jobs`` caps the trials in flight; ``None``/-1 use a cluster-sized window
    (``max(8, 4 x CPUs)``). No per-trial timeout."""

    name = "ray"
    capabilities = Capabilities(supports_timeout=False)

    def __init__(self, address: str | None = None):
        self.address = address

    def run(self, fn: Callable, data, tasks: list[Task], *, n_jobs: int | str | None = -1,
            timeout: float | None = None) -> Iterator[TrialOutcome]:
        return run_ray(fn, data, tasks, address=self.address, n_jobs=n_jobs)
