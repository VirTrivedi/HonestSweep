"""Optional Ray backend (``pip install honestsweep[ray]``). Ray itself is imported only when a sweep runs."""
from __future__ import annotations

from collections.abc import Callable, Iterator

from ..errors import BackendUnavailableError
from .base import Capabilities, Task, TrialOutcome, outcome_from_result
from .njobs import resolve_n_jobs
from .worker import evaluate

_MISSING = "the 'ray' backend requires Ray: pip install honestsweep[ray]"


def _import_ray():
    try:
        import ray
    except ImportError as e:
        raise BackendUnavailableError(_MISSING) from e
    return ray


def _task(fn: Callable, data, idx: int, params: dict) -> TrialOutcome:
    r, err, dur = evaluate(fn, data, params)
    return outcome_from_result(idx, r, err, dur)


def run_ray(fn: Callable, data, tasks: list[Task], address: str | None = None,
            n_jobs: int | None = -1) -> Iterator[TrialOutcome]:
    """Yield a ``TrialOutcome`` as each trial finishes. A worker lost mid-trial is ``infra``.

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
    """``n_jobs`` caps the trials in flight (``None``/-1: no cap). No per-trial timeout."""

    name = "ray"
    capabilities = Capabilities(supports_timeout=False, needs_pickling=True)

    def __init__(self, address: str | None = None):
        self.address = address

    def max_in_flight(self, n_jobs: int | None, n_tasks: int) -> int:
        return n_tasks if n_jobs in (None, -1) else resolve_n_jobs(n_jobs)

    def run(self, fn: Callable, data, tasks: list[Task], *, n_jobs: int | None = -1,
            timeout: float | None = None) -> Iterator[TrialOutcome]:
        return run_ray(fn, data, tasks, address=self.address, n_jobs=n_jobs)
