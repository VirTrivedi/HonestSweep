"""The ``local`` backend: in-process, a process pool, or killable workers under a timeout.

The rule: a ``timeout`` always means killable worker processes (even with ``n_jobs=1``); otherwise
``n_jobs <= 1`` or a single task runs in-process, and anything more uses a process pool.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

from .base import Capabilities, Task, TrialOutcome, check_timeout
from .njobs import resolve_n_jobs
from .pool import run_pool, run_with_timeout
from .serial import run_serial


class LocalBackend:
    name = "local"
    capabilities = Capabilities(supports_timeout=True, needs_pickling=True)

    def max_in_flight(self, n_jobs: int | None, n_tasks: int) -> int:
        return max(1, min(resolve_n_jobs(n_jobs), n_tasks))

    def run(self, fn: Callable, data, tasks: list[Task], *, n_jobs: int | None = -1,
            timeout: float | None = None) -> Iterator[TrialOutcome]:
        check_timeout(timeout)
        n = resolve_n_jobs(n_jobs)
        if timeout is not None:
            if tasks:
                yield from run_with_timeout(fn, data, tasks, max(1, n), float(timeout))
            return
        if n <= 1 or len(tasks) <= 1:
            yield from run_serial(fn, data, tasks)
            return
        yield from run_pool(fn, data, tasks, n)


def run_local(fn: Callable, data, tasks: list[Task], n_jobs: int | None = -1,
              timeout: float | None = None) -> Iterator[TrialOutcome]:
    """Yield a ``TrialOutcome`` as each trial finishes (``LocalBackend().run``)."""
    return LocalBackend().run(fn, data, tasks, n_jobs=n_jobs, timeout=timeout)
