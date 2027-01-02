"""The ``local`` backend: in-process, a process pool, or killable workers under a timeout.

The rule: a ``timeout`` always means killable worker processes (even with ``n_jobs=1``); otherwise
``n_jobs <= 1`` or a single task runs in-process, and anything more uses a process pool.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator

from ..errors import UsageError
from .base import Capabilities, Task, TrialOutcome, check_timeout
from .njobs import AUTO, AUTO_PROBE_TRIALS, auto_uses_pool, resolve_n_jobs
from .pool import run_pool, run_with_timeout
from .serial import run_serial


class LocalBackend:
    name = "local"
    capabilities = Capabilities(supports_timeout=True)

    def __init__(self) -> None:
        self.share_fallback: str | None = None  # why share_data fell back to pickling, if it did

    def _fallback(self, reason: str) -> None:
        self.share_fallback = reason

    def run(self, fn: Callable, data, tasks: list[Task], *, n_jobs: int | str | None = -1,
            timeout: float | None = None, share_data: bool = False) -> Iterator[TrialOutcome]:
        check_timeout(timeout)
        n = resolve_n_jobs(n_jobs, allow_auto=True)
        if n == AUTO:
            if timeout is not None:
                raise UsageError("n_jobs='auto' cannot be combined with timeout: a timeout needs killable "
                                 "worker processes for every trial, so there is nothing to probe in-process")
            yield from _run_auto(fn, data, tasks, share_data, self._fallback)
            return
        if timeout is not None:
            if tasks:
                yield from run_with_timeout(fn, data, tasks, max(1, n), float(timeout),
                                        share_data=share_data, on_fallback=self._fallback)
            return
        if n <= 1 or len(tasks) <= 1:
            yield from run_serial(fn, data, tasks)
            return
        yield from run_pool(fn, data, tasks, n, **_share_kw(share_data, self._fallback))


def _share_kw(share_data: bool, on_fallback) -> dict:
    return {"share_data": True, "on_fallback": on_fallback} if share_data else {}


def _run_auto(fn: Callable, data, tasks: list[Task], share_data: bool = False,
              on_fallback: Callable[[str], None] | None = None) -> Iterator[TrialOutcome]:
    """``n_jobs="auto"``: run the first trials in-process and time them (they are recorded like any
    other trial), then use the pool for the rest only if that is projected to pay off."""
    probe, rest = tasks[:AUTO_PROBE_TRIALS], tasks[AUTO_PROBE_TRIALS:]
    durations: list[float] = []
    for outcome in run_serial(fn, data, probe):
        durations.append(outcome.duration)
        yield outcome
    if not rest:
        return
    cpus = os.cpu_count() or 1
    if auto_uses_pool(durations, len(rest), cpus):
        yield from run_pool(fn, data, rest, cpus, **_share_kw(share_data, on_fallback))
    else:
        yield from run_serial(fn, data, rest)


def run_local(fn: Callable, data, tasks: list[Task], n_jobs: int | str | None = -1,
              timeout: float | None = None, share_data: bool = False) -> Iterator[TrialOutcome]:
    """Yield a ``TrialOutcome`` as each trial finishes (``LocalBackend().run``)."""
    return LocalBackend().run(fn, data, tasks, n_jobs=n_jobs, timeout=timeout, share_data=share_data)
