"""In-process backend: one trial after another in the driver. No pickling, no worker start-up."""
from __future__ import annotations

from collections.abc import Callable, Iterator

from .base import Capabilities, Task, TrialOutcome, outcome_from_result
from .worker import evaluate


def run_serial(fn: Callable, data, tasks: list[Task]) -> Iterator[TrialOutcome]:
    for idx, params in tasks:
        r, err, dur = evaluate(fn, data, params)
        yield outcome_from_result(idx, r, err, dur)


class SerialBackend:
    name = "serial"
    capabilities = Capabilities(supports_timeout=False, needs_pickling=False)

    def max_in_flight(self, n_jobs: int | None, n_tasks: int) -> int:
        return 1

    def run(self, fn: Callable, data, tasks: list[Task], *, n_jobs: int | None = 1,
            timeout: float | None = None) -> Iterator[TrialOutcome]:
        return run_serial(fn, data, tasks)
