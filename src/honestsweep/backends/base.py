"""What every execution backend shares: the outcome of one trial and the ``Backend`` protocol.

A backend turns ``(fn, data, tasks)`` into a stream of ``TrialOutcome`` as trials finish. Workers
compute and never write: the driver process turns each outcome into a ledger row (see
``honestsweep.recording``), so one writer serves every backend.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Literal, NamedTuple, Protocol

import numpy as np
import pandas as pd

from ..errors import UsageError

OutcomeKind = Literal["ok", "strategy", "timeout", "infra"]
"""How a trial ended. ``ok``: it returned a series. ``strategy``: the function raised or returned
something unusable. ``timeout``: it ran past the per-trial limit. ``infra``: its worker was lost."""

Task = tuple[int, dict]
"""``(idx, params)``: the idx is the position in the sweep's grid and comes back unchanged."""


class TrialOutcome(NamedTuple):
    """The result of one trial: what a backend yields, and all ``recording`` needs."""

    idx: int
    returns: pd.Series | None   # a float Series when kind == "ok", else None
    error: str | None           # human-readable failure text when kind != "ok"
    duration: float             # seconds
    kind: OutcomeKind


def outcome_from_result(idx: int, returns: pd.Series | None, error: str | None,
                        duration: float) -> TrialOutcome:
    """Wrap ``worker.evaluate``'s ``(returns, error, duration)``: a raised strategy is ``strategy``."""
    return TrialOutcome(idx, returns, error, duration, "ok" if returns is not None else "strategy")


@dataclass(frozen=True)
class Capabilities:
    """What a backend can do, so the driver can reject an unsupported option before running."""

    supports_timeout: bool   # can stop a trial that runs past ``timeout``
    needs_pickling: bool     # ``fn`` and ``data`` are serialized to reach the workers


class Backend(Protocol):
    """Runs a sweep's trials and yields a ``TrialOutcome`` as each finishes (completion order).

    ``run`` is a generator: closing it (``outcomes.close()``) must stop or cancel trials still in
    flight. Nothing is collected into a list, so memory stays flat however long the sweep is.
    """

    name: str
    capabilities: Capabilities

    def max_in_flight(self, n_jobs: int | None, n_tasks: int) -> int:
        """How many trials can run at once for this ``n_jobs`` (``None``/-1: backend default)."""
        ...

    def run(self, fn: Callable, data, tasks: list[Task], *, n_jobs: int | None = -1,
            timeout: float | None = None) -> Iterator[TrialOutcome]: ...


def check_timeout(timeout: float | None) -> None:
    if timeout is None:
        return
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float, np.integer, np.floating)) \
            or not (0 < timeout < float("inf")):
        raise UsageError(f"timeout must be a positive number of seconds or None, got {timeout!r}")
