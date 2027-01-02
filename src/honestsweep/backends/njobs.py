"""One meaning of ``n_jobs`` for every backend and the Optuna adapter, and the pool-cost rules."""
from __future__ import annotations

import os
import statistics
from collections.abc import Sequence

from ..errors import UsageError

AUTO = "auto"

# -- the pool-cost constants (one place; measured on one machine, see docs/design/0.5.0.md 7.1) ------
POOL_MEDIAN_MAX_S = 1e-3
"""The ``run.pool_overhead`` diagnostic only looks at runs whose median trial took less than this."""
POOL_START_S = 0.7
"""Rough cost of starting a process pool (spawn, import, unpickle), seconds. ``n_jobs="auto"`` uses it."""
AUTO_MARGIN = 2.0
"""``n_jobs="auto"`` starts the pool only if the projected serial time exceeds this many pool starts."""
AUTO_PROBE_TRIALS = 3
"""``n_jobs="auto"`` runs this many trials in-process first and times them."""


def resolve_n_jobs(n_jobs, *, none: int = -1, allow_auto: bool = False):
    """Validate ``n_jobs`` and return it with -1 expanded to ``os.cpu_count()``.

    ``None`` means ``none`` (default -1, all CPUs); a positive int is that many workers; -1 is all
    CPUs. The string ``"auto"`` is accepted only when ``allow_auto`` is true (and is returned
    unchanged); elsewhere it raises. Anything else (0, -2, bool, float, other strings) raises
    UsageError (a ValueError) naming ``n_jobs``.
    """
    if isinstance(n_jobs, str) and n_jobs == AUTO:
        if allow_auto:
            return AUTO
        raise UsageError("n_jobs='auto' is only supported by Study.run with the local backend "
                         "(and no timeout); pass a positive integer or -1 here")
    if n_jobs is None:
        n_jobs = none
    elif isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
        ok = "a positive integer, -1 (all CPUs) or 'auto'" if allow_auto else "a positive integer or -1 (all CPUs)"
        raise UsageError(f"n_jobs must be {ok}, got {n_jobs!r}")
    return n_jobs if n_jobs != -1 else (os.cpu_count() or 1)


def auto_uses_pool(probe_durations: Sequence[float], n_remaining: int, cpus: int) -> bool:
    """The ``n_jobs="auto"`` rule: start the pool only if the remaining trials, at the probe's median
    time each, would take serially more than ``AUTO_MARGIN`` times the pool start cost."""
    if cpus <= 1 or n_remaining <= 1 or not probe_durations:
        return False
    return n_remaining * statistics.median(probe_durations) > AUTO_MARGIN * POOL_START_S


def pool_was_slower(durations: Sequence[float], parent_s: float, wall_s: float) -> bool:
    """True if a pooled run took longer than the serial estimate and its trials were cheap.

    ``durations`` are the trials' measured times, ``parent_s`` the time the parent spent recording
    them (serial whatever ``n_jobs`` is), ``wall_s`` the run's wall time. The serial estimate is
    ``sum(durations) + parent_s``.
    """
    if not durations:
        return False
    return statistics.median(durations) < POOL_MEDIAN_MAX_S and wall_s > sum(durations) + parent_s
