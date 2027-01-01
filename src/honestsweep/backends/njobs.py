"""One meaning of ``n_jobs`` for every backend and the Optuna adapter."""
from __future__ import annotations

import os

from ..errors import UsageError


def resolve_n_jobs(n_jobs, *, none: int = -1) -> int:
    """Validate ``n_jobs`` and return it with -1 expanded to ``os.cpu_count()``.

    ``None`` means ``none`` (default -1, all CPUs); a positive int is that many workers; -1 is all
    CPUs. Anything else (0, -2, bool, float, str) raises UsageError (a ValueError) naming ``n_jobs``.
    """
    if n_jobs is None:
        n_jobs = none
    elif isinstance(n_jobs, bool) or not isinstance(n_jobs, int) or n_jobs == 0 or n_jobs < -1:
        raise UsageError(f"n_jobs must be a positive integer or -1 (all CPUs), got {n_jobs!r}")
    return n_jobs if n_jobs != -1 else (os.cpu_count() or 1)
