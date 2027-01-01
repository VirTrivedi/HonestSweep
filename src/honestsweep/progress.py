"""The stderr progress bar of a sweep: when it shows (``resolve_progress``) and what it counts."""
from __future__ import annotations

import os
import sys

from tqdm.auto import tqdm


def resolve_progress(progress: bool | None) -> bool:
    """Explicit argument > HONESTSWEEP_PROGRESS env var (0/1) > auto (stderr is a TTY or a notebook)."""
    if progress is not None:
        return bool(progress)
    env = os.environ.get("HONESTSWEEP_PROGRESS", "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    ipy = sys.modules.get("IPython")
    shell = ipy.get_ipython() if ipy is not None and hasattr(ipy, "get_ipython") else None
    # match by name anywhere in the MRO so subclasses (e.g. Colab's Shell) count as notebooks
    if shell is not None and any(c.__name__ == "ZMQInteractiveShell" for c in type(shell).__mro__):
        return True
    try:
        return bool(sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False


class SweepProgress:
    """One bar over a sweep's configs: cache hits count as already done, each outcome advances it,
    and the postfix shows done / cached / failed. Silent when ``enabled`` is false."""

    def __init__(self, name: str, total: int, cached: int = 0, *, enabled: bool = True):
        self.cached = cached
        self.done = 0
        self.failed = 0
        self._bar = tqdm(total=total, disable=not enabled, desc=name, file=sys.stderr)
        self._bar.update(cached)

    def advance(self, *, failed: bool) -> None:
        """One trial finished (ok or failed)."""
        if failed:
            self.failed += 1
        else:
            self.done += 1
        self._bar.set_postfix(done=self.done, cached=self.cached, failed=self.failed)
        self._bar.update(1)

    def close(self) -> None:
        self._bar.close()
