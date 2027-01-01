"""Execution backends: where a sweep's trials run. ``get_backend`` maps a name to one."""
from __future__ import annotations

from ..errors import UsageError
from .base import Backend, Capabilities, TrialOutcome
from .local import LocalBackend, run_local
from .serial import SerialBackend

BACKEND_NAMES = ("local", "ray")

__all__ = ["BACKEND_NAMES", "Backend", "Capabilities", "LocalBackend", "SerialBackend", "TrialOutcome",
           "get_backend", "run_local"]


def get_backend(name: str, *, ray_address: str | None = None) -> Backend:
    """The backend called ``name``: ``"local"`` or ``"ray"``. Ray is imported only for ``"ray"``."""
    if name == "local":
        return LocalBackend()
    if name == "ray":
        from .ray import RayBackend
        return RayBackend(ray_address)
    raise UsageError(f"unknown backend {name!r}: choose 'local' or 'ray'")
