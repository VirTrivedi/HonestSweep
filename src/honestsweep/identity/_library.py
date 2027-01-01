"""What counts as library code (standard library, site-packages) versus the user's own project code.

Library objects are identified by name only (library versions are not part of an identity); project
objects are hashed by their source, and named without their module, so the same script run as
``__main__`` or imported, or moved to another file, keeps its identity.
"""
from __future__ import annotations

import sys
import sysconfig
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def library_roots() -> tuple[str, ...]:
    paths = sysconfig.get_paths()
    roots = {paths.get(k) for k in ("stdlib", "platstdlib", "purelib", "platlib")}
    return tuple(sorted({str(Path(p).resolve()) for p in roots if p}))


def is_library_path(fname: str | None) -> bool:
    if not fname or fname.startswith("<"):
        return False
    try:
        path = str(Path(fname).resolve())
    except OSError:
        return False
    if "site-packages" in path or "dist-packages" in path:
        return True
    return any(path.startswith(r) for r in library_roots())


def is_library_module(module: str | None) -> bool:
    """True for builtins, the standard library and installed third-party packages."""
    if not module:
        return False
    top = module.split(".")[0]
    if top == "builtins" or top in sys.stdlib_module_names:
        return True
    f = getattr(sys.modules.get(top), "__file__", None)
    return bool(f) and is_library_path(f)


def stable_type_name(t: type) -> str:
    """``module.qualname`` for a library type, just ``qualname`` for a project type."""
    if is_library_module(getattr(t, "__module__", None)):
        return f"{t.__module__}.{t.__qualname__}"
    return t.__qualname__
