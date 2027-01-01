"""The environment a study was created under, recorded in ``meta`` (``env_*`` keys)."""
from __future__ import annotations

import sys

import pandas as pd


def current_env() -> dict:
    import numpy as np

    from .. import __version__  # lazy: the package root imports this package
    return {"env_python": f"{sys.version_info.major}.{sys.version_info.minor}",
            "env_honestsweep": __version__,
            "env_pandas": pd.__version__.split(".")[0],
            "env_numpy": np.__version__.split(".")[0]}


def differences(recorded: dict) -> list[str]:
    """What differs between the recorded environment and this process, in words.

    Only Python's minor version and pandas' major version are compared. Empty when nothing was recorded.
    """
    out = []
    now = current_env()
    for key, label in (("env_python", "Python"), ("env_pandas", "pandas")):
        was = recorded.get(key)
        if was is not None and was != now[key]:
            out.append(f"{label} {was} -> {now[key]}")
    return out
