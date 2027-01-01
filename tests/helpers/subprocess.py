"""Run a fresh interpreter (script, ``-c`` code or ``-m`` module) and capture its text output."""
import os
import subprocess
import sys


def run_py(*argv, cwd=None, env=None, timeout=120, check=False, **extra_env) -> subprocess.CompletedProcess:
    """``python *argv`` with captured stdout/stderr as text.

    ``env`` defaults to a copy of ``os.environ``; keyword arguments are added on top of it.
    """
    full_env = {**(os.environ if env is None else env), **{k: str(v) for k, v in extra_env.items()}}
    return subprocess.run([sys.executable, *map(str, argv)], cwd=None if cwd is None else str(cwd),
                          env=full_env, capture_output=True, text=True, timeout=timeout, check=check)


def run_cli(*args, **kw) -> subprocess.CompletedProcess:
    """``python -m honestsweep.cli *args``."""
    return run_py("-m", "honestsweep.cli", *args, **kw)
