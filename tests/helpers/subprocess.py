"""Run a fresh interpreter (script, ``-c`` code or ``-m`` module) and capture its text output."""
import os
import subprocess
import sys


def child_env(env=None) -> dict:
    """Environment for a test child process: ``env`` (default ``os.environ``) plus ``OMP_NUM_THREADS=1``.

    Linux CI experiment at the oldest pins (numpy 1.23.2, pandas 1.5.0, scipy 1.9.2, scikit-learn
    1.1.3, pyarrow 14.0.1, py3.11): ``python -m honestsweep.cli show`` aborted at interpreter exit
    with SIGABRT ("terminate called without an active exception") in about 5% of runs under 4x
    parallel load (1/300 serially) and in 0 of 900 runs with OMP_NUM_THREADS=1. The CLI now
    limits Arrow threads itself (``pyarrow.set_cpu_count(1)``, see ``cli._limit_arrow_threads``), so
    this is defense in depth for the other child processes (library/strategy code runs in the test's
    own process and is not limited). ``tests/test_cli_arrow_threads.py`` runs without it on purpose.
    An explicit OMP_NUM_THREADS in ``env`` wins.
    """
    out = dict(os.environ if env is None else env)
    out.setdefault("OMP_NUM_THREADS", "1")
    return out


def run_py(*argv, cwd=None, env=None, timeout=120, check=False, **extra_env) -> subprocess.CompletedProcess:
    """``python *argv`` with captured stdout/stderr as text.

    ``env`` defaults to a copy of ``os.environ``; keyword arguments are added on top of it.
    """
    full_env = {**child_env(env), **{k: str(v) for k, v in extra_env.items()}}
    return subprocess.run([sys.executable, *map(str, argv)], cwd=None if cwd is None else str(cwd),
                          env=full_env, capture_output=True, text=True, timeout=timeout, check=check)


def run_cli(*args, **kw) -> subprocess.CompletedProcess:
    """``python -m honestsweep.cli *args``."""
    return run_py("-m", "honestsweep.cli", *args, **kw)
