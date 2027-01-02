"""Run the CLI in-process (no interpreter start-up) and return a ``CompletedProcess``-like result.

Use this when the process is not the point of the test. Tests of process-level behaviour (the
``python -m honestsweep.cli`` entry point, real exit codes, closed pipes, hangs) keep using
``tests.cli_diag.run_cli`` / ``tests.helpers.subprocess``.

The environment (``HONESTSWEEP_HOME``), the working directory and pyarrow's CPU thread count (the
CLI lowers it to 1) are restored on exit, and the
seen-diagnostics registry is restored so a run here cannot hide or cause a warning in another test.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
from pathlib import Path

import pyarrow as pa

from honestsweep import cli as cli_mod
from honestsweep import diagnostics

_set_cpu_count = pa.set_cpu_count  # the original: tests may monkeypatch pa.set_cpu_count


@contextlib.contextmanager
def in_home(home, cwd=None):
    """Point ``HONESTSWEEP_HOME`` (and optionally the cwd) at a path for the duration of the block."""
    old_env = os.environ.get("HONESTSWEEP_HOME")
    old_cwd = os.getcwd()
    old_cpu = pa.cpu_count()
    saved_seen = set(diagnostics._SEEN)  # no public getter; reset_seen() is the public way to clear
    os.environ["HONESTSWEEP_HOME"] = str(home)
    try:
        if cwd is not None:
            os.chdir(cwd)
        yield
    finally:
        os.chdir(old_cwd)
        _set_cpu_count(old_cpu)
        if old_env is None:
            os.environ.pop("HONESTSWEEP_HOME", None)
        else:
            os.environ["HONESTSWEEP_HOME"] = old_env
        diagnostics.reset_seen()
        diagnostics._SEEN.update(saved_seen)


def cli(args, home, cwd=None) -> subprocess.CompletedProcess:
    """``honestsweep *args`` against ``home``; returns ``(returncode, stdout, stderr)`` as a CompletedProcess.

    ``SystemExit`` (argparse errors, ``--version``) becomes the return code, as a real process exit would.
    """
    out, err = io.StringIO(), io.StringIO()
    with in_home(home, cwd if cwd is not None else Path(home).parent), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = cli_mod.main(list(args))
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return subprocess.CompletedProcess(list(args), code, out.getvalue(), err.getvalue())
