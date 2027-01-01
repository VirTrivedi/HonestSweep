"""Run ``python -m honestsweep.cli ...`` in a subprocess with crash/hang diagnostics.

The min-deps CI jobs have seen ``show`` die at interpreter exit with SIGABRT
("terminate called without an active exception") and, separately, hang for minutes. Neither
reproduces locally, so when it happens in CI the failure message should say where.

* ``-X faulthandler``: a SIGABRT/SIGSEGV dumps every thread's Python stack to stderr.
* On POSIX the child registers SIGUSR1 -> all-thread traceback; on a timeout we send it
  before killing the child, so a hang shows where each thread is stuck.
"""
from __future__ import annotations

import signal
import subprocess
import sys
import time

from tests.helpers.subprocess import child_env

_BOOT = (
    "import faulthandler, runpy, signal, sys\n"
    "if hasattr(signal, 'SIGUSR1'):\n"
    "    faulthandler.register(signal.SIGUSR1, all_threads=True)\n"
    "sys.argv = ['honestsweep.cli'] + sys.argv[1:]\n"
    "runpy.run_module('honestsweep.cli', run_name='__main__')\n"
)


def run_cli(args, env, cwd=None, timeout=120, _boot: str = _BOOT) -> subprocess.CompletedProcess:
    """Like ``subprocess.run`` (text, captured). A hang fails the test with the child's thread
    dump in the message instead of a bare TimeoutExpired."""
    p = subprocess.Popen([sys.executable, "-X", "faulthandler", "-c", _boot, *args], env=child_env(env), cwd=cwd,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if hasattr(signal, "SIGUSR1"):
            p.send_signal(signal.SIGUSR1)
            time.sleep(1.5)
        p.kill()
        out, err = p.communicate()
        raise AssertionError(f"honestsweep {' '.join(args)} hung > {timeout}s\n"
                             f"--- stdout ---\n{out}\n--- stderr (thread dump) ---\n{err}") from None
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)
