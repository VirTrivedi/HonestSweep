"""Missing `if __name__ == "__main__":` guard and genuine worker crashes give an actionable RuntimeError."""
import contextlib
import os
import signal
import subprocess
import sys
import textwrap
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.backends import pool as local

PRELUDE = """
import multiprocessing, os, tempfile
import numpy as np, pandas as pd
import honestsweep as hs
multiprocessing.set_start_method("spawn", force=True)
idx = pd.bdate_range("2018-01-01", periods=100)
data = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, .01, 100)}, index=idx)
s = hs.Study("t", data=data, root=tempfile.mkdtemp())
"""


def _kill_tree(proc):
    """Kill the script and every worker it spawned, on any OS."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    proc.kill()


def run_script(tmp_path, body, timeout=120):
    path = tmp_path / "script.py"
    # If the script (or a spawned worker re-importing it) is still alive shortly before we give up,
    # every thread's stack goes to stderr, so a CI hang shows where it is stuck.
    dump = f"import faulthandler; faulthandler.dump_traceback_later({max(timeout - 15, 5)}, exit=False)\n"
    path.write_text(dump + PRELUDE + textwrap.dedent(body))
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" \
        else {"start_new_session": True}
    proc = subprocess.Popen([sys.executable, str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, cwd=tmp_path, **kw)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        out, err = proc.communicate()
        pytest.fail(f"script hung for {timeout}s (process tree killed)\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    finally:
        if proc.poll() is None:
            _kill_tree(proc)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def test_hung_script_is_killed_and_reports_stacks(tmp_path):
    with pytest.raises(pytest.fail.Exception) as ei:
        run_script(tmp_path, """
            import time
            time.sleep(60)
        """, timeout=8)
    msg = str(ei.value)
    assert "script hung for 8s" in msg
    assert "Timeout (0:00:05)!" in msg  # faulthandler stack dump reached stderr
    assert "script.py" in msg


def test_missing_main_guard_gives_actionable_error(tmp_path):
    p = run_script(tmp_path, """
        @s.strategy
        def f(data, a):
            return data["ret"] * (1 + a / 100)
        s.run({"a": [1, 2, 3, 4]}, n_jobs=2, progress=False)
        print("UNREACHABLE")
    """)
    assert p.returncode != 0
    assert "UNREACHABLE" not in p.stdout
    assert "WorkerPoolError: A worker process died" in p.stderr
    assert '__name__ == "__main__"' in p.stderr
    assert "BrokenProcessPool" in p.stderr  # original error is chained and shown


def test_guarded_script_works(tmp_path):
    p = run_script(tmp_path, """
        @s.strategy
        def f(data, a):
            return data["ret"] * (1 + a / 100)
        if __name__ == "__main__":
            s.run({"a": [1, 2, 3, 4]}, n_jobs=2, progress=False)
            print("DONE")
    """)
    assert p.returncode == 0, p.stderr
    assert "DONE" in p.stdout


def test_genuine_worker_crash_gives_sensible_error(tmp_path):
    p = run_script(tmp_path, """
        @s.strategy
        def f(data, a):
            if a == 3:
                os._exit(1)
            return data["ret"] * (1 + a / 100)
        if __name__ == "__main__":
            s.run({"a": [1, 2, 3, 4]}, n_jobs=2, progress=False)
    """)
    assert p.returncode != 0
    assert "WorkerPoolError: A worker process died" in p.stderr
    assert "crashed the interpreter" in p.stderr
    assert "n_jobs=1" in p.stderr


def test_broken_pool_is_wrapped_and_chained(tmp_path, monkeypatch):
    class Boom:
        def __init__(self, *a, **k): ...
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, *a, **k):
            from concurrent.futures import Future
            f = Future()
            f.set_exception(BrokenProcessPool("pool broke"))
            return f

    monkeypatch.setattr(local, "ProcessPoolExecutor", Boom)
    idx = pd.bdate_range("2018-01-01", periods=50)
    data = pd.DataFrame({"ret": np.zeros(50)}, index=idx)
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(lambda data, a: data["ret"])
    with pytest.raises(RuntimeError, match="worker process died") as ei:
        s.run({"a": [1, 2]}, n_jobs=2, progress=False)
    assert isinstance(ei.value.__cause__, BrokenProcessPool)
    assert "pool broke" in str(ei.value)


def test_n_jobs_1_unaffected(tmp_path):
    p = run_script(tmp_path, """
        @s.strategy
        def f(data, a):
            return data["ret"] * (1 + a / 100)
        s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False)
        print("DONE")
    """)
    assert p.returncode == 0, p.stderr
    assert "DONE" in p.stdout


def test_timeout_mode_missing_guard_hint(tmp_path):
    p = run_script(tmp_path, """
        @s.strategy
        def f(data, a):
            return data["ret"] * (1 + a / 100)
        s.run({"a": [1, 2, 3, 4]}, n_jobs=2, timeout=20, progress=False)
    """)
    assert p.returncode != 0
    assert "timeout worker died during startup" in p.stderr
    assert '__name__ == "__main__"' in p.stderr


def test_timeout_worker_dying_is_detected_without_pipe_eof(tmp_path):
    """A worker that exits abruptly is noticed and reported, never waited on forever."""
    p = run_script(tmp_path, """
        @s.strategy
        def f(data, a):
            if a == 2:
                os._exit(3)
            return data["ret"] * (1 + a / 100)
        if __name__ == "__main__":
            res = s.run({"a": [1, 2, 3]}, n_jobs=2, timeout=60, progress=False)
            print("DONE", sorted(res.table()["a"]) if hasattr(res, "table") else "")
    """, timeout=90)
    assert p.returncode == 0, p.stderr
    assert "DONE" in p.stdout
