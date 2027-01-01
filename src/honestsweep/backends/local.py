"""Local process-pool backend. Workers compute; the parent is the only ledger writer."""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import cloudpickle
import numpy as np
import pandas as pd

from ..errors import UsageError, WorkerPoolError

_STATE: dict = {}


def _init(fn_bytes: bytes, data_bytes: bytes) -> None:
    _STATE["fn"] = cloudpickle.loads(fn_bytes)
    _STATE["data"] = cloudpickle.loads(data_bytes)


def evaluate(fn: Callable, data, params: dict):
    """Run one trial. Returns (returns_or_None, error_or_None, duration)."""
    t0 = time.perf_counter()
    try:
        out = fn(data, **params)
        if not isinstance(out, pd.Series):
            out = pd.Series(np.asarray(out, dtype=float))
        out = out.astype(float)
        if len(out) == 0:
            raise ValueError("strategy returned an empty series")
        if out.isna().any():
            raise ValueError(f"strategy returned {int(out.isna().sum())} NaN values")
        if not np.isfinite(out.values).all():
            raise ValueError("strategy returned inf values")
        return out, None, time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - per-trial isolation is the point
        tb = traceback.format_exc(limit=3)
        return None, f"{type(e).__name__}: {e}\n{tb[-500:]}", time.perf_counter() - t0


def _work(idx: int, params: dict):
    r, err, dur = evaluate(_STATE["fn"], _STATE["data"], params)
    return idx, r, err, dur


_POOL_HELP = (
    "A worker process died before returning a result. Two common causes:\n"
    "  1. Your script has no `if __name__ == \"__main__\":` guard. On macOS and Windows (and on "
    "Linux with Python 3.14+) worker processes re-import your script, so the call to Study.run "
    "must sit under the guard:\n"
    "         if __name__ == \"__main__\":\n"
    "             res = study.run(grid)\n"
    "     (Alternatively pass n_jobs=1 to run in-process.)\n"
    "  2. The strategy crashed the interpreter (segfault, os._exit, out of memory, killed by the OS). "
    "Try n_jobs=1 to see the real error.\n"
    "Original error: {orig}"
)


def _pool_error(orig: BaseException) -> WorkerPoolError:
    return WorkerPoolError(_POOL_HELP.format(orig=f"{type(orig).__name__}: {orig}"))


def check_timeout(timeout: float | None) -> None:
    if timeout is None:
        return
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float, np.integer, np.floating)) \
            or not (0 < timeout < float("inf")):
        raise UsageError(f"timeout must be a positive number of seconds or None, got {timeout!r}")


def _timeout_worker(conn, fn_bytes: bytes, data_bytes: bytes) -> None:
    _init(fn_bytes, data_bytes)
    conn.send("ready")
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        conn.send(_work(*msg))


def _run_with_timeout(fn: Callable, data, tasks: list[tuple[int, dict]], n_jobs: int, timeout: float):
    """Each worker is a killable process; a trial past its deadline gets its worker killed and respawned.
    The deadline starts when a trial is dispatched to an initialised worker, not at process start."""
    import contextlib
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context("spawn")
    fn_b, data_b = cloudpickle.dumps(fn), cloudpickle.dumps(data)
    pending = list(reversed(tasks))
    n_workers = min(n_jobs, len(tasks))
    workers: list[dict] = []

    def spawn() -> dict:
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_timeout_worker, args=(child, fn_b, data_b), daemon=True)
        proc.start()
        child.close()
        w = {"proc": proc, "conn": parent, "task": None, "deadline": None, "ready": False}
        workers.append(w)
        return w

    def kill(w: dict) -> None:
        workers.remove(w)
        with contextlib.suppress(Exception):
            w["proc"].kill()
        w["proc"].join(5)
        w["conn"].close()

    try:
        for _ in range(n_workers):
            spawn()
        while pending or any(w["task"] is not None for w in workers):
            for w in workers:
                if w["ready"] and w["task"] is None and pending:
                    w["task"] = pending.pop()
                    w["t0"] = time.perf_counter()
                    w["deadline"] = time.monotonic() + timeout
                    w["conn"].send(w["task"])
            now = time.monotonic()
            deadlines = [w["deadline"] for w in workers if w["task"] is not None]
            wait_for = max(0.0, min(deadlines) - now) if deadlines else None
            # Also watch process sentinels: a worker that dies without its pipe signalling EOF
            # (seen as a hang on Windows when the script has no __main__ guard) must still be noticed.
            sentinels = {w["proc"].sentinel: w for w in workers}
            signalled = wait([w["conn"] for w in workers] + list(sentinels), wait_for)
            ready = [c for c in signalled if c not in sentinels]
            dead = {id(w) for sent, w in sentinels.items() if sent in signalled}
            ready += [w["conn"] for w in workers if id(w) in dead and w["conn"] not in ready]
            for w in workers[:]:
                if w["conn"] in ready:
                    try:
                        if id(w) in dead and not w["conn"].poll(0):
                            raise EOFError  # process is gone and left nothing to read
                        msg = w["conn"].recv()
                    except (EOFError, OSError):
                        task = w["task"]
                        w["proc"].join(1)  # let a just-exited worker report its real exit code
                        code = w["proc"].exitcode
                        kill(w)
                        if task is None:
                            raise WorkerPoolError(
                                "timeout worker died during startup. If your script has no "
                                "`if __name__ == \"__main__\":` guard around Study.run, add one "
                                "(required on macOS/Windows), or pass n_jobs=1.") from None
                        spawn()
                        # The worker had already initialised (so the script imported fine): this is
                        # not a missing `__main__` guard, it is the trial killing the interpreter.
                        where = f" (exit code {code})" if code is not None else ""
                        err = (f"worker process died unexpectedly{where}; the strategy probably "
                               "crashed the interpreter (os._exit, segfault, out of memory). "
                               "Run with n_jobs=1 and no timeout to see the real error")
                        yield task[0], None, err, time.perf_counter() - w["t0"]
                        continue
                    if msg == "ready":
                        w["ready"] = True
                    else:
                        w["task"], w["deadline"] = None, None
                        yield msg
            now = time.monotonic()
            for w in workers[:]:
                if w["task"] is not None and now >= w["deadline"] and w["conn"] not in ready:
                    task = w["task"]
                    kill(w)
                    if pending:
                        spawn()
                    yield task[0], None, f"timeout after {timeout:g}s", time.perf_counter() - w["t0"]
            if pending and len(workers) < n_workers:
                while len(workers) < n_workers:
                    spawn()
    finally:
        for w in workers[:]:
            kill(w)


def run_local(fn: Callable, data, tasks: list[tuple[int, dict]], n_jobs: int = -1,
              timeout: float | None = None) -> Iterator[tuple[int, pd.Series | None, str | None, float]]:
    """Yield (task_index, returns, error, duration) as trials finish."""
    import os
    check_timeout(timeout)
    if n_jobs == -1:
        n_jobs = os.cpu_count() or 1
    if timeout is not None:
        if tasks:
            yield from _run_with_timeout(fn, data, tasks, max(1, n_jobs), float(timeout))
        return
    if n_jobs <= 1 or len(tasks) <= 1:
        for idx, params in tasks:
            r, err, dur = evaluate(fn, data, params)
            yield idx, r, err, dur
        return
    with ProcessPoolExecutor(max_workers=min(n_jobs, len(tasks)), initializer=_init,
                             initargs=(cloudpickle.dumps(fn), cloudpickle.dumps(data))) as ex:
        futs = []
        try:
            try:
                for idx, p in tasks:
                    futs.append(ex.submit(_work, idx, p))
            except BrokenProcessPool as e:  # pool died while still submitting
                raise _pool_error(e) from e
            for f in as_completed(futs):
                try:
                    res = f.result()
                except BrokenProcessPool as e:
                    raise _pool_error(e) from e
                yield res
        finally:
            for f in futs:
                f.cancel()
