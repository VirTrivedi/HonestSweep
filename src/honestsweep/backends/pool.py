"""Process-pool execution: a ``ProcessPoolExecutor``, or killable workers when a timeout is set.
Workers compute; the parent is the only ledger writer."""
from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool

import cloudpickle

from ..errors import WorkerPoolError
from .base import Task, TrialOutcome, outcome_from_result
from .shared import READ_ONLY_HINT, SharedData, ShareSpec, Unshareable, attach
from .worker import evaluate

_STATE: dict = {}


_PARENT_POLL_S = 1.0


def _exit_with_parent() -> None:
    """Shared-data workers leave when the parent is gone. An orphaned ``ProcessPoolExecutor`` worker
    would otherwise wait forever, and while any process holds the resource tracker's pipe the tracker
    cannot unlink a segment whose creator was killed."""
    import multiprocessing as mp
    import threading

    parent = mp.parent_process()
    if parent is None:
        return

    def watch() -> None:
        while parent.is_alive():
            time.sleep(_PARENT_POLL_S)
        os._exit(0)

    threading.Thread(target=watch, name="honestsweep-parent-watch", daemon=True).start()


def _init(fn_bytes: bytes, data_bytes: bytes | None, spec: ShareSpec | None = None) -> None:
    _STATE["fn"] = cloudpickle.loads(fn_bytes)
    if spec is not None:
        _STATE["data"], _STATE["shm"] = attach(spec)  # keep the segment mapped for the process lifetime
        _exit_with_parent()
    else:
        _STATE["data"] = cloudpickle.loads(data_bytes)  # type: ignore[arg-type]
    _STATE["shared"] = spec is not None


def _work(idx: int, params: dict) -> TrialOutcome:
    r, err, dur = evaluate(_STATE["fn"], _STATE["data"], params)
    if err and _STATE["shared"] and "read-only" in err:
        err = f"{err}\nhint: {READ_ONLY_HINT}"
    return outcome_from_result(idx, r, err, dur)


def open_share(data, share_data: bool, on_fallback: Callable[[str], None] | None) -> SharedData | None:
    """A ``SharedData`` for ``data`` if ``share_data`` and the data qualifies, else None (after telling
    ``on_fallback`` why, so the run can report it)."""
    if not share_data:
        return None
    try:
        return SharedData(data)
    except Unshareable as e:
        if on_fallback is not None:
            on_fallback(str(e))
        return None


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


def _timeout_worker(conn, fn_bytes: bytes, data_bytes: bytes | None, spec: ShareSpec | None = None) -> None:
    _init(fn_bytes, data_bytes, spec)
    conn.send("ready")
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        conn.send(_work(*msg))


def run_with_timeout(fn: Callable, data, tasks: list[Task], n_jobs: int, timeout: float, *,
                     share_data: bool = False,
                     on_fallback: Callable[[str], None] | None = None) -> Iterator[TrialOutcome]:
    """Each worker is a killable process; a trial past its deadline gets its worker killed and respawned.
    The deadline starts when a trial is dispatched to an initialised worker, not at process start."""
    import contextlib
    import multiprocessing as mp
    from multiprocessing.connection import wait
    ctx = mp.get_context("spawn")
    shared = open_share(data, share_data, on_fallback)
    fn_b = cloudpickle.dumps(fn)
    data_b = None if shared is not None else cloudpickle.dumps(data)
    spec = shared.spec if shared is not None else None
    pending = list(reversed(tasks))
    n_workers = min(n_jobs, len(tasks))
    workers: list[dict] = []

    def spawn() -> dict:
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_timeout_worker, args=(child, fn_b, data_b, spec), daemon=True)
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
                        yield TrialOutcome(task[0], None, err, time.perf_counter() - w["t0"], "infra")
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
                    yield TrialOutcome(task[0], None, f"timeout after {timeout:g}s", time.perf_counter() - w["t0"], "timeout")
            if pending and len(workers) < n_workers:
                while len(workers) < n_workers:
                    spawn()
    finally:
        for w in workers[:]:
            kill(w)
        if shared is not None:
            shared.close()  # after every worker is gone


_WINDOW_PER_WORKER = 4
_MIN_WINDOW = 8


def run_pool(fn: Callable, data, tasks: list[Task], n_jobs: int, *, share_data: bool = False,
             on_fallback: Callable[[str], None] | None = None) -> Iterator[TrialOutcome]:
    """Run ``tasks`` on a process pool, yielding each outcome as it finishes.

    Only a bounded window of tasks is in flight (a few per worker), so finished results are handed to
    the caller and released instead of piling up until the whole sweep is done: memory stays flat
    however many trials there are, and closing the generator cancels at most a window of queued trials.
    """
    workers = min(n_jobs, len(tasks))
    window = max(_MIN_WINDOW, _WINDOW_PER_WORKER * workers)
    shared = open_share(data, share_data, on_fallback)
    try:
        yield from _pooled(fn, data, tasks, workers, window, shared)
    finally:
        if shared is not None:
            shared.close()  # after the executor has shut down (its workers are gone)


def _pooled(fn, data, tasks, workers: int, window: int, shared: SharedData | None) -> Iterator[TrialOutcome]:
    initargs = (cloudpickle.dumps(fn), None, shared.spec) if shared is not None \
        else (cloudpickle.dumps(fn), cloudpickle.dumps(data), None)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=initargs) as ex:
        inflight: set[Future] = set()
        todo = iter(tasks)
        try:
            while True:
                try:
                    while len(inflight) < window:
                        task = next(todo, None)
                        if task is None:
                            break
                        inflight.add(ex.submit(_work, task[0], task[1]))
                except BrokenProcessPool as e:  # pool died while still submitting
                    raise _pool_error(e) from e
                if not inflight:
                    return
                done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
                for f in done:
                    try:
                        res = f.result()
                    except BrokenProcessPool as e:
                        raise _pool_error(e) from e
                    yield res
        finally:
            for f in inflight:
                f.cancel()
