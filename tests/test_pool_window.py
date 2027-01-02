"""``run_pool`` keeps a bounded window of tasks in flight, so results do not pile up in the parent."""
from concurrent.futures import Future

import pandas as pd

from honestsweep.backends import pool


class _InlineExecutor:
    """Runs each task at submit time, in this process, and counts submissions."""
    submitted = 0

    def __init__(self, max_workers, initializer, initargs):
        initializer(*initargs)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, *args):
        type(self).submitted += 1
        f = Future()
        f.set_result(fn(*args))
        return f


def test_submissions_never_run_far_ahead_of_consumption(monkeypatch):
    monkeypatch.setattr(pool, "ProcessPoolExecutor", _InlineExecutor)
    _InlineExecutor.submitted = 0
    data = pd.Series([0.1, 0.2, 0.3])
    tasks = [(i, {"k": i}) for i in range(200)]
    seen, lead = [], 0
    for o in pool.run_pool(lambda d, k: d * (k + 1), data, tasks, 2):
        seen.append(o.idx)
        assert o.returns is not None
        lead = max(lead, _InlineExecutor.submitted - len(seen))
    assert sorted(seen) == list(range(200))                 # every task exactly once
    assert lead <= max(pool._MIN_WINDOW, pool._WINDOW_PER_WORKER * 2)   # bounded, not 200


def test_closing_the_generator_cancels_the_rest(monkeypatch):
    monkeypatch.setattr(pool, "ProcessPoolExecutor", _InlineExecutor)
    _InlineExecutor.submitted = 0
    gen = pool.run_pool(lambda d, k: d, pd.Series([1.0, 2.0]), [(i, {"k": i}) for i in range(500)], 4)
    next(gen)
    gen.close()
    assert _InlineExecutor.submitted < 500
