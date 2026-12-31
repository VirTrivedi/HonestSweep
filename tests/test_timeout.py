import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=200)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 200)}, index=idx)


def hang_on_3(data, a):
    if a == 3:
        time.sleep(3600)
    return data["ret"] * (1 + a / 100)


def raise_on_3(data, a):
    if a == 3:
        raise RuntimeError("boom")
    return data["ret"] * (1 + a / 100)


def fast(data, a):
    return data["ret"] * (1 + a / 100)


def mk(tmp_path, data, fn):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(fn)
    return s


def children_gone():
    for _ in range(50):
        if not mp.active_children():
            return True
        time.sleep(0.1)
    return False


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_hung_trial_fails_others_ok(tmp_path, data, n_jobs):
    s = mk(tmp_path, data, hang_on_3)
    t0 = time.perf_counter()
    s.run({"a": [1, 2, 3, 4, 5]}, n_jobs=n_jobs, progress=False, timeout=1.5)
    assert time.perf_counter() - t0 < 60
    t = s.trials()
    bad = t[t.status == "failed"]
    assert len(bad) == 1 and '"a":3' in bad.iloc[0].params.replace(" ", "")
    assert bad.iloc[0].error == "timeout after 1.5s"
    assert (t.status == "ok").sum() == 4
    assert children_gone()
    # retried on rerun, others cached
    s.run({"a": [1, 2, 3, 4, 5]}, n_jobs=n_jobs, progress=False, timeout=1.5)
    assert len(s.trials()) == 6


def test_fast_strategy_unaffected(tmp_path, data):
    s = mk(tmp_path, data, fast)
    s.run({"a": [1, 2, 3, 4]}, n_jobs=2, progress=False, timeout=30)
    assert (s.trials().status == "ok").all() and len(s.trials()) == 4
    assert children_gone()


def test_none_unchanged(tmp_path, data):
    s = mk(tmp_path, data, fast)
    s.run({"a": [1, 2, 3]}, n_jobs=1, progress=False, timeout=None)
    assert len(s.trials()) == 3 and not mp.active_children()


def test_own_error_reported_under_timeout(tmp_path, data):
    s = mk(tmp_path, data, raise_on_3)
    s.run({"a": [1, 3, 5]}, n_jobs=2, progress=False, timeout=30)
    t = s.trials()
    bad = t[t.status == "failed"]
    assert len(bad) == 1 and "RuntimeError: boom" in bad.iloc[0].error
    assert "timeout after" not in bad.iloc[0].error


@pytest.mark.parametrize("bad", [0, -1, -0.5, float("nan"), float("inf"), True, "5"])
def test_invalid_timeout(tmp_path, data, bad):
    s = mk(tmp_path, data, fast)
    with pytest.raises(ValueError):
        s.run({"a": [1]}, progress=False, timeout=bad)
    assert len(s.trials()) == 0


def test_all_hang_does_not_deadlock(tmp_path, data):
    s = mk(tmp_path, data, hang_on_3)
    s.run({"a": [3]}, n_jobs=1, progress=False, timeout=1)
    assert (s.trials().status == "failed").all() and children_gone()


def exit_on_3(data, a):
    import os
    if a == 3:
        os._exit(3)
    return data["ret"] * (1 + a / 100)


def test_worker_death_after_task_is_failed_trial_with_crash_hint(tmp_path, data):
    """A worker that dies mid-trial (it had already initialised, so this is not a missing
    __main__ guard) is a failed trial whose error says so and carries the exit code."""
    s = mk(tmp_path, data, exit_on_3)
    s.run({"a": [1, 2, 3, 4]}, n_jobs=2, progress=False, timeout=60)
    t = s.trials()
    bad = t[t.status == "failed"]
    assert len(bad) == 1 and '"a":3' in bad.iloc[0].params.replace(" ", "")
    err = bad.iloc[0].error
    assert err.startswith("worker process died unexpectedly")
    assert "exit code 3" in err
    assert "n_jobs=1" in err
    assert "__main__" not in err
    assert (t.status == "ok").sum() == 3
    assert children_gone()
